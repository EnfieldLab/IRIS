"""
IRIS-Viewer Saved Segmentation Mask Store
=========================================
Headless persistence, discovery, lazy loading, and batch summary CSV helpers
for per-sample, per-pipeline segmentation masks stored on disk.
"""
from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import tifffile

from iris_viewer.io.exporters import export_segmentation_mask
from iris_viewer.io.loaders import load_existing_mask

DEFAULT_MASK_SUBDIR = "iris_masks"

_MANIFEST_LOCK = threading.Lock()
_DEFAULT_SUMMARY_COLUMNS = [
    "sample_name",
    "pipeline_name",
    "mask_path",
    "nuclear_cells",
    "cytoplasm_cells",
]


def sanitize_pipeline_filename(pipeline_name: str) -> str:
    """Return a filesystem-safe stem for *pipeline_name*."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(pipeline_name or "")).strip("_")
    return cleaned or "pipeline"


def get_default_mask_root(image_dir: Path) -> Path:
    """Return the default ``iris_masks`` directory beneath *image_dir*."""
    return Path(image_dir) / DEFAULT_MASK_SUBDIR


def _count_unique_labels(mask: Optional[np.ndarray]) -> int:
    """Count distinct positive instance labels in *mask*."""
    if mask is None or mask.size == 0:
        return 0
    return int((np.unique(mask) > 0).sum())


def _strip_companion_suffix(filename: str) -> Optional[str]:
    """Extract sample name from companion ``*_mask.tiff`` / ``*_segmentation_mask.tiff``."""
    for suffix in (
        "_segmentation_mask.tiff",
        "_segmentation_mask.tif",
        "_mask.tiff",
        "_mask.tif",
    ):
        if filename.endswith(suffix):
            stem = filename[: -len(suffix)]
            if stem.endswith("_image"):
                stem = stem[: -len("_image")]
            return stem or None
    return None


def _strip_unindexed_mask_suffix(filename: str) -> Optional[str]:
    """Extract fallback pipeline name from an unindexed ``*_mask.tiff`` inside a sample dir."""
    for suffix in ("_mask.tiff", "_mask.tif"):
        if filename.endswith(suffix):
            stem = filename[: -len(suffix)]
            return stem or "Saved Mask"
    return None


def _read_manifest_dict(manifest_path: Path) -> Dict[str, Any]:
    """Read manifest JSON safely, returning an empty dict on error or missing file."""
    if not manifest_path.is_file():
        return {}
    try:
        with open(manifest_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _atomic_write_json(target: Path, payload: Dict[str, Any]) -> None:
    """Atomically write *payload* as UTF-8 JSON to *target*."""
    tmp_path = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def save_pipeline_mask_for_sample(
    mask_root: Path,
    sample_name: str,
    pipeline_name: str,
    nuclear_mask: Optional[np.ndarray],
    cytoplasm_mask: Optional[np.ndarray] = None,
) -> Optional[Path]:
    """Persist nuclear/cytoplasm masks as a zlib-compressed uint32 TIFF and update manifest."""
    if nuclear_mask is None and cytoplasm_mask is None:
        return None

    sample_dir = Path(mask_root) / str(sample_name)
    sample_dir.mkdir(parents=True, exist_ok=True)

    filename = f"{sanitize_pipeline_filename(pipeline_name)}_mask.tiff"
    out_path = sample_dir / filename

    if nuclear_mask is not None:
        export_segmentation_mask(out_path, nuclear_mask, cytoplasm_mask)
    else:
        tifffile.imwrite(
            str(out_path),
            np.asarray(cytoplasm_mask, dtype=np.uint32),
            compression="zlib",
        )

    entry = {
        "file": filename,
        "has_nuclear": nuclear_mask is not None,
        "has_cytoplasm": cytoplasm_mask is not None,
        "nuclear_cells": _count_unique_labels(nuclear_mask),
        "cytoplasm_cells": _count_unique_labels(cytoplasm_mask),
    }

    manifest_path = sample_dir / "manifest.json"
    with _MANIFEST_LOCK:
        manifest = _read_manifest_dict(manifest_path)
        manifest["sample_name"] = str(sample_name)
        pipelines = manifest.get("pipelines")
        if not isinstance(pipelines, dict):
            pipelines = {}
        pipelines[str(pipeline_name)] = entry
        manifest["pipelines"] = pipelines
        _atomic_write_json(manifest_path, manifest)

    return out_path


def _scan_sample_subdir(sample_dir: Path) -> Optional[tuple[str, Dict[str, Path]]]:
    """Index a single sample mask directory without loading pixel data."""
    if not sample_dir.is_dir() or sample_dir.name.startswith("."):
        return None

    manifest_path = sample_dir / "manifest.json"
    manifest = _read_manifest_dict(manifest_path)
    sample_name = str(manifest.get("sample_name") or sample_dir.name)

    entries: Dict[str, Path] = {}
    indexed_resolved: set[Path] = set()

    pipelines = manifest.get("pipelines")
    if isinstance(pipelines, dict):
        for pipeline_name, meta in pipelines.items():
            if not isinstance(meta, dict):
                continue
            rel_file = meta.get("file")
            if not rel_file:
                continue
            cand = sample_dir / str(rel_file)
            if cand.is_file():
                entries[str(pipeline_name)] = cand
                indexed_resolved.add(cand.resolve())

    for cand in sorted(sample_dir.iterdir()):
        if not cand.is_file():
            continue
        if cand.resolve() in indexed_resolved:
            continue
        p_name = _strip_unindexed_mask_suffix(cand.name)
        if p_name is not None:
            entries.setdefault(p_name, cand)

    if not entries:
        return None
    return sample_name, entries


def discover_saved_masks_in_directory(
    image_dir: Path,
    mask_root: Optional[Path] = None,
) -> Dict[str, Dict[str, Path]]:
    """Discover saved per-sample masks without reading any TIFF pixel arrays."""
    discovered: Dict[str, Dict[str, Path]] = {}
    img_dir = Path(image_dir) if image_dir is not None else None
    root = (
        Path(mask_root)
        if mask_root is not None
        else (get_default_mask_root(img_dir) if img_dir is not None else None)
    )

    if root is not None and root.is_dir():
        for subdir in sorted(root.iterdir()):
            scanned = _scan_sample_subdir(subdir)
            if scanned is not None:
                sn, entries = scanned
                discovered.setdefault(sn, {}).update(entries)

    # Support pointing Load Saved Masks directly at an iris_masks root folder.
    if mask_root is None and img_dir is not None and img_dir.is_dir():
        for subdir in sorted(img_dir.iterdir()):
            if subdir.name == DEFAULT_MASK_SUBDIR or not subdir.is_dir():
                continue
            if (subdir / "manifest.json").is_file():
                scanned = _scan_sample_subdir(subdir)
                if scanned is not None:
                    sn, entries = scanned
                    discovered.setdefault(sn, {}).update(entries)

    if img_dir is not None and img_dir.is_dir():
        companion_mask_files: List[Path] = []
        companion_seg_files: List[Path] = []
        for cand in sorted(img_dir.iterdir()):
            if not cand.is_file():
                continue
            if cand.name.endswith(("_segmentation_mask.tiff", "_segmentation_mask.tif")):
                companion_seg_files.append(cand)
            elif cand.name.endswith(("_mask.tiff", "_mask.tif")):
                companion_mask_files.append(cand)

        for cand in companion_mask_files + companion_seg_files:
            sn = _strip_companion_suffix(cand.name)
            if sn:
                discovered.setdefault(sn, {}).setdefault("Saved Mask", cand)

    return discovered


def load_saved_pipeline_mask(
    mask_path: Path,
    has_nuclear: bool = True,
    has_cytoplasm: Optional[bool] = None,
) -> Dict[str, Optional[np.ndarray]]:
    """Load a uint32 mask TIFF into ``{'nuclear': ndarray|None, 'cytoplasm': ndarray|None}``."""
    arr = load_existing_mask(Path(mask_path))
    if arr is None:
        return {"nuclear": None, "cytoplasm": None}

    if arr.ndim == 3:
        return {
            "nuclear": arr[0],
            "cytoplasm": arr[1] if arr.shape[0] > 1 else None,
        }

    if not has_nuclear and has_cytoplasm:
        return {"nuclear": None, "cytoplasm": arr}
    return {"nuclear": arr, "cytoplasm": None}


def load_saved_sample_masks(
    image_dir: Optional[Path],
    sample_name: str,
    mask_root: Optional[Path] = None,
    pipeline_names: Optional[List[str]] = None,
) -> Dict[str, Dict[str, Optional[np.ndarray]]]:
    """Load saved pipeline masks (or companion TIFF fallback) for *sample_name*."""
    results: Dict[str, Dict[str, Optional[np.ndarray]]] = {}
    img_dir = Path(image_dir) if image_dir is not None else None
    requested = set(pipeline_names) if pipeline_names is not None else None

    candidate_roots: List[Path] = []
    if mask_root is not None:
        candidate_roots.append(Path(mask_root))
    elif img_dir is not None:
        candidate_roots.append(get_default_mask_root(img_dir))
        candidate_roots.append(img_dir)

    sample_dir: Optional[Path] = None
    manifest: Dict[str, Any] = {}
    for root in candidate_roots:
        cand_dir = root / str(sample_name)
        if cand_dir.is_dir():
            cand_manifest = _read_manifest_dict(cand_dir / "manifest.json")
            if cand_manifest or any(
                f.is_file() and f.name.endswith(("_mask.tiff", "_mask.tif"))
                for f in cand_dir.iterdir()
            ):
                sample_dir = cand_dir
                manifest = cand_manifest
                break

    if sample_dir is not None:
        indexed_resolved: set[Path] = set()
        pipelines = manifest.get("pipelines")
        if isinstance(pipelines, dict):
            for p_name, meta in pipelines.items():
                if not isinstance(meta, dict):
                    continue
                rel_file = meta.get("file")
                if not rel_file:
                    continue
                cand = sample_dir / str(rel_file)
                if cand.is_file():
                    indexed_resolved.add(cand.resolve())
                if requested is not None and p_name not in requested:
                    continue
                if cand.is_file():
                    loaded = load_saved_pipeline_mask(
                        cand,
                        has_nuclear=bool(meta.get("has_nuclear", True)),
                        has_cytoplasm=meta.get("has_cytoplasm"),
                    )
                    if loaded["nuclear"] is not None or loaded["cytoplasm"] is not None:
                        results[str(p_name)] = loaded

        for cand in sorted(sample_dir.iterdir()):
            if not cand.is_file() or cand.resolve() in indexed_resolved:
                continue
            p_name = _strip_unindexed_mask_suffix(cand.name)
            if p_name is None or p_name in results:
                continue
            if requested is not None and p_name not in requested:
                continue
            loaded = load_saved_pipeline_mask(cand)
            if loaded["nuclear"] is not None or loaded["cytoplasm"] is not None:
                results[p_name] = loaded

    if img_dir is not None and img_dir.is_dir():
        if "Saved Mask" not in results and (requested is None or "Saved Mask" in requested):
            companion_candidates = [
                img_dir / f"{sample_name}_mask.tiff",
                img_dir / f"{sample_name}_mask.tif",
                img_dir / f"{sample_name}_image_mask.tiff",
                img_dir / f"{sample_name}_image_mask.tif",
                img_dir / f"{sample_name}_segmentation_mask.tiff",
                img_dir / f"{sample_name}_segmentation_mask.tif",
                img_dir / f"{sample_name}_image_segmentation_mask.tiff",
                img_dir / f"{sample_name}_image_segmentation_mask.tif",
            ]
            for cand in companion_candidates:
                if cand.is_file():
                    loaded = load_saved_pipeline_mask(cand)
                    if loaded["nuclear"] is not None or loaded["cytoplasm"] is not None:
                        results["Saved Mask"] = loaded
                    break

    return results


def write_batch_segmentation_summary(
    mask_root: Path,
    rows: List[Dict[str, Any]],
) -> Path:
    """Write ``batch_segmentation_summary.csv`` inside *mask_root* and return its path."""
    root = Path(mask_root)
    root.mkdir(parents=True, exist_ok=True)
    out_path = root / "batch_segmentation_summary.csv"
    df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=_DEFAULT_SUMMARY_COLUMNS)
    df.to_csv(str(out_path), index=False)
    return out_path
