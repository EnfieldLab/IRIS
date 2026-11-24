"""
IRIS-Viewer Saved Segmentation Mask & Region Annotation Store
=============================================================
Headless persistence, discovery, lazy loading, portable JSON/GeoJSON region
annotation import/export, and batch summary CSV helpers for per-sample,
per-pipeline segmentation and region masks stored on disk.
"""
from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import tifffile

from iris_viewer.engine.artifact_qc import (
    CUSTOM_COMPARTMENT_PALETTE,
    QC_CLASS_VALID,
    RegionClassSpec,
    _ensure_class_in_specs,
    coerce_region_classes,
    normalize_qc_class_name,
)
from iris_viewer.io.exporters import export_segmentation_mask
from iris_viewer.io.loaders import load_existing_mask

DEFAULT_MASK_SUBDIR = "iris_masks"
EXCLUSION_MASK_FILENAME = "exclusion_mask.tiff"
ANNOTATED_REGIONS_MASK_FILENAME = "annotated_regions_mask.tiff"
REGION_ANNOTATIONS_FILENAME = "region_annotations.json"

_IGNORED_MASK_FILENAMES = (
    EXCLUSION_MASK_FILENAME,
    "exclusion_mask.tif",
    ANNOTATED_REGIONS_MASK_FILENAME,
    "annotated_regions_mask.tif",
)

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
    if filename.lower() in _IGNORED_MASK_FILENAMES:
        return None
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


def _atomic_write_json(target: Path, payload: Any) -> None:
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


def _resolve_candidate_roots(
    image_dir: Optional[Path],
    mask_root: Optional[Path],
) -> List[Path]:
    """Build ordered candidate directories for per-sample saved masks and annotations."""
    img_dir = Path(image_dir) if image_dir is not None else None
    roots: List[Path] = []
    if mask_root is not None:
        roots.append(Path(mask_root))
    elif img_dir is not None:
        roots.append(get_default_mask_root(img_dir))
        roots.append(img_dir)
    return roots


def _serialize_region_classes(
    region_classes: Optional[Sequence[Union[RegionClassSpec, Dict[str, Any]]]],
) -> List[Dict[str, Any]]:
    """Convert *region_classes* into coerced JSON-serializable spec dictionaries."""
    return [spec.to_dict() for spec in coerce_region_classes(region_classes)]


def _hex_to_rgb_list(hex_color: str) -> List[int]:
    """Convert ``#RRGGBB`` or ``#RGB`` hex string to ``[r, g, b]`` ints (0-255)."""
    s = str(hex_color or "").strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) >= 6:
        try:
            return [int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)]
        except ValueError:
            pass
    return [175, 82, 222]


def _color_value_to_hex(raw_color: Any, fallback: str = CUSTOM_COMPARTMENT_PALETTE[0]) -> str:
    """Convert RGB list, packed int (QuPath), or hex string into ``#RRGGBB``."""
    if isinstance(raw_color, str):
        s = raw_color.strip()
        if s.startswith("#") and len(s) in (4, 7, 9):
            return s.upper()
    elif isinstance(raw_color, (list, tuple)) and len(raw_color) >= 3:
        try:
            r, g, b = [max(0, min(255, int(raw_color[i]))) for i in range(3)]
            return f"#{r:02X}{g:02X}{b:02X}"
        except (TypeError, ValueError):
            pass
    elif isinstance(raw_color, (int, np.integer)):
        val = int(raw_color)
        r = (val >> 16) & 0xFF
        g = (val >> 8) & 0xFF
        b = val & 0xFF
        return f"#{r:02X}{g:02X}{b:02X}"
    return fallback


def _extract_polygon_yx(entry: Any) -> Optional[np.ndarray]:
    """Normalize polygon vertices from dict or object into an ``(N, 2)`` float64 array."""
    poly_raw = entry.get("polygon_yx") if isinstance(entry, dict) else getattr(entry, "polygon_yx", None)
    if poly_raw is None:
        return None
    arr = np.asarray(poly_raw, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 2:
        return None
    return np.ascontiguousarray(arr[:, -2:], dtype=np.float64)


def _normalize_annotation_list(
    sample_name: str,
    annotations: Sequence[Any],
    specs: List[RegionClassSpec],
) -> Tuple[List[Dict[str, Any]], List[RegionClassSpec]]:
    """Normalize a list of polygon annotations and auto-register unknown class names."""
    normalized: List[Dict[str, Any]] = []
    for entry in annotations:
        poly = _extract_polygon_yx(entry)
        if poly is None:
            continue
        if isinstance(entry, dict):
            raw_cls = entry.get("class_name") or entry.get("qc_class") or ""
            entry_sample = str(entry.get("sample_name") or sample_name)
        else:
            raw_cls = getattr(entry, "class_name", "")
            entry_sample = str(getattr(entry, "sample_name", "") or sample_name)
        specs, spec = _ensure_class_in_specs(specs, str(raw_cls), is_excluded=False)
        if spec is None:
            continue
        normalized.append(
            {
                "sample_name": entry_sample,
                "class_name": spec.name,
                "qc_class": spec.name,
                "polygon_yx": poly,
            }
        )
    return normalized, specs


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
            if not cand.is_file() or cand.name.lower() in _IGNORED_MASK_FILENAMES:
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

    candidate_roots = _resolve_candidate_roots(img_dir, mask_root)

    sample_dir: Optional[Path] = None
    manifest: Dict[str, Any] = {}
    for root in candidate_roots:
        cand_dir = root / str(sample_name)
        if cand_dir.is_dir():
            cand_manifest = _read_manifest_dict(cand_dir / "manifest.json")
            if cand_manifest or any(
                f.is_file() and _strip_unindexed_mask_suffix(f.name) is not None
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


def save_exclusion_mask_for_sample(
    mask_root: Path,
    sample_name: str,
    exclusion_mask: Optional[np.ndarray],
    class_map: Optional[np.ndarray] = None,
    region_classes: Optional[Sequence[Union[RegionClassSpec, Dict[str, Any]]]] = None,
) -> Optional[Path]:
    """Persist per-sample binary exclusion mask (and optional class map) as compressed TIFF."""
    if exclusion_mask is None and class_map is None:
        return None

    cls_u8: Optional[np.ndarray] = None
    if class_map is not None:
        cls_u8 = np.asarray(class_map, dtype=np.uint8)
        if cls_u8.ndim != 2:
            raise ValueError(f"Expected 2D class_map, got shape {cls_u8.shape}.")

    if exclusion_mask is not None:
        excl_arr = np.asarray(exclusion_mask)
        if excl_arr.ndim != 2:
            raise ValueError(f"Expected 2D exclusion_mask, got shape {excl_arr.shape}.")
        excl_u8 = (excl_arr > 0).astype(np.uint8)
    else:
        assert cls_u8 is not None
        excl_u8 = (cls_u8 > 0).astype(np.uint8)

    if cls_u8 is not None and cls_u8.shape != excl_u8.shape:
        raise ValueError(
            f"class_map shape {cls_u8.shape} does not match exclusion_mask shape {excl_u8.shape}."
        )

    sample_dir = Path(mask_root) / str(sample_name)
    sample_dir.mkdir(parents=True, exist_ok=True)
    out_path = sample_dir / EXCLUSION_MASK_FILENAME

    payload = np.stack([excl_u8, cls_u8], axis=0) if cls_u8 is not None else excl_u8
    tifffile.imwrite(str(out_path), payload, compression="zlib")

    manifest_path = sample_dir / "manifest.json"
    with _MANIFEST_LOCK:
        manifest = _read_manifest_dict(manifest_path)
        manifest["sample_name"] = str(sample_name)
        manifest["exclusion_mask"] = {
            "file": EXCLUSION_MASK_FILENAME,
            "has_class_map": cls_u8 is not None,
            "excluded_pixels": int(np.count_nonzero(excl_u8)),
        }
        if region_classes is not None:
            manifest["region_classes"] = _serialize_region_classes(region_classes)
        _atomic_write_json(manifest_path, manifest)

    return out_path


def load_exclusion_mask_for_sample(
    image_dir: Optional[Path],
    sample_name: str,
    mask_root: Optional[Path] = None,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Load saved ``(exclusion_mask, class_map)`` for *sample_name*, or ``(None, None)``."""
    for root in _resolve_candidate_roots(image_dir, mask_root):
        sample_dir = root / str(sample_name)
        if not sample_dir.is_dir():
            continue
        for fname in (EXCLUSION_MASK_FILENAME, "exclusion_mask.tif"):
            cand = sample_dir / fname
            if cand.is_file():
                arr = tifffile.imread(str(cand))
                if arr.ndim == 3 and arr.shape[0] >= 2:
                    return (arr[0] > 0).astype(bool), arr[1].astype(np.uint8)
                if arr.ndim == 3 and arr.shape[0] == 1:
                    return (arr[0] > 0).astype(bool), None
                if arr.ndim == 2:
                    return (arr > 0).astype(bool), None
    return None, None


def save_annotated_regions_mask_for_sample(
    mask_root: Path,
    sample_name: str,
    annotated_mask: Optional[np.ndarray],
    region_classes: Optional[Sequence[Union[RegionClassSpec, Dict[str, Any]]]] = None,
) -> Optional[Path]:
    """Persist per-sample full multi-class ``annotated_mask`` as a compressed uint8 TIFF."""
    if annotated_mask is None:
        return None

    ann_u8 = np.asarray(annotated_mask, dtype=np.uint8)
    if ann_u8.ndim != 2:
        raise ValueError(f"Expected 2D annotated_mask, got shape {ann_u8.shape}.")

    sample_dir = Path(mask_root) / str(sample_name)
    sample_dir.mkdir(parents=True, exist_ok=True)
    out_path = sample_dir / ANNOTATED_REGIONS_MASK_FILENAME
    tifffile.imwrite(str(out_path), ann_u8, compression="zlib")

    manifest_path = sample_dir / "manifest.json"
    with _MANIFEST_LOCK:
        manifest = _read_manifest_dict(manifest_path)
        manifest["sample_name"] = str(sample_name)
        manifest["annotated_regions_mask"] = {
            "file": ANNOTATED_REGIONS_MASK_FILENAME,
            "annotated_pixels": int(np.count_nonzero(ann_u8)),
        }
        if region_classes is not None:
            manifest["region_classes"] = _serialize_region_classes(region_classes)
        _atomic_write_json(manifest_path, manifest)

    return out_path


def load_annotated_regions_mask_for_sample(
    image_dir: Optional[Path],
    sample_name: str,
    mask_root: Optional[Path] = None,
) -> Tuple[Optional[np.ndarray], List[Dict[str, Any]]]:
    """Load saved ``(annotated_mask, region_classes)`` for *sample_name*."""
    found_classes: List[Dict[str, Any]] = []
    for root in _resolve_candidate_roots(image_dir, mask_root):
        sample_dir = root / str(sample_name)
        if not sample_dir.is_dir():
            continue
        manifest = _read_manifest_dict(sample_dir / "manifest.json")
        raw_classes = manifest.get("region_classes")
        if isinstance(raw_classes, list) and raw_classes and not found_classes:
            found_classes = _serialize_region_classes(raw_classes)

        for fname in (ANNOTATED_REGIONS_MASK_FILENAME, "annotated_regions_mask.tif"):
            cand = sample_dir / fname
            if cand.is_file():
                arr = tifffile.imread(str(cand))
                if arr.ndim == 3:
                    arr = arr[0]
                if arr.ndim == 2:
                    return arr.astype(np.uint8), found_classes
    return None, found_classes


def save_region_annotations_for_sample(
    mask_root: Path,
    sample_name: str,
    annotations: Sequence[Any],
    region_classes: Optional[Sequence[Union[RegionClassSpec, Dict[str, Any]]]] = None,
) -> Path:
    """Persist per-sample vector region annotations and class definitions to JSON."""
    specs = coerce_region_classes(region_classes)
    normalized, specs = _normalize_annotation_list(str(sample_name), annotations or [], specs)
    serialized_classes = [s.to_dict() for s in specs]

    sample_dir = Path(mask_root) / str(sample_name)
    sample_dir.mkdir(parents=True, exist_ok=True)
    out_path = sample_dir / REGION_ANNOTATIONS_FILENAME

    payload = {
        "format": "iris_region_annotations_v1",
        "sample_name": str(sample_name),
        "classes": serialized_classes,
        "annotations": [
            {
                "sample_name": item["sample_name"],
                "class_name": item["class_name"],
                "qc_class": item["qc_class"],
                "polygon_yx": [[float(y), float(x)] for y, x in item["polygon_yx"]],
            }
            for item in normalized
        ],
    }
    _atomic_write_json(out_path, payload)

    manifest_path = sample_dir / "manifest.json"
    with _MANIFEST_LOCK:
        manifest = _read_manifest_dict(manifest_path)
        manifest["sample_name"] = str(sample_name)
        manifest["region_annotations"] = {
            "file": REGION_ANNOTATIONS_FILENAME,
            "count": len(normalized),
        }
        manifest["region_classes"] = serialized_classes
        _atomic_write_json(manifest_path, manifest)

    return out_path


def load_region_annotations_for_sample(
    image_dir: Optional[Path],
    sample_name: str,
    mask_root: Optional[Path] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Load saved ``(annotations, region_classes)`` for *sample_name*."""
    found_classes: List[Dict[str, Any]] = []
    for root in _resolve_candidate_roots(image_dir, mask_root):
        sample_dir = root / str(sample_name)
        if not sample_dir.is_dir():
            continue
        manifest = _read_manifest_dict(sample_dir / "manifest.json")
        manifest_classes = manifest.get("region_classes")
        if isinstance(manifest_classes, list) and manifest_classes and not found_classes:
            found_classes = _serialize_region_classes(manifest_classes)

        cand = sample_dir / REGION_ANNOTATIONS_FILENAME
        if cand.is_file():
            try:
                with open(cand, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
            except Exception:
                continue
            if not isinstance(data, dict):
                continue

            raw_classes = data.get("classes")
            if isinstance(raw_classes, list) and raw_classes:
                specs = coerce_region_classes(raw_classes)
            elif found_classes:
                specs = coerce_region_classes(found_classes)
            else:
                specs = coerce_region_classes(None)

            raw_anns = data.get("annotations") or []
            if not isinstance(raw_anns, list):
                raw_anns = []
            normalized, specs = _normalize_annotation_list(str(sample_name), raw_anns, specs)
            has_custom = any(not s.builtin for s in specs)
            out_classes = (
                [s.to_dict() for s in specs]
                if (isinstance(raw_classes, list) and raw_classes) or found_classes or has_custom
                else []
            )
            return normalized, out_classes
    return [], found_classes


def export_region_annotations_file(
    filepath: Union[str, Path],
    annotations_by_sample: Union[Dict[str, Sequence[Any]], Sequence[Any]],
    region_classes: Optional[Sequence[Union[RegionClassSpec, Dict[str, Any]]]] = None,
) -> Path:
    """Export region annotations to IRIS JSON (``.json``) or QuPath GeoJSON (``.geojson``)."""
    out_path = Path(filepath)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    specs = coerce_region_classes(region_classes)
    grouped_input: Dict[str, List[Any]] = {}
    if isinstance(annotations_by_sample, dict):
        for sn, anns in annotations_by_sample.items():
            grouped_input[str(sn)] = list(anns or [])
    else:
        for entry in annotations_by_sample or []:
            sn = (
                str(entry.get("sample_name") or "Sample")
                if isinstance(entry, dict)
                else str(getattr(entry, "sample_name", "") or "Sample")
            )
            grouped_input.setdefault(sn, []).append(entry)

    normalized_by_sample: Dict[str, List[Dict[str, Any]]] = {}
    for sn, anns in grouped_input.items():
        norm_list, specs = _normalize_annotation_list(sn, anns, specs)
        if norm_list:
            normalized_by_sample[sn] = norm_list

    spec_by_name = {s.name: s for s in specs}
    serialized_classes = [s.to_dict() for s in specs]

    if out_path.suffix.lower() == ".geojson":
        features: List[Dict[str, Any]] = []
        for sn, items in normalized_by_sample.items():
            for item in items:
                poly_yx = item["polygon_yx"]
                if poly_yx.shape[0] < 1:
                    continue
                ring = [[float(x), float(y)] for y, x in poly_yx]
                if ring[0][0] != ring[-1][0] or ring[0][1] != ring[-1][1]:
                    ring.append([ring[0][0], ring[0][1]])
                spec = spec_by_name[item["class_name"]]
                features.append(
                    {
                        "type": "Feature",
                        "geometry": {
                            "type": "Polygon",
                            "coordinates": [ring],
                        },
                        "properties": {
                            "objectType": "annotation",
                            "sample_name": sn,
                            "classification": {
                                "name": spec.name,
                                "color": _hex_to_rgb_list(spec.color),
                                "isExcluded": bool(spec.is_excluded),
                            },
                        },
                    }
                )
        payload: Dict[str, Any] = {
            "type": "FeatureCollection",
            "iris_classes": serialized_classes,
            "features": features,
        }
    else:
        payload = {
            "format": "iris_region_annotations_v1",
            "classes": serialized_classes,
            "samples": {
                sn: [
                    {
                        "sample_name": item["sample_name"],
                        "class_name": item["class_name"],
                        "qc_class": item["qc_class"],
                        "polygon_yx": [[float(y), float(x)] for y, x in item["polygon_yx"]],
                    }
                    for item in items
                ]
                for sn, items in normalized_by_sample.items()
            },
        }

    _atomic_write_json(out_path, payload)
    return out_path


def _ring_xy_to_polygon_yx(ring: Sequence[Any]) -> Optional[np.ndarray]:
    """Convert a GeoJSON ``[x, y]`` ring into an ``(N, 2)`` float64 ``(y, x)`` array."""
    pts: List[List[float]] = []
    for pt in ring:
        if isinstance(pt, (list, tuple)) and len(pt) >= 2:
            try:
                pts.append([float(pt[1]), float(pt[0])])
            except (TypeError, ValueError):
                continue
    if not pts:
        return None
    if len(pts) > 3 and np.allclose(pts[0], pts[-1], atol=1e-9):
        pts = pts[:-1]
    return np.asarray(pts, dtype=np.float64)


def _import_geojson_features(
    features: Sequence[Any],
    specs: List[RegionClassSpec],
    default_sample_name: Optional[str],
) -> Tuple[Dict[str, List[Dict[str, Any]]], List[RegionClassSpec]]:
    """Parse GeoJSON Feature objects into IRIS sample-keyed annotations and classes."""
    by_sample: Dict[str, List[Dict[str, Any]]] = {}
    fallback_sample = str(default_sample_name or "Sample")

    for feat in features:
        if not isinstance(feat, dict):
            continue
        geom = feat.get("geometry")
        if not isinstance(geom, dict):
            continue
        gtype = str(geom.get("type") or "")
        coords = geom.get("coordinates")
        if not isinstance(coords, list) or not coords:
            continue

        rings: List[Sequence[Any]] = []
        if gtype == "Polygon":
            if isinstance(coords[0], list):
                rings.append(coords[0])
        elif gtype == "MultiPolygon":
            for poly_coords in coords:
                if isinstance(poly_coords, list) and poly_coords and isinstance(poly_coords[0], list):
                    rings.append(poly_coords[0])
        else:
            continue

        if not rings:
            continue

        props = feat.get("properties")
        if not isinstance(props, dict):
            props = {}
        sample_name = str(
            props.get("sample_name") or props.get("image_name") or fallback_sample
        )

        cls_info = props.get("classification")
        raw_cls_name = ""
        cls_color: Optional[str] = None
        cls_excluded = False
        if isinstance(cls_info, dict):
            raw_cls_name = str(cls_info.get("name") or cls_info.get("class_name") or "")
            if "color" in cls_info and cls_info["color"] is not None:
                cls_color = _color_value_to_hex(cls_info["color"])
            cls_excluded = bool(cls_info.get("isExcluded", cls_info.get("is_excluded", False)))
        elif isinstance(cls_info, str):
            raw_cls_name = cls_info
        else:
            raw_cls_name = str(
                props.get("class_name") or props.get("qc_class") or props.get("name") or ""
            )

        if not raw_cls_name.strip():
            raw_cls_name = QC_CLASS_VALID

        norm_name = normalize_qc_class_name(raw_cls_name, specs)
        specs, spec = _ensure_class_in_specs(
            specs, norm_name, color=cls_color, is_excluded=cls_excluded
        )
        if spec is None:
            continue

        for ring in rings:
            poly_yx = _ring_xy_to_polygon_yx(ring)
            if poly_yx is None:
                continue
            by_sample.setdefault(sample_name, []).append(
                {
                    "sample_name": sample_name,
                    "class_name": spec.name,
                    "qc_class": spec.name,
                    "polygon_yx": poly_yx,
                }
            )

    return by_sample, specs


def import_region_annotations_file(
    filepath: Union[str, Path],
    default_sample_name: Optional[str] = None,
) -> Tuple[Dict[str, List[Dict[str, Any]]], List[Dict[str, Any]]]:
    """Import region annotations from QuPath GeoJSON or IRIS JSON."""
    in_path = Path(filepath)
    if not in_path.is_file():
        raise FileNotFoundError(f"Region annotation file not found: '{in_path}'.")

    with open(in_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    fallback_sample = str(default_sample_name or "Sample")

    if isinstance(data, list):
        specs = coerce_region_classes(None)
        by_sample, specs = _import_geojson_features(data, specs, fallback_sample)
        return by_sample, [s.to_dict() for s in specs]

    if not isinstance(data, dict):
        raise ValueError(f"Unsupported annotation file structure in '{in_path}'.")

    if data.get("type") == "FeatureCollection":
        specs = coerce_region_classes(data.get("iris_classes"))
        features = data.get("features") or []
        by_sample, specs = _import_geojson_features(features, specs, fallback_sample)
        return by_sample, [s.to_dict() for s in specs]

    if data.get("type") == "Feature":
        specs = coerce_region_classes(data.get("iris_classes"))
        by_sample, specs = _import_geojson_features([data], specs, fallback_sample)
        return by_sample, [s.to_dict() for s in specs]

    # IRIS JSON formats: cohort v1, single-sample region_annotations.json, or plain dict
    raw_classes = data.get("classes")
    specs = coerce_region_classes(raw_classes if isinstance(raw_classes, list) else None)
    by_sample: Dict[str, List[Dict[str, Any]]] = {}

    if isinstance(data.get("samples"), dict):
        for sn, raw_anns in data["samples"].items():
            if not isinstance(raw_anns, list):
                continue
            norm_list, specs = _normalize_annotation_list(str(sn), raw_anns, specs)
            if norm_list:
                by_sample[str(sn)] = norm_list
    elif isinstance(data.get("annotations"), list):
        sn = str(data.get("sample_name") or fallback_sample)
        norm_list, specs = _normalize_annotation_list(sn, data["annotations"], specs)
        if norm_list:
            by_sample[sn] = norm_list
    else:
        for sn, raw_anns in data.items():
            if not isinstance(raw_anns, list):
                continue
            norm_list, specs = _normalize_annotation_list(str(sn), raw_anns, specs)
            if norm_list:
                by_sample[str(sn)] = norm_list

    return by_sample, [s.to_dict() for s in specs]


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
