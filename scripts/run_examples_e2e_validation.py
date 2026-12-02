"""End-to-end validation runner across all five IRIS /examples datasets.

- Preserves every original raw input file (asserts identical st_mtime_ns and st_size)
- Standardizes raw images (first 10 channels when > 10 ch; never overwrites *_image.tif)
- Runs InstanSeg segmentation, feature extraction, phenotyping, and all 4 spatial analyzers
- Validates StarDist/Cellpose on representative crops
- Persists examples/EXAMPLES_VALIDATION_SUMMARY.csv and examples/EXAMPLES_VALIDATION_REPORT.md
"""
from __future__ import annotations

import os
import sys

if sys.platform in ("darwin", "win32"):
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import gc
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from iris_analyzer.density import compute_cell_density
from iris_analyzer.interactions import run_pairwise_interactions
from iris_analyzer.neighborhoods import run_moving_window_cn, run_spatial_lda
from iris_analyzer.proportion import compute_cell_proportions
from iris_common.schema import COL_SAMPLE
from iris_phenotyper.clustering import run_leiden
from iris_phenotyper.hitl_ensemble import HITLEnsemblePhenotyper
from iris_phenotyper.hitl_ensemble.schema_bridge import (
    build_prior_from_rules,
    classify_default_channel_roles,
)
from iris_viewer.engine.feature_extraction import extract_cell_features
from iris_viewer.engine.segmentation.cellpose_backend import CellposeBackend
from iris_viewer.engine.segmentation.instanseg_backend import InstanSegBackend
from iris_viewer.engine.segmentation.stardist_backend import StardistBackend
from iris_viewer.io.exporters import export_features_csv
from iris_viewer.io.loaders import (
    SampleImageSource,
    deduplicate_marker_names,
    discover_sample_sources,
    load_existing_mask,
    load_multichannel_tiff,
    probe_channel_count,
    probe_ome_channel_names,
    probe_panel_metadata,
    write_standardized_image_tiff,
)
from iris_viewer.io.mask_store import (
    discover_saved_masks_in_directory,
    get_default_mask_root,
    save_companion_sample_mask,
    save_pipeline_mask_for_sample,
)

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
warnings.filterwarnings("ignore", message=".*Sparse CSR tensor support is in beta.*")
warnings.filterwarnings("ignore", message=".*Pixel size not provided.*")

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXAMPLES_DIR = REPO_ROOT / "examples"
_IGNORED_NAMES = {".ds_store", "thumbs.db", "desktop.ini"}
_GENERATED_MARKDOWN = "EXAMPLES_VALIDATION_REPORT.md"
_GENERATED_SUMMARY = "EXAMPLES_VALIDATION_SUMMARY.csv"

DATASET_SPECS: List[Dict[str, Any]] = [
    {
        "name": "LATTICe-A Hallmarks",
        "max_channels": 10,
        "nuclear_channel": 6,
        "membrane_channel": 3,
        "expects_prestandardized": False,
        "single_ch_subdir": False,
        "prior_rules": [
            {
                "name": "PD-L1+ Tumor",
                "markers_positive": ["Pan-CK", "PD-L1"],
                "markers_negative": ["VWF"],
            },
            {
                "name": "Hypoxic Tumor",
                "markers_positive": ["Pan-CK", "CAIX"],
                "markers_negative": ["VWF"],
            },
            {
                "name": "Epithelial Tumor",
                "markers_positive": ["Pan-CK"],
                "markers_negative": ["VWF"],
            },
            {
                "name": "Endothelial",
                "markers_positive": ["VWF"],
                "markers_negative": ["Pan-CK"],
            },
            {
                "name": "Mesenchymal Stromal",
                "markers_positive": ["N-Cadherin"],
                "markers_negative": ["Pan-CK", "VWF"],
            },
        ],
    },
    {
        "name": "LATTICe-A IO",
        "max_channels": 8,
        "nuclear_channel": 0,
        "membrane_channel": 5,
        "expects_prestandardized": True,
        "single_ch_subdir": False,
        "prior_rules": [
            {
                "name": "Epithelial Tumor",
                "markers_positive": ["Pan-CK"],
                "markers_negative": ["CD8", "CD4", "CD68", "SMA"],
            },
            {
                "name": "CD8+ T cells",
                "markers_positive": ["CD8"],
                "markers_negative": ["Pan-CK", "CD4", "CD68", "SMA"],
            },
            {
                "name": "CD4+ T cells",
                "markers_positive": ["CD4"],
                "markers_negative": ["Pan-CK", "CD8", "CD68", "SMA"],
            },
            {
                "name": "Macrophages",
                "markers_positive": ["CD68"],
                "markers_negative": ["Pan-CK", "CD8", "CD4", "SMA"],
            },
            {
                "name": "Stromal (SMA+)",
                "markers_positive": ["SMA"],
                "markers_negative": ["Pan-CK", "CD8", "CD4", "CD68"],
            },
        ],
    },
    {
        "name": "Metabolic NSCLC PCF",
        "max_channels": 10,
        "nuclear_channel": 0,
        "membrane_channel": 4,
        "expects_prestandardized": False,
        "single_ch_subdir": False,
        "prior_rules": [
            {
                "name": "Epithelial Tumor",
                "markers_positive": ["E-Cad"],
                "markers_negative": ["CD20", "CD8", "CD68"],
            },
            {
                "name": "B cells",
                "markers_positive": ["CD20"],
                "markers_negative": ["E-Cad", "CD8", "CD68"],
            },
            {
                "name": "CD8+ T cells",
                "markers_positive": ["CD8"],
                "markers_negative": ["E-Cad", "CD20", "CD68"],
            },
            {
                "name": "Macrophages",
                "markers_positive": ["CD68"],
                "markers_negative": ["E-Cad", "CD20", "CD8"],
            },
            {
                "name": "Myeloid (CD14+)",
                "markers_positive": ["CD14"],
                "markers_negative": ["E-Cad", "CD20", "CD8"],
            },
            {
                "name": "Dendritic (CD11c+)",
                "markers_positive": ["CD11c"],
                "markers_negative": ["E-Cad", "CD20", "CD8"],
            },
            {
                "name": "Memory Immune (CD45RO+)",
                "markers_positive": ["CD45RO"],
                "markers_negative": ["E-Cad", "CD20", "CD68"],
            },
        ],
    },
    {
        "name": "MAPS-cHL CODEX",
        "max_channels": 10,
        "nuclear_channel": 0,
        "membrane_channel": 2,
        "expects_prestandardized": False,
        "single_ch_subdir": True,
        "prior_rules": [
            {
                "name": "Stromal (a-SMA+)",
                "markers_positive": ["a-SMA"],
                "markers_negative": ["CD15", "CD11b", "CD16"],
            },
            {
                "name": "Structural (b-Catenin+)",
                "markers_positive": ["b-Catenin"],
                "markers_negative": ["CD15", "CD11b", "a-SMA"],
            },
            {
                "name": "CD15+ Granulocytes / HRS",
                "markers_positive": ["CD15"],
                "markers_negative": ["a-SMA", "b-Catenin", "CD11c"],
            },
            {
                "name": "Myeloid (CD11b+)",
                "markers_positive": ["CD11b"],
                "markers_negative": ["a-SMA", "b-Catenin", "CD15"],
            },
            {
                "name": "Dendritic (CD11c+)",
                "markers_positive": ["CD11c"],
                "markers_negative": ["a-SMA", "b-Catenin", "CD15"],
            },
            {
                "name": "NK / Cytotoxic (CD16+)",
                "markers_positive": ["CD16"],
                "markers_negative": ["a-SMA", "b-Catenin", "CD15"],
            },
            {
                "name": "Lymphoid (BCL-2+)",
                "markers_positive": ["BCL-2"],
                "markers_negative": ["a-SMA", "CD15", "CD11b"],
            },
        ],
    },
    {
        "name": "MAPS-cHL MIBI",
        "max_channels": 10,
        "nuclear_channel": 1,
        "membrane_channel": 3,
        "expects_prestandardized": False,
        "single_ch_subdir": True,
        "prior_rules": [
            {
                "name": "Dendritic (CD11c+)",
                "markers_positive": ["CD11c"],
                "markers_negative": ["CD15", "CD14", "CD123"],
            },
            {
                "name": "pDC / Endothelial (CD123+)",
                "markers_positive": ["CD123"],
                "markers_negative": ["CD15", "CD14", "CD11c"],
            },
            {
                "name": "Macrophages (CD14+)",
                "markers_positive": ["CD14"],
                "markers_negative": ["CD15", "CD11c", "CD123"],
            },
            {
                "name": "CD15+ Granulocytes / HRS",
                "markers_positive": ["CD15"],
                "markers_negative": ["CD14", "CD11c", "CD123"],
            },
            {
                "name": "NK / Cytotoxic (CD16+)",
                "markers_positive": ["CD16"],
                "markers_negative": ["CD15", "CD14", "CD123"],
            },
            {
                "name": "CD30L+ Activated",
                "markers_positive": ["CD153 (CD30L)"],
                "markers_negative": ["CD14", "CD123"],
            },
            {
                "name": "B2M+ Structural / Lymphoid",
                "markers_positive": ["B2-Microglobulin"],
                "markers_negative": ["CD15", "CD14", "CD11c", "CD123"],
            },
        ],
    },
]


def _detect_torch_device() -> str:
    """Return preferred PyTorch compute device ('mps', 'cuda', or 'cpu')."""
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        mps_mod = getattr(getattr(torch, "backends", None), "mps", None)
        if mps_mod is not None and mps_mod.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def _release_device_cache(device: str) -> None:
    """Release PyTorch device memory caches and trigger garbage collection."""
    try:
        import torch

        if device == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()
        elif device == "cuda" and hasattr(torch, "cuda"):
            torch.cuda.empty_cache()
    except Exception:
        pass
    gc.collect()


def _is_raw_input_file(path: Path, examples_dir: Path) -> bool:
    """Return True when *path* is an original raw input file that must remain unmodified."""
    name_low = path.name.lower()
    if name_low in _IGNORED_NAMES or path.name.startswith("._"):
        return False
    rel_parts = path.relative_to(examples_dir).parts
    if any(part == "iris_masks" for part in rel_parts):
        return False
    if name_low.endswith(("_image.tiff", "_mask.tiff", "_features.csv")):
        return False
    if path.name in (_GENERATED_MARKDOWN, _GENERATED_SUMMARY):
        return False
    if len(rel_parts) >= 3 and rel_parts[1] == "1" and name_low.endswith(".tiff"):
        return True
    if name_low.endswith((".tif", ".xlsx", ".xls", ".csv")):
        return True
    return False


def collect_raw_file_stats(examples_dir: Path) -> Dict[Path, Tuple[int, int]]:
    """Snapshot ``(st_mtime_ns, st_size)`` across all original raw input files."""
    stats: Dict[Path, Tuple[int, int]] = {}
    for item in sorted(examples_dir.rglob("*")):
        if not item.is_file():
            continue
        if _is_raw_input_file(item, examples_dir):
            st = item.stat()
            stats[item.resolve()] = (int(st.st_mtime_ns), int(st.st_size))
    return stats


def verify_raw_file_stats(before: Dict[Path, Tuple[int, int]]) -> Dict[str, Any]:
    """Assert zero missing or modified raw input files against *before* snapshot."""
    missing: List[str] = []
    modified: List[str] = []
    for path, (mtime_before, size_before) in before.items():
        if not path.is_file():
            missing.append(str(path))
            continue
        st = path.stat()
        if (int(st.st_mtime_ns), int(st.st_size)) != (mtime_before, size_before):
            modified.append(
                f"{path.name}: before=({mtime_before}, {size_before}) "
                f"after=({int(st.st_mtime_ns)}, {int(st.st_size)})"
            )
    if missing or modified:
        raise AssertionError(
            f"Raw input integrity violation! missing={missing}, modified={modified}"
        )
    return {"checked_files": len(before), "missing": 0, "modified": 0}


def _count_labels(mask: Optional[np.ndarray]) -> int:
    """Count distinct positive instance IDs in *mask*."""
    if mask is None or mask.size == 0:
        return 0
    return int((np.unique(mask) > 0).sum())


def _probe_sample_raw_info(
    ds_dir: Path,
    spec: Dict[str, Any],
    sname: str,
    src: SampleImageSource,
) -> Tuple[Tuple[int, ...], str]:
    """Return exact raw ``(shape, dtype)`` for *sname* without modifying raw files."""
    if spec["single_ch_subdir"]:
        sub_sources = discover_sample_sources(ds_dir / "1")
        raw_src: Any = sub_sources[sname]
    elif not spec["expects_prestandardized"] and src.is_standardized:
        cand_tif = ds_dir / f"{sname}.tif"
        raw_src = cand_tif if cand_tif.is_file() else src
    else:
        raw_src = src
    arr, _ = load_multichannel_tiff(raw_src)
    return tuple(int(v) for v in arr.shape), str(arr.dtype)


def _resolve_raw_sources_and_panel(
    ds_dir: Path,
    spec: Dict[str, Any],
) -> Tuple[Dict[str, SampleImageSource], List[str], Optional[float], Tuple[int, ...], str]:
    """Discover sources, validate single-ch subfolder discovery, and probe channel metadata."""
    sources = discover_sample_sources(ds_dir)
    if not sources:
        raise RuntimeError(f"No sample sources discovered in {ds_dir}.")

    if spec["single_ch_subdir"]:
        sub_dir = ds_dir / "1"
        sub_sources = discover_sample_sources(sub_dir)
        if "1" not in sources or "1" not in sub_sources:
            raise AssertionError(
                f"Expected sample '1' in both {ds_dir} and {sub_dir}; "
                f"got {list(sources.keys())} and {list(sub_sources.keys())}."
            )
        raw_meta = probe_panel_metadata(sub_sources["1"], directory=sub_dir)
        raw_arr, raw_n_ch = load_multichannel_tiff(sub_sources["1"])
    else:
        first_key = sorted(sources.keys())[0]
        first_src = sources[first_key]
        raw_meta = probe_panel_metadata(first_src, directory=ds_dir)
        raw_arr, raw_n_ch = load_multichannel_tiff(first_src)

    raw_shape = tuple(int(v) for v in raw_arr.shape)
    raw_dtype = str(raw_arr.dtype)
    raw_names = list(raw_meta.get("channel_names") or [])
    if len(raw_names) < raw_n_ch:
        raw_names.extend(f"Ch_{idx + 1}" for idx in range(len(raw_names), raw_n_ch))

    max_ch = int(spec["max_channels"])
    selected_names = deduplicate_marker_names(raw_names[:max_ch])
    pixel_size_um = raw_meta.get("pixel_size_um")
    if pixel_size_um is None:
        std_meta = probe_panel_metadata(sources[sorted(sources.keys())[0]], directory=ds_dir)
        pixel_size_um = std_meta.get("pixel_size_um")

    return sources, selected_names, pixel_size_um, raw_shape, raw_dtype


def _standardize_directory_samples(
    sources: Dict[str, SampleImageSource],
    selected_indices: Optional[Sequence[int]],
    marker_names: Sequence[str],
) -> Dict[str, Path]:
    """Ensure every sample has a standardized OME-TIFF without overwriting raw files."""
    out_paths: Dict[str, Path] = {}
    sel_list = [int(i) for i in selected_indices] if selected_indices is not None else None
    for sample_name, src in sources.items():
        if not getattr(src, "is_standardized", False):
            needs_conversion = True
        elif sel_list is None:
            needs_conversion = False
        else:
            n_ch = int(probe_channel_count(src.primary_path))
            needs_conversion = sel_list != list(range(n_ch))

        if needs_conversion:
            target_path = (
                src.output_dir / f"{sample_name}_subset_image.tiff"
                if getattr(src, "is_standardized", False)
                else src.standardized_image_path
            )
            written = write_standardized_image_tiff(
                src,
                target_path,
                selected_indices=sel_list,
                channel_names=list(marker_names),
            )
            out_paths[sample_name] = Path(written)
        else:
            out_paths[sample_name] = Path(src.primary_path)
    return out_paths


def _prepare_dataset_images(
    ds_dir: Path,
    spec: Dict[str, Any],
    sources: Dict[str, SampleImageSource],
    selected_names: Sequence[str],
) -> Dict[str, Path]:
    """Standardize raw images into ``*_image.tiff`` without touching pre-standardized ``*_image.tif``."""
    max_ch = int(spec["max_channels"])
    selected_indices = list(range(max_ch))

    if spec["expects_prestandardized"]:
        for sname, src in sources.items():
            if not src.is_standardized or not src.primary_path.name.endswith("_image.tif"):
                raise AssertionError(
                    f"Expected pre-standardized *_image.tif for {ds_dir.name}/{sname}, "
                    f"got {src.primary_path}"
                )
        out_paths = _standardize_directory_samples(
            sources,
            selected_indices=None,
            marker_names=list(selected_names),
        )
        for sname, out_p in out_paths.items():
            if out_p != sources[sname].primary_path:
                raise AssertionError(f"Unexpected rewrite path for {sname}: {out_p}")
        return out_paths

    any_unstandardized = any(not src.is_standardized for src in sources.values())
    if any_unstandardized:
        return _standardize_directory_samples(
            sources,
            selected_indices=selected_indices,
            marker_names=list(selected_names),
        )

    out_paths = {sname: Path(src.primary_path) for sname, src in sources.items()}
    for sname, img_path in out_paths.items():
        lazy_arr, n_ch = load_multichannel_tiff(img_path)
        if n_ch != max_ch or int(lazy_arr.shape[0]) != max_ch:
            raise AssertionError(
                f"Existing standardized image {img_path} has {n_ch} channels, expected {max_ch}."
            )
    return out_paths


def _run_instanseg_with_fallback(
    inst_backend: InstanSegBackend,
    lazy_arr: Any,
    nuc_idx: int,
    mem_idx: Optional[int],
    pixel_size_um: Optional[float],
    pref_device: str,
) -> Tuple[Dict[str, Optional[np.ndarray]], str]:
    """Run InstanSeg on materialized 2-channel pair with tile-size and CPU fallback."""
    nuc_plane = np.asarray(lazy_arr[nuc_idx].compute())
    if mem_idx is not None and mem_idx != nuc_idx:
        mem_plane = np.asarray(lazy_arr[mem_idx].compute())
        pair = np.stack([nuc_plane, mem_plane], axis=0)
        in_nuc, in_mem = 0, 1
        del mem_plane
    else:
        pair = nuc_plane[np.newaxis, ...]
        in_nuc, in_mem = 0, None
    del nuc_plane

    h, w = int(pair.shape[1]), int(pair.shape[2])
    attempts: List[Tuple[str, int, int]] = []
    if pref_device != "cpu":
        tile_pref = 1024 if max(h, w) >= 2000 else 512
        attempts.append((pref_device, tile_pref, 2))
        attempts.append(("cpu", 512, 1))
    else:
        attempts.append(("cpu", 1024 if max(h, w) >= 2000 else 512, 1))

    last_exc: Optional[Exception] = None
    for dev, tsize, bsize in attempts:
        try:
            res = inst_backend.segment(
                pair,
                nuclear_channel=in_nuc,
                membrane_channel=in_mem,
                device=dev,
                pixel_size=pixel_size_um,
                tile_size=tsize,
                batch_size=bsize,
            )
            return res, f"{dev} (tile={tsize})"
        except Exception as exc:
            last_exc = exc
            _release_device_cache(dev)

    raise RuntimeError(f"InstanSeg failed across all device/tiling attempts: {last_exc}")


def _find_dense_crop_bbox(
    lazy_arr: Any,
    nuc_idx: int,
    crop_size: int = 512,
) -> Tuple[int, int, int, int]:
    """Select a tissue-dense ``(y0, y1, x0, x1)`` crop maximizing mean nuclear intensity."""
    h, w = int(lazy_arr.shape[1]), int(lazy_arr.shape[2])
    ch = min(crop_size, h)
    cw = min(crop_size, w)
    nuc_full = np.asarray(lazy_arr[nuc_idx].compute(), dtype=np.float32)

    best_score = -1.0
    best_yx = (max(0, (h - ch) // 2), max(0, (w - cw) // 2))
    step_y = max(128, ch // 2)
    step_x = max(128, cw // 2)

    ys = list(range(0, max(1, h - ch + 1), step_y))
    if (h - ch) not in ys:
        ys.append(max(0, h - ch))
    xs = list(range(0, max(1, w - cw + 1), step_x))
    if (w - cw) not in xs:
        xs.append(max(0, w - cw))

    for y in ys:
        for x in xs:
            patch = nuc_full[y : y + ch, x : x + cw]
            score = float(np.mean(patch))
            if score > best_score:
                best_score = score
                best_yx = (y, x)

    y0, x0 = best_yx
    return y0, y0 + ch, x0, x0 + cw


def _run_crop_backend_checks(
    img_path: Path,
    markers: Sequence[str],
    spec: Dict[str, Any],
    pixel_size_um: Optional[float],
    inst_backend: InstanSegBackend,
    sd_backend: StardistBackend,
    cp_backend: CellposeBackend,
    pref_device: str,
) -> Dict[str, Any]:
    """Run InstanSeg, StarDist, and Cellpose + feature extraction on one dense crop."""
    lazy_arr, _ = load_multichannel_tiff(img_path)
    nuc_idx = int(spec["nuclear_channel"])
    mem_idx = int(spec["membrane_channel"])
    y0, y1, x0, x1 = _find_dense_crop_bbox(lazy_arr, nuc_idx, crop_size=512)
    crop = np.asarray(lazy_arr[:, y0:y1, x0:x1].compute())

    res_inst = inst_backend.segment(
        crop,
        nuclear_channel=nuc_idx,
        membrane_channel=mem_idx,
        device=pref_device,
        pixel_size=pixel_size_um,
        tile_size=512,
        batch_size=1,
    )
    res_sd = sd_backend.segment(
        crop,
        nuclear_channel=nuc_idx,
        membrane_channel=mem_idx,
        model_name="2D_versatile_fluo",
    )
    try:
        res_cp = cp_backend.segment(
            crop,
            nuclear_channel=nuc_idx,
            membrane_channel=mem_idx,
            model_type="cpsam_v2",
            device=pref_device,
        )
    except Exception:
        res_cp = cp_backend.segment(
            crop,
            nuclear_channel=nuc_idx,
            membrane_channel=mem_idx,
            model_type="cpsam_v2",
            device="cpu",
        )

    eff_scale = float(pixel_size_um) if pixel_size_um is not None else 1.0
    is_cal = pixel_size_um is not None
    out: Dict[str, Any] = {
        "crop_bbox": [y0, y1, x0, x1],
        "crop_shape": list(crop.shape),
    }

    for key, res_dict in (
        ("instanseg", res_inst),
        ("stardist", res_sd),
        ("cellpose", res_cp),
    ):
        nuc_m = res_dict.get("nuclear")
        cyto_m = res_dict.get("cytoplasm")
        n_nuc = _count_labels(nuc_m)
        n_cyto = _count_labels(cyto_m)
        df_crop = extract_cell_features(
            mask=nuc_m,
            raw_image=crop,
            markers=list(markers),
            scale_factor=eff_scale,
            cytoplasm_mask=cyto_m,
            selected_morphology=["area"],
            selected_intensity=["mean"],
            compartments=["nuclear", "cytoplasm", "whole_cell"],
            calibrated=is_cal,
        )
        if n_nuc <= 0 or len(df_crop) <= 0:
            raise AssertionError(
                f"Crop backend '{key}' failed on {img_path.name}: "
                f"n_nuc={n_nuc}, features={len(df_crop)}"
            )
        out[f"{key}_nuc"] = n_nuc
        out[f"{key}_cyto"] = n_cyto
        out[f"{key}_feat_rows"] = int(len(df_crop))

    return out


def _run_phenotyping_pipeline(
    cohort_df: pd.DataFrame,
    markers: Sequence[str],
    prior_rules: Sequence[Dict[str, Any]],
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run HITLEnsemble phenotyping and Leiden clustering on cohort features."""
    roles = classify_default_channel_roles(markers)
    pheno_markers = [m for m in markers if roles.get(m) == "phenotyping"]
    if len(pheno_markers) < 2:
        pheno_markers = [m for m in markers if roles.get(m) != "technical"]
    if len(pheno_markers) < 2:
        pheno_markers = list(markers)

    prior = build_prior_from_rules(prior_rules, pheno_markers)
    n_samples = int(cohort_df["Image"].nunique())

    hitl_used_fallback = False
    try:
        hitl = HITLEnsemblePhenotyper(
            prior=prior,
            mode="fast_preset",
            model_names=("xgboost", "lightgbm"),
            enable_eb_alignment=(n_samples > 1),
        )
        hitl.fit(cohort_df, prior=prior, markers=pheno_markers, sample_col="Image")
        pred = hitl.predict(cohort_df, sample_col="Image")
        labels = pred.labels.to_numpy().astype(str)
        conf = pred.confidence.to_numpy(dtype=np.float64)
        novel = pred.is_novel.to_numpy(dtype=bool)
    except Exception:
        hitl_used_fallback = True
        hitl = HITLEnsemblePhenotyper(
            prior=prior,
            mode="fast_preset",
            model_names=("xgboost",),
            enable_eb_alignment=False,
            min_similarity_margin=0.02,
            min_cells_per_type=20,
            min_cells_rare_boost=10,
        )
        hitl.fit(cohort_df, prior=prior, markers=pheno_markers, sample_col="Image")
        pred = hitl.predict(cohort_df, sample_col="Image")
        labels = pred.labels.to_numpy().astype(str)
        conf = pred.confidence.to_numpy(dtype=np.float64)
        novel = pred.is_novel.to_numpy(dtype=bool)

    x_cols = [f"{m}_mean" if f"{m}_mean" in cohort_df.columns else m for m in pheno_markers]
    x_raw = np.asarray(cohort_df[x_cols].fillna(0.0).to_numpy(dtype=np.float64), dtype=float)
    x_mat = np.arcsinh(np.maximum(x_raw, 0.0) / 5.0)
    leiden_ids = run_leiden(
        x_mat,
        n_neighbors=min(30, max(2, len(cohort_df) - 1)),
        resolution=0.6,
        random_state=42,
    )
    leiden_labels = [f"Cluster {int(c)}" for c in leiden_ids]

    out_df = cohort_df.copy()
    out_df["cell_type"] = labels
    out_df["HITL_Confidence"] = conf
    out_df["HITL_IsNovel"] = novel
    out_df["Cluster_Leiden"] = leiden_labels

    dist = out_df["cell_type"].value_counts().to_dict()
    return out_df, {
        "pheno_markers": pheno_markers,
        "prior_cell_types": list(prior.index),
        "hitl_fallback": hitl_used_fallback,
        "cell_type_counts": {str(k): int(v) for k, v in dist.items()},
        "leiden_clusters": int(pd.Series(leiden_ids).nunique()),
        "mean_confidence": float(np.nanmean(conf)) if len(conf) > 0 else 0.0,
    }


def _assert_finite_series(values: pd.Series | np.ndarray, label: str) -> None:
    """Assert every entry in *values* is finite."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise AssertionError(f"Non-finite or empty array encountered for {label}.")


def _run_spatial_analyzers(
    cohort_df: pd.DataFrame,
    image_shapes: Dict[str, Tuple[int, int]],
    pixel_size_um: Optional[float],
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Execute density (concave + bbox), proportion, interactions, MW-CN, and Spatial-LDA."""
    eff_scale = float(pixel_size_um) if pixel_size_um is not None else 1.0
    den_unit = "mm2" if pixel_size_um is not None else "1e6_px2"

    den_auto = compute_cell_density(
        cohort_df,
        cell_type_col="cell_type",
        sample_col="Image",
        scale_factor=eff_scale,
        image_shapes=None,
        unit=den_unit,
    )
    den_bbox = compute_cell_density(
        cohort_df,
        cell_type_col="cell_type",
        sample_col="Image",
        scale_factor=eff_scale,
        image_shapes=image_shapes,
        unit=den_unit,
    )
    _assert_finite_series(den_auto.summary_df["Mean_Density"], "den_auto.Mean_Density")
    _assert_finite_series(den_bbox.summary_df["Mean_Density"], "den_bbox.Mean_Density")

    prop_res = compute_cell_proportions(
        cohort_df,
        cell_type_col="cell_type",
        sample_col="Image",
    )
    _assert_finite_series(prop_res.replicates_df["proportion"], "prop_res.proportion")
    _assert_finite_series(prop_res.diversity_df["shannon_H"], "prop_res.shannon_H")

    inter_res = run_pairwise_interactions(
        cohort_df,
        cell_type_col="cell_type",
        sample_col="Image",
        mode="delaunay",
        microns_per_pixel=eff_scale,
        n_permutations=200,
        random_state=42,
    )
    _assert_finite_series(inter_res.pairwise_df["z_score"], "inter_res.z_score")
    _assert_finite_series(inter_res.pairwise_df["log2_fc"], "inter_res.log2_fc")
    _assert_finite_series(inter_res.pairwise_df["q_value"], "inter_res.q_value")

    mw_res = run_moving_window_cn(
        cohort_df,
        cell_type_col="cell_type",
        sample_col="Image",
        window_mode="knn",
        k_neighbors=15,
        n_niches=6,
        cluster_method="K-Means",
        microns_per_pixel=eff_scale,
        compute_coordination=True,
        n_permutations=100,
        random_state=42,
    )
    _assert_finite_series(mw_res.centers, "mw_res.centers")
    _assert_finite_series(mw_res.log2_enrichment, "mw_res.log2_enrichment")
    if mw_res.inter_cn_coordination is not None and not mw_res.inter_cn_coordination.empty:
        _assert_finite_series(
            mw_res.inter_cn_coordination.to_numpy(dtype=np.float64),
            "mw_res.inter_cn_coordination",
        )

    lda_res = run_spatial_lda(
        cohort_df,
        cell_type_col="cell_type",
        sample_col="Image",
        n_topics=5,
        featurization_mode="knn",
        k_neighbors=15,
        microns_per_pixel=eff_scale,
        n_iters=4,
        random_state=42,
    )
    _assert_finite_series(lda_res.topic_probabilities, "lda_res.topic_probabilities")
    _assert_finite_series(lda_res.topic_word_matrix, "lda_res.topic_word_matrix")
    _assert_finite_series(np.asarray(lda_res.elbo_history), "lda_res.elbo_history")

    out_df = cohort_df.copy()
    out_df["CN_MovingWindow"] = mw_res.updated_df["Cellular_Neighborhood"].to_numpy()
    out_df["Topic_SpatialLDA"] = lda_res.updated_df["Cellular_Neighborhood"].to_numpy()
    out_df["SpatialLDA_MaxProb"] = lda_res.updated_df["SpatialLDA_MaxProb"].to_numpy()

    all_auto = den_auto.replicates_df[den_auto.replicates_df["cell_type"] == "All Cells"]
    all_bbox = den_bbox.replicates_df[den_bbox.replicates_df["cell_type"] == "All Cells"]
    per_sample_den_auto = {
        str(r["Sample"]): float(r["Density"]) for _, r in all_auto.iterrows()
    }
    per_sample_den_bbox = {
        str(r["Sample"]): float(r["Density"]) for _, r in all_bbox.iterrows()
    }
    div_sample_col = COL_SAMPLE if COL_SAMPLE in prop_res.diversity_df.columns else "Sample"
    per_sample_shannon = {
        str(r[div_sample_col]): float(r["shannon_H"])
        for _, r in prop_res.diversity_df.iterrows()
    }

    inter_counts = inter_res.pairwise_df["interaction_class"].value_counts().to_dict()
    metrics = {
        "density_unit": den_auto.unit_label,
        "den_auto_area_sources": sorted(den_auto.roi_areas_df["Area_Source"].unique().tolist()),
        "den_auto_mean_all": float(
            den_auto.summary_df.loc[
                den_auto.summary_df["cell_type"] == "All Cells", "Mean_Density"
            ].iloc[0]
        ),
        "den_bbox_mean_all": float(
            den_bbox.summary_df.loc[
                den_bbox.summary_df["cell_type"] == "All Cells", "Mean_Density"
            ].iloc[0]
        ),
        "per_sample_den_auto": per_sample_den_auto,
        "per_sample_den_bbox": per_sample_den_bbox,
        "per_sample_shannon": per_sample_shannon,
        "shannon_h_mean": float(prop_res.diversity_df["shannon_H"].mean()),
        "simpson_mean": float(prop_res.diversity_df["simpson_1_minus_D"].mean()),
        "interaction_pairs": int(len(inter_res.pairwise_df)),
        "interaction_edges": int(inter_res.graph_result.edge_count),
        "interaction_classes": {str(k): int(v) for k, v in inter_counts.items()},
        "mw_niches": int(mw_res.centers.shape[0]),
        "lda_topics": int(lda_res.topic_probabilities.shape[1]),
        "lda_elbo_last": float(lda_res.elbo_history[-1]) if lda_res.elbo_history else 0.0,
    }
    return out_df, metrics


def _write_markdown_report(
    report_path: Path,
    summary_df: pd.DataFrame,
    dataset_reports: List[Dict[str, Any]],
    raw_integrity: Dict[str, Any],
    total_elapsed_s: float,
) -> None:
    """Persist structured validation findings to ``EXAMPLES_VALIDATION_REPORT.md``."""
    lines: List[str] = [
        "# IRIS Examples End-to-End Validation Report",
        "",
        f"- **Total runtime**: `{total_elapsed_s:.1f}s`",
        f"- **Datasets validated**: `{len(dataset_reports)}`",
        f"- **Samples validated**: `{len(summary_df)}`",
        (
            f"- **Raw input integrity**: `{raw_integrity['checked_files']}` raw files checked, "
            f"`{raw_integrity['missing']}` missing, `{raw_integrity['modified']}` modified"
        ),
        "",
        "## Per-Sample Summary",
        "",
        (
            "| Dataset | Sample | Raw Shape | Std Shape | Channels | Pixel Size (um) | "
            "Nuclei | Cytoplasm | Features | Top Phenotype | Mean Density |"
        ),
        "| :--- | :--- | :--- | :--- | ---: | :--- | ---: | ---: | :--- | :--- | ---: |",
    ]

    for _, row in summary_df.iterrows():
        px_str = (
            f"{float(row['pixel_size_um']):.4f}"
            if pd.notna(row["pixel_size_um"])
            else "uncalibrated"
        )
        lines.append(
            f"| {row['dataset']} | {row['sample_name']} | {row['raw_shape']} | "
            f"{row['std_shape']} | {int(row['num_channels'])} | {px_str} | "
            f"{int(row['nuclear_cells']):,} | {int(row['cytoplasm_cells']):,} | "
            f"{int(row['feature_rows']):,} x {int(row['feature_cols'])} | "
            f"{row['top_phenotype']} | {float(row['mean_density_auto']):.2f} {row['density_unit']} |"
        )

    lines.extend(["", "## Dataset Details", ""])
    for drep in dataset_reports:
        crop = drep["crop_checks"]
        pheno = drep["phenotyping"]
        an = drep["analyzer"]
        lines.extend(
            [
                f"### {drep['dataset']}",
                "",
                f"- **Channels ({len(drep['markers'])})**: `{', '.join(drep['markers'])}`",
                (
                    f"- **Crop Backend Check (`{crop['crop_shape']}`, bbox={crop['crop_bbox']})**: "
                    f"InstanSeg={crop['instanseg_nuc']} nuc / {crop['instanseg_cyto']} cyto, "
                    f"StarDist={crop['stardist_nuc']} nuc, "
                    f"Cellpose={crop['cellpose_nuc']} nuc / {crop['cellpose_cyto']} cyto"
                ),
                f"- **Phenotyping (`HITLEnsemble` + `Leiden`)**: {pheno['cell_type_counts']} (Leiden clusters={pheno['leiden_clusters']}, mean_conf={pheno['mean_confidence']:.3f})",
                (
                    f"- **Spatial Analyzer**: density_auto={an['den_auto_mean_all']:.2f} {an['density_unit']} "
                    f"(sources={an['den_auto_area_sources']}), density_bbox={an['den_bbox_mean_all']:.2f} {an['density_unit']}, "
                    f"Shannon_H={an['shannon_h_mean']:.3f}, Simpson={an['simpson_mean']:.3f}, "
                    f"Delaunay edges={an['interaction_edges']:,} ({an['interaction_pairs']} pairs, classes={an['interaction_classes']}), "
                    f"MW-CN={an['mw_niches']} niches, Spatial-LDA={an['lda_topics']} topics (ELBO={an['lda_elbo_last']:.1f})"
                ),
                "",
            ]
        )

    report_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for the examples E2E validation script."""
    parser = argparse.ArgumentParser(
        description="End-to-end IRIS validation across all 5 /examples datasets."
    )
    parser.add_argument(
        "--examples-dir",
        type=Path,
        default=DEFAULT_EXAMPLES_DIR,
        help="Path to examples/ root directory.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run standardization, segmentation, features, phenotyping, and spatial analysis."""
    args = parse_args(argv)
    examples_dir = Path(args.examples_dir).resolve()
    if not examples_dir.is_dir():
        raise FileNotFoundError(f"Examples directory not found: {examples_dir}")

    t_start = time.perf_counter()
    raw_before = collect_raw_file_stats(examples_dir)
    print(f"Snapshotted {len(raw_before)} raw input files in {examples_dir}")

    pref_device = _detect_torch_device()
    print(f"Detected PyTorch compute device: {pref_device}")

    inst_backend = InstanSegBackend()
    sd_backend = StardistBackend()
    cp_backend = CellposeBackend()

    summary_rows: List[Dict[str, Any]] = []
    dataset_reports: List[Dict[str, Any]] = []

    for spec in DATASET_SPECS:
        ds_name = spec["name"]
        ds_dir = examples_dir / ds_name
        print(f"\nProcessing dataset: {ds_name}")

        sources, selected_names, pixel_size_um, raw_shape, raw_dtype = _resolve_raw_sources_and_panel(
            ds_dir, spec
        )
        print(
            f"  Discovery: {len(sources)} sample(s), raw_shape={raw_shape}, "
            f"dtype={raw_dtype}, px_um={pixel_size_um}, selected_ch={selected_names}"
        )

        std_paths = _prepare_dataset_images(ds_dir, spec, sources, selected_names)
        mask_root = get_default_mask_root(ds_dir)

        sample_dfs: List[pd.DataFrame] = []
        sample_meta_records: Dict[str, Dict[str, Any]] = {}
        image_shapes: Dict[str, Tuple[int, int]] = {}
        crop_checks: Optional[Dict[str, Any]] = None

        for sname in sorted(std_paths.keys()):
            s_raw_shape, s_raw_dtype = _probe_sample_raw_info(
                ds_dir, spec, sname, sources[sname]
            )
            img_path = Path(std_paths[sname])
            lazy_arr, n_ch = load_multichannel_tiff(img_path)
            std_shape = tuple(int(v) for v in lazy_arr.shape)
            h, w = std_shape[1], std_shape[2]
            image_shapes[sname] = (h, w)

            if not spec["expects_prestandardized"]:
                ome_names = probe_ome_channel_names(img_path)
                if ome_names != list(selected_names):
                    raise AssertionError(
                        f"OME channel names mismatch on {img_path.name}: "
                        f"{ome_names} vs {list(selected_names)}"
                    )

            if crop_checks is None:
                crop_checks = _run_crop_backend_checks(
                    img_path,
                    selected_names,
                    spec,
                    pixel_size_um,
                    inst_backend,
                    sd_backend,
                    cp_backend,
                    pref_device,
                )
                print(
                    f"  Crop checks ({sname}): InstanSeg={crop_checks['instanseg_nuc']}, "
                    f"StarDist={crop_checks['stardist_nuc']}, Cellpose={crop_checks['cellpose_nuc']}"
                )

            t_seg = time.perf_counter()
            seg_res, dev_used = _run_instanseg_with_fallback(
                inst_backend,
                lazy_arr,
                int(spec["nuclear_channel"]),
                int(spec["membrane_channel"]),
                pixel_size_um,
                pref_device,
            )
            nuc_mask = seg_res["nuclear"]
            cyto_mask = seg_res["cytoplasm"]
            n_nuc = _count_labels(nuc_mask)
            n_cyto = _count_labels(cyto_mask)
            if n_nuc <= 0:
                raise AssertionError(f"Zero nuclei segmented for {ds_name}/{sname}.")

            save_pipeline_mask_for_sample(
                mask_root,
                sname,
                "InstanSeg",
                nuc_mask,
                cyto_mask,
            )
            comp_mask_path = save_companion_sample_mask(
                ds_dir,
                sname,
                nuc_mask,
                cyto_mask,
                mask_root=mask_root,
                source_pipeline="InstanSeg",
            )
            if comp_mask_path is None or not comp_mask_path.is_file():
                raise AssertionError(f"Failed to save companion mask for {ds_name}/{sname}.")

            loaded_check = load_existing_mask(comp_mask_path)
            if loaded_check is None or loaded_check.shape[-2:] != (h, w):
                raise AssertionError(f"Companion mask shape verification failed for {comp_mask_path}.")

            disc_masks = discover_saved_masks_in_directory(ds_dir, sample_names=[sname])
            if sname not in disc_masks or "Saved Mask" in disc_masks[sname]:
                raise AssertionError(
                    f"Unexpected mask discovery entries for {ds_name}/{sname}: {disc_masks}"
                )

            t_feat = time.perf_counter()
            eff_scale = float(pixel_size_um) if pixel_size_um is not None else 1.0
            df_feat = extract_cell_features(
                mask=nuc_mask,
                raw_image=lazy_arr,
                markers=list(selected_names),
                scale_factor=eff_scale,
                cytoplasm_mask=cyto_mask,
                compartments=["nuclear", "cytoplasm", "whole_cell"],
                calibrated=(pixel_size_um is not None),
            )
            df_feat = df_feat.copy()
            df_feat.insert(0, "Image", sname)
            sample_dfs.append(df_feat)

            sample_meta_records[sname] = {
                "raw_shape": s_raw_shape,
                "raw_dtype": s_raw_dtype,
                "std_path": img_path,
                "mask_path": comp_mask_path,
                "std_shape": std_shape,
                "num_channels": n_ch,
                "nuclear_cells": n_nuc,
                "cytoplasm_cells": n_cyto,
                "seg_time_s": round(time.perf_counter() - t_seg, 2),
                "feat_time_s": round(time.perf_counter() - t_feat, 2),
                "seg_device": dev_used,
            }
            print(
                f"  Sample {sname}: seg={n_nuc:,} nuc / {n_cyto:,} cyto ({dev_used}), "
                f"features={df_feat.shape}"
            )

            del nuc_mask, cyto_mask, seg_res, loaded_check, lazy_arr
            _release_device_cache(pref_device)

        assert crop_checks is not None
        cohort_df = pd.concat(sample_dfs, ignore_index=True)
        cohort_df, pheno_info = _run_phenotyping_pipeline(
            cohort_df, selected_names, spec["prior_rules"]
        )
        cohort_df, analyzer_info = _run_spatial_analyzers(
            cohort_df, image_shapes, pixel_size_um
        )

        for sname, s_meta in sample_meta_records.items():
            sub_df = cohort_df[cohort_df["Image"] == sname].copy()
            feat_path = ds_dir / f"{sname}_features.csv"
            export_features_csv(feat_path, sub_df, sample_name=sname)
            top_pheno = str(sub_df["cell_type"].value_counts().index[0]) if not sub_df.empty else "None"

            summary_rows.append(
                {
                    "dataset": ds_name,
                    "sample_name": sname,
                    "raw_shape": "x".join(str(x) for x in s_meta["raw_shape"]),
                    "raw_dtype": s_meta["raw_dtype"],
                    "std_shape": "x".join(str(x) for x in s_meta["std_shape"]),
                    "axes": "CYX",
                    "num_channels": int(s_meta["num_channels"]),
                    "channels": ";".join(selected_names),
                    "pixel_size_um": pixel_size_um,
                    "std_path": str(s_meta["std_path"].relative_to(examples_dir)),
                    "mask_path": str(s_meta["mask_path"].relative_to(examples_dir)),
                    "features_path": str(feat_path.relative_to(examples_dir)),
                    "nuclear_cells": int(s_meta["nuclear_cells"]),
                    "cytoplasm_cells": int(s_meta["cytoplasm_cells"]),
                    "feature_rows": int(len(sub_df)),
                    "feature_cols": int(sub_df.shape[1]),
                    "top_phenotype": top_pheno,
                    "n_phenotypes": int(sub_df["cell_type"].nunique()),
                    "mean_density_auto": analyzer_info["per_sample_den_auto"].get(sname, float("nan")),
                    "mean_density_bbox": analyzer_info["per_sample_den_bbox"].get(sname, float("nan")),
                    "density_unit": analyzer_info["density_unit"],
                    "shannon_h": analyzer_info["per_sample_shannon"].get(sname, float("nan")),
                    "interaction_pairs": analyzer_info["interaction_pairs"],
                    "mw_niches": analyzer_info["mw_niches"],
                    "lda_topics": analyzer_info["lda_topics"],
                    "crop_instanseg_n": crop_checks["instanseg_nuc"],
                    "crop_stardist_n": crop_checks["stardist_nuc"],
                    "crop_cellpose_n": crop_checks["cellpose_nuc"],
                    "seg_device": s_meta["seg_device"],
                    "seg_time_s": s_meta["seg_time_s"],
                }
            )

        dataset_reports.append(
            {
                "dataset": ds_name,
                "markers": list(selected_names),
                "crop_checks": crop_checks,
                "phenotyping": pheno_info,
                "analyzer": analyzer_info,
            }
        )
        del sample_dfs, cohort_df
        _release_device_cache(pref_device)

    raw_integrity = verify_raw_file_stats(raw_before)
    print(f"\nRaw file integrity verified: {raw_integrity}")

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = examples_dir / _GENERATED_SUMMARY
    summary_df.to_csv(summary_csv, index=False)

    report_md = examples_dir / _GENERATED_MARKDOWN
    _write_markdown_report(
        report_md,
        summary_df,
        dataset_reports,
        raw_integrity,
        time.perf_counter() - t_start,
    )
    print(f"Wrote summary CSV: {summary_csv}")
    print(f"Wrote report MD:   {report_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
