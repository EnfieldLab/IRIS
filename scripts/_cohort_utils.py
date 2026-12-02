"""Shared headless cohort loading, evaluation, method runners, and Excel helpers.

All utilities in this module operate strictly without ``qtpy`` or ``napari``
imports so benchmark reproduction and verification run in pure headless Python
environments across macOS, Linux, and Windows.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
SRC_DIR: Path = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

if sys.platform in ("darwin", "win32"):
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")

import gc
import json
import math
import shutil
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import openpyxl
import pandas as pd
import tifffile
from scipy.optimize import linear_sum_assignment
from skimage.measure import regionprops_table
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import GroupKFold

from iris_common.types import CellTypePanel, CellTypeRule
from iris_phenotyper.astir import ASTIRPhenotyper
from iris_phenotyper.cellsighter import CellSighterPhenotyper
from iris_phenotyper.evaluation import EvaluationResult, evaluate_predictions
from iris_phenotyper.hitl_ensemble import (
    HITLEnsembleConfig,
    HITLEnsemblePhenotyper,
    build_hitl_micro_clusters,
    initialize_review_table,
    run_stage3_ensemble,
)
from iris_phenotyper.hitl_ensemble.schema_bridge import (
    clean_cell_features,
    prepare_cohort_dataframe,
)
from iris_phenotyper.hitl_ensemble.stage1_seeds import apply_eb_core_aligner
from iris_phenotyper.maps import MAPSPhenotyper
from iris_phenotyper.nimbus import NimbusPhenotyper
from iris_phenotyper.nimbus.pipeline import (
    compute_fov_channel_quantiles,
    load_nimbus_model,
    run_nimbus_on_arrays,
)
from iris_phenotyper.stellar import STELLARPhenotyper
from iris_viewer.io.data_adapter import IrisDataAdapter

TECH_CHANNELS: Tuple[str, ...] = ("DAPI", "TRITC", "Cy5")
EXCLUDED_LEAK_COLS: Tuple[str, ...] = (
    "dilated_area",
    "annular_area",
    "DNA_Amount",
    "DAPI",
    "TRITC",
    "Cy5",
    "voron_x",
    "voron_y",
)
BBOX_PAD_PX: int = 128

OPTUNA_N_TRIALS: int = 12
HITL_SEED: int = 42

ORIGINAL_COL_COUNT: int = 29
APPENDED_COLS: Tuple[str, ...] = (
    "HITLEnsemble",
    "HITLEnsemble_OpenWorld",
    "HITLEnsemble_PriorOnly",
    "HITLEnsemble_Confidence",
    "MAPS",
    "MAPS_Confidence",
    "STELLAR",
    "STELLAR_Confidence",
    "ASTIR",
    "ASTIR_Confidence",
    "Nimbus",
    "Nimbus_Confidence",
)

BLOCK_METHOD_KEYS: Tuple[str, ...] = (
    "hitl_ensemble",
    "maps",
    "stellar",
    "astir",
    "nimbus",
)
BLOCK_A_METHOD_DIRS: Tuple[str, ...] = (
    "hitl_ensemble",
    "astir",
    "maps",
    "stellar",
    "cellsighter",
    "nimbus",
)

_ID_CANDIDATES: Tuple[str, ...] = ("ObjectNumber", "Cell_ID", "_orig_object_number", "cell_id")
_X_CANDIDATES: Tuple[str, ...] = (
    "voron_x",
    "pos_x",
    "centroid_x",
    "x_cent",
    "centroid-1",
    "x",
)
_Y_CANDIDATES: Tuple[str, ...] = (
    "voron_y",
    "pos_y",
    "centroid_y",
    "y_cent",
    "centroid-0",
    "y",
)


@dataclass(frozen=True)
class BlockSpec:
    """Configuration for one TMA block cohort and its output directory."""

    block: str
    workbook_name: str
    channel_xlsx: Path
    image_dir: Path
    out_dir: Path


def default_data_dir() -> Path:
    """Resolve the external cohort data directory portably."""
    env_dir = os.environ.get("IRIS_TEST_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return (REPO_ROOT.parent / "IRIS_Test").resolve()


def default_benchmarks_dir() -> Path:
    """Resolve the external paper benchmark directory portably."""
    env_dir = os.environ.get("IRIS_BENCHMARKS_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return (REPO_ROOT.parent / "IRIS_Benchmarks").resolve()


def resolve_nimbus_checkpoint(benchmarks_dir: Optional[Path] = None) -> Path:
    """Locate the Nimbus ``V1.pt`` checkpoint across portable candidate locations."""
    env_ckpt = os.environ.get("IRIS_NIMBUS_CHECKPOINT")
    candidates: List[Path] = []
    if env_ckpt:
        candidates.append(Path(env_ckpt).expanduser().resolve())
    b_dir = (benchmarks_dir or default_benchmarks_dir()).expanduser().resolve()
    candidates.extend(
        [
            b_dir / "nimbus" / "checkpoints" / "V1.pt",
            b_dir / "nimbus" / "upstream_repo" / "src" / "nimbus_inference" / "assets" / "V1.pt",
        ]
    )
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        candidates.append(Path(local_app_data).expanduser() / "iris" / "nimbus" / "V1.pt")
    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    if xdg_cache:
        candidates.append(Path(xdg_cache).expanduser() / "iris" / "nimbus" / "V1.pt")
    candidates.append(Path.home() / ".cache" / "iris" / "nimbus" / "V1.pt")
    for cand in candidates:
        if cand.is_file():
            return cand
    return candidates[0]


def resolve_torch_device(device: str = "auto") -> str:
    """Resolve PyTorch compute device prioritizing ``mps`` -> ``cuda`` -> ``cpu``."""
    req = str(device or "auto").strip().lower()
    if req != "auto":
        return req
    try:
        import torch

        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is not None and mps_backend.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    return "cpu"


def log_msg(msg: str) -> None:
    """Print a timestamped log line with immediate flush."""
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def json_safe(obj: Any) -> Any:
    """Recursively convert NumPy and Pandas scalars and non-finite floats for JSON."""
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if not np.isfinite(val) else val
    if isinstance(obj, np.bool_):
        return bool(obj)
    if not isinstance(obj, (str, bytes, np.ndarray)) and pd.isna(obj):
        return None
    return obj


def load_json(path: Path) -> Dict[str, Any]:
    """Read a UTF-8 JSON file into a dictionary."""
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    """Write a JSON-safe dictionary to disk with 2-space indentation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(json_safe(payload), fh, indent=2)


def fmt_num(val: Any, fmt: str = "{:.4f}") -> str:
    """Format a finite numeric value or return ``--`` when missing."""
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return "--"
    return fmt.format(float(val))


def clear_torch_cache() -> None:
    """Trigger Python garbage collection and empty PyTorch device caches if available."""
    gc.collect()
    try:
        import torch

        if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def split_compartment_masks(
    mask_arr: Optional[np.ndarray],
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], bool]:
    """Split a 2D or multi-plane mask into ``(whole_cell_2d, nuclear_2d, has_nuclear)``.

    Pure NumPy implementation matching ``iris_viewer`` mask conventions without
    importing Qt or Napari.
    """
    if mask_arr is None:
        return None, None, False
    raw = mask_arr.compute() if hasattr(mask_arr, "compute") else mask_arr
    m_arr = np.squeeze(np.asarray(raw))
    if m_arr.ndim == 2:
        return m_arr, None, False
    if m_arr.ndim == 3:
        if (
            2 <= m_arr.shape[-1] <= 8
            and m_arr.shape[0] > 4
            and m_arr.shape[1] > 4
            and m_arr.shape[0] > m_arr.shape[-1]
            and m_arr.shape[1] > m_arr.shape[-1]
        ):
            nuc = m_arr[..., 0]
            cyto = m_arr[..., 1]
            return np.where(cyto > 0, cyto, nuc), nuc, True
        if m_arr.shape[0] >= 2 and m_arr.shape[1] > 4 and m_arr.shape[2] > 4:
            nuc = m_arr[0]
            cyto = m_arr[1]
            return np.where(cyto > 0, cyto, nuc), nuc, True
        if (
            2 <= m_arr.shape[0] <= 8
            and m_arr.shape[1] >= m_arr.shape[0]
            and m_arr.shape[2] >= m_arr.shape[0]
        ):
            nuc = m_arr[0]
            cyto = m_arr[1]
            return np.where(cyto > 0, cyto, nuc), nuc, True
        if m_arr.shape[-1] <= 4 and m_arr.shape[0] > 4 and m_arr.shape[1] > 4:
            return m_arr[..., 0], None, False
        return m_arr[0], None, False
    return None, None, False


def combine_whole_cell_mask(mask_arr: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """Combine nuclear and cytoplasm mask planes into a solid 2D whole-cell mask."""
    whole_cell, _nuc, _has_nuc = split_compartment_masks(mask_arr)
    return whole_cell


def resolve_fov_mask_ids_for_rows(
    sub_df: pd.DataFrame,
    msk_2d: Optional[np.ndarray],
) -> np.ndarray:
    """Resolve per-row mask instance IDs onto ``msk_2d`` using IDs, coordinates, and LAP.

    Pure NumPy/SciPy implementation matching ``PhenotyperPanelWidget`` without Qt.
    """
    n_rows = len(sub_df)
    if n_rows == 0:
        return np.empty(0, dtype=np.int64)

    mask = combine_whole_cell_mask(msk_2d) if msk_2d is not None else None
    if mask is None or getattr(mask, "ndim", 0) != 2:
        for col in _ID_CANDIDATES:
            if col in sub_df.columns:
                vals = pd.to_numeric(sub_df[col], errors="coerce").to_numpy(dtype=np.float64)
                return np.where(np.isfinite(vals) & (vals > 0), np.rint(vals).astype(np.int64), 0)
        return np.arange(1, n_rows + 1, dtype=np.int64)

    mask_arr = np.asarray(mask)
    unique_ids = np.unique(mask_arr)
    pos_mask_ids = unique_ids[unique_ids > 0].astype(np.int64)
    if pos_mask_ids.size == 0:
        return np.zeros(n_rows, dtype=np.int64)
    pos_mask_set = set(int(v) for v in pos_mask_ids.tolist())

    lower_cols = {str(c).strip().lower(): str(c) for c in sub_df.columns}
    x_col = next(
        (
            lower_cols[k]
            for k in _X_CANDIDATES
            if k in lower_cols and pd.api.types.is_numeric_dtype(sub_df[lower_cols[k]])
        ),
        None,
    )
    y_col = next(
        (
            lower_cols[k]
            for k in _Y_CANDIDATES
            if k in lower_cols and pd.api.types.is_numeric_dtype(sub_df[lower_cols[k]])
        ),
        None,
    )

    direct_ids = np.zeros(n_rows, dtype=np.int64)
    xs = np.empty(0, dtype=np.float64)
    ys = np.empty(0, dtype=np.float64)
    has_coords = x_col is not None and y_col is not None
    h, w = int(mask_arr.shape[0]), int(mask_arr.shape[1])
    if has_coords:
        xs = pd.to_numeric(sub_df[x_col], errors="coerce").to_numpy(dtype=np.float64)
        ys = pd.to_numeric(sub_df[y_col], errors="coerce").to_numpy(dtype=np.float64)
        finite_xy = np.isfinite(xs) & np.isfinite(ys)
        if np.any(finite_xy):
            ix = np.rint(xs[finite_xy]).astype(np.int64)
            iy = np.rint(ys[finite_xy]).astype(np.int64)
            in_bounds = (iy >= 0) & (iy < h) & (ix >= 0) & (ix < w)
            valid_idx = np.flatnonzero(finite_xy)[in_bounds]
            if valid_idx.size > 0:
                direct_ids[valid_idx] = mask_arr[iy[in_bounds], ix[in_bounds]].astype(np.int64)

    for id_cand in _ID_CANDIDATES:
        if id_cand not in sub_df.columns:
            continue
        vals = pd.to_numeric(sub_df[id_cand], errors="coerce").to_numpy(dtype=np.float64)
        pos_valid = np.isfinite(vals) & (vals > 0)
        if not np.any(pos_valid):
            continue
        int_vals = np.where(pos_valid, np.rint(vals).astype(np.int64), 0)
        pos_ints = int_vals[pos_valid]
        overlap = sum(1 for v in pos_ints.tolist() if v in pos_mask_set) / len(pos_ints)
        if overlap <= 0.50:
            continue
        if id_cand == "cell_id" and has_coords and np.sum(direct_ids > 0) > 0.50 * n_rows:
            coord_agree = int(np.sum((int_vals == direct_ids) & (direct_ids > 0)))
            if coord_agree <= 0.10 * n_rows:
                continue
        return int_vals

    if not has_coords:
        if n_rows == pos_mask_ids.size:
            return pos_mask_ids.copy()
        return np.zeros(n_rows, dtype=np.int64)

    resolved = direct_ids.copy()
    for i in np.flatnonzero(resolved <= 0).tolist():
        if not (np.isfinite(xs[i]) and np.isfinite(ys[i])):
            continue
        ix = int(round(float(xs[i])))
        iy = int(round(float(ys[i])))
        y0, y1 = max(0, iy - 6), min(h, iy + 7)
        x0, x1 = max(0, ix - 6), min(w, ix + 7)
        if y1 <= y0 or x1 <= x0:
            continue
        ys_rel, xs_rel = np.nonzero(mask_arr[y0:y1, x0:x1] > 0)
        if ys_rel.size > 0:
            yy = (ys_rel + y0).astype(np.float64)
            xx = (xs_rel + x0).astype(np.float64)
            d2 = (yy - float(ys[i])) ** 2 + (xx - float(xs[i])) ** 2
            min_idx = int(np.argmin(d2))
            if d2[min_idx] <= 36.0 + 1e-9:
                resolved[i] = int(mask_arr[int(yy[min_idx]), int(xx[min_idx])])

    pos_hits = resolved[resolved > 0]
    needs_1to1 = (pos_hits.size < n_rows) or (np.unique(pos_hits).size < n_rows)
    if needs_1to1 and n_rows == pos_mask_ids.size:
        props = regionprops_table(mask_arr.astype(np.int32), properties=("label", "centroid"))
        centroid_map = {
            int(lbl): (float(cx), float(cy))
            for lbl, cy, cx in zip(props["label"], props["centroid-0"], props["centroid-1"])
        }
        id_to_rows: Dict[int, List[int]] = {}
        for row_i, mid in enumerate(resolved.tolist()):
            if mid > 0:
                id_to_rows.setdefault(int(mid), []).append(row_i)
        for mid, row_list in id_to_rows.items():
            if len(row_list) <= 1:
                continue
            cx_m, cy_m = centroid_map.get(mid, (0.0, 0.0))
            best_row = min(
                row_list,
                key=lambda r: (
                    (float(xs[r]) - cx_m) ** 2 + (float(ys[r]) - cy_m) ** 2
                    if (np.isfinite(xs[r]) and np.isfinite(ys[r]))
                    else float("inf")
                ),
            )
            for r in row_list:
                if r != best_row:
                    resolved[r] = 0

        assigned = {int(v) for v in resolved.tolist() if v > 0}
        unused_ids = [int(mid) for mid in pos_mask_ids.tolist() if int(mid) not in assigned]
        unmatched_rows = np.flatnonzero(resolved <= 0)
        if unmatched_rows.size > 0 and unmatched_rows.size == len(unused_ids):
            row_xy = np.column_stack(
                (
                    np.nan_to_num(xs[unmatched_rows], nan=0.0),
                    np.nan_to_num(ys[unmatched_rows], nan=0.0),
                )
            )
            mask_xy = np.asarray(
                [centroid_map.get(mid, (0.0, 0.0)) for mid in unused_ids],
                dtype=np.float64,
            )
            cost = (
                (row_xy[:, None, 0] - mask_xy[None, :, 0]) ** 2
                + (row_xy[:, None, 1] - mask_xy[None, :, 1]) ** 2
            )
            r_ind, c_ind = linear_sum_assignment(cost)
            unused_arr = np.asarray(unused_ids, dtype=np.int64)
            resolved[unmatched_rows[r_ind]] = unused_arr[c_ind]

    return resolved


def get_block_specs(
    data_dir: Path,
    output_root: Optional[Path] = None,
) -> Dict[str, BlockSpec]:
    """Build ``BlockSpec`` definitions for TMA Blocks A, B, and C."""
    d_dir = Path(data_dir).expanduser().resolve()
    out_base = Path(output_root).expanduser().resolve() if output_root else d_dir / "multi_block_abc"
    return {
        "A": BlockSpec(
            block="A",
            workbook_name="AOneCytoNoOverlap.xlsx",
            channel_xlsx=d_dir / "ES_TMA_BlockA_ChannelList.xlsx",
            image_dir=d_dir / "A1_OnetoManyCytoNooverlap",
            out_dir=out_base / "block_A",
        ),
        "B": BlockSpec(
            block="B",
            workbook_name="BOneCytoNoOverlap.xlsx",
            channel_xlsx=d_dir / "ES_TMA_BlockBC_ChannelList.xlsx",
            image_dir=d_dir / "B1_OnetoManyCytoNooverlap",
            out_dir=out_base / "block_B",
        ),
        "C": BlockSpec(
            block="C",
            workbook_name="COneCytoNoOverlap.xlsx",
            channel_xlsx=d_dir / "ES_TMA_BlockBC_ChannelList.xlsx",
            image_dir=d_dir / "C1_OnetoManyCytoNooverlap",
            out_dir=out_base / "block_C",
        ),
    }


def load_upstream_benchmark_summaries(benchmarks_dir: Path) -> Dict[str, Any]:
    """Load verified upstream benchmark summaries from ``IRIS_Benchmarks`` JSONs."""
    b_dir = Path(benchmarks_dir).expanduser().resolve()
    req = {
        "maps": b_dir / "maps" / "results" / "maps_reproduction_metrics.json",
        "stellar": b_dir / "stellar" / "results" / "stellar_reproduction_summary.json",
        "stellar_eq": b_dir / "stellar" / "results" / "equivalence_verification.json",
        "cs": b_dir / "cellsighter" / "results" / "reproduction_metrics.json",
        "astir": b_dir / "astir" / "results" / "reproduction_metrics.json",
        "nimbus": b_dir / "nimbus" / "results" / "summary_metrics.json",
    }
    if not all(p.exists() for p in req.values()):
        return {k: {} for k in ("astir", "maps", "stellar", "cellsighter", "nimbus")}

    maps_j = load_json(req["maps"])
    stellar_j = load_json(req["stellar"])
    stellar_eq = load_json(req["stellar_eq"])
    cs_j = load_json(req["cs"])
    astir_j = load_json(req["astir"])
    nimbus_j = load_json(req["nimbus"])

    astir_keep = (
        "n_samples",
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "weighted_f1",
        "cohens_kappa",
    )
    maps_keep = astir_keep + ("roc_auc_macro",)
    cs_keep = maps_keep + ("log_loss",)

    return {
        "astir": {
            "dataset": astir_j["dataset"],
            "n_cells": astir_j["n_cells"],
            "vignette_proportion_pearson_r": astir_j["vignette_proportion_pearson_r"],
            "official_vs_iris_concordance_t05": astir_j["official_vs_iris_concordance"][
                "threshold_0_5"
            ],
            "official_vs_iris_concordance_t07": astir_j["official_vs_iris_concordance"][
                "threshold_0_7"
            ],
            "posterior_pearson_r": astir_j["official_vs_iris_concordance"]["posterior_pearson_r"],
            "posterior_spearman_rho": astir_j["official_vs_iris_concordance"][
                "posterior_spearman_rho"
            ],
            "posterior_mae": astir_j["official_vs_iris_concordance"]["posterior_mae"],
            "jackson_coarse_assigned_iris": {
                k: v
                for k, v in astir_j["jackson_ground_truth_eval"]["coarse_assigned_only"].items()
                if k in astir_keep
            },
            "jackson_coarse_assigned_official": {
                k: v
                for k, v in astir_j["jackson_ground_truth_eval"][
                    "official_coarse_assigned_only"
                ].items()
                if k in astir_keep
            },
            "jackson_coarse_non_unclear_iris": {
                k: v
                for k, v in astir_j["jackson_ground_truth_eval"]["coarse_all_non_unclear"].items()
                if k in astir_keep
            },
        },
        "maps": {
            "cHL_CODEX_official_5fold": {
                "n_cells": maps_j["datasets"]["cHL_CODEX"]["n_cells_evaluated_oof"],
                "mean_accuracy": maps_j["datasets"]["cHL_CODEX"]["official_5fold_checkpoints"][
                    "mean_accuracy"
                ],
                "mean_macro_f1": maps_j["datasets"]["cHL_CODEX"]["official_5fold_checkpoints"][
                    "mean_macro_f1"
                ],
                "std_macro_f1": maps_j["datasets"]["cHL_CODEX"]["official_5fold_checkpoints"][
                    "std_macro_f1"
                ],
                "pooled_roc_auc_macro": maps_j["datasets"]["cHL_CODEX"][
                    "official_5fold_checkpoints"
                ]["pooled_oof"]["roc_auc_macro"],
            },
            "cHL_CODEX_fresh_fold0": {
                k: v
                for k, v in maps_j["datasets"]["cHL_CODEX"]["iris_fresh_trained_fold0"][
                    "evaluation"
                ].items()
                if k in maps_keep
            },
            "cHL2_MIBI_official_5fold": {
                "n_cells": maps_j["datasets"]["cHL2_MIBI"]["n_cells_evaluated_oof"],
                "mean_accuracy": maps_j["datasets"]["cHL2_MIBI"]["official_5fold_checkpoints"][
                    "mean_accuracy"
                ],
                "mean_macro_f1": maps_j["datasets"]["cHL2_MIBI"]["official_5fold_checkpoints"][
                    "mean_macro_f1"
                ],
                "std_macro_f1": maps_j["datasets"]["cHL2_MIBI"]["official_5fold_checkpoints"][
                    "std_macro_f1"
                ],
                "pooled_roc_auc_macro": maps_j["datasets"]["cHL2_MIBI"][
                    "official_5fold_checkpoints"
                ]["pooled_oof"]["roc_auc_macro"],
            },
            "cHL2_MIBI_fresh_fold0": {
                k: v
                for k, v in maps_j["datasets"]["cHL2_MIBI"]["iris_fresh_trained_fold0"][
                    "evaluation"
                ].items()
                if k in maps_keep
            },
        },
        "stellar": {
            "equivalence_verification": stellar_eq,
            "tonsil_to_be": {
                k: v
                for k, v in stellar_j["benchmarks"]["tonsil_to_barretts_esophagus"].items()
                if k != "novel_hungarian_mapping"
            },
            "hubmap_b004_cross_region": stellar_j["benchmarks"]["hubmap_b004_colon_cross_region"],
            "hubmap_b004_to_b005": stellar_j["benchmarks"]["hubmap_b004_to_b005_colon_transfer"],
        },
        "cellsighter": {
            "dataset_doi": cs_j["dataset_doi"],
            "n_test_cells": cs_j["n_test_cells"],
            "config": cs_j["config"],
            "published_paper_reference": cs_j["published_paper_reference"],
            "metrics": {k: v for k, v in cs_j["metrics"].items() if k in cs_keep},
        },
        "nimbus": {
            "checkpoint": Path(str(nimbus_j.get("checkpoint", "V1.pt"))).name,
            "datasets_evaluated": nimbus_j["datasets_evaluated"],
            "published_paper": nimbus_j["published_paper"],
            "overall_pooled": nimbus_j["overall_pooled"],
            "per_marker_macro": nimbus_j["per_marker_macro"],
            "iris_evaluation": nimbus_j["iris_evaluation"],
        },
    }


def load_block_raw_df(
    spec: BlockSpec,
    data_dir: Path,
    backup_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """Idempotently load the pristine 29-column cohort DataFrame for a block."""
    d_dir = Path(data_dir).expanduser().resolve()
    b_dir = (
        Path(backup_dir).expanduser().resolve()
        if backup_dir is not None
        else d_dir / "multi_block_abc" / "original_backups"
    )
    backup_xlsx = b_dir / spec.workbook_name
    fallback_backup = d_dir / "multi_block_abc" / "original_backups" / spec.workbook_name
    src_xlsx = d_dir / spec.workbook_name
    if backup_xlsx.exists():
        log_msg(f"Block {spec.block}: loading pristine backup {backup_xlsx}")
        df = pd.read_excel(backup_xlsx, sheet_name="Sheet1")
    elif fallback_backup.exists():
        log_msg(f"Block {spec.block}: loading pristine backup {fallback_backup}")
        df = pd.read_excel(fallback_backup, sheet_name="Sheet1")
    else:
        log_msg(f"Block {spec.block}: loading source workbook {src_xlsx}")
        df = pd.read_excel(src_xlsx, sheet_name="Sheet1")
        drop_cols = [c for c in APPENDED_COLS if c in df.columns]
        if drop_cols:
            log_msg(f"Block {spec.block}: dropping previously appended columns {drop_cols}")
            df = df.drop(columns=drop_cols)

    assert len(df.columns) == ORIGINAL_COL_COUNT, (
        f"Expected {ORIGINAL_COL_COUNT} original columns in {spec.workbook_name}, "
        f"got {len(df.columns)}: {list(df.columns)}"
    )
    return df


def compute_cohort_marker_z(
    df: pd.DataFrame,
    markers: Sequence[str],
    cofactor: float = 5.0,
) -> pd.DataFrame:
    """Compute ``arcsinh(clip(x, 0) / cofactor)`` per-marker Z-scores across the cohort."""
    raw = df[list(markers)].apply(pd.to_numeric, errors="coerce").fillna(0.0).clip(lower=0.0)
    asinh = np.arcsinh(raw.to_numpy(dtype=np.float64) / float(cofactor))
    mean = asinh.mean(axis=0, keepdims=True)
    std_raw = asinh.std(axis=0, keepdims=True)
    std = np.where(std_raw > 1e-8, std_raw, 1.0)
    z = (asinh - mean) / std
    return pd.DataFrame(z, index=df.index, columns=list(markers))


def compute_group_kfold_splits(
    df: pd.DataFrame,
    imaged_mask: np.ndarray,
    block_name: str,
) -> Dict[str, Any]:
    """Compute deterministic 5-fold core-disjoint ``GroupKFold`` splits."""
    gkf = GroupKFold(n_splits=5)
    folds_all: List[Tuple[np.ndarray, np.ndarray]] = [
        (tr_idx, te_idx)
        for tr_idx, te_idx in gkf.split(
            df, df["GROUP"].fillna("Unassigned").astype(str), df["file"]
        )
    ]

    train_cores_im_f0: List[str] = []
    if block_name == "A":
        df_im_all = df[imaged_mask].reset_index(drop=True)
        tr_im0, te_im0 = next(
            GroupKFold(n_splits=5).split(
                df_im_all, df_im_all["GROUP"].fillna("Unassigned").astype(str), df_im_all["file"]
            )
        )
        train_cores_im_f0 = sorted(df_im_all.iloc[tr_im0]["file"].astype(str).unique().tolist())
        fold0_test_cores = sorted(df_im_all.iloc[te_im0]["file"].astype(str).unique().tolist())
    else:
        _, te0 = folds_all[0]
        fold0_test_cores = sorted(df.iloc[te0]["file"].astype(str).unique().tolist())

    fold0_test_mask = df["file"].astype(str).isin(set(fold0_test_cores)).to_numpy()
    return {
        "folds_all": folds_all,
        "fold0_test_cores": fold0_test_cores,
        "fold0_test_mask": fold0_test_mask,
        "train_cores_im_f0": train_cores_im_f0,
    }


def load_block_context(
    spec: BlockSpec,
    prior_df: pd.DataFrame,
    data_dir: Path,
    backup_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Load block cohort, 17-channel order, imaged mask, and deterministic 5-fold splits."""
    df = load_block_raw_df(spec, data_dir=data_dir, backup_dir=backup_dir)
    ch_names_17 = pd.read_excel(spec.channel_xlsx)["markers"].astype(str).tolist()
    assert len(ch_names_17) == 17, (
        f"Expected 17 channels in {spec.channel_xlsx}, got {len(ch_names_17)}"
    )
    assert list(df.columns[4:21]) == ch_names_17, (
        f"Block {spec.block} column[4:21] {list(df.columns[4:21])} != {ch_names_17}"
    )

    df["cell_id"] = np.arange(len(df), dtype=np.int64)
    bio_14_markers = [c for c in ch_names_17 if c not in TECH_CHANNELS]
    lineage_classes = [str(c) for c in prior_df.index]

    cores_imaged = sorted(
        p.name.replace("_image.tiff", "") for p in spec.image_dir.glob("*_image.tiff")
    )
    imaged_mask = df["file"].astype(str).isin(set(cores_imaged)).to_numpy()
    splits = compute_group_kfold_splits(df, imaged_mask, spec.block)
    z_df = compute_cohort_marker_z(df, bio_14_markers, cofactor=5.0)

    n_cores = int(df["file"].nunique())
    n_lin = int(df["GROUP"].isin(lineage_classes).sum())
    log_msg(
        f"Block {spec.block} ready: {len(df):,} rows, {n_cores} cores, "
        f"{n_lin:,} lineage cells across {len(lineage_classes)} classes, "
        f"{len(cores_imaged)}/{n_cores} imaged cores ({int(imaged_mask.sum()):,} cells)."
    )
    return {
        "spec": spec,
        "df": df,
        "z_df": z_df,
        "ch_names_17": ch_names_17,
        "bio_14_markers": bio_14_markers,
        "lineage_classes": lineage_classes,
        "cores_imaged": cores_imaged,
        "imaged_mask": imaged_mask,
        "folds_all": splits["folds_all"],
        "fold0_test_cores": splits["fold0_test_cores"],
        "fold0_test_mask": splits["fold0_test_mask"],
        "train_cores_im_f0": splits["train_cores_im_f0"],
        "n_cores": n_cores,
    }


def verify_block_channel_order(
    spec: BlockSpec,
    df: pd.DataFrame,
    ch_names_17: Sequence[str],
    cores_imaged: Sequence[str],
) -> Dict[str, Any]:
    """Verify ``df.columns[4:21]`` and empirical 17-channel TIFF mask-bincount correlations."""
    assert list(df.columns[4:21]) == list(ch_names_17), (
        f"Block {spec.block}: df.columns[4:21] != channel list"
    )
    core0 = cores_imaged[0]
    img17 = tifffile.imread(spec.image_dir / f"{core0}_image.tiff")
    msk2 = tifffile.imread(spec.image_dir / f"{core0}_mask.tiff")
    comb = combine_whole_cell_mask(msk2)
    assert comb is not None, f"Failed to combine whole-cell mask for {core0}"
    assert int(img17.shape[0]) == 17, f"Expected 17 channels in {core0}, got {img17.shape}"

    sub = df[df["file"].astype(str) == core0]
    resolved_ids = resolve_fov_mask_ids_for_rows(sub, msk2)
    valid = resolved_ids > 0
    assert np.any(valid), f"No valid mask IDs resolved on first core {core0}"
    valid_ids = resolved_ids[valid]

    flat_m = comb.ravel()
    counts = np.bincount(flat_m)

    tab_cols: Dict[str, np.ndarray] = {}
    for ch in ch_names_17:
        tab_cols[ch] = pd.to_numeric(sub[ch], errors="coerce").to_numpy(dtype=np.float64)[valid]

    per_channel: List[Dict[str, Any]] = []
    min_r = 1.0
    for ch_i, expected_ch in enumerate(ch_names_17):
        sums = np.bincount(flat_m, weights=img17[ch_i].ravel().astype(np.float64))
        means = np.divide(sums, counts, out=np.zeros_like(sums, dtype=np.float64), where=counts > 0)
        tif_vals = means[valid_ids]

        corrs: List[Tuple[float, str]] = []
        for col_name, tab_vals in tab_cols.items():
            if np.std(tif_vals) < 1e-12 or np.std(tab_vals) < 1e-12:
                r = 0.0
            else:
                r = float(np.corrcoef(tif_vals, tab_vals)[0, 1])
                if not np.isfinite(r):
                    r = 0.0
            corrs.append((r, col_name))
        corrs.sort(key=lambda item: item[0], reverse=True)
        top_r, top_col = corrs[0]
        assert top_col == expected_ch, (
            f"Block {spec.block} channel {ch_i} ({expected_ch}) matched {top_col!r} "
            f"(r={top_r:.4f}) instead of {expected_ch!r}"
        )
        assert top_r >= 0.80, (
            f"Block {spec.block} channel {ch_i} ({expected_ch}) Pearson r={top_r:.4f} < 0.80"
        )
        min_r = min(min_r, top_r)
        per_channel.append(
            {
                "channel_index": int(ch_i),
                "channel": expected_ch,
                "top1_match": top_col,
                "pearson_r": float(top_r),
            }
        )

    del img17, msk2, comb
    gc.collect()
    log_msg(
        f"Block {spec.block} empirical TIFF channel check PASSED on {core0} "
        f"(17/17 exact top-1 match, valid={int(valid.sum())}/{len(sub)}, min_r={min_r:.4f})."
    )
    return {
        "core_checked": core0,
        "n_valid_cells": int(valid.sum()),
        "n_total_core_cells": int(len(sub)),
        "min_pearson_r": float(min_r),
        "all_17_exact_top1_match": True,
        "per_channel": per_channel,
    }


def build_lineage_cell_type_panel(
    prior_df: pd.DataFrame,
    prior_path: Optional[Path] = None,
) -> CellTypePanel:
    """Convert ``prior_marker_info`` ``lineage`` DataFrame into a ``CellTypePanel``."""
    rules: List[CellTypeRule] = []
    for ct_name, row in prior_df.iterrows():
        pos_m: List[str] = []
        neg_m: List[str] = []
        for col, val in row.items():
            if pd.isna(val) or not np.isfinite(float(val)):
                continue
            if float(val) >= 0.5:
                pos_m.append(str(col).strip())
            else:
                neg_m.append(str(col).strip())
        if pos_m:
            rules.append(
                CellTypeRule(
                    cell_type=str(ct_name).strip(),
                    markers_positive=pos_m,
                    markers_negative=neg_m,
                )
            )
    return CellTypePanel(rules=rules, panel_file=prior_path)


def evaluate_lineage_subset(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    lineage_classes: Sequence[str],
    probs_df: Optional[pd.DataFrame] = None,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Evaluate predictions across the 12 canonical lineage classes."""
    ev: EvaluationResult = evaluate_predictions(
        y_true, y_pred, y_prob=probs_df, labels=list(lineage_classes)
    )
    observed_classes = sorted(set(str(v) for v in y_true))
    assigned_mask = np.isin(y_pred, list(lineage_classes))
    assigned_frac = float(np.mean(assigned_mask)) if len(y_pred) > 0 else 0.0
    assigned_acc = (
        float(np.mean(y_true[assigned_mask] == y_pred[assigned_mask]))
        if np.any(assigned_mask)
        else 0.0
    )
    non_lineage_pred_counts = {
        str(lbl): int(cnt)
        for lbl, cnt in pd.Series(y_pred).value_counts().items()
        if str(lbl) not in set(lineage_classes)
    }

    summary = {
        "n_eval": int(ev.n_samples),
        "n_observed_classes": int(len(observed_classes)),
        "accuracy": float(ev.accuracy),
        "balanced_accuracy": float(ev.balanced_accuracy),
        "macro_f1": float(ev.macro_f1),
        "macro_f1_12cls": float(ev.macro_f1),
        "weighted_f1": float(ev.weighted_f1),
        "cohens_kappa": float(ev.cohens_kappa),
        "log_loss": ev.log_loss,
        "roc_auc_macro": ev.roc_auc_macro,
        "assigned_to_lineage_fraction": assigned_frac,
        "assigned_only_accuracy": assigned_acc,
        "assigned_only_n": int(np.sum(assigned_mask)),
        "non_lineage_call_counts": non_lineage_pred_counts,
    }
    return summary, ev.per_class_df.copy()


def per_class_dict(per_cls_df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    """Convert per-class metrics DataFrame into a JSON-serializable dictionary."""
    return {
        str(idx): {
            "precision": float(row["precision"]),
            "recall": float(row["recall"]),
            "f1": float(row["f1"]),
            "support": int(row["support"]),
        }
        for idx, row in per_cls_df.iterrows()
    }


def evaluate_unassigned_recovery(
    df_sub: pd.DataFrame,
    z_sub: pd.DataFrame,
    pred_labels: np.ndarray,
    pred_conf: np.ndarray,
    prior_df: pd.DataFrame,
    lineage_classes: Sequence[str],
    group_filter: str = "Unassigned",
) -> Dict[str, Any]:
    """Quantify biological lineage assignment rate and marker coherence on non-lineage cells."""
    if group_filter == "all_non_lineage":
        mask = ~df_sub["GROUP"].isin(lineage_classes).to_numpy()
    elif group_filter == "NaN":
        mask = df_sub["GROUP"].isna().to_numpy()
    else:
        mask = (df_sub["GROUP"].fillna("") == group_filter).to_numpy()

    n_total = int(np.sum(mask))
    if n_total == 0:
        return {"n_total": 0}

    lbls = np.asarray(pred_labels[mask], dtype=object)
    confs = np.asarray(pred_conf[mask], dtype=float)
    z_mat = z_sub.iloc[mask]

    bio_set = set(lineage_classes)
    is_bio = np.array([str(x) in bio_set for x in lbls], dtype=bool)
    n_bio = int(np.sum(is_bio))
    pct_bio = float(100.0 * n_bio / n_total)

    prior_markers = [str(c) for c in prior_df.columns]
    pos_map = {
        ct: [
            m
            for m in prior_markers
            if pd.notna(prior_df.loc[ct, m]) and float(prior_df.loc[ct, m]) >= 0.5
        ]
        for ct in lineage_classes
    }
    neg_map = {
        ct: [
            m
            for m in prior_markers
            if pd.notna(prior_df.loc[ct, m]) and float(prior_df.loc[ct, m]) < 0.5
        ]
        for ct in lineage_classes
    }

    z_np = z_mat[prior_markers].to_numpy(dtype=np.float64)
    col_idx = {m: j for j, m in enumerate(prior_markers)}

    target_zs: List[float] = []
    nontarget_zs: List[float] = []
    per_type_rows: Dict[str, Dict[str, Any]] = {}

    for ct in lineage_classes:
        ct_mask = lbls == ct
        n_ct = int(np.sum(ct_mask))
        if n_ct == 0:
            continue
        p_cols = [col_idx[m] for m in pos_map[ct] if m in col_idx]
        n_cols = [col_idx[m] for m in neg_map[ct] if m in col_idx]
        t_vals = z_np[np.ix_(ct_mask, p_cols)].mean(axis=1) if p_cols else np.zeros(n_ct)
        nt_vals = z_np[np.ix_(ct_mask, n_cols)].mean(axis=1) if n_cols else np.zeros(n_ct)
        target_zs.extend(t_vals.tolist())
        nontarget_zs.extend(nt_vals.tolist())
        per_type_rows[ct] = {
            "count": n_ct,
            "pct_of_subset": float(100.0 * n_ct / n_total),
            "mean_confidence": float(np.nanmean(confs[ct_mask])),
            "mean_target_z": float(np.mean(t_vals)),
            "mean_nontarget_z": float(np.mean(nt_vals)),
            "delta_z": float(np.mean(t_vals - nt_vals)),
        }

    mean_target_z = float(np.mean(target_zs)) if target_zs else None
    mean_nontarget_z = float(np.mean(nontarget_zs)) if nontarget_zs else None
    delta_z = (
        float(mean_target_z - mean_nontarget_z)
        if (mean_target_z is not None and mean_nontarget_z is not None)
        else None
    )
    frac_pos_z_gt_05 = float(np.mean(np.asarray(target_zs) > 0.5)) if target_zs else None
    non_bio_counts = {
        str(k): int(v) for k, v in pd.Series(lbls[~is_bio]).value_counts().items()
    }

    return {
        "n_total": n_total,
        "n_assigned_biological": n_bio,
        "pct_assigned_biological": pct_bio,
        "mean_confidence_assigned": float(np.nanmean(confs[is_bio])) if n_bio > 0 else None,
        "mean_confidence_all": float(np.nanmean(confs)),
        "mean_target_marker_arcsinh_z": mean_target_z,
        "mean_nontarget_marker_arcsinh_z": mean_nontarget_z,
        "marker_coherence_delta_z": delta_z,
        "frac_assigned_target_z_gt_0_5": frac_pos_z_gt_05,
        "non_biological_call_counts": non_bio_counts,
        "per_predicted_type": per_type_rows,
    }


def compute_nan_breakdown(
    df_sub: pd.DataFrame,
    pred_labels: np.ndarray,
) -> Dict[str, Dict[str, int]]:
    """Summarize predicted phenotype distribution inside missing/NaN ``GROUP`` cells."""
    out: Dict[str, Dict[str, int]] = {}
    nan_m = df_sub["GROUP"].isna().to_numpy()
    if np.any(nan_m):
        out["NaN"] = {
            str(k): int(v) for k, v in pd.Series(pred_labels[nan_m]).value_counts().items()
        }
    return out


def compute_nimbus_marker_specificity(
    df_im: pd.DataFrame,
    pos_all: pd.DataFrame,
    prior_df: pd.DataFrame,
    lineage_classes: Sequence[str],
) -> Dict[str, Dict[str, Any]]:
    """Compute per-marker Nimbus positivity AUROC and mean pos/neg separation."""
    is_lin = df_im["GROUP"].isin(lineage_classes).to_numpy()
    grp_lin = df_im.loc[is_lin, "GROUP"].astype(str).to_numpy()
    valid_mask = pos_all.iloc[is_lin].notna().all(axis=1).to_numpy()
    grp_v = grp_lin[valid_mask]
    pos_v = pos_all.iloc[is_lin].iloc[valid_mask]

    out: Dict[str, Dict[str, Any]] = {}
    for marker in prior_df.columns:
        m_str = str(marker)
        if m_str not in pos_v.columns:
            continue
        pos_types = {
            str(ct)
            for ct in prior_df.index
            if pd.notna(prior_df.loc[ct, m_str]) and float(prior_df.loc[ct, m_str]) >= 0.5
        }
        neg_types = {
            str(ct)
            for ct in prior_df.index
            if pd.notna(prior_df.loc[ct, m_str]) and float(prior_df.loc[ct, m_str]) < 0.5
        }
        is_pos_cell = np.isin(grp_v, list(pos_types))
        is_neg_cell = np.isin(grp_v, list(neg_types))
        eval_mask = is_pos_cell | is_neg_cell
        if not (np.any(is_pos_cell) and np.any(is_neg_cell)):
            continue
        y_bin = is_pos_cell[eval_mask].astype(int)
        scores = pos_v[m_str].to_numpy(dtype=np.float64)[eval_mask]
        auroc = float(roc_auc_score(y_bin, scores))
        mean_pos = float(np.mean(scores[y_bin == 1]))
        mean_neg = float(np.mean(scores[y_bin == 0]))
        out[m_str] = {
            "n_pos_cells": int(np.sum(y_bin == 1)),
            "n_neg_cells": int(np.sum(y_bin == 0)),
            "mean_pos_nimbus": mean_pos,
            "mean_neg_nimbus": mean_neg,
            "delta_nimbus": mean_pos - mean_neg,
            "auroc": auroc,
        }
    return out


def load_core_bbox_cropped(
    image_dir: Path,
    core: str,
    pad: int = BBOX_PAD_PX,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load ``(17, H, W)`` image and ``(2, H, W)`` mask cropped to positive mask bbox + pad."""
    img17 = tifffile.imread(image_dir / f"{core}_image.tiff")
    msk2 = tifffile.imread(image_dir / f"{core}_mask.tiff")
    comb = combine_whole_cell_mask(msk2)
    assert comb is not None, f"Failed to combine whole-cell mask for {core}"
    ys, xs = np.nonzero(comb > 0)
    h, w = comb.shape
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(h, int(ys.max()) + 1 + pad)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(w, int(xs.max()) + 1 + pad)
    return img17[:, y0:y1, x0:x1], comb[y0:y1, x0:x1], msk2


def save_method_outputs(
    out_dirs: Sequence[Path],
    method_key: str,
    predictions_df: pd.DataFrame,
    metrics_summary: Dict[str, Any],
    per_class_df: pd.DataFrame,
    *,
    extra_csvs: Optional[Dict[str, pd.DataFrame]] = None,
) -> None:
    """Write predictions CSV, per-class CSV, summary JSON, and optional extra CSVs."""
    for out_dir in out_dirs:
        out_dir.mkdir(parents=True, exist_ok=True)
        predictions_df.to_csv(out_dir / f"{method_key}_predictions.csv", index=False)
        per_class_df.to_csv(out_dir / f"{method_key}_per_class_metrics.csv", index=True)
        write_json(out_dir / f"{method_key}_metrics_summary.json", metrics_summary)
        if extra_csvs:
            for fname, extra_df in extra_csvs.items():
                extra_df.to_csv(out_dir / fname, index=False)
        log_msg(f"Saved {method_key} outputs to {out_dir}")


def _infer_nimbus_core_matrix(
    image_dir: Path,
    core: str,
    sub_df: pd.DataFrame,
    bio_idx: Sequence[int],
    bio_14_names: Sequence[str],
    norm_dict: Dict[str, float],
    model: Any,
    device: str,
) -> Tuple[np.ndarray, int]:
    """Run Nimbus ``V1.pt`` on one bbox-cropped core and map scores onto ``sub_df`` rows."""
    img_c, comb_c, msk2 = load_core_bbox_cropped(image_dir, core, pad=BBOX_PAD_PX)
    out_core = run_nimbus_on_arrays(
        [img_c[list(bio_idx)]],
        [comb_c],
        channel_names=list(bio_14_names),
        fov_names=[core],
        normalization_dict=norm_dict,
        model=model,
        dataset_magnification=20.0,
        model_magnification=10.0,
        input_shape=(1024, 1024),
        batch_size=8,
        test_time_aug=False,
        device=device,
    )
    pos_core = out_core.positivity_df
    pos_lookup = {int(cid): pos_core.loc[cid].to_numpy(dtype=np.float64) for cid in pos_core.index}
    resolved_ids = resolve_fov_mask_ids_for_rows(sub_df, msk2)
    mat = np.full((len(sub_df), len(bio_14_names)), np.nan, dtype=np.float64)
    unmatched = 0
    for r_i, cid in enumerate(resolved_ids.tolist()):
        icid = int(cid)
        if icid > 0 and icid in pos_lookup:
            mat[r_i] = pos_lookup[icid]
        else:
            unmatched += 1
    del img_c, comb_c, msk2, out_core
    return mat, unmatched


def run_nimbus(
    ctx: Dict[str, Any],
    prior_df: pd.DataFrame,
    upstream_summary: Dict[str, Any],
    out_dirs: Sequence[Path],
    *,
    nimbus_ckpt: Path,
    device: str = "auto",
    fresh: bool = False,
    cache_csv: Optional[Path] = None,
    prior_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run Nimbus normalization, 2-core verification or full inference, panel calling, and clustering."""
    spec: BlockSpec = ctx["spec"]
    df: pd.DataFrame = ctx["df"]
    z_df: pd.DataFrame = ctx["z_df"]
    ch_names_17: List[str] = ctx["ch_names_17"]
    lineage_classes: List[str] = ctx["lineage_classes"]
    cores_imaged: List[str] = ctx["cores_imaged"]
    fold0_test_cores: List[str] = ctx["fold0_test_cores"]

    resolved_device = resolve_torch_device(device)
    t0 = time.perf_counter()
    ch_verify = verify_block_channel_order(spec, df, ch_names_17, cores_imaged)

    bio_idx = [i for i, c in enumerate(ch_names_17) if c not in TECH_CHANNELS]
    bio_14_names = [str(ch_names_17[i]) for i in bio_idx]
    pos_cols = [f"nimbus_pos_{ch}" for ch in bio_14_names]

    t_norm0 = time.perf_counter()
    rng = np.random.default_rng(42)
    n_cores = len(cores_imaged)
    subset_indices = (
        rng.choice(list(range(n_cores)), size=min(50, n_cores), replace=False).tolist()
        if n_cores > 50
        else list(range(n_cores))
    )
    per_ch_q: Dict[str, List[float]] = {ch: [] for ch in bio_14_names}
    for idx in subset_indices:
        core = cores_imaged[idx]
        img_c, _, _ = load_core_bbox_cropped(spec.image_dir, core, pad=BBOX_PAD_PX)
        for ci, ch in zip(bio_idx, bio_14_names):
            qv = compute_fov_channel_quantiles(img_c[ci], quantile=0.999)
            if qv is not None:
                per_ch_q[ch].append(qv)
        del img_c
    norm_dict: Dict[str, float] = {
        ch: float(np.mean(vals)) if vals else 1e-8 for ch, vals in per_ch_q.items()
    }
    norm_s = float(time.perf_counter() - t_norm0)
    log_msg(
        f"Block {spec.block} Nimbus norm_dict computed on {len(subset_indices)} cores in {norm_s:.1f}s."
    )

    model_valid, _, _ = load_nimbus_model(str(nimbus_ckpt), padding="valid", device=resolved_device)

    unmatched_count = 0
    verify_cores = list(cores_imaged[:2])
    max_abs_diffs: Dict[str, float] = {}
    verify_passed = False
    overall_max_diff = float("inf")

    if spec.block == "A":
        cached_nimbus_df = (
            pd.read_csv(cache_csv)
            if (not fresh and cache_csv is not None and cache_csv.exists())
            else None
        )
        meta_chunks: List[pd.DataFrame] = []
        for core in cores_imaged:
            sub = df[df["file"].astype(str) == core]
            meta_chunks.append(
                pd.DataFrame(
                    {
                        "file": sub["file"].astype(str).to_numpy(),
                        "voron_x": sub["voron_x"].to_numpy(),
                        "voron_y": sub["voron_y"].to_numpy(),
                        "GROUP": sub["GROUP"].where(sub["GROUP"].notna(), "NaN").astype(str).to_numpy(),
                        "_orig_idx": sub.index.to_numpy(),
                    }
                )
            )
        meta_all = pd.concat(meta_chunks, ignore_index=True)
        orig_idx = meta_all.pop("_orig_idx").to_numpy()

        can_reuse_cache = (
            cached_nimbus_df is not None
            and len(cached_nimbus_df) == len(meta_all)
            and all(c in cached_nimbus_df.columns for c in pos_cols)
            and bool(
                (cached_nimbus_df["file"].astype(str).to_numpy() == meta_all["file"].to_numpy()).all()
            )
            and bool(
                np.allclose(cached_nimbus_df["voron_x"].to_numpy(), meta_all["voron_x"].to_numpy())
            )
            and bool(
                np.allclose(cached_nimbus_df["voron_y"].to_numpy(), meta_all["voron_y"].to_numpy())
            )
        )

        if can_reuse_cache and cached_nimbus_df is not None:
            for core in verify_cores:
                sub = df[df["file"].astype(str) == core]
                live_mat, _ = _infer_nimbus_core_matrix(
                    spec.image_dir,
                    core,
                    sub,
                    bio_idx,
                    bio_14_names,
                    norm_dict,
                    model_valid,
                    resolved_device,
                )
                cached_sub = cached_nimbus_df[cached_nimbus_df["file"].astype(str) == core]
                cached_mat = cached_sub[pos_cols].to_numpy(dtype=np.float64)
                valid_pair = np.isfinite(live_mat) & np.isfinite(cached_mat)
                core_diff = float(np.max(np.abs(live_mat[valid_pair] - cached_mat[valid_pair])))
                max_abs_diffs[core] = core_diff
            overall_max_diff = max(max_abs_diffs.values()) if max_abs_diffs else float("inf")
            verify_passed = overall_max_diff < 1e-4

        if verify_passed and cached_nimbus_df is not None:
            log_msg(
                f"Block A Nimbus 2-core V1.pt check PASSED (max_abs_diff={overall_max_diff:.3e} < 1e-4); "
                f"reusing verified {len(cached_nimbus_df):,}-cell nimbus_pos_* matrix."
            )
            pos_all = pd.DataFrame(
                cached_nimbus_df[pos_cols].to_numpy(dtype=np.float64),
                columns=bio_14_names,
            )
            unmatched_count = int(pos_all.isna().any(axis=1).sum())
            inf_s = 0.0
        else:
            log_msg("Block A Nimbus running 58-core V1.pt inference...")
            t_inf0 = time.perf_counter()
            pos_rows: List[pd.DataFrame] = []
            for idx, core in enumerate(cores_imaged):
                sub = df[df["file"].astype(str) == core]
                mat, core_unmatched = _infer_nimbus_core_matrix(
                    spec.image_dir,
                    core,
                    sub,
                    bio_idx,
                    bio_14_names,
                    norm_dict,
                    model_valid,
                    resolved_device,
                )
                unmatched_count += core_unmatched
                pos_rows.append(pd.DataFrame(mat, columns=bio_14_names))
                if (idx + 1) % 15 == 0 or idx == len(cores_imaged) - 1:
                    log_msg(f"  Block A Nimbus core {idx + 1}/{len(cores_imaged)} ({core})")
            inf_s = float(time.perf_counter() - t_inf0)
            pos_all = pd.concat(pos_rows, ignore_index=True)

            # 2-core repeat determinism check
            pos_mat_tmp = pos_all.to_numpy(dtype=np.float64)
            model_rep, _, _ = load_nimbus_model(
                str(nimbus_ckpt), padding="valid", device=resolved_device
            )
            row_cursor = 0
            core_offsets: Dict[str, Tuple[int, int]] = {}
            for core in cores_imaged:
                n_c = int((df["file"].astype(str) == core).sum())
                core_offsets[core] = (row_cursor, row_cursor + n_c)
                row_cursor += n_c
            for core in verify_cores:
                sub = df[df["file"].astype(str) == core]
                rep_mat, _ = _infer_nimbus_core_matrix(
                    spec.image_dir,
                    core,
                    sub,
                    bio_idx,
                    bio_14_names,
                    norm_dict,
                    model_rep,
                    resolved_device,
                )
                s_i, e_i = core_offsets[core]
                orig_mat = pos_mat_tmp[s_i:e_i]
                valid_pair = np.isfinite(rep_mat) & np.isfinite(orig_mat)
                max_abs_diffs[core] = float(np.max(np.abs(rep_mat[valid_pair] - orig_mat[valid_pair])))
            del model_rep
            overall_max_diff = max(max_abs_diffs.values()) if max_abs_diffs else float("inf")
            verify_passed = overall_max_diff < 1e-4

        del cached_nimbus_df
    else:
        assert len(cores_imaged) == ctx["n_cores"], (
            f"Expected all {ctx['n_cores']} cores imaged in Block {spec.block}, "
            f"found {len(cores_imaged)}"
        )
        t_inf0 = time.perf_counter()
        pos_mat = np.full((len(df), len(bio_14_names)), np.nan, dtype=np.float64)
        file_arr = df["file"].astype(str).to_numpy()

        for idx, core in enumerate(cores_imaged):
            tc0 = time.perf_counter()
            sub_idx = np.flatnonzero(file_arr == core)
            sub = df.iloc[sub_idx]
            mat, core_unmatched = _infer_nimbus_core_matrix(
                spec.image_dir,
                core,
                sub,
                bio_idx,
                bio_14_names,
                norm_dict,
                model_valid,
                resolved_device,
            )
            unmatched_count += core_unmatched
            pos_mat[sub_idx] = mat
            if (idx + 1) % 10 == 0 or idx == len(cores_imaged) - 1:
                log_msg(
                    f"  Block {spec.block} Nimbus core {idx + 1}/{len(cores_imaged)} ({core}) "
                    f"in {time.perf_counter() - tc0:.1f}s"
                )
        inf_s = float(time.perf_counter() - t_inf0)

        model_rep, _, _ = load_nimbus_model(
            str(nimbus_ckpt), padding="valid", device=resolved_device
        )
        for core in verify_cores:
            sub_idx = np.flatnonzero(file_arr == core)
            sub = df.iloc[sub_idx]
            rep_mat, _ = _infer_nimbus_core_matrix(
                spec.image_dir,
                core,
                sub,
                bio_idx,
                bio_14_names,
                norm_dict,
                model_rep,
                resolved_device,
            )
            orig_mat = pos_mat[sub_idx]
            valid_pair = np.isfinite(rep_mat) & np.isfinite(orig_mat)
            max_abs_diffs[core] = float(np.max(np.abs(rep_mat[valid_pair] - orig_mat[valid_pair])))
        del model_rep

        overall_max_diff = max(max_abs_diffs.values()) if max_abs_diffs else float("inf")
        assert overall_max_diff < 1e-4, (
            f"Block {spec.block} Nimbus 2-core repeat determinism failed: {overall_max_diff:.3e}"
        )
        verify_passed = True
        log_msg(
            f"Block {spec.block} Nimbus 2-core repeat check PASSED "
            f"(max_abs_diff={overall_max_diff:.3e} < 1e-4)."
        )

        pos_all = pd.DataFrame(pos_mat, columns=bio_14_names)
        meta_all = pd.DataFrame(
            {
                "file": df["file"].astype(str).to_numpy(),
                "voron_x": df["voron_x"].to_numpy(),
                "voron_y": df["voron_y"].to_numpy(),
                "GROUP": df["GROUP"].where(df["GROUP"].notna(), "NaN").astype(str).to_numpy(),
            }
        )
        orig_idx = df.index.to_numpy()

    del model_valid
    clear_torch_cache()

    valid_mask = pos_all.notna().all(axis=1).to_numpy()
    pos_valid = pos_all.loc[valid_mask].copy()
    pos_valid.index = pd.Index(np.arange(1, len(pos_valid) + 1), name="ObjectNumber")

    lineage_panel = build_lineage_cell_type_panel(prior_df, prior_path=prior_path)
    nimbus_adapter = NimbusPhenotyper(
        checkpoint=str(nimbus_ckpt),
        dataset_magnification=20.0,
        test_time_aug=False,
        positive_threshold=0.5,
    )
    t_panel0 = time.perf_counter()
    res_panel = nimbus_adapter.predict(
        positivity_df=pos_valid,
        cell_type_panel=lineage_panel,
        positive_threshold=0.5,
    )
    panel_s = float(time.perf_counter() - t_panel0)

    t_clust0 = time.perf_counter()
    res_clust = nimbus_adapter.predict(
        positivity_df=pos_valid,
        cell_type_panel=None,
        clustering_method="consensus",
        max_k=20,
    )
    clust_s = float(time.perf_counter() - t_clust0)

    n_imaged = len(meta_all)
    panel_labels = np.full(n_imaged, "Unassigned", dtype=object)
    panel_confs = np.zeros(n_imaged, dtype=float)
    clust_labels = np.full(n_imaged, "Unassigned", dtype=object)
    clust_confs = np.zeros(n_imaged, dtype=float)

    panel_labels[valid_mask] = res_panel.labels.to_numpy(dtype=object)
    panel_confs[valid_mask] = res_panel.confidence.to_numpy(dtype=float)
    clust_labels[valid_mask] = res_clust.labels.to_numpy(dtype=object)
    clust_confs[valid_mask] = res_clust.confidence.to_numpy(dtype=float)

    df_im = df.loc[orig_idx].reset_index(drop=True)
    z_im = z_df.loc[orig_idx].reset_index(drop=True)
    is_lin_im = df_im["GROUP"].isin(lineage_classes).to_numpy()
    is_f0_im = df_im["file"].astype(str).isin(set(fold0_test_cores)).to_numpy()

    obs_classes = sorted(df_im.loc[is_lin_im, "GROUP"].astype(str).unique().tolist())
    probs_panel_full = np.zeros((n_imaged, len(lineage_classes)), dtype=np.float64)
    if res_panel.probabilities is not None:
        probs_panel_full[valid_mask] = res_panel.probabilities[list(lineage_classes)].to_numpy(
            dtype=np.float64
        )
    probs_panel_df = pd.DataFrame(probs_panel_full, columns=list(lineage_classes))

    eval_imaged, per_cls_imaged = evaluate_lineage_subset(
        df_im.loc[is_lin_im, "GROUP"].astype(str).to_numpy(),
        panel_labels[is_lin_im],
        lineage_classes,
        probs_df=probs_panel_df.loc[is_lin_im, obs_classes],
    )
    m_f0_lin = is_lin_im & is_f0_im
    eval_f0, _ = evaluate_lineage_subset(
        df_im.loc[m_f0_lin, "GROUP"].astype(str).to_numpy(),
        panel_labels[m_f0_lin],
        lineage_classes,
        probs_df=probs_panel_df.loc[m_f0_lin, obs_classes],
    )

    clust_lin_labels = clust_labels[is_lin_im]
    true_lin_labels = df_im.loc[is_lin_im, "GROUP"].astype(str).to_numpy()
    ari = float(adjusted_rand_score(true_lin_labels, clust_lin_labels))
    nmi = float(normalized_mutual_info_score(true_lin_labels, clust_lin_labels))
    n_clusters = int(len(set(clust_labels[valid_mask].tolist())))
    sil_n = min(20000, int(np.sum(valid_mask)))
    sil_rng = np.random.default_rng(42)
    sil_idx = sil_rng.choice(np.flatnonzero(valid_mask), size=sil_n, replace=False)
    sil = (
        float(
            silhouette_score(
                pos_all.iloc[sil_idx].to_numpy(dtype=np.float64), clust_labels[sil_idx]
            )
        )
        if n_clusters >= 2
        else 0.0
    )

    marker_spec = compute_nimbus_marker_specificity(df_im, pos_all, prior_df, lineage_classes)
    unassigned_rec = evaluate_unassigned_recovery(
        df_im, z_im, panel_labels, panel_confs, prior_df, lineage_classes, group_filter="Unassigned"
    )
    non_lin_rec = evaluate_unassigned_recovery(
        df_im,
        z_im,
        panel_labels,
        panel_confs,
        prior_df,
        lineage_classes,
        group_filter="all_non_lineage",
    )
    catchall_brk = compute_nan_breakdown(df_im, panel_labels)

    runtime_s = float(time.perf_counter() - t0)
    eval_scope_str = f"{len(cores_imaged)}_imaged_cores_zero_shot"
    eval_split = np.where(
        is_lin_im, f"zero_shot_{len(cores_imaged)}_imaged_cores", "zero_shot_non_lineage"
    )
    pred_df = pd.DataFrame(
        {
            "file": meta_all["file"],
            "voron_x": meta_all["voron_x"],
            "voron_y": meta_all["voron_y"],
            "GROUP": meta_all["GROUP"],
            "nimbus_label": panel_labels,
            "nimbus_confidence": panel_confs,
            "nimbus_cluster_label": clust_labels,
            "nimbus_cluster_confidence": clust_confs,
            "eval_split": eval_split,
        }
    )
    for ch in bio_14_names:
        pred_df[f"nimbus_pos_{ch}"] = pos_all[ch].to_numpy(dtype=np.float64)

    summary: Dict[str, Any] = {
        "block": spec.block,
        "method": "Nimbus",
        "adapter": "NimbusPhenotyper",
        "iris_benchmarks_reproduced": upstream_summary,
        "channel_order_verification": ch_verify,
        "iris_test_protocol": {
            "eval_scope": eval_scope_str,
            "checkpoint": nimbus_ckpt.name,
            "device": resolved_device,
            "channel_names_17": list(ch_names_17),
            "bio_markers_14_positivity": bio_14_names,
            "n_markers_prior": int(prior_df.shape[1]),
            "n_classes_prior": int(prior_df.shape[0]),
            "dataset_magnification": 20.0,
            "model_magnification": 10.0,
            "input_shape": [1024, 1024],
            "test_time_aug": False,
            "positive_threshold": 0.5,
            "clustering_method": "consensus",
            "max_k": 20,
            "bbox_pad_px": BBOX_PAD_PX,
            "unmatched_mask_rows": int(unmatched_count),
            "norm_s": norm_s,
            "inference_s": inf_s,
            "panel_assign_s": panel_s,
            "consensus_cluster_s": clust_s,
        },
        "live_2core_verification": {
            "checked_cores": verify_cores,
            "per_core_max_abs_diff": max_abs_diffs,
            "max_abs_diff": overall_max_diff,
            "tolerance": 1e-4,
            "passed": bool(verify_passed),
            "reused_cached_147801_positivity": bool(spec.block == "A" and verify_passed and inf_s == 0.0),
        },
        "runtime_s": runtime_s,
        "iris_test_metrics": eval_imaged,
        "matched_imaged_cores_metrics": eval_imaged,
        "matched_fold0_test_cores_metrics": eval_f0,
        "per_class_metrics": per_class_dict(per_cls_imaged),
        "consensus_clustering_summary": {
            "n_clusters": n_clusters,
            "ari_vs_lineage_group": ari,
            "nmi_vs_lineage_group": nmi,
            "silhouette_score_20k_subsample": sil,
            "cluster_counts": {
                str(k): int(v)
                for k, v in pd.Series(clust_labels[valid_mask]).value_counts().items()
            },
        },
        "marker_specificity_vs_prior": marker_spec,
        "mean_marker_positivity": {
            ch: float(np.nanmean(pos_all[ch].to_numpy(dtype=np.float64))) for ch in bio_14_names
        },
        "unassigned_recovery": unassigned_rec,
        "all_non_lineage_recovery": non_lin_rec,
        "catchall_breakdown": catchall_brk,
    }
    if spec.block == "A":
        summary["matched_58_imaged_cores_metrics"] = eval_imaged
        summary["matched_fold0_11_test_cores_metrics"] = eval_f0

    save_method_outputs(out_dirs, "nimbus", pred_df, summary, per_cls_imaged)
    log_msg(
        f"Block {spec.block} Nimbus done in {runtime_s:.1f}s | Acc={eval_imaged['accuracy']:.4f} | "
        f"BalAcc={eval_imaged['balanced_accuracy']:.4f} | "
        f"MacroF1(12)={eval_imaged['macro_f1_12cls']:.4f} | "
        f"Kappa={eval_imaged['cohens_kappa']:.4f} | ARI={ari:.4f}"
    )
    return summary


def run_astir(
    ctx: Dict[str, Any],
    prior_df: pd.DataFrame,
    upstream_summary: Dict[str, Any],
    out_dirs: Sequence[Path],
    *,
    device: str = "auto",
    seed: int = HITL_SEED,
) -> Dict[str, Any]:
    """Run ``ASTIRPhenotyper`` across all block cores with repeat determinism verification."""
    spec: BlockSpec = ctx["spec"]
    df: pd.DataFrame = ctx["df"]
    z_df: pd.DataFrame = ctx["z_df"]
    bio_14_markers: List[str] = ctx["bio_14_markers"]
    lineage_classes: List[str] = ctx["lineage_classes"]
    imaged_mask: np.ndarray = ctx["imaged_mask"]
    fold0_test_mask: np.ndarray = ctx["fold0_test_mask"]
    n_cores: int = ctx["n_cores"]

    astir_device = None if str(device).strip().lower() == "auto" else str(device).strip().lower()
    log_msg(
        f"Block {spec.block}: starting ASTIRPhenotyper ({len(df):,} cells, {n_cores} cores, "
        f"batch_col='file', seed={seed})..."
    )
    df_clean = clean_cell_features(
        df[list(bio_14_markers) + ["file"]].copy(), markers=bio_14_markers, morph_cols=()
    )
    t0 = time.perf_counter()
    model = ASTIRPhenotyper(
        marker_config=prior_df,
        arcsinh_cofactor=5.0,
        threshold=0.5,
        max_epochs=100,
        batch_size=512,
        batch_col="file",
        random_seed=seed,
        device=astir_device,
    )
    res = model.predict(df_clean)
    runtime_s = float(time.perf_counter() - t0)

    t_rep0 = time.perf_counter()
    model_rep = ASTIRPhenotyper(
        marker_config=prior_df,
        arcsinh_cofactor=5.0,
        threshold=0.5,
        max_epochs=100,
        batch_size=512,
        batch_col="file",
        random_seed=seed,
        device=astir_device,
    )
    res_rep = model_rep.predict(df_clean)
    rep_s = float(time.perf_counter() - t_rep0)

    labels = res.labels.to_numpy(dtype=object)
    labels_rep = res_rep.labels.to_numpy(dtype=object)
    det_agree_all = float(np.mean(labels == labels_rep) * 100.0)
    is_lin = df["GROUP"].isin(lineage_classes).to_numpy()
    det_agree_lin = float(np.mean(labels[is_lin] == labels_rep[is_lin]) * 100.0)

    confs = res.confidence.to_numpy(dtype=float)
    probs = res.probabilities
    probs_lin = (
        probs.iloc[is_lin][list(lineage_classes)]
        if probs is not None and all(c in probs.columns for c in lineage_classes)
        else None
    )

    y_true_all = df.loc[is_lin, "GROUP"].astype(str).to_numpy()
    eval_all, per_cls_all = evaluate_lineage_subset(
        y_true_all,
        labels[is_lin],
        lineage_classes,
        probs_df=probs_lin,
    )
    m_im_lin = is_lin & imaged_mask
    eval_imaged, _ = evaluate_lineage_subset(
        df.loc[m_im_lin, "GROUP"].astype(str).to_numpy(),
        labels[m_im_lin],
        lineage_classes,
        probs_df=(
            probs.iloc[m_im_lin][list(lineage_classes)]
            if probs is not None and all(c in probs.columns for c in lineage_classes)
            else None
        ),
    )
    m_f0_lin = is_lin & fold0_test_mask
    eval_f0, _ = evaluate_lineage_subset(
        df.loc[m_f0_lin, "GROUP"].astype(str).to_numpy(),
        labels[m_f0_lin],
        lineage_classes,
        probs_df=(
            probs.iloc[m_f0_lin][list(lineage_classes)]
            if probs is not None and all(c in probs.columns for c in lineage_classes)
            else None
        ),
    )

    unassigned_rec = evaluate_unassigned_recovery(
        df, z_df, labels, confs, prior_df, lineage_classes, group_filter="Unassigned"
    )
    non_lin_rec = evaluate_unassigned_recovery(
        df, z_df, labels, confs, prior_df, lineage_classes, group_filter="all_non_lineage"
    )
    catchall_brk = compute_nan_breakdown(df, labels)

    eval_split = np.where(
        is_lin, f"unsupervised_all_{n_cores}cores", "unsupervised_non_lineage"
    )
    pred_df = pd.DataFrame(
        {
            "file": df["file"].astype(str).to_numpy(),
            "voron_x": df["voron_x"].to_numpy(),
            "voron_y": df["voron_y"].to_numpy(),
            "GROUP": df["GROUP"].where(df["GROUP"].notna(), "NaN").astype(str).to_numpy(),
            "astir_label": labels,
            "astir_confidence": confs,
            "eval_split": eval_split,
        }
    )

    det_dict: Dict[str, Any] = {
        "seed": seed,
        "repeat_runtime_s": rep_s,
        "all_cells_agreement_pct": det_agree_all,
        "lineage_agreement_pct": det_agree_lin,
    }
    if spec.block == "A":
        det_dict["all_163870_agreement_pct"] = det_agree_all
        det_dict["lineage_114948_agreement_pct"] = det_agree_lin

    summary: Dict[str, Any] = {
        "block": spec.block,
        "method": "ASTIR",
        "adapter": "ASTIRPhenotyper",
        "iris_benchmarks_reproduced": upstream_summary,
        "iris_test_protocol": {
            "eval_scope": f"{n_cores}_cores_unsupervised",
            "arcsinh_cofactor": 5.0,
            "threshold": 0.5,
            "max_epochs": 100,
            "batch_size": 512,
            "batch_col": "file",
            "random_seed": seed,
            "n_markers": int(prior_df.shape[1]),
            "n_classes_prior": int(prior_df.shape[0]),
            "n_epochs_actual": int(res.metadata.get("n_epochs_type", 0)),
            "final_elbo_loss": float(res.metadata.get("final_elbo_loss", np.nan)),
            "diagnostics_issues_count": int(res.metadata.get("diagnostics_issues_count", 0)),
        },
        "runtime_s": runtime_s,
        "determinism_check": det_dict,
        "iris_test_metrics": eval_all,
        "matched_imaged_cores_metrics": eval_imaged,
        "matched_fold0_test_cores_metrics": eval_f0,
        "per_class_metrics": per_class_dict(per_cls_all),
        "unassigned_recovery": unassigned_rec,
        "all_non_lineage_recovery": non_lin_rec,
        "catchall_breakdown": catchall_brk,
    }
    if spec.block == "A":
        summary["matched_58_imaged_cores_metrics"] = eval_imaged
        summary["matched_fold0_11_test_cores_metrics"] = eval_f0

    save_method_outputs(out_dirs, "astir", pred_df, summary, per_cls_all)
    log_msg(
        f"Block {spec.block} ASTIR done in {runtime_s:.1f}s (repeat agree={det_agree_all:.2f}%) | "
        f"Acc={eval_all['accuracy']:.4f} | BalAcc={eval_all['balanced_accuracy']:.4f} | "
        f"MacroF1(12)={eval_all['macro_f1_12cls']:.4f} | Kappa={eval_all['cohens_kappa']:.4f}"
    )
    del model, model_rep
    clear_torch_cache()
    return summary


def run_maps(
    ctx: Dict[str, Any],
    prior_df: pd.DataFrame,
    upstream_summary: Dict[str, Any],
    out_dirs: Sequence[Path],
    *,
    device: str = "auto",
) -> Dict[str, Any]:
    """Run 5-fold core-disjoint ``MAPSPhenotyper`` OOF evaluation plus Fold 0 repeat check."""
    spec: BlockSpec = ctx["spec"]
    df: pd.DataFrame = ctx["df"]
    z_df: pd.DataFrame = ctx["z_df"]
    bio_14_markers: List[str] = ctx["bio_14_markers"]
    lineage_classes: List[str] = ctx["lineage_classes"]
    imaged_mask: np.ndarray = ctx["imaged_mask"]
    folds_all: List[Tuple[np.ndarray, np.ndarray]] = ctx["folds_all"]
    fold0_test_mask: np.ndarray = ctx["fold0_test_mask"]
    n_cores: int = ctx["n_cores"]

    log_msg(
        f"Block {spec.block}: starting MAPSPhenotyper 5-fold GroupKFold(n_splits=5) "
        f"across {n_cores} cores (12 classes)..."
    )
    t0 = time.perf_counter()
    feature_cols = list(bio_14_markers) + ["area"]
    is_lin = df["GROUP"].isin(lineage_classes).to_numpy()
    lin_indices = np.flatnonzero(is_lin)

    n_total = len(df)
    all_labels = np.empty(n_total, dtype=object)
    all_confs = np.zeros(n_total, dtype=float)
    all_splits = np.empty(n_total, dtype=object)

    obs_classes = sorted(lineage_classes)
    oof_probs_all = np.zeros((n_total, len(obs_classes)), dtype=np.float64)
    per_fold_metrics: List[Dict[str, Any]] = []
    fold0_te_labels_run1: Optional[np.ndarray] = None

    for fold_idx, (tr_all_idx, te_all_idx) in enumerate(folds_all):
        tf0 = time.perf_counter()
        df_tr_all = df.iloc[tr_all_idx]
        df_te_all = df.iloc[te_all_idx]
        df_tr_lin = df_tr_all[df_tr_all["GROUP"].isin(lineage_classes)].reset_index(drop=True)

        maps = MAPSPhenotyper(
            feature_cols=feature_cols,
            class_names=obs_classes,
            max_epochs=60,
            min_epochs=20,
            patience=15,
            batch_size=256,
            seed=7325111 + fold_idx,
            device=device,
        )
        maps.fit(df_tr_lin, label_col="GROUP")
        pred_te = maps.predict(df_te_all.drop(columns=["GROUP"]))

        lbl_te = pred_te.labels.to_numpy(dtype=object)
        conf_te = pred_te.confidence.to_numpy(dtype=float)
        all_labels[te_all_idx] = lbl_te
        all_confs[te_all_idx] = conf_te

        te_lin_local = df_te_all["GROUP"].isin(lineage_classes).to_numpy()
        all_splits[te_all_idx] = np.where(
            te_lin_local, f"oof_fold_{fold_idx}", f"oof_fold_{fold_idx}_non_lineage"
        )
        if pred_te.probabilities is not None:
            oof_probs_all[te_all_idx] = pred_te.probabilities[obs_classes].to_numpy(
                dtype=np.float64
            )
        if fold_idx == 0:
            fold0_te_labels_run1 = lbl_te.copy()

        fold_ev, _ = evaluate_lineage_subset(
            df_te_all.loc[te_lin_local, "GROUP"].astype(str).to_numpy(),
            lbl_te[te_lin_local],
            lineage_classes,
            probs_df=pd.DataFrame(oof_probs_all[te_all_idx][te_lin_local], columns=obs_classes),
        )
        fold_ev["fold"] = fold_idx
        fold_ev["n_train_cells"] = int(len(df_tr_lin))
        fold_ev["n_train_cores"] = int(df_tr_all["file"].nunique())
        fold_ev["n_test_cores"] = int(df_te_all["file"].nunique())
        fold_ev["epochs_run"] = int(maps.fit_summary_.get("epochs_run", 0))
        fold_ev["elapsed_s"] = float(time.perf_counter() - tf0)
        per_fold_metrics.append(fold_ev)
        log_msg(
            f"  Block {spec.block} MAPS Fold {fold_idx}: n_te_lin={int(te_lin_local.sum())}, "
            f"epochs={fold_ev['epochs_run']}, Acc={fold_ev['accuracy']:.4f}, "
            f"MacroF1(12)={fold_ev['macro_f1_12cls']:.4f} ({fold_ev['elapsed_s']:.1f}s)"
        )
        del maps
        clear_torch_cache()

    runtime_s = float(time.perf_counter() - t0)

    t_rep0 = time.perf_counter()
    tr0, te0 = folds_all[0]
    df_tr0_lin = df.iloc[tr0][df.iloc[tr0]["GROUP"].isin(lineage_classes)].reset_index(drop=True)
    maps_rep = MAPSPhenotyper(
        feature_cols=feature_cols,
        class_names=obs_classes,
        max_epochs=60,
        min_epochs=20,
        patience=15,
        batch_size=256,
        seed=7325111,
        device=device,
    )
    maps_rep.fit(df_tr0_lin, label_col="GROUP")
    pred_rep = maps_rep.predict(df.iloc[te0].drop(columns=["GROUP"]))
    rep_s = float(time.perf_counter() - t_rep0)
    assert fold0_te_labels_run1 is not None
    det_f0_all = float(
        np.mean(fold0_te_labels_run1 == pred_rep.labels.to_numpy(dtype=object)) * 100.0
    )
    te0_lin_m = df.iloc[te0]["GROUP"].isin(lineage_classes).to_numpy()
    det_f0_lin = float(
        np.mean(
            fold0_te_labels_run1[te0_lin_m] == pred_rep.labels.to_numpy(dtype=object)[te0_lin_m]
        )
        * 100.0
    )
    del maps_rep
    clear_torch_cache()

    probs_lin_df = pd.DataFrame(oof_probs_all[lin_indices], columns=obs_classes)
    eval_all, per_cls_all = evaluate_lineage_subset(
        df.loc[is_lin, "GROUP"].astype(str).to_numpy(),
        all_labels[lin_indices],
        lineage_classes,
        probs_df=probs_lin_df,
    )
    m_im_lin = is_lin & imaged_mask
    eval_imaged, _ = evaluate_lineage_subset(
        df.loc[m_im_lin, "GROUP"].astype(str).to_numpy(),
        all_labels[m_im_lin],
        lineage_classes,
        probs_df=pd.DataFrame(oof_probs_all[m_im_lin], columns=obs_classes),
    )
    m_f0_lin = is_lin & fold0_test_mask
    eval_f0, _ = evaluate_lineage_subset(
        df.loc[m_f0_lin, "GROUP"].astype(str).to_numpy(),
        all_labels[m_f0_lin],
        lineage_classes,
        probs_df=pd.DataFrame(oof_probs_all[m_f0_lin], columns=obs_classes),
    )
    unassigned_rec = evaluate_unassigned_recovery(
        df, z_df, all_labels, all_confs, prior_df, lineage_classes, group_filter="Unassigned"
    )
    non_lin_rec = evaluate_unassigned_recovery(
        df, z_df, all_labels, all_confs, prior_df, lineage_classes, group_filter="all_non_lineage"
    )
    catchall_brk = compute_nan_breakdown(df, all_labels)

    pred_df = pd.DataFrame(
        {
            "file": df["file"].astype(str).to_numpy(),
            "voron_x": df["voron_x"].to_numpy(),
            "voron_y": df["voron_y"].to_numpy(),
            "GROUP": df["GROUP"].where(df["GROUP"].notna(), "NaN").astype(str).to_numpy(),
            "maps_label": all_labels,
            "maps_confidence": all_confs,
            "eval_split": all_splits,
        }
    )

    summary: Dict[str, Any] = {
        "block": spec.block,
        "method": "MAPS",
        "adapter": "MAPSPhenotyper",
        "iris_benchmarks_reproduced": upstream_summary,
        "iris_test_protocol": {
            "eval_scope": f"{n_cores}_cores_5fold_group_oof",
            "cv_splitter": "GroupKFold(n_splits=5, group='file')",
            "feature_cols": feature_cols,
            "excluded_leak_cols": list(EXCLUDED_LEAK_COLS),
            "max_epochs": 60,
            "min_epochs": 20,
            "patience": 15,
            "batch_size": 256,
            "non_lineage_prediction_mode": "strict_oof_per_fold",
        },
        "runtime_s": runtime_s,
        "determinism_check": {
            "fold": 0,
            "seed": 7325111,
            "repeat_runtime_s": rep_s,
            "fold0_all_cells_agreement_pct": det_f0_all,
            "fold0_lineage_agreement_pct": det_f0_lin,
        },
        "per_fold_metrics": per_fold_metrics,
        "iris_test_metrics": eval_all,
        "matched_imaged_cores_metrics": eval_imaged,
        "matched_fold0_test_cores_metrics": eval_f0,
        "per_class_metrics": per_class_dict(per_cls_all),
        "unassigned_recovery": unassigned_rec,
        "all_non_lineage_recovery": non_lin_rec,
        "catchall_breakdown": catchall_brk,
    }
    if spec.block == "A":
        summary["matched_58_imaged_cores_metrics"] = eval_imaged
        summary["matched_fold0_11_test_cores_metrics"] = eval_f0

    save_method_outputs(out_dirs, "maps", pred_df, summary, per_cls_all)
    log_msg(
        f"Block {spec.block} MAPS 5-fold OOF done in {runtime_s:.1f}s (Fold0 repeat={det_f0_all:.2f}%) | "
        f"Acc={eval_all['accuracy']:.4f} | BalAcc={eval_all['balanced_accuracy']:.4f} | "
        f"MacroF1(12)={eval_all['macro_f1_12cls']:.4f} | Kappa={eval_all['cohens_kappa']:.4f}"
    )
    return summary


def run_stellar(
    ctx: Dict[str, Any],
    prior_df: pd.DataFrame,
    upstream_summary: Dict[str, Any],
    out_dirs: Sequence[Path],
    *,
    device: str = "auto",
) -> Dict[str, Any]:
    """Run 5-fold core-disjoint ``STELLARPhenotyper`` OOF evaluation plus Fold 0 repeat check."""
    spec: BlockSpec = ctx["spec"]
    df: pd.DataFrame = ctx["df"]
    z_df: pd.DataFrame = ctx["z_df"]
    bio_14_markers: List[str] = ctx["bio_14_markers"]
    lineage_classes: List[str] = ctx["lineage_classes"]
    imaged_mask: np.ndarray = ctx["imaged_mask"]
    folds_all: List[Tuple[np.ndarray, np.ndarray]] = ctx["folds_all"]
    fold0_test_mask: np.ndarray = ctx["fold0_test_mask"]
    n_cores: int = ctx["n_cores"]

    stellar_device = "auto" if str(device).strip().lower() == "auto" else str(device).strip().lower()
    log_msg(
        f"Block {spec.block}: starting STELLARPhenotyper 5-fold GroupKFold(n_splits=5) "
        f"across {n_cores} cores (12 classes)..."
    )
    t0 = time.perf_counter()
    is_lin = df["GROUP"].isin(lineage_classes).to_numpy()
    lin_indices = np.flatnonzero(is_lin)

    n_total = len(df)
    all_labels = np.empty(n_total, dtype=object)
    all_confs = np.zeros(n_total, dtype=float)
    all_splits = np.empty(n_total, dtype=object)
    all_is_novel = np.zeros(n_total, dtype=bool)

    obs_classes = sorted(lineage_classes)
    oof_probs_all = np.zeros((n_total, len(obs_classes)), dtype=np.float64)
    per_fold_metrics: List[Dict[str, Any]] = []
    fold0_te_labels_run1: Optional[np.ndarray] = None

    for fold_idx, (tr_all_idx, te_all_idx) in enumerate(folds_all):
        tf0 = time.perf_counter()
        df_tr_lin = df.iloc[tr_all_idx][
            df.iloc[tr_all_idx]["GROUP"].isin(lineage_classes)
        ].reset_index(drop=True)
        df_te_all = df.iloc[te_all_idx].reset_index(drop=True)

        stellar = STELLARPhenotyper(
            feature_columns=list(bio_14_markers),
            x_col="voron_x",
            y_col="voron_y",
            region_col="file",
            label_col="GROUP",
            distance_thres=50.0,
            epochs=20,
            seed=1 + fold_idx,
            device=stellar_device,
        )
        res_te = stellar.fit_predict(df_tr_lin, df_te_all)

        labels_fold = res_te.labels.to_numpy(dtype=object)
        confs_fold = res_te.confidence.to_numpy(dtype=float)
        novel_fold = (
            res_te.is_novel.to_numpy(dtype=bool)
            if res_te.is_novel is not None
            else np.zeros(len(df_te_all), dtype=bool)
        )
        all_labels[te_all_idx] = labels_fold
        all_confs[te_all_idx] = confs_fold
        all_is_novel[te_all_idx] = novel_fold
        if fold_idx == 0:
            fold0_te_labels_run1 = labels_fold.copy()

        is_te_lin_local = df_te_all["GROUP"].isin(lineage_classes).to_numpy()
        all_splits[te_all_idx] = np.where(
            is_te_lin_local, f"oof_fold_{fold_idx}", f"oof_fold_{fold_idx}_non_lineage"
        )
        if res_te.probabilities is not None:
            oof_probs_all[te_all_idx] = res_te.probabilities[obs_classes].to_numpy(
                dtype=np.float64
            )

        fold_ev, _ = evaluate_lineage_subset(
            df_te_all.loc[is_te_lin_local, "GROUP"].astype(str).to_numpy(),
            labels_fold[is_te_lin_local],
            lineage_classes,
            probs_df=pd.DataFrame(oof_probs_all[te_all_idx][is_te_lin_local], columns=obs_classes),
        )
        fold_ev["fold"] = fold_idx
        fold_ev["n_train_cells"] = int(len(df_tr_lin))
        fold_ev["n_target_all_cells"] = int(len(df_te_all))
        fold_ev["n_test_lineage_cells"] = int(np.sum(is_te_lin_local))
        fold_ev["elapsed_s"] = float(time.perf_counter() - tf0)
        per_fold_metrics.append(fold_ev)
        log_msg(
            f"  Block {spec.block} STELLAR Fold {fold_idx}: n_target={len(df_te_all)}, "
            f"n_lin={int(np.sum(is_te_lin_local))}, Acc={fold_ev['accuracy']:.4f}, "
            f"MacroF1(12)={fold_ev['macro_f1_12cls']:.4f} ({fold_ev['elapsed_s']:.1f}s)"
        )
        del stellar
        clear_torch_cache()

    runtime_s = float(time.perf_counter() - t0)

    t_rep0 = time.perf_counter()
    tr0, te0 = folds_all[0]
    df_tr0_lin = df.iloc[tr0][df.iloc[tr0]["GROUP"].isin(lineage_classes)].reset_index(drop=True)
    df_te0_all = df.iloc[te0].reset_index(drop=True)
    stellar_rep = STELLARPhenotyper(
        feature_columns=list(bio_14_markers),
        x_col="voron_x",
        y_col="voron_y",
        region_col="file",
        label_col="GROUP",
        distance_thres=50.0,
        epochs=20,
        seed=1,
        device=stellar_device,
    )
    res_rep = stellar_rep.fit_predict(df_tr0_lin, df_te0_all)
    rep_s = float(time.perf_counter() - t_rep0)
    assert fold0_te_labels_run1 is not None
    det_f0_all = float(
        np.mean(fold0_te_labels_run1 == res_rep.labels.to_numpy(dtype=object)) * 100.0
    )
    te0_lin_m = df_te0_all["GROUP"].isin(lineage_classes).to_numpy()
    det_f0_lin = float(
        np.mean(
            fold0_te_labels_run1[te0_lin_m] == res_rep.labels.to_numpy(dtype=object)[te0_lin_m]
        )
        * 100.0
    )
    del stellar_rep
    clear_torch_cache()

    probs_lin_df = pd.DataFrame(oof_probs_all[lin_indices], columns=obs_classes)
    eval_all, per_cls_all = evaluate_lineage_subset(
        df.loc[is_lin, "GROUP"].astype(str).to_numpy(),
        all_labels[lin_indices],
        lineage_classes,
        probs_df=probs_lin_df,
    )
    m_im_lin = is_lin & imaged_mask
    eval_imaged, _ = evaluate_lineage_subset(
        df.loc[m_im_lin, "GROUP"].astype(str).to_numpy(),
        all_labels[m_im_lin],
        lineage_classes,
        probs_df=pd.DataFrame(oof_probs_all[m_im_lin], columns=obs_classes),
    )
    m_f0_lin = is_lin & fold0_test_mask
    eval_f0, _ = evaluate_lineage_subset(
        df.loc[m_f0_lin, "GROUP"].astype(str).to_numpy(),
        all_labels[m_f0_lin],
        lineage_classes,
        probs_df=pd.DataFrame(oof_probs_all[m_f0_lin], columns=obs_classes),
    )
    unassigned_rec = evaluate_unassigned_recovery(
        df, z_df, all_labels, all_confs, prior_df, lineage_classes, group_filter="Unassigned"
    )
    non_lin_rec = evaluate_unassigned_recovery(
        df, z_df, all_labels, all_confs, prior_df, lineage_classes, group_filter="all_non_lineage"
    )
    catchall_brk = compute_nan_breakdown(df, all_labels)

    pred_df = pd.DataFrame(
        {
            "file": df["file"].astype(str).to_numpy(),
            "voron_x": df["voron_x"].to_numpy(),
            "voron_y": df["voron_y"].to_numpy(),
            "GROUP": df["GROUP"].where(df["GROUP"].notna(), "NaN").astype(str).to_numpy(),
            "stellar_label": all_labels,
            "stellar_confidence": all_confs,
            "is_novel": all_is_novel,
            "eval_split": all_splits,
        }
    )

    summary: Dict[str, Any] = {
        "block": spec.block,
        "method": "STELLAR",
        "adapter": "STELLARPhenotyper",
        "iris_benchmarks_reproduced": upstream_summary,
        "iris_test_protocol": {
            "eval_scope": f"{n_cores}_cores_5fold_group_oof",
            "cv_splitter": "GroupKFold(n_splits=5, group='file')",
            "feature_columns": list(bio_14_markers),
            "x_col": "voron_x",
            "y_col": "voron_y",
            "region_col": "file",
            "distance_thres": 50.0,
            "epochs": 20,
            "target_graph_mode": "intact_full_core_including_unassigned_neighbors",
        },
        "runtime_s": runtime_s,
        "determinism_check": {
            "fold": 0,
            "seed": 1,
            "repeat_runtime_s": rep_s,
            "fold0_all_cells_agreement_pct": det_f0_all,
            "fold0_lineage_agreement_pct": det_f0_lin,
        },
        "per_fold_metrics": per_fold_metrics,
        "iris_test_metrics": eval_all,
        "matched_imaged_cores_metrics": eval_imaged,
        "matched_fold0_test_cores_metrics": eval_f0,
        "per_class_metrics": per_class_dict(per_cls_all),
        "unassigned_recovery": unassigned_rec,
        "all_non_lineage_recovery": non_lin_rec,
        "catchall_breakdown": catchall_brk,
    }
    if spec.block == "A":
        summary["matched_58_imaged_cores_metrics"] = eval_imaged
        summary["matched_fold0_11_test_cores_metrics"] = eval_f0

    save_method_outputs(out_dirs, "stellar", pred_df, summary, per_cls_all)
    log_msg(
        f"Block {spec.block} STELLAR 5-fold OOF done in {runtime_s:.1f}s "
        f"(Fold0 repeat={det_f0_all:.2f}%) | Acc={eval_all['accuracy']:.4f} | "
        f"BalAcc={eval_all['balanced_accuracy']:.4f} | "
        f"MacroF1(12)={eval_all['macro_f1_12cls']:.4f} | Kappa={eval_all['cohens_kappa']:.4f}"
    )
    return summary


def run_cellsighter_fold0(
    ctx: Dict[str, Any],
    prior_df: pd.DataFrame,
    upstream_summary: Dict[str, Any],
    out_dirs: Sequence[Path],
    *,
    device: str = "auto",
) -> Dict[str, Any]:
    """Run ``CellSighterPhenotyper`` on Block A Fold 0 (47 train -> 11 held-out imaged cores)."""
    spec: BlockSpec = ctx["spec"]
    df: pd.DataFrame = ctx["df"]
    z_df: pd.DataFrame = ctx["z_df"]
    ch_names_17: List[str] = ctx["ch_names_17"]
    lineage_classes: List[str] = ctx["lineage_classes"]
    cores_imaged: List[str] = ctx["cores_imaged"]
    train_cores: List[str] = ctx["train_cores_im_f0"]
    test_cores: List[str] = ctx["fold0_test_cores"]

    resolved_device = resolve_torch_device(device)
    log_msg(
        f"Starting CellSighterPhenotyper Fold 0 holdout ({len(train_cores)} train cores -> "
        f"{len(test_cores)} test cores, {resolved_device}, epochs=15, "
        "samples_per_epoch=8192, 12 classes)..."
    )
    t0 = time.perf_counter()

    tr_imgs: List[np.ndarray] = []
    tr_msks: List[np.ndarray] = []
    tr_lbls: List[Dict[int, str]] = []
    lin_set = set(lineage_classes)

    t_load0 = time.perf_counter()
    for core in train_cores:
        img_c, comb_c, msk2 = load_core_bbox_cropped(spec.image_dir, core, pad=BBOX_PAD_PX)
        sub = df[df["file"].astype(str) == core]
        resolved_ids = resolve_fov_mask_ids_for_rows(sub, msk2)
        lbl_map: Dict[int, str] = {}
        for cid, grp in zip(resolved_ids.tolist(), sub["GROUP"].tolist()):
            if cid > 0 and grp in lin_set:
                lbl_map[int(cid)] = str(grp)
        tr_imgs.append(img_c)
        tr_msks.append(comb_c)
        tr_lbls.append(lbl_map)

    te_data: List[Tuple[str, np.ndarray, np.ndarray, pd.DataFrame, np.ndarray]] = []
    for core in test_cores:
        img_c, comb_c, msk2 = load_core_bbox_cropped(spec.image_dir, core, pad=BBOX_PAD_PX)
        sub = df[df["file"].astype(str) == core].copy()
        resolved_ids = resolve_fov_mask_ids_for_rows(sub, msk2)
        te_data.append((core, img_c, comb_c, sub, resolved_ids))
    load_s = float(time.perf_counter() - t_load0)
    log_msg(f"  Loaded {len(tr_imgs)} train + {len(te_data)} test cropped cores in {load_s:.1f}s")

    obs_classes = sorted(
        df[df["file"].isin(cores_imaged) & df["GROUP"].isin(lineage_classes)]["GROUP"]
        .astype(str)
        .unique()
        .tolist()
    )
    cs = CellSighterPhenotyper(
        class_names=obs_classes,
        channel_names=list(ch_names_17),
        crop_size=64,
        crop_input_size=60,
        epochs=15,
        samples_per_epoch=8192,
        batch_size=128,
        ensemble_size=1,
        blacklist_channels=("TRITC", "Cy5", "DAPI"),
        device=resolved_device,
        verbose=1,
    )
    t_fit0 = time.perf_counter()
    cs.fit(
        images=tr_imgs,
        masks=tr_msks,
        labels=tr_lbls,
        channel_names=list(ch_names_17),
        class_names=obs_classes,
    )
    fit_s = float(time.perf_counter() - t_fit0)

    del tr_imgs, tr_msks, tr_lbls
    gc.collect()

    t_pred0 = time.perf_counter()
    pred_chunks: List[pd.DataFrame] = []
    prob_chunks: List[pd.DataFrame] = []
    uniform_prob = np.full(len(obs_classes), 1.0 / max(1, len(obs_classes)), dtype=np.float64)

    for _core, img_c, comb_c, sub, resolved_ids in te_data:
        res_fov = cs.predict(image=img_c, mask=comb_c, channel_names=list(ch_names_17))
        lbl_lookup = {int(k): str(v) for k, v in res_fov.labels.items()}
        conf_lookup = {int(k): float(v) for k, v in res_fov.confidence.items()}
        prob_lookup = (
            {int(k): row for k, row in res_fov.probabilities.iterrows()}
            if res_fov.probabilities is not None
            else {}
        )

        row_labels: List[str] = []
        row_confs: List[float] = []
        row_probs: List[np.ndarray] = []
        for cid in resolved_ids.tolist():
            icid = int(cid)
            if icid > 0 and icid in lbl_lookup:
                row_labels.append(lbl_lookup[icid])
                row_confs.append(conf_lookup[icid])
                if icid in prob_lookup:
                    row_probs.append(prob_lookup[icid][obs_classes].to_numpy(dtype=np.float64))
                else:
                    row_probs.append(uniform_prob)
            else:
                row_labels.append("Unassigned")
                row_confs.append(0.0)
                row_probs.append(uniform_prob)

        is_sub_lin = sub["GROUP"].isin(lineage_classes).to_numpy()
        split_arr = np.where(is_sub_lin, "holdout_fold_0_test", "holdout_fold_0_non_lineage")
        chunk = pd.DataFrame(
            {
                "file": sub["file"].astype(str).to_numpy(),
                "voron_x": sub["voron_x"].to_numpy(),
                "voron_y": sub["voron_y"].to_numpy(),
                "GROUP": sub["GROUP"].where(sub["GROUP"].notna(), "NaN").astype(str).to_numpy(),
                "cellsighter_label": row_labels,
                "cellsighter_confidence": row_confs,
                "eval_split": split_arr,
                "_orig_idx": sub.index.to_numpy(),
            }
        )
        pred_chunks.append(chunk)
        prob_chunks.append(pd.DataFrame(np.vstack(row_probs), columns=obs_classes))

    pred_s = float(time.perf_counter() - t_pred0)
    runtime_s = float(time.perf_counter() - t0)

    pred_full = pd.concat(pred_chunks, ignore_index=True)
    probs_full = pd.concat(prob_chunks, ignore_index=True)
    orig_idx = pred_full.pop("_orig_idx").to_numpy()

    df_te_sub = df.loc[orig_idx].reset_index(drop=True)
    z_te_sub = z_df.loc[orig_idx].reset_index(drop=True)
    is_lin_te = df_te_sub["GROUP"].isin(lineage_classes).to_numpy()

    eval_f0, per_cls_f0 = evaluate_lineage_subset(
        df_te_sub.loc[is_lin_te, "GROUP"].astype(str).to_numpy(),
        pred_full.loc[is_lin_te, "cellsighter_label"].astype(str).to_numpy(),
        lineage_classes,
        probs_df=probs_full.loc[is_lin_te],
    )
    unassigned_rec = evaluate_unassigned_recovery(
        df_te_sub,
        z_te_sub,
        pred_full["cellsighter_label"].to_numpy(dtype=object),
        pred_full["cellsighter_confidence"].to_numpy(dtype=float),
        prior_df,
        lineage_classes,
        group_filter="Unassigned",
    )
    non_lin_rec = evaluate_unassigned_recovery(
        df_te_sub,
        z_te_sub,
        pred_full["cellsighter_label"].to_numpy(dtype=object),
        pred_full["cellsighter_confidence"].to_numpy(dtype=float),
        prior_df,
        lineage_classes,
        group_filter="all_non_lineage",
    )
    catchall_brk = compute_nan_breakdown(
        df_te_sub, pred_full["cellsighter_label"].to_numpy(dtype=object)
    )

    summary: Dict[str, Any] = {
        "method": "CellSighter",
        "adapter": "CellSighterPhenotyper",
        "iris_benchmarks_reproduced": upstream_summary,
        "iris_test_protocol": {
            "eval_scope": "11_cores_fold0_holdout",
            "cv_splitter": "GroupKFold(n_splits=5, group='file') Fold 0 on 58 imaged cores",
            "n_train_cores": int(len(train_cores)),
            "n_test_cores": int(len(test_cores)),
            "test_cores": list(test_cores),
            "n_test_all_cells": int(len(pred_full)),
            "crop_size": 64,
            "crop_input_size": 60,
            "epochs": 15,
            "samples_per_epoch": 8192,
            "batch_size": 128,
            "ensemble_size": 1,
            "blacklist_channels": ["TRITC", "Cy5", "DAPI"],
            "device": resolved_device,
            "bbox_pad_px": BBOX_PAD_PX,
            "load_s": load_s,
            "fit_s": fit_s,
            "predict_s": pred_s,
            "training_history": cs.trainer.history if cs.trainer else [],
        },
        "runtime_s": runtime_s,
        "iris_test_metrics": eval_f0,
        "matched_fold0_11_test_cores_metrics": eval_f0,
        "per_class_metrics": per_class_dict(per_cls_f0),
        "unassigned_recovery": unassigned_rec,
        "all_non_lineage_recovery": non_lin_rec,
        "catchall_breakdown": catchall_brk,
    }
    save_method_outputs(out_dirs, "cellsighter", pred_full, summary, per_cls_f0)
    log_msg(
        f"CellSighter Fold 0 done in {runtime_s:.1f}s | Acc={eval_f0['accuracy']:.4f} | "
        f"BalAcc={eval_f0['balanced_accuracy']:.4f} | "
        f"MacroF1(12)={eval_f0['macro_f1_12cls']:.4f} | Kappa={eval_f0['cohens_kappa']:.4f}"
    )
    del te_data, cs
    clear_torch_cache()
    return summary


def make_hitl_config(
    optuna_trials: int = OPTUNA_N_TRIALS,
    n_jobs: int = 3,
    seed: int = HITL_SEED,
) -> HITLEnsembleConfig:
    """Create canonical ``HITLEnsembleConfig`` for multi-block evaluations."""
    return HITLEnsembleConfig(
        model_names=("xgboost", "catboost"),
        optuna_n_trials=int(optuna_trials),
        n_jobs=int(n_jobs),
        random_state=int(seed),
        include_morphology=True,
        enable_eb_alignment=True,
        include_prior_features=True,
    )


def _extract_hitl_bio_probs(
    probs_df: Optional[pd.DataFrame],
    lineage_classes: Sequence[str],
) -> np.ndarray:
    n_cls = len(lineage_classes)
    if probs_df is None or probs_df.empty:
        return np.empty((0, n_cls), dtype=np.float64)
    mat = np.zeros((len(probs_df), n_cls), dtype=np.float64)
    for j, cname in enumerate(lineage_classes):
        if cname in probs_df.columns:
            mat[:, j] = probs_df[cname].to_numpy(dtype=np.float64)
    return mat


def _build_prioritized_review_df(
    hitl: HITLEnsemblePhenotyper,
    df_tr: pd.DataFrame,
    df_pred_tr: pd.DataFrame,
    lineage_classes: Sequence[str],
    seed: int = HITL_SEED,
) -> Tuple[pd.DataFrame, List[int], int]:
    """Order training-core LOW cells by micro-cluster priority for simulated HITL review."""
    df_work_tr = initialize_review_table(df_pred_tr, auto_assign_pan_negative=False)
    clusters = build_hitl_micro_clusters(
        df_work_tr,
        cal_thresh_df=hitl.cal_thresh_df_,
        ensemble_probs=hitl.stage3_result_.ensemble_probs if hitl.stage3_result_ else None,
        class_names=hitl.stage3_result_.class_names if hitl.stage3_result_ else None,
        status_filter="pending",
        random_state=seed,
    )
    cid_to_grp = dict(zip(df_tr["cell_id"].astype(int).tolist(), df_tr["GROUP"].tolist()))
    lin_set = set(lineage_classes)
    valid_gt = lin_set | {"Unassigned"}

    rows: List[Dict[str, Any]] = []
    cluster_indices: List[int] = []
    seen: set[int] = set()
    for mc_idx, mc in enumerate(clusters):
        for cid in mc.member_cell_ids:
            icid = int(cid)
            if icid in seen:
                continue
            seen.add(icid)
            grp = cid_to_grp.get(icid)
            if pd.notna(grp) and grp in valid_gt:
                rows.append(
                    {
                        "cell_id": icid,
                        "review_status": "reviewed",
                        "human_label": str(grp),
                        "reviewed_round": 1,
                    }
                )
                cluster_indices.append(mc_idx + 1)

    return pd.DataFrame(rows), cluster_indices, len(clusters)


def _predict_stage3_with_stage2_res(
    hitl: HITLEnsemblePhenotyper,
    df_target_blind: pd.DataFrame,
    stage2_res: Any,
    al_support_te: Dict[str, Any],
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    df_clean, _ = prepare_cohort_dataframe(
        df_target_blind,
        markers=stage2_res.phenotyping_markers,
        include_morphology=stage2_res.include_morphology,
    )
    if (
        hitl.config.enable_eb_alignment
        and hitl.stage1_result_ is not None
        and hitl.stage1_result_.eb_aligner is not None
    ):
        df_eval, _ = apply_eb_core_aligner(
            df_clean, hitl.stage1_result_.eb_aligner, config=hitl.config
        )
    else:
        df_eval = df_clean

    s3_res = run_stage3_ensemble(
        df_eval,
        stage2_res,
        cal_thresh_df=hitl.cal_thresh_df_,
        prior=hitl.prior_,
        scores_df=None,
        model_names=hitl.config.model_names,
        config=hitl.config,
        al_support=al_support_te,
        verified_unassigned_ids=None,
        compute_evaluations=False,
    )
    probs_df = pd.DataFrame(
        np.clip(s3_res.ensemble_probs.astype(float), 0.0, 1.0),
        columns=s3_res.class_names,
    )
    return s3_res.df_pred, probs_df, list(s3_res.class_names)


def run_hitl_ensemble(
    ctx: Dict[str, Any],
    prior_df: pd.DataFrame,
    out_dirs: Sequence[Path],
    *,
    n_jobs: int = 3,
    optuna_trials: int = OPTUNA_N_TRIALS,
    seed: int = HITL_SEED,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run ``HITLEnsemble_PriorOnly`` (0-label) and ``HITLEnsemble`` (5-fold leak-free AL OOF)."""
    spec: BlockSpec = ctx["spec"]
    df: pd.DataFrame = ctx["df"]
    z_df: pd.DataFrame = ctx["z_df"]
    lineage_classes: List[str] = ctx["lineage_classes"]
    imaged_mask: np.ndarray = ctx["imaged_mask"]
    folds_all: List[Tuple[np.ndarray, np.ndarray]] = ctx["folds_all"]
    fold0_test_mask: np.ndarray = ctx["fold0_test_mask"]
    n_cores: int = ctx["n_cores"]

    cfg = make_hitl_config(optuna_trials=optuna_trials, n_jobs=n_jobs, seed=seed)
    is_lin = df["GROUP"].isin(lineage_classes).to_numpy()
    obs_classes = list(lineage_classes)
    df_blind_all = df.drop(columns=["GROUP"])

    log_msg(
        f"Block {spec.block}: starting HITLEnsemble_PriorOnly ({n_cores} cores, 0 manual labels, "
        f"Optuna({optuna_trials}), n_jobs={n_jobs}, xgboost+catboost)..."
    )
    t_po0 = time.perf_counter()
    hitl_po = HITLEnsemblePhenotyper(
        prior=prior_df,
        config=cfg,
        mode="optuna",
        run_outer_cv=False,
        include_morphology=True,
        enable_eb_alignment=True,
        model_names=("xgboost", "catboost"),
    )
    hitl_po.fit(df_blind_all)
    res_po = hitl_po.predict(df_blind_all)
    po_runtime_s = float(time.perf_counter() - t_po0)

    assert hitl_po.stage3_result_ is not None and hitl_po.stage1_result_ is not None
    df_pred_po = hitl_po.stage3_result_.df_pred
    po_cand = df_pred_po["candidate_label"].astype(str).to_numpy()
    po_ens = df_pred_po["ensemble_label"].astype(str).to_numpy()
    po_conf = df_pred_po["ensemble_confidence"].to_numpy(dtype=float)
    po_probs_bio = pd.DataFrame(
        _extract_hitl_bio_probs(res_po.probabilities, obs_classes), columns=obs_classes
    )

    po_eval_all, po_per_cls_all = evaluate_lineage_subset(
        df.loc[is_lin, "GROUP"].astype(str).to_numpy(),
        po_cand[is_lin],
        lineage_classes,
        probs_df=po_probs_bio.iloc[is_lin],
    )
    m_im_lin = is_lin & imaged_mask
    po_eval_imaged, _ = evaluate_lineage_subset(
        df.loc[m_im_lin, "GROUP"].astype(str).to_numpy(),
        po_cand[m_im_lin],
        lineage_classes,
        probs_df=po_probs_bio.iloc[m_im_lin],
    )
    m_f0_lin = is_lin & fold0_test_mask
    po_eval_f0, _ = evaluate_lineage_subset(
        df.loc[m_f0_lin, "GROUP"].astype(str).to_numpy(),
        po_cand[m_f0_lin],
        lineage_classes,
        probs_df=po_probs_bio.iloc[m_f0_lin],
    )

    po_ow_all, _ = evaluate_lineage_subset(
        df.loc[is_lin, "GROUP"].astype(str).to_numpy(),
        po_ens[is_lin],
        lineage_classes,
        probs_df=po_probs_bio.iloc[is_lin],
    )
    po_ow_imaged, _ = evaluate_lineage_subset(
        df.loc[m_im_lin, "GROUP"].astype(str).to_numpy(),
        po_ens[m_im_lin],
        lineage_classes,
    )
    po_ow_f0, _ = evaluate_lineage_subset(
        df.loc[m_f0_lin, "GROUP"].astype(str).to_numpy(),
        po_ens[m_f0_lin],
        lineage_classes,
    )
    po_unassigned_rec = evaluate_unassigned_recovery(
        df, z_df, po_ens, po_conf, prior_df, lineage_classes, group_filter="Unassigned"
    )
    po_non_lin_rec = evaluate_unassigned_recovery(
        df, z_df, po_ens, po_conf, prior_df, lineage_classes, group_filter="all_non_lineage"
    )
    po_catchall = compute_nan_breakdown(df, po_ens)

    po_summary: Dict[str, Any] = {
        "block": spec.block,
        "method": "HITLEnsemble_PriorOnly",
        "adapter": "HITLEnsemblePhenotyper",
        "iris_test_protocol": {
            "eval_scope": f"{n_cores}_cores_zero_label_stages_1_to_3",
            "mode": "optuna",
            "optuna_n_trials": int(optuna_trials),
            "n_jobs": int(n_jobs),
            "model_names": ["xgboost", "catboost"],
            "random_state": int(seed),
            "include_morphology": True,
            "enable_eb_alignment": True,
            "include_prior_features": True,
            "n_markers_prior": int(prior_df.shape[1]),
            "n_classes_prior": int(prior_df.shape[0]),
            "primary_label_col": "candidate_label",
            "open_world_label_col": "ensemble_label",
            "stage1_hc_seeds": int(hitl_po.stage1_result_.df_eb["is_high_confidence"].sum()),
            "ensemble_weights": hitl_po.stage3_result_.ensemble_weights,
            "best_params": (
                hitl_po.stage2_result_.best_params_map if hitl_po.stage2_result_ else {}
            ),
            "confidence_breakdown": res_po.metadata.get("confidence_breakdown", {}),
        },
        "runtime_s": po_runtime_s,
        "iris_test_metrics": po_eval_all,
        "matched_imaged_cores_metrics": po_eval_imaged,
        "matched_fold0_test_cores_metrics": po_eval_f0,
        "open_world_ensemble_metrics": {
            "all_cores": po_ow_all,
            "imaged_cores": po_ow_imaged,
            "fold0_test_cores": po_ow_f0,
        },
        "per_class_metrics": per_class_dict(po_per_cls_all),
        "unassigned_recovery": po_unassigned_rec,
        "all_non_lineage_recovery": po_non_lin_rec,
        "catchall_breakdown": po_catchall,
    }
    if spec.block == "A":
        po_summary["matched_58_imaged_cores_metrics"] = po_eval_imaged
        po_summary["matched_fold0_11_test_cores_metrics"] = po_eval_f0
        po_summary["open_world_ensemble_metrics"]["60_cores"] = po_ow_all
        po_summary["open_world_ensemble_metrics"]["58_imaged_cores"] = po_ow_imaged
        po_summary["open_world_ensemble_metrics"]["fold0_11_test_cores"] = po_ow_f0

    log_msg(
        f"Block {spec.block} HITLEnsemble_PriorOnly done in {po_runtime_s:.1f}s | "
        f"cand Acc={po_eval_all['accuracy']:.4f} | BalAcc={po_eval_all['balanced_accuracy']:.4f} | "
        f"MacroF1(12)={po_eval_all['macro_f1_12cls']:.4f} | ens Acc={po_ow_all['accuracy']:.4f}"
    )
    del hitl_po
    gc.collect()

    log_msg(
        f"Block {spec.block}: starting HITLEnsemble 5-fold leak-free Stages 1-4 AL OOF "
        f"(Optuna({optuna_trials}), n_jobs={n_jobs}, xgboost+catboost)..."
    )
    t_al0 = time.perf_counter()
    n_total = len(df)
    oof_cand = np.empty(n_total, dtype=object)
    oof_ens = np.empty(n_total, dtype=object)
    oof_conf = np.zeros(n_total, dtype=float)
    oof_conf_lvl = np.empty(n_total, dtype=object)
    oof_triage_cat = np.empty(n_total, dtype=object)
    oof_splits = np.empty(n_total, dtype=object)
    oof_probs_bio = np.zeros((n_total, len(obs_classes)), dtype=np.float64)

    per_fold_metrics: List[Dict[str, Any]] = []
    efficiency_rows: List[Dict[str, Any]] = []
    fold0_cand_run1: Optional[np.ndarray] = None
    fold0_ens_run1: Optional[np.ndarray] = None
    fold0_s3_cand_run1: Optional[np.ndarray] = None
    fold0_s3_ens_run1: Optional[np.ndarray] = None

    for fold_idx, (tr_idx, te_idx) in enumerate(folds_all):
        tf0 = time.perf_counter()
        df_tr = df.iloc[tr_idx].reset_index(drop=True)
        df_te = df.iloc[te_idx].reset_index(drop=True)
        df_tr_blind = df_tr.drop(columns=["GROUP"])
        df_te_blind = df_te.drop(columns=["GROUP"])

        hitl = HITLEnsemblePhenotyper(
            prior=prior_df,
            config=cfg,
            mode="optuna",
            run_outer_cv=False,
            include_morphology=True,
            enable_eb_alignment=True,
            model_names=("xgboost", "catboost"),
        )
        t_fit0 = time.perf_counter()
        hitl.fit(df_tr_blind)
        _ = hitl.predict(df_tr_blind)
        assert hitl.stage3_result_ is not None and hitl.stage1_result_ is not None
        df_pred_tr = hitl.stage3_result_.df_pred
        s13_fit_s = float(time.perf_counter() - t_fit0)

        rev_all, rev_cluster_ids, n_total_clusters = _build_prioritized_review_df(
            hitl, df_tr, df_pred_tr, lineage_classes, seed=seed
        )

        if fold_idx == 0:
            te_lin_local = df_te["GROUP"].isin(lineage_classes).to_numpy()
            y_te_f0 = df_te.loc[te_lin_local, "GROUP"].astype(str).to_numpy()

            t_0 = time.perf_counter()
            res_te_0 = hitl.predict(df_te_blind)
            df_pred_te_0 = hitl.stage3_result_.df_pred
            t_0_s = float(time.perf_counter() - t_0)
            fold0_s3_cand_run1 = df_pred_te_0["candidate_label"].astype(str).to_numpy()
            fold0_s3_ens_run1 = df_pred_te_0["ensemble_label"].astype(str).to_numpy()
            probs_0 = pd.DataFrame(
                _extract_hitl_bio_probs(res_te_0.probabilities, obs_classes), columns=obs_classes
            )
            ev0_c, _ = evaluate_lineage_subset(
                y_te_f0,
                fold0_s3_cand_run1[te_lin_local],
                lineage_classes,
                probs_df=probs_0.iloc[te_lin_local],
            )
            ev0_e, _ = evaluate_lineage_subset(
                y_te_f0, fold0_s3_ens_run1[te_lin_local], lineage_classes
            )
            efficiency_rows.append(
                {
                    "block": spec.block,
                    "budget_pct": 0,
                    "n_reviewed": 0,
                    "n_clusters_touched": 0,
                    "total_pending_clusters": int(n_total_clusters),
                    "n_eval": int(ev0_c["n_eval"]),
                    "accuracy": ev0_c["accuracy"],
                    "balanced_accuracy": ev0_c["balanced_accuracy"],
                    "macro_f1_12cls": ev0_c["macro_f1_12cls"],
                    "weighted_f1": ev0_c["weighted_f1"],
                    "cohens_kappa": ev0_c["cohens_kappa"],
                    "open_world_accuracy": ev0_e["accuracy"],
                    "open_world_balanced_accuracy": ev0_e["balanced_accuracy"],
                    "open_world_macro_f1_12cls": ev0_e["macro_f1_12cls"],
                    "open_world_weighted_f1": ev0_e["weighted_f1"],
                    "open_world_cohens_kappa": ev0_e["cohens_kappa"],
                    "open_world_assigned_fraction": ev0_e["assigned_to_lineage_fraction"],
                    "runtime_s": t_0_s,
                }
            )
            log_msg(
                f"  Block {spec.block} Fold 0 Efficiency 0% (n_rev=0): "
                f"cand Acc={ev0_c['accuracy']:.4f}, MacroF1(12)={ev0_c['macro_f1_12cls']:.4f}"
            )

            for pct in (10, 25, 50):
                t_b = time.perf_counter()
                n_take = max(1, int(round((pct / 100.0) * len(rev_all))))
                rev_sub = rev_all.iloc[:n_take].copy()
                n_clus_touched = int(len(set(rev_cluster_ids[:n_take])))
                al_sub = hitl.run_active_learning(rev_sub, dry_run=True)
                al_sup_sub = {
                    "pair_counts": al_sub.al_support["pair_counts"],
                    "dim_class_counts": al_sub.al_support["dim_class_counts"],
                }
                df_pred_b, probs_b_full, _ = _predict_stage3_with_stage2_res(
                    hitl, df_te_blind, al_sub.stage2_res, al_sup_sub
                )
                probs_b_bio = pd.DataFrame(
                    _extract_hitl_bio_probs(probs_b_full, obs_classes), columns=obs_classes
                )
                cand_b = df_pred_b["candidate_label"].astype(str).to_numpy()
                ens_b = df_pred_b["ensemble_label"].astype(str).to_numpy()
                ev_b_c, _ = evaluate_lineage_subset(
                    y_te_f0,
                    cand_b[te_lin_local],
                    lineage_classes,
                    probs_df=probs_b_bio.iloc[te_lin_local],
                )
                ev_b_e, _ = evaluate_lineage_subset(
                    y_te_f0, ens_b[te_lin_local], lineage_classes
                )
                b_s = float(time.perf_counter() - t_b)
                efficiency_rows.append(
                    {
                        "block": spec.block,
                        "budget_pct": pct,
                        "n_reviewed": int(len(rev_sub)),
                        "n_clusters_touched": n_clus_touched,
                        "total_pending_clusters": int(n_total_clusters),
                        "n_eval": int(ev_b_c["n_eval"]),
                        "accuracy": ev_b_c["accuracy"],
                        "balanced_accuracy": ev_b_c["balanced_accuracy"],
                        "macro_f1_12cls": ev_b_c["macro_f1_12cls"],
                        "weighted_f1": ev_b_c["weighted_f1"],
                        "cohens_kappa": ev_b_c["cohens_kappa"],
                        "open_world_accuracy": ev_b_e["accuracy"],
                        "open_world_balanced_accuracy": ev_b_e["balanced_accuracy"],
                        "open_world_macro_f1_12cls": ev_b_e["macro_f1_12cls"],
                        "open_world_weighted_f1": ev_b_e["weighted_f1"],
                        "open_world_cohens_kappa": ev_b_e["cohens_kappa"],
                        "open_world_assigned_fraction": ev_b_e["assigned_to_lineage_fraction"],
                        "runtime_s": b_s,
                    }
                )
                log_msg(
                    f"  Block {spec.block} Fold 0 Efficiency {pct}% (n_rev={len(rev_sub)}): "
                    f"cand Acc={ev_b_c['accuracy']:.4f}, MacroF1(12)={ev_b_c['macro_f1_12cls']:.4f} "
                    f"({b_s:.1f}s)"
                )

        t_al_fold0 = time.perf_counter()
        al_res = hitl.run_active_learning(rev_all, dry_run=False)
        al_support_te = {
            "pair_counts": al_res.al_support["pair_counts"],
            "dim_class_counts": al_res.al_support["dim_class_counts"],
        }
        res_te = hitl.predict(df_te_blind, al_support=al_support_te)
        df_pred_te = hitl.stage3_result_.df_pred
        al_fold_s = float(time.perf_counter() - t_al_fold0)

        cand_te = df_pred_te["candidate_label"].astype(str).to_numpy()
        ens_te = df_pred_te["ensemble_label"].astype(str).to_numpy()
        conf_te = df_pred_te["ensemble_confidence"].to_numpy(dtype=float)
        conf_lvl_te = df_pred_te["confidence_level"].astype(str).to_numpy()
        triage_te = df_pred_te["triage_category"].astype(str).to_numpy()
        probs_te_bio = _extract_hitl_bio_probs(res_te.probabilities, obs_classes)

        oof_cand[te_idx] = cand_te
        oof_ens[te_idx] = ens_te
        oof_conf[te_idx] = conf_te
        oof_conf_lvl[te_idx] = conf_lvl_te
        oof_triage_cat[te_idx] = triage_te
        oof_probs_bio[te_idx] = probs_te_bio

        te_lin_local = df_te["GROUP"].isin(lineage_classes).to_numpy()
        oof_splits[te_idx] = np.where(
            te_lin_local, f"oof_fold_{fold_idx}", f"oof_fold_{fold_idx}_non_lineage"
        )

        fold_ev_c, _ = evaluate_lineage_subset(
            df_te.loc[te_lin_local, "GROUP"].astype(str).to_numpy(),
            cand_te[te_lin_local],
            lineage_classes,
            probs_df=pd.DataFrame(probs_te_bio[te_lin_local], columns=obs_classes),
        )
        fold_ev_e, _ = evaluate_lineage_subset(
            df_te.loc[te_lin_local, "GROUP"].astype(str).to_numpy(),
            ens_te[te_lin_local],
            lineage_classes,
        )
        if fold_idx == 0:
            fold0_cand_run1 = cand_te.copy()
            fold0_ens_run1 = ens_te.copy()
            efficiency_rows.append(
                {
                    "block": spec.block,
                    "budget_pct": 100,
                    "n_reviewed": int(len(rev_all)),
                    "n_clusters_touched": int(n_total_clusters),
                    "total_pending_clusters": int(n_total_clusters),
                    "n_eval": int(fold_ev_c["n_eval"]),
                    "accuracy": fold_ev_c["accuracy"],
                    "balanced_accuracy": fold_ev_c["balanced_accuracy"],
                    "macro_f1_12cls": fold_ev_c["macro_f1_12cls"],
                    "weighted_f1": fold_ev_c["weighted_f1"],
                    "cohens_kappa": fold_ev_c["cohens_kappa"],
                    "open_world_accuracy": fold_ev_e["accuracy"],
                    "open_world_balanced_accuracy": fold_ev_e["balanced_accuracy"],
                    "open_world_macro_f1_12cls": fold_ev_e["macro_f1_12cls"],
                    "open_world_weighted_f1": fold_ev_e["weighted_f1"],
                    "open_world_cohens_kappa": fold_ev_e["cohens_kappa"],
                    "open_world_assigned_fraction": fold_ev_e["assigned_to_lineage_fraction"],
                    "runtime_s": al_fold_s,
                }
            )

        fold_rec = dict(fold_ev_c)
        fold_rec["fold"] = fold_idx
        fold_rec["n_train_cores"] = int(df_tr["file"].nunique())
        fold_rec["n_test_cores"] = int(df_te["file"].nunique())
        fold_rec["n_train_stage1_seeds"] = int(hitl.stage1_result_.df_eb["is_high_confidence"].sum())
        fold_rec["n_train_low_reviewed"] = int(len(rev_all))
        fold_rec["n_micro_clusters"] = int(n_total_clusters)
        fold_rec["open_world_accuracy"] = fold_ev_e["accuracy"]
        fold_rec["open_world_balanced_accuracy"] = fold_ev_e["balanced_accuracy"]
        fold_rec["open_world_macro_f1_12cls"] = fold_ev_e["macro_f1_12cls"]
        fold_rec["open_world_assigned_fraction"] = fold_ev_e["assigned_to_lineage_fraction"]
        fold_rec["stage1_to_3_s"] = s13_fit_s
        fold_rec["stage4_al_s"] = al_fold_s
        fold_rec["elapsed_s"] = float(time.perf_counter() - tf0)
        per_fold_metrics.append(fold_rec)
        log_msg(
            f"  Block {spec.block} HITLEnsemble Fold {fold_idx}: n_te_lin={fold_ev_c['n_eval']}, "
            f"n_rev={len(rev_all)}, cand Acc={fold_ev_c['accuracy']:.4f}, "
            f"BalAcc={fold_ev_c['balanced_accuracy']:.4f}, "
            f"MacroF1(12)={fold_ev_c['macro_f1_12cls']:.4f}, "
            f"Kappa={fold_ev_c['cohens_kappa']:.4f} ({fold_rec['elapsed_s']:.1f}s)"
        )
        del hitl, al_res
        gc.collect()

    al_runtime_s = float(time.perf_counter() - t_al0)

    log_msg(f"Block {spec.block}: running HITLEnsemble Fold 0 repeat-run determinism check...")
    t_rep0 = time.perf_counter()
    tr0, te0 = folds_all[0]
    df_tr0 = df.iloc[tr0].reset_index(drop=True)
    df_te0 = df.iloc[te0].reset_index(drop=True)
    hitl_rep = HITLEnsemblePhenotyper(
        prior=prior_df,
        config=cfg,
        mode="optuna",
        run_outer_cv=False,
        include_morphology=True,
        enable_eb_alignment=True,
        model_names=("xgboost", "catboost"),
    )
    hitl_rep.fit(df_tr0.drop(columns=["GROUP"]))
    _ = hitl_rep.predict(df_tr0.drop(columns=["GROUP"]))
    df_pred_tr0_rep = hitl_rep.stage3_result_.df_pred
    _ = hitl_rep.predict(df_te0.drop(columns=["GROUP"]))
    df_pred_te0_s3_rep = hitl_rep.stage3_result_.df_pred
    rev0_rep, _, _ = _build_prioritized_review_df(
        hitl_rep, df_tr0, df_pred_tr0_rep, lineage_classes, seed=seed
    )
    al_rep = hitl_rep.run_active_learning(rev0_rep, dry_run=False)
    _ = hitl_rep.predict(
        df_te0.drop(columns=["GROUP"]),
        al_support={
            "pair_counts": al_rep.al_support["pair_counts"],
            "dim_class_counts": al_rep.al_support["dim_class_counts"],
        },
    )
    df_pred_te0_al_rep = hitl_rep.stage3_result_.df_pred
    rep_s = float(time.perf_counter() - t_rep0)

    assert (
        fold0_cand_run1 is not None
        and fold0_ens_run1 is not None
        and fold0_s3_cand_run1 is not None
        and fold0_s3_ens_run1 is not None
    )
    te0_lin_m = df_te0["GROUP"].isin(lineage_classes).to_numpy()
    s3_cand_agree = float(
        np.mean(fold0_s3_cand_run1 == df_pred_te0_s3_rep["candidate_label"].astype(str).to_numpy())
        * 100.0
    )
    s3_ens_agree = float(
        np.mean(fold0_s3_ens_run1 == df_pred_te0_s3_rep["ensemble_label"].astype(str).to_numpy())
        * 100.0
    )
    al_cand_agree_all = float(
        np.mean(fold0_cand_run1 == df_pred_te0_al_rep["candidate_label"].astype(str).to_numpy())
        * 100.0
    )
    al_cand_agree_lin = float(
        np.mean(
            fold0_cand_run1[te0_lin_m]
            == df_pred_te0_al_rep["candidate_label"].astype(str).to_numpy()[te0_lin_m]
        )
        * 100.0
    )
    al_ens_agree_all = float(
        np.mean(fold0_ens_run1 == df_pred_te0_al_rep["ensemble_label"].astype(str).to_numpy())
        * 100.0
    )
    al_ens_agree_lin = float(
        np.mean(
            fold0_ens_run1[te0_lin_m]
            == df_pred_te0_al_rep["ensemble_label"].astype(str).to_numpy()[te0_lin_m]
        )
        * 100.0
    )
    del hitl_rep, al_rep
    gc.collect()

    probs_oof_df = pd.DataFrame(oof_probs_bio, columns=obs_classes)
    eval_all, per_cls_all = evaluate_lineage_subset(
        df.loc[is_lin, "GROUP"].astype(str).to_numpy(),
        oof_cand[is_lin],
        lineage_classes,
        probs_df=probs_oof_df.iloc[is_lin],
    )
    eval_imaged, _ = evaluate_lineage_subset(
        df.loc[m_im_lin, "GROUP"].astype(str).to_numpy(),
        oof_cand[m_im_lin],
        lineage_classes,
        probs_df=probs_oof_df.iloc[m_im_lin],
    )
    eval_f0, _ = evaluate_lineage_subset(
        df.loc[m_f0_lin, "GROUP"].astype(str).to_numpy(),
        oof_cand[m_f0_lin],
        lineage_classes,
        probs_df=probs_oof_df.iloc[m_f0_lin],
    )

    ow_all, _ = evaluate_lineage_subset(
        df.loc[is_lin, "GROUP"].astype(str).to_numpy(),
        oof_ens[is_lin],
        lineage_classes,
        probs_df=probs_oof_df.iloc[is_lin],
    )
    ow_imaged, _ = evaluate_lineage_subset(
        df.loc[m_im_lin, "GROUP"].astype(str).to_numpy(),
        oof_ens[m_im_lin],
        lineage_classes,
        probs_df=probs_oof_df.iloc[m_im_lin],
    )
    ow_f0, _ = evaluate_lineage_subset(
        df.loc[m_f0_lin, "GROUP"].astype(str).to_numpy(),
        oof_ens[m_f0_lin],
        lineage_classes,
        probs_df=probs_oof_df.iloc[m_f0_lin],
    )

    unassigned_rec = evaluate_unassigned_recovery(
        df, z_df, oof_ens, oof_conf, prior_df, lineage_classes, group_filter="Unassigned"
    )
    non_lin_rec = evaluate_unassigned_recovery(
        df, z_df, oof_ens, oof_conf, prior_df, lineage_classes, group_filter="all_non_lineage"
    )
    catchall_brk = compute_nan_breakdown(df, oof_ens)

    pred_df = pd.DataFrame(
        {
            "file": df["file"].astype(str).to_numpy(),
            "voron_x": df["voron_x"].to_numpy(),
            "voron_y": df["voron_y"].to_numpy(),
            "GROUP": df["GROUP"].where(df["GROUP"].notna(), "NaN").astype(str).to_numpy(),
            "hitl_ensemble_label": oof_cand,
            "hitl_ensemble_open_world_label": oof_ens,
            "hitl_ensemble_confidence": oof_conf,
            "confidence_level": oof_conf_lvl,
            "triage_category": oof_triage_cat,
            "prior_only_label": po_cand,
            "prior_only_open_world_label": po_ens,
            "prior_only_confidence": po_conf,
            "eval_split": oof_splits,
        }
    )

    ow_dict: Dict[str, Any] = {
        "all_cores": ow_all,
        "imaged_cores": ow_imaged,
        "fold0_test_cores": ow_f0,
    }
    if spec.block == "A":
        ow_dict["60_cores"] = ow_all
        ow_dict["58_imaged_cores"] = ow_imaged
        ow_dict["fold0_11_test_cores"] = ow_f0

    summary: Dict[str, Any] = {
        "block": spec.block,
        "method": "HITLEnsemble",
        "adapter": "HITLEnsemblePhenotyper",
        "iris_test_protocol": {
            "eval_scope": f"{n_cores}_cores_5fold_leakfree_stages1_4_al_oof",
            "cv_splitter": "GroupKFold(n_splits=5, group='file')",
            "mode": "optuna",
            "optuna_n_trials": int(optuna_trials),
            "n_jobs": int(n_jobs),
            "model_names": ["xgboost", "catboost"],
            "random_state": int(seed),
            "include_morphology": True,
            "enable_eb_alignment": True,
            "include_prior_features": True,
            "n_markers_prior": int(prior_df.shape[1]),
            "n_classes_prior": int(prior_df.shape[0]),
            "primary_label_col": "candidate_label",
            "open_world_label_col": "ensemble_label",
            "simulated_review_policy": "train_cores_low_confidence_only_zero_test_labels_touched",
        },
        "runtime_s": al_runtime_s,
        "determinism_check": {
            "fold": 0,
            "seed": int(seed),
            "n_jobs": int(n_jobs),
            "repeat_runtime_s": rep_s,
            "stage1_to_3_candidate_agreement_pct": s3_cand_agree,
            "stage1_to_3_ensemble_agreement_pct": s3_ens_agree,
            "stage1_to_4_al_all_cells_candidate_agreement_pct": al_cand_agree_all,
            "stage1_to_4_al_lineage_candidate_agreement_pct": al_cand_agree_lin,
            "stage1_to_4_al_all_cells_ensemble_agreement_pct": al_ens_agree_all,
            "stage1_to_4_al_lineage_ensemble_agreement_pct": al_ens_agree_lin,
        },
        "per_fold_metrics": per_fold_metrics,
        "iris_test_metrics": eval_all,
        "matched_imaged_cores_metrics": eval_imaged,
        "matched_fold0_test_cores_metrics": eval_f0,
        "open_world_ensemble_metrics": ow_dict,
        "per_class_metrics": per_class_dict(per_cls_all),
        "unassigned_recovery": unassigned_rec,
        "all_non_lineage_recovery": non_lin_rec,
        "catchall_breakdown": catchall_brk,
        "active_learning_efficiency_curve": efficiency_rows,
        "prior_only_zero_label": po_summary,
    }
    if spec.block == "A":
        summary["matched_58_imaged_cores_metrics"] = eval_imaged
        summary["matched_fold0_11_test_cores_metrics"] = eval_f0

    eff_df = pd.DataFrame(efficiency_rows)
    save_method_outputs(
        out_dirs,
        "hitl_ensemble",
        pred_df,
        summary,
        per_cls_all,
        extra_csvs={"active_learning_efficiency_curve.csv": eff_df},
    )
    log_msg(
        f"Block {spec.block} HITLEnsemble 5-fold AL OOF done in {al_runtime_s:.1f}s "
        f"(Fold0 repeat cand={al_cand_agree_all:.2f}%) | Acc={eval_all['accuracy']:.4f} | "
        f"BalAcc={eval_all['balanced_accuracy']:.4f} | "
        f"MacroF1(12)={eval_all['macro_f1_12cls']:.4f} | Kappa={eval_all['cohens_kappa']:.4f}"
    )
    return summary, po_summary


def refresh_block_a_saved_method(
    ctx: Dict[str, Any],
    method_key: str,
    prior_df: pd.DataFrame,
    source_root: Path,
    mirror_out_dirs: Sequence[Path],
) -> Optional[Dict[str, Any]]:
    """Refresh non-lineage recovery on saved Block A MAPS, STELLAR, or CellSighter outputs."""
    spec: BlockSpec = ctx["spec"]
    df: pd.DataFrame = ctx["df"]
    z_df: pd.DataFrame = ctx["z_df"]
    lineage_classes: List[str] = ctx["lineage_classes"]

    src_dir = Path(source_root) / method_key
    pred_path = src_dir / f"{method_key}_predictions.csv"
    sum_path = src_dir / f"{method_key}_metrics_summary.json"
    pc_path = src_dir / f"{method_key}_per_class_metrics.csv"
    if not (pred_path.exists() and sum_path.exists() and pc_path.exists()):
        return None

    pred_df = pd.read_csv(pred_path)
    summary = load_json(sum_path)
    per_cls_df = pd.read_csv(pc_path, index_col=0)

    if method_key in ("maps", "stellar"):
        assert len(pred_df) == len(df), f"Block A {method_key} row count mismatch"
        assert (pred_df["file"].astype(str).to_numpy() == df["file"].astype(str).to_numpy()).all()
        assert np.allclose(pred_df["voron_x"].to_numpy(), df["voron_x"].to_numpy())
        assert np.allclose(pred_df["voron_y"].to_numpy(), df["voron_y"].to_numpy())
        lbls = pred_df[f"{method_key}_label"].astype(str).to_numpy(dtype=object)
        confs = pred_df[f"{method_key}_confidence"].to_numpy(dtype=float)
        summary["unassigned_recovery"] = evaluate_unassigned_recovery(
            df, z_df, lbls, confs, prior_df, lineage_classes, group_filter="Unassigned"
        )
        summary["all_non_lineage_recovery"] = evaluate_unassigned_recovery(
            df, z_df, lbls, confs, prior_df, lineage_classes, group_filter="all_non_lineage"
        )
        summary["catchall_breakdown"] = compute_nan_breakdown(df, lbls)
        summary["block"] = "A"
        if "matched_58_imaged_cores_metrics" in summary:
            summary["matched_imaged_cores_metrics"] = summary["matched_58_imaged_cores_metrics"]
        if "matched_fold0_11_test_cores_metrics" in summary:
            summary["matched_fold0_test_cores_metrics"] = summary[
                "matched_fold0_11_test_cores_metrics"
            ]
        save_method_outputs(mirror_out_dirs, method_key, pred_df, summary, per_cls_df)
    else:
        test_cores = list(summary["iris_test_protocol"]["test_cores"])
        df_chunks: List[pd.DataFrame] = []
        z_chunks: List[pd.DataFrame] = []
        for core in test_cores:
            m = df["file"].astype(str).to_numpy() == core
            df_chunks.append(df.iloc[m])
            z_chunks.append(z_df.iloc[m])
        df_te = pd.concat(df_chunks, ignore_index=True)
        z_te = pd.concat(z_chunks, ignore_index=True)
        assert len(pred_df) == len(df_te), "Block A CellSighter row count mismatch"
        assert (
            pred_df["file"].astype(str).to_numpy() == df_te["file"].astype(str).to_numpy()
        ).all()
        assert np.allclose(pred_df["voron_x"].to_numpy(), df_te["voron_x"].to_numpy())
        assert np.allclose(pred_df["voron_y"].to_numpy(), df_te["voron_y"].to_numpy())
        lbls = pred_df["cellsighter_label"].astype(str).to_numpy(dtype=object)
        confs = pred_df["cellsighter_confidence"].to_numpy(dtype=float)
        summary["unassigned_recovery"] = evaluate_unassigned_recovery(
            df_te, z_te, lbls, confs, prior_df, lineage_classes, group_filter="Unassigned"
        )
        summary["all_non_lineage_recovery"] = evaluate_unassigned_recovery(
            df_te, z_te, lbls, confs, prior_df, lineage_classes, group_filter="all_non_lineage"
        )
        summary["catchall_breakdown"] = compute_nan_breakdown(df_te, lbls)
        write_json(sum_path, summary)
        log_msg(f"Block {spec.block}: refreshed CellSighter non-lineage recovery in {src_dir}")

    return summary


def build_block_comparison_df(
    block: str,
    summaries: Dict[str, Dict[str, Any]],
    *,
    include_cellsighter: bool = False,
) -> pd.DataFrame:
    """Build per-block 12-class method comparison CSV across primary and matched scopes."""
    order = ["hitl_ensemble", "maps", "stellar"]
    if include_cellsighter and "cellsighter" in summaries:
        order.append("cellsighter")
    order.extend(["hitl_ensemble_prior_only", "astir", "nimbus"])

    rows: List[Dict[str, Any]] = []

    def _add_row(s: Dict[str, Any], scope: str, met: Dict[str, Any]) -> None:
        un_rec = s.get("unassigned_recovery", {})
        rows.append(
            {
                "block": block,
                "comparison_scope": scope,
                "method": s["method"],
                "adapter": s["adapter"],
                "eval_protocol": s["iris_test_protocol"]["eval_scope"],
                "n_eval": met.get("n_eval"),
                "n_observed_classes": met.get("n_observed_classes"),
                "accuracy": met.get("accuracy"),
                "balanced_accuracy": met.get("balanced_accuracy"),
                "macro_f1_12cls": met.get("macro_f1_12cls"),
                "weighted_f1": met.get("weighted_f1"),
                "cohens_kappa": met.get("cohens_kappa"),
                "roc_auc_macro": met.get("roc_auc_macro"),
                "assigned_to_lineage_fraction": met.get("assigned_to_lineage_fraction"),
                "assigned_only_accuracy": met.get("assigned_only_accuracy"),
                "unassigned_n": un_rec.get("n_total"),
                "unassigned_pct_biological": un_rec.get("pct_assigned_biological"),
                "unassigned_target_marker_z": un_rec.get("mean_target_marker_arcsinh_z"),
                "unassigned_nontarget_marker_z": un_rec.get("mean_nontarget_marker_arcsinh_z"),
                "unassigned_coherence_delta_z": un_rec.get("marker_coherence_delta_z"),
                "runtime_s": s.get("runtime_s"),
            }
        )

    for key in order:
        if key in summaries:
            _add_row(summaries[key], "primary_eval", summaries[key]["iris_test_metrics"])

    im_scope = "matched_58_imaged_cores" if block == "A" else "matched_imaged_cores"
    im_key = "matched_58_imaged_cores_metrics" if block == "A" else "matched_imaged_cores_metrics"
    for key in order:
        if key in summaries and im_key in summaries[key]:
            _add_row(summaries[key], im_scope, summaries[key][im_key])

    f0_scope = "matched_fold0_11_test_cores" if block == "A" else "matched_fold0_test_cores"
    f0_key = (
        "matched_fold0_11_test_cores_metrics"
        if block == "A"
        else "matched_fold0_test_cores_metrics"
    )
    for key in order:
        if key in summaries and f0_key in summaries[key]:
            _add_row(summaries[key], f0_scope, summaries[key][f0_key])

    return pd.DataFrame(rows)


def render_block_highlights_md(
    spec: BlockSpec,
    df: pd.DataFrame,
    imaged_mask: np.ndarray,
    summaries: Dict[str, Dict[str, Any]],
    comp_df: pd.DataFrame,
    lineage_classes: Sequence[str],
    *,
    method_focus: Optional[str] = None,
) -> str:
    """Render zero-emoji per-block Markdown report from measured metrics."""
    n_total = int(len(df))
    n_cores = int(df["file"].nunique())
    n_imaged_cores = int(df.loc[imaged_mask, "file"].nunique())
    is_lin = df["GROUP"].isin(lineage_classes).to_numpy()
    n_lin = int(is_lin.sum())
    n_unass = int((df["GROUP"].fillna("") == "Unassigned").sum())
    n_nan = int(df["GROUP"].isna().sum())

    hitl = summaries["hitl_ensemble"]
    hitl_po = summaries["hitl_ensemble_prior_only"]
    maps_s = summaries["maps"]
    stellar_s = summaries["stellar"]
    astir_s = summaries["astir"]
    nimbus_s = summaries["nimbus"]
    cs_s = summaries.get("cellsighter")

    lines: List[str] = []
    if method_focus:
        lines.append(
            f"# Block {spec.block} ({spec.workbook_name}) -- {method_focus} Evaluation"
        )
    else:
        lines.append(f"# Block {spec.block} ({spec.workbook_name}) -- 12-Class Summary")
    lines.append("")
    lines.append("## 1. Cohort Summary")
    lines.append("")
    lines.append(
        f"- **Workbook:** `{spec.workbook_name}` (`{n_total:,}` cells across `{n_cores}` TMA cores; "
        f"`{n_imaged_cores}/{n_cores}` imaged)."
    )
    lines.append(
        f"- **Ground Truth Breakdown (`GROUP`):** `{n_lin:,}` canonical 12-class lineage cells "
        f"(`{n_unass:,}` `Unassigned`, `{n_nan:,}` `NaN`)."
    )
    lines.append(
        "- **Prior Matrix:** `prior_marker_info.xlsx` (`lineage` sheet, `12` phenotypes x `12` "
        "markers; `FoxP3` and `Ki67` excluded as functional-state channels)."
    )

    if method_focus and method_focus in summaries:
        s = summaries[method_focus]
        m_pri = s["iris_test_metrics"]
        u_rec = s.get("unassigned_recovery", {})
        lines.append("")
        lines.append("## 2. Method Spotlight")
        lines.append("")
        lines.append(
            f"- **{s['method']} (`{s['adapter']}`):** N_eval=`{m_pri['n_eval']:,}`, "
            f"Accuracy=`{m_pri['accuracy']:.4f}`, Balanced Accuracy=`{m_pri['balanced_accuracy']:.4f}`, "
            f"Macro-F1(12)=`{m_pri['macro_f1_12cls']:.4f}`, Weighted-F1=`{m_pri['weighted_f1']:.4f}`, "
            f"Kappa=`{m_pri['cohens_kappa']:.4f}`, ROC-AUC=`{fmt_num(m_pri.get('roc_auc_macro'))}`, "
            f"Unassigned Bio=`{fmt_num(u_rec.get('pct_assigned_biological'), '{:.2f}%')}`, "
            f"Unassigned Delta-Z=`{fmt_num(u_rec.get('marker_coherence_delta_z'), '{:+.4f}')}`."
        )

    lines.append("")
    lines.append("## 3. Cross-Method Comparison (12 Classes)")
    lines.append("")
    lines.append(
        "| Scope | Method | Protocol | N_eval | Acc | BalAcc | Macro-F1 (12 cls) | "
        "Weighted-F1 | Kappa | ROC-AUC | Assigned Frac | Unassigned Bio % | Unassigned Delta-Z | "
        "Runtime (s) |"
    )
    lines.append(
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
        "---: | ---: | ---: | ---: |"
    )
    for _, r in comp_df.iterrows():
        lines.append(
            f"| {r['comparison_scope']} | {r['method']} | {r['eval_protocol']} | "
            f"{int(r['n_eval']):,} | {fmt_num(r['accuracy'])} | {fmt_num(r['balanced_accuracy'])} | "
            f"{fmt_num(r['macro_f1_12cls'])} | {fmt_num(r['weighted_f1'])} | "
            f"{fmt_num(r['cohens_kappa'])} | {fmt_num(r['roc_auc_macro'])} | "
            f"{fmt_num(r['assigned_to_lineage_fraction'])} | "
            f"{fmt_num(r['unassigned_pct_biological'], '{:.2f}%')} | "
            f"{fmt_num(r['unassigned_coherence_delta_z'], '{:+.4f}')} | "
            f"{fmt_num(r['runtime_s'], '{:.1f}')} |"
        )

    lines.append("")
    lines.append("## 4. Per-Class F1 Comparison Across All 12 Classes")
    lines.append("")
    if cs_s is not None:
        lines.append(
            "| Canonical Lineage Class | Support (All / Imaged) | HITLEnsemble | MAPS | STELLAR | "
            "CellSighter (Fold-0) | HITLEnsemble_PriorOnly | ASTIR | Nimbus |"
        )
        lines.append("| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    else:
        lines.append(
            "| Canonical Lineage Class | Support (All / Imaged) | HITLEnsemble | MAPS | STELLAR | "
            "HITLEnsemble_PriorOnly | ASTIR | Nimbus |"
        )
        lines.append("| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |")

    for ct in lineage_classes:
        s_all = hitl["per_class_metrics"][ct]["support"]
        s_im = nimbus_s["per_class_metrics"][ct]["support"]
        if cs_s is not None:
            lines.append(
                f"| `{ct}` | {s_all:,} / {s_im:,} | "
                f"{hitl['per_class_metrics'][ct]['f1']:.4f} | "
                f"{maps_s['per_class_metrics'][ct]['f1']:.4f} | "
                f"{stellar_s['per_class_metrics'][ct]['f1']:.4f} | "
                f"{cs_s['per_class_metrics'][ct]['f1']:.4f} | "
                f"{hitl_po['per_class_metrics'][ct]['f1']:.4f} | "
                f"{astir_s['per_class_metrics'][ct]['f1']:.4f} | "
                f"{nimbus_s['per_class_metrics'][ct]['f1']:.4f} |"
            )
        else:
            lines.append(
                f"| `{ct}` | {s_all:,} / {s_im:,} | "
                f"{hitl['per_class_metrics'][ct]['f1']:.4f} | "
                f"{maps_s['per_class_metrics'][ct]['f1']:.4f} | "
                f"{stellar_s['per_class_metrics'][ct]['f1']:.4f} | "
                f"{hitl_po['per_class_metrics'][ct]['f1']:.4f} | "
                f"{astir_s['per_class_metrics'][ct]['f1']:.4f} | "
                f"{nimbus_s['per_class_metrics'][ct]['f1']:.4f} |"
            )

    lines.append("")
    lines.append("## 5. Fold 0 Active Learning Efficiency Curve (`HITLEnsemble`)")
    lines.append("")
    lines.append(
        "| Review Budget | Reviewed Train Cells | Micro-Clusters Touched | N_eval (Test) | Acc | "
        "BalAcc | Macro-F1 (12 cls) | Weighted-F1 | Kappa | Open-World Ens Acc |"
    )
    lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in hitl["active_learning_efficiency_curve"]:
        lines.append(
            f"| {int(row['budget_pct'])}% | {int(row['n_reviewed']):,} | "
            f"{int(row['n_clusters_touched'])} / {int(row['total_pending_clusters'])} | "
            f"{int(row['n_eval']):,} | {row['accuracy']:.4f} | {row['balanced_accuracy']:.4f} | "
            f"{row['macro_f1_12cls']:.4f} | {row['weighted_f1']:.4f} | "
            f"{row['cohens_kappa']:.4f} | {row['open_world_accuracy']:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def _hitl_baseline_ref(summaries: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    hitl = summaries["hitl_ensemble"]
    po = summaries["hitl_ensemble_prior_only"]
    return {
        "HITLEnsemble": {
            "method": hitl["method"],
            "eval_protocol": hitl["iris_test_protocol"]["eval_scope"],
            "runtime_s": hitl["runtime_s"],
            "iris_test_metrics": hitl["iris_test_metrics"],
            "matched_imaged_cores_metrics": hitl.get("matched_imaged_cores_metrics"),
            "matched_fold0_test_cores_metrics": hitl.get("matched_fold0_test_cores_metrics"),
            "matched_58_imaged_cores_metrics": hitl.get("matched_58_imaged_cores_metrics"),
            "matched_fold0_11_test_cores_metrics": hitl.get("matched_fold0_11_test_cores_metrics"),
            "unassigned_recovery": hitl["unassigned_recovery"],
        },
        "HITLEnsemble_PriorOnly": {
            "method": po["method"],
            "eval_protocol": po["iris_test_protocol"]["eval_scope"],
            "runtime_s": po["runtime_s"],
            "iris_test_metrics": po["iris_test_metrics"],
            "matched_imaged_cores_metrics": po.get("matched_imaged_cores_metrics"),
            "matched_fold0_test_cores_metrics": po.get("matched_fold0_test_cores_metrics"),
            "matched_58_imaged_cores_metrics": po.get("matched_58_imaged_cores_metrics"),
            "matched_fold0_11_test_cores_metrics": po.get("matched_fold0_11_test_cores_metrics"),
            "unassigned_recovery": po["unassigned_recovery"],
        },
    }


def finalize_block_a_outputs(
    spec: BlockSpec,
    df: pd.DataFrame,
    imaged_mask: np.ndarray,
    lineage_classes: Sequence[str],
    output_root: Path,
) -> Dict[str, Dict[str, Any]]:
    """Build unified ``cross_method_comparison.csv`` and Markdown across Block A's 6 folders."""
    out_root = Path(output_root).expanduser().resolve()
    summaries: Dict[str, Dict[str, Any]] = {}
    for key in BLOCK_A_METHOD_DIRS:
        s_path = out_root / key / f"{key}_metrics_summary.json"
        if not s_path.exists():
            raise FileNotFoundError(f"Missing summary JSON required for finalization: {s_path}")
        summaries[key] = load_json(s_path)

    if "prior_only_zero_label" not in summaries["hitl_ensemble"]:
        raise KeyError("Missing 'prior_only_zero_label' inside hitl_ensemble_metrics_summary.json.")
    summaries["hitl_ensemble_prior_only"] = summaries["hitl_ensemble"]["prior_only_zero_label"]

    comp_df = build_block_comparison_df("A", summaries, include_cellsighter=True).drop(
        columns=["block"]
    )
    assert (comp_df["n_observed_classes"] == 12).all(), "Expected n_observed_classes == 12."
    hitl_ref = _hitl_baseline_ref(summaries)

    for m_key in BLOCK_A_METHOD_DIRS:
        m_dir = out_root / m_key
        comp_df.to_csv(m_dir / "cross_method_comparison.csv", index=False)
        if m_key != "hitl_ensemble":
            s_path = m_dir / f"{m_key}_metrics_summary.json"
            m_json = load_json(s_path)
            m_json["hitl_ensemble_baseline"] = hitl_ref
            write_json(s_path, m_json)
        md_text = render_block_highlights_md(
            spec,
            df,
            imaged_mask,
            summaries,
            comp_df,
            lineage_classes,
            method_focus=m_key,
        )
        (m_dir / "HIGHLIGHTS_AND_TAKEAWAYS.md").write_text(md_text, encoding="utf-8")

    log_msg(
        f"Wrote identical cross_method_comparison.csv and HIGHLIGHTS_AND_TAKEAWAYS.md to "
        f"6 method folders under {out_root}."
    )
    return summaries


def finalize_block_outputs(
    ctx: Dict[str, Any],
    prior_df: pd.DataFrame,
    *,
    mirror_block_a_root: Optional[Path] = None,
) -> Optional[Dict[str, Dict[str, Any]]]:
    """Build per-block comparison CSV/MD and optionally mirror Block A deliverables."""
    spec: BlockSpec = ctx["spec"]
    df: pd.DataFrame = ctx["df"]
    imaged_mask: np.ndarray = ctx["imaged_mask"]
    lineage_classes: List[str] = ctx["lineage_classes"]

    if spec.block == "A" and mirror_block_a_root is not None:
        for m_key in ("maps", "stellar", "cellsighter"):
            m_dirs = (
                [spec.out_dir, mirror_block_a_root / m_key]
                if m_key in ("maps", "stellar")
                else [mirror_block_a_root / m_key]
            )
            refresh_block_a_saved_method(
                ctx,
                m_key,
                prior_df,
                source_root=mirror_block_a_root,
                mirror_out_dirs=m_dirs,
            )

    if not all((spec.out_dir / f"{k}_metrics_summary.json").exists() for k in BLOCK_METHOD_KEYS):
        log_msg(
            f"Block {spec.block}: deferring block_comparison.csv (missing method summaries)."
        )
        return None

    summaries: Dict[str, Dict[str, Any]] = {
        k: load_json(spec.out_dir / f"{k}_metrics_summary.json") for k in BLOCK_METHOD_KEYS
    }
    summaries["hitl_ensemble_prior_only"] = summaries["hitl_ensemble"]["prior_only_zero_label"]

    block_comp_df = build_block_comparison_df(spec.block, summaries, include_cellsighter=False)
    assert (block_comp_df["n_observed_classes"] == 12).all()
    block_comp_df.to_csv(spec.out_dir / "block_comparison.csv", index=False)
    block_md = render_block_highlights_md(
        spec, df, imaged_mask, summaries, block_comp_df, lineage_classes
    )
    (spec.out_dir / "HIGHLIGHTS_AND_TAKEAWAYS.md").write_text(block_md, encoding="utf-8")
    log_msg(
        f"Block {spec.block}: wrote {spec.out_dir / 'block_comparison.csv'} "
        "and HIGHLIGHTS_AND_TAKEAWAYS.md."
    )

    if (
        spec.block == "A"
        and mirror_block_a_root is not None
        and all(
            (mirror_block_a_root / k / f"{k}_metrics_summary.json").exists()
            for k in BLOCK_A_METHOD_DIRS
        )
    ):
        finalize_block_a_outputs(
            spec,
            df,
            imaged_mask,
            lineage_classes,
            output_root=mirror_block_a_root,
        )

    return summaries


def check_excel_lock_files(
    excel_dir: Path,
    workbooks: Sequence[str] = (
        "AOneCytoNoOverlap.xlsx",
        "BOneCytoNoOverlap.xlsx",
        "COneCytoNoOverlap.xlsx",
    ),
) -> List[Path]:
    """Detect any active Excel ``~$`` lock files for target cohort workbooks."""
    target_dir = Path(excel_dir).expanduser().resolve()
    if not target_dir.exists():
        return []
    locks: List[Path] = []
    for wb_name in workbooks:
        lock_path = target_dir / f"~${wb_name}"
        if lock_path.exists():
            locks.append(lock_path)
    for extra in sorted(target_dir.glob("~$*OneCytoNoOverlap.xlsx")):
        if extra not in locks:
            locks.append(extra)
    return locks


def _col_to_excel_list(series: pd.Series) -> List[Any]:
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        vals = series.tolist()
        if pd.api.types.is_integer_dtype(series):
            return vals
        return [
            None if (v is None or (isinstance(v, float) and not math.isfinite(v))) else float(v)
            for v in vals
        ]
    vals = series.tolist()
    out: List[Any] = []
    for v in vals:
        if v is None or (isinstance(v, float) and not math.isfinite(v)):
            out.append(None)
        elif pd.isna(v):
            out.append(None)
        elif hasattr(v, "item"):
            out.append(v.item())
        else:
            out.append(v)
    return out


def ensure_pristine_backup(
    spec: BlockSpec,
    data_dir: Path,
    backup_dir: Path,
) -> Path:
    """Create a pristine 29-column backup only if absent and ``Sheet1`` has 29 columns."""
    backup_dir.mkdir(parents=True, exist_ok=True)
    backup_xlsx = backup_dir / spec.workbook_name
    target_xlsx = data_dir / spec.workbook_name

    if backup_xlsx.exists():
        wb_ro = openpyxl.load_workbook(backup_xlsx, read_only=True, data_only=True)
        try:
            header = [c for c in next(wb_ro["Sheet1"].iter_rows(values_only=True)) if c is not None]
        finally:
            wb_ro.close()
        assert len(header) == ORIGINAL_COL_COUNT, (
            f"Backup {backup_xlsx} has {len(header)} columns, expected {ORIGINAL_COL_COUNT}"
        )
        return backup_xlsx

    wb_ro = openpyxl.load_workbook(target_xlsx, read_only=True, data_only=True)
    try:
        header = [c for c in next(wb_ro["Sheet1"].iter_rows(values_only=True)) if c is not None]
    finally:
        wb_ro.close()
    assert len(header) == ORIGINAL_COL_COUNT, (
        f"Cannot create pristine {ORIGINAL_COL_COUNT}-column backup from {target_xlsx}: "
        f"Sheet1 already has {len(header)} columns."
    )
    shutil.copy2(target_xlsx, backup_xlsx)
    log_msg(f"Block {spec.block}: created pristine 29-column backup at {backup_xlsx}")
    return backup_xlsx


def align_block_predictions_for_excel(
    spec: BlockSpec,
    df_orig: pd.DataFrame,
    cores_imaged: Sequence[str],
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """Verify exact per-cell alignment across methods and append 12 prediction columns."""
    df_out = df_orig.copy()
    file_arr = df_orig["file"].astype(str).to_numpy()
    vx_arr = df_orig["voron_x"].to_numpy(dtype=np.float64)
    vy_arr = df_orig["voron_y"].to_numpy(dtype=np.float64)
    n_rows = len(df_orig)

    def _assert_full_align(pred_df: pd.DataFrame, name: str) -> None:
        assert len(pred_df) == n_rows, f"Block {spec.block} {name} rows {len(pred_df)} != {n_rows}"
        assert (pred_df["file"].astype(str).to_numpy() == file_arr).all(), (
            f"Block {spec.block} {name} file alignment mismatch"
        )
        assert np.allclose(pred_df["voron_x"].to_numpy(dtype=np.float64), vx_arr), (
            f"Block {spec.block} {name} voron_x alignment mismatch"
        )
        assert np.allclose(pred_df["voron_y"].to_numpy(dtype=np.float64), vy_arr), (
            f"Block {spec.block} {name} voron_y alignment mismatch"
        )

    hitl_df = pd.read_csv(spec.out_dir / "hitl_ensemble_predictions.csv")
    _assert_full_align(hitl_df, "hitl_ensemble")
    for col_src, col_dst in (
        ("hitl_ensemble_label", "HITLEnsemble"),
        ("hitl_ensemble_open_world_label", "HITLEnsemble_OpenWorld"),
        ("prior_only_label", "HITLEnsemble_PriorOnly"),
    ):
        assert hitl_df[col_src].notna().all(), f"Unexpected NaNs in {spec.block} {col_src}"
        df_out[col_dst] = hitl_df[col_src].astype(str).to_numpy(dtype=object)
    hitl_conf = hitl_df["hitl_ensemble_confidence"].to_numpy(dtype=np.float64)
    assert np.isfinite(hitl_conf).all(), f"Unexpected non-finite confidence in {spec.block} hitl"
    df_out["HITLEnsemble_Confidence"] = hitl_conf

    for m_key, lbl_src, conf_src, lbl_dst, conf_dst in (
        ("maps", "maps_label", "maps_confidence", "MAPS", "MAPS_Confidence"),
        ("stellar", "stellar_label", "stellar_confidence", "STELLAR", "STELLAR_Confidence"),
        ("astir", "astir_label", "astir_confidence", "ASTIR", "ASTIR_Confidence"),
    ):
        m_df = pd.read_csv(spec.out_dir / f"{m_key}_predictions.csv")
        _assert_full_align(m_df, m_key)
        assert m_df[lbl_src].notna().all(), f"Unexpected NaNs in {spec.block} {lbl_src}"
        conf_vals = m_df[conf_src].to_numpy(dtype=np.float64)
        assert np.isfinite(conf_vals).all(), (
            f"Unexpected non-finite values in {spec.block} {conf_src}"
        )
        df_out[lbl_dst] = m_df[lbl_src].astype(str).to_numpy(dtype=object)
        df_out[conf_dst] = conf_vals

    nim_df = pd.read_csv(spec.out_dir / "nimbus_predictions.csv")
    if spec.block == "A":
        nim_lbl = np.full(n_rows, None, dtype=object)
        nim_conf = np.full(n_rows, None, dtype=object)
        matched_imaged_rows = 0
        for core in cores_imaged:
            sub_idx = np.flatnonzero(file_arr == core)
            nim_sub = nim_df[nim_df["file"].astype(str) == core]
            assert len(nim_sub) == len(sub_idx), (
                f"Block A Nimbus row count mismatch on {core}: {len(nim_sub)} vs {len(sub_idx)}"
            )
            assert np.allclose(nim_sub["voron_x"].to_numpy(dtype=np.float64), vx_arr[sub_idx]), (
                f"Block A Nimbus voron_x mismatch on {core}"
            )
            assert np.allclose(nim_sub["voron_y"].to_numpy(dtype=np.float64), vy_arr[sub_idx]), (
                f"Block A Nimbus voron_y mismatch on {core}"
            )
            assert nim_sub["nimbus_label"].notna().all()
            c_vals = nim_sub["nimbus_confidence"].to_numpy(dtype=np.float64)
            assert np.isfinite(c_vals).all()
            nim_lbl[sub_idx] = nim_sub["nimbus_label"].astype(str).to_numpy(dtype=object)
            nim_conf[sub_idx] = c_vals.tolist()
            matched_imaged_rows += len(sub_idx)

        assert matched_imaged_rows == len(nim_df), (
            f"Block A Nimbus imaged match mismatch: {matched_imaged_rows} != {len(nim_df)}"
        )
        unimaged_mask = ~np.isin(file_arr, list(cores_imaged))
        assert all(x is None for x in nim_lbl[unimaged_mask])
        assert all(x is None for x in nim_conf[unimaged_mask])
        df_out["Nimbus"] = nim_lbl
        df_out["Nimbus_Confidence"] = nim_conf
    else:
        _assert_full_align(nim_df, "nimbus")
        assert nim_df["nimbus_label"].notna().all(), (
            f"Unexpected NaNs in {spec.block} nimbus_label"
        )
        nim_conf_vals = nim_df["nimbus_confidence"].to_numpy(dtype=np.float64)
        assert np.isfinite(nim_conf_vals).all()
        df_out["Nimbus"] = nim_df["nimbus_label"].astype(str).to_numpy(dtype=object)
        df_out["Nimbus_Confidence"] = nim_conf_vals

    assert list(df_out.columns) == list(df_orig.columns) + list(APPENDED_COLS)
    assert len(df_out.columns) == ORIGINAL_COL_COUNT + len(APPENDED_COLS) == 41

    label_cols = {
        "HITLEnsemble": df_out["HITLEnsemble"].to_numpy(dtype=object),
        "HITLEnsemble_PriorOnly": df_out["HITLEnsemble_PriorOnly"].to_numpy(dtype=object),
        "MAPS": df_out["MAPS"].to_numpy(dtype=object),
        "STELLAR": df_out["STELLAR"].to_numpy(dtype=object),
        "ASTIR": df_out["ASTIR"].to_numpy(dtype=object),
        "Nimbus": df_out["Nimbus"].to_numpy(dtype=object),
    }
    return df_out, label_cols


def write_and_verify_block_workbook(
    spec: BlockSpec,
    df_orig: pd.DataFrame,
    df_out: pd.DataFrame,
    ch_names_17: Sequence[str],
    cores_imaged: Sequence[str],
    block_comp_df: pd.DataFrame,
    summaries: Dict[str, Dict[str, Any]],
    lineage_classes: Sequence[str],
    target_excel_dir: Path,
) -> None:
    """Atomically write ``Sheet1`` + ``Metrics_Summary``, verify round-trip and ``IrisDataAdapter``."""
    target_excel_dir.mkdir(parents=True, exist_ok=True)
    locks = check_excel_lock_files(target_excel_dir, workbooks=(spec.workbook_name,))
    if locks:
        raise RuntimeError(
            f"Close active Excel lock file(s) in {target_excel_dir} before writing: "
            f"{[p.name for p in locks]}"
        )

    target_xlsx = target_excel_dir / spec.workbook_name
    tmp_xlsx = target_xlsx.with_name(f"{target_xlsx.stem}.tmp.xlsx")
    if tmp_xlsx.exists():
        tmp_xlsx.unlink()

    t0 = time.perf_counter()
    wb = openpyxl.Workbook(write_only=True)
    try:
        try:
            ws1 = wb.create_sheet(title="Sheet1")
            ws1.append(list(df_out.columns))
            col_lists = [_col_to_excel_list(df_out[c]) for c in df_out.columns]
            for row in zip(*col_lists):
                ws1.append(row)

            ws2 = wb.create_sheet(title="Metrics_Summary")
            is_lin = df_orig["GROUP"].isin(lineage_classes).to_numpy()
            ws2.append([f"IRIS Block {spec.block} Phenotyping Summary", spec.workbook_name])
            ws2.append(["Total Cells", int(len(df_orig))])
            ws2.append(["Canonical Lineage Cells (12 classes)", int(is_lin.sum())])
            ws2.append(["Imaged Cores", f"{len(cores_imaged)} / {int(df_orig['file'].nunique())}"])
            ws2.append([])

            ws2.append(["12-Class Method Comparison"])
            ws2.append(list(block_comp_df.columns))
            comp_lists = [_col_to_excel_list(block_comp_df[c]) for c in block_comp_df.columns]
            for row in zip(*comp_lists):
                ws2.append(row)

            ws2.append([])
            ws2.append(["Per-Class F1 Breakdown (12 Canonical Lineage Classes)"])
            m_keys = [
                "hitl_ensemble",
                "maps",
                "stellar",
                "hitl_ensemble_prior_only",
                "astir",
                "nimbus",
            ]
            m_headers = [
                "Canonical Lineage Class",
                "Support",
                "HITLEnsemble",
                "MAPS",
                "STELLAR",
                "HITLEnsemble_PriorOnly",
                "ASTIR",
                "Nimbus",
            ]
            ws2.append(m_headers)
            for ct in lineage_classes:
                f1_vals = [float(summaries[k]["per_class_metrics"][ct]["f1"]) for k in m_keys]
                supp = int(summaries["hitl_ensemble"]["per_class_metrics"][ct]["support"])
                ws2.append([ct, supp] + f1_vals)

            wb.save(tmp_xlsx)
        finally:
            wb.close()

        wb_chk = openpyxl.load_workbook(tmp_xlsx, read_only=True, data_only=True)
        try:
            assert wb_chk.sheetnames == ["Sheet1", "Metrics_Summary"], (
                f"Unexpected sheets in {tmp_xlsx}: {wb_chk.sheetnames}"
            )
        finally:
            wb_chk.close()

        rt_df = pd.read_excel(tmp_xlsx, sheet_name="Sheet1")
        assert rt_df.shape == (len(df_orig), 41), (
            f"Round-trip shape {rt_df.shape} != {(len(df_orig), 41)}"
        )
        assert list(rt_df.columns) == list(df_out.columns)
        assert (
            rt_df["file"].astype(str).to_numpy() == df_orig["file"].astype(str).to_numpy()
        ).all()
        assert np.allclose(
            rt_df["voron_x"].to_numpy(dtype=np.float64),
            df_orig["voron_x"].to_numpy(dtype=np.float64),
        )
        assert np.allclose(
            rt_df["voron_y"].to_numpy(dtype=np.float64),
            df_orig["voron_y"].to_numpy(dtype=np.float64),
        )

        for col in APPENDED_COLS:
            if spec.block == "A" and col in ("Nimbus", "Nimbus_Confidence"):
                im_m = rt_df["file"].astype(str).isin(set(cores_imaged)).to_numpy()
                assert rt_df.loc[im_m, col].notna().all(), (
                    f"Block A {col} has NaNs on imaged rows"
                )
                assert rt_df.loc[~im_m, col].isna().all(), (
                    f"Block A {col} not blank on unimaged rows"
                )
            else:
                assert rt_df[col].notna().all(), f"Block {spec.block} {col} has unexpected NaNs"

        ms_rt = pd.read_excel(tmp_xlsx, sheet_name="Metrics_Summary")
        assert not ms_rt.empty

        adapter = IrisDataAdapter.from_file(tmp_xlsx)
        assert adapter.normalised.shape[0] == len(df_orig)
        assert adapter.markers == list(ch_names_17), (
            f"IrisDataAdapter detected markers {adapter.markers} != {list(ch_names_17)}"
        )
        assert len(adapter.markers) == 17
        for col in APPENDED_COLS:
            assert col in adapter.normalised.columns
            assert col not in adapter.markers

        os.replace(tmp_xlsx, target_xlsx)
        log_msg(
            f"Block {spec.block}: verified & atomically wrote {target_xlsx} "
            f"(shape={rt_df.shape}, 17 markers verified) in {time.perf_counter() - t0:.1f}s."
        )
        del rt_df, ms_rt, adapter, col_lists
        gc.collect()
    except Exception:
        if tmp_xlsx.exists():
            tmp_xlsx.unlink()
        raise


def finalize_all_multiblock(
    data_dir: Path,
    output_root: Path,
    prior_df: pd.DataFrame,
    *,
    skip_excel_write: bool = False,
    output_excel_dir: Optional[Path] = None,
    in_place_excel: bool = False,
    mirror_block_a: bool = False,
    strict_paper: bool = False,
) -> pd.DataFrame:
    """Finalize Blocks A/B/C summaries, pooled ABC metrics, and optional 41-col Excel workbooks."""
    d_dir = Path(data_dir).expanduser().resolve()
    out_root = Path(output_root).expanduser().resolve()
    backup_dir = out_root / "original_backups"
    target_excel_dir = (
        Path(output_excel_dir).expanduser().resolve()
        if output_excel_dir is not None
        else (d_dir if in_place_excel else out_root / "excel_workbooks")
    )

    if not skip_excel_write:
        locks = check_excel_lock_files(target_excel_dir)
        if locks:
            raise RuntimeError(
                f"Close Excel lock file(s) in {target_excel_dir} before Excel export: "
                f"{[p.name for p in locks]}"
            )

    block_specs = get_block_specs(d_dir, output_root=out_root)
    lineage_classes = [str(c) for c in prior_df.index]

    pooled_true_all: List[np.ndarray] = []
    pooled_preds_all: Dict[str, List[np.ndarray]] = {
        "HITLEnsemble": [],
        "MAPS": [],
        "STELLAR": [],
        "HITLEnsemble_PriorOnly": [],
        "ASTIR": [],
        "Nimbus": [],
    }
    pooled_true_nimbus: List[np.ndarray] = []
    pooled_unass_z: List[pd.DataFrame] = []
    pooled_unass_preds: Dict[str, List[np.ndarray]] = {k: [] for k in pooled_preds_all}
    pooled_unass_confs: Dict[str, List[np.ndarray]] = {k: [] for k in pooled_preds_all}
    pooled_unass_z_nim: List[pd.DataFrame] = []
    pooled_unass_preds_nim: List[np.ndarray] = []
    pooled_unass_confs_nim: List[np.ndarray] = []

    cross_rows: List[pd.DataFrame] = []
    block_summaries: Dict[str, Dict[str, Dict[str, Any]]] = {}
    block_counts: Dict[str, Dict[str, int]] = {}

    for block_key in ("A", "B", "C"):
        spec = block_specs[block_key]
        if not skip_excel_write and target_excel_dir == d_dir:
            backup_xlsx = ensure_pristine_backup(spec, d_dir, backup_dir)
            df_orig = pd.read_excel(backup_xlsx, sheet_name="Sheet1")
        else:
            df_orig = load_block_raw_df(spec, d_dir, backup_dir=backup_dir)

        assert len(df_orig.columns) == ORIGINAL_COL_COUNT
        ch_names_17 = pd.read_excel(spec.channel_xlsx)["markers"].astype(str).tolist()
        assert list(df_orig.columns[4:21]) == ch_names_17
        bio_14_markers = [c for c in ch_names_17 if c not in TECH_CHANNELS]
        cores_imaged = sorted(
            p.name.replace("_image.tiff", "") for p in spec.image_dir.glob("*_image.tiff")
        )
        imaged_mask = df_orig["file"].astype(str).isin(set(cores_imaged)).to_numpy()
        fold0_test_mask = np.zeros(len(df_orig), dtype=bool)

        ctx_tmp = {
            "spec": spec,
            "df": df_orig,
            "z_df": compute_cohort_marker_z(df_orig, bio_14_markers, cofactor=5.0),
            "ch_names_17": ch_names_17,
            "bio_14_markers": bio_14_markers,
            "lineage_classes": lineage_classes,
            "cores_imaged": cores_imaged,
            "imaged_mask": imaged_mask,
            "fold0_test_mask": fold0_test_mask,
            "n_cores": int(df_orig["file"].nunique()),
        }
        summaries = finalize_block_outputs(
            ctx_tmp,
            prior_df,
            mirror_block_a_root=(d_dir if mirror_block_a else None),
        )
        if summaries is None:
            raise FileNotFoundError(
                f"Block {block_key} is missing one or more method summaries in {spec.out_dir}."
            )
        block_summaries[block_key] = summaries
        block_comp_df = pd.read_csv(spec.out_dir / "block_comparison.csv")
        cross_rows.append(block_comp_df[block_comp_df["comparison_scope"] == "primary_eval"].copy())

        df_out, label_cols = align_block_predictions_for_excel(spec, df_orig, cores_imaged)
        if not skip_excel_write:
            write_and_verify_block_workbook(
                spec,
                df_orig,
                df_out,
                ch_names_17,
                cores_imaged,
                block_comp_df,
                summaries,
                lineage_classes,
                target_excel_dir=target_excel_dir,
            )

        is_lin = df_orig["GROUP"].isin(lineage_classes).to_numpy()
        y_lin = df_orig.loc[is_lin, "GROUP"].astype(str).to_numpy()
        pooled_true_all.append(y_lin)
        for m_name in ("HITLEnsemble", "MAPS", "STELLAR", "HITLEnsemble_PriorOnly", "ASTIR"):
            pooled_preds_all[m_name].append(label_cols[m_name][is_lin].astype(str))

        is_lin_nim = is_lin & pd.notna(label_cols["Nimbus"])
        pooled_true_nimbus.append(df_orig.loc[is_lin_nim, "GROUP"].astype(str).to_numpy())
        pooled_preds_all["Nimbus"].append(label_cols["Nimbus"][is_lin_nim].astype(str))

        z_prior = ctx_tmp["z_df"][[str(c) for c in prior_df.columns]]
        is_unass = (df_orig["GROUP"].fillna("") == "Unassigned").to_numpy()
        pooled_unass_z.append(z_prior.iloc[is_unass])
        hitl_csv = pd.read_csv(spec.out_dir / "hitl_ensemble_predictions.csv")
        for m_name in ("HITLEnsemble", "MAPS", "STELLAR", "HITLEnsemble_PriorOnly", "ASTIR"):
            if m_name == "HITLEnsemble":
                pooled_unass_preds[m_name].append(
                    df_out["HITLEnsemble_OpenWorld"].to_numpy()[is_unass]
                )
                pooled_unass_confs[m_name].append(
                    df_out["HITLEnsemble_Confidence"].to_numpy(dtype=float)[is_unass]
                )
            elif m_name == "HITLEnsemble_PriorOnly":
                pooled_unass_preds[m_name].append(
                    hitl_csv["prior_only_open_world_label"].astype(str).to_numpy()[is_unass]
                )
                pooled_unass_confs[m_name].append(
                    hitl_csv["prior_only_confidence"].to_numpy(dtype=float)[is_unass]
                )
            else:
                pooled_unass_preds[m_name].append(label_cols[m_name][is_unass].astype(str))
                pooled_unass_confs[m_name].append(
                    df_out[f"{m_name}_Confidence"].to_numpy(dtype=float)[is_unass]
                )

        is_unass_nim = is_unass & pd.notna(label_cols["Nimbus"])
        pooled_unass_z_nim.append(z_prior.iloc[is_unass_nim])
        pooled_unass_preds_nim.append(label_cols["Nimbus"][is_unass_nim].astype(str))
        pooled_unass_confs_nim.append(
            pd.to_numeric(df_out["Nimbus_Confidence"], errors="coerce")
            .to_numpy(dtype=float)[is_unass_nim]
        )

        block_counts[block_key] = {
            "total": int(len(df_orig)),
            "cores": int(df_orig["file"].nunique()),
            "imaged_cores": int(len(cores_imaged)),
            "lineage": int(is_lin.sum()),
            "unassigned": int(is_unass.sum()),
            "nan": int(df_orig["GROUP"].isna().sum()),
        }
        del df_orig, df_out, ctx_tmp
        gc.collect()

    expected_pooled_lin = sum(int(v["lineage"]) for v in block_counts.values())
    y_true_pool = np.concatenate(pooled_true_all)
    assert len(y_true_pool) == expected_pooled_lin, (
        f"Expected {expected_pooled_lin:,} pooled lineage cells across Blocks A+B+C, "
        f"got {len(y_true_pool):,}"
    )
    y_true_nim_pool = np.concatenate(pooled_true_nimbus)
    if strict_paper:
        assert len(y_true_pool) == 326475, (
            f"Strict paper mode expected 326,475 pooled lineage cells, got {len(y_true_pool):,}"
        )
        assert len(y_true_nim_pool) == 312117, (
            f"Strict paper mode expected 312,117 Nimbus lineage cells, got {len(y_true_nim_pool):,}"
        )
    z_unass_df = pd.concat(pooled_unass_z, ignore_index=True)
    z_unass_df["GROUP"] = "Unassigned"
    z_unass_nim_df = pd.concat(pooled_unass_z_nim, ignore_index=True)
    z_unass_nim_df["GROUP"] = "Unassigned"

    pooled_rows: List[Dict[str, Any]] = []
    pooled_per_class_f1: Dict[str, Dict[str, float]] = {}
    pooled_supports: Dict[str, int] = {}
    method_meta = [
        ("hitl_ensemble", "HITLEnsemble", "HITLEnsemblePhenotyper", "pooled_184_cores_5fold_al_oof"),
        ("maps", "MAPS", "MAPSPhenotyper", "pooled_184_cores_5fold_group_oof"),
        ("stellar", "STELLAR", "STELLARPhenotyper", "pooled_184_cores_5fold_group_oof"),
        (
            "hitl_ensemble_prior_only",
            "HITLEnsemble_PriorOnly",
            "HITLEnsemblePhenotyper",
            "pooled_184_cores_zero_label_stages_1_to_3",
        ),
        ("astir", "ASTIR", "ASTIRPhenotyper", "pooled_184_cores_unsupervised"),
        ("nimbus", "Nimbus", "NimbusPhenotyper", "pooled_182_imaged_cores_zero_shot"),
    ]
    for s_key, m_name, adapter_name, proto_str in method_meta:
        if m_name == "Nimbus":
            yt = y_true_nim_pool
            yp = np.concatenate(pooled_preds_all["Nimbus"])
            zu_df = z_unass_nim_df
            yp_u = np.concatenate(pooled_unass_preds_nim)
            yc_u = np.concatenate(pooled_unass_confs_nim)
        else:
            yt = y_true_pool
            yp = np.concatenate(pooled_preds_all[m_name])
            zu_df = z_unass_df
            yp_u = np.concatenate(pooled_unass_preds[m_name])
            yc_u = np.concatenate(pooled_unass_confs[m_name])

        ev_p, pc_p = evaluate_lineage_subset(yt, yp, lineage_classes)
        pooled_per_class_f1[m_name] = {
            str(idx): float(r["f1"]) for idx, r in pc_p.iterrows()
        }
        if m_name == "HITLEnsemble":
            pooled_supports = {str(idx): int(r["support"]) for idx, r in pc_p.iterrows()}

        un_rec = evaluate_unassigned_recovery(
            zu_df,
            zu_df[[str(c) for c in prior_df.columns]],
            yp_u,
            yc_u,
            prior_df,
            lineage_classes,
            group_filter="Unassigned",
        )
        total_rt = sum(float(block_summaries[b][s_key].get("runtime_s", 0.0)) for b in ("A", "B", "C"))
        pooled_rows.append(
            {
                "block": "Pooled_ABC",
                "comparison_scope": "primary_eval",
                "method": m_name,
                "adapter": adapter_name,
                "eval_protocol": proto_str,
                "n_eval": ev_p["n_eval"],
                "n_observed_classes": ev_p["n_observed_classes"],
                "accuracy": ev_p["accuracy"],
                "balanced_accuracy": ev_p["balanced_accuracy"],
                "macro_f1_12cls": ev_p["macro_f1_12cls"],
                "weighted_f1": ev_p["weighted_f1"],
                "cohens_kappa": ev_p["cohens_kappa"],
                "roc_auc_macro": None,
                "assigned_to_lineage_fraction": ev_p["assigned_to_lineage_fraction"],
                "assigned_only_accuracy": ev_p["assigned_only_accuracy"],
                "unassigned_n": un_rec.get("n_total"),
                "unassigned_pct_biological": un_rec.get("pct_assigned_biological"),
                "unassigned_target_marker_z": un_rec.get("mean_target_marker_arcsinh_z"),
                "unassigned_nontarget_marker_z": un_rec.get("mean_nontarget_marker_arcsinh_z"),
                "unassigned_coherence_delta_z": un_rec.get("marker_coherence_delta_z"),
                "runtime_s": total_rt,
            }
        )

    cross_df = pd.concat(cross_rows + [pd.DataFrame(pooled_rows)], ignore_index=True)
    out_root.mkdir(parents=True, exist_ok=True)
    cross_csv = out_root / "cross_block_comparison.csv"
    cross_df.to_csv(cross_csv, index=False)

    tot_cells = sum(v["total"] for v in block_counts.values())
    tot_cores = sum(v["cores"] for v in block_counts.values())
    tot_imaged = sum(v["imaged_cores"] for v in block_counts.values())
    tot_lin = sum(v["lineage"] for v in block_counts.values())
    tot_unass = sum(v["unassigned"] for v in block_counts.values())
    tot_nan = sum(v["nan"] for v in block_counts.values())

    md_lines: List[str] = [
        "# Multi-Block (A, B, C) Phenotyping & Excel Integration Summary",
        "",
        "## 1. Cohort Inventory & Channel Alignment",
        "",
        f"- **Pooled Cohort:** `{tot_cells:,}` total cells across `{tot_cores}` TMA cores "
        f"(`{tot_imaged}/{tot_cores}` imaged): `{tot_lin:,}` canonical 12-class lineage cells, "
        f"`{tot_unass:,}` `Unassigned`, `{tot_nan:,}` `NaN`.",
    ]
    for b_key in ("A", "B", "C"):
        bc = block_counts[b_key]
        md_lines.append(
            f"- **Block {b_key} (`{block_specs[b_key].workbook_name}`):** `{bc['total']:,}` cells, "
            f"`{bc['cores']}` cores (`{bc['imaged_cores']}/{bc['cores']}` imaged), "
            f"`{bc['lineage']:,}` lineage, `{bc['unassigned']:,}` `Unassigned`, `{bc['nan']:,}` `NaN`."
        )

    md_lines.extend(
        [
            "",
            "## 2. Cross-Block & Pooled 12-Class Benchmark Comparison",
            "",
            "| Block | Method | Protocol | N_eval | Acc | BalAcc | Macro-F1 (12 cls) | "
            "Weighted-F1 | Kappa | ROC-AUC | Assigned Frac | Unassigned Bio % | Unassigned Delta-Z | "
            "Runtime (s) |",
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
            "---: | ---: | ---: | ---: |",
        ]
    )
    for _, r in cross_df.iterrows():
        md_lines.append(
            f"| {r['block']} | {r['method']} | {r['eval_protocol']} | "
            f"{int(r['n_eval']):,} | {fmt_num(r['accuracy'])} | {fmt_num(r['balanced_accuracy'])} | "
            f"{fmt_num(r['macro_f1_12cls'])} | {fmt_num(r['weighted_f1'])} | "
            f"{fmt_num(r['cohens_kappa'])} | {fmt_num(r['roc_auc_macro'])} | "
            f"{fmt_num(r['assigned_to_lineage_fraction'])} | "
            f"{fmt_num(r['unassigned_pct_biological'], '{:.2f}%')} | "
            f"{fmt_num(r['unassigned_coherence_delta_z'], '{:+.4f}')} | "
            f"{fmt_num(r['runtime_s'], '{:.1f}')} |"
        )

    md_lines.extend(
        [
            "",
            f"## 3. Pooled Per-Class F1 Breakdown ({len(y_true_pool):,} Canonical Lineage Cells)",
            "",
            "| Canonical Lineage Class | Pooled Support | HITLEnsemble | MAPS | STELLAR | "
            f"HITLEnsemble_PriorOnly | ASTIR | Nimbus ({len(y_true_nim_pool):,}) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for ct in lineage_classes:
        md_lines.append(
            f"| `{ct}` | {pooled_supports[ct]:,} | "
            f"{pooled_per_class_f1['HITLEnsemble'][ct]:.4f} | "
            f"{pooled_per_class_f1['MAPS'][ct]:.4f} | "
            f"{pooled_per_class_f1['STELLAR'][ct]:.4f} | "
            f"{pooled_per_class_f1['HITLEnsemble_PriorOnly'][ct]:.4f} | "
            f"{pooled_per_class_f1['ASTIR'][ct]:.4f} | "
            f"{pooled_per_class_f1['Nimbus'][ct]:.4f} |"
        )

    md_lines.append("")
    (out_root / "HIGHLIGHTS_AND_TAKEAWAYS.md").write_text("\n".join(md_lines), encoding="utf-8")
    log_msg(f"Finalized cross-block comparison CSV ({cross_csv}) and HIGHLIGHTS_AND_TAKEAWAYS.md.")
    return cross_df
