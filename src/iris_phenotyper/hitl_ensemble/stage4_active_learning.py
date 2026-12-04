"""Stage 4: Active Learning Graduation & Iterative Retraining.

- Integrates human reviews (``HUMAN_VERIFIED`` and ``VERIFIED_UNASSIGNED``) with boundary-tie graduation decay.
- Retrains and recalibrates ensemble base learners and updates cohort AnnData state.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial import cKDTree
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import ShuffleSplit, StratifiedGroupKFold, StratifiedShuffleSplit

from .adata_io import save_cohort_adata, update_adata_stage3
from .config import (
    ARCSINH_COFACTOR,
    CONFLICT_VIOLATION_THRESHOLD,
    DEFAULT_PROTEIN_MARKERS,
    GROUP_COL,
    IMBALANCE_STRATEGY,
    MORPHOLOGICAL_FEATURES,
    N_CV_FOLDS,
    RANDOM_STATE,
    HITLEnsembleConfig,
)
from .schema_bridge import detect_available_markers
from .stage1_seeds import (
    apply_prior_calibrator,
    compute_prior_similarity_scores,
    is_derived_prior_feature,
)
from .stage2_models import (
    Stage2Result,
    TemperatureCalibrator,
    _as_1d_int,
    build_model,
    calibrate_model,
    encode_labels,
    extract_feature_importances,
    fit_with_strategy,
    prepare_features,
    save_model_bundle,
    split_subtrain_calibration,
)
from .stage3_ensemble import (
    Stage3Result,
    _build_prior_cal_dict,
    map_triage_reason_to_category,
    run_stage3_ensemble,
)

_TOP2_PARSE_RE = re.compile(r"^(.+?)\s*\(\s*[\d.]+%\s*\)\s*,\s*(.+?)\s*\(\s*[\d.]+%\s*\)$")
_TOP2_SINGLE_RE = re.compile(r"^\s*(.+?)\s*\(\s*([\d.]+)\s*(%?)\s*\)\s*$")
_TOP2_PAIR_RE = re.compile(
    r"^\s*(.+?)\s*\(\s*([\d.]+)\s*(%?)\s*\)\s*[,/]\s*(.+?)\s*\(\s*([\d.]+)\s*(%?)\s*\)\s*$"
)


@dataclass
class ActiveLearningRoundResult:
    """Container for one active-learning feedback and retraining round."""

    round_num: int
    merged_corpus_df: pd.DataFrame
    stage2_res: Stage2Result
    stage3_res: Stage3Result
    al_support: Dict[str, Any]
    new_classes: List[str]
    round_summary: Dict[str, Any]
    convergence_df: pd.DataFrame
    sub_idx: np.ndarray
    cal_idx: np.ndarray
    dry_run: bool


@dataclass
class HITLMicroCluster:
    """Biologically stratified micro-cluster of flagged cells for bulk HITL review."""

    cluster_id: str
    triage_category: str
    candidate_label: str
    runner_up_label: str
    n_cells: int
    mean_confidence: float
    mean_agreement: float
    mean_conflict: float
    marker_summary: str
    prototype_cell_ids: List[Any]
    prototype_df_indices: List[Any]
    member_df_indices: List[Any]
    member_cell_ids: List[Any]
    marker_signature: str = ""
    top2_summary: str = ""
    display_name: str = ""
    candidate_pct: float = 0.0
    runner_up_pct: float = 0.0
    cohesion_score: float = 1.0


def _to_python_scalar(val: Any) -> Any:
    """Convert numpy scalar values cleanly to native Python scalars."""
    return val.item() if hasattr(val, "item") else val


def _score_to_pct(num_val: float, has_pct_sign: bool = False) -> float:
    """Convert a probability [0, 1] or percentage [0, 100] scalar into [0, 100]."""
    if not np.isfinite(num_val):
        return 0.0
    pct = num_val if has_pct_sign or num_val > 1.0 else num_val * 100.0
    return float(np.clip(pct, 0.0, 100.0))


def _parse_top2_text(
    raw_val: Any,
) -> Optional[Tuple[str, float, Optional[str], float]]:
    """Parse ``top2_candidates`` string supporting float (0.54) and percent (54%) formats."""
    if raw_val is None or pd.isna(raw_val):
        return None
    txt = str(raw_val).strip()
    if not txt or txt.lower() in ("nan", "none", "n/a"):
        return None
    m_pair = _TOP2_PAIR_RE.match(txt)
    if m_pair:
        lbl1 = m_pair.group(1).strip() or "Unassigned"
        pct1 = _score_to_pct(float(m_pair.group(2)), bool(m_pair.group(3)))
        lbl2 = m_pair.group(4).strip()
        pct2 = _score_to_pct(float(m_pair.group(5)), bool(m_pair.group(6)))
        return lbl1, pct1, lbl2 or None, pct2
    m_single = _TOP2_SINGLE_RE.match(txt)
    if m_single:
        lbl1 = m_single.group(1).strip() or "Unassigned"
        pct1 = _score_to_pct(float(m_single.group(2)), bool(m_single.group(3)))
        return lbl1, pct1, None, 0.0
    return None


def _format_top2_pair(
    lbl1: str,
    pct1: float,
    lbl2: Optional[str],
    pct2: float,
    *,
    min_second_pct: float = 5.0,
) -> str:
    """Format top-1 / top-2 phenotype badge string cleanly without cell IDs."""
    clean1 = (lbl1 or "Unassigned").strip() or "Unassigned"
    clean2 = (lbl2 or "").strip()
    if clean2 and clean2 != clean1 and pct2 >= float(min_second_pct):
        return f"{clean1} ({pct1:.0f}%) / {clean2} ({pct2:.0f}%)"
    return f"{clean1} ({pct1:.0f}%)"


def format_cell_top2_badge(
    row: Mapping[str, Any],
    probs_row: Optional[Sequence[float]] = None,
    class_names: Optional[Sequence[str]] = None,
    *,
    min_second_pct: float = 5.0,
) -> str:
    """Format a concise cell phenotype confidence badge without cell IDs.

    Computes ``"Top1 (54%) / Top2 (39%)"`` (or ``"Top1 (92%)"`` when ``p2 < min_second_pct``
    or only one candidate exists) from ``(probs_row, class_names)``, falling back to
    ``row["top2_candidates"]`` or label/confidence metadata columns.
    """
    if probs_row is not None and class_names is not None:
        names = [str(c).strip() for c in class_names]
        p_arr = np.asarray(probs_row, dtype=float).ravel()
        if len(names) > 0 and len(p_arr) == len(names):
            p_arr = np.where(np.isfinite(p_arr) & (p_arr > 0.0), p_arr, 0.0)
            p_max = float(np.max(p_arr))
            p_sum = float(np.sum(p_arr))
            pcts = p_arr * 100.0 if (p_max <= 1.0 + 1e-6 and p_sum <= 1.5) else p_arr
            pcts = np.clip(pcts, 0.0, 100.0)
            order = np.argsort(-pcts, kind="mergesort")
            lbl1 = names[int(order[0])] or "Unassigned"
            pct1 = float(pcts[int(order[0])])
            lbl2 = names[int(order[1])] if len(order) >= 2 else None
            pct2 = float(pcts[int(order[1])]) if len(order) >= 2 else 0.0
            return _format_top2_pair(lbl1, pct1, lbl2, pct2, min_second_pct=min_second_pct)

    if row is not None:
        parsed = _parse_top2_text(row.get("top2_candidates"))
        if parsed is not None:
            return _format_top2_pair(*parsed, min_second_pct=min_second_pct)

    lbl = ""
    if row is not None:
        for col in ("candidate_label", "ensemble_label", "hc_label", "final_phenotype"):
            val = row.get(col)
            if val is not None and not pd.isna(val):
                s = str(val).strip()
                if s and s.lower() not in ("nan", "none", "n/a"):
                    lbl = s
                    break
    if not lbl:
        lbl = "Unassigned"

    score_pct: Optional[float] = None
    if row is not None:
        for scol in ("ensemble_confidence", "sim_best_score"):
            sv = row.get(scol)
            if sv is not None and not pd.isna(sv):
                try:
                    fval = float(sv)
                except (TypeError, ValueError):
                    continue
                if np.isfinite(fval):
                    score_pct = _score_to_pct(fval, has_pct_sign=False)
                    break

    if score_pct is not None:
        return f"{lbl} ({score_pct:.0f}%)"
    return lbl


def _extract_runner_up_label(row_top2: Any, candidate_label: str) -> str:
    """Extract runner-up phenotype from ``top2_candidates`` string."""
    txt = "" if row_top2 is None or pd.isna(row_top2) else str(row_top2).strip()
    if txt:
        m = _TOP2_PARSE_RE.match(txt)
        if m:
            first, second = m.group(1).strip(), m.group(2).strip()
            if first and first != candidate_label:
                return first
            if second:
                return second
    return candidate_label or "Unassigned"


def _compute_triage_category_series(df: pd.DataFrame) -> pd.Series:
    """Ensure every row has a valid ``triage_category`` string without mutating *df*."""
    n_rows = len(df)
    if n_rows == 0:
        return pd.Series(dtype=object, index=df.index)

    has_existing = "triage_category" in df.columns
    existing = (
        df["triage_category"].fillna("").astype(str).str.strip()
        if has_existing
        else pd.Series("", index=df.index, dtype=object)
    )
    need_fill = existing == ""
    if has_existing and not need_fill.any():
        return existing

    reasons = (
        df["triage_reason"].fillna("").astype(str)
        if "triage_reason" in df.columns
        else pd.Series("", index=df.index, dtype=object)
    )
    flags = (
        df["triage_flags"].fillna("").astype(str)
        if "triage_flags" in df.columns
        else pd.Series("", index=df.index, dtype=object)
    )
    confs = (
        df["confidence_level"].fillna("LOW").astype(str)
        if "confidence_level" in df.columns
        else pd.Series("LOW", index=df.index, dtype=object)
    )

    filled = existing.tolist()
    for pos, (need, r, f, c) in enumerate(
        zip(need_fill.tolist(), reasons.tolist(), flags.tolist(), confs.tolist())
    ):
        if need:
            token = r if (r and r != "none") else f
            filled[pos] = map_triage_reason_to_category(token, c)
    return pd.Series(filled, index=df.index, dtype=object)


def apply_pan_negative_auto_unassign(
    df_working: pd.DataFrame,
    enabled: bool = True,
) -> pd.DataFrame:
    """Reversibly transition pending ``Pan-Negative Unstained`` LOW cells to/from Unassigned."""
    out = df_working.copy()
    out["triage_category"] = _compute_triage_category_series(out)

    is_low = (
        out["confidence_level"].fillna("").astype(str).str.strip().str.upper() == "LOW"
        if "confidence_level" in out.columns
        else pd.Series(True, index=out.index)
    )
    if "review_status" not in out.columns:
        out["review_status"] = np.where(is_low, "pending", "not_required")
    if "final_phenotype" not in out.columns:
        if "ensemble_label" in out.columns:
            out["final_phenotype"] = out["ensemble_label"].fillna("Unassigned").astype(str)
        elif "candidate_label" in out.columns:
            out["final_phenotype"] = out["candidate_label"].fillna("Unassigned").astype(str)
        else:
            out["final_phenotype"] = "Unassigned"

    if len(out) == 0:
        return out

    rev_s = out["review_status"].fillna("").astype(str).str.strip().str.lower()
    cat_s = out["triage_category"].fillna("").astype(str).str.strip()

    if enabled:
        mask = is_low & (cat_s == "Pan-Negative Unstained") & (rev_s == "pending")
        if mask.any():
            out.loc[mask, "review_status"] = "auto_unassigned"
            out.loc[mask, "final_phenotype"] = "Unassigned"
    else:
        restore_mask = rev_s == "auto_unassigned"
        if restore_mask.any():
            out.loc[restore_mask, "review_status"] = "pending"
            if "candidate_label" in out.columns:
                cand_s = out.loc[restore_mask, "candidate_label"]
                fallback_s = (
                    out.loc[restore_mask, "ensemble_label"]
                    if "ensemble_label" in out.columns
                    else pd.Series("Unassigned", index=cand_s.index)
                )
                valid_cand = cand_s.notna() & (cand_s.astype(str).str.strip() != "")
                out.loc[restore_mask, "final_phenotype"] = (
                    cand_s.where(valid_cand, fallback_s).fillna("Unassigned").astype(str)
                )
            elif "ensemble_label" in out.columns:
                out.loc[restore_mask, "final_phenotype"] = (
                    out.loc[restore_mask, "ensemble_label"].fillna("Unassigned").astype(str)
                )
            else:
                out.loc[restore_mask, "final_phenotype"] = "Unassigned"

    return out


def initialize_review_table(
    df_pred: pd.DataFrame,
    prev_working: Optional[pd.DataFrame] = None,
    *,
    auto_assign_pan_negative: bool = False,
) -> pd.DataFrame:
    """Initialize Stage 4 working review table from Stage 3 predictions cleanly."""
    out = df_pred.copy()
    out["triage_category"] = _compute_triage_category_series(out)

    is_low = (
        out["confidence_level"].fillna("").astype(str).str.strip().str.upper() == "LOW"
        if "confidence_level" in out.columns
        else pd.Series(False, index=out.index)
    )
    out["review_status"] = np.where(is_low, "pending", "not_required")
    out["human_label"] = ""
    out["review_notes"] = ""
    out["reviewed_round"] = -1
    if "ensemble_label" in out.columns:
        out["final_phenotype"] = out["ensemble_label"].fillna("Unassigned").astype(str)
    elif "candidate_label" in out.columns:
        out["final_phenotype"] = out["candidate_label"].fillna("Unassigned").astype(str)
    else:
        out["final_phenotype"] = "Unassigned"

    if (
        prev_working is not None
        and not prev_working.empty
        and "cell_id" in prev_working.columns
        and "cell_id" in out.columns
        and "review_status" in prev_working.columns
    ):
        rev_prev = prev_working.drop_duplicates(subset=["cell_id"], keep="last").set_index(
            "cell_id"
        )
        rev_mask_prev = (
            rev_prev["review_status"].fillna("").astype(str).str.strip().str.lower() == "reviewed"
        )
        rev_prev = rev_prev[rev_mask_prev]
        if not rev_prev.empty:
            cid_to_idx = {cid: idx for idx, cid in zip(out.index, out["cell_id"].tolist())}
            has_notes = "review_notes" in rev_prev.columns
            has_round = "reviewed_round" in rev_prev.columns
            has_hlabel = "human_label" in rev_prev.columns
            for cid, prev_row in rev_prev.iterrows():
                target_idx = cid_to_idx.get(cid)
                if target_idx is None:
                    continue
                h_lbl = (
                    ""
                    if not has_hlabel or pd.isna(prev_row["human_label"])
                    else str(prev_row["human_label"]).strip()
                )
                notes = (
                    ""
                    if not has_notes or pd.isna(prev_row["review_notes"])
                    else str(prev_row["review_notes"])
                )
                r_round = (
                    0
                    if not has_round or pd.isna(prev_row["reviewed_round"])
                    else int(prev_row["reviewed_round"])
                )
                out.at[target_idx, "review_status"] = "reviewed"
                out.at[target_idx, "human_label"] = h_lbl
                out.at[target_idx, "review_notes"] = notes
                out.at[target_idx, "reviewed_round"] = r_round
                if h_lbl:
                    out.at[target_idx, "final_phenotype"] = h_lbl

    if auto_assign_pan_negative:
        out = apply_pan_negative_auto_unassign(out, enabled=True)

    out.attrs = dict(df_pred.attrs)
    return out


def _compute_status_filter_mask(df_working: pd.DataFrame, status_filter: str) -> np.ndarray:
    """Compute boolean row mask matching *status_filter* on *df_working*."""
    flt = str(status_filter or "pending").strip().lower().replace(" ", "_")
    has_rev = "review_status" in df_working.columns
    has_conf = "confidence_level" in df_working.columns
    rev_s = (
        df_working["review_status"].fillna("").astype(str).str.strip().str.lower()
        if has_rev
        else pd.Series("", index=df_working.index)
    )
    conf_s = (
        df_working["confidence_level"].fillna("").astype(str).str.strip().str.upper()
        if has_conf
        else pd.Series("LOW", index=df_working.index)
    )

    if flt in ("pending", "pending_low"):
        if has_rev:
            mask = (
                (conf_s == "LOW") & rev_s.isin(["pending", "", "nan", "none"])
                if has_conf
                else (rev_s == "pending")
            )
        else:
            mask = (conf_s == "LOW") if has_conf else np.ones(len(df_working), dtype=bool)
    elif flt == "auto_unassigned":
        mask = (rev_s == "auto_unassigned") if has_rev else np.zeros(len(df_working), dtype=bool)
    elif flt == "reviewed":
        if has_rev:
            mask = rev_s == "reviewed"
        elif has_conf:
            mask = conf_s.isin(["HUMAN_VERIFIED", "VERIFIED_UNASSIGNED"])
        else:
            mask = np.zeros(len(df_working), dtype=bool)
    elif flt == "all_low":
        if has_conf:
            mask = conf_s == "LOW"
        elif has_rev:
            mask = rev_s.isin(["pending", "auto_unassigned"])
        else:
            mask = np.ones(len(df_working), dtype=bool)
    elif flt == "all":
        mask = np.ones(len(df_working), dtype=bool)
    else:
        raise ValueError(
            f"Unsupported status_filter {status_filter!r}; expected one of "
            "('pending', 'auto_unassigned', 'reviewed', 'all_low', 'all')."
        )
    return np.asarray(mask, dtype=bool)


def _resolve_cluster_markers(
    df_working: pd.DataFrame,
    markers: Optional[Sequence[str]],
    cal_thresh_df: Optional[pd.DataFrame],
) -> List[str]:
    """Resolve available marker column names for micro-cluster expression analysis."""
    if markers is not None:
        return [str(m) for m in markers if str(m) in df_working.columns]
    if cal_thresh_df is not None and not cal_thresh_df.empty and "marker" in cal_thresh_df.columns:
        cal_cols = [str(m) for m in cal_thresh_df["marker"] if str(m) in df_working.columns]
        if cal_cols:
            return cal_cols
    attr_markers = df_working.attrs.get("phenotyping_markers")
    if isinstance(attr_markers, (list, tuple)):
        attr_cols = [str(m) for m in attr_markers if str(m) in df_working.columns]
        if attr_cols:
            return attr_cols
    def_cols = [m for m in DEFAULT_PROTEIN_MARKERS if m in df_working.columns]
    if def_cols:
        return def_cols
    return [
        str(m)
        for m in detect_available_markers(df_working)
        if str(m) in df_working.columns
        and not str(m).startswith("raw::")
        and not is_derived_prior_feature(m)
    ]


def _compute_marker_z_matrix(
    df_working: pd.DataFrame,
    avail_markers: Sequence[str],
    cofactor: float,
    cal_thresh_df: Optional[pd.DataFrame],
) -> np.ndarray:
    """Compute calibrated or robustly standardized arcsinh Z-scores clipped to [-4, 6]."""
    if not avail_markers:
        return np.empty((len(df_working), 0), dtype=float)

    eff_cofactor = max(float(cofactor), 1e-6)
    raw_vals = (
        df_working[list(avail_markers)]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0.0)
        .to_numpy(dtype=float)
    )
    arc_vals = np.arcsinh(np.clip(raw_vals, 0.0, None) / eff_cofactor)

    cal_idx: Optional[pd.DataFrame] = None
    if cal_thresh_df is not None and not cal_thresh_df.empty and "marker" in cal_thresh_df.columns:
        tmp = cal_thresh_df.drop_duplicates(subset=["marker"], keep="last").copy()
        tmp["marker"] = tmp["marker"].astype(str)
        cal_idx = tmp.set_index("marker")

    z_mat = np.empty_like(arc_vals, dtype=float)
    for j, m in enumerate(avail_markers):
        col = arc_vals[:, j]
        tau_val: Optional[float] = None
        scale_val: Optional[float] = None
        if cal_idx is not None and m in cal_idx.index:
            c_row = cal_idx.loc[m]
            for t_col in ("final_pos_threshold_z", "tau_z", "gmm_threshold_z"):
                if t_col in cal_idx.columns:
                    cand_t = pd.to_numeric(c_row[t_col], errors="coerce")
                    if np.isfinite(cand_t):
                        tau_val = float(cand_t)
                        break
            for s_col in ("scale_z", "iqr", "scale"):
                if s_col in cal_idx.columns:
                    cand_s = pd.to_numeric(c_row[s_col], errors="coerce")
                    if np.isfinite(cand_s):
                        scale_val = float(cand_s)
                        break

        if tau_val is not None:
            if scale_val is None:
                med = float(np.median(col))
                mad = float(np.median(np.abs(col - med)))
                scale_val = max(1.4826 * mad, float(np.std(col)), 0.25)
            z_col = (col - tau_val) / max(scale_val, 0.25)
        else:
            med = float(np.median(col))
            mad = float(np.median(np.abs(col - med)))
            sd = float(np.std(col))
            denom = max(1.4826 * mad, sd, 1e-3)
            z_col = (col - med) / denom

        z_mat[:, j] = np.clip(z_col, -4.0, 6.0)

    return np.nan_to_num(z_mat, nan=0.0, posinf=6.0, neginf=-4.0)


def _build_latent_matrix(
    z_bucket: np.ndarray,
    probs_bucket: Optional[np.ndarray],
) -> np.ndarray:
    """Build L2-normalized expression matrix lightly fused with 0.30 * ensemble probs."""
    if z_bucket.shape[1] > 0:
        norms = np.linalg.norm(z_bucket, axis=1, keepdims=True)
        z_norm = np.where(norms > 1e-6, z_bucket / np.maximum(norms, 1e-6), 0.0)
    else:
        z_norm = np.empty((len(z_bucket), 0), dtype=float)

    if probs_bucket is not None and probs_bucket.shape[1] > 0:
        p_sum = np.maximum(np.sum(probs_bucket, axis=1, keepdims=True), 1e-12)
        p_feat = 0.30 * (probs_bucket / p_sum)
        x_lat = np.hstack([z_norm, p_feat]) if z_norm.shape[1] > 0 else p_feat
    else:
        x_lat = z_norm

    return np.nan_to_num(x_lat, nan=0.0, posinf=0.0, neginf=0.0)


def _split_oversized_group(
    grp_pos: np.ndarray,
    x_lat: np.ndarray,
    eff_max_size: int,
    *,
    max_groups_allowed: Optional[int] = None,
) -> List[np.ndarray]:
    """Recursively sub-split an oversized group along its Ward hierarchy."""
    if len(grp_pos) <= eff_max_size:
        return [grp_pos]
    if max_groups_allowed is not None and max_groups_allowed <= 1:
        return [grp_pos]

    x_sub = x_lat[grp_pos]
    if x_sub.shape[1] > 0 and len(np.unique(np.round(x_sub, 8), axis=0)) >= 2:
        z_link = linkage(x_sub, method="ward")
        lbls = fcluster(z_link, t=2, criterion="maxclust")
        halves = [grp_pos[lbls == cid] for cid in np.unique(lbls)]
        if len(halves) >= 2 and all(len(h) < len(grp_pos) for h in halves):
            out: List[np.ndarray] = []
            for i, h in enumerate(halves):
                rem_budget = (
                    None
                    if max_groups_allowed is None
                    else max(1, max_groups_allowed - len(out) - (len(halves) - i - 1))
                )
                out.extend(
                    _split_oversized_group(
                        h, x_lat, eff_max_size, max_groups_allowed=rem_budget
                    )
                )
            return out

    return [grp_pos[i : i + eff_max_size] for i in range(0, len(grp_pos), eff_max_size)]


def _cluster_expression_bucket(
    x_lat: np.ndarray,
    *,
    resolution: float,
    max_cluster_size: int,
    random_state: int,
    target_limit: Optional[int] = None,
) -> List[np.ndarray]:
    """Partition cells into expression-coherent micro-clusters via Leiden or Ward fallback."""
    n_cells = len(x_lat)
    if n_cells == 0:
        return []

    eff_res = max(float(resolution), 0.25)
    eff_max_size = max(4, int(round(max(1, int(max_cluster_size)) * 1.5 / max(eff_res, 0.5))))
    if n_cells == 1:
        return [np.array([0], dtype=int)]

    if x_lat.shape[1] == 0 or len(np.unique(np.round(x_lat, 8), axis=0)) < 2:
        if target_limit is not None and target_limit <= 1:
            return [np.arange(n_cells, dtype=int)]
        return [
            np.arange(i, min(n_cells, i + eff_max_size), dtype=int)
            for i in range(0, n_cells, eff_max_size)
        ]

    groups: Optional[List[np.ndarray]] = None
    if n_cells >= 16 and target_limit is None:
        try:
            from iris_phenotyper.clustering import run_leiden

            k_nn = min(15, max(4, int(round(np.sqrt(n_cells)))))
            lbl_codes = run_leiden(
                x_lat.astype(np.float32),
                n_neighbors=k_nn,
                resolution=float(resolution),
                random_state=int(random_state),
            )
            groups = [np.flatnonzero(lbl_codes == c) for c in np.unique(lbl_codes)]
        except Exception:
            groups = None

    if groups is None:
        k_target = int(
            np.clip(int(round(np.sqrt(n_cells / 1.5) * eff_res)), 1, max(1, n_cells // 2))
        )
        if target_limit is not None:
            k_target = min(k_target, max(1, int(target_limit)))
        if k_target <= 1:
            groups = [np.arange(n_cells, dtype=int)]
        else:
            z_link = linkage(x_lat, method="ward")
            raw_lbls = fcluster(z_link, t=k_target, criterion="maxclust")
            groups = [np.flatnonzero(raw_lbls == cid) for cid in np.unique(raw_lbls)]

    final_groups: List[np.ndarray] = []
    for idx_g, grp in enumerate(groups):
        if len(grp) == 0:
            continue
        if len(grp) > eff_max_size:
            rem_limit = (
                None
                if target_limit is None
                else max(1, int(target_limit) - len(final_groups) - (len(groups) - idx_g - 1))
            )
            final_groups.extend(
                _split_oversized_group(grp, x_lat, eff_max_size, max_groups_allowed=rem_limit)
            )
        else:
            final_groups.append(grp)
    return final_groups


_NUCLEAR_COUNTERSTAIN_EXACT: frozenset[str] = frozenset(
    {
        "dapi",
        "hoechst",
        "hoechst33342",
        "hoechst33258",
        "dna",
        "dna1",
        "dna2",
        "ir191",
        "ir193",
        "191ir",
        "193ir",
        "nuclear",
        "nucleus",
        "nuclei",
        "histoneh3",
        "hh3",
        "draq5",
        "sytox",
        "topro3",
        "propidiumiodide",
    }
)
_NUCLEAR_COUNTERSTAIN_PREFIXES: Tuple[str, ...] = (
    "dapi",
    "hoechst",
    "dna1",
    "dna2",
    "histoneh3",
)


def _normalize_marker_name(marker: Any) -> str:
    """Normalize a marker name to lowercase alphanumeric characters."""
    return re.sub(r"[^a-z0-9]", "", str(marker or "").strip().lower())


def is_nuclear_counterstain_marker(marker: str) -> bool:
    """Return True if *marker* is a nuclear DNA/counterstain channel."""
    norm = _normalize_marker_name(marker)
    if not norm:
        return False
    return norm in _NUCLEAR_COUNTERSTAIN_EXACT or norm.startswith(_NUCLEAR_COUNTERSTAIN_PREFIXES)


def _build_marker_resolver(
    available_markers: Sequence[str],
) -> Tuple[List[str], Callable[..., Optional[str]]]:
    """Build canonical marker list and case-insensitive resolver from *available_markers*."""
    canonical: List[str] = []
    seen_lower: Set[str] = set()
    exact_map: Dict[str, str] = {}
    lower_map: Dict[str, str] = {}
    norm_map: Dict[str, str] = {}
    for raw in available_markers:
        if raw is None:
            continue
        name = str(raw)
        stripped_lower = name.strip().lower()
        if not stripped_lower or stripped_lower in seen_lower:
            continue
        seen_lower.add(stripped_lower)
        canonical.append(name)
        exact_map[name] = name
        exact_map.setdefault(name.strip(), name)
        lower_map[stripped_lower] = name
        norm_k = _normalize_marker_name(name)
        if norm_k:
            norm_map.setdefault(norm_k, name)

    non_nuclear_set = {m for m in canonical if not is_nuclear_counterstain_marker(m)}

    def _resolve(candidate: Any, *, non_nuclear_only: bool = True) -> Optional[str]:
        if candidate is None:
            return None
        raw_str = str(candidate)
        match = exact_map.get(raw_str)
        if match is None:
            txt = raw_str.strip()
            if not txt:
                return None
            match = exact_map.get(txt) or lower_map.get(txt.lower())
            if match is None:
                norm_k = _normalize_marker_name(txt)
                if norm_k:
                    match = norm_map.get(norm_k)
        if match is None:
            return None
        if non_nuclear_only and match not in non_nuclear_set:
            return None
        return match

    return canonical, _resolve


def _select_primary_nuclear_marker(canonical_markers: Sequence[str]) -> Optional[str]:
    """Select at most one nuclear counterstain (DAPI > Hoechst > first nuclear match)."""
    best_key: Optional[Tuple[int, int]] = None
    best_marker: Optional[str] = None
    for idx, m in enumerate(canonical_markers):
        if not is_nuclear_counterstain_marker(m):
            continue
        norm = _normalize_marker_name(m)
        if norm == "dapi":
            tier = 0
        elif norm.startswith("dapi"):
            tier = 1
        elif norm == "hoechst" or norm.startswith("hoechst"):
            tier = 2
        else:
            tier = 3
        key = (tier, idx)
        if best_key is None or key < best_key:
            best_key = key
            best_marker = m
    return best_marker


def _prepare_prior_index_view(prior_df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    """Return *prior_df* indexed by cell-type labels when possible."""
    if prior_df is None or not isinstance(prior_df, pd.DataFrame) or prior_df.empty:
        return None
    if isinstance(prior_df.index, pd.RangeIndex):
        for col in (
            "CellTypes",
            "CellType",
            "cell_types",
            "cell_type",
            "Phenotype",
            "phenotype",
            "label",
        ):
            if col in prior_df.columns:
                return prior_df.set_index(col)
    return prior_df


def _lookup_prior_row(prior_df: Optional[pd.DataFrame], label: str) -> Optional[pd.Series]:
    """Look up a phenotype row in *prior_df* (exact first, then case-insensitive)."""
    lbl = str(label or "").strip()
    if not lbl or prior_df is None or prior_df.empty:
        return None
    if lbl in prior_df.index:
        row = prior_df.loc[lbl]
        return row.iloc[0] if isinstance(row, pd.DataFrame) else row
    lbl_low = lbl.lower()
    for pos, idx_val in enumerate(prior_df.index):
        if idx_val is not None and not pd.isna(idx_val):
            if str(idx_val).strip().lower() == lbl_low:
                return prior_df.iloc[pos]
    return None


def _coerce_prior_binary(val: Any) -> float:
    """Coerce a prior matrix entry to float (1.0, 0.0, or NaN)."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return float("nan")
    if isinstance(val, (bool, np.bool_)):
        return 1.0 if val else 0.0
    if isinstance(val, str):
        s = val.strip().lower()
        if s in {"", "nan", "none", "na", "n/a"}:
            return float("nan")
        if s in {"+", "pos", "positive", "true", "yes"}:
            return 1.0
        if s in {"-", "neg", "negative", "false", "no"}:
            return 0.0
    try:
        return float(pd.to_numeric(val, errors="coerce"))
    except (TypeError, ValueError):
        return float("nan")


def _extract_prior_focus_markers(
    prior_df: Optional[pd.DataFrame],
    candidate_label: str,
    runner_up_label: str,
    resolve_fn: Callable[..., Optional[str]],
) -> List[str]:
    """Order non-nuclear markers by prior discrimination then positivity."""
    prior_view = _prepare_prior_index_view(prior_df)
    if prior_view is None:
        return []

    col_pairs: List[Tuple[Any, str]] = []
    seen_canon: Set[str] = set()
    for col in prior_view.columns:
        canon = resolve_fn(col, non_nuclear_only=True)
        if canon is not None and canon not in seen_canon:
            seen_canon.add(canon)
            col_pairs.append((col, canon))
    if not col_pairs:
        return []

    cand_row = _lookup_prior_row(prior_view, candidate_label)
    rup_row = _lookup_prior_row(prior_view, runner_up_label)
    same_label = (
        str(candidate_label or "").strip().lower() == str(runner_up_label or "").strip().lower()
    )

    def _is_pos(v: float) -> bool:
        return bool(np.isfinite(v) and np.isclose(v, 1.0))

    def _is_zero(v: float) -> bool:
        return bool(np.isfinite(v) and v <= 0.0)

    ordered: List[str] = []
    if cand_row is not None and rup_row is not None and not same_label:
        tiers: Tuple[List[str], List[str], List[str], List[str]] = ([], [], [], [])
        for col, canon in col_pairs:
            v_cand = _coerce_prior_binary(cand_row[col])
            v_rup = _coerce_prior_binary(rup_row[col])
            cand_pos = _is_pos(v_cand)
            rup_pos = _is_pos(v_rup)
            if cand_pos and _is_zero(v_rup):
                tiers[0].append(canon)
            elif rup_pos and _is_zero(v_cand):
                tiers[1].append(canon)
            elif cand_pos and not rup_pos:
                tiers[2].append(canon)
            elif rup_pos and not cand_pos:
                tiers[3].append(canon)
        for bucket in tiers:
            ordered.extend(bucket)

    if cand_row is not None:
        for col, canon in col_pairs:
            if _is_pos(_coerce_prior_binary(cand_row[col])):
                ordered.append(canon)

    if rup_row is not None and not same_label:
        for col, canon in col_pairs:
            if _is_pos(_coerce_prior_binary(rup_row[col])):
                ordered.append(canon)

    return ordered


def _parse_signature_markers(
    marker_signature: str,
    resolve_fn: Callable[..., Optional[str]],
) -> List[str]:
    """Extract canonical non-nuclear markers from a formatted ``marker_signature`` string."""
    sig = str(marker_signature or "").strip()
    if not sig or sig.lower() in {"pan-low / negative", "no markers", "none", "nan", "n/a"}:
        return []

    found: List[str] = []
    for raw_tok in re.split(r"[\s,;]+", sig):
        tok = raw_tok.strip().strip("()[]{}")
        if not tok or tok == "/":
            continue
        cand = resolve_fn(tok, non_nuclear_only=True)
        if cand is None:
            stripped = re.sub(r"(?i)-dim$", "", tok).rstrip("+").strip()
            if stripped:
                cand = resolve_fn(stripped, non_nuclear_only=True)
        if cand is None and "/" in tok:
            for sub_tok in tok.split("/"):
                sub_clean = re.sub(r"(?i)-dim$", "", sub_tok.strip()).rstrip("+").strip()
                sub_cand = resolve_fn(sub_clean, non_nuclear_only=True)
                if sub_cand is not None:
                    found.append(sub_cand)
        elif cand is not None:
            found.append(cand)
    return found


def _rank_markers_by_expression(
    row_or_df: Any,
    canonical_markers: Sequence[str],
    resolve_fn: Callable[..., Optional[str]],
) -> List[str]:
    """Rank non-nuclear markers by mean numeric expression in *row_or_df* descending."""
    if row_or_df is None:
        return []

    scores: Dict[str, float] = {}
    if isinstance(row_or_df, pd.DataFrame):
        if row_or_df.empty:
            return []
        for col_idx, col in enumerate(row_or_df.columns):
            canon = resolve_fn(col, non_nuclear_only=True)
            if canon is None or canon in scores:
                continue
            vals = pd.to_numeric(row_or_df.iloc[:, col_idx], errors="coerce").to_numpy(dtype=float)
            finite = vals[np.isfinite(vals)]
            if finite.size > 0:
                scores[canon] = float(np.mean(finite))
    elif isinstance(row_or_df, (Mapping, pd.Series)):
        for key, val in row_or_df.items():
            canon = resolve_fn(key, non_nuclear_only=True)
            if canon is None or canon in scores:
                continue
            if isinstance(val, (list, tuple, np.ndarray, pd.Series, pd.Index)):
                arr = np.asarray(val).ravel()
                vals_f = pd.to_numeric(arr, errors="coerce").astype(float)
                finite = vals_f[np.isfinite(vals_f)]
                if finite.size > 0:
                    scores[canon] = float(np.mean(finite))
            else:
                num = pd.to_numeric(val, errors="coerce")
                if num is not None and not pd.isna(num) and np.isfinite(float(num)):
                    scores[canon] = float(num)
    else:
        return []

    if not scores:
        return []

    pos_order = {m: idx for idx, m in enumerate(canonical_markers)}
    return sorted(scores.keys(), key=lambda m: (-scores[m], pos_order.get(m, 0)))


def select_cluster_focus_markers(
    available_markers: Sequence[str],
    *,
    prior_df: Optional[pd.DataFrame] = None,
    candidate_label: str = "",
    runner_up_label: str = "",
    marker_signature: str = "",
    row_or_df: Any = None,
    max_lineage_markers: int = 4,
) -> List[str]:
    """Select ordered deduplicated defining + nuclear focus channels from *available_markers*."""
    if not available_markers:
        return []

    canonical, resolve_marker = _build_marker_resolver(available_markers)
    if not canonical:
        return []

    selected: List[str] = []
    nuclear_marker = _select_primary_nuclear_marker(canonical)
    if nuclear_marker is not None:
        selected.append(nuclear_marker)

    eff_max_lineage = max(0, int(max_lineage_markers))
    if eff_max_lineage == 0:
        return selected

    lineage: List[str] = []
    seen_lineage: Set[str] = set()

    def _add_lineage(marker: Optional[str]) -> None:
        if marker is not None and marker not in seen_lineage and len(lineage) < eff_max_lineage:
            seen_lineage.add(marker)
            lineage.append(marker)

    for marker in _extract_prior_focus_markers(
        prior_df, candidate_label, runner_up_label, resolve_marker
    ):
        _add_lineage(marker)

    for marker in _parse_signature_markers(marker_signature, resolve_marker):
        _add_lineage(marker)

    expr_fill_target = min(3, eff_max_lineage)
    if row_or_df is not None and len(lineage) < expr_fill_target:
        for marker in _rank_markers_by_expression(row_or_df, canonical, resolve_marker):
            if len(lineage) >= expr_fill_target:
                break
            _add_lineage(marker)

    return selected + lineage


def _format_marker_signature(
    avail_markers: Sequence[str],
    z_mean: np.ndarray,
) -> Tuple[str, str]:
    """Compute biological ``marker_signature`` and legacy ``marker_summary`` strings."""
    n_use = min(len(avail_markers), len(z_mean))
    if n_use == 0:
        return "No Markers", "No markers"

    cand_indices = [
        j for j in range(n_use) if not is_nuclear_counterstain_marker(avail_markers[j])
    ]
    if len(cand_indices) == 0:
        cand_indices = list(range(n_use))

    top_idx = sorted(
        cand_indices,
        key=lambda j: -float(z_mean[j]) if np.isfinite(z_mean[j]) else float("inf"),
    )[: min(3, len(cand_indices))]
    marker_summary = ", ".join(f"{avail_markers[j]} ({z_mean[j]:+.2f}z)" for j in top_idx)

    if float(z_mean[top_idx[0]]) < -0.15:
        return "Pan-Low / Negative", marker_summary

    tokens: List[str] = []
    for j in top_idx:
        zv = float(z_mean[j])
        m = avail_markers[j]
        if zv >= 0.45:
            tokens.append(f"{m}+")
        elif zv >= -0.15:
            tokens.append(f"{m}-dim")
    marker_signature = " ".join(tokens) if tokens else "Pan-Low / Negative"
    return marker_signature, marker_summary


def _summarize_cluster_top2(
    sub_bucket: pd.DataFrame,
    grp_pos: np.ndarray,
    probs_bucket: Optional[np.ndarray],
    class_names: Optional[Sequence[str]],
) -> Tuple[str, float, str, float, str]:
    """Compute cluster mean top-2 phenotype labels, percentages, and formatted summary."""
    if (
        probs_bucket is not None
        and class_names is not None
        and len(class_names) == probs_bucket.shape[1]
        and len(class_names) > 0
    ):
        mean_p = np.mean(probs_bucket[grp_pos], axis=0)
        mean_p = np.where(np.isfinite(mean_p) & (mean_p > 0.0), mean_p, 0.0)
        p_max = float(np.max(mean_p))
        p_sum = float(np.sum(mean_p))
        pcts = mean_p * 100.0 if (p_max <= 1.0 + 1e-6 and p_sum <= 1.5) else mean_p
        pcts = np.clip(pcts, 0.0, 100.0)
        order = np.argsort(-pcts, kind="mergesort")
        cand_lbl = str(class_names[int(order[0])]).strip() or "Unassigned"
        cand_pct = float(pcts[int(order[0])])
        if len(order) >= 2:
            rup_lbl = str(class_names[int(order[1])]).strip() or cand_lbl
            rup_pct = float(pcts[int(order[1])])
        else:
            rup_lbl = cand_lbl
            rup_pct = 0.0
    else:
        class_mass: Dict[str, float] = {}
        top2_col = (
            sub_bucket["top2_candidates"].iloc[grp_pos].tolist()
            if "top2_candidates" in sub_bucket.columns
            else [None] * len(grp_pos)
        )
        sub_slice = sub_bucket.iloc[grp_pos]
        for row_i, raw_t2 in enumerate(top2_col):
            parsed = _parse_top2_text(raw_t2)
            if parsed is not None:
                l1, p1, l2, p2 = parsed
                class_mass[l1] = class_mass.get(l1, 0.0) + p1
                if l2:
                    class_mass[l2] = class_mass.get(l2, 0.0) + p2
            else:
                row_s = sub_slice.iloc[row_i]
                lbl = ""
                for col in ("candidate_label", "ensemble_label", "hc_label", "final_phenotype"):
                    if col in sub_slice.columns and not pd.isna(row_s[col]):
                        s = str(row_s[col]).strip()
                        if s and s.lower() not in ("nan", "none", "n/a"):
                            lbl = s
                            break
                lbl = lbl or "Unassigned"
                conf_pct = 50.0
                for scol in ("ensemble_confidence", "sim_best_score"):
                    if scol in sub_slice.columns and not pd.isna(row_s[scol]):
                        val = pd.to_numeric(row_s[scol], errors="coerce")
                        if np.isfinite(val):
                            conf_pct = _score_to_pct(float(val), has_pct_sign=False)
                            break
                class_mass[lbl] = class_mass.get(lbl, 0.0) + conf_pct

        n_mem = max(len(grp_pos), 1)
        ranked = sorted(
            ((k, v / n_mem) for k, v in class_mass.items()),
            key=lambda kv: (-kv[1], kv[0]),
        )
        if ranked:
            cand_lbl = ranked[0][0]
            cand_pct = float(np.clip(ranked[0][1], 0.0, 100.0))
            if len(ranked) >= 2:
                rup_lbl = ranked[1][0]
                rup_pct = float(np.clip(ranked[1][1], 0.0, 100.0))
            else:
                rup_lbl = cand_lbl
                rup_pct = 0.0
        else:
            cand_lbl, cand_pct, rup_lbl, rup_pct = "Unassigned", 0.0, "Unassigned", 0.0

    top2_summary = _format_top2_pair(
        cand_lbl,
        cand_pct,
        rup_lbl if rup_lbl != cand_lbl else None,
        rup_pct,
        min_second_pct=5.0,
    )
    return cand_lbl, cand_pct, rup_lbl, rup_pct, top2_summary


def _compute_cohesion_score(z_grp: np.ndarray) -> float:
    """Compute bounded cluster cohesion score in [0, 1] from Euclidean centroid spread."""
    if len(z_grp) <= 1 or z_grp.shape[1] == 0:
        return 1.0
    centroid = np.mean(z_grp, axis=0, keepdims=True)
    mean_dist = float(np.mean(np.linalg.norm(z_grp - centroid, axis=1)))
    if not np.isfinite(mean_dist):
        return 1.0
    return float(np.clip(1.0 / (1.0 + max(mean_dist, 0.0)), 0.0, 1.0))


def _build_hitl_micro_clusters_legacy(
    df_working: pd.DataFrame,
    mask_arr: np.ndarray,
    avail_markers: Sequence[str],
    *,
    target_total_clusters: int = 60,
    n_prototypes: int = 16,
    cofactor: float = ARCSINH_COFACTOR,
    random_state: int = RANDOM_STATE,
) -> List[HITLMicroCluster]:
    """Legacy triage-stratified MiniBatchKMeans micro-clustering path."""
    z_global = _compute_marker_z_matrix(df_working, avail_markers, cofactor, cal_thresh_df=None)
    sub = df_working.loc[mask_arr]
    z_sub = z_global[mask_arr]

    cat_vals = _compute_triage_category_series(sub).tolist()
    cand_col = (
        "candidate_label"
        if "candidate_label" in sub.columns
        else ("ensemble_label" if "ensemble_label" in sub.columns else None)
    )
    cand_vals = (
        sub[cand_col].fillna("Unassigned").astype(str).tolist()
        if cand_col is not None
        else ["Unassigned"] * len(sub)
    )

    top2_vals = (
        sub["top2_candidates"].tolist() if "top2_candidates" in sub.columns else [None] * len(sub)
    )
    if "runner_up_label" in sub.columns:
        rup_vals = [
            str(v).strip()
            if (v is not None and not pd.isna(v) and str(v).strip())
            else _extract_runner_up_label(t2, c)
            for v, t2, c in zip(sub["runner_up_label"].tolist(), top2_vals, cand_vals)
        ]
    elif "top2_candidates" in sub.columns:
        rup_vals = [_extract_runner_up_label(t2, c) for t2, c in zip(top2_vals, cand_vals)]
    else:
        rup_vals = list(cand_vals)

    strata_pos: Dict[Tuple[str, str, str], List[int]] = {}
    for pos, (cat_v, cand_v, rup_v) in enumerate(zip(cat_vals, cand_vals, rup_vals)):
        strata_pos.setdefault((str(cat_v), str(cand_v), str(rup_v)), []).append(pos)

    eff_target = max(1, int(target_total_clusters))
    if len(strata_pos) > eff_target:
        merged_pos: Dict[Tuple[str, str, str], List[int]] = {}
        for (cat_v, cand_v, rup_v), pos_list in strata_pos.items():
            new_rup = "Mixed Runner-Up" if len(pos_list) < 5 else rup_v
            merged_pos.setdefault((cat_v, cand_v, new_rup), []).extend(pos_list)
        strata_pos = merged_pos

    if len(strata_pos) > eff_target:
        by_cat_cand: Dict[Tuple[str, str], List[Tuple[str, List[int]]]] = {}
        for (cat_v, cand_v, rup_v), pos_list in strata_pos.items():
            by_cat_cand.setdefault((cat_v, cand_v), []).append((rup_v, pos_list))
        candidates_to_merge: List[Tuple[int, Tuple[str, str], str]] = []
        for cc, entries in by_cat_cand.items():
            if len(entries) > 1:
                for rup_v, pos_list in entries:
                    if rup_v != "Mixed Runner-Up":
                        candidates_to_merge.append((len(pos_list), cc, rup_v))
        candidates_to_merge.sort(key=lambda x: x[0])
        total_strata = sum(len(v) for v in by_cat_cand.values())
        for _, cc, rup_v in candidates_to_merge:
            if total_strata <= eff_target:
                break
            entries = by_cat_cand[cc]
            if len(entries) <= 1:
                continue
            old_len = len(entries)
            new_entries: List[Tuple[str, List[int]]] = []
            mixed_acc: List[int] = []
            for r, plist in entries:
                if r == rup_v or r == "Mixed Runner-Up":
                    mixed_acc.extend(plist)
                else:
                    new_entries.append((r, plist))
            new_entries.append(("Mixed Runner-Up", mixed_acc))
            by_cat_cand[cc] = new_entries
            total_strata += len(new_entries) - old_len
        strata_pos = {
            (cc[0], cc[1], r): plist
            for cc, entries in by_cat_cand.items()
            for r, plist in entries
        }

    strata_keys = sorted(strata_pos.keys(), key=lambda k: (-len(strata_pos[k]), k))
    total_budget = min(eff_target, len(sub))
    alloc_k: Dict[Tuple[str, str, str], int] = {k: 1 for k in strata_keys}
    remaining = total_budget - len(strata_keys)
    if remaining > 0:
        weights = {k: float(np.sqrt(len(strata_pos[k]))) for k in strata_keys}
        w_sum = max(sum(weights.values()), 1e-12)
        ideals = {k: total_budget * (weights[k] / w_sum) for k in strata_keys}
        while remaining > 0:
            eligible = [k for k in strata_keys if alloc_k[k] < len(strata_pos[k])]
            if not eligible:
                break
            best_k = max(eligible, key=lambda k: (ideals[k] - alloc_k[k], weights[k]))
            alloc_k[best_k] += 1
            remaining -= 1

    conf_arr = (
        pd.to_numeric(sub["ensemble_confidence"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        if "ensemble_confidence" in sub.columns
        else np.zeros(len(sub), dtype=float)
    )
    agr_arr = (
        pd.to_numeric(sub["ensemble_agreement"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        if "ensemble_agreement" in sub.columns
        else np.zeros(len(sub), dtype=float)
    )
    cfl_arr = (
        pd.to_numeric(sub["max_conflict_score"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        if "max_conflict_score" in sub.columns
        else np.zeros(len(sub), dtype=float)
    )
    sub_indices = list(sub.index)
    sub_cids = sub["cell_id"].tolist() if "cell_id" in sub.columns else list(sub.index)
    eff_proto = max(1, int(n_prototypes))

    clusters: List[HITLMicroCluster] = []
    for key in strata_keys:
        pos_arr = np.asarray(strata_pos[key], dtype=int)
        k_sub = alloc_k[key]
        z_stratum = z_sub[pos_arr]

        if k_sub > 1 and len(pos_arr) > 1 and z_stratum.shape[1] > 0:
            n_unique = len(np.unique(np.round(z_stratum, 8), axis=0))
            eff_k = min(k_sub, len(pos_arr), n_unique)
        else:
            eff_k = 1

        if eff_k > 1:
            km = MiniBatchKMeans(
                n_clusters=eff_k,
                random_state=random_state,
                n_init=3,
                batch_size=min(256, len(pos_arr)),
            )
            labels = km.fit_predict(z_stratum)
            groups = [pos_arr[labels == cid] for cid in sorted(np.unique(labels))]
        else:
            groups = [pos_arr]

        cat_v, cand_v, rup_v = key
        for grp_pos in groups:
            if len(grp_pos) == 0:
                continue
            if z_sub.shape[1] > 0:
                z_grp = z_sub[grp_pos]
                centroid = np.mean(z_grp, axis=0, keepdims=True)
                dists = np.linalg.norm(z_grp - centroid, axis=1)
                order = np.argsort(dists, kind="mergesort")
                mean_z = np.mean(z_grp, axis=0)
                marker_sig, marker_summary = _format_marker_signature(avail_markers, mean_z)
                cohesion = _compute_cohesion_score(z_grp)
            else:
                order = np.arange(len(grp_pos), dtype=int)
                marker_sig, marker_summary = "No Markers", "No markers"
                cohesion = 1.0

            ordered_pos = grp_pos[order]
            proto_pos = ordered_pos[: min(eff_proto, len(ordered_pos))]
            c_lbl, c_pct, r_lbl, r_pct, t2_sum = _summarize_cluster_top2(
                sub, ordered_pos, probs_bucket=None, class_names=None
            )
            clusters.append(
                HITLMicroCluster(
                    cluster_id="",
                    triage_category=cat_v,
                    candidate_label=cand_v or c_lbl,
                    runner_up_label=rup_v or r_lbl,
                    n_cells=int(len(ordered_pos)),
                    mean_confidence=float(np.mean(conf_arr[ordered_pos])),
                    mean_agreement=float(np.mean(agr_arr[ordered_pos])),
                    mean_conflict=float(np.mean(cfl_arr[ordered_pos])),
                    marker_summary=marker_summary,
                    prototype_cell_ids=[_to_python_scalar(sub_cids[p]) for p in proto_pos],
                    prototype_df_indices=[_to_python_scalar(sub_indices[p]) for p in proto_pos],
                    member_df_indices=[_to_python_scalar(sub_indices[p]) for p in ordered_pos],
                    member_cell_ids=[_to_python_scalar(sub_cids[p]) for p in ordered_pos],
                    marker_signature=marker_sig,
                    top2_summary=t2_sum,
                    display_name=f"{marker_sig} | {t2_sum}",
                    candidate_pct=c_pct,
                    runner_up_pct=r_pct,
                    cohesion_score=cohesion,
                )
            )

    clusters.sort(
        key=lambda c: (
            -c.n_cells,
            c.triage_category,
            c.candidate_label,
            c.runner_up_label,
        )
    )
    for idx, mc in enumerate(clusters):
        mc.cluster_id = f"MC-{idx + 1:03d}"
    return clusters


def build_hitl_micro_clusters(
    df_working: pd.DataFrame,
    indices: Optional[Sequence[Any]] = None,
    *,
    markers: Optional[Sequence[str]] = None,
    cofactor: float = ARCSINH_COFACTOR,
    max_cluster_size: int = 40,
    n_prototypes: int = 16,
    random_state: int = 42,
    cal_thresh_df: Optional[pd.DataFrame] = None,
    ensemble_probs: Optional[np.ndarray] = None,
    class_names: Optional[Sequence[str]] = None,
    resolution: float = 1.0,
    clustering_mode: str = "expression",
    target_total_clusters: Optional[int] = None,
    status_filter: Optional[str] = None,
) -> List[HITLMicroCluster]:
    """Cluster cells into biologically coherent expression micro-clusters for HITL review."""
    if df_working is None or df_working.empty:
        return []

    if indices is not None and markers is None:
        idx_seq = list(indices)
        if (
            len(idx_seq) > 0
            and all(isinstance(x, str) for x in idx_seq)
            and (
                any(x in df_working.columns for x in idx_seq)
                or not any(x in df_working.index for x in idx_seq)
            )
        ):
            markers = idx_seq
            indices = None

    if indices is not None:
        idx_list = list(indices)
        if len(idx_list) == 0:
            return []
        mask_arr = np.asarray(df_working.index.isin(idx_list), dtype=bool)
    else:
        mask_arr = np.ones(len(df_working), dtype=bool)

    if status_filter is not None:
        mask_arr &= _compute_status_filter_mask(df_working, status_filter)

    if not mask_arr.any():
        return []

    avail_markers = _resolve_cluster_markers(df_working, markers, cal_thresh_df)
    if str(clustering_mode or "expression").strip().lower() == "legacy":
        return _build_hitl_micro_clusters_legacy(
            df_working,
            mask_arr,
            avail_markers,
            target_total_clusters=(
                int(target_total_clusters) if target_total_clusters is not None else 60
            ),
            n_prototypes=n_prototypes,
            cofactor=cofactor,
            random_state=random_state,
        )

    z_global = _compute_marker_z_matrix(df_working, avail_markers, cofactor, cal_thresh_df)
    probs_all: Optional[np.ndarray] = None
    if ensemble_probs is not None:
        p_cand = np.asarray(ensemble_probs, dtype=float)
        if p_cand.ndim == 2 and p_cand.shape[0] == len(df_working) and p_cand.shape[1] >= 1:
            probs_all = np.where(np.isfinite(p_cand) & (p_cand > 0.0), p_cand, 0.0)

    eff_class_names: Optional[List[str]] = None
    if class_names is not None and len(class_names) > 0:
        eff_class_names = [str(c).strip() for c in class_names]
    elif isinstance(df_working.attrs.get("ensemble_classes"), (list, tuple)):
        eff_class_names = [str(c).strip() for c in df_working.attrs["ensemble_classes"]]
    if (
        probs_all is not None
        and eff_class_names is not None
        and len(eff_class_names) != probs_all.shape[1]
    ):
        eff_class_names = None

    sub = df_working.loc[mask_arr]
    z_sub = z_global[mask_arr]
    probs_sub = probs_all[mask_arr] if probs_all is not None else None

    has_rev = "review_status" in sub.columns
    has_conf = "confidence_level" in sub.columns
    rev_s = (
        sub["review_status"].fillna("").astype(str).str.strip().str.lower()
        if has_rev
        else pd.Series("", index=sub.index)
    )
    conf_s = (
        sub["confidence_level"].fillna("").astype(str).str.strip().str.upper()
        if has_conf
        else pd.Series("LOW", index=sub.index)
    )

    if has_rev:
        is_reviewed = (rev_s == "reviewed") | (
            (rev_s == "") & conf_s.isin(["HUMAN_VERIFIED", "VERIFIED_UNASSIGNED"])
        )
    elif has_conf:
        is_reviewed = conf_s.isin(["HUMAN_VERIFIED", "VERIFIED_UNASSIGNED"])
    else:
        is_reviewed = pd.Series(False, index=sub.index)

    is_reviewed_arr = np.asarray(is_reviewed, dtype=bool)
    is_pending_arr = (~is_reviewed_arr) & np.asarray(rev_s != "auto_unassigned", dtype=bool)

    bucket_specs: List[Tuple[str, np.ndarray]] = []
    if (~is_reviewed_arr).any():
        bucket_specs.append(("pending_or_auto", np.flatnonzero(~is_reviewed_arr)))
    if is_reviewed_arr.any():
        bucket_specs.append(("reviewed", np.flatnonzero(is_reviewed_arr)))

    eff_proto = max(1, int(n_prototypes))
    n_buckets = len(bucket_specs)
    records: List[Tuple[Tuple[int, float, int, str, str], HITLMicroCluster]] = []

    for b_idx, (b_name, b_pos) in enumerate(bucket_specs):
        sub_b = sub.iloc[b_pos]
        z_b = z_sub[b_pos]
        p_b = probs_sub[b_pos] if probs_sub is not None else None
        x_lat = _build_latent_matrix(z_b, p_b)

        bucket_target: Optional[int] = None
        if target_total_clusters is not None:
            rem_buckets = n_buckets - b_idx - 1
            prop = max(1, int(round(int(target_total_clusters) * len(b_pos) / max(len(sub), 1))))
            bucket_target = min(prop, max(1, int(target_total_clusters) - rem_buckets))

        groups = _cluster_expression_bucket(
            x_lat,
            resolution=resolution,
            max_cluster_size=max_cluster_size,
            random_state=random_state,
            target_limit=bucket_target,
        )

        cat_vals = _compute_triage_category_series(sub_b).tolist()
        conf_arr = (
            pd.to_numeric(sub_b["ensemble_confidence"], errors="coerce")
            .fillna(0.0)
            .to_numpy(dtype=float)
            if "ensemble_confidence" in sub_b.columns
            else None
        )
        agr_arr = (
            pd.to_numeric(sub_b["ensemble_agreement"], errors="coerce")
            .fillna(0.0)
            .to_numpy(dtype=float)
            if "ensemble_agreement" in sub_b.columns
            else np.zeros(len(sub_b), dtype=float)
        )
        cfl_arr = (
            pd.to_numeric(sub_b["max_conflict_score"], errors="coerce")
            .fillna(0.0)
            .to_numpy(dtype=float)
            if "max_conflict_score" in sub_b.columns
            else np.zeros(len(sub_b), dtype=float)
        )
        mrg_arr = (
            pd.to_numeric(sub_b["top2_prob_margin"], errors="coerce")
            .fillna(0.0)
            .to_numpy(dtype=float)
            if "top2_prob_margin" in sub_b.columns
            else None
        )
        pend_b = is_pending_arr[b_pos]
        sub_b_indices = list(sub_b.index)
        sub_b_cids = sub_b["cell_id"].tolist() if "cell_id" in sub_b.columns else list(sub_b.index)

        for grp_pos in groups:
            if len(grp_pos) == 0:
                continue
            feat_grp = x_lat[grp_pos] if x_lat.shape[1] > 0 else z_b[grp_pos]
            if feat_grp.shape[1] > 0 and len(grp_pos) > 1:
                centroid = np.mean(feat_grp, axis=0, keepdims=True)
                dists = np.linalg.norm(feat_grp - centroid, axis=1)
                order = np.argsort(dists, kind="mergesort")
            else:
                order = np.arange(len(grp_pos), dtype=int)

            ordered_pos = grp_pos[order]
            proto_pos = ordered_pos[: min(eff_proto, len(ordered_pos))]

            if z_b.shape[1] > 0:
                z_grp = z_b[ordered_pos]
                mean_z = np.mean(z_grp, axis=0)
                marker_sig, marker_summary = _format_marker_signature(avail_markers, mean_z)
                cohesion = _compute_cohesion_score(z_grp)
            else:
                marker_sig, marker_summary = "No Markers", "No markers"
                cohesion = _compute_cohesion_score(feat_grp)

            cand_lbl, cand_pct, rup_lbl, rup_pct, top2_sum = _summarize_cluster_top2(
                sub_b, ordered_pos, p_b, eff_class_names
            )
            cat_counts = Counter(str(cat_vals[p]) for p in ordered_pos)
            dom_cat = min(cat_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]

            mean_conf = (
                float(np.mean(conf_arr[ordered_pos]))
                if conf_arr is not None
                else float(cand_pct / 100.0)
            )
            mean_agr = float(np.mean(agr_arr[ordered_pos]))
            mean_cfl = float(np.mean(cfl_arr[ordered_pos]))
            if mrg_arr is not None:
                mean_margin = float(np.clip(np.mean(mrg_arr[ordered_pos]), 0.0, 1.0))
            else:
                mean_margin = float(np.clip((cand_pct - rup_pct) / 100.0, 0.0, 1.0))

            n_pending = int(np.sum(pend_b[ordered_pos]))
            if b_name == "reviewed":
                bucket_rank = 2
                impact = float(len(ordered_pos)) * (
                    1.0 - 0.4 * mean_margin + 0.3 * (1.0 - float(np.clip(mean_agr, 0.0, 1.0)))
                )
            elif n_pending > 0:
                bucket_rank = 0
                impact = float(n_pending) * (
                    1.0 - 0.4 * mean_margin + 0.3 * (1.0 - float(np.clip(mean_agr, 0.0, 1.0)))
                )
            else:
                bucket_rank = 1
                impact = float(len(ordered_pos)) * (
                    1.0 - 0.4 * mean_margin + 0.3 * (1.0 - float(np.clip(mean_agr, 0.0, 1.0)))
                )

            mc = HITLMicroCluster(
                cluster_id="",
                triage_category=dom_cat,
                candidate_label=cand_lbl,
                runner_up_label=rup_lbl,
                n_cells=int(len(ordered_pos)),
                mean_confidence=mean_conf,
                mean_agreement=mean_agr,
                mean_conflict=mean_cfl,
                marker_summary=marker_summary,
                prototype_cell_ids=[_to_python_scalar(sub_b_cids[p]) for p in proto_pos],
                prototype_df_indices=[_to_python_scalar(sub_b_indices[p]) for p in proto_pos],
                member_df_indices=[_to_python_scalar(sub_b_indices[p]) for p in ordered_pos],
                member_cell_ids=[_to_python_scalar(sub_b_cids[p]) for p in ordered_pos],
                marker_signature=marker_sig,
                top2_summary=top2_sum,
                display_name=f"{marker_sig} | {top2_sum}",
                candidate_pct=cand_pct,
                runner_up_pct=rup_pct,
                cohesion_score=cohesion,
            )
            sort_key = (bucket_rank, -impact, -mc.n_cells, marker_sig, cand_lbl)
            records.append((sort_key, mc))

    records.sort(key=lambda item: item[0])
    clusters = [mc for _, mc in records]
    for idx, mc in enumerate(clusters):
        mc.cluster_id = f"{idx + 1:03d}"
    return clusters


build_hitl_expression_clusters = build_hitl_micro_clusters


def normalize_al_pair_counts(raw_pair_counts: Optional[Mapping[Any, Any]]) -> Dict[frozenset, float]:
    """Normalize serialized AL confusion pair keys (``'A || B'``) back into ``frozenset`` keys."""
    if not raw_pair_counts:
        return {}
    normalized: Dict[frozenset, float] = {}
    for raw_key, raw_val in raw_pair_counts.items():
        try:
            val = float(raw_val)
        except (TypeError, ValueError):
            continue
        if isinstance(raw_key, frozenset):
            pair_key = frozenset(str(x).strip() for x in raw_key if str(x).strip())
        elif isinstance(raw_key, (set, tuple, list)):
            pair_key = frozenset(str(x).strip() for x in raw_key if str(x).strip())
        elif isinstance(raw_key, str):
            parts = [p.strip() for p in raw_key.split("||") if p.strip()]
            pair_key = frozenset(parts)
        else:
            continue
        if len(pair_key) >= 1:
            normalized[pair_key] = normalized.get(pair_key, 0.0) + val
    return normalized


def restore_al_support_from_adata(adata: Optional[Any]) -> Dict[str, Any]:
    """Restore ``al_support`` dictionary with ``frozenset`` keys from an AnnData ``.h5ad`` cohort."""
    raw_uns = getattr(adata, "uns", None)
    al_raw = raw_uns.get("active_learning", {}) if isinstance(raw_uns, Mapping) else {}
    if not isinstance(al_raw, Mapping):
        al_raw = {}

    pair_counts = normalize_al_pair_counts(al_raw.get("pair_counts"))
    dim_counts_raw = al_raw.get("dim_class_counts") or {}
    dim_class_counts: Dict[str, int] = {}
    if isinstance(dim_counts_raw, Mapping):
        for k, v in dim_counts_raw.items():
            try:
                dim_class_counts[str(k)] = int(v)
            except (TypeError, ValueError):
                continue

    verified_human_map: Dict[int, str] = {}
    verified_unassigned_ids: Set[int] = set()
    obs_df = getattr(adata, "obs", None)
    if isinstance(obs_df, pd.DataFrame) and "review_status" in obs_df.columns:
        cids = (
            obs_df["cell_id"].to_numpy()
            if "cell_id" in obs_df.columns
            else obs_df.index.to_numpy()
        )
        rev_s = obs_df["review_status"].fillna("").astype(str).str.strip().str.lower()
        human_col = obs_df["human_label"] if "human_label" in obs_df.columns else None
        for idx_pos, status_val in enumerate(rev_s):
            if status_val != "reviewed":
                continue
            try:
                cid = int(cids[idx_pos])
            except (TypeError, ValueError):
                continue
            if human_col is not None:
                h_raw = human_col.iloc[idx_pos]
                if pd.notna(h_raw):
                    hlabel = str(h_raw).strip()
                    if hlabel == "Unassigned":
                        verified_unassigned_ids.add(cid)
                        verified_human_map.pop(cid, None)
                    elif hlabel:
                        verified_human_map[cid] = hlabel

    return {
        "pair_counts": pair_counts,
        "dim_class_counts": dim_class_counts,
        "verified_human_map": verified_human_map,
        "verified_unassigned_ids": verified_unassigned_ids,
    }


def compute_al_graduation_support(
    reviewed_df: Optional[pd.DataFrame],
    full_eb_df: Optional[pd.DataFrame],
    cal_thresh_df: Optional[pd.DataFrame],
    prior: Optional[pd.DataFrame],
    *,
    cofactor: float = ARCSINH_COFACTOR,
    conflict_thresh: float = CONFLICT_VIOLATION_THRESHOLD,
) -> Dict[str, Any]:
    """Compute Active Learning graduation support and verified lock registries from reviews."""
    pair_counts: Dict[frozenset, float] = {}
    dim_class_counts: Dict[str, int] = {}
    verified_human_map: Dict[int, str] = {}
    verified_unassigned_ids: Set[int] = set()

    if reviewed_df is None or len(reviewed_df) == 0:
        return {
            "pair_counts": pair_counts,
            "dim_class_counts": dim_class_counts,
            "verified_human_map": verified_human_map,
            "verified_unassigned_ids": verified_unassigned_ids,
        }

    rev = reviewed_df.copy()
    if "review_status" in rev.columns:
        rev = rev[rev["review_status"].astype(str).str.lower() == "reviewed"]
    if "human_label" not in rev.columns:
        return {
            "pair_counts": pair_counts,
            "dim_class_counts": dim_class_counts,
            "verified_human_map": verified_human_map,
            "verified_unassigned_ids": verified_unassigned_ids,
        }

    rev = rev[rev["human_label"].notna() & (rev["human_label"].astype(str).str.strip() != "")]
    if len(rev) == 0:
        return {
            "pair_counts": pair_counts,
            "dim_class_counts": dim_class_counts,
            "verified_human_map": verified_human_map,
            "verified_unassigned_ids": verified_unassigned_ids,
        }

    rev_records: List[Tuple[int, str]] = []
    for cid_raw, h_raw in zip(
        rev["cell_id"].to_numpy(), rev["human_label"].astype(str).to_numpy()
    ):
        cid = int(cid_raw)
        hlabel = h_raw.strip()
        if hlabel == "Unassigned":
            verified_unassigned_ids.add(cid)
            verified_human_map.pop(cid, None)
        else:
            verified_human_map[cid] = hlabel
            verified_unassigned_ids.discard(cid)
            rev_records.append((cid, hlabel))

    p_markers = [str(m) for m in prior.columns] if prior is not None else []
    cal_marker_set = (
        set(cal_thresh_df["marker"].astype(str)) if cal_thresh_df is not None else set()
    )
    if (
        rev_records
        and full_eb_df is not None
        and prior is not None
        and cal_thresh_df is not None
        and len(prior.index) >= 2
        and len(p_markers) >= 1
        and all(m in full_eb_df.columns for m in p_markers)
        and all(m in cal_marker_set for m in p_markers)
    ):
        bio_cids = [cid for cid, _ in rev_records]
        sub_df = (
            full_eb_df[full_eb_df["cell_id"].isin(bio_cids)]
            .drop_duplicates(subset=["cell_id"], keep="last")
            .set_index("cell_id")
        )
        if len(sub_df) > 0:
            cal_dict = _build_prior_cal_dict(cal_thresh_df, p_markers, cofactor=cofactor)
            cal_res = apply_prior_calibrator(sub_df, cal_dict)
            p_scores_df, _ = compute_prior_similarity_scores(
                cal_res, prior, conflict_thresh=conflict_thresh
            )

            prior_classes = list(p_scores_df.columns)
            p_vals = p_scores_df.to_numpy()
            order2 = np.argsort(p_vals, axis=1)[:, ::-1][:, :2]

            Z = cal_res["Z"]
            tau_z = cal_dict["tau_z"]
            scale_z = cal_dict["scale_z"]
            pos_m_by_ct: Dict[Any, List[str]] = {}
            pos_ok_map: Dict[Any, np.ndarray] = {}
            for ct in prior.index:
                pos_m = [m for m in p_markers if prior.loc[ct, m] == 1]
                pos_m_by_ct[ct] = pos_m
                if pos_m:
                    pos_ok_map[ct] = (
                        Z[pos_m].to_numpy() >= np.array([tau_z[m] for m in pos_m])[None, :]
                    ).all(axis=1)
                else:
                    pos_ok_map[ct] = np.ones(len(sub_df), dtype=bool)
            pos_ok_df = pd.DataFrame(pos_ok_map, index=sub_df.index)

            cid_to_row = {int(cid): r for r, cid in enumerate(sub_df.index)}
            prior_set = set(prior.index)
            for cid, hlabel in rev_records:
                row_pos = cid_to_row.get(cid)
                if row_pos is None:
                    continue
                p1 = prior_classes[int(order2[row_pos, 0])]
                p2 = prior_classes[int(order2[row_pos, 1])]
                pair_key = frozenset({p1, p2})
                pair_counts[pair_key] = pair_counts.get(pair_key, 0.0) + 1.0
                if hlabel in prior_set and hlabel not in (p1, p2):
                    alt_key = frozenset({p1, hlabel})
                    pair_counts[alt_key] = pair_counts.get(alt_key, 0.0) + 0.5
                if hlabel in prior_set:
                    pos_m_h = pos_m_by_ct[hlabel]
                    is_dim = not bool(pos_ok_df.loc[cid, hlabel]) or (
                        len(pos_m_h) == 1
                        and float(Z.loc[cid, pos_m_h[0]])
                        < float(tau_z[pos_m_h[0]]) + 0.80 * float(scale_z[pos_m_h[0]])
                    )
                    if is_dim:
                        dim_class_counts[hlabel] = dim_class_counts.get(hlabel, 0) + 1

    return {
        "pair_counts": pair_counts,
        "dim_class_counts": dim_class_counts,
        "verified_human_map": verified_human_map,
        "verified_unassigned_ids": verified_unassigned_ids,
    }


def split_active_learning_subtrain_cal(
    merged_df: pd.DataFrame,
    X_exp: pd.DataFrame,
    y_exp: np.ndarray,
    n_classes: int,
    group_col: str = GROUP_COL,
    random_state: int = RANDOM_STATE,
) -> Tuple[np.ndarray, np.ndarray]:
    """Partition an active-learning corpus into sub-train and calibration positions.

    Splits Stage 1 seeds 80/20 by core, keeps human-verified cells of established
    classes in ``sub_idx`` to prevent calibration memorization, and splits rare/novel
    human-verified classes 80/20 so every class in ``y_exp`` is present in ``sub_idx``.
    """
    _ = X_exp, n_classes
    y_arr = np.asarray(y_exp, dtype=int)
    g_arr = (
        np.asarray(merged_df[group_col].to_numpy())
        if group_col in merged_df.columns
        else np.zeros(len(merged_df), dtype=int)
    )
    if "label_source" in merged_df.columns:
        seed_mask = (merged_df["label_source"].astype(str) == "stage1_seed").to_numpy()
    else:
        seed_mask = np.ones(len(merged_df), dtype=bool)
    seed_pos = np.flatnonzero(seed_mask)
    human_pos = np.flatnonzero(~seed_mask)

    if len(human_pos) >= 100 and len(y_arr) >= 4:
        unique_g = len(np.unique(g_arr))
        if group_col in merged_df.columns and unique_g >= 2:
            n_sp = min(7, unique_g)
            sgkf_al = StratifiedGroupKFold(
                n_splits=n_sp, shuffle=True, random_state=random_state + 1
            )
            tot_cnt = np.bincount(y_arr, minlength=n_classes)
            present_m = tot_cnt > 0
            best_pair: Optional[Tuple[np.ndarray, np.ndarray]] = None
            best_sc = (-1, -1, -1.0, -1.0)
            for cand_sub, cand_cal in sgkf_al.split(X_exp, y_arr, groups=g_arr):
                sub_cnt = np.bincount(y_arr[cand_sub], minlength=n_classes)
                cal_cnt = np.bincount(y_arr[cand_cal], minlength=n_classes)
                n_sub_c = int((sub_cnt > 0).sum())
                n_cal_c = int((cal_cnt > 0).sum())
                min_sf = float(np.min(sub_cnt[present_m] / tot_cnt[present_m]))
                min_cf = float(np.min(cal_cnt[present_m] / tot_cnt[present_m]))
                sc_tuple = (
                    int(n_sub_c == n_classes),
                    int(n_cal_c == n_classes),
                    min_sf,
                    min_cf,
                )
                if sc_tuple > best_sc:
                    best_sc = sc_tuple
                    best_pair = (np.sort(cand_sub), np.sort(cand_cal))
            if best_pair is not None and best_sc[0] == 1:
                return best_pair

        X_sub, X_cal, _, _, _, _ = split_subtrain_calibration(
            X_exp.reset_index(drop=True),
            y_arr,
            g_arr if group_col in merged_df.columns else None,
            n_classes=n_classes,
            random_state=random_state,
        )
        return (
            np.sort(X_sub.index.to_numpy(dtype=int)),
            np.sort(X_cal.index.to_numpy(dtype=int)),
        )

    if len(seed_pos) > 0:
        y_seed = y_arr[seed_pos]
        g_seed = g_arr[seed_pos]
        n_seed_classes = len(np.unique(y_seed))
        n_seed_groups = len(np.unique(g_seed))
        tr_rel = cal_rel = None

        if n_seed_groups >= 2:
            eff_splits = min(N_CV_FOLDS, n_seed_groups)
            sgkf = StratifiedGroupKFold(
                n_splits=eff_splits, shuffle=True, random_state=random_state + 1
            )
            best_score = (-1, -1)
            for cand_tr, cand_cal in sgkf.split(seed_pos, y_seed, groups=g_seed):
                n_tr_cls = len(np.unique(y_seed[cand_tr]))
                n_cal_cls = len(np.unique(y_seed[cand_cal]))
                if n_tr_cls == n_seed_classes and n_cal_cls == n_seed_classes:
                    tr_rel, cal_rel = cand_tr, cand_cal
                    break
                score = (1 if n_tr_cls == n_seed_classes else 0, n_tr_cls + n_cal_cls)
                if score > best_score:
                    best_score = score
                    tr_rel, cal_rel = cand_tr, cand_cal
            if tr_rel is not None and len(np.unique(y_seed[tr_rel])) < n_seed_classes:
                tr_rel = cal_rel = None

        if tr_rel is None:
            min_cnt = min(Counter(y_seed).values())
            can_strat = (
                min_cnt >= 2
                and len(seed_pos) >= 5
                and int(round(0.2 * len(seed_pos))) >= n_seed_classes
            )
            if can_strat:
                sss = StratifiedShuffleSplit(
                    n_splits=1, test_size=0.2, random_state=random_state + 1
                )
                tr_rel, cal_rel = next(sss.split(seed_pos, y_seed))
            elif len(seed_pos) >= 2:
                ss = ShuffleSplit(n_splits=1, test_size=0.2, random_state=random_state + 1)
                tr_rel, cal_rel = next(ss.split(seed_pos))
            else:
                tr_rel, cal_rel = np.arange(len(seed_pos)), np.array([], dtype=int)

        seed_sub_pos = seed_pos[tr_rel]
        seed_cal_pos = seed_pos[cal_rel]
    else:
        seed_sub_pos = np.array([], dtype=int)
        seed_cal_pos = np.array([], dtype=int)

    sub_list = seed_sub_pos.tolist()
    cal_list = seed_cal_pos.tolist()

    if len(human_pos) > 0:
        seed_sub_classes = set(y_arr[seed_sub_pos].tolist())
        seed_cal_classes = set(y_arr[seed_cal_pos].tolist())
        both_seed_classes = seed_sub_classes & seed_cal_classes
        seed_cal_groups = set(g_arr[seed_cal_pos].tolist()) if len(seed_cal_pos) > 0 else set()

        rng = np.random.RandomState(random_state + 2)
        y_human = y_arr[human_pos]
        for cls in sorted(np.unique(y_human)):
            cls_pos = human_pos[y_human == cls]
            count = len(cls_pos)
            if cls in both_seed_classes:
                if count >= 15:
                    in_cal_grp = (
                        np.isin(g_arr[cls_pos], list(seed_cal_groups))
                        if seed_cal_groups
                        else np.zeros(count, dtype=bool)
                    )
                    if int(in_cal_grp.sum()) >= 2 and int((~in_cal_grp).sum()) >= 5:
                        cal_list.extend(cls_pos[in_cal_grp].tolist())
                        sub_list.extend(cls_pos[~in_cal_grp].tolist())
                    else:
                        n_cal = min(count - 5, max(2, int(round(0.2 * count))))
                        perm = rng.permutation(cls_pos)
                        cal_list.extend(perm[:n_cal].tolist())
                        sub_list.extend(perm[n_cal:].tolist())
                else:
                    sub_list.extend(cls_pos.tolist())
            else:
                if count >= 2:
                    n_cal = min(count - 1, max(1, int(round(0.2 * count))))
                    perm = rng.permutation(cls_pos)
                    cal_list.extend(perm[:n_cal].tolist())
                    sub_list.extend(perm[n_cal:].tolist())
                else:
                    sub_list.extend(cls_pos.tolist())

    all_present = set(np.unique(y_arr).tolist())
    sub_present = set(y_arr[sub_list].tolist()) if sub_list else set()
    missing_sub = sorted(all_present - sub_present)
    if missing_sub and cal_list:
        cal_arr = np.array(cal_list, dtype=int)
        keep_cal = np.ones(len(cal_arr), dtype=bool)
        for cls in missing_sub:
            hits = np.flatnonzero(y_arr[cal_arr] == cls)
            if len(hits) > 0:
                sub_list.append(int(cal_arr[hits[0]]))
                keep_cal[hits[0]] = False
        cal_list = cal_arr[keep_cal].tolist()

    sub_idx = np.sort(np.asarray(sub_list, dtype=int))
    cal_idx = np.sort(np.asarray(cal_list, dtype=int))
    return sub_idx, cal_idx


def _prepare_al_corpus(
    base_corpus_df: pd.DataFrame,
    full_eb_df: pd.DataFrame,
    ver_human_map: Mapping[int, str],
    ver_unass_ids: Set[int],
    feature_cols: Sequence[str],
    cfg: HITLEnsembleConfig,
    marker_cols: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Merge Stage 1 seeds with human-verified biological and Unassigned samples."""
    meta_candidates = (
        "cell_id",
        GROUP_COL,
        "voron_x",
        "voron_y",
        "hc_label",
        "label_source",
        "sample_weight",
    )
    base_feature_cols = [
        str(c)
        for c in feature_cols
        if not is_derived_prior_feature(c)
        and (
            not str(c).startswith("raw::")
            or (str(c) in base_corpus_df.columns and str(c) in full_eb_df.columns)
        )
    ]
    resolved_markers = [
        str(m)
        for m in (
            marker_cols
            if marker_cols is not None
            else [
                c
                for c in base_feature_cols
                if c not in MORPHOLOGICAL_FEATURES and not str(c).startswith("raw::")
            ]
        )
        if str(m) in base_corpus_df.columns
        and str(m) in full_eb_df.columns
        and not str(m).startswith("raw::")
    ]
    raw_feats = list(dict.fromkeys([*base_feature_cols, *resolved_markers]))

    keep_meta = [c for c in meta_candidates if c in base_corpus_df.columns]
    base_clean = base_corpus_df[list(dict.fromkeys([*keep_meta, *raw_feats]))].copy()
    if "label_source" not in base_clean.columns:
        base_clean["label_source"] = "stage1_seed"
    if "sample_weight" not in base_clean.columns:
        base_clean["sample_weight"] = 1.0

    if 0 < len(ver_unass_ids) < cfg.min_unassigned_class_samples:
        base_clean = base_clean[~base_clean["cell_id"].isin(ver_unass_ids)]
    base_clean = base_clean.reset_index(drop=True)

    full_meta = [c for c in ("cell_id", GROUP_COL, "voron_x", "voron_y") if c in full_eb_df.columns]
    cols_needed = list(dict.fromkeys([*full_meta, *raw_feats]))
    add_frames: List[pd.DataFrame] = []

    hv: Optional[pd.DataFrame] = None
    if ver_human_map:
        hv = full_eb_df[full_eb_df["cell_id"].isin(ver_human_map.keys())][cols_needed].copy()
        hv["hc_label"] = hv["cell_id"].map(ver_human_map)
        hv["label_source"] = "human_verified"
        hv["sample_weight"] = float(cfg.human_verified_sample_weight)
        if len(ver_human_map) >= 100 and len(hv) > 0:
            hv_counts = Counter(hv["hc_label"].astype(str).tolist())
            hv_boost = (
                hv["hc_label"]
                .astype(str)
                .map(
                    lambda lbl: (
                        min(1.5, (100.0 / max(hv_counts.get(lbl, 100), 1)) ** 0.25)
                        if hv_counts.get(lbl, 100) < 100
                        else 1.0
                    )
                )
                .to_numpy(dtype=float)
            )
            hv["sample_weight"] = hv["sample_weight"].to_numpy(dtype=float) * hv_boost
        add_frames.append(hv)

    seed_concord_map: Optional[pd.Series] = None
    if len(ver_human_map) >= 30 and hv is not None and len(hv) >= 5 and resolved_markers:
        seed_mask = (
            (base_clean["label_source"].astype(str) == "stage1_seed")
            & base_clean["hc_label"].notna()
        )
        if "cell_id" in base_clean.columns:
            reviewed_ids = set(ver_human_map.keys()) | set(ver_unass_ids)
            seed_mask &= ~base_clean["cell_id"].isin(reviewed_ids)
        if seed_mask.any():
            eff_cofactor = max(float(cfg.arcsinh_cofactor), 1e-6)
            ref_frames = [hv[resolved_markers]]
            ref_lbl_parts = [hv["hc_label"].astype(str).to_numpy()]
            if len(ver_unass_ids) >= cfg.min_unassigned_class_samples:
                ua_ref = full_eb_df[full_eb_df["cell_id"].isin(ver_unass_ids)][resolved_markers]
                if len(ua_ref) > 0:
                    ref_frames.append(ua_ref)
                    ref_lbl_parts.append(np.full(len(ua_ref), "__UNASSIGNED__", dtype=object))

            ref_mat = pd.concat(ref_frames, ignore_index=True)[resolved_markers].to_numpy(
                dtype=float
            )
            ref_arc = np.arcsinh(np.clip(ref_mat, 0.0, None) / eff_cofactor)
            # Standardize marker axes so dim subtype markers (e.g. PD-1) carry equal kNN weight.
            ref_scale = np.maximum(np.std(ref_arc, axis=0), 0.25)
            ref_scaled = ref_arc / ref_scale

            seed_pos = np.flatnonzero(seed_mask.to_numpy())
            seed_sub = base_clean.iloc[seed_pos]
            seed_arc = np.arcsinh(
                np.clip(seed_sub[resolved_markers].to_numpy(dtype=float), 0.0, None)
                / eff_cofactor
            )
            seed_scaled = seed_arc / ref_scale

            k_nbr = min(7 if len(ver_human_map) >= 100 else 5, len(ref_scaled))
            agree_thresh = max(4, k_nbr - 2) if k_nbr >= 5 else k_nbr
            _, nbr_idx = cKDTree(ref_scaled).query(seed_scaled, k=k_nbr)
            nbr_idx = np.asarray(nbr_idx, dtype=int).reshape(len(seed_sub), k_nbr)

            ref_lbls = np.concatenate(ref_lbl_parts)
            seed_lbls = seed_sub["hc_label"].astype(str).to_numpy()
            uniq_lbls = sorted(set(ref_lbls.tolist()) | set(seed_lbls.tolist()))
            lbl_to_int = {lbl: idx for idx, lbl in enumerate(uniq_lbls)}
            ref_codes = np.array([lbl_to_int[lbl] for lbl in ref_lbls], dtype=int)
            seed_codes = np.array([lbl_to_int[lbl] for lbl in seed_lbls], dtype=int)
            nbr_codes = ref_codes[nbr_idx]
            same_cnt = (nbr_codes == seed_codes[:, None]).sum(axis=1)

            # Because agree_thresh > k_nbr / 2, any strict majority class equals the row median.
            nbr_sorted = np.sort(nbr_codes, axis=1)
            mid_codes = nbr_sorted[:, k_nbr // 2]
            has_consensus = (nbr_sorted == mid_codes[:, None]).sum(axis=1) >= agree_thresh
            prune_sub = has_consensus & (mid_codes != seed_codes)

            if len(ver_human_map) >= 100:
                human_counts = Counter(str(lbl) for lbl in ver_human_map.values())
                mature_cls = np.array(
                    [human_counts.get(lbl, 0) >= 15 for lbl in seed_lbls], dtype=bool
                )
                prune_sub |= mature_cls & (same_cnt < 2)

            keep_sub = ~prune_sub
            seed_concord_map = pd.Series(
                0.25 + 0.75 * (same_cnt[keep_sub] / float(max(k_nbr, 1))),
                index=seed_sub.index[keep_sub],
                dtype=float,
            )
            if np.any(prune_sub):
                keep_mask = np.ones(len(base_clean), dtype=bool)
                keep_mask[seed_pos[prune_sub]] = False
                base_clean = base_clean.iloc[keep_mask].copy()

    if ver_human_map:
        human_counts = Counter(str(lbl) for lbl in ver_human_map.values())
        seed_wt_mask = (
            (base_clean["label_source"].astype(str) == "stage1_seed")
            & base_clean["hc_label"].notna()
        )
        if seed_wt_mask.any():
            seed_lbl_ser = base_clean.loc[seed_wt_mask, "hc_label"].astype(str)
            seed_cls_counts = Counter(seed_lbl_ser.tolist())
            mature_al = len(ver_human_map) >= 100
            hv_wt_unit = float(cfg.human_verified_sample_weight)

            def _seed_decay(lbl: str) -> float:
                nh = human_counts.get(lbl, 0)
                decay_w = max(0.20, 1.0 / (1.0 + 0.02 * nh))
                if mature_al:
                    eff_nh = max(nh, 8)
                    cap = max(
                        0.05,
                        (0.30 * hv_wt_unit * eff_nh) / max(seed_cls_counts.get(lbl, 1), 1),
                    )
                    decay_w = min(decay_w, cap)
                return decay_w

            decay = seed_lbl_ser.map(_seed_decay).to_numpy(dtype=float)
            if seed_concord_map is not None:
                concord = (
                    seed_concord_map.reindex(base_clean.index[seed_wt_mask])
                    .fillna(1.0)
                    .to_numpy(dtype=float)
                )
                decay = decay * concord
            base_clean.loc[seed_wt_mask, "sample_weight"] = (
                base_clean.loc[seed_wt_mask, "sample_weight"].to_numpy(dtype=float) * decay
            )

    if len(ver_unass_ids) >= cfg.min_unassigned_class_samples:
        ua = full_eb_df[full_eb_df["cell_id"].isin(ver_unass_ids)][cols_needed].copy()
        ua["hc_label"] = "Unassigned"
        ua["label_source"] = "human_verified_unassigned"
        ua["sample_weight"] = float(cfg.human_verified_sample_weight)
        # Prevent massive Unassigned review pools from dominating X_sub and X_cal early stopping.
        max_ua = 2000
        if len(ua) > max_ua and len(ver_human_map) >= 100:
            if "cell_id" in ua.columns:
                ua = ua.sort_values("cell_id", kind="mergesort")
            rng_ua = np.random.RandomState(int(cfg.random_state))
            keep_ua = np.sort(rng_ua.choice(len(ua), size=max_ua, replace=False))
            ua = ua.iloc[keep_ua].copy()
            ua["sample_weight"] = float(cfg.human_verified_sample_weight) * 0.25
        add_frames.append(ua)

    merged = pd.concat([base_clean] + add_frames, ignore_index=True)
    merged = merged.drop_duplicates(subset=["cell_id"], keep="last").reset_index(drop=True)
    return merged


def _adapt_al_model_params(
    model_name: str,
    params: Mapping[str, Any],
    n_sub: int,
    min_sub_cnt: int,
) -> Dict[str, Any]:
    """Adapt Stage 2 template params so large AL corpora with rare verified classes fit cleanly."""
    adapted = dict(params)
    if n_sub < 1000 or min_sub_cnt >= 150:
        return adapted
    if model_name == "xgboost":
        mcw_cap = max(4, min(8, int(min_sub_cnt) // 12))
        adapted["min_child_weight"] = min(int(adapted.get("min_child_weight", 8)), mcw_cap)
        adapted["colsample_bytree"] = max(float(adapted.get("colsample_bytree", 0.80)), 0.80)
        adapted["learning_rate"] = min(float(adapted.get("learning_rate", 0.08)), 0.09)
        adapted["max_depth"] = min(max(int(adapted.get("max_depth", 5)), 4), 6)
    elif model_name == "catboost":
        adapted["depth"] = min(max(int(adapted.get("depth", 6)), 5), 6)
        adapted["l2_leaf_reg"] = max(float(adapted.get("l2_leaf_reg", 5.0)), 4.5)
        adapted["learning_rate"] = min(float(adapted.get("learning_rate", 0.08)), 0.09)
    return adapted


def run_active_learning_round(
    base_corpus_df: pd.DataFrame,
    reviewed_df: pd.DataFrame,
    full_eb_df: pd.DataFrame,
    cal_thresh_df: Optional[pd.DataFrame],
    prior: Optional[pd.DataFrame],
    stage2_template: Stage2Result,
    *,
    config: Optional[HITLEnsembleConfig] = None,
    model_names: Optional[Sequence[str]] = None,
    dry_run: bool = False,
    adata: Optional[Any] = None,
    round_num: Optional[int] = None,
    convergence_df: Optional[pd.DataFrame] = None,
    model_save_dir: Optional[Union[str, Path]] = None,
    adata_save_path: Optional[Union[str, Path]] = None,
    convergence_csv_path: Optional[Union[str, Path]] = None,
    scores_df: Optional[pd.DataFrame] = None,
    compute_evaluations: bool = True,
    progress_callback: Optional[Callable[[str, str, float], None]] = None,
) -> ActiveLearningRoundResult:
    """Merge expert reviews, compute graduation support, retrain models, and re-run Stage 3."""
    cfg = config or HITLEnsembleConfig()
    selected = list(model_names or stage2_template.models.keys())
    selected = [m for m in selected if m in stage2_template.models]
    if not selected:
        raise ValueError("No valid models in stage2_template for active learning retraining.")

    if progress_callback is not None:
        progress_callback("Active Learning", "Preparing corpus", 0.02)

    eff_cal_thresh = (
        cal_thresh_df
        if cal_thresh_df is not None
        else getattr(stage2_template, "cal_thresh_df", None)
    )
    eff_prior = prior if prior is not None else getattr(stage2_template, "prior", None)

    al_support = compute_al_graduation_support(
        reviewed_df,
        full_eb_df,
        eff_cal_thresh,
        eff_prior,
        cofactor=cfg.arcsinh_cofactor,
        conflict_thresh=cfg.conflict_violation_threshold,
    )
    ver_human_map: Dict[int, str] = al_support["verified_human_map"]
    ver_unass_ids: Set[int] = al_support["verified_unassigned_ids"]

    feature_cols = list(stage2_template.feature_names)
    merged = _prepare_al_corpus(
        base_corpus_df,
        full_eb_df,
        ver_human_map,
        ver_unass_ids,
        feature_cols,
        cfg,
        marker_cols=stage2_template.phenotyping_markers,
    )

    base_classes = set(base_corpus_df["hc_label"].dropna().astype(str).unique())
    merged_classes = set(merged["hc_label"].dropna().astype(str).unique())
    new_classes = sorted(merged_classes - base_classes)

    use_prior_feats = any(is_derived_prior_feature(f) for f in feature_cols)
    X_exp, feat_names = prepare_features(
        merged,
        include_morphology=stage2_template.include_morphology,
        markers=stage2_template.phenotyping_markers,
        prior=eff_prior,
        cal_thresh_df=eff_cal_thresh,
        include_prior_features=use_prior_feats,
        cofactor=cfg.arcsinh_cofactor,
    )
    y_exp, le_new, cls_new = encode_labels(
        merged["hc_label"], class_order=stage2_template.class_names
    )
    if len(cls_new) < 2:
        raise ValueError(
            "Active learning corpus must contain at least 2 distinct phenotype classes."
        )
    sw_exp = merged["sample_weight"].to_numpy(dtype=float)

    sub_idx, cal_idx = split_active_learning_subtrain_cal(
        merged,
        X_exp,
        y_exp,
        n_classes=len(cls_new),
        group_col=GROUP_COL,
        random_state=cfg.random_state,
    )
    X_sub, y_sub, sw_sub = X_exp.iloc[sub_idx], y_exp[sub_idx], sw_exp[sub_idx]
    X_cal, y_cal = X_exp.iloc[cal_idx], y_exp[cal_idx]

    retrained_models: Dict[str, Any] = {}
    retrained_raw: Dict[str, Any] = {}
    retrained_les: Dict[str, Any] = {}
    retrained_feats: Dict[str, List[str]] = {}
    retrained_params: Dict[str, Dict[str, Any]] = {}
    temps: Dict[str, float] = {}
    importances_map: Dict[str, np.ndarray] = {}
    train_summary: Dict[str, Dict[str, Any]] = {}
    val_predictions: Dict[str, Dict[str, Any]] = {}
    metric_rows: List[Dict[str, Any]] = []

    sub_counts = np.bincount(y_sub, minlength=len(cls_new))
    present_sub = sub_counts[sub_counts > 0]
    min_sub_cnt = int(present_sub.min()) if len(present_sub) > 0 else len(y_sub)

    total_models = max(len(selected), 1)
    for m_idx, mname in enumerate(selected):
        base_prog = (m_idx / total_models) * 0.85
        span_prog = (1.0 / total_models) * 0.85
        if progress_callback is not None:
            progress_callback(mname, "Retraining", base_prog + 0.15 * span_prog)

        params = _adapt_al_model_params(
            mname,
            stage2_template.best_params_map.get(mname, {}),
            len(y_sub),
            min_sub_cnt,
        )
        strat = stage2_template.best_strategies.get(mname, IMBALANCE_STRATEGY)
        use_es = (mname != "random_forest") and len(X_cal) > 0
        if mname == "xgboost":
            params["n_estimators"] = max(int(params.get("n_estimators", 0)), 1000)
        elif mname == "catboost":
            params["iterations"] = max(int(params.get("iterations", 0)), 900)
        final_es = max(int(cfg.early_stopping_rounds), 50) if use_es else None
        retrained_params[mname] = params
        mdl = build_model(
            mname,
            params,
            strategy=strat,
            n_classes=len(cls_new),
            random_state=cfg.random_state,
            n_jobs=cfg.n_jobs,
        )
        mdl, best_iter = fit_with_strategy(
            mdl,
            X_sub,
            y_sub,
            strategy=strat,
            X_val=(X_cal if len(X_cal) > 0 else None),
            y_val=(y_cal if len(y_cal) > 0 else None),
            sample_weight=sw_sub,
            early_stopping_rounds=final_es,
            class_weight_power=cfg.class_weight_power,
            max_class_weight=cfg.max_class_weight,
        )
        if progress_callback is not None:
            progress_callback(mname, "Calibrating", base_prog + 0.65 * span_prog)
        if len(X_cal) > 0:
            cal_mdl = calibrate_model(mdl, X_cal, y_cal)
            cal_pred_int = _as_1d_int(cal_mdl.predict(X_cal))
            val_predictions[mname] = {
                "y_true": np.asarray(
                    le_new.inverse_transform(np.asarray(y_cal, dtype=int)), dtype=str
                ),
                "y_pred": np.asarray(le_new.inverse_transform(cal_pred_int), dtype=str),
                "classes": [str(c) for c in cls_new],
            }
        else:
            cal_mdl = TemperatureCalibrator(mdl)
            cal_mdl.classes_ = np.arange(len(cls_new), dtype=int)
            cal_mdl.temperature_ = 1.0
            cal_mdl.cal_log_loss_ = float("nan")

        temp_val = float(getattr(cal_mdl, "temperature_", 1.0))
        sub_pred = _as_1d_int(mdl.predict(X_sub))
        train_ba = float(balanced_accuracy_score(y_sub, sub_pred))
        if len(y_cal) > 0:
            cal_pred = _as_1d_int(mdl.predict(X_cal))
            cal_ba = float(balanced_accuracy_score(y_cal, cal_pred))
        else:
            cal_ba = train_ba

        temps[mname] = temp_val
        retrained_models[mname] = cal_mdl
        retrained_raw[mname] = mdl
        retrained_les[mname] = le_new
        retrained_feats[mname] = list(feat_names)

        imp = extract_feature_importances(mdl)
        if imp is not None:
            importances_map[mname] = imp

        prev_summary = dict(stage2_template.train_summary.get(mname, {}))
        prev_summary.update(
            {
                "model_name": mname,
                "best_strategy": strat,
                "best_params": params,
                "include_morphology": stage2_template.include_morphology,
                "best_iter": best_iter,
                "temperature": temp_val,
                "train_ba": train_ba,
                "cal_ba": cal_ba,
                "train_cal_gap": train_ba - cal_ba,
            }
        )
        train_summary[mname] = prev_summary
        metric_rows.append(
            {
                "model": mname,
                "temperature": round(temp_val, 4),
                "best_strategy": strat,
                "best_iter": best_iter,
                "train_ba": round(train_ba, 4),
                "cal_ba": round(cal_ba, 4),
                "train_cal_gap": round(train_ba - cal_ba, 4),
                "oof_unknown_lineage_concordance": stage2_template.model_qualities.get(mname),
            }
        )
        if progress_callback is not None:
            progress_callback(mname, "Done", ((m_idx + 1) / total_models) * 0.85)

    updated_stage2 = Stage2Result(
        models=retrained_models,
        raw_models=retrained_raw,
        label_encoders=retrained_les,
        feature_names_map=retrained_feats,
        best_params_map={m: dict(retrained_params.get(m, {})) for m in selected},
        best_strategies={
            m: stage2_template.best_strategies.get(m, IMBALANCE_STRATEGY) for m in selected
        },
        model_qualities={m: stage2_template.model_qualities.get(m, 1.0) for m in selected},
        metrics_df=pd.DataFrame(metric_rows),
        fold_df=stage2_template.fold_df,
        search_df=stage2_template.search_df,
        per_class_reports={},
        feature_importances=importances_map,
        class_names=list(cls_new),
        feature_names=list(feat_names),
        phenotyping_markers=list(stage2_template.phenotyping_markers),
        include_morphology=stage2_template.include_morphology,
        mode=f"{stage2_template.mode}+active_learning",
        temperatures=temps,
        train_summary=train_summary,
        val_predictions=val_predictions,
        cal_thresh_df=(eff_cal_thresh.copy() if eff_cal_thresh is not None else None),
        prior=(eff_prior.copy() if eff_prior is not None else None),
    )

    if progress_callback is not None:
        progress_callback("Ensemble", "Stage 3 inference & graduation", 0.88)

    stage3_res = run_stage3_ensemble(
        full_eb_df,
        updated_stage2,
        cal_thresh_df=eff_cal_thresh,
        prior=eff_prior,
        scores_df=scores_df,
        model_names=selected,
        config=cfg,
        al_support=al_support,
        verified_unassigned_ids=ver_unass_ids,
        adata=None,
        compute_evaluations=compute_evaluations,
    )
    df_out = initialize_review_table(
        stage3_res.df_pred,
        reviewed_df,
        auto_assign_pan_negative=bool(getattr(cfg, "auto_assign_pan_negative", False)),
    )
    df_out.attrs["sub_idx"] = sub_idx
    df_out.attrs["cal_idx"] = cal_idx
    df_out.attrs["temperatures"] = temps
    stage3_res.df_pred = df_out

    if progress_callback is not None:
        progress_callback("Ensemble", "Finalizing active learning round", 0.96)

    if round_num is None:
        has_conv_round = (
            convergence_df is not None
            and not convergence_df.empty
            and "round" in convergence_df.columns
        )
        if has_conv_round:
            eff_round = int(convergence_df["round"].max() + 1)
        elif convergence_csv_path is not None and Path(convergence_csv_path).exists():
            prev_conv = pd.read_csv(convergence_csv_path)
            eff_round = int(prev_conv["round"].max() + 1) if not prev_conv.empty else 1
        else:
            eff_round = 1 if (len(ver_human_map) + len(ver_unass_ids)) > 0 else 0
    else:
        eff_round = int(round_num)

    conf_s = df_out["confidence_level"].astype(str)
    round_summary = {
        "round": eff_round,
        "corpus_size": int(len(merged)),
        "n_classes": int(len(cls_new)),
        "n_reviewed_added": int(len(ver_human_map) + len(ver_unass_ids)),
        "n_high_confidence": int((conf_s == "HIGH").sum()),
        "n_pending_review": int((conf_s == "LOW").sum()),
        "n_human_verified": int((conf_s == "HUMAN_VERIFIED").sum()),
        "n_verified_unassigned": int((conf_s == "VERIFIED_UNASSIGNED").sum()),
    }

    if convergence_df is not None and not convergence_df.empty:
        base_conv = convergence_df.copy()
    elif convergence_csv_path is not None and Path(convergence_csv_path).exists() and eff_round > 0:
        base_conv = pd.read_csv(convergence_csv_path)
    else:
        base_conv = pd.DataFrame()

    updated_conv_df = (
        pd.concat([base_conv, pd.DataFrame([round_summary])], ignore_index=True)
        .drop_duplicates(subset=["round"], keep="last")
        .reset_index(drop=True)
    )

    al_state = {
        "round": eff_round,
        "n_classes": len(cls_new),
        "classes": [str(c) for c in cls_new],
        "n_human_verified": len(ver_human_map),
        "n_verified_unassigned": len(ver_unass_ids),
        "pair_counts": {
            " || ".join(sorted(str(x) for x in k)): float(v)
            for k, v in al_support["pair_counts"].items()
        },
        "dim_class_counts": {str(k): int(v) for k, v in al_support["dim_class_counts"].items()},
    }

    if not dry_run:
        if model_save_dir is not None:
            save_model_bundle(updated_stage2, model_save_dir)
        if adata is not None:
            update_adata_stage3(
                adata,
                df_out,
                stage3_res.ensemble_weights,
                cls_new,
                al_state=al_state,
            )
            if len(adata) == len(df_out):
                for obs_col in ("triage_category", "review_status", "final_phenotype"):
                    if obs_col in df_out.columns:
                        adata.obs[obs_col] = df_out[obs_col].to_numpy()
            if adata_save_path is not None:
                save_cohort_adata(adata, adata_save_path)
        if convergence_csv_path is not None:
            csv_p = Path(convergence_csv_path)
            csv_p.parent.mkdir(parents=True, exist_ok=True)
            updated_conv_df.to_csv(csv_p, index=False)

    if progress_callback is not None:
        progress_callback("Active Learning", "Done", 1.0)

    return ActiveLearningRoundResult(
        round_num=eff_round,
        merged_corpus_df=merged,
        stage2_res=updated_stage2,
        stage3_res=stage3_res,
        al_support=al_support,
        new_classes=new_classes,
        round_summary=round_summary,
        convergence_df=updated_conv_df,
        sub_idx=sub_idx,
        cal_idx=cal_idx,
        dry_run=dry_run,
    )


__all__ = [
    "ActiveLearningRoundResult",
    "HITLMicroCluster",
    "apply_pan_negative_auto_unassign",
    "build_hitl_expression_clusters",
    "build_hitl_micro_clusters",
    "compute_al_graduation_support",
    "format_cell_top2_badge",
    "initialize_review_table",
    "is_nuclear_counterstain_marker",
    "normalize_al_pair_counts",
    "restore_al_support_from_adata",
    "run_active_learning_round",
    "select_cluster_focus_markers",
    "split_active_learning_subtrain_cal",
]
