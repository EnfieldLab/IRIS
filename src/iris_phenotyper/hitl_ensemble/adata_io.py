"""AnnData Cohort Storage & View Extraction.

Panel-agnostic AnnData (``.h5ad``) cohort serialization, Stage 1 / Stage 3
state updates, and flat DataFrame view extraction for HITL phenotyping.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Union

# Configure OpenMP runtime coexistence on macOS before importing anndata (which may import torch).
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import anndata as ad
import numpy as np
import pandas as pd
from scipy.sparse import issparse

from iris_common.anndata_io import sanitize_df_for_h5ad
from iris_common.schema import X_COORD_ALIASES, Y_COORD_ALIASES

from .config import (
    ARCSINH_COFACTOR,
    GROUP_COL,
    MANUAL_GATING_COL,
    MODEL_NAMES,
    MORPHOLOGICAL_FEATURES,
)
from .schema_bridge import classify_default_channel_roles, detect_available_markers


def _sanitize_df_for_h5ad(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize DataFrame columns so AnnData ``write_h5ad`` succeeds cleanly."""
    return sanitize_df_for_h5ad(df)


def _resolve_coord_pair(df: pd.DataFrame) -> tuple[Optional[str], Optional[str]]:
    """Resolve matching X and Y coordinate column names from *df*."""
    lower_map = {str(c).strip().lower(): str(c) for c in df.columns}
    x_col: Optional[str] = None
    for alias in ("voron_x", *X_COORD_ALIASES):
        if alias in df.columns:
            x_col = alias
            break
        if alias.lower() in lower_map:
            x_col = lower_map[alias.lower()]
            break
    y_col: Optional[str] = None
    for alias in ("voron_y", *Y_COORD_ALIASES):
        if alias in df.columns:
            y_col = alias
            break
        if alias.lower() in lower_map:
            y_col = lower_map[alias.lower()]
            break
    return x_col, y_col


def _resolve_morphology_matrix(
    df_clean: pd.DataFrame,
    morph_cols: Sequence[str] = MORPHOLOGICAL_FEATURES,
) -> np.ndarray:
    """Build float32 morphology array, filling defaults if columns are missing."""
    defaults = {"area": 100.0, "sphericity": 0.8, "elongation": 1.3}
    cols: List[np.ndarray] = []
    n_rows = len(df_clean)
    for mc in morph_cols:
        if mc in df_clean.columns:
            cols.append(
                pd.to_numeric(df_clean[mc], errors="coerce")
                .fillna(defaults.get(mc, 1.0))
                .to_numpy(dtype=np.float32)
            )
        else:
            cols.append(np.full(n_rows, defaults.get(mc, 1.0), dtype=np.float32))
    return np.column_stack(cols) if cols else np.empty((n_rows, 0), dtype=np.float32)


def build_initial_cohort_adata(
    df_clean: pd.DataFrame,
    phenotyping_markers: Optional[Sequence[str]] = None,
    functional_markers: Optional[Sequence[str]] = None,
    channel_df: Optional[pd.DataFrame] = None,
    prior: Optional[pd.DataFrame] = None,
) -> ad.AnnData:
    """Construct a canonical AnnData cohort object for any multiplexed panel."""
    avail_markers = detect_available_markers(df_clean)
    if phenotyping_markers is not None:
        pheno_list = [str(m) for m in phenotyping_markers if str(m) in df_clean.columns]
    elif prior is not None:
        pheno_list = [str(m) for m in prior.columns if str(m) in df_clean.columns]
    else:
        roles = classify_default_channel_roles(avail_markers)
        pheno_list = [m for m in avail_markers if roles.get(m) == "phenotyping"]

    if functional_markers is not None:
        func_list = [
            str(m)
            for m in functional_markers
            if str(m) in df_clean.columns and str(m) not in pheno_list
        ]
    else:
        roles = classify_default_channel_roles(avail_markers)
        func_list = [
            m
            for m in avail_markers
            if roles.get(m) == "functional_state" and m not in pheno_list
        ]

    all_markers = list(dict.fromkeys([*pheno_list, *func_list]))
    if not all_markers:
        raise ValueError("No biological marker columns available to build AnnData cohort.")

    missing = [m for m in all_markers if m not in df_clean.columns]
    if missing:
        raise ValueError(f"df_clean missing biological markers: {missing}")

    X = df_clean[all_markers].clip(lower=0.0).to_numpy(dtype=np.float32)
    arcsinh_X = np.arcsinh(X / np.float32(ARCSINH_COFACTOR)).astype(np.float32)

    pheno_set = set(pheno_list)
    var_data: Dict[str, Any] = {
        "modality": ["protein"] * len(all_markers),
        "role": ["phenotyping" if m in pheno_set else "functional_state" for m in all_markers],
        "used_for_phenotyping": [m in pheno_set for m in all_markers],
    }
    if channel_df is not None and "markers" in channel_df.columns:
        ch_col = "channels" if "channels" in channel_df.columns else channel_df.columns[0]
        ch_map = dict(zip(channel_df["markers"].astype(str), channel_df[ch_col]))
        var_data["channel_index"] = [
            int(ch_map[m]) if m in ch_map and pd.notna(ch_map[m]) else -1 for m in all_markers
        ]
    var_df = pd.DataFrame(var_data, index=pd.Index(all_markers, name=None))

    if "cell_id" in df_clean.columns:
        cell_ids = df_clean["cell_id"].to_numpy(dtype=np.int64)
    else:
        cell_ids = np.arange(len(df_clean), dtype=np.int64)

    file_vals = (
        df_clean[GROUP_COL].astype(str).to_numpy()
        if GROUP_COL in df_clean.columns
        else np.full(len(df_clean), "Sample_1", dtype=object)
    )
    group_vals = (
        df_clean[MANUAL_GATING_COL]
        .where(df_clean[MANUAL_GATING_COL].notna(), "")
        .astype(str)
        .to_numpy()
        if MANUAL_GATING_COL in df_clean.columns
        else np.full(len(df_clean), "", dtype=object)
    )
    x_col, y_col = _resolve_coord_pair(df_clean)
    if x_col is not None and y_col is not None:
        px = pd.to_numeric(df_clean[x_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        py = pd.to_numeric(df_clean[y_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        spatial = np.column_stack([px, py]).astype(np.float64)
    else:
        spatial = np.zeros((len(df_clean), 2), dtype=np.float64)

    if "_orig_object_number" in df_clean.columns:
        obj_nums = (
            pd.to_numeric(df_clean["_orig_object_number"], errors="coerce")
            .fillna(pd.Series(cell_ids + 1, index=df_clean.index))
            .to_numpy(dtype=np.int64)
        )
    elif "ObjectNumber" in df_clean.columns:
        obj_nums = (
            pd.to_numeric(df_clean["ObjectNumber"], errors="coerce")
            .fillna(pd.Series(cell_ids + 1, index=df_clean.index))
            .to_numpy(dtype=np.int64)
        )
    else:
        obj_nums = (cell_ids + 1).astype(np.int64)

    obs_data: Dict[str, Any] = {
        "cell_id": cell_ids,
        "Image": file_vals,
        "ObjectNumber": obj_nums,
        "Pos_X": spatial[:, 0],
        "Pos_Y": spatial[:, 1],
        GROUP_COL: file_vals,
        MANUAL_GATING_COL: group_vals,
    }
    for extra_col in ("_source_row_idx", "_orig_object_number"):
        if extra_col in df_clean.columns:
            obs_data[extra_col] = pd.to_numeric(
                df_clean[extra_col], errors="coerce"
            ).fillna(-1).astype(np.int64).to_numpy()

    obs_df = pd.DataFrame(obs_data, index=pd.Index(cell_ids.astype(str), name=None))

    morphology = _resolve_morphology_matrix(df_clean, MORPHOLOGICAL_FEATURES)

    adata = ad.AnnData(
        X=X,
        obs=obs_df,
        var=var_df,
        layers={
            "arcsinh": arcsinh_X,
            "eb_aligned": X.copy(),
        },
        obsm={
            "spatial": spatial,
            "X_spatial": spatial.astype(np.float32),
            "morphology": morphology,
        },
        uns={
            "feature_schema": {
                "modality": "spatial_proteomics",
                "future_compatible_modalities": ["spatial_transcriptomics"],
                "spatial_key": "spatial",
                "morphology_cols": list(MORPHOLOGICAL_FEATURES),
                "phenotyping_markers": list(pheno_list),
                "functional_markers": list(func_list),
            }
        },
    )

    if prior is not None:
        adata.uns["prior_matrix"] = {
            "values": prior.to_numpy(dtype=np.float32),
            "cell_types": [str(x) for x in prior.index],
            "markers": [str(x) for x in prior.columns],
        }

    return adata


def extract_dataframe_view(
    adata: ad.AnnData,
    markers: Optional[Sequence[str]] = None,
    layer: Optional[str] = "eb_aligned",
    include_morphology: bool = True,
) -> pd.DataFrame:
    """Reconstruct a flat DataFrame view from an AnnData cohort for modeling or evaluation."""
    n_cells = adata.n_obs
    out = pd.DataFrame(index=np.arange(n_cells))

    if "cell_id" in adata.obs.columns:
        out["cell_id"] = adata.obs["cell_id"].to_numpy(dtype=np.int64)
    else:
        try:
            out["cell_id"] = adata.obs_names.astype(np.int64)
        except ValueError:
            out["cell_id"] = np.arange(n_cells, dtype=np.int64)

    if GROUP_COL in adata.obs.columns:
        out[GROUP_COL] = adata.obs[GROUP_COL].astype(str).to_numpy()
    else:
        out[GROUP_COL] = np.full(n_cells, "Sample_1", dtype=object)

    if "spatial" in adata.obsm:
        coords = np.asarray(adata.obsm["spatial"])
        out["voron_x"] = coords[:, 0].astype(np.float64)
        out["voron_y"] = coords[:, 1].astype(np.float64)
    elif "X_spatial" in adata.obsm:
        coords = np.asarray(adata.obsm["X_spatial"])
        out["voron_x"] = coords[:, 0].astype(np.float64)
        out["voron_y"] = coords[:, 1].astype(np.float64)
    else:
        out["voron_x"] = np.zeros(n_cells, dtype=np.float64)
        out["voron_y"] = np.zeros(n_cells, dtype=np.float64)

    if MANUAL_GATING_COL in adata.obs.columns:
        grp = adata.obs[MANUAL_GATING_COL].astype(object)
        out[MANUAL_GATING_COL] = grp.replace({"": np.nan}).to_numpy()

    optional_obs_cols = [
        "_source_row_idx",
        "_orig_object_number",
        "is_high_confidence",
        "hc_label",
        "review_status",
        "human_label",
        "review_notes",
        "reviewed_round",
        "ensemble_label",
        "candidate_label",
        "confidence_level",
        "triage_reason",
        "triage_flags",
        "ensemble_agreement",
        "ensemble_confidence",
        "top2_prob_margin",
        "prior_sim_margin",
        "ensemble_entropy",
        "max_marker_threshold_ratio",
        "max_conflict_score",
        "conflict_markers",
        "conflict_details",
        "top2_candidates",
    ] + [c for c in adata.obs.columns if str(c).startswith("pred_")]

    for col in dict.fromkeys(optional_obs_cols):
        if col not in adata.obs.columns:
            continue
        vals = adata.obs[col].to_numpy()
        if col == "hc_label":
            out[col] = pd.Series(vals, index=out.index, dtype=object).replace({"": np.nan})
        elif col == "is_high_confidence":
            out[col] = pd.Series(vals, index=out.index).fillna(False).astype(bool)
        else:
            out[col] = vals

    if markers is not None:
        selected_markers = [str(m) for m in markers if str(m) in adata.var_names]
    elif "used_for_phenotyping" in adata.var.columns:
        mask = adata.var["used_for_phenotyping"].astype(bool).to_numpy()
        selected_markers = [str(m) for m in adata.var_names[mask]]
    else:
        selected_markers = [str(m) for m in adata.var_names]

    if selected_markers:
        sub = adata[:, selected_markers]
        if layer is not None and layer in sub.layers:
            mat = sub.layers[layer]
        else:
            mat = sub.X
        if issparse(mat):
            mat = mat.toarray()
        mat = np.asarray(mat, dtype=np.float64)
        for j, m in enumerate(selected_markers):
            out[m] = mat[:, j]

    if include_morphology and "morphology" in adata.obsm:
        morph_cols = list(
            adata.uns.get("feature_schema", {}).get("morphology_cols", MORPHOLOGICAL_FEATURES)
        )
        morph = np.asarray(adata.obsm["morphology"], dtype=np.float64)
        for j, mc in enumerate(morph_cols):
            if j < morph.shape[1]:
                out[mc] = morph[:, j]

    return out


def update_adata_stage1(
    adata: ad.AnnData,
    df_eb: pd.DataFrame,
    cal_ref: Mapping[str, Any],
    eb_aligner: Optional[Mapping[str, Any]],
    eb_diag_df: Optional[pd.DataFrame],
    scores_df: pd.DataFrame,
    prior: pd.DataFrame,
) -> ad.AnnData:
    """Update AnnData layers, obsm, obs, and uns with Stage 1 calibration and seed outputs."""
    pheno_markers = [str(m) for m in cal_ref["markers"] if str(m) in adata.var_names]
    if pheno_markers:
        if "eb_aligned" in adata.layers:
            eb_mat = np.asarray(adata.layers["eb_aligned"], dtype=np.float32).copy()
        else:
            eb_mat = np.asarray(
                adata.X.toarray() if issparse(adata.X) else adata.X, dtype=np.float32
            ).copy()
        pheno_idx = [adata.var_names.get_loc(m) for m in pheno_markers]
        eb_mat[:, pheno_idx] = df_eb[pheno_markers].to_numpy(dtype=np.float32)
        adata.layers["eb_aligned"] = eb_mat

    prior_classes = [str(x) for x in prior.index]
    adata.obsm["prior_similarity"] = scores_df[prior_classes].to_numpy(dtype=np.float32)

    if "is_high_confidence" in df_eb.columns:
        adata.obs["is_high_confidence"] = df_eb["is_high_confidence"].fillna(False).to_numpy(
            dtype=bool
        )
    if "hc_label" in df_eb.columns:
        hc_s = df_eb["hc_label"]
        adata.obs["hc_label"] = hc_s.where(hc_s.notna(), "").astype(str).to_numpy()

    adata.uns["prior_similarity_classes"] = prior_classes
    adata.uns["prior_matrix"] = {
        "values": prior.to_numpy(dtype=np.float32),
        "cell_types": prior_classes,
        "markers": [str(x) for x in prior.columns],
    }
    adata.uns["calibration"] = {
        "markers": list(cal_ref["markers"]),
        "cofactor": float(cal_ref["cofactor"]),
        "tau_z": {str(k): float(v) for k, v in cal_ref["tau_z"].items()},
        "excl_z": {str(k): float(v) for k, v in cal_ref["excl_z"].items()},
        "scale_z": {str(k): float(v) for k, v in cal_ref["scale_z"].items()},
        "parents": {str(k): list(v) for k, v in cal_ref["parents"].items()},
    }

    if eb_aligner is not None:
        diag_dict = (
            {str(col): eb_diag_df[col].tolist() for col in eb_diag_df.columns}
            if eb_diag_df is not None
            else {}
        )
        adata.uns["eb_alignment"] = {
            "enabled": True,
            "markers": list(eb_aligner["markers"]),
            "cofactor": float(eb_aligner["cofactor"]),
            "r_iso": float(eb_aligner["r_iso"]),
            "median_1nn_dist": float(eb_aligner["median_1nn_dist"]),
            "b0_ck_pdl1": float(eb_aligner["b0_ck_pdl1"]),
            "mu_ctrl_global": {str(k): float(v) for k, v in eb_aligner["mu_ctrl_global"].items()},
            "core_q95_glob": {str(k): float(v) for k, v in eb_aligner["core_q95_glob"].items()},
            "core_q20_glob": {str(k): float(v) for k, v in eb_aligner["core_q20_glob"].items()},
            "neg_ctrls_map": {str(k): list(v) for k, v in eb_aligner["neg_ctrls_map"].items()},
            "core_diagnostics": diag_dict,
        }
    else:
        adata.uns["eb_alignment"] = {"enabled": False}

    return adata


def update_adata_stage3(
    adata: ad.AnnData,
    df_pred: pd.DataFrame,
    ensemble_weights: Mapping[str, float],
    ensemble_classes: Sequence[str],
    al_state: Optional[Mapping[str, Any]] = None,
) -> ad.AnnData:
    """Update AnnData obs, obsm, and uns with Stage 3 ensemble predictions & AL state."""
    if "cell_id" in adata.obs.columns and "cell_id" in df_pred.columns:
        obs_cids = adata.obs["cell_id"].to_numpy(dtype=np.int64)
        pred_cids = df_pred["cell_id"].to_numpy(dtype=np.int64)
        if not np.array_equal(obs_cids, pred_cids):
            raise ValueError("Row order mismatch between adata.obs['cell_id'] and df_pred.")

    pred_model_cols = [f"pred_{m}" for m in MODEL_NAMES if f"pred_{m}" in df_pred.columns]
    extra_pred_cols = [
        c for c in df_pred.columns if str(c).startswith("pred_") and c not in pred_model_cols
    ]
    stage3_obs_cols = (
        [
            "ensemble_label",
            "candidate_label",
            "confidence_level",
            "triage_reason",
            "triage_flags",
            "ensemble_agreement",
            "ensemble_confidence",
            "top2_prob_margin",
            "prior_sim_margin",
            "ensemble_entropy",
            "max_marker_threshold_ratio",
            "max_conflict_score",
            "conflict_markers",
            "conflict_details",
            "top2_candidates",
        ]
        + pred_model_cols
        + extra_pred_cols
    )
    for col in stage3_obs_cols:
        if col in df_pred.columns:
            adata.obs[col] = df_pred[col].to_numpy()
    if "ensemble_label" in df_pred.columns:
        adata.obs["cell_type"] = df_pred["ensemble_label"].astype(str).to_numpy()

    is_low = df_pred["confidence_level"].astype(str).to_numpy() == "LOW"
    has_prior_reviews = (
        "review_status" in adata.obs.columns
        and int((adata.obs["review_status"].astype(str).str.lower() == "reviewed").sum()) > 0
    )
    if has_prior_reviews:
        is_reviewed = adata.obs["review_status"].astype(str).str.lower().to_numpy() == "reviewed"
        adata.obs["review_status"] = np.where(
            is_reviewed, "reviewed", np.where(is_low, "pending", "not_required")
        )
    else:
        adata.obs["review_status"] = np.where(is_low, "pending", "not_required")
        adata.obs["human_label"] = ""
        adata.obs["review_notes"] = ""
        adata.obs["reviewed_round"] = -1

    if "ensemble_probs" in df_pred.attrs:
        adata.obsm["ensemble_probs"] = np.asarray(df_pred.attrs["ensemble_probs"], dtype=np.float32)

    adata.uns["ensemble_weights"] = {str(k): float(v) for k, v in ensemble_weights.items()}
    adata.uns["ensemble_classes"] = [str(c) for c in ensemble_classes]

    if al_state is not None:
        adata.uns["active_learning"] = dict(al_state)
    elif not has_prior_reviews:
        adata.uns["active_learning"] = {
            "round": 0,
            "n_classes": len(adata.uns["ensemble_classes"]),
            "classes": list(adata.uns["ensemble_classes"]),
            "n_human_verified": 0,
            "n_verified_unassigned": 0,
            "pair_counts": {},
            "dim_class_counts": {},
        }

    return adata


def save_cohort_adata(adata: ad.AnnData, path: Union[str, Path]) -> Path:
    """Sanitize obs/var columns and write AnnData cohort to ``.h5ad``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    to_save = adata.copy()
    to_save.obs = _sanitize_df_for_h5ad(to_save.obs)
    to_save.var = _sanitize_df_for_h5ad(to_save.var)
    to_save.write_h5ad(out_path)
    return out_path


def load_cohort_adata(path: Union[str, Path]) -> ad.AnnData:
    """Load AnnData cohort from ``.h5ad``."""
    return ad.read_h5ad(Path(path))


def summarize_adata_columns(adata: ad.AnnData, cols: Iterable[str]) -> Dict[str, int]:
    """Utility summarizing presence of obs columns."""
    return {str(c): int(str(c) in adata.obs.columns) for c in cols}


__all__ = [
    "build_initial_cohort_adata",
    "extract_dataframe_view",
    "load_cohort_adata",
    "save_cohort_adata",
    "update_adata_stage1",
    "update_adata_stage3",
]
