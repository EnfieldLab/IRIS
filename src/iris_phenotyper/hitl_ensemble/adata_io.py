"""AnnData Cohort Storage & View Extraction.

Panel-agnostic AnnData (``.h5ad``) cohort serialization, Stage 1 / Stage 3
state updates, and flat DataFrame view extraction for HITL phenotyping.
"""
from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Union

# Configure OpenMP runtime coexistence on macOS before importing anndata (which may import torch).
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import anndata as ad
import numpy as np
import pandas as pd
from scipy.sparse import issparse
from sklearn.metrics import cohen_kappa_score, f1_score

from iris_common.anndata_io import sanitize_df_for_h5ad
from iris_common.schema import X_COORD_ALIASES, Y_COORD_ALIASES

from .config import (
    GROUP_COL,
    MANUAL_GATING_COL,
    MODEL_NAMES,
    MORPHOLOGICAL_FEATURES,
    NON_CELLTYPE_LABELS,
    HITLEnsembleConfig,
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
    """Build float64 morphology array, filling defaults if columns are missing."""
    defaults = {"area": 100.0, "sphericity": 0.8, "elongation": 1.3}
    cols: List[np.ndarray] = []
    n_rows = len(df_clean)
    for mc in morph_cols:
        if mc in df_clean.columns:
            cols.append(
                pd.to_numeric(df_clean[mc], errors="coerce")
                .fillna(defaults.get(mc, 1.0))
                .to_numpy(dtype=np.float64)
            )
        else:
            cols.append(np.full(n_rows, defaults.get(mc, 1.0), dtype=np.float64))
    return np.column_stack(cols) if cols else np.empty((n_rows, 0), dtype=np.float64)


_PERSISTED_METADATA_OBS_COLS: tuple[str, ...] = (
    "cell_uid",
    "block_id",
    "core_id",
    "source_row_idx",
    "qc_artifact_mask",
    "qc_artifact_reason",
    "aleatoric_entropy",
    "epistemic_jsd",
    "study_id",
    "patient_id",
    "donor_id",
    "histology_type",
    "is_control_core",
    "voron_x_px",
    "voron_y_px",
    "area_px2",
    "area_um2",
    "pixel_size_um",
)


def _extract_persisted_obs_column(df_src: pd.DataFrame, col: str) -> np.ndarray:
    """Coerce an optional metadata/QC/uncertainty column cleanly for ``adata.obs`` storage."""
    if col == "qc_artifact_mask":
        return pd.Series(df_src[col], copy=False).fillna(False).astype(bool).to_numpy()
    if col in ("cell_uid", "block_id", "core_id", "qc_artifact_reason"):
        return pd.Series(df_src[col], copy=False).fillna("").astype(str).to_numpy()
    if col == "source_row_idx":
        return (
            pd.to_numeric(df_src[col], errors="coerce")
            .fillna(-1)
            .astype(np.int64)
            .to_numpy()
        )
    if col in (
        "aleatoric_entropy",
        "epistemic_jsd",
        "voron_x_px",
        "voron_y_px",
        "area_px2",
        "area_um2",
        "pixel_size_um",
    ):
        return pd.to_numeric(df_src[col], errors="coerce").to_numpy(dtype=np.float64)
    return df_src[col].to_numpy()


def _sync_df_attrs_to_iris_uns(adata: ad.AnnData, df: pd.DataFrame) -> None:
    """Persist ``df.attrs`` calibration and replicate metadata keys inside ``adata.uns['iris']``."""
    attrs = getattr(df, "attrs", {}) or {}
    cal_keys = (
        "coordinate_units",
        "scale_factor",
        "scale_calibrated",
        "block_pixel_size_um",
        "intensity_scale",
    )
    has_cal = any(k in attrs and attrs[k] is not None for k in cal_keys)
    rep_cols = attrs.get("replicate_metadata_cols")
    if not has_cal and not rep_cols and "iris" not in adata.uns:
        return

    raw_iris = adata.uns.get("iris")
    iris_uns: Dict[str, Any] = dict(raw_iris) if isinstance(raw_iris, Mapping) else {}
    if "coordinate_units" in attrs and attrs["coordinate_units"] is not None:
        iris_uns["coordinate_units"] = str(attrs["coordinate_units"])
    if "scale_factor" in attrs and attrs["scale_factor"] is not None:
        iris_uns["scale_factor"] = float(attrs["scale_factor"])
    if "scale_calibrated" in attrs and attrs["scale_calibrated"] is not None:
        iris_uns["scale_calibrated"] = bool(attrs["scale_calibrated"])
    if "intensity_scale" in attrs and attrs["intensity_scale"] is not None:
        iris_uns["intensity_scale"] = str(attrs["intensity_scale"])
    if "block_pixel_size_um" in attrs and isinstance(attrs["block_pixel_size_um"], Mapping):
        iris_uns["block_pixel_size_um"] = {
            str(bk): float(bv) for bk, bv in attrs["block_pixel_size_um"].items()
        }
    if isinstance(rep_cols, (list, tuple)) and rep_cols:
        iris_uns["replicate_metadata_cols"] = [str(c) for c in rep_cols]
    adata.uns["iris"] = iris_uns


def build_initial_cohort_adata(
    df_clean: pd.DataFrame,
    phenotyping_markers: Optional[Sequence[str]] = None,
    functional_markers: Optional[Sequence[str]] = None,
    channel_df: Optional[pd.DataFrame] = None,
    prior: Optional[pd.DataFrame] = None,
    *,
    config: Optional[HITLEnsembleConfig] = None,
    cofactor: Optional[float] = None,
    arcsinh_cofactor: Optional[float] = None,
    already_arcsinh: Optional[bool] = None,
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

    from .stage1_seeds import _is_already_arcsinh

    raw_X = df_clean[all_markers].to_numpy(dtype=np.float64)
    raw_cf = (
        arcsinh_cofactor
        if arcsinh_cofactor is not None
        else (
            cofactor
            if cofactor is not None
            else getattr(config, "arcsinh_cofactor", HITLEnsembleConfig.arcsinh_cofactor)
        )
    )
    eff_cofactor = max(float(raw_cf), 1e-4)
    is_asinh = _is_already_arcsinh(
        raw_X,
        already_arcsinh=already_arcsinh,
        config=config,
        intensity_scale=(getattr(df_clean, "attrs", None) or {}).get("intensity_scale"),
    )
    if is_asinh:
        X = raw_X.copy()
        arcsinh_X = raw_X.copy()
    else:
        X = np.clip(raw_X, 0.0, None).astype(np.float64)
        arcsinh_X = np.arcsinh(X / float(eff_cofactor)).astype(np.float64)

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

    rep_attr_cols = tuple(
        str(c) for c in (getattr(df_clean, "attrs", {}) or {}).get("replicate_metadata_cols", ())
    )
    cv_grp_col = (
        (str(config.cv_group_col),)
        if config is not None and getattr(config, "cv_group_col", None)
        else ()
    )
    for opt_col in dict.fromkeys((*_PERSISTED_METADATA_OBS_COLS, *rep_attr_cols, *cv_grp_col)):
        if opt_col in df_clean.columns and opt_col not in obs_data:
            obs_data[opt_col] = _extract_persisted_obs_column(df_clean, opt_col)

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
            "values": prior.to_numpy(dtype=np.float64),
            "cell_types": [str(x) for x in prior.index],
            "markers": [str(x) for x in prior.columns],
        }
    _sync_df_attrs_to_iris_uns(adata, df_clean)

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
        grp = adata.obs[MANUAL_GATING_COL].to_numpy(dtype=object)
        out[MANUAL_GATING_COL] = np.where(grp == "", np.nan, grp)

    iris_uns = adata.uns.get("iris") if isinstance(adata.uns.get("iris"), Mapping) else {}
    rep_uns_cols = [
        str(c) for c in iris_uns.get("replicate_metadata_cols", ()) if isinstance(c, str)
    ]
    optional_obs_cols = (
        [
            "_source_row_idx",
            "_orig_object_number",
            *_PERSISTED_METADATA_OBS_COLS,
            *rep_uns_cols,
            "is_high_confidence",
            "hc_label",
            "review_status",
            "human_label",
            "review_notes",
            "reviewed_round",
            "adjudication_granularity",
            "action_mode",
            "cluster_id",
            "cluster_size",
            "final_phenotype",
            "pre_review_ensemble_label",
            "ensemble_label",
            "candidate_label",
            "confidence_level",
            "triage_reason",
            "triage_flags",
            "triage_category",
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
        + [c for c in adata.obs.columns if str(c).startswith("pred_")]
    )

    for col in dict.fromkeys(optional_obs_cols):
        if col not in adata.obs.columns:
            continue
        vals = adata.obs[col].to_numpy()
        if col == "hc_label":
            out[col] = pd.Series(vals, index=out.index, dtype=object).replace({"": np.nan})
        elif col in ("is_high_confidence", "qc_artifact_mask"):
            out[col] = pd.Series(vals, index=out.index).fillna(False).astype(bool)
        elif col in ("cell_uid", "block_id", "core_id", "qc_artifact_reason"):
            out[col] = pd.Series(vals, index=out.index).fillna("").astype(str)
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

        eb_meta = adata.uns.get("eb_alignment")
        eb_enabled = isinstance(eb_meta, Mapping) and bool(eb_meta.get("enabled", False))
        if layer == "eb_aligned" and eb_enabled:
            raw_mat = sub.X.toarray() if issparse(sub.X) else sub.X
            raw_mat = np.asarray(raw_mat, dtype=np.float64)
            for j, m in enumerate(selected_markers):
                out[f"raw::{m}"] = raw_mat[:, j]

    if include_morphology and "morphology" in adata.obsm:
        morph_cols = list(
            adata.uns.get("feature_schema", {}).get("morphology_cols", MORPHOLOGICAL_FEATURES)
        )
        morph = np.asarray(adata.obsm["morphology"], dtype=np.float64)
        for j, mc in enumerate(morph_cols):
            if j < morph.shape[1]:
                out[mc] = morph[:, j]

    for cal_k in (
        "coordinate_units",
        "scale_factor",
        "scale_calibrated",
        "block_pixel_size_um",
        "replicate_metadata_cols",
        "intensity_scale",
    ):
        if cal_k in iris_uns and iris_uns[cal_k] is not None:
            val_k = iris_uns[cal_k]
            if cal_k == "block_pixel_size_um" and isinstance(val_k, Mapping):
                out.attrs[cal_k] = {str(bk): float(bv) for bk, bv in val_k.items()}
            elif cal_k == "replicate_metadata_cols":
                out.attrs[cal_k] = [str(x) for x in val_k]
            else:
                out.attrs[cal_k] = val_k
    if "ensemble_probs" in adata.obsm:
        out.attrs["ensemble_probs"] = np.asarray(adata.obsm["ensemble_probs"], dtype=np.float64)
    if "ensemble_weights" in adata.uns and isinstance(adata.uns["ensemble_weights"], Mapping):
        out.attrs["ensemble_weights"] = {
            str(k): float(v) for k, v in adata.uns["ensemble_weights"].items()
        }
    if "ensemble_classes" in adata.uns:
        out.attrs["ensemble_classes"] = [str(c) for c in adata.uns["ensemble_classes"]]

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
    if "arcsinh" in adata.layers:
        adata.layers["arcsinh"] = np.asarray(adata.layers["arcsinh"], dtype=np.float64)
    if pheno_markers:
        if "eb_aligned" in adata.layers:
            eb_mat = np.asarray(adata.layers["eb_aligned"], dtype=np.float64).copy()
        else:
            eb_mat = np.asarray(
                adata.X.toarray() if issparse(adata.X) else adata.X, dtype=np.float64
            ).copy()
        pheno_idx = [adata.var_names.get_loc(m) for m in pheno_markers]
        eb_mat[:, pheno_idx] = df_eb[pheno_markers].to_numpy(dtype=np.float64)
        adata.layers["eb_aligned"] = eb_mat

    prior_classes = [str(x) for x in prior.index]
    adata.obsm["prior_similarity"] = scores_df[prior_classes].to_numpy(dtype=np.float64)

    if "is_high_confidence" in df_eb.columns:
        adata.obs["is_high_confidence"] = df_eb["is_high_confidence"].fillna(False).to_numpy(
            dtype=bool
        )
    if "hc_label" in df_eb.columns:
        hc_s = df_eb["hc_label"]
        adata.obs["hc_label"] = hc_s.where(hc_s.notna(), "").astype(str).to_numpy()
    for opt_col in _PERSISTED_METADATA_OBS_COLS:
        if opt_col in df_eb.columns:
            adata.obs[opt_col] = _extract_persisted_obs_column(df_eb, opt_col)
    _sync_df_attrs_to_iris_uns(adata, df_eb)

    adata.uns["prior_similarity_classes"] = prior_classes
    adata.uns["prior_matrix"] = {
        "values": prior.to_numpy(dtype=np.float64),
        "cell_types": prior_classes,
        "markers": [str(x) for x in prior.columns],
    }
    adata.uns["calibration"] = {
        "markers": list(cal_ref["markers"]),
        "cofactor": float(cal_ref["cofactor"]),
        "is_arcsinh": bool(cal_ref.get("is_arcsinh", False)),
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
            "is_arcsinh": bool(eb_aligner.get("is_arcsinh", False)),
            "r_iso": float(eb_aligner["r_iso"]),
            "median_1nn_dist": float(eb_aligner["median_1nn_dist"]),
            "marker_iqr_z": {
                str(k): float(v) for k, v in eb_aligner.get("marker_iqr_z", {}).items()
            },
            "parent_bg_q20": {
                str(k): float(v) for k, v in eb_aligner.get("parent_bg_q20", {}).items()
            },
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
            "triage_category",
            "ensemble_agreement",
            "ensemble_confidence",
            "top2_prob_margin",
            "prior_sim_margin",
            "ensemble_entropy",
            "aleatoric_entropy",
            "epistemic_jsd",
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
    for opt_col in _PERSISTED_METADATA_OBS_COLS:
        if opt_col in df_pred.columns:
            adata.obs[opt_col] = _extract_persisted_obs_column(df_pred, opt_col)
    _sync_df_attrs_to_iris_uns(adata, df_pred)

    if "ensemble_label" in df_pred.columns:
        adata.obs["cell_type"] = df_pred["ensemble_label"].astype(str).to_numpy()

    is_low = df_pred["confidence_level"].astype(str).to_numpy() == "LOW"
    qc_mask = (
        pd.Series(df_pred["qc_artifact_mask"], copy=False).fillna(False).astype(bool).to_numpy()
        if "qc_artifact_mask" in df_pred.columns
        else np.zeros(len(df_pred), dtype=bool)
    )
    has_prior_reviews = (
        "review_status" in adata.obs.columns
        and int((adata.obs["review_status"].astype(str).str.lower() == "reviewed").sum()) > 0
    )
    if "pre_review_ensemble_label" in df_pred.columns:
        adata.obs["pre_review_ensemble_label"] = (
            df_pred["pre_review_ensemble_label"].fillna("").astype(str).to_numpy()
        )
    elif (
        "pre_review_ensemble_label" not in adata.obs.columns
        and not has_prior_reviews
        and "ensemble_label" in df_pred.columns
    ):
        adata.obs["pre_review_ensemble_label"] = (
            df_pred["ensemble_label"].fillna("").astype(str).to_numpy()
        )
    if has_prior_reviews:
        is_reviewed = adata.obs["review_status"].astype(str).str.lower().to_numpy() == "reviewed"
        rev_arr = np.where(
            is_reviewed, "reviewed", np.where(is_low, "pending", "not_required")
        )
        rev_arr = np.where(qc_mask, "qc_excluded", rev_arr)
        adata.obs["review_status"] = rev_arr
    else:
        rev_arr = np.where(is_low, "pending", "not_required")
        rev_arr = np.where(qc_mask, "qc_excluded", rev_arr)
        adata.obs["review_status"] = rev_arr
        adata.obs["human_label"] = ""
        adata.obs["review_notes"] = ""
        adata.obs["reviewed_round"] = -1

    if "ensemble_probs" in df_pred.attrs:
        adata.obsm["ensemble_probs"] = np.asarray(df_pred.attrs["ensemble_probs"], dtype=np.float64)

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
    adata = ad.read_h5ad(Path(path))
    raw_iris = adata.uns.get("iris")
    if isinstance(raw_iris, Mapping):
        iris_uns = dict(raw_iris)
        if "coordinate_units" in iris_uns and iris_uns["coordinate_units"] is not None:
            iris_uns["coordinate_units"] = str(iris_uns["coordinate_units"])
        if "scale_factor" in iris_uns and iris_uns["scale_factor"] is not None:
            iris_uns["scale_factor"] = float(iris_uns["scale_factor"])
        if "scale_calibrated" in iris_uns and iris_uns["scale_calibrated"] is not None:
            iris_uns["scale_calibrated"] = bool(iris_uns["scale_calibrated"])
        if isinstance(iris_uns.get("block_pixel_size_um"), Mapping):
            iris_uns["block_pixel_size_um"] = {
                str(k): float(v) for k, v in iris_uns["block_pixel_size_um"].items()
            }
        if "replicate_metadata_cols" in iris_uns and iris_uns["replicate_metadata_cols"] is not None:
            iris_uns["replicate_metadata_cols"] = [
                str(c) for c in list(iris_uns["replicate_metadata_cols"])
            ]
        adata.uns["iris"] = iris_uns
    return adata


def summarize_adata_columns(adata: ad.AnnData, cols: Iterable[str]) -> Dict[str, int]:
    """Utility summarizing presence of obs columns."""
    return {str(c): int(str(c) in adata.obs.columns) for c in cols}


CONDENSED_HITL_EXPORT_COLUMNS: tuple[str, ...] = (
    "HITL_Phenotype",
    "HITL_Confidence",
    "HITL_Confidence_Tier",
    "HITL_Review_Status",
    "HITL_Stage3_PreReview",
    "HITL_Model_Agreement",
    "HITL_Top2_Candidates",
    "HITL_Triage_Category",
)

_HITL_SUMMARY_COLUMNS: tuple[str, ...] = (
    "Section",
    "Category",
    "Count",
    "Percentage",
    "Precision_vs_Ref",
    "Recall_vs_Ref",
    "F1_vs_Ref",
    "Notes",
)

_INTERNAL_STRIP_PREFIXES: tuple[str, ...] = (
    "prior_z::",
    "prior_prob::",
    "prior_sim::",
    "raw::",
    "sim_",
    "pred_",
)

_INTERNAL_STRIP_EXACT: frozenset[str] = frozenset(
    {
        "prior_max_ratio",
        "_source_row_idx",
        "_orig_object_number",
        "source_row_idx",
        "cell_id",
        "cell_uid",
        "block_cell_id",
        "voron_x_px",
        "voron_y_px",
        "area_px2",
        "area_um2",
        "is_high_confidence",
        "hc_label",
        "pre_review_ensemble_label",
        "ensemble_label",
        "candidate_label",
        "final_phenotype",
        "confidence_level",
        "review_status",
        "human_label",
        "review_notes",
        "reviewed_round",
        "cluster_id",
        "cluster_size",
        "adjudication_granularity",
        "action_mode",
        "triage_category",
        "triage_reason",
        "triage_flags",
        "ensemble_confidence",
        "ensemble_agreement",
        "top2_prob_margin",
        "prior_sim_margin",
        "ensemble_entropy",
        "aleatoric_entropy",
        "epistemic_jsd",
        "max_marker_threshold_ratio",
        "max_conflict_score",
        "conflict_markers",
        "conflict_details",
        "top2_candidates",
        "qc_artifact_mask",
        "qc_artifact_reason",
        "label_source",
        "sample_weight",
        "candidate_label_before",
        "event_idx",
        "round_num",
        *CONDENSED_HITL_EXPORT_COLUMNS,
    }
)

_NON_CELLTYPE_LOWER: frozenset[str] = frozenset(
    {str(lbl).strip().lower() for lbl in NON_CELLTYPE_LABELS} | {"", "nan", "none"}
)


def _clean_string_array(
    df: pd.DataFrame,
    candidates: Sequence[str],
    fallback: str = "",
) -> np.ndarray:
    """Resolve the first non-empty string value per row across *candidates*."""
    n_rows = len(df)
    out = np.full(n_rows, "", dtype=object)
    if n_rows == 0:
        return out
    for col in candidates:
        if col not in df.columns:
            continue
        s = df[col]
        vals = s.where(s.notna(), "").astype(str).str.strip()
        vals = vals.where(~vals.str.lower().isin(("nan", "none")), "")
        need = out == ""
        if not np.any(need):
            break
        out = np.where(need, vals.to_numpy(dtype=object), out)
    if fallback:
        out = np.where(out == "", fallback, out)
    return out


def _synthesize_triage_category(tier: str, reason_low: str) -> str:
    """Synthesize a clean human-readable triage category from tier and reason."""
    if tier == "QC_EXCLUDED" or "qc_excluded" in reason_low:
        return "QC Excluded Artifact"
    if tier == "HUMAN_VERIFIED":
        return "Human-Verified Review"
    if tier == "AUTO_UNASSIGNED" or "pan_negative" in reason_low:
        return "Pan-Negative Unstained"
    if tier == "HIGH" or reason_low == "high_confidence_consensus":
        return "High-Confidence Consensus"
    if "lineage_conflict_coexpression" in reason_low:
        return "Co-Expression Conflict"
    if any(k in reason_low for k in ("model_disagreement", "low_probability", "epistemic")):
        return "Ensemble Disagreement"
    if any(k in reason_low for k in ("subthreshold_weak_support", "ambiguous_boundary_tie")):
        return "Borderline / Subtype Tie"
    return "Low-Confidence Candidate"


def _align_raw_source_base(
    df_working: pd.DataFrame,
    raw_source_df: pd.DataFrame,
) -> pd.DataFrame:
    """Align *df_working* rows 1:1 back onto *raw_source_df* preserving exact column order."""
    n_work = len(df_working)
    n_raw = len(raw_source_df)
    if n_work == 0:
        base_df = raw_source_df.iloc[0:0].copy().reset_index(drop=True)
    else:
        matched_idx: Optional[np.ndarray] = None
        if (
            "block_id" in df_working.columns
            and "block_id" not in raw_source_df.columns
            and "source_row_idx" in df_working.columns
        ):
            idx_candidates: tuple[str, ...] = ("source_row_idx", "_source_row_idx")
        else:
            idx_candidates = ("_source_row_idx", "source_row_idx")

        for idx_col in idx_candidates:
            if idx_col not in df_working.columns:
                continue
            num = pd.to_numeric(df_working[idx_col], errors="coerce").to_numpy(dtype=np.float64)
            if not (np.all(np.isfinite(num)) and np.all(np.floor(num) == num)):
                continue
            idx_int = num.astype(np.int64)
            if np.all((idx_int >= 0) & (idx_int < n_raw)) and len(np.unique(idx_int)) == n_work:
                matched_idx = idx_int
                break

        if matched_idx is None:
            if n_raw == n_work:
                matched_idx = np.arange(n_work, dtype=np.int64)
            else:
                raise ValueError(
                    f"Cannot map df_working ({n_work} rows) onto raw_source_df ({n_raw} rows) "
                    "without valid 1:1 '_source_row_idx' or 'source_row_idx' indices."
                )
        base_df = raw_source_df.iloc[matched_idx].copy().reset_index(drop=True)

    drop_hitl = [c for c in CONDENSED_HITL_EXPORT_COLUMNS if c in base_df.columns]
    if drop_hitl:
        base_df = base_df.drop(columns=drop_hitl)
    return base_df


def build_condensed_hitl_export_df(
    df_working: pd.DataFrame,
    raw_source_df: Optional[pd.DataFrame] = None,
    *,
    extra_context_cols: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Build a clean single-cell table appending the 8 canonical ``HITL_*`` columns."""
    if df_working is None:
        raise ValueError("df_working cannot be None.")

    n_rows = len(df_working)
    if raw_source_df is not None:
        base_df = _align_raw_source_base(df_working, raw_source_df)
    else:
        keep_cols = [
            col
            for col in df_working.columns
            if str(col) not in _INTERNAL_STRIP_EXACT
            and not str(col).startswith(_INTERNAL_STRIP_PREFIXES)
        ]
        base_df = df_working[keep_cols].copy().reset_index(drop=True)

    if extra_context_cols:
        existing_cols = set(base_df.columns)
        for col in extra_context_cols:
            col_s = str(col)
            if (
                col_s in df_working.columns
                and col_s not in existing_cols
                and col_s not in CONDENSED_HITL_EXPORT_COLUMNS
            ):
                base_df[col_s] = df_working[col_s].to_numpy()
                existing_cols.add(col_s)

    pheno_arr = _clean_string_array(
        df_working,
        ("final_phenotype", "ensemble_label", "candidate_label", "HITL_Phenotype"),
        fallback="Unassigned",
    )

    conf_col = (
        "ensemble_confidence"
        if "ensemble_confidence" in df_working.columns
        else ("HITL_Confidence" if "HITL_Confidence" in df_working.columns else None)
    )
    if conf_col is not None:
        conf_arr = np.round(
            pd.to_numeric(df_working[conf_col], errors="coerce").to_numpy(dtype=np.float64),
            4,
        )
    else:
        conf_arr = np.full(n_rows, np.nan, dtype=np.float64)

    qc_mask = (
        pd.Series(df_working["qc_artifact_mask"], copy=False).fillna(False).astype(bool).to_numpy()
        if "qc_artifact_mask" in df_working.columns
        else np.zeros(n_rows, dtype=bool)
    )
    rev_raw = _clean_string_array(df_working, ("review_status", "HITL_Review_Status"), fallback="")
    rev_low = np.asarray([str(v).lower() for v in rev_raw], dtype=object)
    conf_raw = _clean_string_array(
        df_working,
        ("confidence_level", "HITL_Confidence_Tier"),
        fallback="",
    )
    conf_up = np.asarray([str(v).upper() for v in conf_raw], dtype=object)
    reason_raw = _clean_string_array(df_working, ("triage_reason",), fallback="")
    reason_low = np.asarray([str(v).lower() for v in reason_raw], dtype=object)

    tier_arr = np.where(conf_up != "", conf_up, "LOW").astype(object)
    is_auto = (rev_low == "auto_unassigned") | (reason_low == "pan_negative_or_artefact")
    tier_arr = np.where(is_auto, "AUTO_UNASSIGNED", tier_arr)
    is_hv = (rev_low == "reviewed") | np.isin(conf_up, ["HUMAN_VERIFIED", "VERIFIED_UNASSIGNED"])
    tier_arr = np.where(is_hv, "HUMAN_VERIFIED", tier_arr)
    is_qc = qc_mask | (rev_low == "qc_excluded")
    tier_arr = np.where(is_qc, "QC_EXCLUDED", tier_arr)

    synth_rev = np.full(n_rows, "pending", dtype=object)
    synth_rev = np.where(tier_arr == "HIGH", "not_required", synth_rev)
    synth_rev = np.where(tier_arr == "AUTO_UNASSIGNED", "auto_unassigned", synth_rev)
    synth_rev = np.where(tier_arr == "HUMAN_VERIFIED", "reviewed", synth_rev)
    synth_rev = np.where(tier_arr == "QC_EXCLUDED", "qc_excluded", synth_rev)
    rev_out = np.where(rev_low != "", rev_low, synth_rev)
    rev_out = np.where(is_qc, "qc_excluded", rev_out)

    stage3_arr = _clean_string_array(
        df_working,
        (
            "pre_review_ensemble_label",
            "HITL_Stage3_PreReview",
            "ensemble_label",
            "candidate_label",
        ),
        fallback="",
    )
    stage3_arr = np.where(stage3_arr != "", stage3_arr, pheno_arr)

    agr_col = (
        "ensemble_agreement"
        if "ensemble_agreement" in df_working.columns
        else ("HITL_Model_Agreement" if "HITL_Model_Agreement" in df_working.columns else None)
    )
    if agr_col is not None:
        agr_arr = np.round(
            pd.to_numeric(df_working[agr_col], errors="coerce").to_numpy(dtype=np.float64),
            4,
        )
    else:
        agr_arr = np.full(n_rows, np.nan, dtype=np.float64)

    top2_arr = _clean_string_array(
        df_working,
        ("top2_candidates", "HITL_Top2_Candidates"),
        fallback="",
    )

    existing_cat = _clean_string_array(
        df_working,
        ("triage_category", "HITL_Triage_Category"),
        fallback="",
    )
    triage_cat_arr = np.array(
        [
            cat if cat else _synthesize_triage_category(str(t), str(r))
            for cat, t, r in zip(existing_cat.tolist(), tier_arr.tolist(), reason_low.tolist())
        ],
        dtype=object,
    )

    base_df["HITL_Phenotype"] = pheno_arr
    base_df["HITL_Confidence"] = conf_arr.astype(np.float64)
    base_df["HITL_Confidence_Tier"] = tier_arr
    base_df["HITL_Review_Status"] = rev_out
    base_df["HITL_Stage3_PreReview"] = stage3_arr
    base_df["HITL_Model_Agreement"] = agr_arr.astype(np.float64)
    base_df["HITL_Top2_Candidates"] = top2_arr
    base_df["HITL_Triage_Category"] = triage_cat_arr
    return base_df


def build_hitl_summary_sheet_df(
    export_df: pd.DataFrame,
    reference_col: Optional[str] = MANUAL_GATING_COL,
) -> pd.DataFrame:
    """Build a tabular ``HITL_Summary`` report DataFrame from a condensed HITL export table."""
    if export_df is None:
        raise ValueError("export_df cannot be None.")

    work_df = (
        export_df
        if "HITL_Phenotype" in export_df.columns and "HITL_Confidence_Tier" in export_df.columns
        else build_condensed_hitl_export_df(export_df)
    )
    total_cells = int(len(work_df))
    pheno_s = (
        work_df["HITL_Phenotype"]
        .where(work_df["HITL_Phenotype"].notna(), "Unassigned")
        .astype(str)
        .str.strip()
    )
    pheno_s = pheno_s.where(pheno_s != "", "Unassigned")
    is_unassigned = pheno_s.str.lower().isin(_NON_CELLTYPE_LOWER)
    n_unassigned = int(is_unassigned.sum())
    n_assigned = int(total_cells - n_unassigned)

    def _pct(cnt: int) -> float:
        return round(100.0 * cnt / total_cells, 2) if total_cells > 0 else 0.0

    rows: List[Dict[str, Any]] = [
        {
            "Section": "Cohort_Overview",
            "Category": "Total_Cells",
            "Count": total_cells,
            "Percentage": 100.0 if total_cells > 0 else 0.0,
            "Precision_vs_Ref": np.nan,
            "Recall_vs_Ref": np.nan,
            "F1_vs_Ref": np.nan,
            "Notes": "Total single cells in exported table",
        },
        {
            "Section": "Cohort_Overview",
            "Category": "Assigned_Lineage_Cells",
            "Count": n_assigned,
            "Percentage": _pct(n_assigned),
            "Precision_vs_Ref": np.nan,
            "Recall_vs_Ref": np.nan,
            "F1_vs_Ref": np.nan,
            "Notes": "Cells assigned a biological phenotype",
        },
        {
            "Section": "Cohort_Overview",
            "Category": "Unassigned_Cells",
            "Count": n_unassigned,
            "Percentage": _pct(n_unassigned),
            "Precision_vs_Ref": np.nan,
            "Recall_vs_Ref": np.nan,
            "F1_vs_Ref": np.nan,
            "Notes": "Unassigned, pan-negative, or QC-excluded cells",
        },
    ]

    tier_s = (
        work_df["HITL_Confidence_Tier"]
        .where(work_df["HITL_Confidence_Tier"].notna(), "LOW")
        .astype(str)
        .str.strip()
    )
    canonical_tiers = ("HIGH", "HUMAN_VERIFIED", "LOW", "AUTO_UNASSIGNED", "QC_EXCLUDED")
    tier_counts = tier_s.value_counts().to_dict()
    ordered_tiers = list(canonical_tiers) + sorted(
        t for t in tier_counts if t not in canonical_tiers
    )
    for tier_name in ordered_tiers:
        cnt = int(tier_counts.get(tier_name, 0))
        rows.append(
            {
                "Section": "Confidence_Tier",
                "Category": tier_name,
                "Count": cnt,
                "Percentage": _pct(cnt),
                "Precision_vs_Ref": np.nan,
                "Recall_vs_Ref": np.nan,
                "F1_vs_Ref": np.nan,
                "Notes": "",
            }
        )

    has_ref = False
    ref_classes: List[str] = []
    per_class_metrics: Dict[str, tuple[float, float, float, int]] = {}
    if reference_col and reference_col in work_df.columns and total_cells > 0:
        ref_raw = work_df[reference_col]
        ref_clean = ref_raw.where(ref_raw.notna(), "").astype(str).str.strip()
        ref_labeled_mask = ~ref_clean.str.lower().isin(_NON_CELLTYPE_LOWER)
        n_ref = int(ref_labeled_mask.sum())
        if n_ref > 0:
            has_ref = True
            true_ref = ref_clean[ref_labeled_mask].to_numpy(dtype=object)
            pred_ref = pheno_s[ref_labeled_mask].to_numpy(dtype=object)
            ref_classes = sorted({str(c) for c in true_ref.tolist()})

            labeled_acc = float(np.mean(pred_ref == true_ref))
            assigned_ref_mask = ref_labeled_mask & (~is_unassigned)
            n_assigned_ref = int(assigned_ref_mask.sum())
            if n_assigned_ref > 0:
                assigned_acc = float(
                    np.mean(
                        pheno_s[assigned_ref_mask].to_numpy(dtype=object)
                        == ref_clean[assigned_ref_mask].to_numpy(dtype=object)
                    )
                )
            else:
                assigned_acc = float("nan")

            weighted_f1 = float(
                f1_score(
                    true_ref,
                    pred_ref,
                    labels=ref_classes,
                    average="weighted",
                    zero_division=0,
                )
            )
            macro_f1 = float(
                f1_score(
                    true_ref,
                    pred_ref,
                    labels=ref_classes,
                    average="macro",
                    zero_division=0,
                )
            )
            unique_obs = set(true_ref.tolist()) | set(pred_ref.tolist())
            if len(unique_obs) <= 1:
                kappa = 1.0 if len(true_ref) > 0 and np.all(true_ref == pred_ref) else 0.0
            else:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    raw_k = float(cohen_kappa_score(true_ref, pred_ref))
                kappa = 0.0 if np.isnan(raw_k) else raw_k

            rows.extend(
                [
                    {
                        "Section": "Reference_Concordance",
                        "Category": "Labeled_Reference_Accuracy",
                        "Count": n_ref,
                        "Percentage": round(labeled_acc * 100.0, 2),
                        "Precision_vs_Ref": np.nan,
                        "Recall_vs_Ref": round(labeled_acc, 4),
                        "F1_vs_Ref": np.nan,
                        "Notes": f"Exact accuracy across non-Unassigned {reference_col} cells",
                    },
                    {
                        "Section": "Reference_Concordance",
                        "Category": "Assigned_Lineage_Accuracy",
                        "Count": n_assigned_ref,
                        "Percentage": (
                            round(assigned_acc * 100.0, 2)
                            if np.isfinite(assigned_acc)
                            else np.nan
                        ),
                        "Precision_vs_Ref": (
                            round(assigned_acc, 4) if np.isfinite(assigned_acc) else np.nan
                        ),
                        "Recall_vs_Ref": np.nan,
                        "F1_vs_Ref": np.nan,
                        "Notes": (
                            f"Exact accuracy on assigned-lineage cells with {reference_col} labels"
                        ),
                    },
                    {
                        "Section": "Reference_Concordance",
                        "Category": "Weighted_F1",
                        "Count": n_ref,
                        "Percentage": round(weighted_f1 * 100.0, 2),
                        "Precision_vs_Ref": np.nan,
                        "Recall_vs_Ref": np.nan,
                        "F1_vs_Ref": round(weighted_f1, 4),
                        "Notes": f"Support-weighted F1 against {reference_col}",
                    },
                    {
                        "Section": "Reference_Concordance",
                        "Category": "Macro_F1",
                        "Count": n_ref,
                        "Percentage": round(macro_f1 * 100.0, 2),
                        "Precision_vs_Ref": np.nan,
                        "Recall_vs_Ref": np.nan,
                        "F1_vs_Ref": round(macro_f1, 4),
                        "Notes": f"Unweighted macro F1 across {len(ref_classes)} reference classes",
                    },
                    {
                        "Section": "Reference_Concordance",
                        "Category": "Cohen_Kappa",
                        "Count": n_ref,
                        "Percentage": round(kappa * 100.0, 2),
                        "Precision_vs_Ref": np.nan,
                        "Recall_vs_Ref": np.nan,
                        "F1_vs_Ref": np.nan,
                        "Notes": f"cohen_kappa={kappa:.4f} vs {reference_col}",
                    },
                ]
            )

            eval_classes = set(ref_classes) | {
                str(c) for c in pred_ref.tolist() if str(c).strip().lower() not in _NON_CELLTYPE_LOWER
            }
            for cls_name in eval_classes:
                tp = int(np.sum((pred_ref == cls_name) & (true_ref == cls_name)))
                fp = int(np.sum((pred_ref == cls_name) & (true_ref != cls_name)))
                fn = int(np.sum((pred_ref != cls_name) & (true_ref == cls_name)))
                support = tp + fn
                prec = (
                    round(tp / (tp + fp), 4)
                    if (tp + fp) > 0
                    else (0.0 if support > 0 else float("nan"))
                )
                rec = round(tp / support, 4) if support > 0 else float("nan")
                denom = 2 * tp + fp + fn
                f1_c = (
                    round((2 * tp) / denom, 4)
                    if denom > 0
                    else (0.0 if support > 0 else float("nan"))
                )
                per_class_metrics[cls_name] = (prec, rec, f1_c, support)

    pheno_counts = pheno_s.value_counts().to_dict()
    all_phenos = set(pheno_counts.keys()) | set(ref_classes)
    ordered_phenos = sorted(
        all_phenos,
        key=lambda name: (
            1 if str(name).strip().lower() in _NON_CELLTYPE_LOWER else 0,
            -int(pheno_counts.get(name, 0)),
            str(name),
        ),
    )
    for cls_name in ordered_phenos:
        cnt = int(pheno_counts.get(cls_name, 0))
        if has_ref and cls_name in per_class_metrics:
            prec, rec, f1_c, support = per_class_metrics[cls_name]
            note = f"ref_support={support}"
        else:
            prec, rec, f1_c = np.nan, np.nan, np.nan
            note = ""
        rows.append(
            {
                "Section": "Phenotype_Distribution",
                "Category": str(cls_name),
                "Count": cnt,
                "Percentage": _pct(cnt),
                "Precision_vs_Ref": prec,
                "Recall_vs_Ref": rec,
                "F1_vs_Ref": f1_c,
                "Notes": note,
            }
        )

    return pd.DataFrame(rows, columns=list(_HITL_SUMMARY_COLUMNS))


def export_condensed_hitl_table(
    df_working: pd.DataFrame,
    path: Union[str, Path],
    *,
    raw_source_df: Optional[pd.DataFrame] = None,
    extra_context_cols: Optional[Sequence[str]] = None,
    reference_col: Optional[str] = MANUAL_GATING_COL,
    include_summary_sheet: bool = True,
) -> pd.DataFrame:
    """Build and write condensed HITL single-cell table to ``.csv``/``.csv.gz`` or ``.xlsx``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    export_df = build_condensed_hitl_export_df(
        df_working,
        raw_source_df=raw_source_df,
        extra_context_cols=extra_context_cols,
    )
    lower_name = out_path.name.lower()
    if lower_name.endswith((".xlsx", ".xls")):
        with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
            export_df.to_excel(writer, sheet_name="Sheet1", index=False)
            if include_summary_sheet:
                summary_df = build_hitl_summary_sheet_df(
                    export_df,
                    reference_col=reference_col,
                )
                summary_df.to_excel(writer, sheet_name="HITL_Summary", index=False)
    elif lower_name.endswith((".tsv", ".tsv.gz")):
        export_df.to_csv(out_path, sep="\t", index=False, encoding="utf-8")
    else:
        export_df.to_csv(out_path, index=False, encoding="utf-8")
    return export_df


__all__ = [
    "CONDENSED_HITL_EXPORT_COLUMNS",
    "build_condensed_hitl_export_df",
    "build_hitl_summary_sheet_df",
    "build_initial_cohort_adata",
    "export_condensed_hitl_table",
    "extract_dataframe_view",
    "load_cohort_adata",
    "save_cohort_adata",
    "update_adata_stage1",
    "update_adata_stage3",
]
