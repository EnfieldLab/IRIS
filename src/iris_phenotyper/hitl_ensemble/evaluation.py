"""HITL Ensemble Evaluation Utilities.

- Computes standardized classification, calibration, and certainty-tier benchmark metrics.
- Reports manual-gating concordance, per-core breakdowns, and pairwise base-model agreement.
"""
from __future__ import annotations

import warnings
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize

from .config import (
    ARCSINH_COFACTOR,
    CONFLICT_VIOLATION_THRESHOLD,
    GROUP_COL,
    MANUAL_GATING_COL,
    MIN_SIMILARITY_MARGIN,
    MODEL_NAMES,
)
from .stage1_seeds import _is_already_arcsinh, _resolve_cofactor, _resolve_sample_col


def compute_calibration_diagnostics(
    y_true: Sequence[int] | np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 15,
) -> Tuple[float, float]:
    """Compute multi-class Brier score and Expected Calibration Error (ECE)."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    n_samples = len(y_true_arr)
    if n_samples == 0 or y_prob_arr.ndim != 2:
        return float("nan"), float("nan")

    n_classes = y_prob_arr.shape[1]
    one_hot = np.eye(n_classes, dtype=float)[y_true_arr]
    brier_score = float(np.mean(np.sum((y_prob_arr - one_hot) ** 2, axis=1)))

    confidences = np.max(y_prob_arr, axis=1)
    predictions = np.argmax(y_prob_arr, axis=1)
    accuracies = (predictions == y_true_arr).astype(float)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        in_bin = (
            (confidences >= lo) & (confidences <= hi)
            if i == 0
            else (confidences > lo) & (confidences <= hi)
        )
        prop_in_bin = float(np.mean(in_bin))
        if prop_in_bin > 0.0:
            acc_in_bin = float(np.mean(accuracies[in_bin]))
            avg_conf_in_bin = float(np.mean(confidences[in_bin]))
            ece += abs(avg_conf_in_bin - acc_in_bin) * prop_in_bin

    return float(brier_score), float(ece)


def compute_all_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    y_prob: np.ndarray,
    class_names: Sequence[str],
    model_name: str = "Model",
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Compute imbalanced multi-class metrics, calibration diagnostics, and per-class report."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    n_classes = len(class_names)

    all_labels = list(range(n_classes))
    y_true_list = np.asarray(y_true_arr).tolist()
    y_pred_list = np.asarray(y_pred_arr).tolist()
    n_unique_observed = len(set(y_true_list) | set(y_pred_list))
    if n_unique_observed <= 1:
        kappa_val = 0.0
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            raw_kappa = float(cohen_kappa_score(y_true_arr, y_pred_arr))
        kappa_val = 0.0 if np.isnan(raw_kappa) else raw_kappa

    metrics: Dict[str, Any] = {
        "model": model_name,
        "balanced_accuracy": float(balanced_accuracy_score(y_true_arr, y_pred_arr)),
        "macro_f1": float(
            f1_score(
                y_true_arr,
                y_pred_arr,
                labels=all_labels,
                average="macro",
                zero_division=0,
            )
        ),
        "weighted_f1": float(
            f1_score(
                y_true_arr,
                y_pred_arr,
                labels=all_labels,
                average="weighted",
                zero_division=0,
            )
        ),
        "macro_precision": float(
            precision_score(
                y_true_arr,
                y_pred_arr,
                labels=all_labels,
                average="macro",
                zero_division=0,
            )
        ),
        "macro_recall": float(
            recall_score(
                y_true_arr,
                y_pred_arr,
                labels=all_labels,
                average="macro",
                zero_division=0,
            )
        ),
        "cohen_kappa": kappa_val,
        "matthews_corrcoef": float(matthews_corrcoef(y_true_arr, y_pred_arr)),
    }

    try:
        if n_classes == 2 and y_prob_arr.ndim == 2 and y_prob_arr.shape[1] == 2:
            metrics["roc_auc_ovr"] = float(roc_auc_score(y_true_arr, y_prob_arr[:, 1]))
        else:
            metrics["roc_auc_ovr"] = float(
                roc_auc_score(y_true_arr, y_prob_arr, multi_class="ovr", average="macro")
            )
    except ValueError:
        metrics["roc_auc_ovr"] = float("nan")

    try:
        if n_classes == 2 and y_prob_arr.ndim == 2 and y_prob_arr.shape[1] == 2:
            metrics["pr_auc_macro"] = float(average_precision_score(y_true_arr, y_prob_arr[:, 1]))
        else:
            y_bin = label_binarize(y_true_arr, classes=list(range(n_classes)))
            metrics["pr_auc_macro"] = float(
                average_precision_score(y_bin, y_prob_arr, average="macro")
            )
    except ValueError:
        metrics["pr_auc_macro"] = float("nan")

    try:
        metrics["log_loss"] = float(
            log_loss(y_true_arr, y_prob_arr, labels=list(range(n_classes)))
        )
    except ValueError:
        metrics["log_loss"] = float("nan")

    try:
        brier_score, ece = compute_calibration_diagnostics(y_true_arr, y_prob_arr)
        metrics["brier_score"] = brier_score
        metrics["ece"] = ece
    except (ValueError, IndexError):
        metrics["brier_score"] = float("nan")
        metrics["ece"] = float("nan")

    report = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=list(range(n_classes)),
        target_names=list(class_names),
        output_dict=True,
        zero_division=0,
    )
    return metrics, pd.DataFrame(report).T


def _empty_manual_gating_result(model_name: str) -> Tuple[Dict[str, Any], pd.DataFrame]:
    empty_df = pd.DataFrame(
        columns=[
            "manual_gating_class",
            "n_cells",
            "exact_recall",
            "lineage_recall",
            "broad_lineage_recall",
        ]
    )
    summary = {
        "model": model_name,
        "n_gated_eval": 0,
        "exact_concordance": float("nan"),
        "lineage_concordance": float("nan"),
        "broad_lineage_concordance": float("nan"),
        "lineage_balanced_accuracy": float("nan"),
    }
    return summary, empty_df


def evaluate_against_manual_gating(
    df_subset: pd.DataFrame,
    pred_labels: Sequence[Any] | pd.Series | np.ndarray,
    prior_classes: Sequence[str],
    model_name: str = "Model",
    gating_col: str = MANUAL_GATING_COL,
    collapse_map: Optional[Mapping[str, str]] = None,
    broad_lineage_groups: Optional[Sequence[Sequence[str]]] = None,
    cell_type_col: Optional[str] = None,
    label_col: Optional[str] = None,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Validate predictions against manual gating (``GROUP``) when present.

    Gracefully returns an empty summary if ``gating_col`` is absent or has no
    matching classes. Project-specific subtype collapse rules are opt-in via
    *collapse_map* and *broad_lineage_groups* (defaulting to exact matching).
    """
    eff_gating_col = next(
        (c for c in (cell_type_col, label_col, gating_col) if c and c in df_subset.columns),
        gating_col,
    )
    if len(df_subset) == 0 or eff_gating_col not in df_subset.columns:
        return _empty_manual_gating_result(model_name)

    valid_mask = df_subset[eff_gating_col].isin(list(prior_classes))
    valid = df_subset.loc[valid_mask]
    if len(valid) == 0:
        return _empty_manual_gating_result(model_name)

    pred_vals = (
        pred_labels.to_numpy()
        if isinstance(pred_labels, pd.Series)
        else np.asarray(pred_labels)
    )
    pred_raw = pd.Series(pred_vals, index=df_subset.index).loc[valid.index]
    pred_s = pred_raw.where(pred_raw.notna(), "Unassigned").astype(str)
    true_s = valid[eff_gating_col].where(valid[eff_gating_col].notna(), "").astype(str)

    exact_match = pred_s == true_s
    if collapse_map:
        cmap = {str(k): str(v) for k, v in collapse_map.items()}
        collapsed_pred = pred_s.replace(cmap)
        collapsed_true = true_s.replace(cmap)
        lineage_match = (collapsed_pred == true_s) | (collapsed_pred == collapsed_true)
    else:
        lineage_match = exact_match.copy()

    if broad_lineage_groups:
        broad_match = lineage_match.copy()
        for grp in broad_lineage_groups:
            grp_set = [str(g) for g in grp]
            broad_match = broad_match | (pred_s.isin(grp_set) & true_s.isin(grp_set))
    else:
        broad_match = lineage_match.copy()

    per_class = []
    for cls in sorted(true_s.astype(str).unique()):
        m = true_s.astype(str) == cls
        per_class.append(
            {
                "manual_gating_class": cls,
                "n_cells": int(m.sum()),
                "exact_recall": float(exact_match[m].mean()),
                "lineage_recall": float(lineage_match[m].mean()),
                "broad_lineage_recall": float(broad_match[m].mean()),
            }
        )
    per_class_df = pd.DataFrame(per_class)

    summary = {
        "model": model_name,
        "n_gated_eval": int(len(valid)),
        "exact_concordance": float(exact_match.mean()),
        "lineage_concordance": float(lineage_match.mean()),
        "broad_lineage_concordance": float(broad_match.mean()),
        "lineage_balanced_accuracy": float(per_class_df["lineage_recall"].mean()),
    }
    return summary, per_class_df


_TIER_SUMMARY_COLUMNS = [
    "tier",
    "n_cells",
    "n_gated_eval",
    "pct_high",
    "exact_concordance",
    "lineage_concordance",
    "broad_lineage_concordance",
    "lineage_balanced_accuracy",
    "n_high",
    "n_human_verified",
    "high_exact_concordance",
    "high_lineage_concordance",
    "high_broad_concordance",
    "high_lineage_ba",
]


def evaluate_certainty_tiers(
    df_pred: pd.DataFrame,
    df_raw_hc: pd.DataFrame,
    sim_df: pd.DataFrame,
    cal_thresh_df: pd.DataFrame,
    prior: pd.DataFrame,
    *,
    cofactor: float = ARCSINH_COFACTOR,
    arcsinh_cofactor: Optional[float] = None,
    conflict_thresh: float = CONFLICT_VIOLATION_THRESHOLD,
    min_sim_margin: float = MIN_SIMILARITY_MARGIN,
    gating_col: str = MANUAL_GATING_COL,
    cell_type_col: Optional[str] = None,
    label_col: Optional[str] = None,
) -> pd.DataFrame:
    """Stratify predictions across 5 biological certainty tiers and evaluate concordance."""
    eff_cf = _resolve_cofactor(cofactor, arcsinh_cofactor=arcsinh_cofactor)
    gating_col = next(
        (c for c in (cell_type_col, label_col, gating_col) if c and c in df_pred.columns),
        gating_col,
    )
    cofactor = eff_cf
    if len(df_pred) == 0 or prior is None or len(prior.index) == 0:
        return pd.DataFrame(columns=_TIER_SUMMARY_COLUMNS)

    if "cell_id" in df_pred.columns and "cell_id" in df_raw_hc.columns:
        raw_aligned = (
            df_raw_hc.drop_duplicates(subset=["cell_id"], keep="last")
            .set_index("cell_id")
            .reindex(df_pred["cell_id"].values)
            .reset_index()
        )
    else:
        raw_aligned = df_raw_hc.reset_index(drop=True)

    if "cell_id" in df_pred.columns and "cell_id" in sim_df.columns:
        sim_aligned = (
            sim_df.drop_duplicates(subset=["cell_id"], keep="last")
            .set_index("cell_id")
            .reindex(df_pred["cell_id"].values)
            .reset_index()
        )
    else:
        sim_aligned = sim_df.reset_index(drop=True)

    prior_str_lookup = {str(c): c for c in prior.index}
    prior_classes = [str(c) for c in prior.index if str(c) in sim_aligned.columns]
    if not prior_classes:
        return pd.DataFrame(columns=_TIER_SUMMARY_COLUMNS)

    sim_mat = sim_aligned[prior_classes].to_numpy(dtype=float)
    if sim_mat.shape[1] >= 2:
        part = np.partition(sim_mat, -2, axis=1)
        margin = part[:, -1] - part[:, -2]
    else:
        margin = np.ones(len(df_pred), dtype=float)
    best_types = np.asarray(prior_classes)[np.argmax(sim_mat, axis=1)]

    markers = [m for m in prior.columns if m in raw_aligned.columns or m in df_pred.columns]
    marker_src = raw_aligned if all(m in raw_aligned.columns for m in markers) else df_pred
    marker_block = marker_src[markers]
    Z = (
        marker_block.astype(float)
        if _is_already_arcsinh(marker_block)
        else np.arcsinh(marker_block.clip(lower=0.0) / cofactor)
    )

    cal_idx = cal_thresh_df.set_index("marker")
    tau_z = cal_idx["final_pos_threshold_z"].to_dict()
    excl_z = cal_idx["soft_excl_anchor_z"].to_dict()
    scale_z = cal_idx["scale_z"].to_dict()

    conj_valid = np.zeros(len(df_pred), dtype=bool)
    for ct in prior_classes:
        rows = np.where(best_types == ct)[0]
        if len(rows) == 0:
            continue
        sig = prior.loc[prior_str_lookup[ct]]
        pos_m = [m for m in sig[sig == 1].index.tolist() if m in markers and m in tau_z]
        neg_m = [m for m in sig[sig == 0].index.tolist() if m in markers and m in excl_z]
        pos_ok = (
            Z.iloc[rows][pos_m].ge(pd.Series({m: tau_z[m] for m in pos_m})).all(axis=1).values
            if pos_m
            else np.ones(len(rows), dtype=bool)
        )
        if neg_m:
            max_viol = np.column_stack(
                [
                    (Z.iloc[rows][m].values - excl_z[m]) / max(scale_z[m], 1e-6)
                    for m in neg_m
                ]
            ).max(axis=1)
            conj_valid[rows] = pos_ok & (max_viol <= conflict_thresh)
        else:
            conj_valid[rows] = pos_ok

    if "is_high_confidence" in raw_aligned.columns:
        is_seed = raw_aligned["is_high_confidence"].fillna(False).astype(bool).values
    elif "hc_label" in raw_aligned.columns:
        is_seed = raw_aligned["hc_label"].notna().values
    else:
        is_seed = np.zeros(len(df_pred), dtype=bool)

    tiers = [
        ("Tier 1 (Seeds)", is_seed),
        ("Tier 2 (Clean Non-Seeds)", (~is_seed) & conj_valid & (margin >= min_sim_margin)),
        ("Tier 3 (Ambiguous Ties)", (~is_seed) & conj_valid & (margin < min_sim_margin)),
        ("Tier 4 (Failed conj_valid)", (~is_seed) & (~conj_valid)),
        ("All Non-Seed Unknown Cells", (~is_seed)),
    ]

    pred_work = df_pred.reset_index(drop=True)
    if gating_col not in pred_work.columns and gating_col in raw_aligned.columns:
        pred_work[gating_col] = raw_aligned[gating_col].values

    rows_out = []
    for tier_name, mask in tiers:
        sub = pred_work.loc[mask]
        n_cells = int(len(sub))
        has_conf = "confidence_level" in sub.columns
        sub_high = sub[sub["confidence_level"] == "HIGH"] if has_conf else sub.iloc[0:0]
        n_human_ver = int((sub["confidence_level"] == "HUMAN_VERIFIED").sum()) if has_conf else 0
        pct_high = float(100.0 * len(sub_high) / n_cells) if n_cells > 0 and has_conf else np.nan
        mg_sum, _ = evaluate_against_manual_gating(
            sub, sub["ensemble_label"], prior_classes, model_name=tier_name, gating_col=gating_col
        )
        mg_high, _ = evaluate_against_manual_gating(
            sub_high,
            sub_high["ensemble_label"],
            prior_classes,
            model_name=f"{tier_name}_HIGH",
            gating_col=gating_col,
        )
        rows_out.append(
            {
                "tier": tier_name,
                "n_cells": n_cells,
                "n_gated_eval": mg_sum["n_gated_eval"],
                "pct_high": pct_high,
                "exact_concordance": mg_sum["exact_concordance"],
                "lineage_concordance": mg_sum["lineage_concordance"],
                "broad_lineage_concordance": mg_sum["broad_lineage_concordance"],
                "lineage_balanced_accuracy": mg_sum["lineage_balanced_accuracy"],
                "n_high": int(len(sub_high)),
                "n_human_verified": n_human_ver,
                "high_exact_concordance": mg_high["exact_concordance"],
                "high_lineage_concordance": mg_high["lineage_concordance"],
                "high_broad_concordance": mg_high["broad_lineage_concordance"],
                "high_lineage_ba": mg_high["lineage_balanced_accuracy"],
            }
        )
    return pd.DataFrame(rows_out)


def evaluate_per_core_concordance(
    df_pred: pd.DataFrame,
    prior_classes: Sequence[str],
    label_col: str = "ensemble_label",
    group_col: str = GROUP_COL,
    gating_col: str = MANUAL_GATING_COL,
    *,
    cell_type_col: Optional[str] = None,
    sample_col: Optional[str] = None,
) -> pd.DataFrame:
    """Summarize prediction confidence breakdown and manual gating concordance per core/sample."""
    if len(df_pred) == 0:
        return pd.DataFrame()

    group_col = _resolve_sample_col(df_pred, group_col=group_col, sample_col=sample_col)
    if cell_type_col is not None and cell_type_col in df_pred.columns:
        gating_col = cell_type_col
    has_conf = "confidence_level" in df_pred.columns
    has_group = group_col in df_pred.columns
    groups = sorted(df_pred[group_col].astype(str).unique()) if has_group else ["Sample_1"]

    rows = []
    for core_name in groups:
        sub = (
            df_pred[df_pred[group_col].astype(str) == core_name]
            if has_group
            else df_pred
        )
        n_cells = int(len(sub))
        if has_conf:
            conf = sub["confidence_level"].astype(str)
            n_high = int((conf == "HIGH").sum())
            n_human_verified = int((conf == "HUMAN_VERIFIED").sum())
            n_low = int((conf == "LOW").sum())
            n_verified_unassigned = int((conf == "VERIFIED_UNASSIGNED").sum())
            sub_high = sub[conf == "HIGH"]
            sub_trusted = sub[conf.isin(["HIGH", "HUMAN_VERIFIED"])]
        else:
            n_high = n_human_verified = n_low = n_verified_unassigned = 0
            sub_high = sub.iloc[0:0]
            sub_trusted = sub.iloc[0:0]

        mg_all, _ = evaluate_against_manual_gating(
            sub, sub[label_col], prior_classes, model_name=core_name, gating_col=gating_col
        )
        mg_high, _ = evaluate_against_manual_gating(
            sub_high,
            sub_high[label_col],
            prior_classes,
            model_name=f"{core_name}_HIGH",
            gating_col=gating_col,
        )
        rows.append(
            {
                group_col: core_name,
                "n_cells": n_cells,
                "n_high": n_high,
                "n_human_verified": n_human_verified,
                "n_low": n_low,
                "n_verified_unassigned": n_verified_unassigned,
                "pct_high": (100.0 * n_high / n_cells) if n_cells > 0 else float("nan"),
                "n_trusted": int(len(sub_trusted)),
                "n_gated_eval": mg_all["n_gated_eval"],
                "exact_concordance": mg_all["exact_concordance"],
                "lineage_concordance": mg_all["lineage_concordance"],
                "broad_lineage_concordance": mg_all["broad_lineage_concordance"],
                "lineage_balanced_accuracy": mg_all["lineage_balanced_accuracy"],
                "high_n_gated": mg_high["n_gated_eval"],
                "high_exact_concordance": mg_high["exact_concordance"],
                "high_lineage_concordance": mg_high["lineage_concordance"],
                "high_broad_concordance": mg_high["broad_lineage_concordance"],
                "high_lineage_ba": mg_high["lineage_balanced_accuracy"],
            }
        )
    return pd.DataFrame(rows)


def compute_pairwise_model_agreement(
    df_pred: pd.DataFrame,
    model_names: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Compute pairwise exact label agreement matrix across ensemble base models."""
    if model_names is None:
        models = [m for m in MODEL_NAMES if f"pred_{m}" in df_pred.columns]
    else:
        models = [str(m) for m in model_names if f"pred_{m}" in df_pred.columns]

    if not models or len(df_pred) == 0:
        return pd.DataFrame(index=models, columns=models, dtype=float)

    mat = np.zeros((len(models), len(models)), dtype=float)
    preds = [df_pred[f"pred_{m}"].astype(str).to_numpy() for m in models]
    for i in range(len(models)):
        mat[i, i] = 1.0
        for j in range(i + 1, len(models)):
            agree = float(np.mean(preds[i] == preds[j]))
            mat[i, j] = agree
            mat[j, i] = agree

    return pd.DataFrame(mat, index=models, columns=models, dtype=float)


__all__ = [
    "compute_all_metrics",
    "compute_calibration_diagnostics",
    "compute_pairwise_model_agreement",
    "evaluate_against_manual_gating",
    "evaluate_certainty_tiers",
    "evaluate_per_core_concordance",
]
