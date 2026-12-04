"""Stage 3: Diversity-Weighted Ensemble Inference, Conflict Gate & Triage.

- Performs diversity-weighted linear opinion pooling with zero-vote guard and 6-bit triage flags.
- Applies prior conflict gating, sub-threshold gates, graduation decay, and expert review locks.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from .adata_io import update_adata_stage3
from .config import (
    AL_DIM_CLASS_DECAY_N0,
    AL_PAIR_DECAY_N0,
    ARCSINH_COFACTOR,
    CONFLICT_VIOLATION_THRESHOLD,
    ENSEMBLE_AGREEMENT_THRESHOLD,
    MIN_PREDICTION_PROBABILITY,
    MIN_SIMILARITY_MARGIN,
    MIN_TOP2_PROB_MARGIN,
    NON_CELLTYPE_LABELS,
    PAN_NEGATIVE_RATIO_THRESHOLD,
    SUBTHRESH_ALL_PROB_FLOOR,
    SUBTHRESH_CONFLICT_MAX,
    SUBTHRESH_TERM_PROB_FLOOR,
    HITLEnsembleConfig,
)
from .evaluation import (
    compute_pairwise_model_agreement,
    evaluate_against_manual_gating,
    evaluate_certainty_tiers,
    evaluate_per_core_concordance,
)
from .stage1_seeds import (
    apply_prior_calibrator,
    compute_prior_similarity_scores,
    is_derived_prior_feature,
)
from .stage2_models import Stage2Result, _as_1d_int, ensure_derived_features


def _normalize_al_pair_counts(raw_pair_counts: Optional[Mapping[Any, Any]]) -> Dict[frozenset, float]:
    """Normalize Active Learning pair keys (including ``'A || B'`` JSON strings) to frozensets."""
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


@dataclass
class Stage3Result:
    """Container for Stage 3 ensemble predictions, triage summary, and evaluations."""

    df_pred: pd.DataFrame
    class_names: List[str]
    feature_names: List[str]
    ensemble_weights: Dict[str, float]
    ensemble_probs: np.ndarray
    triage_summary: pd.DataFrame
    pairwise_agreement: pd.DataFrame
    tier_summary: Optional[pd.DataFrame] = None
    per_core_summary: Optional[pd.DataFrame] = None
    manual_gating_summary: Optional[pd.DataFrame] = None
    triage_category_summary: pd.DataFrame = field(default_factory=pd.DataFrame)


def map_triage_reason_to_category(
    reason_or_flags: Any,
    confidence_tier: str = "LOW",
) -> str:
    """Map triage reason/flags and confidence tier to a human-readable category."""
    tier = str(confidence_tier or "LOW").strip().upper()
    if tier == "HIGH":
        return "High-Confidence Consensus"
    if tier == "HUMAN_VERIFIED":
        return "Human Verified"
    if tier == "VERIFIED_UNASSIGNED":
        return "Verified Unassigned"

    if isinstance(reason_or_flags, (list, tuple, set)):
        s = ";".join(str(x) for x in reason_or_flags).lower()
    elif reason_or_flags is None or (
        isinstance(reason_or_flags, float) and np.isnan(reason_or_flags)
    ):
        s = ""
    else:
        s = str(reason_or_flags).strip().lower()

    if "pan_negative_or_artefact" in s:
        return "Pan-Negative Unstained"
    if "lineage_conflict_coexpression" in s:
        return "Co-Expression Conflict"
    if "model_disagreement" in s or "low_probability" in s:
        return "Ensemble Disagreement"
    if "subthreshold_weak_support" in s or "ambiguous_boundary_tie" in s:
        return "Borderline / Subtype Tie"
    return "Borderline / Subtype Tie"


def _build_prior_cal_dict(
    cal_thresh_df: pd.DataFrame,
    p_markers: Sequence[str],
    cofactor: float = ARCSINH_COFACTOR,
) -> Dict[str, Any]:
    """Build calibrator dictionary from a calibration thresholds DataFrame."""
    cal_idx_df = cal_thresh_df.set_index("marker")
    markers = list(p_markers)
    return {
        "markers": markers,
        "cofactor": float(cofactor),
        "tau_z": cal_idx_df.loc[markers, "final_pos_threshold_z"].to_dict(),
        "excl_z": cal_idx_df.loc[markers, "soft_excl_anchor_z"].to_dict(),
        "scale_z": cal_idx_df.loc[markers, "scale_z"].to_dict(),
        "calibration_df": cal_thresh_df,
    }


def _compute_terminal_markers(prior: pd.DataFrame) -> Dict[Any, List[str]]:
    """Auto-detect terminal markers per phenotype by removing strict ancestor markers."""
    markers = list(prior.columns)
    pos_sets = {m: set(prior.index[prior[m] == 1]) for m in markers}
    term_map: Dict[Any, List[str]] = {}
    for ct in prior.index:
        pos_m = [m for m in markers if prior.loc[ct, m] == 1]
        term_m = [
            m
            for m in pos_m
            if not any(pos_sets[other] < pos_sets[m] for other in pos_m if other != m)
        ]
        term_map[ct] = term_m if term_m else pos_m
    return term_map


def predict_ensemble_with_triage(
    df: pd.DataFrame,
    models: Mapping[str, Any],
    label_encoders: Mapping[str, Any],
    feature_names_map: Mapping[str, Sequence[str]],
    cal_thresh_df: Optional[pd.DataFrame] = None,
    prior: Optional[pd.DataFrame] = None,
    model_qualities: Optional[Mapping[str, float]] = None,
    agreement_thresh: float = ENSEMBLE_AGREEMENT_THRESHOLD,
    min_prob: float = MIN_PREDICTION_PROBABILITY,
    min_prob_margin: float = MIN_TOP2_PROB_MARGIN,
    min_prior_margin: float = MIN_SIMILARITY_MARGIN,
    pan_neg_ratio: float = PAN_NEGATIVE_RATIO_THRESHOLD,
    conflict_thresh: float = CONFLICT_VIOLATION_THRESHOLD,
    verified_unassigned_ids: Optional[Set[int]] = None,
    al_support: Optional[Mapping[str, Any]] = None,
    *,
    cofactor: float = ARCSINH_COFACTOR,
    subthresh_term_floor: float = SUBTHRESH_TERM_PROB_FLOOR,
    subthresh_all_floor: float = SUBTHRESH_ALL_PROB_FLOOR,
    subthresh_conflict_max: float = SUBTHRESH_CONFLICT_MAX,
    al_pair_decay_n0: float = AL_PAIR_DECAY_N0,
    al_dim_class_decay_n0: float = AL_DIM_CLASS_DECAY_N0,
    unanimous_prior_tie_relief: bool = False,
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """Vectorized ensemble prediction with diversity-weighted opinion pooling and 6-bit triage."""
    if not models:
        raise ValueError("models mapping must contain at least one model.")

    model_names = list(models.keys())
    ref_classes = [str(c) for c in label_encoders[model_names[0]].classes_]
    ref_feats = list(feature_names_map[model_names[0]])
    for name in model_names[1:]:
        cls_other = [str(c) for c in label_encoders[name].classes_]
        if cls_other != ref_classes:
            raise ValueError(
                f"Label encoder mismatch for '{name}': expected {ref_classes}, got {cls_other}"
            )
        feats_other = list(feature_names_map[name])
        if feats_other != ref_feats:
            raise ValueError(
                f"Feature list mismatch for '{name}': expected {ref_feats}, got {feats_other}"
            )

    out = df.copy()
    n_cells, n_classes, n_models = len(out), len(ref_classes), len(model_names)

    if n_cells == 0:
        for name in model_names:
            out[f"pred_{name}"] = pd.Series(dtype=object)
        for col in (
            "ensemble_label",
            "candidate_label",
            "confidence_level",
            "triage_reason",
            "triage_flags",
            "triage_category",
            "conflict_markers",
            "conflict_details",
            "top2_candidates",
        ):
            out[col] = pd.Series(dtype=object)
        for col in (
            "ensemble_agreement",
            "ensemble_confidence",
            "top2_prob_margin",
            "prior_sim_margin",
            "ensemble_entropy",
            "max_marker_threshold_ratio",
            "max_conflict_score",
        ):
            out[col] = pd.Series(dtype=float)
        eq_w = 1.0 / n_models
        out.attrs["ensemble_weights"] = {m: float(eq_w) for m in model_names}
        out.attrs["ensemble_probs"] = np.empty((0, n_classes), dtype=np.float32)
        out.attrs["ensemble_classes"] = ref_classes
        return out, ref_classes, ref_feats

    if any(is_derived_prior_feature(f) or str(f).startswith("raw::") for f in ref_feats):
        out = ensure_derived_features(
            out,
            ref_feats,
            prior=prior,
            cal_thresh_df=cal_thresh_df,
            cofactor=cofactor,
        )
    X_all = out[ref_feats]
    vote_counts = np.zeros((n_cells, n_classes), dtype=int)
    probs_stack: List[np.ndarray] = []
    preds_list: List[np.ndarray] = []

    for name in model_names:
        probs = np.asarray(models[name].predict_proba(X_all), dtype=float)
        preds = _as_1d_int(models[name].predict(X_all))
        out[f"pred_{name}"] = [ref_classes[p] for p in preds]
        probs_stack.append(probs)
        preds_list.append(preds)
        np.add.at(vote_counts, (np.arange(n_cells), preds), 1)

    qual = np.array(
        [
            float(model_qualities.get(m, 1.0)) if model_qualities else 1.0
            for m in model_names
        ],
        dtype=float,
    )
    qual = np.where(np.isfinite(qual) & (qual > 0.0), qual, 1.0)
    weights = qual / np.maximum(qual.sum(), 1e-12)

    mean_probs = sum(weights[i] * probs_stack[i] for i in range(n_models))
    mean_probs = mean_probs / np.maximum(mean_probs.sum(axis=1, keepdims=True), 1e-12)

    rows_idx = np.arange(n_cells)
    top_idx = np.argmax(mean_probs, axis=1)
    zero_vote = np.where(vote_counts[rows_idx, top_idx] == 0)[0]
    if len(zero_vote) > 0:
        masked_probs = np.where(vote_counts[zero_vote] > 0, mean_probs[zero_vote], -1.0)
        top_idx[zero_vote] = np.argmax(masked_probs, axis=1)

    agreement = vote_counts[rows_idx, top_idx] / n_models
    consensus_prob = mean_probs[rows_idx, top_idx]

    clipped = np.clip(mean_probs, 1e-12, 1.0)
    denom_ent = max(float(np.log(max(n_classes, 2))), 1e-12)
    norm_entropy = -np.sum(clipped * np.log(clipped), axis=1) / denom_ent

    if n_classes >= 2:
        order2 = np.argsort(mean_probs, axis=1)[:, ::-1][:, :2]
        top2_prob_margin = mean_probs[rows_idx, order2[:, 0]] - mean_probs[rows_idx, order2[:, 1]]
        top2_candidates = [
            f"{ref_classes[i1]} ({mean_probs[r, i1] * 100:.1f}%), "
            f"{ref_classes[i2]} ({mean_probs[r, i2] * 100:.1f}%)"
            for r, (i1, i2) in enumerate(order2)
        ]
    else:
        top2_prob_margin = np.ones(n_cells, dtype=float)
        top2_candidates = [
            f"{ref_classes[0]} ({mean_probs[r, 0] * 100:.1f}%)" for r in range(n_cells)
        ]

    cal_markers: List[str] = []
    if cal_thresh_df is not None and not cal_thresh_df.empty:
        cal_idx_df = cal_thresh_df.set_index("marker")
        cal_markers = [str(m) for m in cal_thresh_df["marker"] if str(m) in out.columns]
    if cal_thresh_df is not None and len(cal_markers) > 0:
        tau_vec = cal_idx_df.loc[cal_markers, "final_pos_threshold_z"].to_numpy(dtype=float)
        excl_vec = cal_idx_df.loc[cal_markers, "soft_excl_anchor_z"].to_numpy(dtype=float)
        scale_vec = cal_idx_df.loc[cal_markers, "scale_z"].to_numpy(dtype=float)
        Z_mat = np.arcsinh(out[cal_markers].clip(lower=0.0).to_numpy(dtype=float) / cofactor)
        max_marker_ratio = np.max(Z_mat / np.maximum(tau_vec, 1e-6), axis=1)
        is_pan_neg = max_marker_ratio < pan_neg_ratio
    else:
        max_marker_ratio = np.ones(n_cells, dtype=float)
        is_pan_neg = np.zeros(n_cells, dtype=bool)
        Z_mat = np.empty((n_cells, 0), dtype=float)
        excl_vec = np.empty(0, dtype=float)
        scale_vec = np.empty(0, dtype=float)

    # Prior-guided co-expression conflict gate
    max_conflict_score = np.zeros(n_cells, dtype=float)
    conflict_markers = np.full(n_cells, "", dtype=object)
    conflict_details = np.full(n_cells, "", dtype=object)
    if cal_thresh_df is not None and prior is not None and len(cal_markers) > 0:
        viol_mat = (Z_mat - excl_vec[None, :]) / np.maximum(scale_vec[None, :], 1e-6)
        m_to_col = {m: j for j, m in enumerate(cal_markers)}
        for c_idx, ct in enumerate(ref_classes):
            if ct not in prior.index:
                continue
            neg_cols = [
                m_to_col[m] for m in cal_markers if m in prior.columns and prior.loc[ct, m] == 0
            ]
            rows = np.where(top_idx == c_idx)[0]
            if len(rows) == 0 or not neg_cols:
                continue
            sub_viol = viol_mat[np.ix_(rows, neg_cols)]
            row_max = sub_viol.max(axis=1)
            max_conflict_score[rows] = row_max
            bad_rows = rows[row_max > conflict_thresh]
            for r in bad_rows:
                hits = sorted(
                    [
                        (cal_markers[col], float(viol_mat[r, col]))
                        for col in neg_cols
                        if viol_mat[r, col] > conflict_thresh
                    ],
                    key=lambda x: -x[1],
                )
                conflict_markers[r] = ", ".join(mk for mk, _ in hits)
                conflict_details[r] = ", ".join(f"{mk} (+{val:.2f})" for mk, val in hits)

    al_pair_counts = _normalize_al_pair_counts(
        al_support.get("pair_counts", {}) if al_support else None
    )
    al_dim_counts = al_support.get("dim_class_counts", {}) if al_support else {}
    ver_human_map = {
        int(k): str(v)
        for k, v in (al_support.get("verified_human_map", {}) if al_support else {}).items()
    }
    ver_unass_from_al = al_support.get("verified_unassigned_ids", set()) if al_support else set()
    ext_unass = {int(x) for x in verified_unassigned_ids} if verified_unassigned_ids else set()
    verified_set = ext_unass | {int(x) for x in ver_unass_from_al}
    cell_ids = out["cell_id"].to_numpy() if "cell_id" in out.columns else out.index.to_numpy()

    top_labels = np.array([ref_classes[i] for i in top_idx], dtype=object)
    ensemble_label = top_labels.copy()
    confidence_level = np.full(n_cells, "HIGH", dtype=object)
    triage_reason = np.full(n_cells, "high_confidence_consensus", dtype=object)

    p_markers = [str(m) for m in prior.columns] if prior is not None else []
    cal_marker_set = (
        set(cal_thresh_df["marker"].astype(str)) if cal_thresh_df is not None else set()
    )
    prior_list = [str(x) for x in prior.index] if prior is not None else []
    in_prior = np.isin(top_labels, prior_list) if prior_list else np.zeros(n_cells, dtype=bool)
    subthresh_mask = np.zeros(n_cells, dtype=bool)

    if (
        cal_thresh_df is not None
        and prior is not None
        and len(prior.index) >= 2
        and len(p_markers) >= 1
        and all(m in out.columns for m in p_markers)
        and all(m in cal_marker_set for m in p_markers)
    ):
        cal_dict = _build_prior_cal_dict(cal_thresh_df, p_markers, cofactor=cofactor)
        cal_res = apply_prior_calibrator(out, cal_dict)
        p_scores_df, p_valid_df = compute_prior_similarity_scores(
            cal_res, prior, conflict_thresh=conflict_thresh
        )
        p_vals = p_scores_df.to_numpy(dtype=float)
        p_part = np.partition(p_vals, -2, axis=1)
        prior_sim_margin = p_part[:, -1] - p_part[:, -2]
        best_p_idx = np.argmax(p_vals, axis=1)
        best_p_valid = p_valid_df.to_numpy()[rows_idx, best_p_idx]

        if al_pair_counts:
            p_order2 = np.argsort(p_vals, axis=1)[:, ::-1][:, :2]
            p_cols = list(p_scores_df.columns)
            n_pair = np.array(
                [
                    al_pair_counts.get(frozenset({p_cols[i1], p_cols[i2]}), 0.0)
                    for i1, i2 in p_order2
                ],
                dtype=float,
            )
            eff_prior_margin = min_prior_margin * np.exp(-n_pair / al_pair_decay_n0)
        else:
            eff_prior_margin = min_prior_margin
        prior_tie = best_p_valid & (prior_sim_margin < eff_prior_margin) & in_prior

        # Coupled Sub-Threshold Gate
        term_map = _compute_terminal_markers(prior)
        pos_ok_pred = np.ones(n_cells, dtype=bool)
        term_prob_min = np.ones(n_cells, dtype=float)
        all_prob_min = np.ones(n_cells, dtype=float)
        wildcard_tie = np.zeros(n_cells, dtype=bool)
        borderline_single = np.zeros(n_cells, dtype=bool)
        Z_prior = cal_res["Z"]
        prob_prior = cal_res["prob_pos"]
        tau_prior = cal_res["tau_z"]
        scale_prior = cal_res["scale_z"]
        cal_idx_df = cal_thresh_df.set_index("marker")
        has_pct_col = "pct_positive" in cal_idx_df.columns

        if al_dim_counts:
            dim_cnt_arr = np.array(
                [al_dim_counts.get(str(lbl), 0) for lbl in top_labels], dtype=float
            )
            decay_c = np.exp(-dim_cnt_arr / al_dim_class_decay_n0)
        else:
            decay_c = np.ones(n_cells, dtype=float)

        for ct in prior.index:
            rows = np.where(top_labels == ct)[0]
            if len(rows) == 0:
                continue
            pos_m = [m for m in p_markers if prior.loc[ct, m] == 1]
            term_m = [m for m in term_map[ct] if m in p_markers]
            if pos_m:
                pos_ok_pred[rows] = (
                    Z_prior.iloc[rows][pos_m].to_numpy()
                    >= np.array([tau_prior[m] for m in pos_m])[None, :]
                ).all(axis=1)
                all_prob_min[rows] = prob_prior.iloc[rows][pos_m].min(axis=1).to_numpy()
            if term_m:
                term_prob_min[rows] = prob_prior.iloc[rows][term_m].min(axis=1).to_numpy()

            nan_m = [m for m in p_markers if pd.isna(prior.loc[ct, m])]
            has_sib_wc = False
            if pos_m and nan_m:
                z_pos_max = np.max(
                    np.column_stack(
                        [
                            (
                                Z_prior.iloc[rows][pm].to_numpy(dtype=float)
                                - tau_prior[pm]
                            )
                            / max(float(scale_prior[pm]), 1e-6)
                            for pm in pos_m
                        ]
                    ),
                    axis=1,
                )
                for other_ct in prior.index:
                    if other_ct == ct:
                        continue
                    if not any(prior.loc[other_ct, pm] == 0 for pm in pos_m):
                        continue
                    other_pos_in_nan = [m for m in nan_m if prior.loc[other_ct, m] == 1]
                    if not other_pos_in_nan:
                        continue
                    has_sib_wc = True
                    n_p = float(al_pair_counts.get(frozenset({str(ct), str(other_ct)}), 0.0))
                    if n_p < 40.0:
                        coexp = np.all(
                            np.column_stack(
                                [
                                    Z_prior.iloc[rows][wm].to_numpy(dtype=float) >= tau_prior[wm]
                                    for wm in other_pos_in_nan
                                ]
                            ),
                            axis=1,
                        )
                        wildcard_tie[rows] |= coexp & (
                            z_pos_max < 2.2 * np.exp(-n_p / max(al_pair_decay_n0, 1e-6))
                        )

            if has_pct_col and len(pos_m) == 1:
                pm = pos_m[0]
                pct_pm = (
                    float(cal_idx_df.loc[pm, "pct_positive"])
                    if pm in cal_idx_df.index
                    else 0.0
                )
                base_band = 0.20 if (pct_pm >= 16.0 and not has_sib_wc) else 0.80
                z_pm = Z_prior.iloc[rows][pm].to_numpy(dtype=float)
                borderline_single[rows] |= pos_ok_pred[rows] & (
                    z_pm < tau_prior[pm] + base_band * decay_c[rows] * float(scale_prior[pm])
                )

        eff_term = subthresh_term_floor * decay_c
        eff_all = subthresh_all_floor * decay_c
        sub_conf_hi = max(float(conflict_thresh), float(subthresh_conflict_max))
        eff_sub_conf = sub_conf_hi - (sub_conf_hi - subthresh_conflict_max) * decay_c

        subthresh_mask = (
            (~pos_ok_pred)
            & in_prior
            & (
                (term_prob_min < eff_term)
                | (all_prob_min < eff_all)
                | (max_conflict_score > eff_sub_conf)
            )
        )
        if unanimous_prior_tie_relief:
            relief_mask = (
                (agreement >= 0.999)
                & (consensus_prob >= 0.75)
                & (top2_prob_margin >= 0.35)
                & pos_ok_pred
                & (max_conflict_score <= conflict_thresh)
            )
            prior_tie = prior_tie & (~relief_mask)
    else:
        prior_sim_margin = np.ones(n_cells, dtype=float)
        prior_tie = np.zeros(n_cells, dtype=bool)
        wildcard_tie = np.zeros(n_cells, dtype=bool)
        borderline_single = np.zeros(n_cells, dtype=bool)

    pan_mask = is_pan_neg & (top_labels != "Unassigned")
    conflict_mask = (max_conflict_score > conflict_thresh) & (top_labels != "Unassigned")
    subthresh_mask = (subthresh_mask | borderline_single) & (top_labels != "Unassigned")
    low_agree = agreement < agreement_thresh
    narrow_margin = ((top2_prob_margin < min_prob_margin) | prior_tie | wildcard_tie) & (
        top_labels != "Unassigned"
    )
    low_prob = consensus_prob < min_prob

    flag_specs = [
        ("pan_negative_or_artefact", pan_mask),
        ("lineage_conflict_coexpression", conflict_mask),
        ("subthreshold_weak_support", subthresh_mask),
        ("model_disagreement", low_agree),
        ("ambiguous_boundary_tie", narrow_margin),
        ("low_probability", low_prob),
    ]
    flag_codes = np.zeros(n_cells, dtype=int)
    for bit, (_, m_arr) in enumerate(flag_specs):
        flag_codes += m_arr.astype(int) << bit
    flag_lut = np.array(
        [
            ";".join(name for b, (name, _) in enumerate(flag_specs) if (bits >> b) & 1) or "none"
            for bits in range(1 << len(flag_specs))
        ],
        dtype=object,
    )
    triage_flags = flag_lut[flag_codes]

    confidence_level[flag_codes > 0] = "LOW"
    triage_reason[low_prob] = "low_probability"
    triage_reason[narrow_margin] = "ambiguous_boundary_tie"
    triage_reason[low_agree] = "model_disagreement"
    triage_reason[subthresh_mask] = "subthreshold_weak_support"
    triage_reason[conflict_mask] = "lineage_conflict_coexpression"
    triage_reason[pan_mask] = "pan_negative_or_artefact"

    ensemble_label[pan_mask | low_prob] = "Unassigned"

    if ver_human_map:
        cid_ints = np.asarray(cell_ids, dtype=np.int64)
        ver_h_mask = np.isin(cid_ints, list(ver_human_map.keys()))
        if ver_h_mask.any():
            ensemble_label[ver_h_mask] = [ver_human_map[int(c)] for c in cid_ints[ver_h_mask]]
            confidence_level[ver_h_mask] = "HUMAN_VERIFIED"
            triage_reason[ver_h_mask] = "human_verified_phenotype"
            triage_flags[ver_h_mask] = "none"

    if verified_set:
        cid_ints = np.asarray(cell_ids, dtype=np.int64)
        ver_mask = np.isin(cid_ints, list(verified_set))
        ensemble_label[ver_mask] = "Unassigned"
        confidence_level[ver_mask] = "VERIFIED_UNASSIGNED"
        triage_reason[ver_mask] = "human_verified_unassigned"
        triage_flags[ver_mask] = "none"

    triage_category = np.array(
        [
            map_triage_reason_to_category(r, c)
            for r, c in zip(triage_reason, confidence_level)
        ],
        dtype=object,
    )

    bio_indices = [
        idx for idx, cname in enumerate(ref_classes) if str(cname) not in NON_CELLTYPE_LABELS
    ]
    if bio_indices:
        bio_probs = mean_probs[:, bio_indices]
        bio_votes = vote_counts[:, bio_indices]
        bio_top_rel = np.argmax(bio_probs, axis=1)
        bio_zero = np.where(bio_votes[rows_idx, bio_top_rel] == 0)[0]
        if len(bio_zero) > 0:
            has_bio_vote = np.any(bio_votes[bio_zero] > 0, axis=1)
            for pos_z, ok_v in zip(bio_zero, has_bio_vote):
                if ok_v:
                    masked_b = np.where(bio_votes[pos_z] > 0, bio_probs[pos_z], -1.0)
                    bio_top_rel[pos_z] = int(np.argmax(masked_b))
        bio_top_labels = np.array(
            [ref_classes[bio_indices[j]] for j in bio_top_rel], dtype=object
        )
        non_bio_top = np.isin(top_labels, list(NON_CELLTYPE_LABELS))
        candidate_label = np.where(non_bio_top, bio_top_labels, top_labels)
    else:
        candidate_label = top_labels

    out["ensemble_label"] = ensemble_label
    out["candidate_label"] = candidate_label
    out["ensemble_agreement"] = agreement
    out["ensemble_confidence"] = consensus_prob
    out["top2_prob_margin"] = top2_prob_margin
    out["prior_sim_margin"] = prior_sim_margin
    out["ensemble_entropy"] = norm_entropy
    out["max_marker_threshold_ratio"] = max_marker_ratio
    out["max_conflict_score"] = max_conflict_score
    out["conflict_markers"] = conflict_markers
    out["conflict_details"] = conflict_details
    out["confidence_level"] = confidence_level
    out["triage_reason"] = triage_reason
    out["triage_flags"] = triage_flags
    out["triage_category"] = triage_category
    out["top2_candidates"] = top2_candidates
    out.attrs["ensemble_weights"] = dict(zip(model_names, [float(x) for x in weights]))
    out.attrs["ensemble_probs"] = mean_probs.astype(np.float32)
    out.attrs["ensemble_classes"] = ref_classes
    return out, ref_classes, ref_feats


def run_stage3_ensemble(
    df: pd.DataFrame,
    stage2_res: Stage2Result,
    *,
    cal_thresh_df: Optional[pd.DataFrame] = None,
    prior: Optional[pd.DataFrame] = None,
    scores_df: Optional[pd.DataFrame] = None,
    model_names: Optional[Sequence[str]] = None,
    config: Optional[HITLEnsembleConfig] = None,
    al_support: Optional[Mapping[str, Any]] = None,
    verified_unassigned_ids: Optional[Set[int]] = None,
    adata: Optional[Any] = None,
    compute_evaluations: bool = True,
) -> Stage3Result:
    """Execute Stage 3 multi-model ensemble prediction, triage, and optional evaluations."""
    cfg = config or HITLEnsembleConfig()
    selected = list(model_names or stage2_res.models.keys())
    selected = [m for m in selected if m in stage2_res.models]
    if not selected:
        raise ValueError("No valid models selected from Stage2Result for Stage 3 ensemble.")

    models_sub = {m: stage2_res.models[m] for m in selected}
    le_sub = {m: stage2_res.label_encoders[m] for m in selected}
    feats_sub = {m: stage2_res.feature_names_map[m] for m in selected}
    qual_sub = {m: stage2_res.model_qualities.get(m, 1.0) for m in selected}

    eff_cal_thresh = cal_thresh_df if cal_thresh_df is not None else stage2_res.cal_thresh_df
    eff_prior = prior if prior is not None else stage2_res.prior

    df_pred, class_names, feature_names = predict_ensemble_with_triage(
        df,
        models_sub,
        le_sub,
        feats_sub,
        cal_thresh_df=eff_cal_thresh,
        prior=eff_prior,
        model_qualities=qual_sub,
        agreement_thresh=cfg.ensemble_agreement_threshold,
        min_prob=cfg.min_prediction_probability,
        min_prob_margin=cfg.min_top2_prob_margin,
        min_prior_margin=cfg.min_similarity_margin,
        pan_neg_ratio=cfg.pan_negative_ratio_threshold,
        conflict_thresh=cfg.conflict_violation_threshold,
        verified_unassigned_ids=verified_unassigned_ids,
        al_support=al_support,
        cofactor=cfg.arcsinh_cofactor,
        subthresh_term_floor=cfg.subthresh_term_prob_floor,
        subthresh_all_floor=cfg.subthresh_all_prob_floor,
        subthresh_conflict_max=cfg.subthresh_conflict_max,
        al_pair_decay_n0=cfg.al_pair_decay_n0,
        al_dim_class_decay_n0=cfg.al_dim_class_decay_n0,
        unanimous_prior_tie_relief=bool(getattr(cfg, "unanimous_prior_tie_relief", True)),
    )

    ensemble_weights = dict(df_pred.attrs["ensemble_weights"])
    ensemble_probs = np.asarray(df_pred.attrs["ensemble_probs"], dtype=np.float32)

    if len(df_pred) > 0:
        triage_summary = (
            df_pred.groupby(["confidence_level", "triage_reason"])
            .size()
            .reset_index(name="Count")
        )
        triage_summary["Percentage (%)"] = (
            100.0 * triage_summary["Count"] / len(df_pred)
        ).round(2)
        triage_category_summary = (
            df_pred.assign(confidence_tier=df_pred["confidence_level"].astype(str))
            .groupby(["triage_category", "confidence_tier"], sort=False)
            .size()
            .reset_index(name="n_cells")
        )
        triage_category_summary["pct_cells"] = (
            100.0 * triage_category_summary["n_cells"] / len(df_pred)
        ).round(2)
        triage_category_summary = triage_category_summary.sort_values(
            "n_cells", ascending=False
        ).reset_index(drop=True)
    else:
        triage_summary = pd.DataFrame(
            columns=["confidence_level", "triage_reason", "Count", "Percentage (%)"]
        )
        triage_category_summary = pd.DataFrame(
            columns=["triage_category", "confidence_tier", "n_cells", "pct_cells"]
        )

    pairwise_agreement = compute_pairwise_model_agreement(df_pred, model_names=selected)

    tier_summary = None
    per_core_summary = None
    manual_gating_summary = None
    if compute_evaluations and len(df_pred) > 0:
        prior_classes = list(eff_prior.index) if eff_prior is not None else list(class_names)
        if scores_df is not None and eff_cal_thresh is not None and eff_prior is not None:
            eff_prior_classes = [str(c) for c in eff_prior.index]
            score_cols = set(map(str, scores_df.columns))
            sim_df: Optional[pd.DataFrame] = None
            if eff_prior_classes and set(eff_prior_classes).issubset(score_cols):
                sim_df = scores_df.copy()
                if "cell_id" not in sim_df.columns and "cell_id" in df.columns:
                    sim_df["cell_id"] = df["cell_id"].to_numpy()
            else:
                p_markers = [str(m) for m in eff_prior.columns]
                cal_marker_set = (
                    set(eff_cal_thresh["marker"].astype(str))
                    if "marker" in eff_cal_thresh.columns
                    else set()
                )
                if (
                    len(eff_prior.index) >= 1
                    and len(p_markers) >= 1
                    and all(m in df.columns for m in p_markers)
                    and all(m in cal_marker_set for m in p_markers)
                ):
                    cal_dict = _build_prior_cal_dict(
                        eff_cal_thresh, p_markers, cofactor=cfg.arcsinh_cofactor
                    )
                    cal_res = apply_prior_calibrator(df, cal_dict)
                    p_scores_df, _ = compute_prior_similarity_scores(
                        cal_res,
                        eff_prior,
                        conflict_thresh=cfg.conflict_violation_threshold,
                    )
                    sim_df = p_scores_df.copy()
                    if "cell_id" not in sim_df.columns and "cell_id" in df.columns:
                        sim_df["cell_id"] = df["cell_id"].to_numpy()

            if sim_df is not None:
                tier_summary = evaluate_certainty_tiers(
                    df_pred,
                    df,
                    sim_df,
                    eff_cal_thresh,
                    eff_prior,
                    cofactor=cfg.arcsinh_cofactor,
                    conflict_thresh=cfg.conflict_violation_threshold,
                    min_sim_margin=cfg.min_similarity_margin,
                )

        per_core_summary = evaluate_per_core_concordance(df_pred, prior_classes)

        mg_rows = []
        for col_name in [f"pred_{m}" for m in selected] + ["ensemble_label", "candidate_label"]:
            s, _ = evaluate_against_manual_gating(
                df_pred, df_pred[col_name], prior_classes, model_name=col_name
            )
            mg_rows.append(s)
        hc_sub = df_pred[df_pred["confidence_level"] == "HIGH"]
        s_hc, _ = evaluate_against_manual_gating(
            hc_sub, hc_sub["ensemble_label"], prior_classes, model_name="ensemble_HIGH_only"
        )
        mg_rows.append(s_hc)
        manual_gating_summary = pd.DataFrame(mg_rows)

    if adata is not None:
        update_adata_stage3(adata, df_pred, ensemble_weights, class_names)

    return Stage3Result(
        df_pred=df_pred,
        class_names=class_names,
        feature_names=feature_names,
        ensemble_weights=ensemble_weights,
        ensemble_probs=ensemble_probs,
        triage_summary=triage_summary,
        pairwise_agreement=pairwise_agreement,
        tier_summary=tier_summary,
        per_core_summary=per_core_summary,
        manual_gating_summary=manual_gating_summary,
        triage_category_summary=triage_category_summary,
    )


__all__ = [
    "Stage3Result",
    "map_triage_reason_to_category",
    "predict_ensemble_with_triage",
    "run_stage3_ensemble",
]
