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
    MAX_EPISTEMIC_JSD,
    MIN_PREDICTION_PROBABILITY,
    MIN_SIMILARITY_MARGIN,
    MIN_TOP2_PROB_MARGIN,
    NON_CELLTYPE_LABELS,
    PAN_NEGATIVE_RATIO_THRESHOLD,
    SUBTHRESH_ALL_PROB_FLOOR,
    SUBTHRESH_CONFLICT_MAX,
    SUBTHRESH_TERM_PROB_FLOOR,
    UNREVIEWED_LOW_POLICIES,
    HITLEnsembleConfig,
    extract_cal_cofactor,
    extract_cal_is_arcsinh,
    normalize_al_pair_counts,
)
from .evaluation import (
    compute_pairwise_model_agreement,
    evaluate_against_manual_gating,
    evaluate_certainty_tiers,
    evaluate_per_core_concordance,
)
from .stage1_seeds import (
    _infer_prior_hierarchy,
    _is_already_arcsinh,
    _resolve_cofactor,
    apply_prior_calibrator,
    compute_prior_similarity_scores,
    is_derived_prior_feature,
)
from .stage2_models import Stage2Result, _as_1d_int, ensure_derived_features

_normalize_al_pair_counts = normalize_al_pair_counts
_extract_cal_is_arcsinh = extract_cal_is_arcsinh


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

    if "pan_negative_or_artefact" in s or "qc_excluded_artifact" in s:
        return "Pan-Negative Unstained"
    if "lineage_conflict_coexpression" in s:
        return "Co-Expression Conflict"
    if "model_disagreement" in s or "low_probability" in s or "epistemic" in s:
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
    eff_cf = extract_cal_cofactor(cal_thresh_df) or float(cofactor)
    cal_idx_df = cal_thresh_df.set_index("marker")
    markers = list(p_markers)
    cal_dict: Dict[str, Any] = {
        "markers": markers,
        "cofactor": float(eff_cf),
        "tau_z": cal_idx_df.loc[markers, "final_pos_threshold_z"].to_dict(),
        "excl_z": cal_idx_df.loc[markers, "soft_excl_anchor_z"].to_dict(),
        "scale_z": cal_idx_df.loc[markers, "scale_z"].to_dict(),
        "calibration_df": cal_thresh_df,
    }
    if "is_arcsinh" in cal_thresh_df.columns and not cal_thresh_df.empty:
        is_asinh = _extract_cal_is_arcsinh(cal_thresh_df)
        if is_asinh is not None:
            cal_dict["is_arcsinh"] = bool(is_asinh)
    return cal_dict


def _format_top2_candidates_vectorized(
    mean_probs: np.ndarray,
    ref_classes: Sequence[str],
    order2: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Format top-2 candidate label and percentage strings via unique-code lookup."""
    n_cells = len(mean_probs)
    n_classes = len(ref_classes)
    if n_classes >= 2 and order2 is not None:
        rows_idx = np.arange(n_cells)
        i1 = order2[:, 0].astype(np.int64, copy=False)
        i2 = order2[:, 1].astype(np.int64, copy=False)
        b1 = np.clip(np.rint(mean_probs[rows_idx, i1] * 1000.0).astype(np.int64), 0, 1000)
        b2 = np.clip(np.rint(mean_probs[rows_idx, i2] * 1000.0).astype(np.int64), 0, 1000)
        packed = ((i1 * 1001 + b1) * n_classes + i2) * 1001 + b2
        codes, u_packed = pd.factorize(packed, sort=False)
        u_b2 = u_packed % 1001
        rem = u_packed // 1001
        u_i2 = rem % n_classes
        rem //= n_classes
        u_b1 = rem % 1001
        u_i1 = rem // 1001
        lut = np.array(
            [
                f"{ref_classes[c1]} ({p1 / 10.0:.1f}%), {ref_classes[c2]} ({p2 / 10.0:.1f}%)"
                for c1, p1, c2, p2 in zip(
                    u_i1.tolist(), u_b1.tolist(), u_i2.tolist(), u_b2.tolist()
                )
            ],
            dtype=object,
        )
        return lut[codes]

    b0 = np.clip(np.rint(mean_probs[:, 0] * 1000.0).astype(np.int64), 0, 1000)
    codes, u_b0 = pd.factorize(b0, sort=False)
    cls0 = ref_classes[0]
    lut = np.array([f"{cls0} ({p0 / 10.0:.1f}%)" for p0 in u_b0.tolist()], dtype=object)
    return lut[codes]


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


def _verify_and_route(
    cal_res: Mapping[str, Any],
    prior: pd.DataFrame,
    p_markers: Sequence[str],
    p_scores_df: pd.DataFrame,
    mean_probs: np.ndarray,
    ref_classes: Sequence[str],
    top_labels: np.ndarray,
    *,
    auto_assign_pan_negative: bool = True,
    prior_sim_weight: float = 0.15,
    conflict_thresh: float = CONFLICT_VIOLATION_THRESHOLD,
    graduated_subthresh_ok: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Verify canonical positivity of the top class and route failures to the specific admissible set.

    A class ``c`` is admissible when ``Z_m >= tau_m`` for all ``m in M+(c)`` and no forbidden
    ``q in M-(c)`` passes the Stage 1 conflict gate (``Z_q >= max(excl_q + t * scale_q, tau_q)``)
    while backed by a positivity-confirmed competing class having ``q in M+``. Failing top classes
    go to the most specific admissible class (no admissible child) maximizing
    ``consensus + 0.15 * prior_sim``, else ``Unassigned`` when ``auto_assign_pan_negative``
    (preserving Active-Learning graduated dim phenotypes when ``V(x) = {}`` and non-violating).

    Returns ``(routed_label, bio_ok, re_routed_bio)``.
    """
    n_cells = len(top_labels)
    cts = [str(c) for c in prior.index]
    ct_idx = {c: k for k, c in enumerate(cts)}
    marks = list(p_markers)
    Z = cal_res["Z"][marks].to_numpy(dtype=float)
    tau = np.array([float(cal_res["tau_z"][m]) for m in marks], dtype=float)
    excl = np.array([float(cal_res["excl_z"][m]) for m in marks], dtype=float)
    scale = np.array([float(cal_res["scale_z"][m]) for m in marks], dtype=float)
    P = prior[marks].to_numpy(dtype=float)
    above = Z >= tau[None, :]
    strong = Z >= np.maximum(excl + float(conflict_thresh) * scale, tau)[None, :]

    pos_ok = np.zeros((n_cells, len(cts)), dtype=bool)
    exceed_mean = np.zeros((n_cells, len(cts)), dtype=float)
    exceed_min = np.zeros((n_cells, len(cts)), dtype=float)
    z_exceed = (Z - tau[None, :]) / np.maximum(scale[None, :], 1e-6)
    for k in range(len(cts)):
        pm = P[k] == 1
        if pm.any():
            pos_ok[:, k] = above[:, pm].all(axis=1)
            exceed_mean[:, k] = z_exceed[:, pm].mean(axis=1)
            exceed_min[:, k] = z_exceed[:, pm].min(axis=1)
    hierarchy = _infer_prior_hierarchy(prior)
    # To back a conflict against a class c that explicitly forbids an umbrella parent p's markers,
    # an umbrella child k must also satisfy p's positivity (so CD45- CD56+ cannot veto CK+ CD45-).
    parent_confirmed = pos_ok.copy()
    for child, parent_list in hierarchy.items():
        k_c = ct_idx[str(child)]
        for parent in parent_list:
            parent_confirmed[:, k_c] &= pos_ok[:, ct_idx[str(parent)]]
    no_viol = np.ones((n_cells, len(cts)), dtype=bool)
    for k_c in range(len(cts)):
        forbid_c = P[k_c] == 0
        if not forbid_c.any():
            continue
        backed_c = np.zeros_like(strong)
        for k_other in range(len(cts)):
            if k_other == k_c:
                continue
            p_list = hierarchy.get(prior.index[k_other], ())
            forbids_umbrella = any(
                bool(((P[ct_idx[str(p)]] == 1) & forbid_c).any()) for p in p_list
            )
            ok_other = parent_confirmed[:, [k_other]] if forbids_umbrella else pos_ok[:, [k_other]]
            backed_c[:, P[k_other] == 1] |= ok_other
        no_viol[:, k_c] = ~(strong[:, forbid_c] & backed_c[:, forbid_c]).any(axis=1)
    admissible = pos_ok & no_viol

    # 1a. Umbrella compartment dominance: when an umbrella child's implicit umbrella marker is
    # truly absent (< 0.65 * tau) while a mutually-exclusive non-umbrella class is admissible
    # above its lateral spillover anchor, clear the unconfirmed umbrella child.
    above_spill = Z >= np.maximum(excl + 0.30 * scale, tau + 0.45 * scale)[None, :]
    umb_absent = Z < (0.50 * tau)[None, :]
    for child, parent_list in hierarchy.items():
        k_child = ct_idx[str(child)]
        pm_child = P[k_child] == 1
        fm_child = P[k_child] == 0
        if not pm_child.any():
            continue
        for parent in parent_list:
            k_umb = ct_idx[str(parent)]
            pm_umb = P[k_umb] == 1
            fm_umb = P[k_umb] == 0
            umb_only = pm_umb & ~pm_child
            if not umb_only.any():
                continue
            umb_abs_mask = umb_absent[:, umb_only].all(axis=1)
            for k_non in range(len(cts)):
                if k_non == k_child:
                    continue
                pm_non = P[k_non] == 1
                fm_non = P[k_non] == 0
                if (
                    pm_non.any()
                    and bool((umb_only & ~fm_non).sum() == 0)
                    and bool((pm_non & ~(fm_umb & fm_child)).sum() == 0)
                ):
                    strong_non = above_spill[:, pm_non].all(axis=1)
                    admissible[:, k_child] &= ~(
                        admissible[:, k_non]
                        & strong_non
                        & umb_abs_mask
                        & (exceed_mean[:, k_non] >= 0.80 * exceed_mean[:, k_child])
                    )

    # 1b. Asymmetric wildcard & symmetric co-expression dominance among admissible classes.
    base_adm = admissible.copy()
    for k_a in range(len(cts)):
        pm_a = P[k_a] == 1
        fm_a = P[k_a] == 0
        unk_a = np.isnan(P[k_a])
        n_a = int(pm_a.sum())
        if n_a == 0:
            continue
        p_list_a = hierarchy.get(prior.index[k_a], ())
        for k_b in range(len(cts)):
            if k_b == k_a:
                continue
            pm_b = P[k_b] == 1
            fm_b = P[k_b] == 0
            n_b = int(pm_b.sum())
            if n_b == 0:
                continue
            # Asymmetric wildcard: A tolerates B's markers (NaN) while B forbids A's (0).
            if bool((pm_b & ~unk_a).sum() == 0) and bool((pm_a & ~fm_b).sum() == 0):
                admissible[:, k_b] &= ~(base_adm[:, k_a] & pos_ok[:, k_b])
                continue
            # Symmetric mutual exclusion: A forbids B's markers and B forbids A's markers.
            if bool((pm_a & ~fm_b).sum() == 0) and bool((pm_b & ~fm_a).sum() == 0):
                forbids_umb = any(
                    bool(((P[ct_idx[str(p)]] == 1) & fm_b).any()) for p in p_list_a
                )
                ok_a = (base_adm[:, k_a] & parent_confirmed[:, k_a]) if forbids_umb else base_adm[:, k_a]
                co_adm = ok_a & base_adm[:, k_b]
                if not co_adm.any():
                    continue
                if n_a > n_b:
                    dom = co_adm & (exceed_min[:, k_a] >= 0.20) & (
                        exceed_mean[:, k_a] >= 0.50 * exceed_mean[:, k_b]
                    )
                    admissible[:, k_b] &= ~dom
                elif n_a == n_b:
                    dom = co_adm & (exceed_mean[:, k_a] > exceed_mean[:, k_b] + 0.65)
                    admissible[:, k_b] &= ~dom

    specific = admissible.copy()
    for child, parent_list in hierarchy.items():
        for parent in parent_list:
            specific[:, ct_idx[str(parent)]] &= ~admissible[:, ct_idx[str(child)]]

    ref_pos = {str(c): j for j, c in enumerate(ref_classes)}
    route_cols = [k for k, c in enumerate(cts) if c in ref_pos]
    top_k = np.array([ct_idx.get(str(t), -1) for t in top_labels], dtype=int)
    in_prior = top_k >= 0
    rows = np.arange(n_cells)
    verified = in_prior & admissible[rows, np.maximum(top_k, 0)]

    routed = np.asarray(top_labels, dtype=object).copy()
    bio_ok = verified.copy()
    re_routed_bio = np.zeros(n_cells, dtype=bool)
    grad_keep = (
        graduated_subthresh_ok & no_viol[rows, np.maximum(top_k, 0)]
        if graduated_subthresh_ok is not None
        else np.zeros(n_cells, dtype=bool)
    )
    need = np.flatnonzero(in_prior & ~verified)
    if len(need) == 0 or not route_cols:
        if len(need) and auto_assign_pan_negative:
            unass_rows = need[~grad_keep[need]]
            routed[unass_rows] = "Unassigned"
        bio_ok[need[grad_keep[need]]] = True
        return routed, bio_ok, re_routed_bio

    sim = p_scores_df.reindex(columns=prior.index).to_numpy(dtype=float)
    cons = np.zeros((n_cells, len(cts)), dtype=float)
    for k in route_cols:
        cons[:, k] = mean_probs[:, ref_pos[cts[k]]]
    cand = specific[np.ix_(need, route_cols)]
    util = cons[np.ix_(need, route_cols)] + prior_sim_weight * sim[np.ix_(need, route_cols)]
    best = np.argmax(np.where(cand, util, -np.inf), axis=1)
    has_v = cand.any(axis=1)
    cts_arr = np.asarray(cts, dtype=object)
    routed[need[has_v]] = cts_arr[np.asarray(route_cols)[best[has_v]]]
    bio_ok[need[has_v]] = True
    re_routed_bio[need[has_v]] = True
    empty_rows = need[~has_v]
    keep_grad = grad_keep[empty_rows]
    bio_ok[empty_rows[keep_grad]] = True
    if auto_assign_pan_negative:
        routed[empty_rows[~keep_grad]] = "Unassigned"
    return routed, bio_ok, re_routed_bio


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
    verified_unassigned_ids: Optional[Set[Any]] = None,
    al_support: Optional[Mapping[str, Any]] = None,
    *,
    cofactor: float = ARCSINH_COFACTOR,
    arcsinh_cofactor: Optional[float] = None,
    max_epistemic_jsd: float = MAX_EPISTEMIC_JSD,
    subthresh_term_floor: float = SUBTHRESH_TERM_PROB_FLOOR,
    subthresh_all_floor: float = SUBTHRESH_ALL_PROB_FLOOR,
    subthresh_conflict_max: float = SUBTHRESH_CONFLICT_MAX,
    al_pair_decay_n0: float = AL_PAIR_DECAY_N0,
    al_dim_class_decay_n0: float = AL_DIM_CLASS_DECAY_N0,
    unanimous_prior_tie_relief: bool = False,
    auto_assign_pan_negative: bool = True,
    unreviewed_low_policy: str = "candidate",
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """Vectorized ensemble prediction with diversity-weighted opinion pooling and 6-bit triage."""
    if not models:
        raise ValueError("models mapping must contain at least one model.")
    eff_policy = str(unreviewed_low_policy or "candidate").strip().lower()
    if eff_policy not in UNREVIEWED_LOW_POLICIES:
        raise ValueError(
            f"Unsupported unreviewed_low_policy {unreviewed_low_policy!r}; expected one of {UNREVIEWED_LOW_POLICIES}."
        )
    eff_cf = _resolve_cofactor(cofactor, arcsinh_cofactor=arcsinh_cofactor)
    # Calibrated thresholds are bound to the cofactor they were fitted with.
    cofactor = extract_cal_cofactor(cal_thresh_df) or eff_cf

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
            "aleatoric_entropy",
            "epistemic_jsd",
            "max_marker_threshold_ratio",
            "max_conflict_score",
        ):
            out[col] = pd.Series(dtype=float)
        eq_w = 1.0 / n_models
        out.attrs["ensemble_weights"] = {m: float(eq_w) for m in model_names}
        out.attrs["ensemble_probs"] = np.empty((0, n_classes), dtype=np.float64)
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

    ref_classes_arr = np.asarray(ref_classes, dtype=object)
    for name in model_names:
        probs = np.asarray(models[name].predict_proba(X_all), dtype=float)
        preds = _as_1d_int(models[name].predict(X_all))
        out[f"pred_{name}"] = ref_classes_arr[preds]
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
    raw_total_ent = -np.sum(clipped * np.log(clipped), axis=1)
    model_entropies: List[np.ndarray] = []
    for i in range(n_models):
        p_m = np.clip(probs_stack[i], 1e-12, 1.0)
        p_m = p_m / np.maximum(p_m.sum(axis=1, keepdims=True), 1e-12)
        model_entropies.append(-np.sum(p_m * np.log(p_m), axis=1))
    raw_aleatoric = sum(weights[i] * model_entropies[i] for i in range(n_models))

    if n_classes >= 2:
        denom_ent = max(float(np.log(n_classes)), 1e-12)
        norm_entropy = np.clip(raw_total_ent / denom_ent, 0.0, 1.0)
        aleatoric_entropy = np.clip(raw_aleatoric / denom_ent, 0.0, 1.0)
    else:
        norm_entropy = np.zeros(n_cells, dtype=np.float64)
        aleatoric_entropy = np.zeros(n_cells, dtype=np.float64)

    w_pos = weights[weights > 0.0]
    if len(w_pos) < 2 or n_classes < 2:
        epistemic_jsd = np.zeros(n_cells, dtype=np.float64)
    else:
        # Tight information-theoretic upper bound of generalized M-model weighted JSD
        # JSD_w(P_1..P_M) = I(Model; Class) <= min(H(w), ln K) (Lin 1991).
        denom_jsd = max(
            min(float(-np.sum(w_pos * np.log(w_pos))), float(np.log(n_classes))),
            1e-12,
        )
        epistemic_jsd = np.clip(
            np.maximum(0.0, raw_total_ent - raw_aleatoric) / denom_jsd,
            0.0,
            1.0,
        )

    if n_classes >= 2:
        order2 = np.argsort(mean_probs, axis=1)[:, ::-1][:, :2]
        top2_prob_margin = mean_probs[rows_idx, order2[:, 0]] - mean_probs[rows_idx, order2[:, 1]]
        top2_candidates = _format_top2_candidates_vectorized(mean_probs, ref_classes, order2)
    else:
        top2_prob_margin = np.ones(n_cells, dtype=float)
        top2_candidates = _format_top2_candidates_vectorized(mean_probs, ref_classes, None)

    cal_markers: List[str] = []
    if cal_thresh_df is not None and not cal_thresh_df.empty:
        cal_idx_df = cal_thresh_df.set_index("marker")
        cal_markers = [str(m) for m in cal_thresh_df["marker"] if str(m) in out.columns]
    if cal_thresh_df is not None and len(cal_markers) > 0:
        tau_vec = cal_idx_df.loc[cal_markers, "final_pos_threshold_z"].to_numpy(dtype=float)
        excl_vec = cal_idx_df.loc[cal_markers, "soft_excl_anchor_z"].to_numpy(dtype=float)
        scale_vec = cal_idx_df.loc[cal_markers, "scale_z"].to_numpy(dtype=float)
        raw_cal = out[cal_markers].to_numpy(dtype=float)
        cal_is_asinh = _extract_cal_is_arcsinh(cal_thresh_df)
        Z_mat = (
            raw_cal
            if _is_already_arcsinh(
                raw_cal,
                already_arcsinh=cal_is_asinh,
                intensity_scale=(getattr(out, "attrs", None) or {}).get("intensity_scale"),
            )
            else np.arcsinh(np.clip(raw_cal, 0.0, None) / cofactor)
        )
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

    al_pair_counts = normalize_al_pair_counts(
        al_support.get("pair_counts", {}) if al_support else None
    )
    al_dim_counts = al_support.get("dim_class_counts", {}) if al_support else {}
    ver_human_id_map: Dict[int, str] = {}
    ver_human_uid_map: Dict[str, str] = {}
    for raw_k, raw_v in (al_support.get("verified_human_map", {}) if al_support else {}).items():
        lbl_v = str(raw_v)
        if isinstance(raw_k, (int, np.integer)) and not isinstance(raw_k, (bool, np.bool_)):
            ver_human_id_map[int(raw_k)] = lbl_v
        else:
            ks = str(raw_k).strip()
            if "::" not in ks:
                try:
                    ver_human_id_map[int(ks)] = lbl_v
                    continue
                except ValueError:
                    pass
            if ks:
                ver_human_uid_map[ks] = lbl_v
    if al_support and isinstance(al_support.get("verified_human_uid_map"), Mapping):
        for uk, uv in al_support["verified_human_uid_map"].items():
            uks = str(uk).strip()
            if uks:
                ver_human_uid_map[uks] = str(uv)

    verified_id_set: Set[int] = set()
    verified_uid_set: Set[str] = set()
    raw_unass_pool: List[Any] = []
    if verified_unassigned_ids:
        raw_unass_pool.extend(verified_unassigned_ids)
    if al_support:
        raw_unass_pool.extend(al_support.get("verified_unassigned_ids", ()) or ())
        raw_unass_pool.extend(al_support.get("verified_unassigned_uids", ()) or ())
    for item in raw_unass_pool:
        if isinstance(item, (int, np.integer)) and not isinstance(item, (bool, np.bool_)):
            verified_id_set.add(int(item))
        else:
            ks = str(item).strip()
            if "::" not in ks:
                try:
                    verified_id_set.add(int(ks))
                    continue
                except ValueError:
                    pass
            if ks:
                verified_uid_set.add(ks)

    cell_ids = out["cell_id"].to_numpy() if "cell_id" in out.columns else out.index.to_numpy()
    cell_uids = (
        out["cell_uid"].fillna("").astype(str).to_numpy()
        if "cell_uid" in out.columns
        else None
    )

    top_labels = ref_classes_arr[top_idx]
    ensemble_label = top_labels.copy()

    p_markers = [str(m) for m in prior.columns] if prior is not None else []
    cal_marker_set = (
        set(cal_thresh_df["marker"].astype(str)) if cal_thresh_df is not None else set()
    )
    prior_list = [str(x) for x in prior.index] if prior is not None else []
    in_prior = np.isin(top_labels, prior_list) if prior_list else np.zeros(n_cells, dtype=bool)
    subthresh_mask = np.zeros(n_cells, dtype=bool)
    bio_ok = np.zeros(n_cells, dtype=bool)
    re_routed_bio = np.zeros(n_cells, dtype=bool)
    routed_label: Optional[np.ndarray] = None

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
            n_p_cols = len(p_cols)
            pair_mat = np.zeros((n_p_cols, n_p_cols), dtype=float)
            for a_i in range(n_p_cols):
                for b_i in range(n_p_cols):
                    pair_mat[a_i, b_i] = float(
                        al_pair_counts.get(frozenset({p_cols[a_i], p_cols[b_i]}), 0.0)
                    )
            n_pair = pair_mat[p_order2[:, 0], p_order2[:, 1]]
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
            dim_lut = np.array(
                [float(al_dim_counts.get(str(c), 0.0)) for c in ref_classes], dtype=float
            )
            decay_c = np.exp(-dim_lut[top_idx] / al_dim_class_decay_n0)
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

        # Dim cells explicitly graduated by Stage 4 Active Learning (~subthresh_mask & ~is_pan_neg)
        graduated_dim = (decay_c < 0.999) & (~pos_ok_pred) & (~subthresh_mask) & (~is_pan_neg)

        # Unconflicted moderate single-lineage retention on abundant primary/parent lineages
        # (Z_m >= 0.80 * tau_m, all non-umbrella competing markers strictly background, high consensus).
        moderate_keep = np.zeros(n_cells, dtype=bool)
        hierarchy_mod = _infer_prior_hierarchy(prior)
        mod_ratio_floor = min(float(pan_neg_ratio), 0.80)
        mod_prob_floor = max(float(min_prob), 0.50)
        Z_p_arr = Z_prior[p_markers].to_numpy(dtype=float)
        tau_p_vec = np.array([max(float(tau_prior[m]), 1e-6) for m in p_markers], dtype=float)
        ratio_p_mat = Z_p_arr / tau_p_vec[None, :]
        m_idx_map = {m: j for j, m in enumerate(p_markers)}
        for ct in prior.index:
            pos_m = [m for m in p_markers if prior.loc[ct, m] == 1]
            if len(pos_m) != 1:
                continue
            pm = pos_m[0]
            neg_c = {m for m in p_markers if prior.loc[ct, m] == 0}
            # Exclude single-marker classes wildcard-subordinate to a sibling (e.g. DC under Mac)
            is_wc_sub = any(
                other != ct
                and pd.isna(prior.loc[other, pm])
                and any(prior.loc[other, q] == 1 for q in neg_c)
                and all(
                    q in neg_c for q in p_markers if prior.loc[other, q] == 1
                )
                for other in prior.index
            )
            if is_wc_sub:
                continue
            if has_pct_col and pm in cal_idx_df.index:
                abundant_ok = float(cal_idx_df.loc[pm, "pct_positive"]) >= 2.5
            else:
                c_pos = ref_classes.index(str(ct)) if str(ct) in ref_classes else -1
                abundant_ok = c_pos >= 0 and float(mean_probs[:, c_pos].mean()) >= 0.025
            if not abundant_ok:
                continue
            rows_ct = np.where((top_labels == ct) & (~pos_ok_pred))[0]
            if len(rows_ct) == 0:
                continue
            umb_ms = {
                m
                for p_ct in hierarchy_mod.get(ct, ())
                for m in p_markers
                if prior.loc[p_ct, m] == 1
            }
            comp_cols = [
                m_idx_map[m] for m in p_markers if m != pm and m not in umb_ms
            ]
            no_comp = (
                (ratio_p_mat[np.ix_(rows_ct, comp_cols)].max(axis=1) < 0.75)
                if comp_cols
                else np.ones(len(rows_ct), dtype=bool)
            )
            pm_col = m_idx_map[pm]
            ok_mod = (
                (ratio_p_mat[rows_ct, pm_col] >= mod_ratio_floor)
                & no_comp
                & (max_conflict_score[rows_ct] <= 0.0)
                & (consensus_prob[rows_ct] >= mod_prob_floor)
                & (top2_prob_margin[rows_ct] >= float(min_prob_margin))
            )
            moderate_keep[rows_ct[ok_mod]] = True

        routed_label, bio_ok, re_routed_bio = _verify_and_route(
            cal_res,
            prior,
            p_markers,
            p_scores_df,
            mean_probs,
            ref_classes,
            top_labels,
            auto_assign_pan_negative=auto_assign_pan_negative,
            conflict_thresh=conflict_thresh,
            graduated_subthresh_ok=(graduated_dim | moderate_keep),
        )
    else:
        prior_sim_margin = np.ones(n_cells, dtype=float)
        prior_tie = np.zeros(n_cells, dtype=bool)
        wildcard_tie = np.zeros(n_cells, dtype=bool)
        borderline_single = np.zeros(n_cells, dtype=bool)
        moderate_keep = np.zeros(n_cells, dtype=bool)

    pan_mask = is_pan_neg & (~moderate_keep) & (top_labels != "Unassigned")
    conflict_mask = (max_conflict_score > conflict_thresh) & (top_labels != "Unassigned")
    unverified_unass = (
        (routed_label == "Unassigned") & ~is_pan_neg & (top_labels != "Unassigned")
        if routed_label is not None
        else np.zeros(n_cells, dtype=bool)
    )
    subthresh_mask = (subthresh_mask | borderline_single | unverified_unass | moderate_keep) & (
        top_labels != "Unassigned"
    )
    high_jsd = epistemic_jsd > float(max_epistemic_jsd)
    low_agree = (agreement < agreement_thresh) | high_jsd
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
    n_flag_states = 1 << len(flag_specs)
    flag_lut = np.array(
        [
            ";".join(name for b, (name, _) in enumerate(flag_specs) if (bits >> b) & 1) or "none"
            for bits in range(n_flag_states)
        ],
        dtype=object,
    )
    reason_lut = np.array(
        [
            next(
                (name for b, (name, _) in enumerate(flag_specs) if (bits >> b) & 1),
                "high_confidence_consensus",
            )
            for bits in range(n_flag_states)
        ],
        dtype=object,
    )
    cat_lut = np.array(
        [
            map_triage_reason_to_category(
                reason_lut[bits], "HIGH" if bits == 0 else "LOW"
            )
            for bits in range(n_flag_states)
        ],
        dtype=object,
    )
    triage_flags = flag_lut[flag_codes]
    confidence_level = np.where(flag_codes > 0, "LOW", "HIGH").astype(object)
    triage_reason = reason_lut[flag_codes]
    triage_category = cat_lut[flag_codes]

    auto_pan_mask = pan_mask if auto_assign_pan_negative else np.zeros(n_cells, dtype=bool)
    if routed_label is not None:
        use_routed = re_routed_bio | ((routed_label == "Unassigned") & bool(auto_assign_pan_negative))
        ensemble_label = np.where(use_routed, routed_label, ensemble_label)
    bio_clear_winner = (
        bio_ok
        & (~moderate_keep)
        & (~conflict_mask)
        & (top2_prob_margin >= min(float(min_prob_margin), 0.12))
        & (consensus_prob >= min(float(min_prob), 0.32))
    )
    ensemble_label[(auto_pan_mask | (low_prob & ~bio_clear_winner)) & ~re_routed_bio] = "Unassigned"
    if eff_policy != "candidate":
        low_unrev = confidence_level == "LOW"
        if eff_policy == "unassigned":
            ensemble_label = np.where(low_unrev, "Unassigned", ensemble_label)
        elif eff_policy == "ambiguous":
            already_unass = ensemble_label == "Unassigned"
            ensemble_label = np.where(
                low_unrev & ~auto_pan_mask & ~already_unass,
                "Ambiguous",
                np.where(low_unrev, "Unassigned", ensemble_label),
            )

    if ver_human_id_map or (ver_human_uid_map and cell_uids is not None):
        cid_ints = np.asarray(cell_ids, dtype=np.int64)
        ver_h_mask = np.zeros(n_cells, dtype=bool)
        if ver_human_id_map:
            id_hit = np.isin(cid_ints, list(ver_human_id_map.keys()))
            if id_hit.any():
                ensemble_label[id_hit] = [ver_human_id_map[int(c)] for c in cid_ints[id_hit]]
                ver_h_mask |= id_hit
        if ver_human_uid_map and cell_uids is not None:
            uid_hit = np.isin(cell_uids, list(ver_human_uid_map.keys()))
            if uid_hit.any():
                ensemble_label[uid_hit] = [ver_human_uid_map[str(u)] for u in cell_uids[uid_hit]]
                ver_h_mask |= uid_hit
        if ver_h_mask.any():
            confidence_level[ver_h_mask] = "HUMAN_VERIFIED"
            triage_reason[ver_h_mask] = "human_verified_phenotype"
            triage_flags[ver_h_mask] = "none"
            triage_category[ver_h_mask] = "Human Verified"

    if verified_id_set or (verified_uid_set and cell_uids is not None):
        cid_ints = np.asarray(cell_ids, dtype=np.int64)
        ver_mask = np.zeros(n_cells, dtype=bool)
        if verified_id_set:
            ver_mask |= np.isin(cid_ints, list(verified_id_set))
        if verified_uid_set and cell_uids is not None:
            ver_mask |= np.isin(cell_uids, list(verified_uid_set))
        if ver_mask.any():
            ensemble_label[ver_mask] = "Unassigned"
            confidence_level[ver_mask] = "VERIFIED_UNASSIGNED"
            triage_reason[ver_mask] = "human_verified_unassigned"
            triage_flags[ver_mask] = "none"
            triage_category[ver_mask] = "Verified Unassigned"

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
        bio_classes_arr = ref_classes_arr[np.asarray(bio_indices, dtype=int)]
        bio_top_labels = bio_classes_arr[bio_top_rel]
        non_bio_top = np.isin(top_labels, list(NON_CELLTYPE_LABELS))
        candidate_label = np.where(non_bio_top, bio_top_labels, top_labels)
    else:
        candidate_label = top_labels
    if routed_label is not None:
        candidate_label = np.where(bio_ok, routed_label, candidate_label)

    if "qc_artifact_mask" in out.columns:
        qc_mask = (
            pd.Series(out["qc_artifact_mask"], copy=False)
            .fillna(False)
            .astype(bool)
            .to_numpy()
        )
        if qc_mask.any():
            ensemble_label = np.asarray(ensemble_label, dtype=object).copy()
            candidate_label = np.asarray(candidate_label, dtype=object).copy()
            ensemble_label[qc_mask] = "Unassigned"
            candidate_label[qc_mask] = "Unassigned"
            confidence_level[qc_mask] = "LOW"
            triage_reason[qc_mask] = "qc_excluded_artifact"
            triage_flags[qc_mask] = "qc_excluded_artifact"
            triage_category[qc_mask] = map_triage_reason_to_category(
                "qc_excluded_artifact", "LOW"
            )

    out["ensemble_label"] = ensemble_label
    out["candidate_label"] = candidate_label
    out["ensemble_agreement"] = agreement
    out["ensemble_confidence"] = consensus_prob
    out["top2_prob_margin"] = top2_prob_margin
    out["prior_sim_margin"] = prior_sim_margin
    out["ensemble_entropy"] = norm_entropy
    out["aleatoric_entropy"] = aleatoric_entropy
    out["epistemic_jsd"] = epistemic_jsd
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
    out.attrs["ensemble_probs"] = mean_probs.astype(np.float64)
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
    verified_unassigned_ids: Optional[Set[Any]] = None,
    adata: Optional[Any] = None,
    compute_evaluations: bool = True,
    cofactor: Optional[float] = None,
    arcsinh_cofactor: Optional[float] = None,
) -> Stage3Result:
    """Execute Stage 3 multi-model ensemble prediction, triage, and optional evaluations."""
    cfg = config or HITLEnsembleConfig()
    eff_cf = _resolve_cofactor(cofactor, arcsinh_cofactor=arcsinh_cofactor, config=cfg)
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
    eff_cf = extract_cal_cofactor(eff_cal_thresh) or eff_cf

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
        cofactor=eff_cf,
        max_epistemic_jsd=float(getattr(cfg, "max_epistemic_jsd", MAX_EPISTEMIC_JSD)),
        subthresh_term_floor=cfg.subthresh_term_prob_floor,
        subthresh_all_floor=cfg.subthresh_all_prob_floor,
        subthresh_conflict_max=cfg.subthresh_conflict_max,
        al_pair_decay_n0=cfg.al_pair_decay_n0,
        al_dim_class_decay_n0=cfg.al_dim_class_decay_n0,
        unanimous_prior_tie_relief=bool(getattr(cfg, "unanimous_prior_tie_relief", True)),
        auto_assign_pan_negative=bool(getattr(cfg, "auto_assign_pan_negative", True)),
        unreviewed_low_policy=str(getattr(cfg, "unreviewed_low_policy", "candidate")),
    )

    ensemble_weights = dict(df_pred.attrs["ensemble_weights"])
    ensemble_probs = np.asarray(df_pred.attrs["ensemble_probs"], dtype=np.float64)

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
                        eff_cal_thresh, p_markers, cofactor=eff_cf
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
                    cofactor=eff_cf,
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
    "_extract_cal_is_arcsinh",
    "extract_cal_is_arcsinh",
    "map_triage_reason_to_category",
    "normalize_al_pair_counts",
    "predict_ensemble_with_triage",
    "run_stage3_ensemble",
]
