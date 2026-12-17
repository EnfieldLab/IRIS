"""Stage 1: Prior-Guided Calibration, EB Core Alignment & Seed Selection.

- Computes two-regime marker positivity calibration and composition-safe Empirical-Bayes core alignment.
- Scores signed prior similarity and selects high-confidence stratified training seeds with outer GroupKFold splits.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from .adata_io import build_initial_cohort_adata, update_adata_stage1
from .config import (
    ARCSINH_COFACTOR,
    CONFLICT_VIOLATION_THRESHOLD,
    COSINE_SIM_TOP_PERCENTILE,
    DEFAULT_PROTEIN_MARKERS,
    EB_NEIGHBOR_RADIUS_MULT,
    GROUP_COL,
    MIN_CELLS_PER_TYPE,
    MIN_CELLS_RARE_BOOST,
    MIN_SIMILARITY_MARGIN,
    N_CV_FOLDS,
    RANDOM_STATE,
    SOFT_EXCLUSION_WEIGHT,
    SPILLOVER_QUANTILE,
    HITLEnsembleConfig,
    extract_cal_cofactor,
    extract_cal_is_arcsinh,
)
from .schema_bridge import (
    classify_default_channel_roles,
    clean_cell_features,
    detect_available_markers,
    prepare_cohort_dataframe,
)

_CANONICAL_GAIN_MARKERS: Tuple[str, ...] = (
    "CD45",
    "CD3",
    "CD4",
    "CD8",
    "CD20",
    "CD68",
    "aSMA",
    "CK",
)
_CANONICAL_ELEV_MARKERS: Tuple[str, ...] = (
    "FoxP3",
    "CD4",
    "CD8",
    "CD20",
    "CD56",
    "CD11c",
    "PD-1",
)


def _resolve_cofactor(
    cofactor: Optional[float] = None,
    *,
    arcsinh_cofactor: Optional[float] = None,
    config: Optional[HITLEnsembleConfig] = None,
) -> float:
    """Resolve effective arcsinh cofactor honoring ``arcsinh_cofactor`` / ``cofactor`` aliases."""
    raw = (
        arcsinh_cofactor
        if arcsinh_cofactor is not None
        else (
            cofactor
            if cofactor is not None
            else (config.arcsinh_cofactor if config is not None else ARCSINH_COFACTOR)
        )
    )
    return max(float(raw), 1e-4)


def _adapt_low_range_cofactor(
    df: pd.DataFrame,
    markers: Sequence[str],
    cofactor: float,
    already_arcsinh: Optional[bool] = None,
) -> float:
    """Shrink a linear-photon cofactor for raw data pre-normalized to a tiny dynamic range."""
    cols = [str(m) for m in markers if str(m) in df.columns]
    if cofactor < 5.0 or not cols or len(df) == 0:
        return float(cofactor)
    mat = df[cols].astype(float)
    if _is_already_arcsinh(mat, already_arcsinh=already_arcsinh):
        return float(cofactor)
    q99 = mat.clip(lower=0.0).quantile(0.99).to_numpy(dtype=float)
    q99 = q99[np.isfinite(q99)]
    med_q99 = float(np.median(q99)) if q99.size else 0.0
    if med_q99 >= 5.0:
        return float(cofactor)
    return float(min(cofactor, max(0.2, 0.25 * med_q99)))


def _prior_sign_sets(
    prior: pd.DataFrame,
) -> Tuple[Dict[Any, set], Dict[Any, set], Dict[Any, set]]:
    """Return per-class ``(M+, M-, M?)`` marker sets of a ``{1, 0, NaN}`` prior matrix."""
    cols = [str(m) for m in prior.columns]
    vals = prior.to_numpy(dtype=float)
    pos = {ct: {cols[j] for j in np.flatnonzero(vals[i] == 1)} for i, ct in enumerate(prior.index)}
    neg = {ct: {cols[j] for j in np.flatnonzero(vals[i] == 0)} for i, ct in enumerate(prior.index)}
    unk = {ct: {cols[j] for j in np.flatnonzero(np.isnan(vals[i]))} for i, ct in enumerate(prior.index)}
    return pos, neg, unk


def _infer_prior_hierarchy(prior: pd.DataFrame) -> Dict[Any, List[Any]]:
    """Infer ``{child: [parents]}`` from explicit subset and implicit wildcard umbrella parents.

    Explicit parent ``p < c``: ``0 < |M+(p)| < |M+(c)|``, ``M+(p) < M+(c)``, ``M-(c) & M+(p) = {}``.
    Implicit umbrella ``p < c``: ``M+(p) <= M+(c) | M?(c)``, ``M+(c) - M+(p) <= M-(p)``,
    ``M+(c) !<= M+(p)`` and ``M-(p) & M-(c) != {}``, kept only when ``p`` covers >= 2 children
    (e.g. a ``CD45=1`` catch-all over lineages that leave ``CD45 = NaN``).
    """
    pos, neg, unk = _prior_sign_sets(prior)
    cts = list(prior.index)
    parents: Dict[Any, List[Any]] = {ct: [] for ct in cts}
    for p in cts:
        if not pos[p]:
            continue
        explicit = [c for c in cts if c != p and pos[p] < pos[c] and not (neg[c] & pos[p])]
        implicit = [
            c
            for c in cts
            if c != p
            and c not in explicit
            and pos[c]
            and pos[p] <= (pos[c] | unk[c])
            and not pos[c] <= pos[p]
            and (pos[c] - pos[p]) <= neg[p]
            and bool(neg[p] & neg[c])
        ]
        for c in explicit + (implicit if len(implicit) >= 2 else []):
            parents[c].append(p)
    return parents


def _symmetric_neg_ctrls(prior: pd.DataFrame, markers: Sequence[str]) -> Dict[str, List[str]]:
    """Map marker ``m`` to internal negative-control markers ``k`` that are mutually exclusive.

    ``pos~(k)`` adds every child of a ``k``-positive parent, and ``k`` controls ``m`` only when
    ``pos~(k) <= M-classes(m)`` and ``pos~(m) <= M-classes(k)``.
    """
    hierarchy = _infer_prior_hierarchy(prior)
    pos_eff = {m: set(prior.index[prior[m] == 1]) for m in markers}
    for child, parent_list in hierarchy.items():
        for p in parent_list:
            for m in markers:
                if prior.loc[p, m] == 1:
                    pos_eff[m].add(child)
    neg_cls = {m: set(prior.index[prior[m] == 0]) for m in markers}
    return {
        m: [
            k
            for k in markers
            if k != m and pos_eff[k] and pos_eff[k] <= neg_cls[m] and pos_eff[m] <= neg_cls[k]
        ]
        for m in markers
    }


def estimate_cohort_lineage_prior(
    scores_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    alpha: float = 1e-3,
) -> Dict[str, float]:
    """Estimate cohort lineage prior over lineage-positive cells from normalized prior scores."""
    cols = [str(c) for c in scores_df.columns]
    if len(cols) == 0:
        return {}
    valid = valid_df.reindex(columns=scores_df.columns).fillna(False).to_numpy(dtype=bool)
    s = np.clip(scores_df.to_numpy(dtype=float), 0.0, None) * valid
    lin_pos = valid.any(axis=1)
    pi = np.zeros(len(cols), dtype=float)
    if lin_pos.any():
        rows = s[lin_pos]
        tot = rows.sum(axis=1, keepdims=True)
        # Valid cells sitting exactly at threshold carry zero score: fall back to uniform over valid.
        fallback = valid[lin_pos] / np.maximum(valid[lin_pos].sum(axis=1, keepdims=True), 1)
        rows = np.where(tot > 1e-12, rows / np.maximum(tot, 1e-12), fallback)
        pi = rows.mean(axis=0)
    pi = (pi + float(alpha)) / (pi.sum() + len(cols) * float(alpha))
    return {c: float(v) for c, v in zip(cols, pi)}


def _resolve_sample_col(
    df: Optional[pd.DataFrame] = None,
    group_col: Optional[str] = None,
    sample_col: Optional[str] = None,
) -> str:
    """Resolve sample/core column name honoring ``sample_col`` and ``group_col`` aliases."""
    cand = sample_col if sample_col is not None else (group_col or GROUP_COL)
    if df is None or cand in df.columns:
        return str(cand)
    for alt in (GROUP_COL, "sample_id", "Sample", "core_id", "TMA core", "FOV", "file"):
        if alt in df.columns:
            return alt
    return str(cand)


def _extract_qc_mask(df: Optional[pd.DataFrame]) -> Optional[np.ndarray]:
    """Return boolean ``qc_artifact_mask`` array when present and True for at least one row."""
    if df is None or "qc_artifact_mask" not in df.columns or len(df) == 0:
        return None
    mask = pd.Series(df["qc_artifact_mask"], copy=False).fillna(False).astype(bool).to_numpy()
    return mask if bool(mask.any()) else None


def _format_cv_group_token(val: Any) -> Optional[str]:
    """Normalize a non-null replicate/patient ID to string, returning ``None`` for null/NaN."""
    if val is None or pd.isna(val):
        return None
    if isinstance(val, (float, np.floating)):
        if not np.isfinite(val):
            return None
        return str(int(val)) if float(val).is_integer() else str(float(val))
    if isinstance(val, (int, np.integer)) and not isinstance(val, (bool, np.bool_)):
        return str(int(val))
    s = str(val).strip()
    if not s or s.lower() in {"nan", "none", "<na>", "null"}:
        return None
    return s


def build_effective_cv_groups(
    df: pd.DataFrame,
    *,
    group_col: str = GROUP_COL,
    cv_group_col: Optional[str] = None,
) -> np.ndarray:
    """Build effective CV group keys (``rep::<val>`` for patients, ``core::<file>`` for NaN controls)."""
    n_rows = len(df)
    if n_rows == 0:
        return np.empty(0, dtype=object)

    core_col = _resolve_sample_col(df, group_col=group_col)
    if cv_group_col is None or str(cv_group_col).strip() == "" or cv_group_col not in df.columns:
        if core_col in df.columns:
            return df[core_col].to_numpy()
        return np.full(n_rows, "Sample_1", dtype=object)

    core_vals = (
        df[core_col].astype(str).to_numpy()
        if core_col in df.columns
        else np.array([f"Sample_{i}" for i in range(n_rows)], dtype=object)
    )
    codes, uniques = pd.factorize(df[cv_group_col], sort=False, use_na_sentinel=True)
    rep_tokens = [_format_cv_group_token(u) for u in uniques]

    out = np.empty(n_rows, dtype=object)
    for pos, code in enumerate(codes.tolist()):
        tok = rep_tokens[code] if code >= 0 else None
        if tok is not None:
            out[pos] = f"rep::{tok}"
        else:
            c_str = str(core_vals[pos]).strip() or f"row_{pos}"
            out[pos] = f"core::{c_str}"
    return out


def _resolve_already_transformed(
    df_or_values: Any = None,
    already_arcsinh: Optional[bool] = None,
    *,
    config: Optional[HITLEnsembleConfig] = None,
    intensity_scale: Optional[str] = None,
) -> Optional[bool]:
    """Resolve explicit transformation metadata before falling back to intensity heuristics."""
    if already_arcsinh is not None:
        return bool(already_arcsinh)
    if config is not None and bool(getattr(config, "input_already_transformed", False)):
        return True

    raw_scale = intensity_scale
    if raw_scale is None and config is not None:
        raw_scale = getattr(config, "intensity_scale", None)
    if raw_scale is None and df_or_values is not None:
        attrs = getattr(df_or_values, "attrs", None) or {}
        if bool(attrs.get("input_already_transformed", False)):
            return True
        raw_scale = attrs.get("intensity_scale")

    if raw_scale is not None:
        s = str(raw_scale).strip().lower()
        if s in (
            "arcsinh",
            "asinh",
            "log1p",
            "log10",
            "log",
            "zscore",
            "z-score",
            "z_score",
            "standardized",
            "transformed",
        ):
            return True
        if s in ("raw_linear", "raw", "linear"):
            return False
    return None


def _is_already_arcsinh(
    values: Union[pd.DataFrame, np.ndarray],
    already_arcsinh: Optional[bool] = None,
    *,
    config: Optional[HITLEnsembleConfig] = None,
    intensity_scale: Optional[str] = None,
) -> bool:
    """Detect whether *values* are already arcsinh/standardized so double-arcsinh is avoided."""
    explicit = _resolve_already_transformed(
        values,
        already_arcsinh=already_arcsinh,
        config=config,
        intensity_scale=intensity_scale,
    )
    if explicit is not None:
        return bool(explicit)
    arr = (
        values.to_numpy(dtype=float, copy=False)
        if isinstance(values, pd.DataFrame)
        else np.asarray(values, dtype=float)
    )
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return False
    vmin = float(np.min(finite))
    vmax = float(np.max(finite))
    q99 = float(np.quantile(finite, 0.99))
    if vmin < -1e-6 and q99 <= 12.0:
        return True
    if vmin >= -1e-6 and vmax <= 5.5:
        return True
    return False


def _to_arcsinh_frame(
    df: pd.DataFrame,
    markers: Sequence[str],
    cofactor: float,
    already_arcsinh: Optional[bool] = None,
    *,
    config: Optional[HITLEnsembleConfig] = None,
    intensity_scale: Optional[str] = None,
) -> Tuple[pd.DataFrame, bool]:
    """Convert marker columns to arcsinh scale while guarding against double-arcsinh."""
    eff_already = _resolve_already_transformed(
        df,
        already_arcsinh=already_arcsinh,
        config=config,
        intensity_scale=intensity_scale,
    )
    cols = [str(m) for m in markers if str(m) in df.columns]
    mat = df[cols].copy()
    eff_cf = max(float(cofactor), 1e-4)
    is_asinh = _is_already_arcsinh(mat, already_arcsinh=eff_already)
    if is_asinh:
        return mat.astype(float), True
    return np.arcsinh(mat.clip(lower=0.0).astype(float) / eff_cf), False


@dataclass
class Stage1Result:
    """Container for Stage 1 calibration, EB alignment, and high-confidence seeds."""

    adata: Optional[Any]
    df_clean: pd.DataFrame
    df_eb: pd.DataFrame
    prior: pd.DataFrame
    cal_ref: Dict[str, Any]
    cal_result: Dict[str, Any]
    cal_thresh_df: pd.DataFrame
    eb_aligner: Optional[Dict[str, Any]]
    eb_diag_df: pd.DataFrame
    scores_df: pd.DataFrame
    valid_df: pd.DataFrame
    hc_labels: pd.Series
    margin: pd.Series
    best_type: pd.Series
    best_valid: pd.Series
    phenotyping_markers: List[str]
    functional_markers: List[str]
    summary: Dict[str, Any] = field(default_factory=dict)


def _otsu_threshold_1d(values: np.ndarray) -> float:
    """Compute deterministic 1D between-class-variance Otsu threshold."""
    if len(values) == 0:
        return 0.0
    if len(values) < 2 or np.unique(values).size < 2 or float(np.ptp(values)) < 1e-8:
        return float(np.quantile(values, 0.75))

    hist, bin_edges = np.histogram(values, bins=256)
    total = float(hist.sum())
    if total <= 0.0:
        return float(np.quantile(values, 0.75))

    prob = hist.astype(float) / total
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    w0 = np.cumsum(prob)[:-1]
    w1 = 1.0 - w0
    m0 = np.cumsum(prob * centers)[:-1]
    total_mean = float(np.sum(prob * centers))
    m1 = total_mean - m0
    valid = (w0 > 0.0) & (w1 > 0.0)
    if not np.any(valid):
        return float(np.quantile(values, 0.75))

    mu0 = np.where(valid, m0 / np.maximum(w0, 1e-12), 0.0)
    mu1 = np.where(valid, m1 / np.maximum(w1, 1e-12), 0.0)
    between_var = np.where(valid, w0 * w1 * (mu0 - mu1) ** 2, -1.0)
    best_idx = int(np.argmax(between_var))
    return float(bin_edges[best_idx + 1])


def _gmm_midpoint_1d(
    values: np.ndarray,
    rng: np.random.RandomState,
    random_state: int,
    covariance_type: str = "tied",
) -> float:
    """Fit a 1D 2-component GMM posterior-0.5 midpoint threshold."""
    if len(values) == 0:
        return 0.0
    if len(values) < 10 or np.unique(values).size < 2 or float(np.std(values)) < 1e-8:
        return float(np.quantile(values, 0.75))

    sample_n = min(40000, len(values))
    if len(values) > sample_n:
        idx = rng.choice(len(values), size=sample_n, replace=False)
        sub = values[idx].reshape(-1, 1)
    else:
        sub = values.reshape(-1, 1)
    if np.unique(sub).size < 2 or float(np.std(sub)) < 1e-8:
        return float(np.quantile(values, 0.75))

    try:
        gmm = GaussianMixture(
            n_components=2,
            covariance_type=covariance_type,
            random_state=random_state,
            n_init=10,
        ).fit(sub)
        order = np.argsort(gmm.means_.ravel())
        mu_neg = float(gmm.means_.ravel()[order[0]])
        mu_pos = float(gmm.means_.ravel()[order[1]])
        if abs(mu_pos - mu_neg) < 1e-8:
            return float(np.quantile(values, 0.75))
        grid = np.linspace(mu_neg, mu_pos, 500)
        gp = gmm.predict_proba(grid.reshape(-1, 1))[:, order[1]]
        return float(grid[min(int(np.searchsorted(gp, 0.5)), 499)])
    except (ValueError, RuntimeError):
        return float(np.quantile(values, 0.75))


def _nonzero_bimodal_stats(
    pool: np.ndarray,
    random_state: int,
) -> Tuple[np.ndarray, float, float, float, float]:
    """Inspect 2-component ``full`` GMM separation and density valley on above-zero *pool*."""
    n_total = max(len(pool), 1)
    p_min = float(np.min(pool))
    if p_min >= -1e-6:
        nz = pool[pool > max(p_min + 0.12, 0.15)]
    else:
        nz = pool
    nz_frac = float(len(nz)) / float(n_total)
    if len(nz) < 60 or np.unique(nz).size < 3 or float(np.std(nz)) < 1e-8:
        return nz, nz_frac, 0.0, 0.0, 1.0

    sub_rng = np.random.RandomState(random_state)
    sub = (
        nz[sub_rng.choice(len(nz), size=40000, replace=False)] if len(nz) > 40000 else nz
    ).reshape(-1, 1)
    try:
        gmm = GaussianMixture(
            n_components=2,
            covariance_type="full",
            random_state=random_state,
            n_init=5,
            reg_covar=1e-4,
        ).fit(sub)
    except (ValueError, RuntimeError):
        return nz, nz_frac, 0.0, 0.0, 1.0

    order = np.argsort(gmm.means_.ravel())
    mu = gmm.means_.ravel()[order]
    sd = np.sqrt(gmm.covariances_.ravel())[order]
    w = gmm.weights_.ravel()[order]
    if abs(float(mu[1] - mu[0])) < 1e-8:
        return nz, nz_frac, 0.0, 0.0, 1.0
    d2 = float((mu[1] - mu[0]) / np.sqrt(0.5 * (sd[0] ** 2 + sd[1] ** 2)))
    w_tot = float(w[1]) * nz_frac
    grid = np.linspace(float(mu[0]), float(mu[1]), 256).reshape(-1, 1)
    dens = np.exp(gmm.score_samples(grid))
    d_end = max(min(float(dens[0]), float(dens[-1])), 1e-12)
    r_valley = float(np.min(dens) / d_end)
    return nz, nz_frac, w_tot, d2, r_valley


def _fit_marker_threshold_1d(
    pool: np.ndarray,
    rng: np.random.RandomState,
    random_state: int,
) -> Tuple[float, bool]:
    """Fit 1D marker positivity threshold and report whether a clean abundant bimodal valley holds."""
    if len(pool) == 0:
        return 0.0, False
    if len(pool) < 10 or np.unique(pool).size < 2 or float(np.std(pool)) < 1e-8:
        return float(np.quantile(pool, 0.75)), False

    n_total = len(pool)
    gmm_t = _gmm_midpoint_1d(pool, rng, random_state, covariance_type="tied")
    otsu_full = _otsu_threshold_1d(pool)
    base_tau = max(gmm_t, otsu_full)
    cap = float(np.quantile(pool, max(1.0 - 15.0 / max(n_total, 100), 0.999)))

    nz, nz_frac, w_tot, d2, r_valley = _nonzero_bimodal_stats(pool, random_state)
    clean_bimodal = d2 >= 1.95 and w_tot >= 0.15 and r_valley < 0.76
    if clean_bimodal:
        tau = base_tau
        if r_valley < 0.50 and len(nz) >= 60:
            tau = max(tau, _otsu_threshold_1d(nz))
        # Heavy zero-inflation (>65% zeros) with a moderate upper mode (<20%) pulls the full-pool
        # tied variance toward zero; re-anchor on the above-zero bimodal distribution.
        elif (1.0 - nz_frac) >= 0.65 and w_tot < 0.20 and len(nz) >= 60:
            sub_rng = np.random.RandomState(random_state)
            g2_nz = _gmm_midpoint_1d(nz, sub_rng, random_state, covariance_type="tied")
            otsu_nz = _otsu_threshold_1d(nz)
            tau = max(tau, 0.35 * otsu_nz + 0.65 * g2_nz)
        return float(min(tau, cap)), True

    # Non-zero-inflated conditional pools with a composite spillover shoulder (e.g. child markers
    # inside crowded parent zones) carry up to ~50% true positives in their upper 3-GMM mode.
    non_zi_shoulder = (1.0 - nz_frac) < 0.20 and r_valley >= 0.90
    max_ab_frac = 0.55 if non_zi_shoulder else 0.22
    min_d = 1.90 if non_zi_shoulder else 2.0
    min_adj_d3 = 1.90 if non_zi_shoulder else 1.80

    tau = base_tau
    fg_tau, abundant = _foreground_gmm_threshold(
        pool,
        n_total,
        rng,
        random_state,
        min_abundant_tau=base_tau,
        max_abundant_frac=max_ab_frac,
        min_ashman_d=min_d,
        min_adj_d_3comp=min_adj_d3,
    )
    if fg_tau is not None and fg_tau > tau:
        tau = fg_tau
    elif not abundant:
        med = float(np.median(pool))
        mad = float(np.median(np.abs(pool - med)) * 1.4826)
        nz_mask = pool > max(0.25, med + 1.5 * mad)
        if float(np.mean(~nz_mask)) >= 0.10 and int(nz_mask.sum()) >= 100:
            nz_tau, _ = _foreground_gmm_threshold(
                pool[nz_mask],
                n_total,
                rng,
                random_state,
                min_abundant_tau=base_tau,
            )
            if nz_tau is not None:
                tau = max(tau, nz_tau)

    return float(min(tau, cap)), False


def _fit_2comp_threshold(
    pool: np.ndarray,
    rng: np.random.RandomState,
    random_state: int,
) -> float:
    """Fit zero-aware 1D Otsu + 2/3-component GMM threshold with safe edge fallbacks."""
    tau, _ = _fit_marker_threshold_1d(pool, rng, random_state)
    return tau


def _foreground_gmm_threshold(
    pool: np.ndarray,
    n_total: int,
    rng: np.random.RandomState,
    random_state: int,
    *,
    min_abundant_tau: float = 0.0,
    max_abundant_frac: float = 0.22,
    min_ashman_d: float = 2.0,
    min_adj_d_3comp: float = 1.80,
) -> Tuple[Optional[float], bool]:
    """Bayes posterior-0.5 threshold of a separated foreground against composite background.

    Fits 2- and 3-component ``covariance_type='full'`` GMMs, treating the highest-mean component as
    foreground and lower components as a possibly skewed composite background ``(mu_bg, var_bg)``.
    When Ashman's ``D > min_ashman_d`` and ``mu_pos - mu_lo >= 0.45``, an abundant upper mode
    (``> max_abundant_frac`` of *n_total*) whose boundary lies near/above *min_abundant_tau* stops
    further splitting; a minority mode with expected count ``>= 20`` places ``tau`` at the Bayes
    decision boundary above ``mu_bg``.
    """
    if len(pool) < 100 or np.unique(pool).size < 3 or float(np.std(pool)) < 1e-8:
        return None, False
    sample_n = min(40000, len(pool))
    sub = (
        pool[rng.choice(len(pool), size=sample_n, replace=False)] if len(pool) > sample_n else pool
    ).reshape(-1, 1)
    best_tau: Optional[float] = None
    saw_abundant = False
    for n_comp in (2, 3):
        try:
            gmm = GaussianMixture(
                n_components=n_comp,
                covariance_type="full",
                random_state=random_state,
                n_init=3,
                reg_covar=1e-4,
            ).fit(sub)
        except (ValueError, RuntimeError):
            continue
        order = np.argsort(gmm.means_.ravel())
        mu = gmm.means_.ravel()[order]
        sd = np.sqrt(gmm.covariances_.ravel())[order]
        w = gmm.weights_.ravel()[order]
        w_bg = float(np.sum(w[:-1]))
        if w_bg <= 1e-9:
            continue
        wb = w[:-1] / w_bg
        mu_bg = float(np.sum(wb * mu[:-1]))
        var_bg = float(np.sum(wb * (sd[:-1] ** 2 + (mu[:-1] - mu_bg) ** 2)))
        mu_pos, var_pos, w_pos = float(mu[-1]), float(sd[-1] ** 2), float(w[-1])
        est_n = w_pos * len(pool)
        ashman_d = (mu_pos - mu_bg) / np.sqrt(0.5 * (var_pos + var_bg))
        adj_d = (mu_pos - float(mu[-2])) / np.sqrt(0.5 * (var_pos + float(sd[-2] ** 2)))
        adj_sep = mu_pos - float(mu[-2])
        soft_shoulder = (
            n_comp == 3
            and min_adj_d_3comp <= 1.85
            and 1.50 <= adj_d < min_adj_d_3comp
        )
        adj_ok = True if n_comp == 2 else (adj_d >= min_adj_d_3comp or soft_shoulder)
        if ashman_d > min_ashman_d and adj_ok and adj_sep >= 0.45:
            grid = np.linspace(float(mu[-2]), mu_pos, 512)
            post = gmm.predict_proba(grid.reshape(-1, 1))[:, order[-1]]
            cross = np.flatnonzero(post >= 0.5)
            cand = float(grid[cross[0]] if len(cross) else mu_pos)
            if soft_shoulder and min_abundant_tau > 0.0:
                cand = 0.5 * (min_abundant_tau + cand)
            if est_n > max_abundant_frac * n_total:
                if cand >= 0.85 * min_abundant_tau:
                    saw_abundant = True
                continue
            if est_n >= 20.0:
                best_tau = cand if best_tau is None else max(best_tau, cand)
    return best_tau, saw_abundant


def fit_prior_calibrator(
    df_fit: pd.DataFrame,
    prior: pd.DataFrame,
    cofactor: float = ARCSINH_COFACTOR,
    spillover_q: float = SPILLOVER_QUANTILE,
    random_state: int = RANDOM_STATE,
    *,
    arcsinh_cofactor: Optional[float] = None,
    seed: Optional[int] = None,
    already_arcsinh: Optional[bool] = None,
    config: Optional[HITLEnsembleConfig] = None,
) -> Dict[str, Any]:
    """Fit two-regime marker thresholds strictly on ``df_fit`` (preventing leakage)."""
    markers = [str(m) for m in prior.columns if str(m) in df_fit.columns]
    if not markers:
        raise ValueError("None of prior.columns exist in df_fit.")

    eff_cf = _resolve_cofactor(cofactor, arcsinh_cofactor=arcsinh_cofactor, config=config)
    eff_seed = int(random_state if seed is None else seed)
    eff_already = _resolve_already_transformed(
        df_fit, already_arcsinh=already_arcsinh, config=config
    )
    qc_mask = _extract_qc_mask(df_fit)
    if qc_mask is not None and bool((~qc_mask).any()):
        df_fit = df_fit.loc[~qc_mask]
    eff_cf = _adapt_low_range_cofactor(df_fit, markers, eff_cf, already_arcsinh=eff_already)
    Z, is_asinh = _to_arcsinh_frame(df_fit, markers, eff_cf, already_arcsinh=eff_already)
    cofactor = eff_cf
    random_state = eff_seed
    n_fit = len(df_fit)
    min_cond = 500 if n_fit >= 2000 else max(20, int(0.10 * n_fit))
    min_ctrl = 500 if n_fit >= 2000 else max(15, int(0.05 * n_fit))
    min_pos_tail = 50 if n_fit >= 2000 else 10

    pos_sets = {m: set(prior.index[prior[m] == 1]) for m in markers}
    parents = {
        m: [p for p in markers if p != m and pos_sets[m] and pos_sets[m] < pos_sets[p]]
        for m in markers
    }
    neg_ctrls_map = _symmetric_neg_ctrls(prior, markers)
    ordered_cal = sorted(markers, key=lambda m: len(parents[m]))

    rng = np.random.RandomState(random_state)
    gmm_tau: Dict[str, float] = {}
    clean_bimodal_map: Dict[str, bool] = {}
    group_col = _resolve_sample_col(df_fit)
    core_indices = (
        df_fit.groupby(group_col, sort=False).indices
        if group_col in df_fit.columns
        else {"Sample_1": np.arange(n_fit)}
    )
    coords = (
        df_fit[["voron_x", "voron_y"]].to_numpy(dtype=float)
        if {"voron_x", "voron_y"}.issubset(df_fit.columns)
        else None
    )
    radius_mult = float(getattr(config, "eb_neighbor_radius_mult", EB_NEIGHBOR_RADIUS_MULT))
    r_iso = radius_mult * _median_1nn_dist(coords, core_indices) if coords is not None else 0.0

    for m in ordered_cal:
        vals = Z[m].to_numpy(dtype=float)
        if parents[m]:
            cond = np.logical_and.reduce(
                [Z[p].to_numpy(dtype=float) >= gmm_tau[p] for p in parents[m]]
            )
            pool = vals[cond] if int(cond.sum()) >= min_cond else vals
        else:
            pool = vals
        gmm_tau[m], clean_bimodal_map[m] = _fit_marker_threshold_1d(pool, rng, random_state)

    tau_z: Dict[str, float] = {}
    excl_z: Dict[str, float] = {}
    scale_z: Dict[str, float] = {}
    cal_rows: List[Dict[str, Any]] = []

    pos_ctrl = {k: Z[k].to_numpy(dtype=float) > gmm_tau[k] + 0.25 for k in markers}
    for m in ordered_cal:
        vals = Z[m].to_numpy(dtype=float)
        neg_ctrls = neg_ctrls_map[m]
        ctrl_mask = np.zeros(n_fit, dtype=bool)
        doublet = np.zeros(n_fit, dtype=bool)
        for k in neg_ctrls:
            ctrl_mask |= pos_ctrl[k]
            # Multi-lineage boundary-overlap doublets: control cells also positive for a lineage
            # mutually exclusive with the control's own lineage.
            for j in neg_ctrls_map[k]:
                if j != m:
                    doublet |= pos_ctrl[k] & pos_ctrl[j]
        ctrl_mask &= ~doublet
        for p in parents[m]:
            ctrl_mask &= Z[p].to_numpy(dtype=float) < gmm_tau[p]
        spill_mask = ctrl_mask.copy()
        if coords is not None and r_iso > 0.0:
            # Boundary-overlap spillover: drop only controls adjacent to unambiguously bright m+ cells
            # (gmm_tau + 0.5), preserving high-autofluorescence controls on rare markers.
            ctrl_mask = _drop_spatial_neighbors(
                ctrl_mask, vals > gmm_tau[m] + 0.5, coords, core_indices, r_iso
            )

        if int(ctrl_mask.sum()) >= min_ctrl:
            ctrl_vals = vals[ctrl_mask]
            ctrl_med = float(np.median(ctrl_vals))
            ctrl_mad = float(np.median(np.abs(ctrl_vals - ctrl_med)) * 1.4826)
            ctrl_q = 0.975 if clean_bimodal_map.get(m, False) else 0.985
            bg_floor = max(ctrl_med + 3.5 * ctrl_mad, float(np.quantile(ctrl_vals, ctrl_q)))
            if clean_bimodal_map.get(m, False):
                bg_floor = min(bg_floor, gmm_tau[m])
            # Exclusion anchor tolerates neighbour spillover, so it uses non-isolated clean controls.
            spillover_val = float(np.quantile(vals[spill_mask], 0.98))
        else:
            bg_floor, spillover_val = gmm_tau[m], gmm_tau[m]
            below = vals[vals < gmm_tau[m]]
            ctrl_med = float(np.median(below)) if len(below) else float(gmm_tau[m])

        final_tau = max(gmm_tau[m], bg_floor)
        pos_tail = vals[vals > final_tau]
        tail_span = (
            float(np.quantile(pos_tail, 0.75) - final_tau) if len(pos_tail) > min_pos_tail else 0.0
        )
        # Rare markers must not get a narrower scale (and thus a stricter exclusion) than abundant ones.
        sc = max(tail_span, 0.50 * (final_tau - ctrl_med), 0.45)
        final_excl = min(max(final_tau, spillover_val), final_tau + 0.35 * sc)

        tau_z[m], excl_z[m], scale_z[m] = final_tau, final_excl, sc
        cal_rows.append(
            {
                "marker": m,
                "parent_markers": ",".join(parents[m]) if parents[m] else "none",
                "n_neg_ctrl_cells": int(ctrl_mask.sum()),
                "gmm_threshold_z": float(gmm_tau[m]),
                "final_pos_threshold_z": float(final_tau),
                "soft_excl_anchor_z": float(final_excl),
                "scale_z": float(sc),
                "gmm_threshold_raw": round(float(np.sinh(gmm_tau[m]) * cofactor), 3),
                "bg_floor_raw": round(float(np.sinh(bg_floor) * cofactor), 3),
                "final_pos_threshold_raw": round(float(np.sinh(final_tau) * cofactor), 3),
                "soft_excl_anchor_raw": round(float(np.sinh(final_excl) * cofactor), 3),
                "pct_positive": round(float((vals >= final_tau).mean() * 100) if n_fit else 0.0, 2),
            }
        )

    cal_df = pd.DataFrame(cal_rows).set_index("marker").reindex(markers).reset_index()
    cal_df["is_arcsinh"] = bool(is_asinh)
    cal_df["cofactor"] = float(cofactor)
    return {
        "markers": markers,
        "cofactor": float(cofactor),
        "is_arcsinh": bool(is_asinh),
        "parents": parents,
        "tau_z": tau_z,
        "excl_z": excl_z,
        "scale_z": scale_z,
        "calibration_df": cal_df,
    }


def apply_prior_calibrator(
    df_target: pd.DataFrame,
    calibrator: Dict[str, Any],
    *,
    already_arcsinh: Optional[bool] = None,
) -> Dict[str, Any]:
    """Apply a fitted prior calibrator out-of-sample to any DataFrame ``df_target``."""
    markers = list(calibrator["markers"])
    cofactor = _resolve_cofactor(calibrator.get("cofactor", ARCSINH_COFACTOR))
    tau_z, excl_z, scale_z = calibrator["tau_z"], calibrator["excl_z"], calibrator["scale_z"]

    stored_flag = calibrator.get("is_arcsinh")
    if stored_flag is None:
        stored_flag = extract_cal_is_arcsinh(calibrator.get("calibration_df"))
    eff_flag = already_arcsinh if already_arcsinh is not None else stored_flag
    Z, _ = _to_arcsinh_frame(df_target, markers, cofactor, already_arcsinh=eff_flag)
    act_pos = pd.DataFrame(index=df_target.index, columns=markers, dtype=float)
    act_neg_excess = pd.DataFrame(index=df_target.index, columns=markers, dtype=float)
    prob_pos = pd.DataFrame(index=df_target.index, columns=markers, dtype=float)

    for m in markers:
        vals = Z[m].to_numpy(dtype=float)
        t, ex, sc = tau_z[m], excl_z[m], scale_z[m]
        act_pos[m] = np.tanh((vals - t) / sc)
        act_neg_excess[m] = np.maximum(0.0, np.tanh((vals - ex) / sc))
        exponent = np.clip(-2.5 * (vals - t) / sc, -60.0, 60.0)
        prob_pos[m] = 1.0 / (1.0 + np.exp(exponent))

    res_out: Dict[str, Any] = {
        "Z": Z,
        "act_pos": act_pos,
        "act_neg_excess": act_neg_excess,
        "prob_pos": prob_pos,
        "tau_z": tau_z,
        "excl_z": excl_z,
        "scale_z": scale_z,
        "calibration_df": calibrator["calibration_df"],
    }
    if "qc_artifact_mask" in df_target.columns:
        res_out["qc_artifact_mask"] = (
            pd.Series(df_target["qc_artifact_mask"], copy=False)
            .fillna(False)
            .astype(bool)
            .to_numpy()
        )
    return res_out


def calibrate_markers_from_prior(
    df: pd.DataFrame,
    prior: pd.DataFrame,
    cofactor: float = ARCSINH_COFACTOR,
    spillover_q: float = SPILLOVER_QUANTILE,
    random_state: int = RANDOM_STATE,
    *,
    arcsinh_cofactor: Optional[float] = None,
    seed: Optional[int] = None,
    already_arcsinh: Optional[bool] = None,
) -> Dict[str, Any]:
    """Fit and apply two-regime prior calibration on ``df``."""
    eff_cf = _resolve_cofactor(cofactor, arcsinh_cofactor=arcsinh_cofactor)
    eff_seed = int(random_state if seed is None else seed)
    calibrator = fit_prior_calibrator(
        df,
        prior,
        cofactor=eff_cf,
        spillover_q=spillover_q,
        random_state=eff_seed,
        already_arcsinh=already_arcsinh,
    )
    return apply_prior_calibrator(df, calibrator, already_arcsinh=already_arcsinh)


def assign_unsupervised_core_folds(
    df: pd.DataFrame,
    markers: Optional[Sequence[str]] = None,
    group_col: str = GROUP_COL,
    n_splits: int = N_CV_FOLDS,
    random_state: int = RANDOM_STATE,
    *,
    cv_group_col: Optional[str] = None,
    config: Optional[HITLEnsembleConfig] = None,
    sample_col: Optional[str] = None,
    cofactor: Optional[float] = None,
    arcsinh_cofactor: Optional[float] = None,
    seed: Optional[int] = None,
    already_arcsinh: Optional[bool] = None,
) -> Dict[Any, int]:
    """Partition cores/patient-groups into balanced outer folds using 90th-percentile arcsinh."""
    group_col = _resolve_sample_col(df, group_col=group_col, sample_col=sample_col)
    eff_cv_col = (
        cv_group_col
        if cv_group_col is not None
        else (config.cv_group_col if config is not None else None)
    )
    eff_cf = _resolve_cofactor(cofactor, arcsinh_cofactor=arcsinh_cofactor, config=config)
    random_state = int(random_state if seed is None else seed)
    if markers is None:
        cand = [m for m in DEFAULT_PROTEIN_MARKERS if m in df.columns]
        markers = cand if cand else detect_available_markers(df)
    marker_list = [str(m) for m in markers if str(m) in df.columns]

    eff_groups = build_effective_cv_groups(df, group_col=group_col, cv_group_col=eff_cv_col)
    group_series = pd.Series(eff_groups, index=df.index)
    core_names = list(pd.unique(group_series))
    if len(core_names) <= 1:
        return {c: 0 for c in core_names}

    eff_splits = max(1, min(int(n_splits), len(core_names)))
    if len(core_names) < eff_splits * 2 or not marker_list:
        rng = np.random.RandomState(random_state)
        shuffled = list(core_names)
        rng.shuffle(shuffled)
        return {c: idx % eff_splits for idx, c in enumerate(shuffled)}

    qc_mask = _extract_qc_mask(df)
    if qc_mask is not None and bool((~qc_mask).any()):
        df_q = df.loc[~qc_mask]
        grp_q = group_series.loc[~qc_mask]
    else:
        df_q = df
        grp_q = group_series

    q90_raw = df_q[marker_list].groupby(grp_q).quantile(0.90).reindex(core_names).fillna(0.0)
    eff_already = _resolve_already_transformed(
        df, already_arcsinh=already_arcsinh, config=config
    )
    if _is_already_arcsinh(q90_raw, already_arcsinh=eff_already):
        core_q90 = q90_raw.astype(float)
    else:
        core_q90 = np.arcsinh(q90_raw.clip(lower=0.0).astype(float) / eff_cf)
    core_names = list(core_q90.index)
    n_clusters = min(6, max(1, len(core_names) // eff_splits))
    scaled = StandardScaler().fit_transform(core_q90.to_numpy(dtype=float))
    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=20).fit(scaled)

    rng = np.random.RandomState(random_state)
    core_to_fold: Dict[Any, int] = {}
    counter = 0
    for cl in range(n_clusters):
        cl_cores = [core_names[i] for i in range(len(core_names)) if km.labels_[i] == cl]
        rng.shuffle(cl_cores)
        for c in cl_cores:
            core_to_fold[c] = counter % eff_splits
            counter += 1
    return core_to_fold


def _resolve_eb_marker_sets(
    markers: Sequence[str],
    prior: Optional[pd.DataFrame] = None,
) -> Tuple[List[str], List[str]]:
    """Select reference gain and elevation markers compatible with arbitrary panels."""
    marker_list = list(markers)
    gain_canon = [m for m in _CANONICAL_GAIN_MARKERS if m in marker_list]
    elev_canon = [m for m in _CANONICAL_ELEV_MARKERS if m in marker_list]

    if prior is not None:
        pos_markers = [m for m in marker_list if m in prior.columns and (prior[m] == 1).any()]
    else:
        pos_markers = []

    fallback_markers = pos_markers if pos_markers else marker_list
    gain_markers = gain_canon if len(gain_canon) >= 2 else list(fallback_markers)
    elev_markers = elev_canon if len(elev_canon) >= 2 else list(fallback_markers)
    return gain_markers, elev_markers


def _has_spatial_variation(coords: np.ndarray) -> bool:
    if coords.ndim != 2 or len(coords) < 2:
        return False
    return bool(np.ptp(coords[:, 0]) > 1e-6 or np.ptp(coords[:, 1]) > 1e-6)


def _median_1nn_dist(coords: np.ndarray, core_indices: Dict[Any, np.ndarray]) -> float:
    """Median non-zero nearest-neighbour distance pooled over cores (20.0 when undefined)."""
    nn1_dists: List[np.ndarray] = []
    for pos_rows in core_indices.values():
        c_xy = coords[pos_rows]
        if not np.isfinite(c_xy).all():
            c_xy = c_xy[np.isfinite(c_xy).all(axis=1)]
        if _has_spatial_variation(c_xy):
            d, _ = cKDTree(c_xy).query(c_xy, k=2)
            if np.any(d[:, 1] > 0):
                nn1_dists.append(d[:, 1])
    med = float(np.median(np.concatenate(nn1_dists))) if nn1_dists else 20.0
    return med if med > 1e-6 else 20.0


def _drop_spatial_neighbors(
    cand: np.ndarray,
    pos: np.ndarray,
    coords: np.ndarray,
    core_indices: Dict[Any, np.ndarray],
    r_iso: float,
) -> np.ndarray:
    """Clear *cand* cells lying within ``r_iso`` of a *pos* cell of the same core."""
    out = cand.copy()
    for pos_rows in core_indices.values():
        rows = np.asarray(pos_rows, dtype=int)
        if not np.isfinite(coords[rows]).all():
            rows = rows[np.isfinite(coords[rows]).all(axis=1)]
        p_idx, c_idx = rows[pos[rows]], rows[out[rows]]
        if len(p_idx) == 0 or len(c_idx) == 0:
            continue
        hits = cKDTree(coords[p_idx]).query_ball_point(coords[c_idx], r=r_iso, return_length=True)
        out[c_idx[np.asarray(hits) > 0]] = False
    return out


def _extract_isolated_neg_ctrl_core(
    Z_c: pd.DataFrame,
    coords: np.ndarray,
    markers: Sequence[str],
    tau_z: Dict[str, float],
    neg_ctrls_map: Dict[str, List[str]],
    r_iso: float,
    marker_iqr_z: Optional[Dict[str, float]] = None,
) -> Dict[str, np.ndarray]:
    """Extract arcsinh intensities on spatially isolated internal negative-control cells."""
    n_c = len(Z_c)
    iqr_map = marker_iqr_z or {}
    pos_masks = {
        m: (
            Z_c[m].to_numpy()
            > float(tau_z[m])
            + max(0.10 * max(float(tau_z[m]), 1e-3), 0.15 * float(iqr_map.get(m, 0.0)))
        )
        for m in markers
    }
    all_finite = bool(np.isfinite(coords).all())
    coords_fin = coords if all_finite else coords[np.isfinite(coords).all(axis=1)]
    spatial_ok = _has_spatial_variation(coords_fin) and r_iso > 0.0
    isolated: Dict[str, np.ndarray] = {}

    for m in markers:
        ctrls = neg_ctrls_map.get(m, [])
        if not ctrls:
            continue
        cmask = np.zeros(n_c, dtype=bool)
        for k in ctrls:
            cmask |= pos_masks[k]
        if not cmask.any():
            isolated[m] = np.empty(0, dtype=float)
            continue

        pm = pos_masks[m]
        if not pm.any() or not spatial_ok:
            isolated[m] = Z_c[m].to_numpy()[cmask]
            continue

        if all_finite:
            pm_idx = np.flatnonzero(pm)
            c_idx = np.flatnonzero(cmask)
            pm_tree = cKDTree(coords[pm_idx])
            nbrs = pm_tree.query_ball_point(coords[c_idx], r=r_iso)
            keep = np.array(
                [
                    (len(hits) == 0) or all(pm_idx[h] == ci for h in hits)
                    for ci, hits in zip(c_idx, nbrs)
                ],
                dtype=bool,
            )
            isolated[m] = Z_c[m].to_numpy()[c_idx[keep]]
        else:
            fin = np.isfinite(coords).all(axis=1)
            pm_idx = np.flatnonzero(pm & fin)
            c_idx = np.flatnonzero(cmask & fin)
            if len(pm_idx) == 0 or len(c_idx) == 0:
                isolated[m] = Z_c[m].to_numpy()[cmask]
                continue
            pm_tree = cKDTree(coords[pm_idx])
            nbrs = pm_tree.query_ball_point(coords[c_idx], r=r_iso)
            drop = np.array(
                [
                    len(hits) > 0 and not all(pm_idx[h] == ci for h in hits)
                    for ci, hits in zip(c_idx, nbrs)
                ],
                dtype=bool,
            )
            keep_mask = cmask.copy()
            keep_mask[c_idx[drop]] = False
            isolated[m] = Z_c[m].to_numpy()[keep_mask]
    return isolated


def fit_eb_core_aligner(
    df_fit: pd.DataFrame,
    prior: pd.DataFrame,
    cal_ref: Optional[Dict[str, Any]] = None,
    group_col: str = GROUP_COL,
    *,
    sample_col: Optional[str] = None,
    cofactor: Optional[float] = None,
    arcsinh_cofactor: Optional[float] = None,
    already_arcsinh: Optional[bool] = None,
    config: Optional[HITLEnsembleConfig] = None,
) -> Dict[str, Any]:
    """Fit Composition-Safe Linear-Photon Empirical-Bayes (EB) Core Aligner on ``df_fit``."""
    cfg = config or HITLEnsembleConfig()
    group_col = _resolve_sample_col(df_fit, group_col=group_col, sample_col=sample_col)
    eff_already = _resolve_already_transformed(
        df_fit, already_arcsinh=already_arcsinh, config=cfg
    )
    qc_mask = _extract_qc_mask(df_fit)
    if qc_mask is not None and bool((~qc_mask).any()):
        df_fit = df_fit.loc[~qc_mask]
    eff_cf = _resolve_cofactor(
        cofactor if cofactor is not None else (cal_ref.get("cofactor") if cal_ref else None),
        arcsinh_cofactor=arcsinh_cofactor,
        config=cfg,
    )
    cal_ref = cal_ref or fit_prior_calibrator(
        df_fit,
        prior,
        cofactor=eff_cf,
        spillover_q=cfg.spillover_quantile,
        random_state=cfg.random_state,
        already_arcsinh=eff_already,
        config=cfg,
    )
    markers = list(cal_ref["markers"])
    # Thresholds are bound to the calibrator's (possibly low-range adapted) cofactor.
    cofactor_val = _resolve_cofactor(cal_ref.get("cofactor", eff_cf))
    tau_z = cal_ref["tau_z"]

    pos_sets = {m: set(prior.index[prior[m] == 1]) for m in markers}
    neg_ctrls_map = _symmetric_neg_ctrls(prior, markers)
    raw_parents = cal_ref.get("parents")
    if isinstance(raw_parents, dict):
        parents_map = {
            m: [str(p) for p in raw_parents.get(m, []) if str(p) in markers] for m in markers
        }
    else:
        parents_map = {
            m: [p for p in markers if p != m and pos_sets[m] and pos_sets[m] < pos_sets[p]]
            for m in markers
        }
    host_parents_map: Dict[str, List[str]] = {m: list(parents_map[m]) for m in markers}

    has_coords = "voron_x" in df_fit.columns and "voron_y" in df_fit.columns
    core_indices = (
        df_fit.groupby(group_col, sort=False).indices
        if group_col in df_fit.columns
        else {"Sample_1": np.arange(len(df_fit))}
    )
    median_1nn_dist = (
        _median_1nn_dist(df_fit[["voron_x", "voron_y"]].to_numpy(dtype=float), core_indices)
        if has_coords
        else 20.0
    )
    r_iso = float(cfg.eb_neighbor_radius_mult) * median_1nn_dist

    eff_flag = eff_already if eff_already is not None else cal_ref.get("is_arcsinh")
    Z_fit, is_asinh = _to_arcsinh_frame(df_fit, markers, cofactor_val, already_arcsinh=eff_flag)
    X_lin_fit = (
        cofactor_val * np.sinh(Z_fit.clip(lower=0.0))
        if is_asinh
        else df_fit[markers].clip(lower=0.0).astype(float)
    )
    marker_iqr_z: Dict[str, float] = {}
    for m in markers:
        z_col = Z_fit[m].to_numpy(dtype=float)
        if len(z_col) > 0:
            q25_m, q75_m = np.quantile(z_col, [0.25, 0.75])
            iqr_all = max(0.0, float(q75_m - q25_m))
        else:
            iqr_all = 0.0
        tau_m = max(float(tau_z[m]), 1e-3)
        marker_iqr_z[m] = float(max(iqr_all, 0.15 * tau_m, 1e-3))

    iso_pools: Dict[str, List[np.ndarray]] = {m: [] for m in markers}
    parent_q20_pools: Dict[str, List[float]] = {
        m: [] for m, hosts in host_parents_map.items() if hosts
    }

    for _, pos_rows in core_indices.items():
        Zc = Z_fit.iloc[pos_rows]
        coords = (
            df_fit.iloc[pos_rows][["voron_x", "voron_y"]].to_numpy(dtype=float)
            if has_coords
            else np.zeros((len(pos_rows), 2), dtype=float)
        )
        core_iso = _extract_isolated_neg_ctrl_core(
            Zc, coords, markers, tau_z, neg_ctrls_map, r_iso, marker_iqr_z=marker_iqr_z
        )
        for m, vals in core_iso.items():
            if len(vals) > 0:
                iso_pools[m].append(vals)
        for m, hosts in host_parents_map.items():
            if not hosts:
                continue
            cond_c = np.logical_and.reduce(
                [Zc[p].to_numpy(dtype=float) > float(tau_z[p]) for p in hosts]
            )
            if int(cond_c.sum()) >= 100:
                parent_q20_pools[m].append(
                    float(np.quantile(Zc[m].to_numpy(dtype=float)[cond_c], 0.20))
                )

    mu_ctrl_global: Dict[str, float] = {}
    for m in markers:
        if iso_pools[m]:
            vals = np.concatenate(iso_pools[m])
            q80 = np.quantile(vals, 0.80)
            sub_vals = vals[vals <= q80]
            mu_ctrl_global[m] = float(np.median(sub_vals if len(sub_vals) > 0 else vals))
        else:
            mu_ctrl_global[m] = 0.0

    if group_col in df_fit.columns:
        core_q95_glob = Z_fit.groupby(df_fit[group_col]).quantile(0.95).median().to_dict()
        core_q20_glob = Z_fit.groupby(df_fit[group_col]).quantile(0.20).median().to_dict()
        core_q95_lin_glob = X_lin_fit.groupby(df_fit[group_col]).quantile(0.95).median().to_dict()
        core_q20_lin_glob = X_lin_fit.groupby(df_fit[group_col]).quantile(0.20).median().to_dict()
    else:
        core_q95_glob = Z_fit.quantile(0.95).to_dict()
        core_q20_glob = Z_fit.quantile(0.20).to_dict()
        core_q95_lin_glob = X_lin_fit.quantile(0.95).to_dict()
        core_q20_lin_glob = X_lin_fit.quantile(0.20).to_dict()

    parent_bg_q20: Dict[str, float] = {}
    for m, hosts in host_parents_map.items():
        if not hosts:
            continue
        if not parent_q20_pools[m]:
            cond_glob = np.logical_and.reduce(
                [Z_fit[p].to_numpy(dtype=float) > float(tau_z[p]) for p in hosts]
            )
            sub_glob = Z_fit[m].to_numpy(dtype=float)[cond_glob]
            if len(sub_glob) > 20:
                parent_q20_pools[m].append(float(np.quantile(sub_glob, 0.20)))
        b0_val = (
            float(np.median(parent_q20_pools[m]))
            if parent_q20_pools[m]
            else float(mu_ctrl_global.get(m, 0.0))
        )
        parent_bg_q20[m] = max(0.0, float(b0_val))

    gain_markers, elev_markers = _resolve_eb_marker_sets(markers, prior=prior)

    return {
        "markers": markers,
        "gain_markers": gain_markers,
        "elev_markers": elev_markers,
        "cofactor": cofactor_val,
        "is_arcsinh": bool(is_asinh),
        "tau_z": tau_z,
        "marker_iqr_z": marker_iqr_z,
        "host_parents_map": host_parents_map,
        "parent_bg_q20": parent_bg_q20,
        "neg_ctrls_map": neg_ctrls_map,
        "r_iso": r_iso,
        "median_1nn_dist": median_1nn_dist,
        "mu_ctrl_global": mu_ctrl_global,
        "core_q95_glob": {str(k): float(v) for k, v in core_q95_glob.items()},
        "core_q20_glob": {str(k): float(v) for k, v in core_q20_glob.items()},
        "core_q95_lin_glob": {str(k): float(v) for k, v in core_q95_lin_glob.items()},
        "core_q20_lin_glob": {str(k): float(v) for k, v in core_q20_lin_glob.items()},
        "cal_ref": cal_ref,
    }


def apply_eb_core_aligner(
    df_target: pd.DataFrame,
    aligner: Dict[str, Any],
    group_col: str = GROUP_COL,
    *,
    sample_col: Optional[str] = None,
    cofactor: Optional[float] = None,
    arcsinh_cofactor: Optional[float] = None,
    already_arcsinh: Optional[bool] = None,
    config: Optional[HITLEnsembleConfig] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Apply a fitted Empirical-Bayes core aligner out-of-sample in linear-photon space."""
    cfg = config or HITLEnsembleConfig()
    group_col = _resolve_sample_col(df_target, group_col=group_col, sample_col=sample_col)
    markers = list(aligner["markers"])
    # Fitted backgrounds/thresholds are bound to the aligner's own cofactor.
    stored_cf = aligner.get("cofactor")
    eff_cf = (
        _resolve_cofactor(stored_cf)
        if stored_cf is not None
        else _resolve_cofactor(cofactor, arcsinh_cofactor=arcsinh_cofactor, config=cfg)
    )
    tau_z = aligner["tau_z"]
    neg_ctrls_map = aligner["neg_ctrls_map"]
    r_iso = float(aligner["r_iso"])
    mu_ctrl_global = aligner["mu_ctrl_global"]
    core_q95_glob = aligner["core_q95_glob"]
    core_q20_glob = aligner["core_q20_glob"]
    core_q95_lin_glob = aligner.get("core_q95_lin_glob") or {
        k: float(eff_cf * np.sinh(max(float(v), 0.0))) for k, v in core_q95_glob.items()
    }
    marker_iqr_z: Dict[str, float] = {
        str(k): float(v) for k, v in aligner.get("marker_iqr_z", {}).items()
    }
    cal_ref_stored = aligner.get("cal_ref") or {}
    raw_hosts = aligner.get("host_parents_map")
    if isinstance(raw_hosts, dict):
        host_parents_map: Dict[str, List[str]] = {
            str(m): [str(p) for p in raw_hosts.get(m, []) if str(p) in markers] for m in markers
        }
    else:
        stored_parents = cal_ref_stored.get("parents", {}) if isinstance(cal_ref_stored, dict) else {}
        host_parents_map = {
            str(m): [str(p) for p in stored_parents.get(m, []) if str(p) in markers]
            for m in markers
        }
    parent_bg_q20: Dict[str, float] = {
        str(k): max(0.0, float(v)) for k, v in aligner.get("parent_bg_q20", {}).items()
    }

    default_gain, default_elev = _resolve_eb_marker_sets(markers)
    gain_markers = [m for m in aligner.get("gain_markers", default_gain) if m in markers]
    elev_markers = [m for m in aligner.get("elev_markers", default_elev) if m in markers]

    df_eb = df_target.copy()
    df_eb.attrs = dict(getattr(df_target, "attrs", {}) or {})
    if len(df_eb) == 0:
        raw_empty = {
            f"raw::{m}": np.empty(0, dtype=float)
            for m in markers
            if f"raw::{m}" not in df_eb.columns
        }
        if raw_empty:
            attrs_keep0 = dict(df_eb.attrs)
            df_eb = pd.concat([df_eb, pd.DataFrame(raw_empty, index=df_eb.index)], axis=1)
            df_eb.attrs = attrs_keep0
        empty_diag = pd.DataFrame(
            columns=[
                "file",
                "n_cells",
                "gain",
                "n_elev_ch",
                "n_bg_markers_shifted",
                "bg_shifted_markers",
                "parent_cond_bg_raw",
            ]
        )
        return df_eb, empty_diag

    explicit_flag = _resolve_already_transformed(
        df_target, already_arcsinh=already_arcsinh, config=cfg
    )
    eff_flag = explicit_flag if explicit_flag is not None else aligner.get("is_arcsinh")
    Z_all, target_is_asinh = _to_arcsinh_frame(df_eb, markers, eff_cf, already_arcsinh=eff_flag)

    raw_to_add: Dict[str, np.ndarray] = {}
    for m in markers:
        vals_col = df_eb[m] if target_is_asinh else df_eb[m].clip(lower=0.0)
        raw_col = f"raw::{m}"
        if raw_col not in df_eb.columns:
            raw_to_add[raw_col] = vals_col.to_numpy(dtype=float)
        if not target_is_asinh:
            df_eb[m] = vals_col
    if raw_to_add:
        attrs_keep = dict(df_eb.attrs)
        df_eb = pd.concat([df_eb, pd.DataFrame(raw_to_add, index=df_eb.index)], axis=1)
        df_eb.attrs = attrs_keep

    X_lin_all = (
        eff_cf * np.sinh(Z_all.clip(lower=0.0))
        if target_is_asinh
        else df_eb[markers].clip(lower=0.0).astype(float)
    )

    marker_pos = [df_eb.columns.get_loc(m) for m in markers]
    has_coords = "voron_x" in df_eb.columns and "voron_y" in df_eb.columns
    core_indices = (
        df_eb.groupby(group_col, sort=False).indices
        if group_col in df_eb.columns
        else {"Sample_1": np.arange(len(df_eb))}
    )
    elev_thresh = min(4, max(2, len(elev_markers) - 3)) if len(elev_markers) >= 2 else 1

    qc_mask_target = _extract_qc_mask(df_eb)
    diag_rows: List[Dict[str, Any]] = []
    for c, pos_rows in core_indices.items():
        pos_arr = np.asarray(pos_rows, dtype=int)
        if qc_mask_target is not None:
            clean_pos = pos_arr[~qc_mask_target[pos_arr]]
            stat_rows = clean_pos if len(clean_pos) > 0 else pos_arr
        else:
            stat_rows = pos_arr
        Zc = Z_all.iloc[stat_rows]
        Xc_lin = X_lin_all.iloc[stat_rows]
        Xc_lin_full = X_lin_all.iloc[pos_arr]
        coords = (
            df_eb.iloc[stat_rows][["voron_x", "voron_y"]].to_numpy(dtype=float)
            if has_coords
            else np.zeros((len(stat_rows), 2), dtype=float)
        )
        n_c = len(stat_rows)

        if not marker_iqr_z:
            for m in markers:
                z_col = Z_all[m].to_numpy(dtype=float)
                q25_m, q75_m = np.quantile(z_col, [0.25, 0.75]) if len(z_col) > 0 else (0.0, 0.0)
                tau_m = max(float(tau_z.get(m, 0.0)), 1e-3)
                marker_iqr_z[m] = float(max(q75_m - q25_m, 0.15 * tau_m, 1e-3))

        # Simplex compositional conservation vs global multiplicative illumination shift:
        # lineage enrichment cannot raise q95_lin_c / ref_lin > 1 across all globally abundant
        # compartments simultaneously, whereas true camera exposure shifts every channel.
        unfiltered_lin_ratios: List[float] = []
        unfiltered_ref_lin: List[float] = []
        strict_z_ratios: List[float] = []
        tail_z_ratios: List[float] = []
        for gm in gain_markers:
            q95_lin_c = float(np.quantile(Xc_lin[gm].to_numpy(), 0.95))
            z_gm = Zc[gm].to_numpy()
            q20_z_c, q95_z_c = (float(v) for v in np.quantile(z_gm, [0.20, 0.95]))
            ref_lin = float(core_q95_lin_glob.get(gm, 0.0))
            ref_z = float(core_q95_glob.get(gm, 0.0))
            tau_gm = float(tau_z.get(gm, 0.0))
            if ref_z >= 0.90 * tau_gm and ref_lin > 1e-6:
                unfiltered_lin_ratios.append(q95_lin_c / ref_lin)
                unfiltered_ref_lin.append(ref_lin)
            if ref_z >= 0.90 * tau_gm and q95_z_c >= 0.80 * tau_gm and ref_z > 0.1:
                strict_z_ratios.append(q95_z_c / ref_z)
            if (
                ref_z > 1.0
                and q95_z_c > 0.35
                and (q95_z_c > q20_z_c + 0.25 or q95_z_c >= 0.80 * tau_gm)
            ):
                tail_z_ratios.append(q95_z_c / ref_z)
        present_z_ratios = strict_z_ratios if strict_z_ratios else tail_z_ratios

        min_r = float(cfg.eb_min_core_gain_ratio)
        is_global_overexp = len(unfiltered_lin_ratios) >= 2 and min(unfiltered_lin_ratios) > 1.35
        is_global_underexp = (
            len(unfiltered_lin_ratios) >= 2
            and max(unfiltered_lin_ratios) < 0.75
            and min(unfiltered_ref_lin) > 100.0 * eff_cf
        )
        if is_global_overexp or is_global_underexp:
            med_r = float(np.median(unfiltered_lin_ratios))
            eff_kappa = (
                min(float(cfg.eb_gain_shrinkage_kappa), 40.0)
                if is_global_overexp
                else float(cfg.eb_gain_shrinkage_kappa)
            )
            max_r = 5.0 if is_global_overexp else 1.0
            eb_r = (n_c / (n_c + eff_kappa)) * med_r + (eff_kappa / (n_c + eff_kappa)) * 1.0
            gain = 1.0 / float(np.clip(eb_r, min_r, max_r))
        else:
            med_r = float(np.median(present_z_ratios)) if present_z_ratios else 1.0
            eff_kappa = float(cfg.eb_gain_shrinkage_kappa)
            eb_r = (n_c / (n_c + eff_kappa)) * med_r + (eff_kappa / (n_c + eff_kappa)) * 1.0
            gain = 1.0 / float(np.clip(eb_r, min(min_r, 0.74), 1.0))
        # Same symmetric linear-photon gain in both regimes: decompress, scale, re-compress
        # (never Z * gain, which is a power-law X^gain distortion in linear space).
        Z_g = np.arcsinh((Xc_lin * gain).clip(lower=0.0) / eff_cf)
        X_g = Xc_lin_full * gain
        X_eb = X_g.copy()

        # Isolated negative-control background subtraction in linear space.
        n_elev_ch = 0
        for em in elev_markers:
            z_em = Z_g[em].to_numpy(dtype=float)
            q20_em = float(np.quantile(z_em, 0.20))
            q90_em = float(np.quantile(z_em, 0.90))
            tau_em = max(float(tau_z.get(em, 0.0)), 1e-3)
            iqr_em = min(max(float(marker_iqr_z.get(em, 0.0)), 0.20 * tau_em), 0.75 * tau_em)
            ref_q95_em = max(float(core_q95_glob.get(em, tau_em)), tau_em)
            uni_cap_em = min(tau_em + 1.20 * iqr_em, max(tau_em + 0.35 * iqr_em, 0.85 * ref_q95_em))
            is_uni_high_em = q20_em >= tau_em and q90_em >= uni_cap_em
            elev_delta = min(0.25, max(0.08 * tau_em, 0.12 * iqr_em))
            if not is_uni_high_em and q20_em > float(core_q20_glob.get(em, 0.0)) + elev_delta:
                n_elev_ch += 1

        core_iso = _extract_isolated_neg_ctrl_core(
            Z_g, coords, markers, tau_z, neg_ctrls_map, r_iso, marker_iqr_z=marker_iqr_z
        )
        bg_shifted_markers: List[str] = []
        shifted_b_raw: Dict[str, float] = {}

        for m, iso_vals in core_iso.items():
            n_iso = len(iso_vals)
            if n_iso >= 20:
                # Unimodal-high core shift protection in cofactor-invariant (tau_z, IQR) units.
                z_core_m = Z_g[m].to_numpy(dtype=float)
                tau_m = max(float(tau_z.get(m, 0.0)), 1e-3)
                iqr_unit = min(max(float(marker_iqr_z.get(m, 0.0)), 0.20 * tau_m), 0.75 * tau_m)
                ref_q95_m = max(float(core_q95_glob.get(m, tau_m)), tau_m)
                uni_cap_m = min(
                    tau_m + 1.20 * iqr_unit, max(tau_m + 0.35 * iqr_unit, 0.85 * ref_q95_m)
                )
                q20_core = float(np.quantile(z_core_m, 0.20))
                q90_core = float(np.quantile(z_core_m, 0.90))
                if q20_core >= tau_m and q90_core >= uni_cap_m:
                    continue

                q80 = np.quantile(iso_vals, 0.80)
                sub_iso = iso_vals[iso_vals <= q80]
                loc_med_z = float(np.median(sub_iso if len(sub_iso) > 0 else iso_vals))
                mu_glob = float(mu_ctrl_global.get(m, 0.0))
                z_unit = min(1.0, max(0.5 * tau_m, iqr_unit))
                eff_deadzone = float(cfg.eb_bg_deadzone_z) * z_unit
                eff_max_shift = float(cfg.eb_max_bg_shift_z) * max(z_unit, 0.5 * tau_m)
                if loc_med_z > mu_glob + eff_deadzone:
                    eff_loc_z = min(loc_med_z, mu_glob + eff_max_shift)
                    b_raw = float(
                        (n_iso / (n_iso + cfg.eb_bg_shrinkage_kappa))
                        * (np.sinh(eff_loc_z) - np.sinh(mu_glob + eff_deadzone))
                        * eff_cf
                    )
                    X_eb[m] = np.clip(X_g[m].to_numpy() - b_raw, 0.0, None)
                    shifted_b_raw[m] = b_raw
                    bg_shifted_markers.append(m)

        parent_cond_bg_raw = 0.0
        for m, hosts in host_parents_map.items():
            if not hosts or m not in markers:
                continue
            cond_mask = np.logical_and.reduce(
                [Z_g[p].to_numpy(dtype=float) > float(tau_z[p]) for p in hosts]
            )
            sub_pos = Z_g[m].to_numpy(dtype=float)[cond_mask]
            if len(sub_pos) < 150:
                continue
            q20_p = float(np.quantile(sub_pos, 0.20))
            q90_p = float(np.quantile(sub_pos, 0.90))
            sub_raw = Zc[m].to_numpy(dtype=float)[cond_mask]
            q20_raw_p = float(np.quantile(sub_raw, 0.20))
            q90_raw_p = float(np.quantile(sub_raw, 0.90))
            tau_m = max(float(tau_z[m]), 1e-3)
            iqr_unit = min(max(float(marker_iqr_z.get(m, 0.0)), 0.20 * tau_m), 0.75 * tau_m)
            ref_q95_m = max(float(core_q95_glob.get(m, tau_m)), tau_m)
            base_uni_cap = min(
                tau_m + 1.20 * iqr_unit, max(tau_m + 0.35 * iqr_unit, 0.85 * ref_q95_m)
            )
            uni_cap_m = max(base_uni_cap, min(3.55, 1.65 * tau_m))
            b0_m = max(0.0, float(parent_bg_q20.get(m, mu_ctrl_global.get(m, 0.0))))
            deadzone_m = min(0.25, max(0.08 * tau_m, 0.12 * iqr_unit))
            q20_floor_m = min(1.60, max(0.55 * tau_m, tau_m - 0.65 * iqr_unit))
            span_cap_m = max(min(1.35, 0.65 * tau_m), 1.35 * iqr_unit)
            host_self_elev = q20_raw_p > b0_m + max(3.0 * deadzone_m, 0.55 * tau_m)
            if not (n_elev_ch >= elev_thresh or host_self_elev):
                continue
            if (
                q20_p > q20_floor_m
                and min(q90_p, q90_raw_p) < uni_cap_m
                and min(q90_p - q20_p, q90_raw_p - q20_raw_p) < span_cap_m
                and q20_p > b0_m + deadzone_m
            ):
                z_unit = min(1.0, max(0.5 * tau_m, iqr_unit))
                max_shift_m = max(float(cfg.eb_max_bg_shift_z) * z_unit, iqr_unit)
                eff_m_z = min(q20_p, b0_m + max_shift_m)
                if eff_m_z > b0_m + deadzone_m:
                    b_cond = max(
                        0.0,
                        float(
                            (len(sub_pos) / (len(sub_pos) + 150.0))
                            * (np.sinh(eff_m_z) - np.sinh(b0_m + deadzone_m))
                            * eff_cf
                        ),
                    )
                    if b_cond > shifted_b_raw.get(m, 0.0):
                        X_eb[m] = np.clip(X_g[m].to_numpy() - b_cond, 0.0, None)
                        shifted_b_raw[m] = b_cond
                        parent_cond_bg_raw = max(parent_cond_bg_raw, b_cond)
                        tag = f"{m}({'+'.join(hosts)}+)"
                        if m not in bg_shifted_markers and tag not in bg_shifted_markers:
                            bg_shifted_markers.append(tag)

        out_block = (
            np.arcsinh(X_eb[markers].clip(lower=0.0).to_numpy() / eff_cf)
            if target_is_asinh
            else X_eb[markers].to_numpy()
        )
        df_eb.iloc[pos_arr, marker_pos] = out_block
        diag_rows.append(
            {
                "file": str(c),
                "n_cells": int(len(pos_arr)),
                "gain": round(gain, 4),
                "n_elev_ch": int(n_elev_ch),
                "n_bg_markers_shifted": int(len(bg_shifted_markers)),
                "bg_shifted_markers": (
                    ",".join(bg_shifted_markers) if bg_shifted_markers else "none"
                ),
                "parent_cond_bg_raw": round(parent_cond_bg_raw, 3),
            }
        )

    return df_eb, pd.DataFrame(diag_rows)


def compute_prior_similarity_scores(
    cal_result: Dict[str, Any],
    prior: pd.DataFrame,
    lambda_excl: float = SOFT_EXCLUSION_WEIGHT,
    conflict_thresh: Optional[float] = CONFLICT_VIOLATION_THRESHOLD,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute magnitude-aware conjunctive prior scores gated by positivity and conflict gate.

    ``score_c = s_pos * (1 - lambda_excl * s_neg)`` with ``s_pos`` the mean rectified positive
    activation times the weakest-marker posterior over ``M+(c)`` (no single-marker cosine bias)
    and ``s_neg`` the maximal forbidden-marker excess over ``M-(c)``. Umbrella/residual parents
    and wildcard-dominated classes are then cleared where a more specific class is confirmed.
    """
    Z = cal_result["Z"]
    act_pos = cal_result["act_pos"]
    act_neg_excess = cal_result["act_neg_excess"]
    prob_pos = cal_result["prob_pos"]
    tau_z = cal_result["tau_z"]
    excl_z = cal_result["excl_z"]
    scale_z = cal_result["scale_z"]

    avail = set(Z.columns)
    n_cells = len(Z)
    scores: Dict[Any, np.ndarray] = {}
    conj_valid: Dict[Any, np.ndarray] = {}
    pos_sets_ct: Dict[Any, List[str]] = {}
    neg_sets_ct: Dict[Any, set] = {}
    pos_ok_map: Dict[Any, np.ndarray] = {}
    no_viol_map: Dict[Any, np.ndarray] = {}
    exceed_mean_map: Dict[Any, np.ndarray] = {}
    exceed_min_map: Dict[Any, np.ndarray] = {}

    def _all_pos(ms: Sequence[str]) -> np.ndarray:
        cols = list(ms)
        thr = np.array([tau_z[m] for m in cols], dtype=float)
        return (Z[cols].to_numpy(dtype=float) >= thr[None, :]).all(axis=1)

    hierarchy = _infer_prior_hierarchy(prior)
    for ct in prior.index:
        sig = prior.loc[ct]
        pos_m = [m for m in sig[sig == 1].index.tolist() if m in avail]
        neg_m = [m for m in sig[sig == 0].index.tolist() if m in avail]
        pos_sets_ct[ct] = pos_m
        neg_sets_ct[ct] = set(neg_m)
        pos_ok_map[ct] = _all_pos(pos_m) if pos_m else np.zeros(n_cells, dtype=bool)
        if pos_m:
            ex_cols = np.column_stack(
                [(Z[m].to_numpy(dtype=float) - tau_z[m]) / max(scale_z[m], 1e-6) for m in pos_m]
            )
            exceed_mean_map[ct] = ex_cols.mean(axis=1)
            exceed_min_map[ct] = ex_cols.min(axis=1)
        else:
            exceed_mean_map[ct] = np.zeros(n_cells, dtype=float)
            exceed_min_map[ct] = np.zeros(n_cells, dtype=float)

    parent_confirmed: Dict[Any, np.ndarray] = {
        ct: pos_ok_map[ct].copy() for ct in prior.index
    }
    for ct_child, parent_list in hierarchy.items():
        for ct_p in parent_list:
            parent_confirmed[ct_child] &= pos_ok_map[ct_p]

    pos_owners: Dict[str, List[Any]] = {
        m: [ct for ct in prior.index if m in pos_sets_ct[ct]] for m in avail
    }

    for ct in prior.index:
        pos_m = pos_sets_ct[ct]
        neg_m = list(neg_sets_ct[ct])
        if not pos_m:
            scores[ct] = np.zeros(n_cells, dtype=float)
            conj_valid[ct] = np.zeros(n_cells, dtype=bool)
            no_viol_map[ct] = np.zeros(n_cells, dtype=bool)
            continue

        s_pos = (
            np.clip(act_pos[pos_m].to_numpy(dtype=float), 0.0, None).mean(axis=1)
            * prob_pos[pos_m].min(axis=1).to_numpy(dtype=float)
        )
        s_neg = (
            act_neg_excess[neg_m].to_numpy(dtype=float).max(axis=1)
            if neg_m
            else np.zeros(n_cells, dtype=float)
        )
        scores[ct] = s_pos * (1.0 - lambda_excl * s_neg)
        pos_ok = pos_ok_map[ct]
        if neg_m and conflict_thresh is not None:
            viol_cols: List[np.ndarray] = []
            for m in neg_m:
                v_m = (Z[m].to_numpy(dtype=float) - excl_z[m]) / max(scale_z[m], 1e-6)
                owners = [o for o in pos_owners.get(m, ()) if o != ct]
                if owners and all(
                    any(bool(set(pos_sets_ct[p]) & neg_sets_ct[ct]) for p in hierarchy.get(o, ()))
                    for o in owners
                ):
                    backed = np.zeros(n_cells, dtype=bool)
                    for o in owners:
                        backed |= parent_confirmed[o]
                    v_m = np.where(backed, v_m, -np.inf)
                viol_cols.append(v_m)
            max_viol = np.column_stack(viol_cols).max(axis=1)
            no_viol = max_viol <= conflict_thresh
            conj_valid[ct] = pos_ok & no_viol
            no_viol_map[ct] = no_viol
        else:
            conj_valid[ct] = pos_ok
            no_viol_map[ct] = np.ones(n_cells, dtype=bool)

    def _clear(target: Any, mask: np.ndarray, evidence: Sequence[str]) -> None:
        if not np.any(mask):
            return
        min_prob = prob_pos[list(evidence)].min(axis=1).to_numpy(dtype=float)
        scores[target] = np.where(mask, scores[target] * (1.0 - min_prob), scores[target])
        conj_valid[target] = conj_valid[target] & ~mask

    # Residual/umbrella complement P(p \ c) = P(p)(1 - P(c | p)): clear the parent as soon as the
    # differentiating child markers D = M+(c) - M+(p) cross tau and the child is not violated.
    for ct_child, parent_list in hierarchy.items():
        for ct_parent in parent_list:
            diff = [m for m in pos_sets_ct[ct_child] if m not in pos_sets_ct[ct_parent]]
            if diff:
                _clear(ct_parent, _all_pos(diff) & no_viol_map[ct_child], diff)

    # Umbrella compartment dominance: when an umbrella child's implicit umbrella marker is truly
    # absent (< 0.65 * tau) while a mutually-exclusive non-umbrella lineage is strongly positive
    # above its lateral spillover anchor, the non-umbrella compartment dominates.
    above_spill_map: Dict[str, np.ndarray] = {
        m: Z[m].to_numpy(dtype=float)
        >= max(float(excl_z[m]) + 0.30 * float(scale_z[m]), float(tau_z[m]) + 0.45 * float(scale_z[m]))
        for m in avail
    }
    umb_absent_map: Dict[str, np.ndarray] = {
        m: Z[m].to_numpy(dtype=float) < 0.50 * float(tau_z[m]) for m in avail
    }
    for ct_child, parent_list in hierarchy.items():
        pos_c = set(pos_sets_ct[ct_child])
        if not pos_c:
            continue
        for ct_umb in parent_list:
            umb_only = [m for m in pos_sets_ct[ct_umb] if m not in pos_c]
            if not umb_only:
                continue
            umb_abs = np.logical_and.reduce([umb_absent_map[m] for m in umb_only])
            for ct_non in prior.index:
                pos_non = pos_sets_ct[ct_non]
                if (
                    ct_non == ct_child
                    or not pos_non
                    or not (set(umb_only) <= neg_sets_ct[ct_non])
                    or not (set(pos_non) <= (neg_sets_ct[ct_umb] & neg_sets_ct[ct_child]))
                ):
                    continue
                strong_non = np.logical_and.reduce([above_spill_map[m] for m in pos_non])
                dom_umb = (
                    strong_non
                    & no_viol_map[ct_non]
                    & umb_abs
                    & (exceed_mean_map[ct_non] >= 0.80 * exceed_mean_map[ct_child])
                )
                _clear(ct_child, dom_umb, pos_non)

    # Asymmetric wildcard co-expression: A tolerates B's markers (NaN) while B forbids A's (0),
    # so a cell expressing both resolves to A (e.g. CD68+ CD11c+ -> macrophage, not DC).
    for ct_a in prior.index:
        pos_a = pos_sets_ct[ct_a]
        if not pos_a:
            continue
        unk_a = {m for m in avail if pd.isna(prior.loc[ct_a, m])}
        for ct_b in prior.index:
            pos_b = pos_sets_ct[ct_b]
            if ct_b == ct_a or not pos_b:
                continue
            if set(pos_b) <= unk_a and set(pos_a) <= neg_sets_ct[ct_b]:
                both = list(dict.fromkeys([*pos_a, *pos_b]))
                _clear(ct_b, _all_pos(both) & no_viol_map[ct_a], pos_a)

    # Symmetric mutually-exclusive co-expression dominance: multi-marker conjunctive classes
    # dominate 1-marker spillover siblings, and stronger calibrated exceedance dominates equal-rank
    # spillover ties so doublets/bleed never contaminate subordinate training seeds.
    for ct_a in prior.index:
        pos_a = pos_sets_ct[ct_a]
        if not pos_a:
            continue
        for ct_b in prior.index:
            pos_b = pos_sets_ct[ct_b]
            if (
                ct_b == ct_a
                or not pos_b
                or not (set(pos_a) <= neg_sets_ct[ct_b] and set(pos_b) <= neg_sets_ct[ct_a])
            ):
                continue
            forbids_umb = any(
                bool(set(pos_sets_ct[p]) & neg_sets_ct[ct_b]) for p in hierarchy.get(ct_a, ())
            )
            ok_a = parent_confirmed[ct_a] if forbids_umb else pos_ok_map[ct_a]
            co_pos = ok_a & no_viol_map[ct_a] & pos_ok_map[ct_b]
            if not np.any(co_pos):
                continue
            if len(pos_a) > len(pos_b):
                dom = co_pos & (exceed_min_map[ct_a] >= 0.20) & (
                    exceed_mean_map[ct_a] >= 0.50 * exceed_mean_map[ct_b]
                )
                _clear(ct_b, dom, pos_a)
            elif len(pos_a) == len(pos_b):
                dom = co_pos & (exceed_mean_map[ct_a] > exceed_mean_map[ct_b] + 0.25)
                _clear(ct_b, dom, pos_a)

    return pd.DataFrame(scores, index=Z.index), pd.DataFrame(conj_valid, index=Z.index)


def _select_stratified_candidates(
    cand: pd.Series,
    cand_idx: pd.Index,
    Z: pd.DataFrame,
    pos_m: Sequence[str],
    target_n: int,
    n_intensity_bins: int,
    rng: np.random.RandomState,
) -> pd.Index:
    """Stratified intensity-bin sampling with safe duplicate/empty-bin fallbacks."""
    if not pos_m:
        return cand.nlargest(target_n).index

    p_str = Z.loc[cand_idx, list(pos_m)].mean(axis=1)
    try:
        bins = pd.qcut(
            p_str.rank(method="first"),
            q=min(n_intensity_bins, len(cand_idx)),
            labels=False,
            duplicates="drop",
        )
    except ValueError:
        return cand.nlargest(target_n).index

    if bins is None or bins.isna().all():
        return cand.nlargest(target_n).index

    unique_bins = sorted(int(b) for b in bins.dropna().unique())
    if not unique_bins:
        return cand.nlargest(target_n).index

    per_bin = max(1, target_n // len(unique_bins))
    chosen: List[Any] = []
    for b in unique_bins:
        b_idx = cand_idx[(bins == b).to_numpy()]
        if len(b_idx) == 0:
            continue
        pool_n = min(len(b_idx), max(per_bin, int(0.85 * len(b_idx))))
        top_pool = cand.loc[b_idx].nlargest(pool_n).index
        pick_n = min(per_bin, len(top_pool))
        if pick_n > 0:
            pick = rng.choice(top_pool, size=pick_n, replace=False)
            chosen.extend(pick.tolist())

    if len(chosen) < target_n:
        remaining = cand_idx.difference(pd.Index(chosen))
        if len(remaining) > 0:
            extra = cand.loc[remaining].nlargest(target_n - len(chosen)).index
            chosen.extend(extra.tolist())

    return pd.Index(sorted(chosen[:target_n]))


def select_high_confidence_cells(
    scores_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    prior: pd.DataFrame,
    cal_result: Optional[Dict[str, Any]] = None,
    top_percentile: int = COSINE_SIM_TOP_PERCENTILE,
    min_margin: float = MIN_SIMILARITY_MARGIN,
    min_cells: int = MIN_CELLS_PER_TYPE,
    min_rare_boost: int = MIN_CELLS_RARE_BOOST,
    n_intensity_bins: int = 5,
    random_state: int = RANDOM_STATE,
    *,
    qc_artifact_mask: Optional[Union[pd.Series, np.ndarray]] = None,
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Select unambiguous, conjunctively valid high-confidence seeds per phenotype."""
    if len(scores_df) == 0 or scores_df.shape[1] == 0:
        empty_obj = pd.Series(index=scores_df.index, dtype=object)
        empty_flt = pd.Series(index=scores_df.index, dtype=float)
        empty_bool = pd.Series(index=scores_df.index, dtype=bool)
        return empty_obj, empty_flt, empty_obj, empty_bool

    vals_mat = scores_df.to_numpy(dtype=float)
    if vals_mat.shape[1] >= 2:
        part = np.partition(vals_mat, -2, axis=1)
        margin = pd.Series(part[:, -1] - part[:, -2], index=scores_df.index)
    else:
        margin = pd.Series(vals_mat[:, 0], index=scores_df.index)

    best_type = scores_df.idxmax(axis=1)
    best_is_valid = valid_df.to_numpy()[
        np.arange(len(scores_df)), scores_df.columns.get_indexer(best_type)
    ].copy()

    eff_qc = qc_artifact_mask
    if eff_qc is None and cal_result is not None:
        eff_qc = cal_result.get("qc_artifact_mask")
    if eff_qc is not None and len(eff_qc) == len(scores_df):
        qc_arr = pd.Series(eff_qc, copy=False).fillna(False).astype(bool).to_numpy()
        best_is_valid &= ~qc_arr

    rng = np.random.RandomState(random_state)
    Z = cal_result["Z"] if cal_result is not None else None
    hc_labels = pd.Series(index=scores_df.index, dtype=object)

    for ct in prior.index:
        mask_ct = (best_type.to_numpy() == ct) & best_is_valid & (margin.to_numpy() >= min_margin)
        cand = scores_df.loc[mask_ct, ct]
        cand_idx = cand.index
        if len(cand_idx) == 0:
            continue

        pct_n = int(round((top_percentile / 100.0) * len(cand_idx)))
        is_large_rare_boost = len(scores_df) >= 2000 and min_cells > pct_n
        if is_large_rare_boost and len(cand_idx) < int(2.5 * min_cells):
            target_n = max(pct_n, min(min_rare_boost, len(cand_idx)))
            hc_labels.loc[cand.nlargest(target_n).index] = ct
            continue
        if is_large_rare_boost:
            floor_n = min(min_rare_boost, len(cand_idx))
            score_floor = max(0.35, float(cand.quantile(0.50)))
            pure_mask = (cand >= score_floor) & (margin.loc[cand_idx] >= min_margin * 1.25)
            pure_idx = cand_idx[pure_mask.to_numpy()]
            if len(pure_idx) < floor_n:
                rem_idx = cand_idx.difference(pure_idx)
                extra = cand.loc[rem_idx].nlargest(floor_n - len(pure_idx)).index
                work_idx = cand_idx[cand_idx.isin(pure_idx.union(extra))]
                target_n = len(work_idx)
            else:
                work_idx = pure_idx
                target_n = min(min_cells, len(work_idx))
            work_cand = cand.loc[work_idx]
        else:
            work_idx = cand_idx
            work_cand = cand
            target_n = max(pct_n, min(min_cells, len(cand_idx)))

        if len(work_idx) <= target_n:
            sel_idx = work_idx
        elif Z is not None:
            pos_m = [
                m for m in prior.loc[ct][prior.loc[ct] == 1].index.tolist() if m in Z.columns
            ]
            sel_idx = _select_stratified_candidates(
                work_cand, work_idx, Z, pos_m, target_n, n_intensity_bins, rng
            )
        elif is_large_rare_boost:
            sel_idx = work_cand.nlargest(target_n).index
        else:
            thresh = np.percentile(cand, 100 - top_percentile)
            sel = cand[cand >= thresh]
            if len(sel) < min_cells and len(cand) >= min_rare_boost:
                sel = cand.nlargest(min(min_cells, len(cand)))
            elif len(sel) < min_rare_boost and len(cand) >= 10:
                sel = cand.nlargest(min(min_rare_boost, len(cand)))
            sel_idx = sel.index

        hc_labels.loc[sel_idx] = ct

    return hc_labels, margin, best_type, pd.Series(best_is_valid, index=scores_df.index)


def build_leakfree_outer_cv_splits(
    df_full: pd.DataFrame,
    prior: pd.DataFrame,
    group_col: str = GROUP_COL,
    n_splits: int = N_CV_FOLDS,
    random_state: int = RANDOM_STATE,
    *,
    cv_group_col: Optional[str] = None,
    sample_col: Optional[str] = None,
    seed: Optional[int] = None,
    enable_eb_alignment: bool = True,
    config: Optional[HITLEnsembleConfig] = None,
) -> Tuple[List[Dict[str, Any]], Dict[Any, int]]:
    """Construct leak-free outer core/patient-grouped CV splits with per-fold Stage 1 fitting."""
    cfg = config or HITLEnsembleConfig()
    group_col = _resolve_sample_col(df_full, group_col=group_col, sample_col=sample_col)
    eff_cv_col = cv_group_col if cv_group_col is not None else cfg.cv_group_col
    random_state = int(random_state if seed is None else seed)
    markers = [str(m) for m in prior.columns if str(m) in df_full.columns]
    eff_groups = build_effective_cv_groups(
        df_full, group_col=group_col, cv_group_col=eff_cv_col
    )
    n_groups = int(len(pd.unique(eff_groups))) if len(df_full) > 0 else 0

    if n_groups >= 2:
        eff_splits = max(2, min(int(n_splits), n_groups))
        core_to_fold = assign_unsupervised_core_folds(
            df_full,
            markers=markers,
            group_col=group_col,
            n_splits=eff_splits,
            random_state=random_state,
            cv_group_col=eff_cv_col,
            config=cfg,
        )
        fold_series = pd.Series(eff_groups, index=df_full.index).map(core_to_fold)
    else:
        eff_splits = max(2, min(int(n_splits), max(2, len(df_full) // 50)))
        if len(df_full) < eff_splits * 2:
            return [], ({eff_groups[0]: 0} if len(eff_groups) > 0 else {})
        skf = StratifiedKFold(n_splits=eff_splits, shuffle=True, random_state=random_state)
        dummy_y = np.zeros(len(df_full), dtype=int)
        fold_arr = np.zeros(len(df_full), dtype=int)
        for fold_idx, (_, te_idx) in enumerate(skf.split(df_full, dummy_y)):
            fold_arr[te_idx] = fold_idx
        fold_series = pd.Series(fold_arr, index=df_full.index)
        core_to_fold = {}

    splits: List[Dict[str, Any]] = []
    for fold_idx in range(eff_splits):
        te_mask = (fold_series == fold_idx).to_numpy()
        if te_mask.sum() == 0 or (~te_mask).sum() == 0:
            continue

        df_tr_cores = df_full.loc[~te_mask].copy()
        df_te_cores = df_full.loc[te_mask].copy()

        cal_tr_ref = fit_prior_calibrator(
            df_tr_cores,
            prior,
            cofactor=cfg.arcsinh_cofactor,
            spillover_q=cfg.spillover_quantile,
            random_state=random_state + fold_idx,
            config=cfg,
        )
        if enable_eb_alignment:
            eb_aligner = fit_eb_core_aligner(
                df_tr_cores, prior, cal_ref=cal_tr_ref, group_col=group_col, config=cfg
            )
            df_tr_eb, _ = apply_eb_core_aligner(
                df_tr_cores, eb_aligner, group_col=group_col, config=cfg
            )
            df_te_eb, _ = apply_eb_core_aligner(
                df_te_cores, eb_aligner, group_col=group_col, config=cfg
            )
        else:
            eb_aligner = None
            df_tr_eb = df_tr_cores.copy()
            df_te_eb = df_te_cores.copy()

        cal_tr = apply_prior_calibrator(df_tr_eb, cal_tr_ref)
        scores_tr, valid_tr = compute_prior_similarity_scores(
            cal_tr,
            prior,
            lambda_excl=cfg.soft_exclusion_weight,
            conflict_thresh=cfg.conflict_violation_threshold,
        )
        hc_tr_labels, _, _, _ = select_high_confidence_cells(
            scores_tr,
            valid_tr,
            prior,
            cal_result=cal_tr,
            top_percentile=cfg.cosine_sim_top_percentile,
            min_margin=cfg.min_similarity_margin,
            min_cells=cfg.min_cells_per_type,
            min_rare_boost=cfg.min_cells_rare_boost,
            n_intensity_bins=cfg.n_intensity_bins,
            random_state=random_state + fold_idx,
        )
        hc_tr_df = df_tr_eb.loc[hc_tr_labels.notna()].copy()
        hc_tr_df["hc_label"] = hc_tr_labels.dropna()

        cal_te = apply_prior_calibrator(df_te_eb, cal_tr_ref)
        scores_te, valid_te = compute_prior_similarity_scores(
            cal_te,
            prior,
            lambda_excl=cfg.soft_exclusion_weight,
            conflict_thresh=cfg.conflict_violation_threshold,
        )
        hc_te_labels, _, _, _ = select_high_confidence_cells(
            scores_te,
            valid_te,
            prior,
            cal_result=cal_te,
            top_percentile=cfg.cosine_sim_top_percentile,
            min_margin=cfg.min_similarity_margin,
            min_cells=cfg.min_cells_per_type,
            min_rare_boost=cfg.min_cells_rare_boost,
            n_intensity_bins=cfg.n_intensity_bins,
            random_state=random_state + fold_idx,
        )
        hc_te_df = df_te_eb.loc[hc_te_labels.notna()].copy()
        hc_te_df["hc_label"] = hc_te_labels.dropna()

        splits.append(
            {
                "fold": fold_idx,
                "train_cores": (
                    sorted(df_tr_cores[group_col].astype(str).unique())
                    if group_col in df_tr_cores.columns
                    else []
                ),
                "test_cores": (
                    sorted(df_te_cores[group_col].astype(str).unique())
                    if group_col in df_te_cores.columns
                    else []
                ),
                "train_groups": sorted(str(x) for x in pd.unique(eff_groups[~te_mask])),
                "test_groups": sorted(str(x) for x in pd.unique(eff_groups[te_mask])),
                "calibrator": cal_tr_ref,
                "eb_aligner": eb_aligner,
                "hc_train_df": hc_tr_df,
                "hc_test_df": hc_te_df,
                "df_test_cores": df_te_eb,
            }
        )
    return splits, core_to_fold


def is_derived_prior_feature(col_name: str) -> bool:
    """Return True if ``col_name`` is a calibrated prior-derived model feature."""
    s = str(col_name)
    return s.startswith(("prior_z::", "prior_prob::", "prior_sim::")) or s in (
        "prior_sim_margin",
        "prior_max_ratio",
    )


def compute_prior_derived_features(
    df: pd.DataFrame,
    prior: Optional[pd.DataFrame],
    cal_thresh_df: Optional[pd.DataFrame],
    *,
    cofactor: float = ARCSINH_COFACTOR,
    arcsinh_cofactor: Optional[float] = None,
    lambda_excl: float = SOFT_EXCLUSION_WEIGHT,
    conflict_thresh: Optional[float] = CONFLICT_VIOLATION_THRESHOLD,
    cal_result: Optional[Dict[str, Any]] = None,
    scores_df: Optional[pd.DataFrame] = None,
    already_arcsinh: Optional[bool] = None,
) -> Tuple[Dict[str, np.ndarray], List[str]]:
    """Compute calibrated prior-derived features deterministically from prior calibration."""
    eff_cf = _resolve_cofactor(cofactor, arcsinh_cofactor=arcsinh_cofactor)
    cofactor = eff_cf
    if (
        prior is None
        or prior.empty
        or cal_thresh_df is None
        or cal_thresh_df.empty
        or "marker" not in cal_thresh_df.columns
    ):
        return {}, []

    cal_idx_df = cal_thresh_df.drop_duplicates(subset=["marker"], keep="last").copy()
    eff_cf = extract_cal_cofactor(cal_thresh_df) or eff_cf
    cal_idx_df["marker"] = cal_idx_df["marker"].astype(str)
    cal_idx_df = cal_idx_df.set_index("marker")
    p_markers = [
        str(m) for m in prior.columns if str(m) in cal_idx_df.index and str(m) in df.columns
    ]
    if not p_markers:
        return {}, []

    ct_list = list(prior.index)
    ordered_cols = (
        [f"prior_z::{m}" for m in p_markers]
        + [f"prior_prob::{m}" for m in p_markers]
        + [f"prior_sim::{ct}" for ct in ct_list]
        + ["prior_sim_margin", "prior_max_ratio"]
    )
    if len(df) == 0:
        return {col: np.empty(0, dtype=float) for col in ordered_cols}, ordered_cols

    if cal_result is None:
        eff_asinh = already_arcsinh
        if eff_asinh is None:
            eff_asinh = extract_cal_is_arcsinh(cal_thresh_df)
        cal_dict = {
            "markers": p_markers,
            "cofactor": float(eff_cf),
            "is_arcsinh": eff_asinh,
            "tau_z": cal_idx_df.loc[p_markers, "final_pos_threshold_z"].to_dict(),
            "excl_z": cal_idx_df.loc[p_markers, "soft_excl_anchor_z"].to_dict(),
            "scale_z": cal_idx_df.loc[p_markers, "scale_z"].to_dict(),
            "calibration_df": cal_thresh_df,
        }
        cal_res = apply_prior_calibrator(df, cal_dict, already_arcsinh=eff_asinh)
    else:
        cal_res = cal_result

    if scores_df is None:
        p_scores_df, _ = compute_prior_similarity_scores(
            cal_res,
            prior,
            lambda_excl=lambda_excl,
            conflict_thresh=conflict_thresh,
        )
    else:
        p_scores_df = scores_df

    Z = cal_res["Z"]
    tau_z = cal_res["tau_z"]
    scale_z = cal_res["scale_z"]
    prob_pos = cal_res["prob_pos"]

    derived: Dict[str, np.ndarray] = {}
    for m in p_markers:
        z_vals = Z[m].to_numpy(dtype=float)
        derived[f"prior_z::{m}"] = (z_vals - float(tau_z[m])) / max(float(scale_z[m]), 1e-6)
    for m in p_markers:
        derived[f"prior_prob::{m}"] = prob_pos[m].to_numpy(dtype=float)
    for ct in ct_list:
        derived[f"prior_sim::{ct}"] = p_scores_df[ct].to_numpy(dtype=float)

    p_vals = p_scores_df[ct_list].to_numpy(dtype=float) if ct_list else np.empty((len(df), 0))
    if p_vals.shape[1] >= 2:
        p_part = np.partition(p_vals, -2, axis=1)
        derived["prior_sim_margin"] = p_part[:, -1] - p_part[:, -2]
    elif p_vals.shape[1] == 1:
        derived["prior_sim_margin"] = p_vals[:, 0]
    else:
        derived["prior_sim_margin"] = np.zeros(len(df), dtype=float)

    tau_vec = np.array([max(float(tau_z[m]), 1e-6) for m in p_markers], dtype=float)
    z_mat = Z[p_markers].to_numpy(dtype=float)
    derived["prior_max_ratio"] = np.max(z_mat / tau_vec[None, :], axis=1)
    return derived, ordered_cols


def run_stage1_seed_selection(
    df_raw: pd.DataFrame,
    prior: pd.DataFrame,
    *,
    config: Optional[HITLEnsembleConfig] = None,
    enable_eb_alignment: bool = True,
    functional_markers: Optional[Sequence[str]] = None,
    build_adata: bool = True,
    sample_col: Optional[str] = None,
    group_col: Optional[str] = None,
    arcsinh_cofactor: Optional[float] = None,
    cofactor: Optional[float] = None,
    random_state: Optional[int] = None,
    seed: Optional[int] = None,
    already_arcsinh: Optional[bool] = None,
) -> Stage1Result:
    """Execute end-to-end Stage 1 calibration, optional EB core alignment, and seed selection."""
    cfg = config or HITLEnsembleConfig()
    eff_group_col = _resolve_sample_col(df_raw, group_col=group_col, sample_col=sample_col)
    eff_cf = _resolve_cofactor(cofactor, arcsinh_cofactor=arcsinh_cofactor, config=cfg)
    eff_seed = int(
        seed
        if seed is not None
        else (random_state if random_state is not None else cfg.random_state)
    )
    prior_clean = prior.copy()
    pheno_markers = [str(m) for m in prior_clean.columns]

    if functional_markers is None:
        avail = detect_available_markers(df_raw)
        roles = classify_default_channel_roles(avail)
        func_markers = [
            m for m in avail if roles.get(m) == "functional_state" and m not in pheno_markers
        ]
    else:
        func_markers = [str(m) for m in functional_markers if str(m) not in pheno_markers]

    requested_markers = list(dict.fromkeys([*pheno_markers, *func_markers]))
    extra_pt = [cfg.cv_group_col] if cfg.cv_group_col else None
    req_sample_col = sample_col if sample_col is not None else group_col
    if req_sample_col is not None and req_sample_col not in df_raw.columns:
        req_sample_col = None
    # Filter functional markers to ones actually resolvable in df_raw
    df_clean, _ = prepare_cohort_dataframe(
        df_raw,
        markers=pheno_markers,
        sample_col=req_sample_col,
        include_morphology=cfg.include_morphology,
        extra_passthrough_cols=extra_pt,
    )
    resolved_func: List[str] = []
    if func_markers:
        try:
            df_with_func, _ = prepare_cohort_dataframe(
                df_raw,
                markers=requested_markers,
                sample_col=req_sample_col,
                include_morphology=cfg.include_morphology,
                extra_passthrough_cols=extra_pt,
            )
            df_clean = df_with_func
            resolved_func = [m for m in func_markers if m in df_clean.columns]
        except ValueError:
            resolved_func = []
    raw_attrs = getattr(df_raw, "attrs", None) or {}
    for attr_k in ("intensity_scale", "input_already_transformed"):
        if attr_k in raw_attrs and raw_attrs[attr_k] is not None:
            df_clean.attrs.setdefault(attr_k, raw_attrs[attr_k])
    eff_already = _resolve_already_transformed(
        df_raw, already_arcsinh=already_arcsinh, config=cfg
    )
    eff_group_col = _resolve_sample_col(df_clean, group_col=group_col, sample_col=sample_col)

    cal_ref = fit_prior_calibrator(
        df_clean,
        prior_clean,
        cofactor=eff_cf,
        spillover_q=cfg.spillover_quantile,
        random_state=eff_seed,
        already_arcsinh=eff_already,
        config=cfg,
    )
    eff_cf = float(cal_ref["cofactor"])

    if enable_eb_alignment and cfg.enable_eb_alignment:
        eb_aligner: Optional[Dict[str, Any]] = fit_eb_core_aligner(
            df_clean,
            prior_clean,
            cal_ref=cal_ref,
            group_col=eff_group_col,
            cofactor=eff_cf,
            already_arcsinh=eff_already,
            config=cfg,
        )
        df_eb, eb_diag_df = apply_eb_core_aligner(
            df_clean,
            eb_aligner,
            group_col=eff_group_col,
            cofactor=eff_cf,
            already_arcsinh=eff_already,
            config=cfg,
        )
    else:
        eb_aligner = None
        df_eb = df_clean.copy()
        df_eb.attrs = dict(getattr(df_clean, "attrs", {}) or {})
        eb_diag_df = pd.DataFrame(
            columns=[
                "file",
                "n_cells",
                "gain",
                "n_elev_ch",
                "n_bg_markers_shifted",
                "bg_shifted_markers",
                "parent_cond_bg_raw",
            ]
        )

    cal_result = apply_prior_calibrator(df_eb, cal_ref, already_arcsinh=eff_already)
    cal_thresh_df = cal_result["calibration_df"]

    scores_df, valid_df = compute_prior_similarity_scores(
        cal_result,
        prior_clean,
        lambda_excl=cfg.soft_exclusion_weight,
        conflict_thresh=cfg.conflict_violation_threshold,
    )
    hc_labels, margin, best_type, best_valid = select_high_confidence_cells(
        scores_df,
        valid_df,
        prior_clean,
        cal_result=cal_result,
        top_percentile=cfg.cosine_sim_top_percentile,
        min_margin=cfg.min_similarity_margin,
        min_cells=cfg.min_cells_per_type,
        min_rare_boost=cfg.min_cells_rare_boost,
        n_intensity_bins=cfg.n_intensity_bins,
        random_state=eff_seed,
        qc_artifact_mask=(
            df_eb["qc_artifact_mask"] if "qc_artifact_mask" in df_eb.columns else None
        ),
    )

    qc_m_eb = _extract_qc_mask(df_eb)
    if qc_m_eb is not None:
        hc_labels = hc_labels.copy()
        hc_labels.iloc[np.flatnonzero(qc_m_eb)] = np.nan
    df_eb["hc_label"] = hc_labels
    df_eb["is_high_confidence"] = df_eb["hc_label"].notna()
    if qc_m_eb is not None:
        df_eb.loc[qc_m_eb, "is_high_confidence"] = False
    df_eb["sim_best_type"] = best_type
    df_eb["sim_best_score"] = scores_df.max(axis=1) if len(scores_df.columns) > 0 else 0.0
    df_eb["sim_margin"] = margin
    df_eb["sim_any_valid"] = valid_df.any(axis=1).to_numpy(dtype=bool)
    cohort_prior = estimate_cohort_lineage_prior(scores_df, valid_df)
    df_eb.attrs["cohort_lineage_prior"] = cohort_prior
    if bool(getattr(cfg, "include_prior_features", False)):
        derived_cols, ordered_derived = compute_prior_derived_features(
            df_eb,
            prior_clean,
            cal_thresh_df,
            cofactor=eff_cf,
            lambda_excl=cfg.soft_exclusion_weight,
            conflict_thresh=cfg.conflict_violation_threshold,
            cal_result=cal_result,
            scores_df=scores_df,
            already_arcsinh=eff_already,
        )
        if ordered_derived:
            derived_df = pd.DataFrame(
                {c: derived_cols[c] for c in ordered_derived},
                index=df_eb.index,
            )
            attrs_eb = dict(getattr(df_eb, "attrs", {}) or {})
            df_eb = pd.concat([df_eb, derived_df], axis=1)
            df_eb.attrs = attrs_eb

    adata = None
    if build_adata:
        adata = build_initial_cohort_adata(
            df_clean,
            phenotyping_markers=pheno_markers,
            functional_markers=resolved_func,
            prior=prior_clean,
            config=cfg,
            already_arcsinh=bool(cal_ref["is_arcsinh"]),
        )
        update_adata_stage1(adata, df_eb, cal_ref, eb_aligner, eb_diag_df, scores_df, prior_clean)

    n_cells = int(len(df_eb))
    n_seeds = int(df_eb["is_high_confidence"].sum())
    class_counts = hc_labels.dropna().value_counts().to_dict()
    summary = {
        "n_cells": n_cells,
        "n_seeds": n_seeds,
        "seed_pct": round(100.0 * n_seeds / max(n_cells, 1), 2),
        "n_classes_seeded": int(len(class_counts)),
        "class_counts": {str(k): int(v) for k, v in class_counts.items()},
        "n_cores": int(df_eb[eff_group_col].nunique()) if eff_group_col in df_eb.columns else 1,
        "eb_enabled": bool(eb_aligner is not None),
        "arcsinh_cofactor": eff_cf,
        "cohort_lineage_prior": cohort_prior,
    }

    return Stage1Result(
        adata=adata,
        df_clean=df_clean,
        df_eb=df_eb,
        prior=prior_clean,
        cal_ref=cal_ref,
        cal_result=cal_result,
        cal_thresh_df=cal_thresh_df,
        eb_aligner=eb_aligner,
        eb_diag_df=eb_diag_df,
        scores_df=scores_df,
        valid_df=valid_df,
        hc_labels=hc_labels,
        margin=margin,
        best_type=best_type,
        best_valid=best_valid,
        phenotyping_markers=pheno_markers,
        functional_markers=resolved_func,
        summary=summary,
    )


__all__ = [
    "Stage1Result",
    "apply_eb_core_aligner",
    "apply_prior_calibrator",
    "assign_unsupervised_core_folds",
    "build_effective_cv_groups",
    "build_leakfree_outer_cv_splits",
    "calibrate_markers_from_prior",
    "clean_cell_features",
    "compute_prior_derived_features",
    "compute_prior_similarity_scores",
    "estimate_cohort_lineage_prior",
    "fit_eb_core_aligner",
    "fit_prior_calibrator",
    "is_derived_prior_feature",
    "run_stage1_seed_selection",
    "select_high_confidence_cells",
]
