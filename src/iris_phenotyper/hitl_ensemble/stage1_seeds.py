"""Stage 1: Prior-Guided Calibration, EB Core Alignment & Seed Selection.

- Computes two-regime marker positivity calibration and composition-safe Empirical-Bayes core alignment.
- Scores signed prior similarity and selects high-confidence stratified training seeds with outer GroupKFold splits.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    GROUP_COL,
    MIN_CELLS_PER_TYPE,
    MIN_CELLS_RARE_BOOST,
    MIN_SIMILARITY_MARGIN,
    N_CV_FOLDS,
    RANDOM_STATE,
    SOFT_EXCLUSION_WEIGHT,
    SPILLOVER_QUANTILE,
    HITLEnsembleConfig,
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


def _fit_2comp_threshold(
    pool: np.ndarray,
    rng: np.random.RandomState,
    random_state: int,
) -> float:
    """Fit zero-aware 1D Otsu + 2/3-component GMM threshold with safe edge fallbacks."""
    if len(pool) == 0:
        return 0.0
    if len(pool) < 10 or np.unique(pool).size < 2 or float(np.std(pool)) < 1e-8:
        return float(np.quantile(pool, 0.75))

    gmm_t = _gmm_midpoint_1d(pool, rng, random_state, covariance_type="tied")
    otsu_full = _otsu_threshold_1d(pool)
    tau = max(gmm_t, otsu_full)

    nz_mask = pool > 0.25
    if float(np.mean(~nz_mask)) >= 0.10 and int(nz_mask.sum()) >= 150:
        pool_nz = pool[nz_mask]
        if np.unique(pool_nz).size >= 2 and float(np.std(pool_nz)) >= 1e-8:
            gmm_nz = _gmm_midpoint_1d(pool_nz, rng, random_state, covariance_type="tied")
            otsu_nz = _otsu_threshold_1d(pool_nz)
            tau = max(tau, gmm_nz, otsu_nz)

    if len(pool) >= 300:
        sample_n = min(40000, len(pool))
        sub = (
            pool[rng.choice(len(pool), size=sample_n, replace=False)]
            if len(pool) > sample_n
            else pool
        ).reshape(-1, 1)
        for cov_type in ("full", "tied"):
            try:
                gmm3 = GaussianMixture(
                    n_components=3,
                    covariance_type=cov_type,
                    random_state=random_state,
                    n_init=5,
                    reg_covar=1e-4,
                ).fit(sub)
                order = np.argsort(gmm3.means_.ravel())
                _m0, m1, m2 = [float(gmm3.means_.ravel()[i]) for i in order]
                _w0, _w1, w2 = [float(gmm3.weights_.ravel()[i]) for i in order]
                if m1 <= 2.35 and (m2 - m1) >= 0.75 and w2 >= 0.003:
                    grid = np.linspace(m1, m2, 500)
                    probs = gmm3.predict_proba(grid.reshape(-1, 1))
                    p2 = probs[:, order[2]] / np.maximum(
                        probs[:, order[1]] + probs[:, order[2]], 1e-12
                    )
                    tau3 = float(grid[min(int(np.searchsorted(p2, 0.5)), 499)])
                    tau = max(tau, tau3)
            except (ValueError, RuntimeError):
                continue

    cap = float(np.quantile(pool, 0.993))
    return float(min(tau, cap))


def fit_prior_calibrator(
    df_fit: pd.DataFrame,
    prior: pd.DataFrame,
    cofactor: float = ARCSINH_COFACTOR,
    spillover_q: float = SPILLOVER_QUANTILE,
    random_state: int = RANDOM_STATE,
) -> Dict[str, Any]:
    """Fit two-regime marker thresholds strictly on ``df_fit`` (preventing leakage)."""
    markers = [str(m) for m in prior.columns if str(m) in df_fit.columns]
    if not markers:
        raise ValueError("None of prior.columns exist in df_fit.")

    Z = np.arcsinh(df_fit[markers].clip(lower=0.0) / cofactor)
    n_fit = len(df_fit)
    min_cond = 500 if n_fit >= 2000 else max(20, int(0.10 * n_fit))
    min_ctrl = 500 if n_fit >= 2000 else max(15, int(0.05 * n_fit))
    min_pos_tail = 50 if n_fit >= 2000 else 10

    pos_sets = {m: set(prior.index[prior[m] == 1]) for m in markers}
    neg_sets = {m: set(prior.index[prior[m] == 0]) for m in markers}
    parents = {
        m: [p for p in markers if p != m and pos_sets[m] and pos_sets[m] < pos_sets[p]]
        for m in markers
    }
    ordered_cal = sorted(markers, key=lambda m: len(parents[m]))

    rng = np.random.RandomState(random_state)
    gmm_tau: Dict[str, float] = {}

    for m in ordered_cal:
        vals = Z[m].to_numpy(dtype=float)
        if parents[m]:
            cond = np.logical_and.reduce(
                [Z[p].to_numpy(dtype=float) >= gmm_tau[p] for p in parents[m]]
            )
            pool = vals[cond] if int(cond.sum()) >= min_cond else vals
        else:
            pool = vals
        gmm_tau[m] = _fit_2comp_threshold(pool, rng, random_state)

    tau_z: Dict[str, float] = {}
    excl_z: Dict[str, float] = {}
    scale_z: Dict[str, float] = {}
    cal_rows: List[Dict[str, Any]] = []

    for m in ordered_cal:
        vals = Z[m].to_numpy(dtype=float)
        neg_ctrls = [
            k for k in markers if k != m and pos_sets[k] and pos_sets[k].issubset(neg_sets[m])
        ]
        ctrl_mask = np.zeros(n_fit, dtype=bool)
        for k in neg_ctrls:
            ctrl_mask |= Z[k].to_numpy(dtype=float) > gmm_tau[k] + 0.25
        for p in parents[m]:
            ctrl_mask &= Z[p].to_numpy(dtype=float) < gmm_tau[p]

        if int(ctrl_mask.sum()) >= min_ctrl:
            ctrl_vals = vals[ctrl_mask]
            clean_ctrl = ctrl_vals[ctrl_vals <= np.quantile(ctrl_vals, 0.85)]
            if len(clean_ctrl) == 0:
                clean_ctrl = ctrl_vals
            ctrl_med = float(np.median(ctrl_vals))
            raw_mad = float(np.median(np.abs(clean_ctrl - np.median(clean_ctrl))) * 1.4826)
            ctrl_mad = max(raw_mad, 0.15)
            bg_floor = ctrl_med + 2.5 * ctrl_mad
            if ctrl_med < 0.05 and raw_mad < 0.05:
                zi_floor = min(
                    float(np.quantile(ctrl_vals, 0.90)),
                    float(np.quantile(vals, 0.975)),
                )
                bg_floor = max(bg_floor, zi_floor)
            spillover_val = float(np.quantile(ctrl_vals, spillover_q))
            per_ctrl_q: List[float] = []
            min_each = max(50, min_ctrl // 5)
            for k in neg_ctrls:
                ck_m = Z[k].to_numpy(dtype=float) > gmm_tau[k] + 0.25
                for p in parents[m]:
                    ck_m &= Z[p].to_numpy(dtype=float) < gmm_tau[p]
                if int(ck_m.sum()) >= min_each:
                    per_ctrl_q.append(float(np.quantile(vals[ck_m], 0.85)))
            if per_ctrl_q:
                spillover_val = max(spillover_val, max(per_ctrl_q))
        else:
            bg_floor, spillover_val = gmm_tau[m], gmm_tau[m]

        final_tau = max(gmm_tau[m], bg_floor)
        pos_tail = vals[vals > final_tau]
        sc = (
            max(float(np.quantile(pos_tail, 0.65) - final_tau), 0.35)
            if len(pos_tail) > min_pos_tail
            else 0.5
        )
        final_excl = min(max(final_tau, spillover_val), final_tau + 1.25 * sc)

        tau_z[m], excl_z[m], scale_z[m] = final_tau, final_excl, sc
        cal_rows.append(
            {
                "marker": m,
                "parent_markers": ",".join(parents[m]) if parents[m] else "none",
                "n_neg_ctrl_cells": int(ctrl_mask.sum()),
                "gmm_threshold_z": round(gmm_tau[m], 4),
                "final_pos_threshold_z": round(final_tau, 4),
                "soft_excl_anchor_z": round(final_excl, 4),
                "scale_z": round(sc, 4),
                "gmm_threshold_raw": round(float(np.sinh(gmm_tau[m]) * cofactor), 3),
                "bg_floor_raw": round(float(np.sinh(bg_floor) * cofactor), 3),
                "final_pos_threshold_raw": round(float(np.sinh(final_tau) * cofactor), 3),
                "soft_excl_anchor_raw": round(float(np.sinh(final_excl) * cofactor), 3),
                "pct_positive": round(float((vals >= final_tau).mean() * 100) if n_fit else 0.0, 2),
            }
        )

    cal_df = pd.DataFrame(cal_rows).set_index("marker").reindex(markers).reset_index()
    return {
        "markers": markers,
        "cofactor": float(cofactor),
        "parents": parents,
        "tau_z": tau_z,
        "excl_z": excl_z,
        "scale_z": scale_z,
        "calibration_df": cal_df,
    }


def apply_prior_calibrator(
    df_target: pd.DataFrame,
    calibrator: Dict[str, Any],
) -> Dict[str, Any]:
    """Apply a fitted prior calibrator out-of-sample to any DataFrame ``df_target``."""
    markers = list(calibrator["markers"])
    cofactor = float(calibrator["cofactor"])
    tau_z, excl_z, scale_z = calibrator["tau_z"], calibrator["excl_z"], calibrator["scale_z"]

    Z = np.arcsinh(df_target[markers].clip(lower=0.0) / cofactor)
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

    return {
        "Z": Z,
        "act_pos": act_pos,
        "act_neg_excess": act_neg_excess,
        "prob_pos": prob_pos,
        "tau_z": tau_z,
        "excl_z": excl_z,
        "scale_z": scale_z,
        "calibration_df": calibrator["calibration_df"],
    }


def calibrate_markers_from_prior(
    df: pd.DataFrame,
    prior: pd.DataFrame,
    cofactor: float = ARCSINH_COFACTOR,
    spillover_q: float = SPILLOVER_QUANTILE,
    random_state: int = RANDOM_STATE,
) -> Dict[str, Any]:
    """Fit and apply two-regime prior calibration on ``df``."""
    calibrator = fit_prior_calibrator(
        df,
        prior,
        cofactor=cofactor,
        spillover_q=spillover_q,
        random_state=random_state,
    )
    return apply_prior_calibrator(df, calibrator)


def assign_unsupervised_core_folds(
    df: pd.DataFrame,
    markers: Optional[Sequence[str]] = None,
    group_col: str = GROUP_COL,
    n_splits: int = N_CV_FOLDS,
    random_state: int = RANDOM_STATE,
) -> Dict[Any, int]:
    """Partition cores/samples into balanced outer folds using per-core 90th-percentile arcsinh."""
    if markers is None:
        cand = [m for m in DEFAULT_PROTEIN_MARKERS if m in df.columns]
        markers = cand if cand else detect_available_markers(df)
    marker_list = [str(m) for m in markers if str(m) in df.columns]

    core_names = list(df[group_col].unique())
    if len(core_names) <= 1:
        return {c: 0 for c in core_names}

    eff_splits = max(1, min(int(n_splits), len(core_names)))
    if len(core_names) < eff_splits * 2 or not marker_list:
        rng = np.random.RandomState(random_state)
        shuffled = list(core_names)
        rng.shuffle(shuffled)
        return {c: idx % eff_splits for idx, c in enumerate(shuffled)}

    core_q90 = np.arcsinh(df.groupby(group_col)[marker_list].quantile(0.90) / ARCSINH_COFACTOR)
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


def _extract_isolated_neg_ctrl_core(
    Z_c: pd.DataFrame,
    coords: np.ndarray,
    markers: Sequence[str],
    tau_z: Dict[str, float],
    neg_ctrls_map: Dict[str, List[str]],
    r_iso: float,
) -> Dict[str, np.ndarray]:
    """Extract arcsinh intensities on spatially isolated internal negative-control cells."""
    n_c = len(Z_c)
    pos_masks = {m: (Z_c[m].to_numpy() > tau_z[m] + 0.25) for m in markers}
    spatial_ok = _has_spatial_variation(coords) and r_iso > 0.0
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
    return isolated


def fit_eb_core_aligner(
    df_fit: pd.DataFrame,
    prior: pd.DataFrame,
    cal_ref: Optional[Dict[str, Any]] = None,
    group_col: str = GROUP_COL,
    *,
    config: Optional[HITLEnsembleConfig] = None,
) -> Dict[str, Any]:
    """Fit Composition-Safe Linear-Photon Empirical-Bayes (EB) Core Aligner on ``df_fit``."""
    cfg = config or HITLEnsembleConfig()
    cal_ref = cal_ref or fit_prior_calibrator(
        df_fit,
        prior,
        cofactor=cfg.arcsinh_cofactor,
        spillover_q=cfg.spillover_quantile,
        random_state=cfg.random_state,
    )
    markers = list(cal_ref["markers"])
    cofactor = float(cal_ref.get("cofactor", cfg.arcsinh_cofactor))
    tau_z = cal_ref["tau_z"]

    pos_sets = {m: set(prior.index[prior[m] == 1]) for m in markers}
    neg_sets = {m: set(prior.index[prior[m] == 0]) for m in markers}
    neg_ctrls_map = {
        m: [k for k in markers if k != m and pos_sets[k] and pos_sets[k].issubset(neg_sets[m])]
        for m in markers
    }

    has_coords = "voron_x" in df_fit.columns and "voron_y" in df_fit.columns
    nn1_dists: List[np.ndarray] = []
    core_indices = (
        df_fit.groupby(group_col, sort=False).indices
        if group_col in df_fit.columns
        else {"Sample_1": np.arange(len(df_fit))}
    )
    if has_coords:
        for _, pos_rows in core_indices.items():
            coords = df_fit.iloc[pos_rows][["voron_x", "voron_y"]].to_numpy(dtype=float)
            if _has_spatial_variation(coords):
                d, _ = cKDTree(coords).query(coords, k=2)
                nz = d[:, 1]
                if np.any(nz > 0):
                    nn1_dists.append(nz)

    median_1nn_dist = float(np.median(np.concatenate(nn1_dists))) if nn1_dists else 20.0
    if median_1nn_dist <= 1e-6:
        median_1nn_dist = 20.0
    r_iso = float(cfg.eb_neighbor_radius_mult) * median_1nn_dist

    Z_fit = np.arcsinh(df_fit[markers].clip(lower=0.0) / cofactor)
    iso_pools: Dict[str, List[np.ndarray]] = {m: [] for m in markers}
    ck_pdl1_q20s: List[float] = []

    for _, pos_rows in core_indices.items():
        Zc = Z_fit.iloc[pos_rows]
        coords = (
            df_fit.iloc[pos_rows][["voron_x", "voron_y"]].to_numpy(dtype=float)
            if has_coords
            else np.zeros((len(pos_rows), 2), dtype=float)
        )
        core_iso = _extract_isolated_neg_ctrl_core(Zc, coords, markers, tau_z, neg_ctrls_map, r_iso)
        for m, vals in core_iso.items():
            if len(vals) > 0:
                iso_pools[m].append(vals)
        if "CK" in markers and "PD-L1" in markers:
            ck_mask = Zc["CK"].to_numpy() > tau_z["CK"]
            if int(ck_mask.sum()) >= 100:
                ck_pdl1_q20s.append(float(np.quantile(Zc["PD-L1"].to_numpy()[ck_mask], 0.20)))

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
    else:
        core_q95_glob = Z_fit.quantile(0.95).to_dict()
        core_q20_glob = Z_fit.quantile(0.20).to_dict()

    if not ck_pdl1_q20s and "CK" in markers and "PD-L1" in markers:
        ck_pos_pdl1 = Z_fit["PD-L1"].to_numpy()[Z_fit["CK"].to_numpy() > tau_z["CK"]]
        if len(ck_pos_pdl1) > 20:
            ck_pdl1_q20s.append(float(np.quantile(ck_pos_pdl1, 0.20)))

    b0_ck_pdl1 = (
        float(np.median(ck_pdl1_q20s))
        if ck_pdl1_q20s
        else float(mu_ctrl_global.get("PD-L1", 0.0))
    )
    b0_ck_pdl1 = max(0.0, float(b0_ck_pdl1))
    gain_markers, elev_markers = _resolve_eb_marker_sets(markers, prior=prior)

    return {
        "markers": markers,
        "gain_markers": gain_markers,
        "elev_markers": elev_markers,
        "cofactor": cofactor,
        "tau_z": tau_z,
        "neg_ctrls_map": neg_ctrls_map,
        "r_iso": r_iso,
        "median_1nn_dist": median_1nn_dist,
        "mu_ctrl_global": mu_ctrl_global,
        "core_q95_glob": {str(k): float(v) for k, v in core_q95_glob.items()},
        "core_q20_glob": {str(k): float(v) for k, v in core_q20_glob.items()},
        "b0_ck_pdl1": b0_ck_pdl1,
        "cal_ref": cal_ref,
    }


def apply_eb_core_aligner(
    df_target: pd.DataFrame,
    aligner: Dict[str, Any],
    group_col: str = GROUP_COL,
    *,
    config: Optional[HITLEnsembleConfig] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Apply a fitted Empirical-Bayes core aligner out-of-sample in linear-photon space."""
    cfg = config or HITLEnsembleConfig()
    markers = list(aligner["markers"])
    cofactor = float(aligner["cofactor"])
    tau_z = aligner["tau_z"]
    neg_ctrls_map = aligner["neg_ctrls_map"]
    r_iso = float(aligner["r_iso"])
    mu_ctrl_global = aligner["mu_ctrl_global"]
    core_q95_glob = aligner["core_q95_glob"]
    core_q20_glob = aligner["core_q20_glob"]
    b0_ck_pdl1 = max(0.0, float(aligner["b0_ck_pdl1"]))

    default_gain, default_elev = _resolve_eb_marker_sets(markers)
    gain_markers = [m for m in aligner.get("gain_markers", default_gain) if m in markers]
    elev_markers = [m for m in aligner.get("elev_markers", default_elev) if m in markers]

    df_eb = df_target.copy()
    if len(df_eb) == 0:
        raw_empty = {
            f"raw::{m}": np.empty(0, dtype=float)
            for m in markers
            if f"raw::{m}" not in df_eb.columns
        }
        if raw_empty:
            df_eb = pd.concat([df_eb, pd.DataFrame(raw_empty, index=df_eb.index)], axis=1)
        empty_diag = pd.DataFrame(
            columns=[
                "file",
                "n_cells",
                "gain",
                "n_elev_ch",
                "n_bg_markers_shifted",
                "bg_shifted_markers",
                "pdl1_ck_bg_raw",
            ]
        )
        return df_eb, empty_diag

    raw_to_add: Dict[str, np.ndarray] = {}
    for m in markers:
        clipped = df_eb[m].clip(lower=0.0)
        raw_col = f"raw::{m}"
        if raw_col not in df_eb.columns:
            raw_to_add[raw_col] = clipped.to_numpy(dtype=float)
        df_eb[m] = clipped
    if raw_to_add:
        attrs_keep = dict(df_eb.attrs)
        df_eb = pd.concat([df_eb, pd.DataFrame(raw_to_add, index=df_eb.index)], axis=1)
        df_eb.attrs = attrs_keep
    Z_all = np.arcsinh(df_eb[markers] / cofactor)

    marker_pos = [df_eb.columns.get_loc(m) for m in markers]
    has_coords = "voron_x" in df_eb.columns and "voron_y" in df_eb.columns
    core_indices = (
        df_eb.groupby(group_col, sort=False).indices
        if group_col in df_eb.columns
        else {"Sample_1": np.arange(len(df_eb))}
    )
    elev_thresh = min(4, max(2, len(elev_markers) - 3)) if len(elev_markers) >= 2 else 1

    diag_rows: List[Dict[str, Any]] = []
    for c, pos_rows in core_indices.items():
        Zc = Z_all.iloc[pos_rows]
        coords = (
            df_eb.iloc[pos_rows][["voron_x", "voron_y"]].to_numpy(dtype=float)
            if has_coords
            else np.zeros((len(pos_rows), 2), dtype=float)
        )
        n_c = len(pos_rows)

        # Dim-core illumination recovery gain
        ratios = []
        for gm in gain_markers:
            q95_c = float(np.quantile(Zc[gm].to_numpy(), 0.95))
            if core_q95_glob.get(gm, 0.0) > 1.0 and q95_c > 0.35:
                ratios.append(q95_c / core_q95_glob[gm])
        med_r = float(np.median(ratios)) if ratios else 1.0
        eb_r = (n_c / (n_c + cfg.eb_gain_shrinkage_kappa)) * med_r + (
            cfg.eb_gain_shrinkage_kappa / (n_c + cfg.eb_gain_shrinkage_kappa)
        ) * 1.0
        gain = 1.0 / float(np.clip(eb_r, cfg.eb_min_core_gain_ratio, 1.0))

        Z_g = Zc * gain
        X_g = np.sinh(Z_g) * cofactor
        X_eb = X_g.copy()

        # Isolated negative-control background subtraction
        n_elev_ch = sum(
            float(np.quantile(Z_g[em].to_numpy(), 0.20)) > core_q20_glob.get(em, 0.0) + 0.25
            for em in elev_markers
        )
        core_iso = _extract_isolated_neg_ctrl_core(
            Z_g, coords, markers, tau_z, neg_ctrls_map, r_iso
        )
        bg_shifted_markers: List[str] = []

        for m, iso_vals in core_iso.items():
            n_iso = len(iso_vals)
            if n_iso >= 20:
                q80 = np.quantile(iso_vals, 0.80)
                sub_iso = iso_vals[iso_vals <= q80]
                loc_med_z = float(np.median(sub_iso if len(sub_iso) > 0 else iso_vals))
                mu_glob = mu_ctrl_global.get(m, 0.0)
                if loc_med_z > mu_glob + cfg.eb_bg_deadzone_z:
                    eff_loc_z = min(loc_med_z, mu_glob + cfg.eb_max_bg_shift_z)
                    b_raw = (
                        (n_iso / (n_iso + cfg.eb_bg_shrinkage_kappa))
                        * (np.sinh(eff_loc_z) - np.sinh(mu_glob + cfg.eb_bg_deadzone_z))
                        * cofactor
                    )
                    X_eb[m] = np.clip(X_g[m].to_numpy() - b_raw, 0.0, None)
                    bg_shifted_markers.append(m)

        pdl1_ck_b_raw = 0.0
        if "PD-L1" in markers and "CK" in markers and n_elev_ch >= elev_thresh:
            ck_pos = Z_g["PD-L1"].to_numpy()[Z_g["CK"].to_numpy() > tau_z["CK"]]
            if len(ck_pos) >= 150:
                q20_p = float(np.quantile(ck_pos, 0.20))
                q90_p = float(np.quantile(ck_pos, 0.90))
                if (
                    q20_p > 1.60
                    and q90_p < 3.55
                    and (q90_p - q20_p) < 1.35
                    and q20_p > b0_ck_pdl1 + 0.25
                ):
                    eff_pdl1_z = min(q20_p, b0_ck_pdl1 + cfg.eb_max_bg_shift_z)
                    if eff_pdl1_z > b0_ck_pdl1 + 0.25:
                        pdl1_ck_b_raw = max(
                            0.0,
                            float(
                                (len(ck_pos) / (len(ck_pos) + 150.0))
                                * (np.sinh(eff_pdl1_z) - np.sinh(b0_ck_pdl1 + 0.25))
                                * cofactor
                            ),
                        )
                        X_eb["PD-L1"] = np.clip(X_g["PD-L1"].to_numpy() - pdl1_ck_b_raw, 0.0, None)
                        if "PD-L1" not in bg_shifted_markers:
                            bg_shifted_markers.append("PD-L1(CK+)")

        df_eb.iloc[pos_rows, marker_pos] = X_eb[markers].to_numpy()
        diag_rows.append(
            {
                "file": str(c),
                "n_cells": int(n_c),
                "gain": round(gain, 4),
                "n_elev_ch": int(n_elev_ch),
                "n_bg_markers_shifted": int(len(bg_shifted_markers)),
                "bg_shifted_markers": (
                    ",".join(bg_shifted_markers) if bg_shifted_markers else "none"
                ),
                "pdl1_ck_bg_raw": round(pdl1_ck_b_raw, 3),
            }
        )

    return df_eb, pd.DataFrame(diag_rows)


def compute_prior_similarity_scores(
    cal_result: Dict[str, Any],
    prior: pd.DataFrame,
    lambda_excl: float = SOFT_EXCLUSION_WEIGHT,
    conflict_thresh: Optional[float] = CONFLICT_VIOLATION_THRESHOLD,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute masked signed cosine similarity gated by conjunctive positivity and conflict gate."""
    Z = cal_result["Z"]
    act_pos = cal_result["act_pos"]
    act_neg_excess = cal_result["act_neg_excess"]
    prob_pos = cal_result["prob_pos"]
    tau_z = cal_result["tau_z"]
    excl_z = cal_result["excl_z"]
    scale_z = cal_result["scale_z"]

    avail = set(Z.columns)
    scores: Dict[Any, np.ndarray] = {}
    conj_valid: Dict[Any, np.ndarray] = {}
    pos_sets_ct: Dict[Any, set] = {}
    neg_sets_ct: Dict[Any, set] = {}
    no_viol_map: Dict[Any, np.ndarray] = {}

    for ct in prior.index:
        sig = prior.loc[ct]
        pos_m = [m for m in sig[sig == 1].index.tolist() if m in avail]
        neg_m = [m for m in sig[sig == 0].index.tolist() if m in avail]
        pos_sets_ct[ct] = set(pos_m)
        neg_sets_ct[ct] = set(neg_m)

        if not pos_m:
            scores[ct] = np.zeros(len(Z), dtype=float)
            conj_valid[ct] = np.zeros(len(Z), dtype=bool)
            no_viol_map[ct] = np.zeros(len(Z), dtype=bool)
            continue

        w_pos = np.full(len(pos_m), 1.0 / np.sqrt(len(pos_m)))
        w_neg = np.full(len(neg_m), -lambda_excl / np.sqrt(len(neg_m))) if neg_m else np.array([])
        w = np.concatenate([w_pos, w_neg])

        X_ct = (
            np.hstack([act_pos[pos_m].to_numpy(), act_neg_excess[neg_m].to_numpy()])
            if neg_m
            else act_pos[pos_m].to_numpy()
        )
        x_norm = np.maximum(np.linalg.norm(X_ct, axis=1), 1e-6)
        cos_sim = (X_ct @ w) / (x_norm * np.linalg.norm(w))

        scores[ct] = cos_sim * prob_pos[pos_m].min(axis=1).to_numpy()
        pos_ok = Z[pos_m].ge(pd.Series({m: tau_z[m] for m in pos_m})).all(axis=1).to_numpy()
        if neg_m and conflict_thresh is not None:
            max_viol = np.column_stack(
                [
                    (Z[m].to_numpy() - excl_z[m]) / max(scale_z[m], 1e-6)
                    for m in neg_m
                ]
            ).max(axis=1)
            no_viol = max_viol <= conflict_thresh
            conj_valid[ct] = pos_ok & no_viol
            no_viol_map[ct] = no_viol
        else:
            conj_valid[ct] = pos_ok
            no_viol_map[ct] = np.ones(len(Z), dtype=bool)

    # Hierarchical wildcard specialization: attenuate parent when child matches diff_m
    base_conj_valid = {ct: arr.copy() for ct, arr in conj_valid.items()}
    ct_list = list(prior.index)
    for ct_parent in ct_list:
        pos_p = pos_sets_ct[ct_parent]
        neg_p = neg_sets_ct[ct_parent]
        if not pos_p:
            continue
        for ct_child in ct_list:
            if ct_child == ct_parent:
                continue
            pos_c = pos_sets_ct[ct_child]
            if not (0 < len(pos_p) < len(pos_c) and pos_p < pos_c):
                continue
            diff_m = pos_c - pos_p
            if not all(pd.isna(prior.loc[ct_parent, m]) for m in diff_m):
                continue
            if not neg_p.isdisjoint(pos_c):
                continue

            diff_list = sorted(diff_m)
            tau_diff = np.array([tau_z[m] for m in diff_list], dtype=float)
            pos_ok_diff = (Z[diff_list].to_numpy(dtype=float) >= tau_diff[None, :]).all(axis=1)
            min_prob_diff = prob_pos[diff_list].min(axis=1).to_numpy(dtype=float)

            atten_mask = no_viol_map[ct_child] & pos_ok_diff
            if np.any(atten_mask):
                scores[ct_parent] = np.where(
                    atten_mask,
                    scores[ct_parent] * (1.0 - 0.55 * min_prob_diff),
                    scores[ct_parent],
                )
            clear_mask = pos_ok_diff & base_conj_valid[ct_child]
            if np.any(clear_mask):
                conj_valid[ct_parent] = conj_valid[ct_parent] & (~clear_mask)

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
        pool_n = min(len(b_idx), max(per_bin, int(0.60 * len(b_idx))))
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
    ]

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
    enable_eb_alignment: bool = True,
    config: Optional[HITLEnsembleConfig] = None,
) -> Tuple[List[Dict[str, Any]], Dict[Any, int]]:
    """Construct leak-free outer core-grouped CV splits with per-fold Stage 1 fitting."""
    cfg = config or HITLEnsembleConfig()
    markers = [str(m) for m in prior.columns if str(m) in df_full.columns]
    n_cores = int(df_full[group_col].nunique()) if group_col in df_full.columns else 1

    if n_cores >= 2:
        eff_splits = max(2, min(int(n_splits), n_cores))
        core_to_fold = assign_unsupervised_core_folds(
            df_full,
            markers=markers,
            group_col=group_col,
            n_splits=eff_splits,
            random_state=random_state,
        )
        fold_series = df_full[group_col].map(core_to_fold)
    else:
        eff_splits = max(2, min(int(n_splits), max(2, len(df_full) // 50)))
        if len(df_full) < eff_splits * 2:
            return [], {df_full[group_col].iloc[0]: 0} if len(df_full) > 0 else {}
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
                "train_cores": sorted(df_tr_cores[group_col].astype(str).unique()),
                "test_cores": sorted(df_te_cores[group_col].astype(str).unique()),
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
    lambda_excl: float = SOFT_EXCLUSION_WEIGHT,
    conflict_thresh: Optional[float] = CONFLICT_VIOLATION_THRESHOLD,
    cal_result: Optional[Dict[str, Any]] = None,
    scores_df: Optional[pd.DataFrame] = None,
) -> Tuple[Dict[str, np.ndarray], List[str]]:
    """Compute calibrated prior-derived features deterministically from prior calibration."""
    if (
        prior is None
        or prior.empty
        or cal_thresh_df is None
        or cal_thresh_df.empty
        or "marker" not in cal_thresh_df.columns
    ):
        return {}, []

    cal_idx_df = cal_thresh_df.drop_duplicates(subset=["marker"], keep="last").copy()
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
        cal_dict = {
            "markers": p_markers,
            "cofactor": float(cofactor),
            "tau_z": cal_idx_df.loc[p_markers, "final_pos_threshold_z"].to_dict(),
            "excl_z": cal_idx_df.loc[p_markers, "soft_excl_anchor_z"].to_dict(),
            "scale_z": cal_idx_df.loc[p_markers, "scale_z"].to_dict(),
            "calibration_df": cal_thresh_df,
        }
        cal_res = apply_prior_calibrator(df, cal_dict)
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
) -> Stage1Result:
    """Execute end-to-end Stage 1 calibration, optional EB core alignment, and seed selection."""
    cfg = config or HITLEnsembleConfig()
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
    # Filter functional markers to ones actually resolvable in df_raw
    df_clean, _ = prepare_cohort_dataframe(
        df_raw,
        markers=pheno_markers,
        include_morphology=cfg.include_morphology,
    )
    resolved_func: List[str] = []
    if func_markers:
        try:
            df_with_func, _ = prepare_cohort_dataframe(
                df_raw,
                markers=requested_markers,
                include_morphology=cfg.include_morphology,
            )
            df_clean = df_with_func
            resolved_func = [m for m in func_markers if m in df_clean.columns]
        except ValueError:
            resolved_func = []

    cal_ref = fit_prior_calibrator(
        df_clean,
        prior_clean,
        cofactor=cfg.arcsinh_cofactor,
        spillover_q=cfg.spillover_quantile,
        random_state=cfg.random_state,
    )

    if enable_eb_alignment and cfg.enable_eb_alignment:
        eb_aligner: Optional[Dict[str, Any]] = fit_eb_core_aligner(
            df_clean, prior_clean, cal_ref=cal_ref, group_col=GROUP_COL, config=cfg
        )
        df_eb, eb_diag_df = apply_eb_core_aligner(
            df_clean, eb_aligner, group_col=GROUP_COL, config=cfg
        )
    else:
        eb_aligner = None
        df_eb = df_clean.copy()
        eb_diag_df = pd.DataFrame(
            columns=[
                "file",
                "n_cells",
                "gain",
                "n_elev_ch",
                "n_bg_markers_shifted",
                "bg_shifted_markers",
                "pdl1_ck_bg_raw",
            ]
        )

    cal_result = apply_prior_calibrator(df_eb, cal_ref)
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
        random_state=cfg.random_state,
    )

    df_eb["hc_label"] = hc_labels
    df_eb["is_high_confidence"] = df_eb["hc_label"].notna()
    df_eb["sim_best_type"] = best_type
    df_eb["sim_best_score"] = scores_df.max(axis=1) if len(scores_df.columns) > 0 else 0.0
    df_eb["sim_margin"] = margin
    if bool(getattr(cfg, "include_prior_features", True)):
        derived_cols, ordered_derived = compute_prior_derived_features(
            df_eb,
            prior_clean,
            cal_thresh_df,
            cofactor=cfg.arcsinh_cofactor,
            lambda_excl=cfg.soft_exclusion_weight,
            conflict_thresh=cfg.conflict_violation_threshold,
            cal_result=cal_result,
            scores_df=scores_df,
        )
        if ordered_derived:
            derived_df = pd.DataFrame(
                {c: derived_cols[c] for c in ordered_derived},
                index=df_eb.index,
            )
            df_eb = pd.concat([df_eb, derived_df], axis=1)

    adata = None
    if build_adata:
        adata = build_initial_cohort_adata(
            df_clean,
            phenotyping_markers=pheno_markers,
            functional_markers=resolved_func,
            prior=prior_clean,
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
        "n_cores": int(df_eb[GROUP_COL].nunique()) if GROUP_COL in df_eb.columns else 1,
        "eb_enabled": bool(eb_aligner is not None),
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
    "build_leakfree_outer_cv_splits",
    "calibrate_markers_from_prior",
    "clean_cell_features",
    "compute_prior_derived_features",
    "compute_prior_similarity_scores",
    "fit_eb_core_aligner",
    "fit_prior_calibrator",
    "is_derived_prior_feature",
    "run_stage1_seed_selection",
    "select_high_confidence_cells",
]
