"""IRIS Analyzer pairwise spatial interaction, COZI, NND, and co-occurrence engine.

- ``run_pairwise_interactions`` & ``run_cozi_interactions``: stratified within-sample label permutations via batched SpMM (``Y^T @ A @ Y``) for classical or bi-directional COZI conditional Z-scores + CCR
- ``compute_nearest_neighbor_distances``: per-sample ``cKDTree`` pairwise and per-cell nearest-neighbor distances
- ``compute_spatial_co_occurrence``: Squidpy-style interval conditional probability ratios across radial distance bins
- Sample-level cohort hypothesis testing and AnnData serialization on ``InteractionResult``
"""
from __future__ import annotations

import math
import zlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from scipy.spatial import cKDTree

from iris_analyzer.graph import (
    SpatialGraphResult,
    _coerce_analyzer_df,
    _detect_pre_coercion_coord_unit,
    _drop_missing_donors,
    _extract_input_iris_attrs,
    _extract_valid_donor_value,
    _extract_xy_pixels,
    _is_anndata_obj,
    _is_canonical_xy_in_um,
    _is_missing_donor_scalar,
    _partition_sample_slices,
    _sanitize_df_for_h5ad_safe,
    _sanitize_uns_value,
    build_spatial_graph,
)
from iris_common.engine.statistics import (
    adjust_p_values,
    format_significance,
    run_group_comparison,
    warn_missing_donor_col,
)
from iris_common.schema import (
    CELL_TYPE_ALIASES,
    COL_CELL_TYPE,
    COL_SAMPLE,
    find_sample_column,
    normalize_sample_id,
)

PAIRWISE_COLUMNS: Tuple[str, ...] = (
    "source_type",
    "target_type",
    "observed_count",
    "expected_count",
    "conditional_prob",
    "conditional_cell_ratio",
    "log2_fc",
    "z_score",
    "p_enrich",
    "p_avoid",
    "p_two_sided",
    "q_value",
    "interaction_class",
)

COHORT_STATS_COLUMNS: Tuple[str, ...] = (
    "source_type",
    "target_type",
    "pair",
    "group1",
    "group2",
    "test_name",
    "statistic",
    "p_value",
    "q_value",
    "n1",
    "n2",
    "effect_size",
    "effect_size_name",
    "mean1",
    "mean2",
    "median1",
    "median2",
    "significant",
    "significance_label",
)


@dataclass
class InteractionResult:
    """Results from stratified permutation-based pairwise or COZI spatial interaction analysis."""

    pairwise_df: pd.DataFrame
    z_matrix: pd.DataFrame
    log2fc_matrix: pd.DataFrame
    q_matrix: pd.DataFrame
    mean_count_matrix: pd.DataFrame
    replicates_df: pd.DataFrame
    cohort_stats_df: pd.DataFrame
    cell_types: List[str]
    graph_result: SpatialGraphResult
    metadata: Dict[str, Any]
    ccr_matrix: Optional[pd.DataFrame] = None

    def write_to_anndata(self, adata: Any) -> Any:
        """Write spatial graph, interaction matrices, and stats into *adata*."""
        if not _is_anndata_obj(adata):
            raise TypeError(f"Expected anndata.AnnData, got {type(adata).__name__}.")
        if self.graph_result is not None and int(self.graph_result.n_cells) == int(adata.n_obs):
            self.graph_result.write_to_anndata(adata)
        adata.uns["iris_interactions"] = {
            "pairwise": _sanitize_df_for_h5ad_safe(self.pairwise_df),
            "z_matrix": _sanitize_df_for_h5ad_safe(self.z_matrix),
            "log2fc_matrix": _sanitize_df_for_h5ad_safe(self.log2fc_matrix),
            "q_matrix": _sanitize_df_for_h5ad_safe(self.q_matrix),
            "mean_count_matrix": _sanitize_df_for_h5ad_safe(self.mean_count_matrix),
            "ccr_matrix": (
                _sanitize_df_for_h5ad_safe(self.ccr_matrix)
                if self.ccr_matrix is not None
                else pd.DataFrame()
            ),
            "replicates": _sanitize_df_for_h5ad_safe(self.replicates_df),
            "cohort_stats": _sanitize_df_for_h5ad_safe(self.cohort_stats_df),
            "cell_types": [str(ct) for ct in self.cell_types],
            "metadata": _sanitize_uns_value(self.metadata),
        }
        return adata


@dataclass
class NearestNeighborDistanceResult:
    """Container for per-sample nearest-neighbor cell-type distances."""

    summary_df: pd.DataFrame
    pair_matrix: pd.DataFrame
    cell_distances: pd.Series
    pooled_pair_matrix: pd.DataFrame = field(default_factory=pd.DataFrame)
    replicates_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    cell_types: List[str] = field(default_factory=list)
    unit_label: str = "px"
    metadata: Dict[str, Any] = field(default_factory=dict)


def _resolve_cell_type_column(df: pd.DataFrame, cell_type_col: str) -> str:
    """Resolve the cell-type column name in *df*, checking canonical aliases."""
    if cell_type_col in df.columns:
        return cell_type_col
    lower_map = {str(c).strip().lower(): str(c) for c in df.columns}
    if cell_type_col.lower() in lower_map:
        return lower_map[cell_type_col.lower()]
    if cell_type_col == COL_CELL_TYPE:
        for alias in CELL_TYPE_ALIASES:
            if alias in df.columns and not pd.api.types.is_numeric_dtype(df[alias]):
                return alias
            if alias.lower() in lower_map:
                cand = lower_map[alias.lower()]
                if not pd.api.types.is_numeric_dtype(df[cand]):
                    return cand
    raise KeyError(f"Cell type column {cell_type_col!r} not found in DataFrame.")


def _extract_cell_types(series: pd.Series) -> Tuple[List[str], np.ndarray]:
    """Extract ordered unique cell types and integer codes (``-1`` for missing/empty)."""
    if len(series) == 0:
        return [], np.empty(0, dtype=np.int64)
    if isinstance(series.dtype, pd.CategoricalDtype):
        raw_cat_strs = [
            "" if pd.isna(c) else str(c).strip() for c in series.cat.categories
        ]
        cat_codes = series.cat.codes.to_numpy(dtype=np.int64, copy=False)
        if len(raw_cat_strs) == 0:
            return [], np.full(len(series), -1, dtype=np.int64)
        valid_cat_codes = cat_codes[cat_codes >= 0]
        present_cat_mask = (
            np.bincount(valid_cat_codes, minlength=len(raw_cat_strs)) > 0
            if valid_cat_codes.size > 0
            else np.zeros(len(raw_cat_strs), dtype=bool)
        )
        cell_types: List[str] = []
        seen_ct: set[str] = set()
        for cat_idx, stripped in enumerate(raw_cat_strs):
            if (
                stripped
                and stripped.lower() not in {"nan", "none", "<na>", "nat"}
                and present_cat_mask[cat_idx]
                and stripped not in seen_ct
            ):
                seen_ct.add(stripped)
                cell_types.append(stripped)
        type_to_idx = {ct: i for i, ct in enumerate(cell_types)}
        cat_lut = np.array([type_to_idx.get(s, -1) for s in raw_cat_strs], dtype=np.int64)
        codes = np.where(cat_codes >= 0, cat_lut[np.maximum(cat_codes, 0)], -1)
        return cell_types, codes

    str_vals = series.astype("string").str.strip()
    cell_types = sorted(
        {
            str(v)
            for v in str_vals.dropna().unique()
            if str(v) and str(v).lower() not in {"nan", "none", "<na>", "nat"}
        }
    )
    if not cell_types:
        return [], np.full(len(series), -1, dtype=np.int64)
    mapped_cat = pd.Categorical(str_vals, categories=cell_types)
    codes = mapped_cat.codes.astype(np.int64, copy=False)
    return cell_types, codes


def _build_indicator_matrix(codes: np.ndarray, n_types: int) -> np.ndarray:
    """Construct ``(N, T)`` one-hot float64 indicator matrix ignoring ``-1`` codes."""
    n = codes.size
    mat = np.zeros((n, n_types), dtype=np.float64)
    valid = codes >= 0
    if np.any(valid):
        rows = np.flatnonzero(valid)
        mat[rows, codes[rows]] = 1.0
    return mat


def _check_block_diagonal(
    adj: sp.csr_matrix,
    sample_slices: Dict[str, np.ndarray],
    n_cells: int,
) -> bool:
    """Verify whether *adj* contains zero edges crossing ``sample_slices``."""
    if len(sample_slices) <= 1 or adj.nnz == 0:
        return True
    sample_ids = np.full(n_cells, -1, dtype=np.int64)
    for sid, idx in enumerate(sample_slices.values()):
        sample_ids[idx] = sid
    r, c = adj.nonzero()
    return bool(np.all((sample_ids[r] == sample_ids[c]) & (sample_ids[r] >= 0)))


def _classify_interaction(
    q_val: float,
    z_val: float,
    fdr_threshold: float,
    z_threshold: float,
) -> str:
    """Classify a pair into Attraction, Avoidance, or Non-significant."""
    sig_q = (q_val <= fdr_threshold) if fdr_threshold >= 1.0 else (q_val < fdr_threshold)
    if not (np.isfinite(q_val) and np.isfinite(z_val)):
        return "Non-significant"
    if sig_q and abs(z_val) >= z_threshold:
        if z_val > 0.0:
            return "Attraction"
        if z_val < 0.0:
            return "Avoidance"
    return "Non-significant"


def _normalize_interaction_method(method: str) -> str:
    """Normalize interaction testing method name into ``'classical'`` or ``'cozi'``."""
    key = str(method).strip().lower().replace("-", "_").replace(" ", "_")
    if key in ("classical", "classic", "standard"):
        return "classical"
    if key in ("cozi", "conditional", "conditional_z", "conditional_zscore"):
        return "cozi"
    raise ValueError(
        f"Unsupported interaction method {method!r}. Expected 'classical' or 'cozi'."
    )


def _resolve_sample_group_lookup(
    sample_name: str,
    group_map: Optional[Dict[str, str]],
    norm_unique: Optional[Dict[str, str]],
) -> str:
    """Resolve ``sample_name`` to a group via exact key or unambiguous ``normalize_sample_id``."""
    if group_map is None:
        return "All"
    key = str(sample_name)
    if key in group_map:
        return str(group_map[key])
    if norm_unique:
        nid = normalize_sample_id(key)
        if nid and nid in norm_unique:
            return str(norm_unique[nid])
    return "Unassigned"


def _build_norm_group_lookup(group_map: Optional[Dict[str, str]]) -> Tuple[Optional[Dict[str, str]], Dict[str, str]]:
    """Precompute exact and unambiguous normalized group lookup dictionaries."""
    if group_map is None:
        return None, {}
    exact = {str(k): str(v) for k, v in group_map.items()}
    buckets: Dict[str, List[str]] = {}
    for k, v in exact.items():
        nid = normalize_sample_id(k)
        if nid:
            buckets.setdefault(nid, []).append(v)
    norm_unique = {nid: vals[0] for nid, vals in buckets.items() if len(vals) == 1}
    return exact, norm_unique


def _resolve_sample_rng(
    random_state: Optional[int],
    sample_name: Any,
    n_samples: int,
    shared_rng: np.random.Generator,
) -> np.random.Generator:
    """Derive a sample-scoped Generator when ``n_samples > 1`` and *random_state* is set."""
    if random_state is None or n_samples <= 1:
        return shared_rng
    s_crc = zlib.crc32(str(sample_name).encode("utf-8")) & 0xFFFFFFFF
    seq = np.random.SeedSequence([int(random_state) & 0xFFFFFFFF, s_crc])
    return np.random.default_rng(seq)


def _permute_typed_labels(
    labels_vec: np.ndarray,
    b_len: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate ``(N, b_len)`` permutations shuffling only typed (``>= 0``) vertices."""
    n_len = labels_vec.size
    valid_idx = np.flatnonzero(labels_vec >= 0)
    if valid_idx.size == n_len:
        return rng.permuted(np.broadcast_to(labels_vec, (b_len, n_len)), axis=1).T
    out = np.full((n_len, b_len), -1, dtype=np.int64)
    if valid_idx.size > 0:
        valid_vals = labels_vec[valid_idx]
        out[valid_idx, :] = rng.permuted(
            np.broadcast_to(valid_vals, (b_len, valid_vals.size)), axis=1
        ).T
    return out


def _empty_cozi_accums(n_types: int) -> Dict[str, np.ndarray]:
    """Allocate zero-initialized COZI accumulator arrays of shape ``(n_types, n_types)``."""
    shape = (n_types, n_types)
    return {
        "sum": np.zeros(shape, dtype=np.float64),
        "sum_sq": np.zeros(shape, dtype=np.float64),
        "ge": np.zeros(shape, dtype=np.float64),
        "le": np.zeros(shape, dtype=np.float64),
        "act_sum": np.zeros(shape, dtype=np.float64),
        "act_sum_sq": np.zeros(shape, dtype=np.float64),
        "act_ge": np.zeros(shape, dtype=np.float64),
        "act_le": np.zeros(shape, dtype=np.float64),
        "act_zero_cnt": np.zeros(shape, dtype=np.float64),
        "act_perm_count": np.zeros(shape, dtype=np.float64),
        "c_cond_sum": np.zeros(shape, dtype=np.float64),
        "c_cond_sum_sq": np.zeros(shape, dtype=np.float64),
        "c_cond_ge": np.zeros(shape, dtype=np.float64),
        "c_cond_le": np.zeros(shape, dtype=np.float64),
    }


def _update_cozi_accums_from_batch(
    acc: Dict[str, np.ndarray],
    o_batch: np.ndarray,
    obs: np.ndarray,
    *,
    act_batch: Optional[np.ndarray],
    act_obs: Optional[np.ndarray],
    c_obs: Optional[np.ndarray],
    compute_cozi: bool,
) -> None:
    """Update edge and conditional COZI accumulators from a ``(b, T, T)`` batch."""
    acc["sum"] += o_batch.sum(axis=0)
    acc["sum_sq"] += np.square(o_batch).sum(axis=0)
    acc["ge"] += np.sum(o_batch >= (obs[None, :, :] - 1e-12), axis=0)
    acc["le"] += np.sum(o_batch <= (obs[None, :, :] + 1e-12), axis=0)

    if compute_cozi and act_batch is not None and act_obs is not None and c_obs is not None:
        acc["act_sum"] += act_batch.sum(axis=0)
        acc["act_sum_sq"] += np.square(act_batch).sum(axis=0)
        acc["act_ge"] += np.sum(act_batch >= (act_obs[None, :, :] - 1e-12), axis=0)
        acc["act_le"] += np.sum(act_batch <= (act_obs[None, :, :] + 1e-12), axis=0)
        act_pos = act_batch > 0.0
        acc["act_zero_cnt"] += np.sum(~act_pos, axis=0)
        acc["act_perm_count"] += np.sum(act_pos, axis=0)

        c_batch = np.divide(
            o_batch,
            act_batch,
            out=np.zeros_like(o_batch, dtype=np.float64),
            where=act_pos,
        )
        c_cond = np.where(act_pos, c_batch, 0.0)
        acc["c_cond_sum"] += c_cond.sum(axis=0)
        acc["c_cond_sum_sq"] += np.square(c_cond).sum(axis=0)
        acc["c_cond_ge"] += np.sum(act_pos & (c_batch >= (c_obs[None, :, :] - 1e-12)), axis=0)
        acc["c_cond_le"] += np.sum(act_pos & (c_batch <= (c_obs[None, :, :] + 1e-12)), axis=0)


def _merge_constant_cozi_accums(
    acc: Dict[str, np.ndarray],
    obs: np.ndarray,
    act_obs: np.ndarray,
    c_obs: np.ndarray,
    n_perm_add: int,
    compute_cozi: bool,
) -> None:
    """Add ``n_perm_add`` identical constant-permutation draws when graph/labels are degenerate."""
    np_f = float(n_perm_add)
    acc["sum"] += obs * np_f
    acc["sum_sq"] += np.square(obs) * np_f
    acc["ge"] += np_f
    acc["le"] += np_f
    if compute_cozi:
        act_pos = act_obs > 0.0
        acc["act_sum"] += act_obs * np_f
        acc["act_sum_sq"] += np.square(act_obs) * np_f
        acc["act_ge"] += np_f
        acc["act_le"] += np_f
        acc["act_zero_cnt"] += np.where(act_pos, 0.0, np_f)
        acc["act_perm_count"] += np.where(act_pos, np_f, 0.0)
        acc["c_cond_sum"] += np.where(act_pos, c_obs * np_f, 0.0)
        acc["c_cond_sum_sq"] += np.where(act_pos, np.square(c_obs) * np_f, 0.0)
        acc["c_cond_ge"] += np.where(act_pos, np_f, 0.0)
        acc["c_cond_le"] += np.where(act_pos, np_f, 0.0)


def _finalize_cozi_arrays(
    obs: np.ndarray,
    act_obs: np.ndarray,
    c_obs: np.ndarray,
    acc: Dict[str, np.ndarray],
    n_permutations: int,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Finalize continuous COZI incidence/conditional Z-scores, masking ``sigma_null == 0`` to NaN.

    Returns:
        ``(exp_edges, c_expected, z_mat, z_inc, z_cond, log2fc_mat, p_enrich, p_avoid, p_two_sided)``.
    """
    n_p = float(n_permutations)
    exp_edges = acc["sum"] / n_p
    act_sum = acc["act_sum"]
    act_sum_sq = acc["act_sum_sq"]
    act_ge = acc["act_ge"]
    act_le = acc["act_le"]
    act_zero_cnt = acc["act_zero_cnt"]
    act_perm_count = acc["act_perm_count"]
    c_cond_sum = acc["c_cond_sum"]
    c_cond_sum_sq = acc["c_cond_sum_sq"]
    c_cond_ge = acc["c_cond_ge"]
    c_cond_le = acc["c_cond_le"]

    mu_act = act_sum / n_p
    denom_act = float(max(1, n_permutations - 1)) if n_permutations > 1 else 1.0
    var_act = np.maximum(0.0, (act_sum_sq - (np.square(act_sum) / n_p)) / denom_act)
    sd_act = np.sqrt(var_act)

    has_cond_any = act_perm_count > 0.5
    has_cond_var = act_perm_count >= 1.5
    mu_cond = np.divide(c_cond_sum, act_perm_count, out=c_obs.copy(), where=has_cond_any)
    c_expected = np.where(has_cond_any, mu_cond, 0.0)

    denom_cond = np.maximum(1.0, act_perm_count - 1.0)
    num_var_cond = np.where(
        has_cond_var,
        c_cond_sum_sq
        - np.divide(
            np.square(c_cond_sum),
            act_perm_count,
            out=np.zeros_like(c_cond_sum),
            where=has_cond_var,
        ),
        0.0,
    )
    var_cond = np.divide(
        np.maximum(0.0, num_var_cond),
        denom_cond,
        out=np.zeros_like(c_cond_sum),
        where=has_cond_var,
    )
    sigma_cond = np.sqrt(var_cond)

    is_active_obs = act_obs > 0.0
    # When all B Monte Carlo draws saturate at constant c != act_obs (e.g. extreme avoidance
    # act_obs == 0 while A_b == n_src in all B draws), the (B + 1)-element exchangeable
    # Phipson-Smyth (2010) reference set {act_obs, A_1, ..., A_B} has exact SD |act_obs - c| / sqrt(B + 1) > 0;
    # truly invariant pairs (act_obs == c == A_b) have SD == 0 and remain masked to NaN.
    ps_sd_act = np.where(
        sd_act > 1e-12,
        sd_act,
        np.where(
            np.abs(act_obs - mu_act) > 1e-12,
            np.abs(act_obs - mu_act) / np.sqrt(n_p + 1.0),
            0.0,
        ),
    )
    inc_valid = ps_sd_act > 1e-12
    z_inc = np.divide(
        act_obs - mu_act,
        ps_sd_act,
        out=np.full_like(obs, np.nan, dtype=np.float64),
        where=inc_valid,
    )
    cond_testable = is_active_obs & has_cond_var & (sigma_cond > 1e-12)
    z_cond = np.divide(
        c_obs - mu_cond,
        sigma_cond,
        out=np.full_like(obs, np.nan, dtype=np.float64),
        where=cond_testable,
    )

    z_mat = np.full_like(obs, np.nan, dtype=np.float64)
    pe_mat = np.full_like(obs, np.nan, dtype=np.float64)
    pa_mat = np.full_like(obs, np.nan, dtype=np.float64)
    log2fc_mat = np.zeros_like(obs, dtype=np.float64)

    # Conditional Z where non-degenerate conditional intensity exists; otherwise smooth incidence Z.
    z_mat[cond_testable] = z_cond[cond_testable]
    pe_mat[cond_testable] = (c_cond_ge[cond_testable] + 1.0) / (act_perm_count[cond_testable] + 1.0)
    pa_mat[cond_testable] = (c_cond_le[cond_testable] + 1.0) / (act_perm_count[cond_testable] + 1.0)

    cond_incidence = is_active_obs & (~cond_testable) & inc_valid
    z_mat[cond_incidence] = z_inc[cond_incidence]
    pe_mat[cond_incidence] = (act_ge[cond_incidence] + 1.0) / (n_p + 1.0)
    pa_mat[cond_incidence] = (act_le[cond_incidence] + 1.0) / (n_p + 1.0)

    is_zero_obs = ~is_active_obs
    zero_avoid = is_zero_obs & (mu_act > 0.0) & inc_valid
    z_mat[zero_avoid] = z_inc[zero_avoid]
    pa_mat[zero_avoid] = (act_zero_cnt[zero_avoid] + 1.0) / (n_p + 1.0)
    pe_mat[zero_avoid] = 1.0

    # Active cells use degree-scale stabilizer 1e-3; zero observed cells use edge depletion.
    has_active_fc = is_active_obs & (obs > 0.0)
    mu_cond_fc = np.where(has_cond_any, mu_cond, 0.0)
    log2fc_mat[has_active_fc] = np.log2(
        (c_obs[has_active_fc] + 1e-3) / (mu_cond_fc[has_active_fc] + 1e-3)
    )
    is_zero_fc = ~has_active_fc
    log2fc_mat[is_zero_fc] = np.log2((0.0 + 0.5) / (exp_edges[is_zero_fc] + 0.5))

    pt_mat = np.where(
        np.isfinite(pe_mat) & np.isfinite(pa_mat),
        np.minimum(1.0, 2.0 * np.minimum(pe_mat, pa_mat)),
        np.nan,
    )
    return exp_edges, c_expected, z_mat, z_inc, z_cond, log2fc_mat, pe_mat, pa_mat, pt_mat


def _run_sample_permutations(
    adj_s: sp.csr_matrix,
    labels_s: np.ndarray,
    n_types: int,
    n_permutations: int,
    rng: np.random.Generator,
    store_all: bool,
    *,
    compute_cozi: bool = False,
    precomputed_obs: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
) -> Dict[str, Any]:
    """Run vectorized batched SpMM permutations for one sample subgraph."""
    n_s = labels_s.size
    if precomputed_obs is not None:
        obs_s, act_obs_s, c_obs_s = precomputed_obs
    else:
        y_s = _build_indicator_matrix(labels_s, n_types)
        m_obs_s = adj_s @ y_s
        obs_s = y_s.T @ m_obs_s
        act_obs_s = y_s.T @ (m_obs_s > 0.0).astype(np.float64)
        c_obs_s = np.divide(
            obs_s,
            act_obs_s,
            out=np.zeros_like(obs_s, dtype=np.float64),
            where=act_obs_s > 0.0,
        )

    acc = _empty_cozi_accums(n_types)
    valid_labels = labels_s[labels_s >= 0]
    distinct_valid = np.unique(valid_labels).size
    if adj_s.nnz == 0 or n_s < 2 or distinct_valid < 2:
        _merge_constant_cozi_accums(acc, obs_s, act_obs_s, c_obs_s, n_permutations, compute_cozi)
        perms_s = (
            np.broadcast_to(obs_s, (n_permutations, n_types, n_types)).copy()
            if store_all
            else None
        )
        act_perms_s = (
            np.broadcast_to(act_obs_s, (n_permutations, n_types, n_types)).copy()
            if (store_all and compute_cozi)
            else None
        )
        return {
            "obs": obs_s,
            "act_obs": act_obs_s,
            "c_obs": c_obs_s,
            "perms": perms_s,
            "act_perms": act_perms_s,
            **acc,
        }

    perms_s = (
        np.empty((n_permutations, n_types, n_types), dtype=np.float64)
        if store_all
        else None
    )
    act_perms_s = (
        np.empty((n_permutations, n_types, n_types), dtype=np.float64)
        if (store_all and compute_cozi)
        else None
    )

    max_batch = max(1, min(50, n_permutations, 8_000_000 // max(1, n_s * n_types)))
    has_missing = bool(np.any(labels_s < 0))
    n_idx_base = np.arange(n_s, dtype=np.int64)[:, None]

    for start in range(0, n_permutations, max_batch):
        b_len = min(max_batch, n_permutations - start)
        p_labels = _permute_typed_labels(labels_s, b_len, rng)
        y_nbt = np.zeros((n_s, b_len, n_types), dtype=np.float64)
        b_idx = np.broadcast_to(np.arange(b_len, dtype=np.int64)[None, :], (n_s, b_len))
        n_idx = np.broadcast_to(n_idx_base, (n_s, b_len))
        if has_missing:
            vmask = p_labels >= 0
            y_nbt[n_idx[vmask], b_idx[vmask], p_labels[vmask]] = 1.0
        else:
            y_nbt[n_idx, b_idx, p_labels] = 1.0

        y_2d = y_nbt.reshape(n_s, b_len * n_types)
        m_2d = adj_s @ y_2d
        m_nbt = m_2d.reshape(n_s, b_len, n_types)
        y_t = y_nbt.transpose(1, 2, 0)
        o_batch = np.matmul(y_t, m_nbt.transpose(1, 0, 2))

        if perms_s is not None:
            perms_s[start : start + b_len] = o_batch

        act_batch: Optional[np.ndarray] = None
        if compute_cozi:
            m_act_nbt = (m_nbt > 0.0).astype(np.float64)
            act_batch = np.matmul(y_t, m_act_nbt.transpose(1, 0, 2))
            if act_perms_s is not None:
                act_perms_s[start : start + b_len] = act_batch

        _update_cozi_accums_from_batch(
            acc,
            o_batch,
            obs_s,
            act_batch=act_batch,
            act_obs=act_obs_s,
            c_obs=c_obs_s,
            compute_cozi=compute_cozi,
        )

    return {
        "obs": obs_s,
        "act_obs": act_obs_s,
        "c_obs": c_obs_s,
        "perms": perms_s,
        "act_perms": act_perms_s,
        **acc,
    }


def _run_global_stratified_permutations(
    adj: sp.csr_matrix,
    labels: np.ndarray,
    sample_slices: Dict[str, np.ndarray],
    n_types: int,
    n_permutations: int,
    rng: np.random.Generator,
    *,
    compute_cozi: bool = False,
) -> Dict[str, Any]:
    """Batched SpMM across full graph for cross-sample stratified tests."""
    n = labels.size
    y_all = _build_indicator_matrix(labels, n_types)
    m_obs = adj @ y_all
    obs = y_all.T @ m_obs
    act_obs = y_all.T @ (m_obs > 0.0).astype(np.float64)
    c_obs = np.divide(
        obs,
        act_obs,
        out=np.zeros_like(obs, dtype=np.float64),
        where=act_obs > 0.0,
    )

    acc = _empty_cozi_accums(n_types)
    max_batch = max(1, min(50, n_permutations, 8_000_000 // max(1, n * n_types)))
    has_missing = bool(np.any(labels < 0))
    n_idx_base = np.arange(n, dtype=np.int64)[:, None]

    for start in range(0, n_permutations, max_batch):
        b_len = min(max_batch, n_permutations - start)
        p_global = np.empty((n, b_len), dtype=np.int64)
        for idx_s in sample_slices.values():
            p_global[idx_s] = _permute_typed_labels(labels[idx_s], b_len, rng)

        y_nbt = np.zeros((n, b_len, n_types), dtype=np.float64)
        b_idx = np.broadcast_to(np.arange(b_len, dtype=np.int64)[None, :], (n, b_len))
        n_idx = np.broadcast_to(n_idx_base, (n, b_len))
        if has_missing:
            vmask = p_global >= 0
            y_nbt[n_idx[vmask], b_idx[vmask], p_global[vmask]] = 1.0
        else:
            y_nbt[n_idx, b_idx, p_global] = 1.0

        y_2d = y_nbt.reshape(n, b_len * n_types)
        m_2d = adj @ y_2d
        m_nbt = m_2d.reshape(n, b_len, n_types)
        y_t = y_nbt.transpose(1, 2, 0)
        o_batch = np.matmul(y_t, m_nbt.transpose(1, 0, 2))

        act_batch: Optional[np.ndarray] = None
        if compute_cozi:
            m_act_nbt = (m_nbt > 0.0).astype(np.float64)
            act_batch = np.matmul(y_t, m_act_nbt.transpose(1, 0, 2))

        _update_cozi_accums_from_batch(
            acc,
            o_batch,
            obs,
            act_batch=act_batch,
            act_obs=act_obs,
            c_obs=c_obs,
            compute_cozi=compute_cozi,
        )

    return {
        "obs": obs,
        "act_obs": act_obs,
        "c_obs": c_obs,
        **acc,
    }


def _compute_cozi_from_labels(
    adj: sp.csr_matrix,
    labels: np.ndarray,
    sample_slices: Dict[str, np.ndarray],
    n_classes: int,
    n_permutations: int,
    random_state: Optional[int] = 42,
    *,
    method: str = "cozi",
    sample_to_donor: Optional[Mapping[str, Any]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute sample- and donor-balanced coordination Z-score and CCR ``(K, K)`` matrices."""
    if n_classes <= 0:
        empty = np.zeros((0, 0), dtype=np.float64)
        return empty, empty.copy()

    norm_method = _normalize_interaction_method(method)
    is_cozi = norm_method == "cozi"
    n_perm = max(1, int(n_permutations))
    rng = np.random.default_rng(random_state)
    if not is_cozi and (adj - adj.T).nnz != 0:
        sym_adj = ((adj + adj.T) > 0).astype(np.float64)
        sym_adj.setdiag(0.0)
        sym_adj.eliminate_zeros()
        adj_f64 = sym_adj
    else:
        adj_f64 = adj.astype(np.float64)

    active_samples: List[Tuple[str, np.ndarray, str]] = []
    for s_name, idx_s in sample_slices.items():
        idx_arr = np.asarray(idx_s, dtype=np.int64)
        if idx_arr.size == 0:
            continue
        s_key = str(s_name)
        if sample_to_donor is not None:
            raw_donor = sample_to_donor.get(s_key, np.nan)
            if _is_missing_donor_scalar(raw_donor):
                continue
            donor_id = str(raw_donor).strip()
        else:
            donor_id = s_key
        active_samples.append((s_key, idx_arr, donor_id))

    sample_units: List[Dict[str, Any]] = []
    n_active_samples = len(active_samples)
    for s_key, idx_arr, donor_id in active_samples:
        adj_s = adj_f64[idx_arr][:, idx_arr]
        labels_s = labels[idx_arr]
        s_rng = _resolve_sample_rng(random_state, s_key, n_active_samples, rng)
        s_res = _run_sample_permutations(
            adj_s=adj_s,
            labels_s=labels_s,
            n_types=n_classes,
            n_permutations=n_perm,
            rng=s_rng,
            store_all=False,
            compute_cozi=is_cozi,
        )
        if is_cozi:
            _, _, z_s, _, _, _, _, _, _ = _finalize_cozi_arrays(
                s_res["obs"], s_res["act_obs"], s_res["c_obs"], s_res, n_perm
            )
        else:
            _, z_s, _, _, _, _ = _compute_stats_from_moments(
                s_res["obs"],
                s_res["sum"],
                s_res["sum_sq"],
                s_res["ge"],
                s_res["le"],
                n_perm,
            )
            z_s = 0.5 * (z_s + z_s.T)
        valid_lbls = labels_s[(labels_s >= 0) & (labels_s < n_classes)]
        s_cnt = np.bincount(valid_lbls, minlength=n_classes).astype(np.float64)
        elig_s = np.outer(s_cnt, (s_cnt > 0.0).astype(np.float64))
        np.fill_diagonal(elig_s, np.where(s_cnt >= 2.0, s_cnt, 0.0))
        both_s = elig_s > 0.0
        ccr_s = np.divide(
            s_res["act_obs"],
            elig_s,
            out=np.full((n_classes, n_classes), np.nan, dtype=np.float64),
            where=both_s,
        )
        sample_units.append(
            {
                "sample": s_key,
                "donor": donor_id,
                "z": np.where(both_s, z_s, np.nan),
                "ccr": ccr_s,
            }
        )

    if not sample_units:
        empty_k = np.full((n_classes, n_classes), np.nan, dtype=np.float64)
        return empty_k, np.zeros((n_classes, n_classes), dtype=np.float64)

    if len(sample_units) == 1:
        z_out = sample_units[0]["z"]
        ccr_out = np.where(np.isfinite(sample_units[0]["ccr"]), sample_units[0]["ccr"], 0.0)
        return z_out, ccr_out

    ordered_units = sorted(sample_units, key=lambda u: (str(u["donor"]), str(u["sample"])))
    if sample_to_donor is not None:
        by_donor: Dict[str, List[Dict[str, Any]]] = {}
        for unit in ordered_units:
            by_donor.setdefault(unit["donor"], []).append(unit)
        agg_units: List[Dict[str, Any]] = []
        for d_key in sorted(by_donor.keys()):
            d_items = by_donor[d_key]
            if len(d_items) == 1:
                agg_units.append(d_items[0])
            else:
                agg_units.append(
                    {
                        "z": _stouffer_unit_stack([it["z"] for it in d_items]),
                        "ccr": _nanmean_unit_stack([it["ccr"] for it in d_items]),
                    }
                )
    else:
        agg_units = ordered_units

    z_out = _stouffer_unit_stack([u["z"] for u in agg_units])
    if not is_cozi:
        z_out = 0.5 * (z_out + z_out.T)
    ccr_mean = _nanmean_unit_stack([u["ccr"] for u in agg_units])
    ccr_out = np.where(np.isfinite(ccr_mean), ccr_mean, 0.0)
    return z_out, ccr_out


def _compute_stats_from_moments(
    obs: np.ndarray,
    sum_null: np.ndarray,
    sum_sq_null: np.ndarray,
    ge_cnt: np.ndarray,
    le_cnt: np.ndarray,
    n_permutations: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute expected, z_score (NaN when sigma_null == 0), log2_fc, and p-values."""
    n_p = float(n_permutations)
    expected = sum_null / n_p
    denom_var = float(max(1, n_permutations - 1)) if n_permutations > 1 else 1.0
    var = np.maximum(0.0, (sum_sq_null - (np.square(sum_null) / n_p)) / denom_var)
    std = np.sqrt(var)
    has_var = std > 1e-12
    z_mat = np.divide(
        obs - expected,
        std,
        out=np.full_like(obs, np.nan, dtype=np.float64),
        where=has_var,
    )
    log2fc_mat = np.log2((obs + 0.5) / (expected + 0.5))
    p_enrich = np.where(has_var, (ge_cnt + 1.0) / (n_p + 1.0), np.nan)
    p_avoid = np.where(has_var, (le_cnt + 1.0) / (n_p + 1.0), np.nan)
    p_two = np.where(has_var, np.minimum(1.0, 2.0 * np.minimum(p_enrich, p_avoid)), np.nan)
    return expected, z_mat, log2fc_mat, p_enrich, p_avoid, p_two


def _nanmean_unit_stack(mats: Sequence[np.ndarray]) -> np.ndarray:
    """Compute elementwise mean across unit matrices preserving NaN where all units are NaN."""
    arr = np.stack(mats, axis=0)
    fin = np.isfinite(arr)
    cnt = np.sum(fin, axis=0)
    return np.divide(
        np.sum(np.where(fin, arr, 0.0), axis=0),
        np.maximum(1, cnt),
        out=np.full(arr.shape[1:], np.nan, dtype=np.float64),
        where=cnt > 0,
    )


def _stouffer_unit_stack(mats: Sequence[np.ndarray]) -> np.ndarray:
    """Compute elementwise Stouffer meta-Z ``sum(z) / sqrt(k)`` across finite unit entries."""
    arr = np.stack(mats, axis=0)
    fin = np.isfinite(arr)
    cnt = np.sum(fin, axis=0)
    return np.divide(
        np.sum(np.where(fin, arr, 0.0), axis=0),
        np.sqrt(np.maximum(1, cnt)),
        out=np.full(arr.shape[1:], np.nan, dtype=np.float64),
        where=cnt > 0,
    )


def _mid_p_probit_z(
    ge_cnt: np.ndarray,
    le_cnt: np.ndarray,
    n_draws: Union[float, np.ndarray],
    valid_mask: np.ndarray,
) -> np.ndarray:
    """Compute Lancaster (1961) / Whitlock (2005) continuity-corrected mid-p probit Z-scores.

    Maps within-core permutation counts ``ge_c = #{T_b >= T_obs}`` and ``le_c = #{T_b <= T_obs}``
    over ``B`` draws to ``u_+ = (n_> + 0.5 * (n_= + 1)) / (B + 1)`` and ``z_emp = Phi^{-1}(1 - u_+)``.
    Satisfies exact antisymmetry ``1 - u_+ = (n_< + 0.5 * (n_= + 1)) / (B + 1)``, zero null mean
    under exchangeability, and conservative ``Var_H0(z_emp) <= 1`` under discrete ties.
    """
    b_arr = np.broadcast_to(np.asarray(n_draws, dtype=np.float64), ge_cnt.shape)
    active = np.asarray(valid_mask, dtype=bool) & np.isfinite(b_arr) & (b_arr > 0.0)
    b_safe = np.where(active, b_arr, 1.0)
    ge_safe = np.where(active, np.asarray(ge_cnt, dtype=np.float64), 0.0)
    le_safe = np.where(active, np.asarray(le_cnt, dtype=np.float64), 0.0)
    n_gt = np.maximum(0.0, b_safe - le_safe)
    n_eq = np.maximum(0.0, ge_safe + le_safe - b_safe)
    u_plus = (n_gt + 0.5 * (n_eq + 1.0)) / (b_safe + 1.0)
    min_u = 0.5 / (b_safe + 1.0)
    cdf_q = np.clip(1.0 - u_plus, min_u, 1.0 - min_u)
    out = np.full(ge_cnt.shape, np.nan, dtype=np.float64)
    if np.any(active):
        out[active] = stats.norm.ppf(cdf_q[active])
    return out


def run_pairwise_interactions(
    df: Union[pd.DataFrame, Any],
    cell_type_col: str = "cell_type",
    sample_col: Optional[str] = None,
    graph_result: Optional[SpatialGraphResult] = None,
    mode: str = "delaunay",
    hop: int = 1,
    exact_ring: bool = True,
    k: int = 10,
    radius_um: float = 50.0,
    max_edge_um: Optional[float] = None,
    microns_per_pixel: float = 1.0,
    n_permutations: int = 1000,
    p_adjust: str = "fdr_bh",
    fdr_threshold: float = 0.05,
    z_threshold: float = 1.96,
    group_map: Optional[Dict[str, str]] = None,
    stat_test: str = "mann_whitney",
    random_state: Optional[int] = 42,
    method: str = "classical",
    *,
    donor_col: Optional[str] = None,
    calibrated: Optional[bool] = None,
    celltype_col: Optional[str] = None,
    scale_factor: Optional[float] = None,
    pixel_size_um: Optional[float] = None,
    seed: Optional[int] = None,
    correction: Optional[str] = None,
) -> InteractionResult:
    """Run stratified spatial cell-cell pairwise interaction permutation testing.

    Args:
        df: Single-cell DataFrame or AnnData object.
        method: ``"classical"`` (symmetric total edge count) or ``"cozi"`` (continuous
            incidence + conditional Z-scores, smooth Stouffer meta-Z, and CCR).
        radius_um: Distance cutoff in micrometers (``um``).
        max_edge_um: Optional max 1-hop Delaunay chord length in micrometers (``um``).
        microns_per_pixel: Coordinate scale factor (``um/px``).
        donor_col: Optional donor column for balanced donor-level cohort aggregation and testing.
    """
    if celltype_col is not None:
        cell_type_col = celltype_col
    if scale_factor is not None:
        microns_per_pixel = float(scale_factor)
    elif pixel_size_um is not None:
        microns_per_pixel = float(pixel_size_um)
    if seed is not None:
        random_state = seed
    if correction is not None:
        p_adjust = correction

    if int(n_permutations) < 1:
        raise ValueError(f"n_permutations must be >= 1, got {n_permutations!r}.")

    norm_method = _normalize_interaction_method(method)
    is_cozi = norm_method == "cozi"
    work_df = _coerce_analyzer_df(df)
    if donor_col is not None and donor_col not in work_df.columns:
        raise KeyError(f"Donor column {donor_col!r} not found in DataFrame.")

    n_perm = int(n_permutations)
    if graph_result is None:
        graph_res = build_spatial_graph(
            df,
            mode=mode,
            hop=hop,
            exact_ring=exact_ring,
            k=k,
            radius_um=radius_um,
            max_edge_um=max_edge_um,
            microns_per_pixel=microns_per_pixel,
            sample_col=sample_col,
            calibrated=calibrated,
        )
    else:
        graph_res = graph_result
        if graph_res.adjacency.shape != (len(work_df), len(work_df)):
            raise ValueError(
                f"graph_result adjacency shape {graph_res.adjacency.shape} does not match "
                f"DataFrame length {len(work_df)}."
            )

    resolved_sample_col = (
        sample_col
        or graph_res.params.get("sample_col")
        or find_sample_column(work_df)
        or COL_SAMPLE
    )

    if len(work_df) == 0:
        empty_mat = pd.DataFrame(dtype=np.float64)
        return InteractionResult(
            pairwise_df=pd.DataFrame(columns=PAIRWISE_COLUMNS),
            z_matrix=empty_mat,
            log2fc_matrix=empty_mat.copy(),
            q_matrix=empty_mat.copy(),
            mean_count_matrix=empty_mat.copy(),
            ccr_matrix=empty_mat.copy(),
            replicates_df=pd.DataFrame(),
            cohort_stats_df=pd.DataFrame(columns=COHORT_STATS_COLUMNS),
            cell_types=[],
            graph_result=graph_res,
            metadata={
                "method": norm_method,
                "cell_type_col": cell_type_col,
                "sample_col": resolved_sample_col,
                "calibrated": bool(graph_res.params.get("calibrated", True)),
                "n_permutations": n_perm,
                "p_adjust": p_adjust,
                "fdr_threshold": float(fdr_threshold),
                "z_threshold": float(z_threshold),
            },
        )

    resolved_ct_col = _resolve_cell_type_column(work_df, cell_type_col)
    cell_types, codes = _extract_cell_types(work_df[resolved_ct_col])
    n_types = len(cell_types)

    if n_types == 0:
        empty_mat = pd.DataFrame(dtype=np.float64)
        return InteractionResult(
            pairwise_df=pd.DataFrame(columns=PAIRWISE_COLUMNS),
            z_matrix=empty_mat,
            log2fc_matrix=empty_mat.copy(),
            q_matrix=empty_mat.copy(),
            mean_count_matrix=empty_mat.copy(),
            ccr_matrix=empty_mat.copy(),
            replicates_df=pd.DataFrame(),
            cohort_stats_df=pd.DataFrame(columns=COHORT_STATS_COLUMNS),
            cell_types=[],
            graph_result=graph_res,
            metadata={
                "method": norm_method,
                "cell_type_col": resolved_ct_col,
                "sample_col": resolved_sample_col,
                "calibrated": bool(graph_res.params.get("calibrated", True)),
                "n_permutations": n_perm,
                "p_adjust": p_adjust,
                "fdr_threshold": float(fdr_threshold),
                "z_threshold": float(z_threshold),
            },
        )

    adj_f64 = graph_res.adjacency.astype(np.float64)
    sample_slices = (
        graph_res.sample_slices
        if graph_res.sample_slices
        else {COL_SAMPLE: np.arange(len(work_df), dtype=np.int64)}
    )
    is_block_diag = _check_block_diagonal(graph_res.adjacency, sample_slices, len(work_df))
    is_graph_symmetric = bool(graph_res.params.get("symmetric", True)) and (
        (graph_res.adjacency - graph_res.adjacency.T).nnz == 0
    )
    is_symmetric = False if is_cozi else is_graph_symmetric

    rng = np.random.default_rng(random_state)
    exact_group_map, norm_group_unique = _build_norm_group_lookup(group_map)

    sample_to_donor: Dict[str, Any] = {}
    if donor_col is not None and donor_col in work_df.columns:
        for s_name, idx_s in sample_slices.items():
            sample_to_donor[str(s_name)] = _extract_valid_donor_value(
                work_df.iloc[np.asarray(idx_s, dtype=np.int64)][donor_col]
            )
    if group_map is not None:
        warn_missing_donor_col(list(sample_slices.keys()), donor_col, context="run_pairwise_interactions")

    total_obs = np.zeros((n_types, n_types), dtype=np.float64)
    total_act_obs = np.zeros((n_types, n_types), dtype=np.float64)
    eligible_src_for_tgt = np.zeros((n_types, n_types), dtype=np.float64)
    any_both_present = np.zeros((n_types, n_types), dtype=bool)

    sample_entries: List[Dict[str, Any]] = []
    for s_name, idx_s in sample_slices.items():
        idx_arr = np.asarray(idx_s, dtype=np.int64)
        if idx_arr.size == 0:
            continue
        adj_s = adj_f64[idx_arr][:, idx_arr]
        labels_s = codes[idx_arr]
        y_s = _build_indicator_matrix(labels_s, n_types)
        m_obs_s = adj_s @ y_s
        obs_s = y_s.T @ m_obs_s
        act_obs_s = y_s.T @ (m_obs_s > 0.0).astype(np.float64)
        c_obs_s = np.divide(
            obs_s,
            act_obs_s,
            out=np.zeros_like(obs_s, dtype=np.float64),
            where=act_obs_s > 0.0,
        )
        present_counts = np.bincount(labels_s[labels_s >= 0], minlength=n_types)
        both_present_mat = np.outer(present_counts > 0, present_counts > 0)
        np.fill_diagonal(both_present_mat, present_counts >= 2)
        diag_eligible_src = np.where(present_counts >= 2, present_counts, 0).astype(np.float64)
        eligible_inc = np.outer(
            present_counts.astype(np.float64),
            (present_counts > 0).astype(np.float64),
        )
        np.fill_diagonal(eligible_inc, diag_eligible_src)
        donor_val = (
            sample_to_donor.get(str(s_name), np.nan)
            if donor_col is not None
            else str(s_name)
        )
        excluded_donor = bool(donor_col is not None and _is_missing_donor_scalar(donor_val))
        if not excluded_donor:
            eligible_src_for_tgt += eligible_inc
            any_both_present |= both_present_mat
            total_obs += obs_s
            total_act_obs += act_obs_s
        sample_entries.append(
            {
                "name": s_name,
                "donor": donor_val,
                "excluded_donor": excluded_donor,
                "adj_s": adj_s,
                "labels_s": labels_s,
                "obs_s": obs_s,
                "act_obs_s": act_obs_s,
                "c_obs_s": c_obs_s,
                "present_counts": present_counts,
                "eligible_inc": eligible_inc,
                "both_present_mat": both_present_mat,
                "acc": _empty_cozi_accums(n_types),
            }
        )

    c_obs_g = np.divide(
        total_obs,
        total_act_obs,
        out=np.zeros_like(total_obs, dtype=np.float64),
        where=total_act_obs > 0.0,
    )

    n_sample_entries = len(sample_entries)
    for entry in sample_entries:
        entry_rng = _resolve_sample_rng(random_state, entry["name"], n_sample_entries, rng)
        s_res = _run_sample_permutations(
            adj_s=entry["adj_s"],
            labels_s=entry["labels_s"],
            n_types=n_types,
            n_permutations=n_perm,
            rng=entry_rng,
            store_all=False,
            compute_cozi=is_cozi,
            precomputed_obs=(entry["obs_s"], entry["act_obs_s"], entry["c_obs_s"]),
        )
        entry["acc"] = {k_acc: s_res[k_acc] for k_acc in entry["acc"]}

    diag_idx = np.diag_indices(n_types)
    rep_records: List[Dict[str, Any]] = []
    pair_sep = " -> " if is_cozi else " <-> "

    unit_payloads: List[Dict[str, Any]] = []
    for entry in sample_entries:
        s_name = entry["name"]
        obs_s = entry["obs_s"]
        act_obs_s = entry["act_obs_s"]
        c_obs_s = entry["c_obs_s"]
        s_acc = entry["acc"]
        present_counts = entry["present_counts"]
        eligible_inc = entry["eligible_inc"]
        both_present_mat = entry["both_present_mat"]

        # Halve homotypic A->A diagonal pair counts consistently on undirected graphs.
        rep_obs_s = obs_s.copy()
        if is_graph_symmetric:
            rep_obs_s[diag_idx] *= 0.5

        if is_cozi:
            exp_s, c_exp_s, z_s, z_inc_s, z_cond_s, log2fc_s, pe_s, pa_s, pt_s = _finalize_cozi_arrays(
                obs_s, act_obs_s, c_obs_s, s_acc, n_perm
            )
            rep_exp_s = exp_s.copy()
            if is_graph_symmetric:
                rep_exp_s[diag_idx] *= 0.5
            use_cond = np.isfinite(z_cond_s)
            z_emp_s = _mid_p_probit_z(
                np.where(use_cond, s_acc["c_cond_ge"], s_acc["act_ge"]),
                np.where(use_cond, s_acc["c_cond_le"], s_acc["act_le"]),
                np.where(use_cond, s_acc["act_perm_count"], float(n_perm)),
                both_present_mat & np.isfinite(z_s),
            )
        else:
            exp_s, z_s, log2fc_s, pe_s, pa_s, pt_s = _compute_stats_from_moments(
                obs_s, s_acc["sum"], s_acc["sum_sq"], s_acc["ge"], s_acc["le"], n_perm
            )
            c_exp_s = np.full((n_types, n_types), np.nan, dtype=np.float64)
            z_inc_s = np.full((n_types, n_types), np.nan, dtype=np.float64)
            z_cond_s = np.full((n_types, n_types), np.nan, dtype=np.float64)
            rep_exp_s = exp_s.copy()
            if is_symmetric:
                rep_exp_s[diag_idx] *= 0.5
                log2fc_s = np.log2((rep_obs_s + 0.5) / (rep_exp_s + 0.5))
            z_emp_s = _mid_p_probit_z(
                s_acc["ge"],
                s_acc["le"],
                float(n_perm),
                both_present_mat & np.isfinite(z_s),
            )

        ccr_s = np.divide(
            act_obs_s,
            eligible_inc,
            out=np.full((n_types, n_types), np.nan, dtype=np.float64),
            where=both_present_mat & (eligible_inc > 0.0),
        )
        mean_cnt_s = np.divide(
            rep_obs_s,
            eligible_inc,
            out=np.full((n_types, n_types), np.nan, dtype=np.float64),
            where=both_present_mat & (eligible_inc > 0.0),
        )
        row_edge_s = obs_s.sum(axis=1, keepdims=True)
        cond_prob_s = np.divide(
            obs_s,
            row_edge_s,
            out=np.full((n_types, n_types), np.nan, dtype=np.float64),
            where=both_present_mat & (row_edge_s > 0.0),
        )

        pt_s_masked = np.where(both_present_mat, pt_s, np.nan)
        sample_group = _resolve_sample_group_lookup(s_name, exact_group_map, norm_group_unique)

        if is_symmetric:
            iu, ju = np.triu_indices(n_types, k=0)
            q_s_ut = adjust_p_values(pt_s_masked[iu, ju], method=p_adjust)
            q_s = np.full((n_types, n_types), np.nan, dtype=np.float64)
            q_s[iu, ju] = q_s_ut
            q_s[ju, iu] = q_s_ut
        else:
            q_s = adjust_p_values(pt_s_masked.ravel(), method=p_adjust).reshape(n_types, n_types)

        unit_payloads.append(
            {
                "sample": str(s_name),
                "donor": entry["donor"],
                "excluded_donor": entry["excluded_donor"],
                "rep_obs": np.where(both_present_mat, rep_obs_s, np.nan),
                "rep_exp": np.where(both_present_mat, rep_exp_s, np.nan),
                "mean_cnt": mean_cnt_s,
                "cond_prob": cond_prob_s,
                "z": np.where(both_present_mat, z_s, np.nan),
                "z_emp": z_emp_s,
                "z_inc": np.where(both_present_mat, z_inc_s, np.nan),
                "z_cond": np.where(both_present_mat, z_cond_s, np.nan),
                "log2fc": np.where(both_present_mat, log2fc_s, np.nan),
                "ccr": ccr_s,
                "c_obs": np.where(both_present_mat, c_obs_s, np.nan),
                "c_exp": np.where(both_present_mat, c_exp_s, np.nan),
                "pe": np.where(both_present_mat, pe_s, np.nan),
                "pa": np.where(both_present_mat, pa_s, np.nan),
                "pt": pt_s_masked,
            }
        )

        for i in range(n_types):
            src_name = cell_types[i]
            for j in range(n_types):
                tgt_name = cell_types[j]
                both_present = bool(both_present_mat[i, j])
                z_val = float(z_s[i, j]) if both_present else np.nan
                fc_val = float(log2fc_s[i, j]) if both_present else np.nan
                q_val = float(q_s[i, j]) if both_present else np.nan
                ccr_val = float(ccr_s[i, j]) if both_present else np.nan
                cls_val = (
                    _classify_interaction(q_val, z_val, fdr_threshold, z_threshold)
                    if both_present
                    else "Non-significant"
                )
                rec: Dict[str, Any] = {
                    resolved_sample_col: s_name,
                    "group": sample_group,
                    "source_type": src_name,
                    "target_type": tgt_name,
                    "pair": f"{src_name}{pair_sep}{tgt_name}",
                    "eligible": both_present,
                    "observed_count": float(rep_obs_s[i, j]),
                    "expected_count": float(rep_exp_s[i, j]),
                    "conditional_cell_ratio": ccr_val,
                    "log2_fc": fc_val,
                    "z_score": z_val,
                    "p_enrich": float(pe_s[i, j]) if both_present else np.nan,
                    "p_avoid": float(pa_s[i, j]) if both_present else np.nan,
                    "p_two_sided": float(pt_s[i, j]) if both_present else np.nan,
                    "q_value": q_val,
                    "interaction_class": cls_val,
                }
                if donor_col is not None:
                    rec[donor_col] = entry["donor"]
                if is_cozi:
                    rec["cozi_zscore"] = z_val
                    rec["cozi_incidence_z"] = float(z_inc_s[i, j]) if both_present else np.nan
                    rec["cozi_conditional_z"] = float(z_cond_s[i, j]) if both_present else np.nan
                    rec["conditional_score"] = (
                        float(c_obs_s[i, j]) if both_present else np.nan
                    )
                rep_records.append(rec)

    eval_payloads = (
        [p_u for p_u in unit_payloads if not p_u["excluded_donor"]]
        if donor_col is not None
        else unit_payloads
    )
    n_donors_meta: Optional[int] = None
    if not eval_payloads:
        if donor_col is not None:
            n_donors_meta = 0
        nan_mat = np.full((n_types, n_types), np.nan, dtype=np.float64)
        zero_mat = np.zeros((n_types, n_types), dtype=np.float64)
        rep_total_obs = zero_mat.copy()
        rep_expected_g = zero_mat.copy()
        mean_count_g = nan_mat.copy()
        cond_prob_g = zero_mat.copy()
        z_g = nan_mat.copy()
        z_inc_g = nan_mat.copy()
        z_cond_g = nan_mat.copy()
        log2fc_g = nan_mat.copy()
        ccr_g = nan_mat.copy()
        c_obs_g = zero_mat.copy()
        c_expected_g = nan_mat.copy() if is_cozi else None
        pe_g = nan_mat.copy()
        pa_g = nan_mat.copy()
        pt_g = nan_mat.copy()
    elif len(eval_payloads) == 1:
        if donor_col is not None:
            n_donors_meta = 1
        u0 = eval_payloads[0]
        rep_total_obs = np.where(np.isfinite(u0["rep_obs"]), u0["rep_obs"], 0.0)
        rep_expected_g = np.where(np.isfinite(u0["rep_exp"]), u0["rep_exp"], 0.0)
        mean_count_g = u0["mean_cnt"]
        cond_prob_g = np.where(np.isfinite(u0["cond_prob"]), u0["cond_prob"], 0.0)
        z_g = u0["z"]
        z_inc_g = u0["z_inc"]
        z_cond_g = u0["z_cond"]
        log2fc_g = u0["log2fc"]
        ccr_g = u0["ccr"]
        c_obs_g = np.where(np.isfinite(u0["c_obs"]), u0["c_obs"], 0.0)
        c_expected_g = u0["c_exp"] if is_cozi else None
        pe_g = u0["pe"]
        pa_g = u0["pa"]
        pt_g = u0["pt"]
    else:
        ordered_eval = sorted(
            eval_payloads, key=lambda u: (str(u["donor"]), str(u["sample"]))
        )
        # Collapse cores within each donor first (two-stage TMA weighting) when donor_col is provided.
        if donor_col is not None:
            by_donor: Dict[str, List[Dict[str, Any]]] = {}
            for p_u in ordered_eval:
                by_donor.setdefault(str(p_u["donor"]), []).append(p_u)
            n_donors_meta = len(by_donor)
            agg_units: List[Dict[str, Any]] = []
            _donor_mean_keys = (
                "rep_obs",
                "rep_exp",
                "mean_cnt",
                "cond_prob",
                "log2fc",
                "ccr",
                "c_obs",
                "c_exp",
            )
            _donor_z_keys = ("z", "z_emp", "z_inc", "z_cond")
            for d_key in sorted(by_donor.keys()):
                d_items = by_donor[d_key]
                if len(d_items) == 1:
                    agg_units.append(d_items[0])
                else:
                    merged_donor: Dict[str, Any] = {
                        key_m: _nanmean_unit_stack([it[key_m] for it in d_items])
                        for key_m in _donor_mean_keys
                    }
                    for key_z in _donor_z_keys:
                        merged_donor[key_z] = _stouffer_unit_stack(
                            [it[key_z] for it in d_items]
                        )
                    agg_units.append(merged_donor)
        else:
            agg_units = ordered_eval

        # Balanced per-sample / per-donor aggregation + two-stage mid-p empirical probit Stouffer inference.
        rep_obs_mean = _nanmean_unit_stack([u["rep_obs"] for u in agg_units])
        rep_exp_mean = _nanmean_unit_stack([u["rep_exp"] for u in agg_units])
        rep_total_obs = np.where(np.isfinite(rep_obs_mean), rep_obs_mean, 0.0)
        rep_expected_g = np.where(np.isfinite(rep_exp_mean), rep_exp_mean, 0.0)
        mean_count_g = _nanmean_unit_stack([u["mean_cnt"] for u in agg_units])
        cond_prob_mean = _nanmean_unit_stack([u["cond_prob"] for u in agg_units])
        cond_prob_g = np.where(np.isfinite(cond_prob_mean), cond_prob_mean, 0.0)
        z_g = _stouffer_unit_stack([u["z"] for u in agg_units])
        z_emp_meta = _stouffer_unit_stack([u["z_emp"] for u in agg_units])
        z_inc_g = _stouffer_unit_stack([u["z_inc"] for u in agg_units])
        z_cond_g = _stouffer_unit_stack([u["z_cond"] for u in agg_units])
        log2fc_g = _nanmean_unit_stack([u["log2fc"] for u in agg_units])
        ccr_g = _nanmean_unit_stack([u["ccr"] for u in agg_units])
        c_obs_mean = _nanmean_unit_stack([u["c_obs"] for u in agg_units])
        c_obs_g = np.where(np.isfinite(c_obs_mean), c_obs_mean, 0.0)
        c_expected_g = _nanmean_unit_stack([u["c_exp"] for u in agg_units]) if is_cozi else None

        fin_zemp = np.isfinite(z_emp_meta)
        z_emp_safe = np.where(fin_zemp, z_emp_meta, 0.0)
        pe_g = np.where(fin_zemp, stats.norm.sf(z_emp_safe), np.nan)
        pa_g = np.where(fin_zemp, stats.norm.cdf(z_emp_safe), np.nan)
        pt_g = np.where(fin_zemp, np.clip(2.0 * np.minimum(pe_g, pa_g), 0.0, 1.0), np.nan)

    # Mask globally never-co-occurring or zero-variance pairs prior to global FDR adjustment.
    pt_g_masked = np.where(any_both_present, pt_g, np.nan)
    if is_symmetric:
        iu, ju = np.triu_indices(n_types, k=0)
        q_ut = adjust_p_values(pt_g_masked[iu, ju], method=p_adjust)
        q_g = np.full((n_types, n_types), np.nan, dtype=np.float64)
        q_g[iu, ju] = q_ut
        q_g[ju, iu] = q_ut
    else:
        q_g = adjust_p_values(pt_g_masked.ravel(), method=p_adjust).reshape(n_types, n_types)

    z_g = np.where(any_both_present, z_g, np.nan)
    z_inc_g = np.where(any_both_present, z_inc_g, np.nan)
    z_cond_g = np.where(any_both_present, z_cond_g, np.nan)
    log2fc_g = np.where(any_both_present, log2fc_g, np.nan)
    pe_g = np.where(any_both_present, pe_g, np.nan)
    pa_g = np.where(any_both_present, pa_g, np.nan)
    pt_g = np.where(any_both_present, pt_g, np.nan)
    q_g = np.where(any_both_present, q_g, np.nan)

    pair_records: List[Dict[str, Any]] = []
    for i, src in enumerate(cell_types):
        for j, tgt in enumerate(cell_types):
            both_present = bool(any_both_present[i, j])
            q_val = float(q_g[i, j]) if both_present else np.nan
            z_val = float(z_g[i, j]) if both_present else np.nan
            p_rec: Dict[str, Any] = {
                "source_type": src,
                "target_type": tgt,
                "eligible": both_present,
                "observed_count": float(rep_total_obs[i, j]),
                "expected_count": float(rep_expected_g[i, j]),
                "conditional_prob": float(cond_prob_g[i, j]) if both_present else np.nan,
                "conditional_cell_ratio": float(ccr_g[i, j]) if both_present else np.nan,
                "log2_fc": float(log2fc_g[i, j]) if both_present else np.nan,
                "z_score": z_val,
                "p_enrich": float(pe_g[i, j]) if both_present else np.nan,
                "p_avoid": float(pa_g[i, j]) if both_present else np.nan,
                "p_two_sided": float(pt_g[i, j]) if both_present else np.nan,
                "q_value": q_val,
                "interaction_class": (
                    _classify_interaction(q_val, z_val, fdr_threshold, z_threshold)
                    if both_present
                    else "Non-significant"
                ),
            }
            if is_cozi and c_expected_g is not None:
                p_rec["cozi_zscore"] = z_val
                p_rec["cozi_incidence_z"] = float(z_inc_g[i, j]) if both_present else np.nan
                p_rec["cozi_conditional_z"] = float(z_cond_g[i, j]) if both_present else np.nan
                p_rec["conditional_score"] = float(c_obs_g[i, j]) if both_present else np.nan
                p_rec["expected_conditional_score"] = (
                    float(c_expected_g[i, j]) if both_present else np.nan
                )
            pair_records.append(p_rec)

    pairwise_df = pd.DataFrame(pair_records)
    ordered_pw_cols = list(PAIRWISE_COLUMNS) + [
        c for c in pairwise_df.columns if c not in PAIRWISE_COLUMNS
    ]
    pairwise_df = pairwise_df[ordered_pw_cols]

    z_matrix = pd.DataFrame(z_g, index=cell_types, columns=cell_types)
    log2fc_matrix = pd.DataFrame(log2fc_g, index=cell_types, columns=cell_types)
    q_matrix = pd.DataFrame(q_g, index=cell_types, columns=cell_types)
    mean_count_matrix = pd.DataFrame(mean_count_g, index=cell_types, columns=cell_types)
    ccr_matrix = pd.DataFrame(ccr_g, index=cell_types, columns=cell_types)
    replicates_df = pd.DataFrame(rep_records)

    cohort_stats_df = _compute_cohort_stats(
        replicates_df=replicates_df,
        cell_types=cell_types,
        sample_col=resolved_sample_col,
        group_map=group_map,
        stat_test=stat_test,
        p_adjust=p_adjust,
        fdr_threshold=fdr_threshold,
        is_symmetric=is_symmetric,
        donor_col=donor_col,
    )

    metadata = {
        "method": norm_method,
        "cell_type_col": resolved_ct_col,
        "sample_col": resolved_sample_col,
        "donor_col": donor_col,
        "n_cells": len(work_df),
        "n_samples": len(sample_slices),
        "n_permutations": n_perm,
        "p_adjust": p_adjust,
        "fdr_threshold": float(fdr_threshold),
        "z_threshold": float(z_threshold),
        "stat_test": stat_test,
        "symmetric": is_symmetric,
        "graph_symmetric": is_graph_symmetric,
        "is_block_diagonal": is_block_diag,
        "graph_mode": graph_res.mode,
        "calibrated": bool(graph_res.params.get("calibrated", True)),
        "graph_params": dict(graph_res.params),
    }
    if n_donors_meta is not None:
        metadata["n_donors"] = n_donors_meta
    if is_cozi:
        metadata["cozi_incidence_z_matrix"] = pd.DataFrame(z_inc_g, index=cell_types, columns=cell_types)
        metadata["cozi_conditional_z_matrix"] = pd.DataFrame(z_cond_g, index=cell_types, columns=cell_types)

    return InteractionResult(
        pairwise_df=pairwise_df,
        z_matrix=z_matrix,
        log2fc_matrix=log2fc_matrix,
        q_matrix=q_matrix,
        mean_count_matrix=mean_count_matrix,
        replicates_df=replicates_df,
        cohort_stats_df=cohort_stats_df,
        cell_types=cell_types,
        graph_result=graph_res,
        metadata=metadata,
        ccr_matrix=ccr_matrix,
    )


def run_cozi_interactions(
    df: Union[pd.DataFrame, Any],
    cell_type_col: str = "cell_type",
    sample_col: Optional[str] = None,
    graph_result: Optional[SpatialGraphResult] = None,
    mode: str = "delaunay",
    hop: int = 1,
    exact_ring: bool = True,
    k: int = 10,
    radius_um: float = 50.0,
    max_edge_um: Optional[float] = None,
    microns_per_pixel: float = 1.0,
    n_permutations: int = 1000,
    p_adjust: str = "fdr_bh",
    fdr_threshold: float = 0.05,
    z_threshold: float = 1.96,
    group_map: Optional[Dict[str, str]] = None,
    stat_test: str = "mann_whitney",
    random_state: Optional[int] = 42,
    *,
    donor_col: Optional[str] = None,
    calibrated: Optional[bool] = None,
    celltype_col: Optional[str] = None,
    scale_factor: Optional[float] = None,
    pixel_size_um: Optional[float] = None,
    seed: Optional[int] = None,
    correction: Optional[str] = None,
) -> InteractionResult:
    """Run bi-directional COZI conditional Z-score and CCR interaction analysis."""
    return run_pairwise_interactions(
        df,
        cell_type_col=cell_type_col,
        sample_col=sample_col,
        graph_result=graph_result,
        mode=mode,
        hop=hop,
        exact_ring=exact_ring,
        k=k,
        radius_um=radius_um,
        max_edge_um=max_edge_um,
        microns_per_pixel=microns_per_pixel,
        n_permutations=n_permutations,
        p_adjust=p_adjust,
        fdr_threshold=fdr_threshold,
        z_threshold=z_threshold,
        group_map=group_map,
        stat_test=stat_test,
        random_state=random_state,
        method="cozi",
        donor_col=donor_col,
        calibrated=calibrated,
        celltype_col=celltype_col,
        scale_factor=scale_factor,
        pixel_size_um=pixel_size_um,
        seed=seed,
        correction=correction,
    )


def _compute_nnd_vector(
    coords_src: np.ndarray,
    coords_tgt: np.ndarray,
    *,
    same_population: bool,
) -> np.ndarray:
    """Query per-cell nearest-neighbor Euclidean distances via ``cKDTree``."""
    n_src = len(coords_src)
    n_tgt = len(coords_tgt)
    if n_src == 0 or n_tgt == 0:
        return np.empty(0, dtype=np.float64)
    if same_population:
        if n_tgt < 2:
            return np.full(n_src, np.nan, dtype=np.float64)
        tree = cKDTree(coords_tgt)
        dists, idxs = tree.query(coords_src, k=2)
        dists = np.atleast_2d(dists)
        idxs = np.atleast_2d(idxs)
        self_idx = np.arange(n_src, dtype=np.int64)
        use_second = idxs[:, 0] == self_idx
        return np.where(use_second, dists[:, 1], dists[:, 0]).astype(np.float64, copy=False)

    tree = cKDTree(coords_tgt)
    dists, _ = tree.query(coords_src, k=1)
    return np.asarray(dists, dtype=np.float64).ravel()


def _resolve_distance_scale_and_coords(
    raw_df_or_adata: Any,
    work_df: pd.DataFrame,
    *,
    scale_factor: float = 1.0,
    calibrated: Optional[bool] = None,
    microns_per_pixel: Optional[float] = None,
    pixel_size_um: Optional[float] = None,
) -> Tuple[np.ndarray, bool, float, str]:
    """Resolve calibrated distance scale honoring ``scale_factor != 1.0`` and double-scale guard."""
    explicit_scale = microns_per_pixel is not None or pixel_size_um is not None
    raw_scale = (
        microns_per_pixel
        if microns_per_pixel is not None
        else (pixel_size_um if pixel_size_um is not None else scale_factor)
    )
    scale = float(raw_scale)

    pre_x, pre_y, coord_unit = _detect_pre_coercion_coord_unit(raw_df_or_adata)
    raw_attrs = _extract_input_iris_attrs(raw_df_or_adata)
    attr_cal = bool(raw_attrs.get("scale_calibrated", False))
    if (
        pre_x is None
        and coord_unit == "um"
        and not _is_canonical_xy_in_um(raw_df_or_adata, work_df)
    ):
        coord_unit = "px"
        if not explicit_scale and scale == 1.0:
            raw_mpp = raw_attrs.get("microns_per_pixel") or raw_attrs.get("scale_factor")
            try:
                if raw_mpp is not None and float(raw_mpp) > 0.0 and np.isfinite(float(raw_mpp)):
                    scale = float(raw_mpp)
            except (TypeError, ValueError):
                pass
    elif not explicit_scale and scale == 1.0 and coord_unit == "px" and attr_cal:
        raw_mpp = raw_attrs.get("microns_per_pixel") or raw_attrs.get("scale_factor")
        try:
            if raw_mpp is not None and float(raw_mpp) > 0.0 and np.isfinite(float(raw_mpp)):
                scale = float(raw_mpp)
        except (TypeError, ValueError):
            pass

    if calibrated is False and coord_unit != "um":
        is_cal = False
    elif calibrated is True:
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError(
                f"scale_factor must be positive and finite when calibrated=True, got {raw_scale!r}."
            )
        is_cal = True
    else:
        is_cal = bool(coord_unit == "um" or scale != 1.0 or explicit_scale or attr_cal)
        if is_cal and (not np.isfinite(scale) or scale <= 0.0):
            raise ValueError(
                f"scale_factor must be positive and finite when calibrated, got {raw_scale!r}."
            )

    eff_scale = 1.0 if (coord_unit == "um" or not is_cal) else scale
    unit_label = "um" if (is_cal or coord_unit == "um") else "px"
    if work_df.empty:
        return np.empty((0, 2), dtype=np.float64), is_cal, eff_scale, unit_label

    if pre_x is not None and pre_y is not None and pre_x in work_df.columns and pre_y in work_df.columns:
        x_arr = pd.to_numeric(work_df[pre_x], errors="coerce").to_numpy(dtype=np.float64)
        y_arr = pd.to_numeric(work_df[pre_y], errors="coerce").to_numpy(dtype=np.float64)
    else:
        x_arr, y_arr = _extract_xy_pixels(work_df)
    coords_all = np.column_stack([x_arr * eff_scale, y_arr * eff_scale])
    return coords_all, is_cal, eff_scale, unit_label


def compute_nearest_neighbor_distances(
    df: Union[pd.DataFrame, Any],
    *,
    cell_type_col: Optional[str] = None,
    sample_col: Optional[str] = None,
    source_type: Optional[str] = None,
    target_type: Optional[str] = None,
    scale_factor: float = 1.0,
    calibrated: Optional[bool] = None,
    celltype_col: Optional[str] = None,
    microns_per_pixel: Optional[float] = None,
    pixel_size_um: Optional[float] = None,
) -> NearestNeighborDistanceResult:
    """Compute sample-isolated pairwise and per-cell nearest-neighbor distances via ``cKDTree``."""
    if celltype_col is not None and cell_type_col is None:
        cell_type_col = celltype_col
    work_df = _coerce_analyzer_df(df)
    coords_all, is_cal, eff_scale, unit_label = _resolve_distance_scale_and_coords(
        df,
        work_df,
        scale_factor=scale_factor,
        calibrated=calibrated,
        microns_per_pixel=microns_per_pixel,
        pixel_size_um=pixel_size_um,
    )
    summary_cols = [
        "source_type",
        "target_type",
        "n_source_cells",
        "n_measured",
        "mean_distance",
        "median_distance",
        "sample_mean_distance",
        "sample_median_distance",
        "std_distance",
        "min_distance",
        "max_distance",
        "q25_distance",
        "q75_distance",
        "unit",
    ]
    if work_df.empty:
        return NearestNeighborDistanceResult(
            summary_df=pd.DataFrame(columns=summary_cols),
            pair_matrix=pd.DataFrame(dtype=np.float64),
            cell_distances=pd.Series(
                np.empty(0, dtype=np.float64),
                index=work_df.index,
                name="nearest_neighbor_distance",
            ),
            replicates_df=pd.DataFrame(),
            cell_types=[],
            unit_label=unit_label,
            metadata={"calibrated": is_cal, "scale_factor": eff_scale, "unit": unit_label},
        )

    ct_req = cell_type_col or COL_CELL_TYPE
    resolved_ct_col = _resolve_cell_type_column(work_df, ct_req)
    cell_types, codes = _extract_cell_types(work_df[resolved_ct_col])
    resolved_sample_col = (
        sample_col
        if (sample_col is not None and sample_col in work_df.columns)
        else (find_sample_column(work_df) or COL_SAMPLE)
    )
    sample_slices = _partition_sample_slices(
        work_df,
        resolved_sample_col if resolved_sample_col in work_df.columns else None,
        fallback_key=COL_SAMPLE,
    )
    finite_xy = np.all(np.isfinite(coords_all), axis=1)

    type_to_code = {ct: idx for idx, ct in enumerate(cell_types)}
    src_types = [str(source_type)] if source_type is not None else list(cell_types)
    tgt_types = [str(target_type)] if target_type is not None else list(cell_types)

    pair_mat = pd.DataFrame(np.nan, index=src_types, columns=tgt_types, dtype=np.float64)
    pooled_pair_mat = pd.DataFrame(np.nan, index=src_types, columns=tgt_types, dtype=np.float64)
    summary_rows: List[Dict[str, Any]] = []
    rep_rows: List[Dict[str, Any]] = []

    for src_ct in src_types:
        src_code = type_to_code.get(src_ct, -999)
        for tgt_ct in tgt_types:
            tgt_code = type_to_code.get(tgt_ct, -999)
            same_pop = src_ct == tgt_ct
            pooled_parts: List[np.ndarray] = []
            sample_means: List[float] = []
            sample_medians: List[float] = []
            total_src_cells = 0

            for s_name, s_idx in sample_slices.items():
                src_idx = s_idx[(codes[s_idx] == src_code) & finite_xy[s_idx]]
                total_src_cells += int(src_idx.size)
                if src_idx.size == 0:
                    continue
                tgt_idx = s_idx[(codes[s_idx] == tgt_code) & finite_xy[s_idx]]
                dists_s = _compute_nnd_vector(
                    coords_all[src_idx],
                    coords_all[tgt_idx],
                    same_population=same_pop,
                )
                valid_d = dists_s[np.isfinite(dists_s)]
                s_mean_d = float(np.mean(valid_d)) if valid_d.size else np.nan
                s_med_d = float(np.median(valid_d)) if valid_d.size else np.nan
                if valid_d.size > 0:
                    pooled_parts.append(valid_d)
                    sample_means.append(s_mean_d)
                    sample_medians.append(s_med_d)
                rep_rows.append(
                    {
                        resolved_sample_col: s_name,
                        "source_type": src_ct,
                        "target_type": tgt_ct,
                        "n_source_cells": int(src_idx.size),
                        "n_measured": int(valid_d.size),
                        "mean_distance": s_mean_d,
                        "median_distance": s_med_d,
                        "std_distance": (
                            float(np.std(valid_d, ddof=1)) if valid_d.size > 1 else 0.0
                        )
                        if valid_d.size
                        else np.nan,
                        "min_distance": float(np.min(valid_d)) if valid_d.size else np.nan,
                        "max_distance": float(np.max(valid_d)) if valid_d.size else np.nan,
                        "unit": unit_label,
                    }
                )

            pooled = (
                np.concatenate(pooled_parts)
                if pooled_parts
                else np.empty(0, dtype=np.float64)
            )
            n_meas = int(pooled.size)
            if n_meas > 0:
                mean_d = float(np.mean(pooled))
                med_d = float(np.median(pooled))
                samp_mean_d = float(np.mean(sample_means)) if sample_means else np.nan
                samp_med_d = float(np.median(sample_medians)) if sample_medians else np.nan
                std_d = float(np.std(pooled, ddof=1)) if n_meas > 1 else 0.0
                min_d = float(np.min(pooled))
                max_d = float(np.max(pooled))
                q25_d, q75_d = (float(v) for v in np.percentile(pooled, [25.0, 75.0]))
                pair_mat.loc[src_ct, tgt_ct] = samp_mean_d
                pooled_pair_mat.loc[src_ct, tgt_ct] = mean_d
            else:
                mean_d = med_d = samp_mean_d = samp_med_d = std_d = min_d = max_d = q25_d = q75_d = np.nan

            summary_rows.append(
                {
                    "source_type": src_ct,
                    "target_type": tgt_ct,
                    "n_source_cells": total_src_cells,
                    "n_measured": n_meas,
                    "mean_distance": mean_d,
                    "median_distance": med_d,
                    "sample_mean_distance": samp_mean_d,
                    "sample_median_distance": samp_med_d,
                    "std_distance": std_d,
                    "min_distance": min_d,
                    "max_distance": max_d,
                    "q25_distance": q25_d,
                    "q75_distance": q75_d,
                    "unit": unit_label,
                }
            )

    cell_dists = np.full(len(work_df), np.nan, dtype=np.float64)
    src_filter_code = type_to_code.get(str(source_type), -999) if source_type is not None else None
    tgt_filter_code = type_to_code.get(str(target_type), -999) if target_type is not None else None

    for s_idx in sample_slices.values():
        fin_idx = s_idx[finite_xy[s_idx]]
        if fin_idx.size == 0:
            continue
        if src_filter_code is not None:
            q_idx = fin_idx[codes[fin_idx] == src_filter_code]
        else:
            q_idx = fin_idx
        if q_idx.size == 0:
            continue

        if tgt_filter_code is None:
            if fin_idx.size < 2:
                continue
            tree_all = cKDTree(coords_all[fin_idx])
            dists_q, idxs_q = tree_all.query(coords_all[q_idx], k=2)
            dists_q = np.atleast_2d(dists_q)
            idxs_q = np.atleast_2d(idxs_q)
            pos_map = {int(g): loc for loc, g in enumerate(fin_idx)}
            q_local = np.array([pos_map[int(g)] for g in q_idx], dtype=np.int64)
            use_second = idxs_q[:, 0] == q_local
            cell_dists[q_idx] = np.where(use_second, dists_q[:, 1], dists_q[:, 0])
        else:
            t_idx = fin_idx[codes[fin_idx] == tgt_filter_code]
            if t_idx.size == 0:
                continue
            if src_filter_code is not None and src_filter_code == tgt_filter_code:
                cell_dists[q_idx] = _compute_nnd_vector(
                    coords_all[q_idx],
                    coords_all[t_idx],
                    same_population=True,
                )
            elif src_filter_code is not None:
                cell_dists[q_idx] = _compute_nnd_vector(
                    coords_all[q_idx],
                    coords_all[t_idx],
                    same_population=False,
                )
            else:
                same_mask = codes[q_idx] == tgt_filter_code
                diff_mask = ~same_mask
                if np.any(same_mask):
                    q_same = q_idx[same_mask]
                    cell_dists[q_same] = _compute_nnd_vector(
                        coords_all[q_same],
                        coords_all[t_idx],
                        same_population=True,
                    )
                if np.any(diff_mask):
                    q_diff = q_idx[diff_mask]
                    cell_dists[q_diff] = _compute_nnd_vector(
                        coords_all[q_diff],
                        coords_all[t_idx],
                        same_population=False,
                    )

    cell_series = pd.Series(
        cell_dists,
        index=work_df.index,
        name="nearest_neighbor_distance",
        dtype=np.float64,
    )
    return NearestNeighborDistanceResult(
        summary_df=pd.DataFrame(summary_rows, columns=summary_cols),
        pair_matrix=pair_mat,
        cell_distances=cell_series,
        pooled_pair_matrix=pooled_pair_mat,
        replicates_df=pd.DataFrame(rep_rows),
        cell_types=cell_types,
        unit_label=unit_label,
        metadata={
            "cell_type_col": resolved_ct_col,
            "sample_col": resolved_sample_col,
            "source_type": source_type,
            "target_type": target_type,
            "calibrated": is_cal,
            "scale_factor": eff_scale,
            "unit": unit_label,
            "n_cells": len(work_df),
            "n_samples": len(sample_slices),
        },
    )


def compute_spatial_co_occurrence(
    df: Union[pd.DataFrame, Any],
    *,
    reference_type: str,
    cell_type_col: Optional[str] = None,
    sample_col: Optional[str] = None,
    radii: Optional[Sequence[float]] = None,
    n_splits: int = 10,
    scale_factor: float = 1.0,
    calibrated: Optional[bool] = None,
    celltype_col: Optional[str] = None,
    microns_per_pixel: Optional[float] = None,
    pixel_size_um: Optional[float] = None,
) -> pd.DataFrame:
    """Compute Squidpy-style interval co-occurrence ratio ``P(B | A, r in [r_m, r_{m+1}]) / P(B)``."""
    if celltype_col is not None and cell_type_col is None:
        cell_type_col = celltype_col
    work_df = _coerce_analyzer_df(df)
    coords_all, _, eff_scale, unit_label = _resolve_distance_scale_and_coords(
        df,
        work_df,
        scale_factor=scale_factor,
        calibrated=calibrated,
        microns_per_pixel=microns_per_pixel,
        pixel_size_um=pixel_size_um,
    )

    out_cols = [
        "reference_type",
        "target_type",
        "r_min",
        "r_max",
        "r_mid",
        "radius_interval",
        "observed_pairs",
        "total_reference_neighbors",
        "conditional_prob",
        "baseline_prob",
        "co_occurrence_ratio",
        "unit",
    ]
    if work_df.empty:
        return pd.DataFrame(columns=out_cols)

    ct_req = cell_type_col or COL_CELL_TYPE
    resolved_ct_col = _resolve_cell_type_column(work_df, ct_req)
    cell_types, codes = _extract_cell_types(work_df[resolved_ct_col])
    if not cell_types:
        return pd.DataFrame(columns=out_cols)

    type_to_code = {ct: i for i, ct in enumerate(cell_types)}
    ref_str = str(reference_type)
    if ref_str not in type_to_code:
        raise KeyError(
            f"reference_type {reference_type!r} not found in cell types {cell_types!r}."
        )
    ref_code = type_to_code[ref_str]

    resolved_sample_col = (
        sample_col
        if (sample_col is not None and sample_col in work_df.columns)
        else find_sample_column(work_df)
    )
    sample_slices = _partition_sample_slices(
        work_df,
        resolved_sample_col,
        fallback_key=COL_SAMPLE,
    )
    finite_xy = np.all(np.isfinite(coords_all), axis=1)
    valid_global = (codes >= 0) & finite_xy
    n_valid = int(np.sum(valid_global))
    if n_valid < 2:
        return pd.DataFrame(columns=out_cols)

    n_types = len(cell_types)
    base_counts = np.bincount(codes[valid_global], minlength=n_types).astype(np.float64)
    p_baseline = base_counts / float(n_valid)

    if radii is not None:
        edges = np.asarray(list(radii), dtype=np.float64)
        if edges.size == 1:
            edges = np.array([0.0, float(edges[0])], dtype=np.float64)
        if edges.size < 2 or not np.all(np.isfinite(edges)):
            raise ValueError(f"radii must contain at least 2 finite monotonic edges, got {radii!r}.")
        edges = np.unique(np.sort(edges))
        if edges.size < 2:
            raise ValueError(f"radii must contain at least 2 distinct edges, got {radii!r}.")
    else:
        n_sp = max(1, int(n_splits))
        max_diag = 0.0
        for s_idx in sample_slices.values():
            s_fin = s_idx[valid_global[s_idx]]
            if s_fin.size < 2:
                continue
            pts = coords_all[s_fin]
            dx = float(np.max(pts[:, 0]) - np.min(pts[:, 0]))
            dy = float(np.max(pts[:, 1]) - np.min(pts[:, 1]))
            max_diag = max(max_diag, float(np.hypot(dx, dy)))
        max_r = max(0.5 * max_diag, 10.0 * eff_scale)
        edges = np.linspace(0.0, max_r, n_sp + 1, dtype=np.float64)

    n_bins = int(edges.size - 1)
    r_min_all = float(edges[0])
    r_max_all = float(edges[-1])
    bin_counts = np.zeros((n_bins, n_types), dtype=np.float64)
    weighted_base_num = np.zeros((n_bins, n_types), dtype=np.float64)
    ref_weighted_p0 = np.zeros(n_types, dtype=np.float64)
    total_ref_cells = 0.0

    for s_idx in sample_slices.values():
        s_valid = s_idx[valid_global[s_idx]]
        if s_valid.size < 2:
            continue
        s_coords = coords_all[s_valid]
        s_types = codes[s_valid]
        ref_pos = np.flatnonzero(s_types == ref_code)
        if ref_pos.size == 0:
            continue

        # Exact sample finite-population CSR baseline excluding the reference cell itself.
        s_counts = np.bincount(s_types, minlength=n_types).astype(np.float64)
        denom_s = float(s_valid.size - 1)
        p0_s = s_counts / denom_s
        p0_s[ref_code] = max(0.0, s_counts[ref_code] - 1.0) / denom_s
        ref_weighted_p0 += float(ref_pos.size) * p0_s
        total_ref_cells += float(ref_pos.size)

        s_bin_counts = np.zeros((n_bins, n_types), dtype=np.float64)
        all_tree = cKDTree(s_coords)
        n_s = int(s_coords.shape[0])
        dx_s = float(np.max(s_coords[:, 0]) - np.min(s_coords[:, 0]))
        dy_s = float(np.max(s_coords[:, 1]) - np.min(s_coords[:, 1]))
        bbox_area_s = max(dx_s * dy_s, 1e-9)
        est_nbrs = min(
            n_s,
            max(16, int(math.ceil(n_s * math.pi * (r_max_all * r_max_all) / bbox_area_s))),
        )
        chunk_len = max(64, min(int(ref_pos.size), 4_000_000 // max(1, est_nbrs)))
        for start_ref in range(0, int(ref_pos.size), chunk_len):
            ref_chunk = ref_pos[start_ref : start_ref + chunk_len]
            ref_tree = cKDTree(s_coords[ref_chunk])
            sdm = ref_tree.sparse_distance_matrix(
                all_tree,
                max_distance=r_max_all + 1e-12,
                output_type="coo_matrix",
            )
            if sdm.nnz == 0:
                continue
            q_locals = ref_chunk[sdm.row]
            nb_idx = sdm.col
            dists = sdm.data
            in_range = (
                (nb_idx != q_locals)
                & (dists >= r_min_all - 1e-12)
                & (dists <= r_max_all + 1e-12)
            )
            if not np.any(in_range):
                continue
            d_keep = dists[in_range]
            t_keep = s_types[nb_idx[in_range]]
            b_idx = np.clip(np.searchsorted(edges, d_keep, side="left") - 1, 0, n_bins - 1)
            flat_bt = b_idx * n_types + t_keep
            s_bin_counts += np.bincount(flat_bt, minlength=n_bins * n_types).reshape(
                n_bins, n_types
            )

        bin_counts += s_bin_counts
        t_sm = s_bin_counts.sum(axis=1)
        weighted_base_num += t_sm[:, None] * p0_s[None, :]

    fallback_base = (
        ref_weighted_p0 / total_ref_cells if total_ref_cells > 0.0 else p_baseline
    )

    rows: List[Dict[str, Any]] = []
    for m in range(n_bins):
        r0 = float(edges[m])
        r1 = float(edges[m + 1])
        r_mid = 0.5 * (r0 + r1)
        interval_lbl = f"[{r0:.4g}, {r1:.4g}]"
        total_m = float(bin_counts[m].sum())
        for j, tgt in enumerate(cell_types):
            obs_p = int(round(bin_counts[m, j]))
            cond_p = float(bin_counts[m, j] / total_m) if total_m > 0.0 else float(np.nan)
            base_p = (
                float(weighted_base_num[m, j] / total_m)
                if total_m > 0.0
                else float(fallback_base[j])
            )
            ratio = (
                float(cond_p / base_p)
                if (total_m > 0.0 and base_p > 0.0)
                else float(np.nan)
            )
            rows.append(
                {
                    "reference_type": ref_str,
                    "target_type": tgt,
                    "r_min": r0,
                    "r_max": r1,
                    "r_mid": r_mid,
                    "radius_interval": interval_lbl,
                    "observed_pairs": obs_p,
                    "total_reference_neighbors": int(round(total_m)),
                    "conditional_prob": cond_p,
                    "baseline_prob": base_p,
                    "co_occurrence_ratio": ratio,
                    "unit": unit_label,
                }
            )

    return pd.DataFrame(rows, columns=out_cols)


def _compute_cohort_stats(
    replicates_df: pd.DataFrame,
    cell_types: List[str],
    sample_col: str,
    group_map: Optional[Dict[str, str]],
    stat_test: str,
    p_adjust: str,
    fdr_threshold: float,
    is_symmetric: bool,
    value_col: str = "z_score",
    donor_col: Optional[str] = None,
) -> pd.DataFrame:
    """Compute sample- or donor-level biological group comparisons per cell-type pair."""
    if group_map is None or replicates_df.empty:
        return pd.DataFrame(columns=COHORT_STATS_COLUMNS)

    mapped_df = replicates_df[replicates_df["group"] != "Unassigned"].copy()
    if "eligible" in mapped_df.columns:
        mapped_df = mapped_df[mapped_df["eligible"].fillna(False).astype(bool)]
    if mapped_df.empty or mapped_df["group"].nunique() < 2:
        return pd.DataFrame(columns=COHORT_STATS_COLUMNS)

    eff_donor_col = donor_col if (donor_col is not None and donor_col in mapped_df.columns) else None
    if eff_donor_col is not None:
        mapped_df = _drop_missing_donors(mapped_df, eff_donor_col)
        if mapped_df.empty or mapped_df["group"].nunique() < 2:
            return pd.DataFrame(columns=COHORT_STATS_COLUMNS)
    unique_rows: List[Dict[str, Any]] = []
    mirror_flags: List[bool] = []
    for i, src in enumerate(cell_types):
        start_j = i if is_symmetric else 0
        for j in range(start_j, len(cell_types)):
            tgt = cell_types[j]
            sub = mapped_df[
                (mapped_df["source_type"] == src) & (mapped_df["target_type"] == tgt)
            ]
            if sub.empty or sub[value_col].dropna().empty:
                continue
            comp_list = run_group_comparison(
                sub,
                value_col=value_col,
                group_col="group",
                sample_col=sample_col,
                donor_col=eff_donor_col,
                aggregate_by_sample=True,
                test=stat_test,
                correction=p_adjust,
                alpha=fdr_threshold,
                _warn_donor=False,
            )
            for item in comp_list:
                row = item.to_dict()
                row["source_type"] = src
                row["target_type"] = tgt
                row["pair"] = f"{src} <-> {tgt}" if is_symmetric else f"{src} -> {tgt}"
                unique_rows.append(row)
                mirror_flags.append(bool(is_symmetric and i != j))

    if not unique_rows:
        return pd.DataFrame(columns=COHORT_STATS_COLUMNS)

    if len(unique_rows) > 1 and p_adjust.lower().strip() != "tukey":
        raw_ps = [r["p_value"] for r in unique_rows]
        adj_qs = adjust_p_values(raw_ps, method=p_adjust)
        for row, q_val in zip(unique_rows, adj_qs):
            q_clean = float(q_val) if np.isfinite(q_val) else float(np.nan)
            omn_p = row.get("omnibus_p_value")
            omn_ok = omn_p is None or (np.isfinite(omn_p) and float(omn_p) < fdr_threshold)
            row["q_value"] = q_clean
            row["significant"] = bool(np.isfinite(q_clean) and q_clean < fdr_threshold and omn_ok)
            row["significance_label"] = (
                format_significance(q_clean, mode="stars")
                if (not np.isfinite(q_clean) or omn_ok)
                else "ns"
            )

    stat_rows: List[Dict[str, Any]] = []
    for row, should_mirror in zip(unique_rows, mirror_flags):
        stat_rows.append(row)
        if should_mirror:
            mirror = dict(row)
            mirror["source_type"] = row["target_type"]
            mirror["target_type"] = row["source_type"]
            mirror["pair"] = f"{mirror['source_type']} <-> {mirror['target_type']}"
            stat_rows.append(mirror)

    out_df = pd.DataFrame(stat_rows)
    ordered_cols = [c for c in COHORT_STATS_COLUMNS if c in out_df.columns]
    extra_cols = [c for c in out_df.columns if c not in ordered_cols]
    return out_df[ordered_cols + extra_cols]


__all__ = [
    "COHORT_STATS_COLUMNS",
    "InteractionResult",
    "NearestNeighborDistanceResult",
    "PAIRWISE_COLUMNS",
    "compute_nearest_neighbor_distances",
    "compute_spatial_co_occurrence",
    "run_cozi_interactions",
    "run_pairwise_interactions",
]
