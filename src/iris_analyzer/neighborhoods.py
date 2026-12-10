"""IRIS Analyzer Cellular Neighborhoods and Spatial-LDA engine.

- ``run_moving_window_cn``: moving-window k-NN/radius compositions, ``K-Means`` (auto ``<=50k`` exact / ``>50k`` MiniBatch) or ``Leiden`` clustering, log2 enrichment, and Delaunay coordination Z-scores
- ``run_spatial_lda``: variational EM with Jacobi-CG/SuperLU ADMM spatial prior smoothing over sample-isolated Delaunay graphs
- ``compute_cn_replicates_df`` & ``compute_cn_cohort_stats``: sample-level CN abundance and FDR-adjusted cohort testing
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial import cKDTree
from scipy.special import digamma, gammaln, polygamma, softmax
from sklearn.cluster import KMeans, MiniBatchKMeans

from iris_analyzer.graph import (
    _assign_obs_column_safe,
    _coerce_analyzer_df,
    _is_anndata_obj,
    _sanitize_df_for_h5ad_safe,
    _sanitize_uns_value,
    build_spatial_graph,
    normalize_graph_mode,
)
from iris_analyzer.interactions import (
    _build_indicator_matrix,
    _build_norm_group_lookup,
    _compute_cozi_from_labels,
    _extract_cell_types,
    _normalize_interaction_method,
    _resolve_cell_type_column,
)
from iris_common.engine.statistics import (
    adjust_p_values,
    format_significance,
    run_group_comparison,
)
from iris_common.schema import (
    COL_SAMPLE,
    COL_X,
    COL_Y,
    X_COORD_ALIASES,
    Y_COORD_ALIASES,
    ensure_canonical_dataframe,
    find_sample_column,
    normalize_sample_id,
)

_LDA_ALPHA_FLOOR: float = 1e-5


@dataclass
class SpatialLDAResult:
    """Results from Spatial-LDA spatial topic modeling."""

    updated_df: pd.DataFrame
    topic_probabilities: np.ndarray
    topic_word_matrix: np.ndarray
    cell_types: List[str]
    topic_entropy: np.ndarray
    difference_l1_norm: float
    elbo_history: List[float]
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def composition_df(self) -> pd.DataFrame:
        """Return ``topic_word_matrix`` labeled with topic/CN names and cell types."""
        cn_names = self.metadata.get(
            "cn_names", [f"Topic {i}" for i in range(self.topic_word_matrix.shape[0])]
        )
        return pd.DataFrame(
            self.topic_word_matrix,
            index=cn_names,
            columns=self.cell_types,
        )

    @composition_df.setter
    def composition_df(self, value: pd.DataFrame) -> None:
        if isinstance(value, pd.DataFrame):
            arr = np.asarray(value.to_numpy(dtype=np.float64), dtype=np.float64)
            self.topic_word_matrix = arr
            if len(value.index) == arr.shape[0]:
                self.metadata["cn_names"] = [str(x) for x in value.index]
            self.cell_types = [str(c) for c in value.columns]

    @property
    def log2_enrichment_df(self) -> pd.DataFrame:
        """Return ``log2_enrichment`` labeled with topic/CN names and cell types."""
        cn_names = self.metadata.get(
            "cn_names", [f"Topic {i}" for i in range(self.topic_word_matrix.shape[0])]
        )
        enr = self.metadata.get("log2_enrichment")
        if enr is None:
            return pd.DataFrame(index=cn_names, columns=self.cell_types, dtype=np.float64)
        return pd.DataFrame(enr, index=cn_names, columns=self.cell_types)

    @log2_enrichment_df.setter
    def log2_enrichment_df(self, value: pd.DataFrame) -> None:
        if isinstance(value, pd.DataFrame):
            arr = np.asarray(value.to_numpy(dtype=np.float64), dtype=np.float64)
            self.metadata["log2_enrichment"] = arr
            if len(value.index) == arr.shape[0]:
                self.metadata["cn_names"] = [str(x) for x in value.index]
            if len(value.columns) > 0:
                self.cell_types = [str(c) for c in value.columns]

    @property
    def stats_df(self) -> pd.DataFrame:
        """Return cohort group comparison stats stored in ``metadata``."""
        df = self.metadata.get("cohort_stats_df")
        if df is None:
            df = self.metadata.get("stats_df")
        return df if isinstance(df, pd.DataFrame) else pd.DataFrame()

    @stats_df.setter
    def stats_df(self, value: pd.DataFrame) -> None:
        self.metadata["cohort_stats_df"] = value
        self.metadata["stats_df"] = value

    def write_to_anndata(self, adata: Any) -> Any:
        """Write Spatial-LDA cell annotations, topic probabilities, and matrices into *adata*."""
        if not _is_anndata_obj(adata):
            raise TypeError(f"Expected anndata.AnnData, got {type(adata).__name__}.")
        if len(self.updated_df) != int(adata.n_obs):
            raise ValueError(
                f"AnnData n_obs ({adata.n_obs}) does not match updated_df length ({len(self.updated_df)})."
            )

        topic_cols = [
            col for col in self.updated_df.columns if str(col).startswith("Topic_") and str(col).endswith("_Prob")
        ]
        for col in (
            "Cellular_Neighborhood",
            "Cellular_Neighborhood_ID",
            "SpatialLDA_MaxProb",
            "SpatialLDA_Entropy",
            *topic_cols,
        ):
            if col in self.updated_df.columns:
                _assign_obs_column_safe(adata, col, self.updated_df[col].to_numpy())

        adata.obsm["X_spatial_lda"] = np.asarray(self.topic_probabilities, dtype=np.float64)
        adata.uns["iris_spatial_lda"] = {
            "topic_word_matrix": np.asarray(self.topic_word_matrix, dtype=np.float64),
            "cell_types": [str(ct) for ct in self.cell_types],
            "difference_l1_norm": float(self.difference_l1_norm),
            "elbo_history": [float(v) for v in self.elbo_history],
            "metadata": _sanitize_uns_value(self.metadata),
        }
        return adata


@dataclass
class MovingWindowCNResult:
    """Results from Moving-Window or COZI Cellular Neighborhood discovery."""

    updated_df: pd.DataFrame
    centers: np.ndarray
    log2_enrichment: np.ndarray
    cell_types: List[str]
    replicates_df: pd.DataFrame
    inter_cn_coordination: Optional[pd.DataFrame] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    baseline_proportions: Optional[np.ndarray] = None
    inter_cn_ccr: Optional[pd.DataFrame] = None

    @property
    def composition_df(self) -> pd.DataFrame:
        """Return ``centers`` composition matrix labeled with CN names and cell types."""
        cn_names = self.metadata.get(
            "cn_names", [f"CN {i}" for i in range(self.centers.shape[0])]
        )
        return pd.DataFrame(
            self.centers,
            index=cn_names,
            columns=self.cell_types,
        )

    @composition_df.setter
    def composition_df(self, value: pd.DataFrame) -> None:
        if isinstance(value, pd.DataFrame):
            arr = np.asarray(value.to_numpy(dtype=np.float64), dtype=np.float64)
            self.centers = arr
            if len(value.index) == arr.shape[0]:
                self.metadata["cn_names"] = [str(x) for x in value.index]
            self.cell_types = [str(c) for c in value.columns]

    @property
    def log2_enrichment_df(self) -> pd.DataFrame:
        """Return ``log2_enrichment`` labeled with CN names and cell types."""
        cn_names = self.metadata.get(
            "cn_names", [f"CN {i}" for i in range(self.centers.shape[0])]
        )
        return pd.DataFrame(
            self.log2_enrichment,
            index=cn_names,
            columns=self.cell_types,
        )

    @log2_enrichment_df.setter
    def log2_enrichment_df(self, value: pd.DataFrame) -> None:
        if isinstance(value, pd.DataFrame):
            arr = np.asarray(value.to_numpy(dtype=np.float64), dtype=np.float64)
            self.log2_enrichment = arr
            if len(value.index) == arr.shape[0]:
                self.metadata["cn_names"] = [str(x) for x in value.index]
            if len(value.columns) > 0:
                self.cell_types = [str(c) for c in value.columns]

    @property
    def stats_df(self) -> pd.DataFrame:
        """Return cohort group comparison stats stored in ``metadata``."""
        df = self.metadata.get("cohort_stats_df")
        if df is None:
            df = self.metadata.get("stats_df")
        return df if isinstance(df, pd.DataFrame) else pd.DataFrame()

    @stats_df.setter
    def stats_df(self, value: pd.DataFrame) -> None:
        self.metadata["cohort_stats_df"] = value
        self.metadata["stats_df"] = value

    def write_to_anndata(self, adata: Any) -> Any:
        """Write cellular neighborhood assignments, enrichment, and coordination into *adata*."""
        if not _is_anndata_obj(adata):
            raise TypeError(f"Expected anndata.AnnData, got {type(adata).__name__}.")
        if len(self.updated_df) != int(adata.n_obs):
            raise ValueError(
                f"AnnData n_obs ({adata.n_obs}) does not match updated_df length ({len(self.updated_df)})."
            )

        for col in (
            "Cellular_Neighborhood",
            "Cellular_Neighborhood_ID",
            "Spatial_Context",
        ):
            if col in self.updated_df.columns:
                _assign_obs_column_safe(adata, col, self.updated_df[col].to_numpy())

        adata.uns["iris_neighborhoods"] = {
            "method": str(self.metadata.get("method", "Moving Window")),
            "centers": np.asarray(self.centers, dtype=np.float64),
            "log2_enrichment": np.asarray(self.log2_enrichment, dtype=np.float64),
            "cell_types": [str(ct) for ct in self.cell_types],
            "replicates": _sanitize_df_for_h5ad_safe(self.replicates_df),
            "inter_cn_coordination": (
                _sanitize_df_for_h5ad_safe(self.inter_cn_coordination)
                if self.inter_cn_coordination is not None
                else pd.DataFrame()
            ),
            "inter_cn_ccr": (
                _sanitize_df_for_h5ad_safe(self.inter_cn_ccr)
                if self.inter_cn_ccr is not None
                else pd.DataFrame()
            ),
            "baseline_proportions": (
                np.asarray(self.baseline_proportions, dtype=np.float64)
                if self.baseline_proportions is not None
                else np.empty(0, dtype=np.float64)
            ),
            "metadata": _sanitize_uns_value(self.metadata),
        }
        return adata


def _resolve_xy_arrays(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Extract float64 ``(x_px, y_px)`` arrays from *df* without mutating it."""
    if COL_X in df.columns and COL_Y in df.columns:
        x_col, y_col = COL_X, COL_Y
    else:
        lower_map = {str(c).strip().lower(): str(c) for c in df.columns}
        x_col = None
        y_col = None
        for alias in X_COORD_ALIASES:
            if alias in df.columns and pd.api.types.is_numeric_dtype(df[alias]):
                x_col = alias
                break
            if alias.lower() in lower_map and pd.api.types.is_numeric_dtype(
                df[lower_map[alias.lower()]]
            ):
                x_col = lower_map[alias.lower()]
                break
        for alias in Y_COORD_ALIASES:
            if alias in df.columns and pd.api.types.is_numeric_dtype(df[alias]):
                y_col = alias
                break
            if alias.lower() in lower_map and pd.api.types.is_numeric_dtype(
                df[lower_map[alias.lower()]]
            ):
                y_col = lower_map[alias.lower()]
                break
        if x_col is None or y_col is None:
            canon = ensure_canonical_dataframe(df, inplace=False, require_coordinates=True)
            x_col, y_col = COL_X, COL_Y
            return (
                pd.to_numeric(canon[x_col], errors="coerce").to_numpy(dtype=np.float64),
                pd.to_numeric(canon[y_col], errors="coerce").to_numpy(dtype=np.float64),
            )
    return (
        pd.to_numeric(df[x_col], errors="coerce").to_numpy(dtype=np.float64),
        pd.to_numeric(df[y_col], errors="coerce").to_numpy(dtype=np.float64),
    )


def _resolve_sample_slices(
    df: pd.DataFrame,
    sample_col: Optional[str],
) -> Tuple[Optional[str], Dict[str, np.ndarray]]:
    """Resolve sample column and positional row index arrays per sample."""
    resolved_sample = sample_col if (sample_col and sample_col in df.columns) else None
    if resolved_sample is None:
        resolved_sample = find_sample_column(df)

    if resolved_sample is None or len(df) == 0:
        return resolved_sample, {"Sample_0": np.arange(len(df), dtype=np.int64)}

    raw_series = df[resolved_sample]
    str_vals = raw_series.astype("string").str.strip()
    is_missing = (
        raw_series.isna()
        | (str_vals == "")
        | str_vals.str.lower().isin({"nan", "none", "<na>"})
    )
    sample_vals = str_vals.where(~is_missing, other="Sample_0").astype(str).to_numpy()
    slices: Dict[str, np.ndarray] = {}
    for pos, name in enumerate(sample_vals):
        slices.setdefault(name, []).append(pos)
    return resolved_sample, {
        k: np.asarray(v, dtype=np.int64) for k, v in slices.items()
    }


def _build_window_count_matrix(
    x_px: np.ndarray,
    y_px: np.ndarray,
    codes: np.ndarray,
    n_classes: int,
    sample_slices: Dict[str, np.ndarray],
    *,
    mode: str = "knn",
    k_neighbors: int = 10,
    radius_um: float = 50.0,
    include_self: bool = True,
    microns_per_pixel: float = 1.0,
) -> np.ndarray:
    """Build per-sample neighborhood count matrix ``W`` of shape ``(N, n_classes)``."""
    n_cells = len(codes)
    counts = np.zeros((n_cells, n_classes), dtype=np.float64)
    if n_cells == 0 or n_classes == 0:
        return counts

    one_hot = np.zeros((n_cells, n_classes), dtype=np.float64)
    valid_cls = (codes >= 0) & (codes < n_classes)
    if np.any(valid_cls):
        rows = np.flatnonzero(valid_cls)
        one_hot[rows, codes[rows]] = 1.0

    norm_mode = str(mode).strip().lower().replace("-", "_").replace(" ", "_")
    is_radius = norm_mode in ("radius", "radius_um", "radius_(um)", "radius_(µm)")
    scale = float(microns_per_pixel) if microns_per_pixel > 0 else 1.0

    for idx in sample_slices.values():
        if idx.size == 0:
            continue
        coords_um = np.column_stack([x_px[idx], y_px[idx]]) * scale
        valid_xy = np.all(np.isfinite(coords_um), axis=1)
        valid_local = np.flatnonzero(valid_xy & valid_cls[idx])
        n_valid = valid_local.size
        if n_valid == 0:
            continue

        sub_coords = coords_um[valid_local]
        tree = cKDTree(sub_coords)

        row_parts: List[np.ndarray] = []
        col_parts: List[np.ndarray] = []

        if is_radius:
            r_eff = max(float(radius_um), 0.0)
            nbs_list = tree.query_ball_point(sub_coords, r=r_eff)
            for q_pos, nb_list in enumerate(nbs_list):
                if not include_self:
                    nb_arr = [nb for nb in nb_list if nb != q_pos]
                else:
                    nb_arr = nb_list
                if nb_arr:
                    q_global = int(idx[valid_local[q_pos]])
                    nb_globals = idx[valid_local[np.asarray(nb_arr, dtype=np.int64)]]
                    row_parts.append(np.full(nb_globals.size, q_global, dtype=np.int64))
                    col_parts.append(nb_globals)
        else:
            k_req = max(1, int(k_neighbors))
            if include_self:
                k_eff = min(k_req, n_valid)
                _, nn_idx = tree.query(sub_coords, k=k_eff)
                if nn_idx.ndim == 1:
                    nn_idx = nn_idx[:, np.newaxis]
                q_globals = idx[valid_local]
                nb_globals = idx[valid_local[nn_idx.ravel()]]
                row_parts.append(np.repeat(q_globals, k_eff))
                col_parts.append(nb_globals)
            else:
                if n_valid <= 1:
                    continue
                k_query = min(k_req + 1, n_valid)
                _, nn_idx = tree.query(sub_coords, k=k_query)
                if nn_idx.ndim == 1:
                    nn_idx = nn_idx[:, np.newaxis]
                k_keep = min(k_req, n_valid - 1)
                for q_pos in range(n_valid):
                    cand = [int(nb) for nb in nn_idx[q_pos] if int(nb) != q_pos][:k_keep]
                    if cand:
                        q_global = int(idx[valid_local[q_pos]])
                        nb_globals = idx[valid_local[np.asarray(cand, dtype=np.int64)]]
                        row_parts.append(np.full(nb_globals.size, q_global, dtype=np.int64))
                        col_parts.append(nb_globals)

        if row_parts:
            r_all = np.concatenate(row_parts)
            c_all = np.concatenate(col_parts)
            adj_win = sp.csr_matrix(
                (np.ones(r_all.size, dtype=np.float64), (r_all, c_all)),
                shape=(n_cells, n_cells),
            )
            counts += adj_win @ one_hot

    return counts


def _build_delaunay_difference_matrix(
    df: pd.DataFrame,
    sample_col: Optional[str],
    microns_per_pixel: float,
    max_edge_um: Optional[float] = None,
) -> Tuple[sp.csr_matrix, sp.csr_matrix, Dict[str, np.ndarray]]:
    """Build undirected Delaunay incidence matrix ``D`` ``(E, N)`` and adjacency ``A``."""
    n_cells = len(df)
    if n_cells == 0:
        empty_d = sp.csr_matrix((0, 0), dtype=np.float64)
        empty_a = sp.csr_matrix((0, 0), dtype=bool)
        return empty_d, empty_a, {}

    graph_res = build_spatial_graph(
        df,
        mode="delaunay",
        hop=1,
        max_edge_um=max_edge_um,
        microns_per_pixel=microns_per_pixel,
        sample_col=sample_col,
        symmetric=True,
    )
    adj = graph_res.adjacency
    tri_u = sp.triu(adj, k=1)
    u_idx, v_idx = tri_u.nonzero()
    n_edges = u_idx.size
    if n_edges == 0:
        return sp.csr_matrix((0, n_cells), dtype=np.float64), adj, graph_res.sample_slices

    rows = np.concatenate([np.arange(n_edges, dtype=np.int64), np.arange(n_edges, dtype=np.int64)])
    cols = np.concatenate([u_idx.astype(np.int64), v_idx.astype(np.int64)])
    vals = np.concatenate([np.ones(n_edges, dtype=np.float64), -np.ones(n_edges, dtype=np.float64)])
    diff_mat = sp.csr_matrix((vals, (rows, cols)), shape=(n_edges, n_cells))
    return diff_mat, adj, graph_res.sample_slices


def _normalized_shannon_entropy(probs: np.ndarray) -> np.ndarray:
    """Compute normalized Shannon entropy in ``[0, 1]`` for rows of ``probs``."""
    n_cells, n_topics = probs.shape
    if n_cells == 0:
        return np.zeros(0, dtype=np.float64)
    if n_topics <= 1:
        return np.zeros(n_cells, dtype=np.float64)
    p_safe = np.clip(probs, 1e-16, 1.0)
    raw_ent = -np.sum(probs * np.log(p_safe), axis=1)
    norm_ent = raw_ent / math.log(float(n_topics))
    return np.clip(norm_ent, 0.0, 1.0)


def compute_cn_replicates_df(
    df: Union[pd.DataFrame, Any],
    *,
    cn_col: str = "Cellular_Neighborhood",
    cn_id_col: str = "Cellular_Neighborhood_ID",
    sample_col: Optional[str] = None,
    cn_names: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Aggregate per-sample CN counts and proportions including zero-count entries."""
    work_df = _coerce_analyzer_df(df)
    cols = [
        COL_SAMPLE,
        "Cellular_Neighborhood",
        "Cellular_Neighborhood_ID",
        "cell_count",
        "total_sample_cells",
        "proportion",
        "percentage",
    ]
    if work_df.empty or cn_col not in work_df.columns:
        return pd.DataFrame(columns=cols)

    resolved_sample, sample_slices = _resolve_sample_slices(work_df, sample_col)
    if cn_names is None:
        if cn_id_col in work_df.columns:
            pairs = (
                work_df[[cn_id_col, cn_col]]
                .dropna()
                .drop_duplicates()
                .sort_values(cn_id_col)
            )
            pairs = pairs[pd.to_numeric(pairs[cn_id_col], errors="coerce").fillna(-1) >= 0]
            ordered_ids = [int(v) for v in pairs[cn_id_col].tolist()]
            ordered_names = [str(v) for v in pairs[cn_col].tolist()]
        else:
            ordered_names = sorted(
                s for s in work_df[cn_col].dropna().astype(str).unique().tolist() if s != "Unassigned"
            )
            ordered_ids = list(range(len(ordered_names)))
    else:
        ordered_names = [str(n) for n in cn_names]
        ordered_ids = list(range(len(ordered_names)))

    rows: List[Dict[str, Any]] = []
    for sample_name, idx in sample_slices.items():
        sub = work_df.iloc[idx]
        if cn_id_col in sub.columns:
            ids_num = pd.to_numeric(sub[cn_id_col], errors="coerce")
            valid_ids = ids_num[ids_num >= 0]
            vc = valid_ids.value_counts().to_dict()
            use_id = True
            total_cells = int(len(valid_ids))
        else:
            valid_sub = sub[sub[cn_col].notna() & (sub[cn_col].astype(str) != "Unassigned")]
            vc = valid_sub[cn_col].astype(str).value_counts().to_dict()
            use_id = False
            total_cells = int(len(valid_sub))

        for cid, cname in zip(ordered_ids, ordered_names):
            cnt = int(vc.get(cid if use_id else cname, 0))
            prop = float(cnt / total_cells) if total_cells > 0 else 0.0
            rows.append(
                {
                    COL_SAMPLE: sample_name,
                    "Cellular_Neighborhood": cname,
                    "Cellular_Neighborhood_ID": int(cid),
                    "cell_count": cnt,
                    "total_sample_cells": total_cells,
                    "proportion": prop,
                    "percentage": prop * 100.0,
                }
            )

    return pd.DataFrame(rows, columns=cols)


def compute_cn_cohort_stats(
    replicates_df: pd.DataFrame,
    group_map: Dict[str, str],
    *,
    value_col: str = "percentage",
    stat_test: str = "mann_whitney",
    correction: str = "fdr_bh",
    p_adjust: Optional[str] = None,
    cn_names: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Run sample-level group comparisons across all CNs with cross-CN multiple-testing adjustment."""
    if replicates_df is None or replicates_df.empty or not group_map:
        return pd.DataFrame()

    eff_correction = p_adjust if p_adjust is not None else correction

    exact_gm, norm_unique_gm = _build_norm_group_lookup(group_map)
    if exact_gm is None:
        return pd.DataFrame()

    def _map_cn_group(sample_val: Any) -> Optional[str]:
        s_str = str(sample_val)
        if s_str in exact_gm:
            return exact_gm[s_str]
        nid = normalize_sample_id(s_str)
        if nid and nid in norm_unique_gm:
            return norm_unique_gm[nid]
        return None

    work = replicates_df.copy()
    work["_CohortGroup"] = work[COL_SAMPLE].map(_map_cn_group)
    work = work.dropna(subset=["_CohortGroup"])
    if work.empty or work["_CohortGroup"].nunique() < 2:
        return pd.DataFrame()

    stat_tables: List[pd.DataFrame] = []
    present_cns = list(dict.fromkeys(work["Cellular_Neighborhood"].astype(str).tolist()))
    if cn_names is not None:
        requested = [str(name) for name in cn_names]
        present_set = set(present_cns)
        ordered_cns = [name for name in requested if name in present_set] + [
            name for name in present_cns if name not in requested
        ]
    else:
        ordered_cns = present_cns

    for cn_name in ordered_cns:
        sub = work[work["Cellular_Neighborhood"].astype(str) == cn_name].copy()
        if sub["_CohortGroup"].nunique() < 2:
            continue
        res_list = run_group_comparison(
            sub,
            value_col=value_col,
            group_col="_CohortGroup",
            sample_col=COL_SAMPLE,
            aggregate_by_sample=True,
            test=stat_test,
            correction=eff_correction,
        )
        res_df = res_list.to_dataframe()
        if not res_df.empty:
            res_df.insert(0, "Cellular_Neighborhood", cn_name)
            stat_tables.append(res_df)

    if not stat_tables:
        return pd.DataFrame()
    out_df = pd.concat(stat_tables, ignore_index=True)
    if len(out_df) > 1 and eff_correction.lower().strip() != "tukey":
        adj_qs = adjust_p_values(
            out_df["p_value"].to_numpy(dtype=float),
            method=eff_correction,
        )
        q_clean = np.where(np.isfinite(adj_qs), adj_qs, 1.0)
        out_df["q_value"] = q_clean
        out_df["significant"] = [bool(q < 0.05) for q in q_clean]
        out_df["significance_label"] = [
            format_significance(float(q), mode="stars") for q in q_clean
        ]
    return out_df


def compute_inter_cn_coordination(
    df: Union[pd.DataFrame, Any],
    cn_col: str = "Cellular_Neighborhood_ID",
    sample_col: Optional[str] = None,
    microns_per_pixel: float = 1.0,
    n_permutations: int = 200,
    random_state: int = 42,
    cn_names: Optional[Sequence[str]] = None,
    adjacency: Optional[sp.csr_matrix] = None,
    sample_slices: Optional[Dict[str, np.ndarray]] = None,
    max_edge_um: Optional[float] = None,
    method: str = "classical",
    graph_mode: str = "delaunay",
    k_neighbors: int = 10,
    radius_um: float = 50.0,
    return_ccr: bool = False,
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, pd.DataFrame]]:
    """Compute sample-stratified contact Z-scores between CN labels (classical or COZI).

    Args:
        df: Single-cell DataFrame or AnnData containing CN label column.
        method: ``"classical"`` (symmetric edge-count Z-score) or ``"cozi"`` (bi-directional
            asymmetric conditionally normalized Z-score).
        graph_mode: ``"delaunay"``, ``"knn"``, ``"knn_radius"``, or ``"radius"``.
        microns_per_pixel: Coordinate scale factor (``um/px``).
        max_edge_um: Optional max 1-hop Delaunay chord length in micrometers (``um``).
        return_ccr: When True, return ``(z_df, ccr_df)`` where ``ccr_df`` holds ``CCR_{a->b}``.

    Returns:
        ``(K, K)`` coordination Z-score DataFrame, or ``(z_df, ccr_df)`` if ``return_ccr=True``.
    """
    norm_method = _normalize_interaction_method(method)
    work_df = _coerce_analyzer_df(df)
    if work_df.empty or cn_col not in work_df.columns:
        empty_df = pd.DataFrame()
        return (empty_df, empty_df.copy()) if return_ccr else empty_df

    raw_ids = pd.to_numeric(work_df[cn_col], errors="coerce").fillna(-1).to_numpy(dtype=np.int64)
    valid_ids = raw_ids[raw_ids >= 0]
    if valid_ids.size == 0:
        empty_df = pd.DataFrame()
        return (empty_df, empty_df.copy()) if return_ccr else empty_df

    k_max = int(valid_ids.max()) + 1
    if cn_names is not None:
        k_count = max(k_max, len(cn_names))
        labels = [
            str(cn_names[i]) if i < len(cn_names) else f"CN {i}"
            for i in range(k_count)
        ]
    else:
        k_count = k_max
        labels = [f"CN {i}" for i in range(k_count)]

    if adjacency is None or sample_slices is None:
        norm_gmode, eff_hop = normalize_graph_mode(graph_mode, hop=1)
        graph_res = build_spatial_graph(
            work_df,
            mode=norm_gmode,
            hop=eff_hop,
            k=int(k_neighbors),
            radius_um=float(radius_um),
            max_edge_um=max_edge_um,
            microns_per_pixel=microns_per_pixel,
            sample_col=sample_col,
            symmetric=True,
        )
        adjacency = graph_res.adjacency
        sample_slices = graph_res.sample_slices

    if norm_method == "cozi":
        z_mat, ccr_mat = _compute_cozi_from_labels(
            adj=adjacency,
            labels=raw_ids,
            sample_slices=sample_slices,
            n_classes=k_count,
            n_permutations=int(n_permutations),
            random_state=random_state,
        )
        z_df = pd.DataFrame(z_mat, index=labels, columns=labels)
        if not return_ccr:
            return z_df
        ccr_df = pd.DataFrame(ccr_mat, index=labels, columns=labels)
        return z_df, ccr_df

    if (adjacency - adjacency.T).nnz != 0:
        sym_adj = ((adjacency + adjacency.T) > 0).astype(np.float64)
        sym_adj.setdiag(0.0)
        sym_adj.eliminate_zeros()
    else:
        sym_adj = adjacency.astype(np.float64, copy=False)

    tri_u = sp.triu(sym_adj, k=1)
    u_all, v_all = tri_u.nonzero()
    if u_all.size == 0:
        zero_df = pd.DataFrame(
            np.zeros((k_count, k_count), dtype=np.float64),
            index=labels,
            columns=labels,
        )
        return (zero_df, zero_df.copy()) if return_ccr else zero_df

    valid_edge_mask = (raw_ids[u_all] >= 0) & (raw_ids[v_all] >= 0)
    u_edges = u_all[valid_edge_mask]
    v_edges = v_all[valid_edge_mask]
    if u_edges.size == 0:
        zero_df = pd.DataFrame(
            np.zeros((k_count, k_count), dtype=np.float64),
            index=labels,
            columns=labels,
        )
        return (zero_df, zero_df.copy()) if return_ccr else zero_df

    def _contact_matrix(lbl_arr: np.ndarray) -> np.ndarray:
        flat_idx = lbl_arr[u_edges] * k_count + lbl_arr[v_edges]
        counts = np.bincount(flat_idx, minlength=k_count * k_count).reshape(k_count, k_count)
        return (counts + counts.T).astype(np.float64)

    obs = _contact_matrix(raw_ids)
    n_perms = max(1, int(n_permutations))
    rng = np.random.default_rng(random_state)

    # Precompute valid sample index slices for fast stratified permutation keeping -1 fixed.
    valid_sample_slices: List[np.ndarray] = []
    for s_idx in sample_slices.values():
        sub_valid = s_idx[raw_ids[s_idx] >= 0]
        if sub_valid.size > 1:
            valid_sample_slices.append(sub_valid)

    sum_mat = np.zeros((k_count, k_count), dtype=np.float64)
    sum_sq_mat = np.zeros((k_count, k_count), dtype=np.float64)
    perm_ids = raw_ids.copy()

    for _ in range(n_perms):
        for s_idx in valid_sample_slices:
            perm_ids[s_idx] = rng.permutation(raw_ids[s_idx])
        c_perm = _contact_matrix(perm_ids)
        sum_mat += c_perm
        sum_sq_mat += c_perm * c_perm

    mean_null = sum_mat / float(n_perms)
    if n_perms > 1:
        var_null = np.maximum(
            0.0, (sum_sq_mat - float(n_perms) * (mean_null * mean_null)) / float(n_perms - 1)
        )
        std_null = np.sqrt(var_null)
    else:
        std_null = np.zeros_like(mean_null)

    z_mat = np.divide(
        obs - mean_null,
        std_null,
        out=np.zeros_like(obs, dtype=np.float64),
        where=std_null > 1e-12,
    )
    z_mat = 0.5 * (z_mat + z_mat.T)
    z_df = pd.DataFrame(z_mat, index=labels, columns=labels)
    if not return_ccr:
        return z_df

    y_cn = _build_indicator_matrix(raw_ids, k_count)
    m_cn = sym_adj @ y_cn
    act_cn = y_cn.T @ (m_cn > 0.0).astype(np.float64)
    eligible_cn = np.zeros((k_count, k_count), dtype=np.float64)
    for s_idx in sample_slices.values():
        ls = raw_ids[s_idx]
        s_cnt = np.bincount(ls[(ls >= 0) & (ls < k_count)], minlength=k_count).astype(np.float64)
        eligible_cn += np.outer(s_cnt, (s_cnt > 0.0).astype(np.float64))
    ccr_mat = np.divide(
        act_cn,
        eligible_cn,
        out=np.zeros((k_count, k_count), dtype=np.float64),
        where=eligible_cn > 0.0,
    )
    return z_df, pd.DataFrame(ccr_mat, index=labels, columns=labels)


def _dirichlet_prior_obj_grad_hess(
    xi_mat: np.ndarray,
    cs_mat: np.ndarray,
    target_conc: float,
    l2_anchor: float = 1e-3,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Negative Dirichlet log-likelihood and derivatives w.r.t. log-space prior ``xi``."""
    probs = softmax(xi_mat, axis=1)
    raw_alpha = target_conc * probs
    active = raw_alpha > _LDA_ALPHA_FLOOR
    alpha = np.maximum(_LDA_ALPHA_FLOOR, raw_alpha)
    alpha_sum = np.sum(alpha, axis=1, keepdims=True)
    obj = (
        np.sum(gammaln(alpha))
        - np.sum(gammaln(alpha_sum))
        - np.sum((alpha - 1.0) * cs_mat)
        + 0.5 * l2_anchor * np.sum(xi_mat * xi_mat)
    )
    diff = digamma(alpha) - digamma(alpha_sum) - cs_mat
    masked = np.where(active, alpha * diff, 0.0)
    grad = masked - probs * np.sum(masked, axis=1, keepdims=True) + l2_anchor * xi_mat
    hess_dir = np.where(active, (alpha * alpha) * polygamma(1, alpha) * (1.0 - probs), 0.0)
    hess_diag = np.maximum(1e-4, hess_dir + l2_anchor)
    return float(obj), grad, hess_diag


def _admm_update_xi(
    xi_init: np.ndarray,
    gamma: np.ndarray,
    diff_mat: sp.csr_matrix,
    dtd: sp.csc_matrix,
    difference_penalty: float,
    target_conc: float,
    *,
    admm_rho: float = 0.1,
    max_dirichlet_iters: int = 20,
    max_admm_iters: int = 40,
) -> np.ndarray:
    """Update spatially smoothed log-space prior ``xi`` via sparse LU ADMM."""
    xi = xi_init.copy()
    n_cells, n_topics = xi.shape
    if n_cells == 0 or n_topics <= 1:
        return xi

    cs = digamma(gamma) - digamma(np.sum(gamma, axis=1, keepdims=True))
    n_edges = diff_mat.shape[0]
    pen = max(float(difference_penalty), 0.0)

    if pen <= 0.0 or n_edges == 0:
        iters = max(1, min(int(max_dirichlet_iters), 20))
        for _ in range(iters):
            obj, grad, hess = _dirichlet_prior_obj_grad_hess(xi, cs, target_conc)
            step = grad / hess
            step_size = 1.0
            for _ in range(8):
                xi_cand = np.clip(xi - step_size * step, -8.0, 8.0)
                obj_cand, _, _ = _dirichlet_prior_obj_grad_hess(xi_cand, cs, target_conc)
                if obj_cand <= obj + 1e-9:
                    xi = xi_cand
                    break
                step_size *= 0.5
        return xi

    z = diff_mat @ xi
    u = np.zeros_like(z)
    rho_cur = max(float(admm_rho), 0.1 * pen, 1e-4)
    n_admm = max(1, int(max_admm_iters))
    n_newton = 1 if n_cells > 800 else 2
    use_cg = n_cells > 2500
    dtd_csr = dtd.tocsr() if use_cg else None
    dtd_diag = dtd.diagonal() if use_cg else None

    for _ in range(n_admm):
        for _ in range(n_newton):
            obj_dir, g_dir, h_dir = _dirichlet_prior_obj_grad_hess(xi, cs, target_conc)
            resid = diff_mat @ xi - z + u
            aug_obj = obj_dir + 0.5 * rho_cur * float(np.sum(resid * resid))
            g_tot = g_dir + rho_cur * (diff_mat.T @ resid)

            step_mat = np.zeros_like(xi)
            for k in range(n_topics):
                if use_cg and dtd_csr is not None and dtd_diag is not None:
                    diag = np.maximum(h_dir[:, k] + rho_cur * dtd_diag, 1e-12)
                    m_jacobi = sp.diags(1.0 / diag, format="csr")
                    mat_k_csr = sp.diags(h_dir[:, k], format="csr") + rho_cur * dtd_csr
                    sol, info = spla.cg(
                        mat_k_csr,
                        g_tot[:, k],
                        rtol=1e-5,
                        maxiter=80,
                        M=m_jacobi,
                    )
                    if info != 0 or not np.all(np.isfinite(sol)):
                        sol = spla.splu(mat_k_csr.tocsc()).solve(g_tot[:, k])
                    step_mat[:, k] = sol
                else:
                    mat_k = sp.diags(h_dir[:, k], format="csc") + rho_cur * dtd
                    lu = spla.splu(mat_k)
                    step_mat[:, k] = lu.solve(g_tot[:, k])

            step_size = 1.0
            for _ in range(8):
                xi_cand = np.clip(xi - step_size * step_mat, -8.0, 8.0)
                o_cand, _, _ = _dirichlet_prior_obj_grad_hess(xi_cand, cs, target_conc)
                r_cand = diff_mat @ xi_cand - z + u
                if o_cand + 0.5 * rho_cur * float(np.sum(r_cand * r_cand)) <= aug_obj + 1e-9:
                    xi = xi_cand
                    break
                step_size *= 0.5

        dx = diff_mat @ xi
        v = dx + u
        kappa = pen / rho_cur
        z_old = z
        z = np.sign(v) * np.maximum(np.abs(v) - kappa, 0.0)
        u = u + (dx - z)

        p_res = float(np.linalg.norm(dx - z))
        d_res = float(rho_cur * np.linalg.norm(diff_mat.T @ (z - z_old)))
        if p_res < 1e-4 and d_res < 1e-4:
            break
        rho_prev = rho_cur
        if p_res > 4.0 * max(d_res, 1e-12):
            rho_cur = min(rho_cur * 2.0, 1e4)
        elif d_res > 4.0 * max(p_res, 1e-12):
            rho_cur = max(rho_cur * 0.5, 1e-4)
        if rho_cur != rho_prev:
            u *= rho_prev / rho_cur

    return xi


def _compute_spatial_lda_elbo(
    counts: np.ndarray,
    alpha: np.ndarray,
    gamma: np.ndarray,
    lam: np.ndarray,
    eta: float,
    diff_mat: sp.csr_matrix,
    xi: np.ndarray,
    difference_penalty: float,
    l2_anchor: float = 1e-3,
) -> float:
    """Compute variational ELBO minus spatial difference L1 and L2 anchor regularization."""
    elog_theta = digamma(gamma) - digamma(np.sum(gamma, axis=1, keepdims=True))
    elog_beta = digamma(lam) - digamma(np.sum(lam, axis=1, keepdims=True))
    exp_theta = np.exp(elog_theta)
    exp_beta = np.exp(elog_beta)

    norm_phi = np.maximum(exp_theta @ exp_beta, 1e-300)
    elbo = float(np.sum(counts * np.log(norm_phi)))

    # E[log p(theta | alpha)] - E[log q(theta | gamma)]
    elbo += float(
        np.sum(gammaln(np.sum(alpha, axis=1)) - np.sum(gammaln(alpha), axis=1))
        + np.sum((alpha - gamma) * elog_theta)
        + np.sum(np.sum(gammaln(gamma), axis=1) - gammaln(np.sum(gamma, axis=1)))
    )

    # E[log p(beta | eta)] - E[log q(beta | lambda)]
    n_topics, n_vocab = lam.shape
    elbo += float(
        n_topics * (gammaln(n_vocab * eta) - n_vocab * gammaln(eta))
        + np.sum((eta - lam) * elog_beta)
        + np.sum(np.sum(gammaln(lam), axis=1) - gammaln(np.sum(lam, axis=1)))
    )

    if difference_penalty > 0.0 and diff_mat.shape[0] > 0:
        elbo -= float(difference_penalty) * float(np.sum(np.abs(diff_mat @ xi)))
    elbo -= 0.5 * float(l2_anchor) * float(np.sum(xi * xi))
    return elbo


def run_spatial_lda(
    df: Union[pd.DataFrame, Any],
    cell_type_col: str = "cell_type",
    sample_col: Optional[str] = None,
    n_topics: int = 6,
    difference_penalty: float = 0.25,
    radius_um: float = 50.0,
    k_neighbors: Optional[int] = None,
    featurization_mode: str = "radius",
    microns_per_pixel: float = 1.0,
    admm_rho: float = 0.1,
    n_iters: int = 5,
    max_dirichlet_iters: int = 20,
    max_admm_iters: int = 40,
    topic_prior_alpha: float = 0.1,
    word_prior_eta: float = 0.1,
    random_state: int = 42,
    max_edge_um: Optional[float] = None,
    include_self: bool = True,
) -> SpatialLDAResult:
    """Fit Spatial-LDA topic model with sparse ADMM spatial prior smoothing.

    Args:
        df: Single-cell DataFrame or AnnData object.
        radius_um: Neighborhood radius in micrometers (``um``) when ``featurization_mode='radius'``.
        microns_per_pixel: Coordinate scale factor (``um/px``).
        max_edge_um: Optional max 1-hop Delaunay chord length in micrometers (``um``).
    """
    if int(n_topics) < 1:
        raise ValueError(f"n_topics must be >= 1, got {n_topics}.")
    k_topics = int(n_topics)

    work_df = _coerce_analyzer_df(df)
    resolved_ct = _resolve_cell_type_column(work_df, cell_type_col)
    if work_df.empty:
        out_df = work_df.copy()
        out_df["Cellular_Neighborhood"] = pd.Series(dtype=object)
        out_df["Cellular_Neighborhood_ID"] = pd.Series(dtype=np.int64)
        out_df["SpatialLDA_MaxProb"] = pd.Series(dtype=np.float64)
        out_df["SpatialLDA_Entropy"] = pd.Series(dtype=np.float64)
        for k in range(k_topics):
            out_df[f"Topic_{k}_Prob"] = pd.Series(dtype=np.float64)
        return SpatialLDAResult(
            updated_df=out_df,
            topic_probabilities=np.zeros((0, k_topics), dtype=np.float64),
            topic_word_matrix=np.zeros((k_topics, 0), dtype=np.float64),
            cell_types=[],
            topic_entropy=np.zeros(0, dtype=np.float64),
            difference_l1_norm=0.0,
            elbo_history=[],
            metadata={"n_cells": 0, "n_topics": k_topics},
        )

    x_px, y_px = _resolve_xy_arrays(work_df)
    cell_types, codes = _extract_cell_types(work_df[resolved_ct])
    n_cells = len(work_df)
    n_vocab = len(cell_types)

    if n_vocab == 0:
        raise ValueError(f"No valid non-empty phenotype labels found in {resolved_ct!r}.")

    diff_mat, adj_delaunay, sample_slices = _build_delaunay_difference_matrix(
        work_df,
        sample_col=sample_col,
        microns_per_pixel=microns_per_pixel,
        max_edge_um=max_edge_um,
    )
    dtd = (diff_mat.T @ diff_mat).tocsc()

    norm_feat = str(featurization_mode).strip().lower().replace("-", "_")
    use_knn = norm_feat in ("knn", "k_nn")
    counts = _build_window_count_matrix(
        x_px,
        y_px,
        codes,
        n_vocab,
        sample_slices,
        mode="knn" if use_knn else "radius",
        k_neighbors=int(k_neighbors or 10),
        radius_um=float(radius_um),
        include_self=bool(include_self),
        microns_per_pixel=microns_per_pixel,
    )

    eta = max(float(word_prior_eta), 1e-6)
    alpha0 = max(float(topic_prior_alpha), 1e-4)
    pen = max(float(difference_penalty), 0.0)

    if k_topics == 1:
        topic_probs = np.ones((n_cells, 1), dtype=np.float64)
        word_totals = counts.sum(axis=0, keepdims=True) + eta
        topic_word = word_totals / np.sum(word_totals, axis=1, keepdims=True)
        entropy = np.zeros(n_cells, dtype=np.float64)
        diff_l1 = 0.0
        elbo_hist: List[float] = []
    else:
        rng = np.random.default_rng(random_state)
        row_totals = counts.sum(axis=1, keepdims=True)
        scale_init = max(float(np.sum(counts)), 1.0) / float(k_topics * n_vocab * 10.0)
        lam = eta + rng.gamma(1.0, 1.0, size=(k_topics, n_vocab)) * max(scale_init, 1.0)
        xi = np.zeros((n_cells, k_topics), dtype=np.float64)

        valid_sums = row_totals[row_totals > 0]
        mean_w = float(np.mean(valid_sums)) if valid_sums.size else 1.0
        target_conc = float(alpha0 * max(float(k_topics), 5.0 * mean_w))

        def _run_e_step(
            alpha_mat: np.ndarray, lam_mat: np.ndarray
        ) -> Tuple[np.ndarray, np.ndarray]:
            exp_beta = np.exp(digamma(lam_mat) - digamma(np.sum(lam_mat, axis=1, keepdims=True)))
            gamma_cur = alpha_mat + row_totals / float(k_topics)
            inner_max = max(1, int(max_dirichlet_iters))
            for _ in range(inner_max):
                exp_theta = np.exp(
                    digamma(gamma_cur) - digamma(np.sum(gamma_cur, axis=1, keepdims=True))
                )
                norm_phi = exp_theta @ exp_beta + 1e-16
                sstats_doc = (counts / norm_phi) @ exp_beta.T
                gamma_next = alpha_mat + exp_theta * sstats_doc
                if float(np.mean(np.abs(gamma_next - gamma_cur))) < 1e-4:
                    gamma_cur = gamma_next
                    break
                gamma_cur = gamma_next
            return gamma_cur, exp_beta

        elbo_hist = []
        outer_iters = max(1, int(n_iters))
        for _outer_idx in range(outer_iters):
            alpha_cur = np.maximum(_LDA_ALPHA_FLOOR, target_conc * softmax(xi, axis=1))

            for _lda_step in range(5):
                gamma, exp_beta = _run_e_step(alpha_cur, lam)
                exp_theta = np.exp(digamma(gamma) - digamma(np.sum(gamma, axis=1, keepdims=True)))
                norm_phi = exp_theta @ exp_beta + 1e-16
                suff_stats = exp_beta * (exp_theta.T @ (counts / norm_phi))
                lam = eta + suff_stats

            gamma, _ = _run_e_step(alpha_cur, lam)
            xi = _admm_update_xi(
                xi,
                gamma,
                diff_mat,
                dtd,
                difference_penalty=pen,
                target_conc=target_conc,
                admm_rho=admm_rho,
                max_dirichlet_iters=max_dirichlet_iters,
                max_admm_iters=max_admm_iters,
            )

            alpha_post = np.maximum(_LDA_ALPHA_FLOOR, target_conc * softmax(xi, axis=1))
            gamma_eval, _ = _run_e_step(alpha_post, lam)
            elbo_hist.append(
                _compute_spatial_lda_elbo(
                    counts, alpha_post, gamma_eval, lam, eta, diff_mat, xi, pen
                )
            )

        alpha_final = np.maximum(_LDA_ALPHA_FLOOR, target_conc * softmax(xi, axis=1))
        gamma, _ = _run_e_step(alpha_final, lam)
        gamma_sum = np.sum(gamma, axis=1, keepdims=True)
        topic_probs = np.divide(
            gamma,
            gamma_sum,
            out=np.full_like(gamma, 1.0 / float(k_topics)),
            where=gamma_sum > 0,
        )
        topic_probs = np.clip(topic_probs, 0.0, 1.0)
        topic_probs /= np.sum(topic_probs, axis=1, keepdims=True)

        topic_word = lam / np.sum(lam, axis=1, keepdims=True)
        entropy = _normalized_shannon_entropy(topic_probs)
        diff_l1 = (
            float(np.sum(np.abs(diff_mat @ topic_probs)))
            if diff_mat.shape[0] > 0
            else 0.0
        )

    dom_ids = np.argmax(topic_probs, axis=1).astype(np.int64)
    max_probs = np.max(topic_probs, axis=1).astype(np.float64)
    topic_names = [f"Topic {k}" for k in range(k_topics)]

    updated_df = work_df.copy()
    updated_df["Cellular_Neighborhood"] = [topic_names[int(idx)] for idx in dom_ids]
    updated_df["Cellular_Neighborhood_ID"] = dom_ids
    updated_df["SpatialLDA_MaxProb"] = max_probs
    updated_df["SpatialLDA_Entropy"] = entropy
    for k in range(k_topics):
        updated_df[f"Topic_{k}_Prob"] = topic_probs[:, k]

    # Global baseline and log2 enrichment of topics over tissue baseline
    baseline = np.zeros(n_vocab, dtype=np.float64)
    valid_codes = codes[(codes >= 0) & (codes < n_vocab)]
    if valid_codes.size > 0:
        baseline = np.bincount(valid_codes, minlength=n_vocab).astype(np.float64)
        baseline /= float(valid_codes.size)
    else:
        baseline[:] = 1.0 / float(n_vocab)

    eps = 1e-4
    log2_enrich = np.log2((topic_word + eps) / (baseline[np.newaxis, :] + eps))

    resolved_sample, _ = _resolve_sample_slices(work_df, sample_col)
    replicates_df = compute_cn_replicates_df(
        updated_df,
        cn_col="Cellular_Neighborhood",
        cn_id_col="Cellular_Neighborhood_ID",
        sample_col=resolved_sample,
        cn_names=topic_names,
    )
    inter_cn_coord, inter_cn_ccr = compute_inter_cn_coordination(
        updated_df,
        cn_col="Cellular_Neighborhood_ID",
        sample_col=resolved_sample,
        microns_per_pixel=microns_per_pixel,
        n_permutations=100,
        random_state=random_state,
        cn_names=topic_names,
        adjacency=adj_delaunay,
        sample_slices=sample_slices,
        max_edge_um=max_edge_um,
        return_ccr=True,
    )

    diff_xi_l1 = float(np.sum(np.abs(diff_mat @ xi))) if (k_topics > 1 and diff_mat.shape[0] > 0) else 0.0

    return SpatialLDAResult(
        updated_df=updated_df,
        topic_probabilities=topic_probs,
        topic_word_matrix=topic_word,
        cell_types=cell_types,
        topic_entropy=entropy,
        difference_l1_norm=diff_l1,
        elbo_history=elbo_hist,
        metadata={
            "method": "Spatial-LDA",
            "sample_col": resolved_sample,
            "n_cells": n_cells,
            "n_samples": len(sample_slices),
            "n_topics": k_topics,
            "n_edges": int(diff_mat.shape[0]),
            "difference_penalty": pen,
            "difference_xi_l1_norm": diff_xi_l1,
            "featurization_mode": "knn" if use_knn else "radius",
            "radius_um": float(radius_um),
            "k_neighbors": int(k_neighbors) if k_neighbors is not None else None,
            "include_self": bool(include_self),
            "microns_per_pixel": float(microns_per_pixel),
            "max_edge_um": float(max_edge_um) if max_edge_um is not None else None,
            "cn_names": topic_names,
            "baseline_proportions": baseline,
            "log2_enrichment": log2_enrich,
            "replicates_df": replicates_df,
            "inter_cn_coordination": inter_cn_coord,
            "inter_cn_ccr": inter_cn_ccr,
        },
    )


def _cluster_window_profiles(
    profiles: np.ndarray,
    *,
    n_niches: int,
    cluster_method: str,
    resolution: float,
    random_state: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Cluster normalized window composition profiles ``(N, V)`` into discrete CNs."""
    n_cells, n_vocab = profiles.shape
    if n_cells == 0:
        return np.zeros(0, dtype=np.int64), np.zeros((0, n_vocab), dtype=np.float64)

    method_norm = str(cluster_method).strip().lower().replace("_", "").replace("-", "")
    if method_norm == "leiden":
        labels = _run_leiden_clustering(
            profiles, resolution=float(resolution), random_state=int(random_state)
        )
    elif method_norm == "minibatchkmeans":
        k_eff = max(1, min(int(n_niches), n_cells))
        batch_sz = min(1024, max(1, n_cells))
        mbk = MiniBatchKMeans(
            n_clusters=k_eff,
            random_state=int(random_state),
            n_init=5,
            batch_size=batch_sz,
        )
        labels = mbk.fit_predict(profiles).astype(np.int64)
    elif method_norm == "exactkmeans":
        k_eff = max(1, min(int(n_niches), n_cells))
        km = KMeans(n_clusters=k_eff, random_state=int(random_state), n_init=10)
        labels = km.fit_predict(profiles).astype(np.int64)
    else:
        # "K-Means" / "kmeans": exact KMeans for N <= 50k, MiniBatchKMeans above 50k
        k_eff = max(1, min(int(n_niches), n_cells))
        if n_cells <= 50_000:
            km = KMeans(n_clusters=k_eff, random_state=int(random_state), n_init=10)
            labels = km.fit_predict(profiles).astype(np.int64)
        else:
            batch_sz = min(1024, max(1, n_cells))
            mbk = MiniBatchKMeans(
                n_clusters=k_eff,
                random_state=int(random_state),
                n_init=5,
                batch_size=batch_sz,
            )
            labels = mbk.fit_predict(profiles).astype(np.int64)

    # Relabel cleanly 0..K_actual-1 preserving deterministic ordering
    unique_raw = sorted(np.unique(labels).tolist())
    remap = {old: new_id for new_id, old in enumerate(unique_raw)}
    relabeled = np.asarray([remap[int(v)] for v in labels], dtype=np.int64)
    n_clusters = len(unique_raw)
    centers = np.zeros((n_clusters, n_vocab), dtype=np.float64)
    for cid in range(n_clusters):
        mask = relabeled == cid
        if np.any(mask):
            centers[cid] = profiles[mask].mean(axis=0)
    return relabeled, centers


def _run_leiden_clustering(
    profiles: np.ndarray,
    *,
    resolution: float,
    random_state: int,
) -> np.ndarray:
    """Run Leiden clustering via igraph/leidenalg, scanpy, or deterministic fallback."""
    n_cells = profiles.shape[0]
    if n_cells <= 2:
        return np.zeros(n_cells, dtype=np.int64)

    k_graph = min(15, n_cells - 1)
    tree = cKDTree(profiles)
    dists, nn_idx = tree.query(profiles, k=k_graph + 1)
    if nn_idx.ndim == 1:
        nn_idx = nn_idx[:, np.newaxis]

    try:
        import igraph as ig
        import leidenalg as la

        edge_set: set[Tuple[int, int]] = set()
        for i in range(n_cells):
            for nb in nn_idx[i, 1:]:
                j = int(nb)
                if i != j:
                    edge_set.add((min(i, j), max(i, j)))
        graph = ig.Graph(n=n_cells, edges=sorted(edge_set), directed=False)
        partition = la.find_partition(
            graph,
            la.RBConfigurationVertexPartition,
            resolution_parameter=float(resolution),
            seed=int(random_state),
        )
        return np.asarray(partition.membership, dtype=np.int64)
    except ImportError:
        pass

    try:
        import anndata as ad
        import scanpy as sc

        adata = ad.AnnData(X=profiles.astype(np.float32))
        sc.pp.neighbors(adata, n_neighbors=max(2, min(15, n_cells - 1)), use_rep="X")
        sc.tl.leiden(
            adata,
            resolution=float(resolution),
            random_state=int(random_state),
            flavor="igraph",
            directed=False,
        )
        return adata.obs["leiden"].astype(int).to_numpy(dtype=np.int64)
    except Exception:
        pass

    # Deterministic fallback when graph community packages are unavailable
    est_k = max(2, min(n_cells, int(round(4.0 + 6.0 * max(float(resolution), 0.1)))))
    km = KMeans(n_clusters=est_k, random_state=int(random_state), n_init=5)
    return km.fit_predict(profiles).astype(np.int64)


def _compute_spatial_contexts(
    x_px: np.ndarray,
    y_px: np.ndarray,
    cn_ids: np.ndarray,
    cn_names: Sequence[str],
    sample_slices: Dict[str, np.ndarray],
    *,
    context_k: int = 40,
    context_threshold: float = 0.85,
    microns_per_pixel: float = 1.0,
) -> List[str]:
    """Compute Schuerch et al. minimal CN set reaching ``context_threshold`` in wider windows."""
    n_cells = len(cn_ids)
    n_cns = len(cn_names)
    if n_cells == 0 or n_cns == 0:
        return []

    win_counts = _build_window_count_matrix(
        x_px,
        y_px,
        cn_ids,
        n_cns,
        sample_slices,
        mode="knn",
        k_neighbors=max(1, int(context_k)),
        include_self=True,
        microns_per_pixel=microns_per_pixel,
    )
    row_sums = win_counts.sum(axis=1, keepdims=True)
    win_props = np.divide(
        win_counts,
        row_sums,
        out=np.zeros_like(win_counts),
        where=row_sums > 0,
    )

    thresh = float(np.clip(context_threshold, 1e-3, 1.0))
    contexts: List[str] = []
    for i in range(n_cells):
        props = win_props[i]
        if props.sum() <= 0.0:
            cid = int(cn_ids[i])
            contexts.append(cn_names[cid] if 0 <= cid < n_cns else "Unassigned")
            continue
        order = np.argsort(-props, kind="mergesort")
        cum = 0.0
        selected_ids: List[int] = []
        for cid in order:
            p = float(props[cid])
            if p <= 0.0:
                break
            selected_ids.append(int(cid))
            cum += p
            if cum >= thresh - 1e-12:
                break
        selected_ids = sorted({c for c in selected_ids if 0 <= c < n_cns})
        if not selected_ids:
            cid = int(cn_ids[i])
            contexts.append(cn_names[cid] if 0 <= cid < n_cns else "Unassigned")
        else:
            contexts.append(" + ".join(cn_names[cid] for cid in selected_ids))
    return contexts


def run_moving_window_cn(
    df: Union[pd.DataFrame, Any],
    cell_type_col: str = "cell_type",
    sample_col: Optional[str] = None,
    window_mode: str = "knn",
    k_neighbors: int = 10,
    radius_um: float = 50.0,
    include_self: bool = True,
    n_niches: int = 10,
    cluster_method: str = "MiniBatchKMeans",
    resolution: float = 0.5,
    microns_per_pixel: float = 1.0,
    compute_coordination: bool = True,
    n_permutations: int = 200,
    compute_spatial_contexts: bool = False,
    context_k: int = 40,
    context_threshold: float = 0.85,
    random_state: int = 42,
    max_edge_um: Optional[float] = None,
    coordination_method: str = "classical",
    group_map: Optional[Dict[str, str]] = None,
    stat_test: str = "mann_whitney",
    p_adjust: str = "fdr_bh",
) -> MovingWindowCNResult:
    """Identify Cellular Neighborhoods via moving-window cell-type compositions.

    Args:
        df: Single-cell DataFrame or AnnData object.
        window_mode: ``'knn'`` or ``'radius'``.
        radius_um: Window radius in micrometers (``um``) for ``'radius'`` mode.
        cluster_method: ``'K-Means'`` (auto exact ``<=50k`` / MiniBatch ``>50k``),
            ``'MiniBatchKMeans'``, or ``'Leiden'``.
        microns_per_pixel: Coordinate scale factor (``um/px``).
        max_edge_um: Optional max 1-hop Delaunay chord length in micrometers (``um``).
    """
    work_df = _coerce_analyzer_df(df)
    resolved_ct = _resolve_cell_type_column(work_df, cell_type_col)
    if work_df.empty:
        out_df = work_df.copy()
        out_df["Cellular_Neighborhood"] = pd.Series(dtype=object)
        out_df["Cellular_Neighborhood_ID"] = pd.Series(dtype=np.int64)
        if compute_spatial_contexts:
            out_df["Spatial_Context"] = pd.Series(dtype=object)
        return MovingWindowCNResult(
            updated_df=out_df,
            centers=np.zeros((0, 0), dtype=np.float64),
            log2_enrichment=np.zeros((0, 0), dtype=np.float64),
            cell_types=[],
            replicates_df=compute_cn_replicates_df(out_df),
            inter_cn_coordination=pd.DataFrame() if compute_coordination else None,
            inter_cn_ccr=pd.DataFrame() if compute_coordination else None,
            metadata={"method": "Moving Window", "n_cells": 0, "n_niches": 0},
            baseline_proportions=np.zeros(0, dtype=np.float64),
        )

    x_px, y_px = _resolve_xy_arrays(work_df)
    cell_types, codes = _extract_cell_types(work_df[resolved_ct])
    n_cells = len(work_df)
    n_vocab = len(cell_types)
    if n_vocab == 0:
        raise ValueError(f"No valid non-empty phenotype labels found in {resolved_ct!r}.")

    resolved_sample, sample_slices = _resolve_sample_slices(work_df, sample_col)
    win_counts = _build_window_count_matrix(
        x_px,
        y_px,
        codes,
        n_vocab,
        sample_slices,
        mode=window_mode,
        k_neighbors=int(k_neighbors),
        radius_um=float(radius_um),
        include_self=bool(include_self),
        microns_per_pixel=float(microns_per_pixel),
    )
    row_sums = win_counts.sum(axis=1, keepdims=True)
    win_props = np.divide(
        win_counts,
        row_sums,
        out=np.zeros_like(win_counts, dtype=np.float64),
        where=row_sums > 0,
    )

    valid_mask = (row_sums[:, 0] > 0.0) & np.isfinite(x_px) & np.isfinite(y_px)
    valid_idx = np.flatnonzero(valid_mask)
    cn_ids = np.full(n_cells, -1, dtype=np.int64)
    if valid_idx.size > 0:
        valid_cn_ids, centers = _cluster_window_profiles(
            win_props[valid_idx],
            n_niches=int(n_niches),
            cluster_method=cluster_method,
            resolution=float(resolution),
            random_state=int(random_state),
        )
        cn_ids[valid_idx] = valid_cn_ids
    else:
        centers = np.zeros((0, n_vocab), dtype=np.float64)

    n_actual_cns = centers.shape[0]
    cn_names = [f"CN {i}" for i in range(n_actual_cns)]

    # Baseline proportions across valid typed cells
    valid_codes = codes[(codes >= 0) & (codes < n_vocab)]
    if valid_codes.size > 0:
        baseline = np.bincount(valid_codes, minlength=n_vocab).astype(np.float64)
        baseline /= float(valid_codes.size)
    else:
        baseline = np.full(n_vocab, 1.0 / float(n_vocab), dtype=np.float64)

    eps = 1e-4
    log2_enrichment = (
        np.log2((centers + eps) / (baseline[np.newaxis, :] + eps))
        if n_actual_cns > 0
        else np.zeros((0, n_vocab), dtype=np.float64)
    )

    updated_df = work_df.copy()
    updated_df["Cellular_Neighborhood"] = [
        cn_names[int(cid)] if 0 <= int(cid) < n_actual_cns else "Unassigned"
        for cid in cn_ids
    ]
    updated_df["Cellular_Neighborhood_ID"] = cn_ids

    spatial_contexts_summary: Dict[str, int] = {}
    if compute_spatial_contexts:
        ctx_labels = _compute_spatial_contexts(
            x_px,
            y_px,
            cn_ids,
            cn_names,
            sample_slices,
            context_k=int(context_k),
            context_threshold=float(context_threshold),
            microns_per_pixel=float(microns_per_pixel),
        )
        updated_df["Spatial_Context"] = ctx_labels
        spatial_contexts_summary = pd.Series(ctx_labels).value_counts().to_dict()

    replicates_df = compute_cn_replicates_df(
        updated_df,
        cn_col="Cellular_Neighborhood",
        cn_id_col="Cellular_Neighborhood_ID",
        sample_col=resolved_sample,
        cn_names=cn_names,
    )

    inter_cn_coord: Optional[pd.DataFrame] = None
    inter_cn_ccr: Optional[pd.DataFrame] = None
    if compute_coordination:
        inter_cn_coord, inter_cn_ccr = compute_inter_cn_coordination(
            updated_df,
            cn_col="Cellular_Neighborhood_ID",
            sample_col=resolved_sample,
            microns_per_pixel=float(microns_per_pixel),
            n_permutations=int(n_permutations),
            random_state=int(random_state),
            cn_names=cn_names,
            max_edge_um=max_edge_um,
            method=coordination_method,
            return_ccr=True,
        )

    cohort_stats_df = (
        compute_cn_cohort_stats(
            replicates_df,
            group_map,
            cn_names=cn_names,
            stat_test=stat_test,
            p_adjust=p_adjust,
        )
        if group_map is not None
        else pd.DataFrame()
    )

    return MovingWindowCNResult(
        updated_df=updated_df,
        centers=centers,
        log2_enrichment=log2_enrichment,
        cell_types=cell_types,
        replicates_df=replicates_df,
        inter_cn_coordination=inter_cn_coord,
        baseline_proportions=baseline,
        inter_cn_ccr=inter_cn_ccr,
        metadata={
            "method": "Moving Window",
            "sample_col": resolved_sample,
            "n_cells": n_cells,
            "n_unassigned": int(n_cells - valid_idx.size),
            "n_samples": len(sample_slices),
            "n_niches": n_actual_cns,
            "cn_names": cn_names,
            "window_mode": window_mode,
            "k_neighbors": int(k_neighbors),
            "radius_um": float(radius_um),
            "include_self": bool(include_self),
            "cluster_method": cluster_method,
            "resolution": float(resolution),
            "microns_per_pixel": float(microns_per_pixel),
            "max_edge_um": float(max_edge_um) if max_edge_um is not None else None,
            "coordination_method": _normalize_interaction_method(coordination_method),
            "baseline_proportions": baseline,
            "spatial_contexts_summary": spatial_contexts_summary,
            "cohort_stats_df": cohort_stats_df,
        },
    )


def run_cozi_neighborhood_cn(
    df: Union[pd.DataFrame, Any],
    *,
    cell_type_col: Optional[str] = None,
    sample_col: Optional[str] = None,
    window_mode: str = "knn",
    k_neighbors: int = 15,
    radius_um: float = 50.0,
    clustering_method: str = "kmeans",
    n_niches: int = 10,
    leiden_resolution: float = 1.0,
    n_permutations: int = 100,
    coordination_method: str = "cozi",
    microns_per_pixel: float = 1.0,
    group_map: Optional[Dict[str, str]] = None,
    stat_test: str = "mann_whitney",
    p_adjust: str = "fdr_bh",
    max_edge_um: Optional[float] = None,
    random_state: int = 42,
) -> MovingWindowCNResult:
    """Identify Cellular Neighborhoods via COZI-weighted conditional neighbor-preference profiles.

    Builds per-cell local standardized neighbor-preference vectors relative to each
    sample's background phenotype composition over ``knn``, ``radius``, ``knn_radius``, or
    ``delaunay`` spatial graphs, clusters cells using K-Means or Leiden, computes raw
    neighborhood compositions and log2 fold enrichment, and quantifies bi-directional
    COZI inter-CN coordination Z-scores and Conditional Cell Ratios (CCR).
    """
    work_df = _coerce_analyzer_df(df)
    ct_req = cell_type_col or "cell_type"
    resolved_ct = _resolve_cell_type_column(work_df, ct_req)
    coord_method = _normalize_interaction_method(coordination_method)
    norm_gmode, eff_hop = normalize_graph_mode(window_mode, hop=1)

    if work_df.empty:
        out_df = work_df.copy()
        out_df["Cellular_Neighborhood"] = pd.Series(dtype=object)
        out_df["Cellular_Neighborhood_ID"] = pd.Series(dtype=np.int64)
        return MovingWindowCNResult(
            updated_df=out_df,
            centers=np.zeros((0, 0), dtype=np.float64),
            log2_enrichment=np.zeros((0, 0), dtype=np.float64),
            cell_types=[],
            replicates_df=compute_cn_replicates_df(out_df),
            inter_cn_coordination=pd.DataFrame(),
            inter_cn_ccr=pd.DataFrame(),
            baseline_proportions=np.zeros(0, dtype=np.float64),
            metadata={
                "method": "COZI Neighborhood",
                "n_cells": 0,
                "n_niches": 0,
                "window_mode": norm_gmode,
                "coordination_method": coord_method,
            },
        )

    x_px, y_px = _resolve_xy_arrays(work_df)
    cell_types, codes = _extract_cell_types(work_df[resolved_ct])
    n_cells = len(work_df)
    n_vocab = len(cell_types)
    if n_vocab == 0:
        raise ValueError(f"No valid non-empty phenotype labels found in {resolved_ct!r}.")

    graph_res = build_spatial_graph(
        work_df,
        mode=norm_gmode,
        hop=eff_hop,
        k=int(k_neighbors),
        radius_um=float(radius_um),
        max_edge_um=max_edge_um,
        microns_per_pixel=float(microns_per_pixel),
        sample_col=sample_col,
        symmetric=True,
    )
    resolved_sample = graph_res.params.get("sample_col") or find_sample_column(work_df)
    sample_slices = graph_res.sample_slices or {
        COL_SAMPLE: np.arange(n_cells, dtype=np.int64)
    }

    one_hot = _build_indicator_matrix(codes, n_vocab)
    win_counts = (graph_res.adjacency.astype(np.float64) @ one_hot).astype(
        np.float64, copy=False
    )
    row_sums = win_counts.sum(axis=1, keepdims=True)
    win_props = np.divide(
        win_counts,
        row_sums,
        out=np.zeros_like(win_counts, dtype=np.float64),
        where=row_sums > 0.0,
    )

    # Build per-cell local COZI-weighted conditional neighbor-preference profiles using
    # leave-one-out background p_{i,t} with finite-population hypergeometric variance.
    cozi_profiles = np.zeros_like(win_counts, dtype=np.float64)
    eps = 1e-4
    for s_idx in sample_slices.values():
        idx_arr = np.asarray(s_idx, dtype=np.int64)
        if idx_arr.size == 0:
            continue
        s_codes = codes[idx_arr]
        valid_cell = (s_codes >= 0) & (s_codes < n_vocab)
        s_valid = s_codes[valid_cell]
        n_s = float(s_valid.size)
        if n_s < 2.0:
            continue
        type_counts = np.bincount(s_valid, minlength=n_vocab).astype(np.float64)
        n_avail = np.where(valid_cell, n_s - 1.0, n_s)
        self_oh = one_hot[idx_arr]
        counts_other = np.maximum(0.0, type_counts[np.newaxis, :] - self_oh)
        p_loo = np.divide(
            counts_other,
            n_avail[:, np.newaxis],
            out=np.zeros_like(counts_other, dtype=np.float64),
            where=n_avail[:, np.newaxis] > 0.0,
        )

        d_s = row_sums[idx_arr]
        m_s = win_counts[idx_arr]
        q_s = win_props[idx_arr]
        n_avail_col = n_avail[:, np.newaxis]
        fpc = np.where(
            n_avail_col > 1.0,
            np.clip((n_avail_col - d_s) / np.maximum(1.0, n_avail_col - 1.0), 0.0, 1.0),
            0.0,
        )
        expected_s = d_s * p_loo
        var_s = np.maximum(0.0, d_s * p_loo * (1.0 - p_loo) * fpc)
        denom_s = np.sqrt(var_s + eps)
        z_local = np.where(d_s > 0.0, np.clip((m_s - expected_s) / denom_s, -8.0, 8.0), 0.0)
        cond_weight = np.where(m_s > 0.0, 1.0 + q_s, 1.0)
        cozi_profiles[idx_arr] = z_local * cond_weight

    valid_mask = (row_sums[:, 0] > 0.0) & np.isfinite(x_px) & np.isfinite(y_px)
    valid_idx = np.flatnonzero(valid_mask)
    cn_ids = np.full(n_cells, -1, dtype=np.int64)
    if valid_idx.size > 0:
        valid_cn_ids, cozi_profile_centers = _cluster_window_profiles(
            cozi_profiles[valid_idx],
            n_niches=int(n_niches),
            cluster_method=clustering_method,
            resolution=float(leiden_resolution),
            random_state=int(random_state),
        )
        cn_ids[valid_idx] = valid_cn_ids
        n_actual_cns = int(cozi_profile_centers.shape[0])
        centers = np.zeros((n_actual_cns, n_vocab), dtype=np.float64)
        for cid in range(n_actual_cns):
            mask_cid = cn_ids == cid
            if np.any(mask_cid):
                centers[cid] = win_props[mask_cid].mean(axis=0)
    else:
        cozi_profile_centers = np.zeros((0, n_vocab), dtype=np.float64)
        centers = np.zeros((0, n_vocab), dtype=np.float64)
        n_actual_cns = 0

    cn_names = [f"CN {i}" for i in range(n_actual_cns)]

    valid_codes = codes[(codes >= 0) & (codes < n_vocab)]
    if valid_codes.size > 0:
        baseline = np.bincount(valid_codes, minlength=n_vocab).astype(np.float64)
        baseline /= float(valid_codes.size)
    else:
        baseline = np.full(n_vocab, 1.0 / float(n_vocab), dtype=np.float64)

    log2_enrichment = (
        np.log2((centers + eps) / (baseline[np.newaxis, :] + eps))
        if n_actual_cns > 0
        else np.zeros((0, n_vocab), dtype=np.float64)
    )

    updated_df = work_df.copy()
    updated_df["Cellular_Neighborhood"] = [
        cn_names[int(cid)] if 0 <= int(cid) < n_actual_cns else "Unassigned"
        for cid in cn_ids
    ]
    updated_df["Cellular_Neighborhood_ID"] = cn_ids

    replicates_df = compute_cn_replicates_df(
        updated_df,
        cn_col="Cellular_Neighborhood",
        cn_id_col="Cellular_Neighborhood_ID",
        sample_col=resolved_sample,
        cn_names=cn_names,
    )

    cohort_stats_df = (
        compute_cn_cohort_stats(
            replicates_df,
            group_map,
            cn_names=cn_names,
            stat_test=stat_test,
            correction=p_adjust,
        )
        if group_map is not None
        else pd.DataFrame()
    )

    inter_cn_coord, inter_cn_ccr = compute_inter_cn_coordination(
        updated_df,
        cn_col="Cellular_Neighborhood_ID",
        sample_col=resolved_sample,
        microns_per_pixel=float(microns_per_pixel),
        n_permutations=int(n_permutations),
        random_state=int(random_state),
        cn_names=cn_names,
        adjacency=graph_res.adjacency,
        sample_slices=sample_slices,
        max_edge_um=max_edge_um,
        method=coord_method,
        graph_mode=norm_gmode,
        k_neighbors=int(k_neighbors),
        radius_um=float(radius_um),
        return_ccr=True,
    )

    return MovingWindowCNResult(
        updated_df=updated_df,
        centers=centers,
        log2_enrichment=log2_enrichment,
        cell_types=cell_types,
        replicates_df=replicates_df,
        inter_cn_coordination=inter_cn_coord,
        baseline_proportions=baseline,
        inter_cn_ccr=inter_cn_ccr,
        metadata={
            "method": "COZI Neighborhood",
            "sample_col": resolved_sample,
            "n_cells": n_cells,
            "n_unassigned": int(n_cells - valid_idx.size),
            "n_samples": len(sample_slices),
            "n_niches": n_actual_cns,
            "cn_names": cn_names,
            "window_mode": norm_gmode,
            "k_neighbors": int(k_neighbors),
            "radius_um": float(radius_um),
            "clustering_method": clustering_method,
            "leiden_resolution": float(leiden_resolution),
            "n_permutations": int(n_permutations),
            "coordination_method": coord_method,
            "stat_test": stat_test,
            "p_adjust": p_adjust,
            "microns_per_pixel": float(microns_per_pixel),
            "max_edge_um": float(max_edge_um) if max_edge_um is not None else None,
            "baseline_proportions": baseline,
            "cozi_profile_centers": cozi_profile_centers,
            "cohort_stats_df": cohort_stats_df,
        },
    )


def _remap_cn_matrix_labels(
    mat_df: Optional[pd.DataFrame],
    old_names: Sequence[str],
    new_names: Sequence[str],
    name_to_new: Mapping[str, str],
) -> Optional[pd.DataFrame]:
    """Rename row and column labels of a symmetric CN matrix DataFrame cleanly."""
    if mat_df is None or not isinstance(mat_df, pd.DataFrame) or mat_df.empty:
        return mat_df
    renamed = mat_df.copy()
    if len(renamed.index) == len(new_names) and list(renamed.index.astype(str)) == list(old_names):
        idx_labels = list(new_names)
    else:
        idx_labels = [name_to_new.get(str(x), str(x)) for x in renamed.index]
    if len(renamed.columns) == len(new_names) and list(renamed.columns.astype(str)) == list(old_names):
        col_labels = list(new_names)
    else:
        col_labels = [name_to_new.get(str(c), str(c)) for c in renamed.columns]
    renamed.index = idx_labels
    renamed.columns = col_labels
    return renamed


def rename_cellular_neighborhood_result(
    result: Union[MovingWindowCNResult, SpatialLDAResult],
    rename_map: Mapping[Union[int, str], str],
) -> Union[MovingWindowCNResult, SpatialLDAResult]:
    """Propagate custom CN/topic names across every table, matrix, and metadata field."""
    if result is None or not rename_map:
        return result

    is_lda = isinstance(result, SpatialLDAResult)
    default_prefix = "Topic" if is_lda else "CN"
    if is_lda:
        k_count = int(result.topic_word_matrix.shape[0])
    else:
        k_count = int(result.centers.shape[0])

    raw_meta = result.metadata if isinstance(getattr(result, "metadata", None), dict) else {}
    cur_names_raw = raw_meta.get("cn_names")
    if isinstance(cur_names_raw, (list, tuple)) and len(cur_names_raw) == k_count:
        old_names = [str(n) for n in cur_names_raw]
    else:
        old_names = [f"{default_prefix} {i}" for i in range(k_count)]

    id_to_new: Dict[int, str] = {}
    name_to_new: Dict[str, str] = {
        str(k): str(v).strip()
        for k, v in rename_map.items()
        if not isinstance(k, (int, np.integer)) and str(v).strip()
    }
    for i in range(k_count):
        old_n = old_names[i]
        def_n = f"{default_prefix} {i}"
        cand: Optional[str] = None
        for key in (i, str(i), old_n, def_n):
            if key in rename_map and str(rename_map[key]).strip():
                cand = str(rename_map[key]).strip()
                break
        new_n = cand if cand is not None else old_n
        id_to_new[i] = new_n
        name_to_new[old_n] = new_n
        name_to_new[def_n] = new_n

    new_names = [id_to_new[i] for i in range(k_count)]
    if isinstance(getattr(result, "metadata", None), dict):
        result.metadata["cn_names"] = list(new_names)

    def _remap_series_cn(
        df_obj: pd.DataFrame,
        *,
        name_col: str = "Cellular_Neighborhood",
        id_col: str = "Cellular_Neighborhood_ID",
    ) -> None:
        if id_col in df_obj.columns:
            cids = pd.to_numeric(df_obj[id_col], errors="coerce").fillna(-1).to_numpy(dtype=np.int64)
            mapped = [id_to_new[int(cid)] if int(cid) in id_to_new else "Unassigned" for cid in cids]
            df_obj[name_col] = mapped
        elif name_col in df_obj.columns:
            cur_vals = df_obj[name_col].astype("string").fillna("")
            df_obj[name_col] = [name_to_new.get(str(val), str(val)) for val in cur_vals.tolist()]

    if getattr(result, "updated_df", None) is not None and not result.updated_df.empty:
        _remap_series_cn(result.updated_df)
        if "Spatial_Context" in result.updated_df.columns:
            ctx_raw = result.updated_df["Spatial_Context"].astype("string").fillna("")
            new_ctx: List[str] = []
            for item in ctx_raw.tolist():
                if "+" in item:
                    parts = [name_to_new.get(p.strip(), p.strip()) for p in item.split("+")]
                    new_ctx.append(" + ".join(parts))
                else:
                    new_ctx.append(name_to_new.get(item.strip(), item))
            result.updated_df["Spatial_Context"] = new_ctx

    if not is_lda and getattr(result, "replicates_df", None) is not None and not result.replicates_df.empty:
        _remap_series_cn(result.replicates_df)
    if isinstance(raw_meta.get("replicates_df"), pd.DataFrame) and not raw_meta["replicates_df"].empty:
        rep_copy = raw_meta["replicates_df"].copy()
        _remap_series_cn(rep_copy)
        result.metadata["replicates_df"] = rep_copy

    for stats_key in ("cohort_stats_df", "stats_df"):
        s_df = raw_meta.get(stats_key)
        if isinstance(s_df, pd.DataFrame) and not s_df.empty:
            s_copy = s_df.copy()
            _remap_series_cn(s_copy)
            result.metadata[stats_key] = s_copy

    if not is_lda:
        result.inter_cn_coordination = _remap_cn_matrix_labels(
            result.inter_cn_coordination, old_names, new_names, name_to_new
        )
        result.inter_cn_ccr = _remap_cn_matrix_labels(
            result.inter_cn_ccr, old_names, new_names, name_to_new
        )
    for meta_key in ("inter_cn_coordination", "inter_cn_ccr"):
        m_df = raw_meta.get(meta_key)
        if isinstance(m_df, pd.DataFrame) and not m_df.empty:
            result.metadata[meta_key] = _remap_cn_matrix_labels(
                m_df, old_names, new_names, name_to_new
            )

    return result


__all__ = [
    "MovingWindowCNResult",
    "SpatialLDAResult",
    "compute_cn_cohort_stats",
    "compute_cn_replicates_df",
    "compute_inter_cn_coordination",
    "rename_cellular_neighborhood_result",
    "run_cozi_neighborhood_cn",
    "run_moving_window_cn",
    "run_spatial_lda",
]
