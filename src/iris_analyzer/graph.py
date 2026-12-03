"""IRIS Analyzer spatial cell graph construction, Voronoi tessellation, and edge extraction.

- ``build_spatial_graph``: sample-isolated Voronoi-Delaunay (1/2/3-hop exact or cumulative), ``knn``, ``knn_radius``, and ``radius`` CSR graphs
- ``normalize_graph_mode``: canonicalize UI graph mode strings and implied hop counts
- ``extract_pair_edges_yx``: deduplicated ``(E, 2, 2)`` ``[[y0, x0], [y1, x1]]`` segments for canvas overlays
- ``compute_clipped_voronoi_cells``: sample-isolated, radius- and ROI-clipped Voronoi polygons with local cell density
- ``extract_graph_edge_segments_yx``: unique undirected graph edge segments ``(E, 2, 2)`` in ``(Y, X)`` px
- ``compute_concentric_neighbor_layers``: sample-scoped multi-source BFS concentric neighbor layers and enrichment
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
import shapely
from scipy.spatial import Delaunay, QhullError, cKDTree
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry

from iris_common.schema import (
    COL_SAMPLE,
    COL_X,
    COL_Y,
    X_COORD_ALIASES,
    Y_COORD_ALIASES,
    ensure_canonical_dataframe,
    find_sample_column,
)

VALID_GRAPH_MODES: Tuple[str, ...] = ("delaunay", "knn", "knn_radius", "radius")

_MODE_ALIASES: Dict[str, Tuple[str, Optional[int]]] = {
    "delaunay": ("delaunay", None),
    "voronoi": ("delaunay", None),
    "voronoi_delaunay": ("delaunay", None),
    "voronoi-delaunay": ("delaunay", None),
    "voronoi-delaunay 1-hop": ("delaunay", 1),
    "voronoi-delaunay 2-hop": ("delaunay", 2),
    "voronoi-delaunay 3-hop": ("delaunay", 3),
    "delaunay_1hop": ("delaunay", 1),
    "delaunay_2hop": ("delaunay", 2),
    "delaunay_3hop": ("delaunay", 3),
    "knn": ("knn", None),
    "knn (no radius cutoff)": ("knn", None),
    "knn_unconstrained": ("knn", None),
    "knn_radius": ("knn_radius", None),
    "knn + radius": ("knn_radius", None),
    "knn + radius (um)": ("knn_radius", None),
    "knn + radius (\u00b5m)": ("knn_radius", None),
    "knn_radius_um": ("knn_radius", None),
    "radius": ("radius", None),
    "fixed radius": ("radius", None),
    "fixed radius (um)": ("radius", None),
    "fixed radius (\u00b5m)": ("radius", None),
    "fixed_radius": ("radius", None),
}


@dataclass
class SpatialGraphResult:
    """Container holding a per-sample block-diagonal spatial adjacency graph."""

    adjacency: sp.csr_matrix
    n_cells: int
    mode: str
    params: Dict[str, Any]
    mean_degree: float
    edge_count: int
    sample_slices: Dict[str, np.ndarray]
    edge_lengths_um: Optional[np.ndarray] = None
    coords_yx: Optional[np.ndarray] = None


@dataclass
class VoronoiTessellationResult:
    """Per-cell clipped Voronoi tessellation polygons in ``(Y, X)`` px and local density."""

    polygons_yx: List[Optional[np.ndarray]]
    areas_px2: np.ndarray
    areas_unit: np.ndarray
    local_density: np.ndarray
    sample_slices: Dict[str, np.ndarray]
    unit_label: str


@dataclass
class ConcentricLayerResult:
    """Sample-scoped multi-source BFS concentric neighbor layer summary and hop edges."""

    anchor_types: List[str]
    max_layers: int
    cell_layer: np.ndarray
    layer_summary_df: pd.DataFrame
    hop_edges_by_layer: Dict[int, Tuple[np.ndarray, np.ndarray]]


def normalize_graph_mode(mode: str, hop: int = 1) -> Tuple[str, int]:
    """Normalize canonical or friendly UI graph mode strings into ``(mode, hop)``."""
    raw = str(mode).strip()
    key = raw.lower()
    if key in _MODE_ALIASES:
        norm_mode, implied_hop = _MODE_ALIASES[key]
        eff_hop = implied_hop if (implied_hop is not None and hop == 1) else int(hop)
        return norm_mode, eff_hop

    compact = key.replace("µ", "u").replace(" ", "_")
    if compact in _MODE_ALIASES:
        norm_mode, implied_hop = _MODE_ALIASES[compact]
        eff_hop = implied_hop if (implied_hop is not None and hop == 1) else int(hop)
        return norm_mode, eff_hop

    raise ValueError(
        f"Unsupported spatial graph mode {mode!r}. Expected one of {VALID_GRAPH_MODES}."
    )


def _resolve_coord_columns(df: pd.DataFrame) -> Tuple[str, str]:
    """Resolve X and Y coordinate column names without modifying *df*."""
    if COL_X in df.columns and COL_Y in df.columns:
        return COL_X, COL_Y

    lower_map = {str(c).strip().lower(): str(c) for c in df.columns}
    x_col: Optional[str] = None
    y_col: Optional[str] = None

    for alias in X_COORD_ALIASES:
        if alias in df.columns and pd.api.types.is_numeric_dtype(df[alias]):
            x_col = alias
            break
        low = alias.lower()
        if low in lower_map and pd.api.types.is_numeric_dtype(df[lower_map[low]]):
            x_col = lower_map[low]
            break

    for alias in Y_COORD_ALIASES:
        if alias in df.columns and pd.api.types.is_numeric_dtype(df[alias]):
            y_col = alias
            break
        low = alias.lower()
        if low in lower_map and pd.api.types.is_numeric_dtype(df[lower_map[low]]):
            y_col = lower_map[low]
            break

    if x_col is None or y_col is None:
        canon = ensure_canonical_dataframe(df, inplace=False, require_coordinates=True)
        if COL_X in canon.columns and COL_Y in canon.columns:
            return COL_X, COL_Y
        raise ValueError(
            f"DataFrame missing spatial coordinate columns ({COL_X!r}, {COL_Y!r})."
        )
    return x_col, y_col


def _partition_sample_slices(
    df: pd.DataFrame,
    resolved_sample_col: Optional[str],
    *,
    fallback_key: str = "Sample_0",
) -> Dict[str, np.ndarray]:
    """Partition row indices by sample while preserving first-seen sample order."""
    n_cells = len(df)
    if n_cells == 0:
        return {}
    if resolved_sample_col is None:
        return {fallback_key: np.arange(n_cells, dtype=np.int64)}

    raw_series = df[resolved_sample_col]
    str_vals = raw_series.astype("string").str.strip()
    is_missing = (
        raw_series.isna()
        | (str_vals == "")
        | str_vals.str.lower().isin({"nan", "none", "<na>"})
    )
    clean_series = str_vals.where(~is_missing, other="Sample_0").astype(str)
    seen_samples = list(dict.fromkeys(clean_series.tolist()))
    raw_vals = clean_series.to_numpy()
    return {
        s_name: np.flatnonzero(raw_vals == s_name).astype(np.int64)
        for s_name in seen_samples
    }


def _extract_xy_pixels(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(x_px, y_px)`` float64 arrays from *df*."""
    if COL_X in df.columns and COL_Y in df.columns:
        x_col, y_col = COL_X, COL_Y
    else:
        x_col, y_col = _resolve_coord_columns(df)
    x_arr = pd.to_numeric(df[x_col], errors="coerce").to_numpy(dtype=np.float64)
    y_arr = pd.to_numeric(df[y_col], errors="coerce").to_numpy(dtype=np.float64)
    return x_arr, y_arr


def _build_delaunay_pairs(
    coords_um: np.ndarray,
    max_edge_um: Optional[float],
) -> Tuple[np.ndarray, np.ndarray]:
    """Construct undirected 1-hop Delaunay pairs on valid 2D coordinates."""
    n = len(coords_um)
    if n < 2:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty

    if n == 2:
        u = np.array([0], dtype=np.int64)
        v = np.array([1], dtype=np.int64)
    else:
        try:
            tri = Delaunay(coords_um)
            simplices = tri.simplices
            edges = np.vstack(
                [
                    simplices[:, [0, 1]],
                    simplices[:, [1, 2]],
                    simplices[:, [0, 2]],
                ]
            )
            edges.sort(axis=1)
            unique_edges = np.unique(edges, axis=0)
            u = unique_edges[:, 0].astype(np.int64, copy=False)
            v = unique_edges[:, 1].astype(np.int64, copy=False)
        except QhullError:
            u, v = _fallback_degenerate_delaunay_pairs(coords_um)

    if u.size == 0:
        return u, v

    if max_edge_um is not None:
        limit = float(max_edge_um)
        lengths = np.hypot(
            coords_um[u, 0] - coords_um[v, 0],
            coords_um[u, 1] - coords_um[v, 1],
        )
        keep = lengths <= limit
        u = u[keep]
        v = v[keep]

    return u, v


def _fallback_degenerate_delaunay_pairs(
    coords_um: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Handle collinear, coincident, or low-rank coordinates on Qhull failure."""
    n = len(coords_um)
    if n < 2:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty

    centered = coords_um - np.mean(coords_um, axis=0, keepdims=True)
    _, singular_vals, vt = np.linalg.svd(centered, full_matrices=False)
    if singular_vals.size > 0 and singular_vals[0] > 1e-12:
        proj = centered @ vt[0]
        order = np.argsort(proj, kind="mergesort")
        pairs: List[Tuple[int, int]] = []
        for idx in range(n - 1):
            a, b = int(order[idx]), int(order[idx + 1])
            if a != b:
                pairs.append((min(a, b), max(a, b)))
        # Also connect any coincident points that share identical coordinates.
        i = 0
        while i < n:
            j = i + 1
            while j < n and abs(proj[order[j]] - proj[order[i]]) <= 1e-12:
                for p in range(i, j):
                    a, b = int(order[p]), int(order[j])
                    if a != b:
                        pairs.append((min(a, b), max(a, b)))
                j += 1
            i = j
        if not pairs:
            empty = np.empty(0, dtype=np.int64)
            return empty, empty
        arr = np.unique(np.asarray(pairs, dtype=np.int64), axis=0)
        return arr[:, 0], arr[:, 1]

    # All coordinates are identical: connect a compact small graph or 2-NN ring.
    if n <= 4:
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    else:
        pairs = [(min(i, (i + 1) % n), max(i, (i + 1) % n)) for i in range(n)]
    arr = np.unique(np.asarray(pairs, dtype=np.int64), axis=0)
    return arr[:, 0], arr[:, 1]


def _pairs_to_symmetric_csr(
    n: int,
    u: np.ndarray,
    v: np.ndarray,
) -> sp.csr_matrix:
    """Build a symmetric zero-diagonal boolean CSR matrix from undirected pairs ``(u, v)``."""
    if n == 0 or u.size == 0:
        return sp.csr_matrix((n, n), dtype=bool)
    mask = u != v
    u = u[mask]
    v = v[mask]
    if u.size == 0:
        return sp.csr_matrix((n, n), dtype=bool)
    rows = np.concatenate([u, v])
    cols = np.concatenate([v, u])
    data = np.ones(rows.size, dtype=bool)
    adj = sp.csr_matrix((data, (rows, cols)), shape=(n, n), dtype=bool)
    adj.sum_duplicates()
    adj.setdiag(False)
    adj.eliminate_zeros()
    return adj


def _expand_delaunay_hops(
    adj1: sp.csr_matrix,
    hop: int,
    exact_ring: bool,
) -> sp.csr_matrix:
    """Compute exact or cumulative geodesic hop neighborhoods from 1-hop ``adj1``."""
    n = adj1.shape[0]
    if n == 0:
        return adj1.copy()
    if hop == 1:
        out = ((adj1 + adj1.T) > 0).astype(bool)
        out.setdiag(False)
        out.eliminate_zeros()
        return out

    ident = sp.eye(n, dtype=bool, format="csr")
    reach_1 = (adj1 + ident).astype(bool)
    prev_reach = reach_1
    cur_reach = reach_1
    for _ in range(2, hop + 1):
        prev_reach = cur_reach
        cur_reach = (cur_reach @ reach_1).astype(bool)

    if exact_ring:
        ring = cur_reach.astype(np.int8) - prev_reach.astype(np.int8)
    else:
        ring = cur_reach.astype(np.int8) - ident.astype(np.int8)

    ring.eliminate_zeros()
    out = ring.astype(bool)
    out = (out + out.T).astype(bool)
    out.setdiag(False)
    out.eliminate_zeros()
    return out


def _build_knn_csr(
    coords_um: np.ndarray,
    k: int,
    radius_um: Optional[float],
    symmetric: bool,
) -> sp.csr_matrix:
    """Build unconstrained ``knn`` or ``knn_radius`` adjacency CSR matrix."""
    n = len(coords_um)
    k_eff = min(max(0, int(k)), max(0, n - 1))
    if n < 2 or k_eff == 0:
        return sp.csr_matrix((n, n), dtype=bool)
    if radius_um is not None and float(radius_um) <= 0.0:
        return sp.csr_matrix((n, n), dtype=bool)

    tree = cKDTree(coords_um)
    query_k = min(n, k_eff + 1)
    query_kwargs: Dict[str, Any] = {"k": query_k}
    if radius_um is not None:
        query_kwargs["distance_upper_bound"] = float(radius_um)

    dists, indices = tree.query(coords_um, **query_kwargs)
    dists = np.atleast_2d(dists)
    indices = np.atleast_2d(indices)
    if dists.shape[0] != n:
        dists = dists.reshape(n, query_k)
        indices = indices.reshape(n, query_k)

    rows_list: List[np.ndarray] = []
    cols_list: List[np.ndarray] = []

    row_arange = np.arange(n, dtype=np.int64)[:, None]
    valid = (indices < n) & (indices != row_arange) & np.isfinite(dists)
    if radius_um is not None:
        valid &= dists <= float(radius_um)

    # Keep at most k_eff non-self neighbors per row (handles coincident points).
    for row_i in range(n):
        nbrs = indices[row_i][valid[row_i]]
        if nbrs.size > k_eff:
            nbrs = nbrs[:k_eff]
        if nbrs.size > 0:
            rows_list.append(np.full(nbrs.size, row_i, dtype=np.int64))
            cols_list.append(nbrs.astype(np.int64, copy=False))

    if not rows_list:
        return sp.csr_matrix((n, n), dtype=bool)

    rows = np.concatenate(rows_list)
    cols = np.concatenate(cols_list)
    adj = sp.csr_matrix((np.ones(rows.size, dtype=bool), (rows, cols)), shape=(n, n), dtype=bool)
    adj.sum_duplicates()
    adj.setdiag(False)
    adj.eliminate_zeros()

    if symmetric:
        adj = (adj + adj.T).astype(bool)
        adj.setdiag(False)
        adj.eliminate_zeros()
    return adj


def _build_radius_csr(coords_um: np.ndarray, radius_um: float) -> sp.csr_matrix:
    """Build symmetric zero-diagonal adjacency connecting all pairs within ``radius_um``."""
    n = len(coords_um)
    if n < 2 or float(radius_um) <= 0.0:
        return sp.csr_matrix((n, n), dtype=bool)

    tree = cKDTree(coords_um)
    pairs = tree.query_pairs(r=float(radius_um), output_type="ndarray")
    if pairs.size == 0:
        return sp.csr_matrix((n, n), dtype=bool)
    return _pairs_to_symmetric_csr(n, pairs[:, 0].astype(np.int64), pairs[:, 1].astype(np.int64))


def _build_sample_subgraph(
    coords_um: np.ndarray,
    mode: str,
    hop: int,
    exact_ring: bool,
    k: int,
    radius_um: float,
    max_edge_um: Optional[float],
    symmetric: bool,
) -> sp.csr_matrix:
    """Construct adjacency matrix for one sample's coordinates (in um)."""
    n = len(coords_um)
    if n < 2:
        return sp.csr_matrix((n, n), dtype=bool)

    valid_mask = np.isfinite(coords_um).all(axis=1)
    if not np.any(valid_mask):
        return sp.csr_matrix((n, n), dtype=bool)

    valid_idx = np.flatnonzero(valid_mask)
    valid_coords = coords_um[valid_idx]

    if mode == "delaunay":
        u, v = _build_delaunay_pairs(valid_coords, max_edge_um=max_edge_um)
        adj1 = _pairs_to_symmetric_csr(len(valid_idx), u, v)
        sub_valid = _expand_delaunay_hops(adj1, hop=hop, exact_ring=exact_ring)
    elif mode == "knn":
        sub_valid = _build_knn_csr(
            valid_coords,
            k=k,
            radius_um=None,
            symmetric=symmetric,
        )
    elif mode == "knn_radius":
        sub_valid = _build_knn_csr(
            valid_coords,
            k=k,
            radius_um=radius_um,
            symmetric=symmetric,
        )
    elif mode == "radius":
        sub_valid = _build_radius_csr(valid_coords, radius_um=radius_um)
    else:
        raise ValueError(f"Unsupported graph mode: {mode!r}")

    if len(valid_idx) == n:
        return sub_valid

    vr, vc = sub_valid.nonzero()
    if vr.size == 0:
        return sp.csr_matrix((n, n), dtype=bool)
    global_r = valid_idx[vr]
    global_c = valid_idx[vc]
    out = sp.csr_matrix(
        (np.ones(global_r.size, dtype=bool), (global_r, global_c)),
        shape=(n, n),
        dtype=bool,
    )
    out.setdiag(False)
    out.eliminate_zeros()
    return out


def build_spatial_graph(
    df: pd.DataFrame,
    mode: str = "delaunay",
    hop: int = 1,
    exact_ring: bool = True,
    k: int = 10,
    radius_um: float = 50.0,
    max_edge_um: Optional[float] = None,
    microns_per_pixel: float = 1.0,
    sample_col: Optional[str] = None,
    symmetric: bool = True,
) -> SpatialGraphResult:
    """Build a strictly per-sample block-diagonal spatial cell graph.

    Args:
        mode: ``"delaunay"``, ``"knn"``, ``"knn_radius"``, or ``"radius"`` (or UI aliases).
        radius_um: Distance cutoff in micrometers (``um``).
        max_edge_um: Optional max 1-hop Delaunay chord length in micrometers (``um``).
        microns_per_pixel: Coordinate scale factor (``um/px``).
    """
    if not np.isfinite(microns_per_pixel) or float(microns_per_pixel) <= 0.0:
        raise ValueError(
            f"microns_per_pixel must be positive and finite, got {microns_per_pixel!r}."
        )

    norm_mode, eff_hop = normalize_graph_mode(mode, hop=hop)
    if eff_hop < 1:
        raise ValueError(f"hop must be >= 1, got {eff_hop!r}.")
    if max_edge_um is not None and float(max_edge_um) <= 0.0:
        max_edge_um = None

    n_cells = len(df)
    if sample_col is not None:
        if sample_col not in df.columns:
            raise KeyError(f"Sample column {sample_col!r} not found in DataFrame.")
        resolved_sample_col: Optional[str] = sample_col
    else:
        resolved_sample_col = find_sample_column(df)

    if n_cells == 0:
        return SpatialGraphResult(
            adjacency=sp.csr_matrix((0, 0), dtype=bool),
            n_cells=0,
            mode=norm_mode,
            params={
                "mode": norm_mode,
                "hop": eff_hop,
                "exact_ring": bool(exact_ring),
                "k": int(k),
                "radius_um": float(radius_um),
                "max_edge_um": float(max_edge_um) if max_edge_um is not None else None,
                "microns_per_pixel": float(microns_per_pixel),
                "sample_col": resolved_sample_col,
                "symmetric": bool(symmetric or norm_mode in ("delaunay", "radius")),
            },
            mean_degree=0.0,
            edge_count=0,
            sample_slices={},
            edge_lengths_um=np.empty(0, dtype=np.float64),
            coords_yx=np.empty((0, 2), dtype=np.float64),
        )

    x_px, y_px = _extract_xy_pixels(df)
    scale = float(microns_per_pixel)
    coords_um_all = np.column_stack([x_px * scale, y_px * scale])
    coords_yx_all = np.column_stack([y_px, x_px]).astype(np.float64, copy=False)

    sample_slices = _partition_sample_slices(
        df,
        resolved_sample_col,
        fallback_key=COL_SAMPLE,
    )

    eff_symmetric = bool(symmetric or norm_mode in ("delaunay", "radius"))
    global_rows: List[np.ndarray] = []
    global_cols: List[np.ndarray] = []

    for s_idx in sample_slices.values():
        if s_idx.size < 2:
            continue
        sub_adj = _build_sample_subgraph(
            coords_um_all[s_idx],
            mode=norm_mode,
            hop=eff_hop,
            exact_ring=bool(exact_ring),
            k=int(k),
            radius_um=float(radius_um),
            max_edge_um=max_edge_um,
            symmetric=eff_symmetric,
        )
        sr, sc = sub_adj.nonzero()
        if sr.size > 0:
            global_rows.append(s_idx[sr])
            global_cols.append(s_idx[sc])

    if global_rows:
        r_all = np.concatenate(global_rows)
        c_all = np.concatenate(global_cols)
        adjacency = sp.csr_matrix(
            (np.ones(r_all.size, dtype=bool), (r_all, c_all)),
            shape=(n_cells, n_cells),
            dtype=bool,
        )
        adjacency.sum_duplicates()
        adjacency.setdiag(False)
        adjacency.eliminate_zeros()
    else:
        adjacency = sp.csr_matrix((n_cells, n_cells), dtype=bool)

    if eff_symmetric:
        edge_r, edge_c = sp.triu(adjacency, k=1).nonzero()
        edge_count = int(edge_r.size)
    else:
        edge_r, edge_c = adjacency.nonzero()
        edge_count = int(edge_r.size)

    if edge_count > 0:
        edge_lengths_um = np.hypot(
            coords_um_all[edge_r, 0] - coords_um_all[edge_c, 0],
            coords_um_all[edge_r, 1] - coords_um_all[edge_c, 1],
        ).astype(np.float64, copy=False)
    else:
        edge_lengths_um = np.empty(0, dtype=np.float64)

    mean_degree = float(adjacency.nnz / n_cells) if n_cells > 0 else 0.0

    params = {
        "mode": norm_mode,
        "hop": eff_hop,
        "exact_ring": bool(exact_ring),
        "k": int(k),
        "radius_um": float(radius_um),
        "max_edge_um": float(max_edge_um) if max_edge_um is not None else None,
        "microns_per_pixel": scale,
        "sample_col": resolved_sample_col,
        "symmetric": eff_symmetric,
    }

    return SpatialGraphResult(
        adjacency=adjacency,
        n_cells=n_cells,
        mode=norm_mode,
        params=params,
        mean_degree=mean_degree,
        edge_count=edge_count,
        sample_slices=sample_slices,
        edge_lengths_um=edge_lengths_um,
        coords_yx=coords_yx_all,
    )


def extract_pair_edges_yx(
    df: pd.DataFrame,
    adjacency: sp.spmatrix,
    source_mask: np.ndarray | pd.Series | Sequence[bool] | Iterable[bool],
    target_mask: np.ndarray | pd.Series | Sequence[bool] | Iterable[bool],
    max_edges: Optional[int] = 5000,
) -> np.ndarray:
    """Extract deduplicated ``(E, 2, 2)`` line segments ``[[y_src, x_src], [y_tgt, x_tgt]]`` in px."""
    n_cells = len(df)
    if adjacency.shape != (n_cells, n_cells):
        raise ValueError(
            f"Adjacency shape {adjacency.shape} does not match DataFrame length {n_cells}."
        )
    if n_cells == 0:
        return np.empty((0, 2, 2), dtype=np.float64)

    src = np.asarray(list(source_mask) if not hasattr(source_mask, "__len__") else source_mask,
                     dtype=bool).ravel()
    tgt = np.asarray(list(target_mask) if not hasattr(target_mask, "__len__") else target_mask,
                     dtype=bool).ravel()
    if src.size != n_cells or tgt.size != n_cells:
        raise ValueError(
            f"Mask lengths ({src.size}, {tgt.size}) must match DataFrame length {n_cells}."
        )

    x_px, y_px = _extract_xy_pixels(df)
    u, v = adjacency.nonzero()
    if u.size == 0:
        return np.empty((0, 2, 2), dtype=np.float64)

    keep = (u != v) & src[u] & tgt[v]
    if not np.any(keep):
        return np.empty((0, 2, 2), dtype=np.float64)

    u = u[keep]
    v = v[keep]

    finite_keep = (
        np.isfinite(x_px[u]) & np.isfinite(y_px[u])
        & np.isfinite(x_px[v]) & np.isfinite(y_px[v])
    )
    u = u[finite_keep]
    v = v[finite_keep]
    if u.size == 0:
        return np.empty((0, 2, 2), dtype=np.float64)

    # Deduplicate unordered node pairs {u, v} while preserving first source->target order.
    pair_keys = np.column_stack([np.minimum(u, v), np.maximum(u, v)])
    _, first_idx = np.unique(pair_keys, axis=0, return_index=True)
    first_idx.sort()
    u = u[first_idx]
    v = v[first_idx]

    if max_edges is not None and int(max_edges) > 0 and u.size > int(max_edges):
        sel = np.linspace(0, u.size - 1, int(max_edges), dtype=np.int64)
        u = u[sel]
        v = v[sel]

    segments = np.empty((u.size, 2, 2), dtype=np.float64)
    segments[:, 0, 0] = y_px[u]
    segments[:, 0, 1] = x_px[u]
    segments[:, 1, 0] = y_px[v]
    segments[:, 1, 1] = x_px[v]
    return segments


_SAMPLE_EXT_RE = re.compile(r"(?:\.ome)?\.tiff?$", re.IGNORECASE)
_SAMPLE_ROLE_RE = re.compile(r"(?:_image|_mask)$", re.IGNORECASE)

_LAYER_SUMMARY_COLUMNS: Tuple[str, ...] = (
    "layer",
    "cell_type",
    "count",
    "layer_total",
    "proportion",
    "percentage",
    "baseline_proportion",
    "log2_enrichment",
)


def _normalize_sample_key(value: object) -> str:
    """Strip whitespace, TIFF extensions, and ``_image``/``_mask`` suffixes."""
    if value is None:
        return ""
    text = str(value).strip()
    if not text:
        return ""
    text = _SAMPLE_EXT_RE.sub("", text)
    text = _SAMPLE_ROLE_RE.sub("", text)
    return text.strip()


def _lookup_sample_entry(
    mapping: Optional[Dict[str, Any]],
    sample_name: str,
) -> Any:
    """Look up *sample_name* in *mapping* by exact key then unambiguous normalized key."""
    if not mapping:
        return None
    if sample_name in mapping:
        return mapping[sample_name]
    norm_target = _normalize_sample_key(sample_name)
    if not norm_target:
        return None
    matches = [v for k, v in mapping.items() if _normalize_sample_key(k) == norm_target]
    return matches[0] if len(matches) == 1 else None


def _resolve_df_xy_pixels(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract float64 ``(x_px, y_px)`` vectors for Voronoi computation."""
    if x_col in df.columns and y_col in df.columns:
        return (
            pd.to_numeric(df[x_col], errors="coerce").to_numpy(dtype=np.float64),
            pd.to_numeric(df[y_col], errors="coerce").to_numpy(dtype=np.float64),
        )
    if x_col == COL_X and y_col == COL_Y:
        return _extract_xy_pixels(df)
    raise KeyError(f"Coordinate columns ({x_col!r}, {y_col!r}) not found in DataFrame.")


def _jitter_coincident_points_xy(
    pts_xy: np.ndarray,
    jitter_radius_px: float = 1e-3,
    min_sep_px: float = 1e-5,
) -> np.ndarray:
    """Deterministically spread coincident/near-coincident points along a tiny spiral."""
    n = len(pts_xy)
    if n < 2:
        return pts_xy.copy()

    out = pts_xy.astype(np.float64, copy=True)
    golden_angle = 2.399963229728653

    for pass_idx in range(2):
        pairs = cKDTree(out).query_pairs(r=min_sep_px)
        if not pairs:
            return out

        parent = list(range(n))

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for a, b in pairs:
            ra, rb = _find(int(a)), _find(int(b))
            if ra != rb:
                parent[rb] = ra

        groups: Dict[int, List[int]] = {}
        for i in range(n):
            root = _find(i)
            groups.setdefault(root, []).append(i)

        scale_mult = 1.0 if pass_idx == 0 else 2.5
        for members in groups.values():
            if len(members) < 2:
                continue
            members.sort()
            cx = float(np.mean(out[members, 0]))
            cy = float(np.mean(out[members, 1]))
            for j, idx in enumerate(members):
                theta = j * golden_angle + (0.5 * pass_idx)
                rad = jitter_radius_px * scale_mult * float(np.sqrt(j + 1.0))
                out[idx, 0] = cx + rad * float(np.cos(theta))
                out[idx, 1] = cy + rad * float(np.sin(theta))

    return out


def _build_sample_clip_geometry_xy(
    pts_xy: np.ndarray,
    clip_polygons_yx: Optional[Sequence[np.ndarray]],
    image_shape_hw: Optional[Tuple[int, int]],
    pad_px: float,
) -> Optional[BaseGeometry]:
    """Construct valid Shapely ``(X, Y)`` clipping geometry for one sample."""
    if clip_polygons_yx is not None:
        valid_polys: List[BaseGeometry] = []
        for poly_yx in clip_polygons_yx:
            if poly_yx is None:
                continue
            arr = np.asarray(poly_yx, dtype=np.float64)
            if arr.ndim != 2 or arr.shape[1] < 2:
                continue
            arr = arr[:, :2]
            arr = arr[np.all(np.isfinite(arr), axis=1)]
            if len(arr) < 3:
                continue
            geom = Polygon(arr[:, [1, 0]])
            if not geom.is_valid:
                geom = geom.buffer(0)
            if not geom.is_empty and geom.area > 0.0:
                valid_polys.append(geom)
        if valid_polys:
            unioned = shapely.unary_union(valid_polys)
            if not unioned.is_valid:
                unioned = unioned.buffer(0)
            if not unioned.is_empty and unioned.area > 0.0:
                return unioned

    hull = shapely.convex_hull(shapely.multipoints(pts_xy))
    clip = hull.buffer(float(pad_px), quad_segs=12)
    if image_shape_hw is not None and len(image_shape_hw) >= 2:
        h = float(image_shape_hw[0])
        w = float(image_shape_hw[1])
        if np.isfinite(h) and np.isfinite(w) and h > 0.0 and w > 0.0:
            clip = clip.intersection(shapely.box(0.0, 0.0, w, h))

    if not clip.is_valid:
        clip = clip.buffer(0)
    if clip.is_empty or clip.area <= 0.0:
        return None
    return clip


def _extract_polygon_parts(geom: Optional[BaseGeometry]) -> List[Polygon]:
    """Extract all positive-area Shapely Polygon parts from *geom*."""
    if geom is None or geom.is_empty:
        return []
    gtype = geom.geom_type
    if gtype == "Polygon":
        return [geom] if geom.area > 1e-12 else []
    if gtype in ("MultiPolygon", "GeometryCollection"):
        parts: List[Polygon] = []
        for part in geom.geoms:
            if part.geom_type == "Polygon" and not part.is_empty and part.area > 1e-12:
                parts.append(part)
        return parts
    return []


def _select_cell_polygon_xy(
    geom: Optional[BaseGeometry],
    orig_pt: BaseGeometry,
    jitter_pt: BaseGeometry,
) -> Optional[Polygon]:
    """Pick the single cell Polygon from a clipped geometry, resolving MultiPolygons."""
    parts = _extract_polygon_parts(geom)
    if not parts:
        return None
    if len(parts) == 1:
        poly: BaseGeometry = parts[0]
    else:
        covering = [p for p in parts if p.covers(orig_pt)]
        if not covering:
            covering = [p for p in parts if p.covers(jitter_pt)]
        if covering:
            poly = max(covering, key=lambda p: p.area)
        else:
            poly = min(parts, key=lambda p: (p.distance(orig_pt), -p.area))

    if not poly.is_valid:
        poly = poly.buffer(0)
        repaired = _extract_polygon_parts(poly)
        if not repaired:
            return None
        poly = max(repaired, key=lambda p: p.area)

    if poly.is_empty or poly.area <= 1e-12:
        return None
    return poly  # type: ignore[return-value]


def _polygon_xy_to_yx_array(poly: Polygon) -> Optional[np.ndarray]:
    """Convert a Shapely Polygon exterior ring into open ``(V, 2)`` ``(Y, X)`` coordinates."""
    coords_xy = np.asarray(poly.exterior.coords, dtype=np.float64)[:, :2]
    if len(coords_xy) > 3 and np.allclose(coords_xy[0], coords_xy[-1]):
        coords_xy = coords_xy[:-1]
    if len(coords_xy) < 3 or not np.all(np.isfinite(coords_xy)):
        return None
    return coords_xy[:, [1, 0]].copy()


def _estimate_sample_pad_px(pts_xy: np.ndarray, r_px: Optional[float]) -> float:
    """Choose a clean convex-hull buffer padding in pixels for unbounded samples."""
    if r_px is not None and np.isfinite(r_px) and r_px > 0.0:
        return float(r_px)
    if len(pts_xy) < 2:
        return 50.0
    dists, _ = cKDTree(pts_xy).query(pts_xy, k=2)
    nn_dists = dists[:, 1]
    nn_dists = nn_dists[np.isfinite(nn_dists) & (nn_dists > 0.0)]
    if nn_dists.size == 0:
        return 25.0
    return float(np.clip(np.median(nn_dists), 5.0, 50.0))


def compute_clipped_voronoi_cells(
    df: pd.DataFrame,
    *,
    sample_col: str = COL_SAMPLE,
    x_col: str = COL_X,
    y_col: str = COL_Y,
    pixel_size_um: float = 1.0,
    calibrated: bool = True,
    max_cell_radius_um: Optional[float] = 50.0,
    clip_polygons_yx_by_sample: Optional[Dict[str, Sequence[np.ndarray]]] = None,
    image_shapes_by_sample: Optional[Dict[str, Tuple[int, int]]] = None,
) -> VoronoiTessellationResult:
    """Compute sample-isolated, boundary- and radius-clipped Voronoi cell polygons.

    - Partitions rows by sample so Voronoi cells never cross sample boundaries
    - Jitters coincident coordinates deterministically and handles ``N < 3`` gracefully
    - Returns ``(V_i, 2)`` float64 rings in ``(Y, X)`` order plus calibrated local cell density
    """
    is_calibrated = bool(
        calibrated and np.isfinite(pixel_size_um) and float(pixel_size_um) > 0.0
    )
    unit_label = "cells/mm\u00b2" if is_calibrated else "cells/px\u00b2"
    unit_factor = ((float(pixel_size_um) ** 2) / 1_000_000.0) if is_calibrated else 1.0

    r_px: Optional[float] = None
    if (
        max_cell_radius_um is not None
        and np.isfinite(max_cell_radius_um)
        and float(max_cell_radius_um) > 0.0
    ):
        r_px = (
            float(max_cell_radius_um) / float(pixel_size_um)
            if is_calibrated
            else float(max_cell_radius_um)
        )

    n_cells = len(df) if df is not None else 0
    if n_cells == 0:
        return VoronoiTessellationResult(
            polygons_yx=[],
            areas_px2=np.empty(0, dtype=np.float64),
            areas_unit=np.empty(0, dtype=np.float64),
            local_density=np.empty(0, dtype=np.float64),
            sample_slices={},
            unit_label=unit_label,
        )

    x_px, y_px = _resolve_df_xy_pixels(df, x_col, y_col)
    if sample_col in df.columns:
        resolved_sample_col: Optional[str] = sample_col
    elif sample_col == COL_SAMPLE:
        resolved_sample_col = find_sample_column(df)
    else:
        resolved_sample_col = None

    sample_slices = _partition_sample_slices(
        df,
        resolved_sample_col,
        fallback_key="Sample_0",
    )

    polygons_yx: List[Optional[np.ndarray]] = [None] * n_cells
    areas_px2 = np.full(n_cells, np.nan, dtype=np.float64)
    areas_unit = np.full(n_cells, np.nan, dtype=np.float64)
    local_density = np.full(n_cells, np.nan, dtype=np.float64)

    for s_name, s_idx in sample_slices.items():
        if s_idx.size == 0:
            continue
        sx = x_px[s_idx]
        sy = y_px[s_idx]
        finite_mask = np.isfinite(sx) & np.isfinite(sy)
        if not np.any(finite_mask):
            continue

        valid_global = s_idx[finite_mask]
        orig_xy = np.column_stack([sx[finite_mask], sy[finite_mask]]).astype(
            np.float64, copy=False
        )
        m = len(orig_xy)

        pad_px = _estimate_sample_pad_px(orig_xy, r_px)
        clip_polys = _lookup_sample_entry(clip_polygons_yx_by_sample, s_name)
        img_shape = _lookup_sample_entry(image_shapes_by_sample, s_name)
        clip_geom = _build_sample_clip_geometry_xy(orig_xy, clip_polys, img_shape, pad_px)
        if clip_geom is None:
            continue

        jitter_xy = _jitter_coincident_points_xy(orig_xy)
        orig_pts = shapely.points(orig_xy)
        jitter_pts = shapely.points(jitter_xy)

        cell_geoms: Optional[np.ndarray] = None
        if m >= 2:
            try:
                vor = shapely.voronoi_polygons(
                    shapely.multipoints(jitter_xy),
                    extend_to=clip_geom,
                    ordered=True,
                )
                raw_geoms = np.asarray(vor.geoms, dtype=object)
                if raw_geoms.shape[0] == m:
                    clipped = shapely.intersection(raw_geoms, clip_geom)
                    if r_px is not None:
                        disks = shapely.buffer(orig_pts, r_px, quad_segs=12)
                        clipped = shapely.intersection(clipped, disks)
                    cell_geoms = clipped
            except Exception:
                cell_geoms = None

        if cell_geoms is None:
            buf_rad = r_px if r_px is not None else pad_px
            disks = shapely.buffer(orig_pts, buf_rad, quad_segs=12)
            cell_geoms = shapely.intersection(disks, clip_geom)

        for k in range(m):
            poly = _select_cell_polygon_xy(cell_geoms[k], orig_pts[k], jitter_pts[k])
            if poly is None:
                continue
            poly_yx = _polygon_xy_to_yx_array(poly)
            if poly_yx is None:
                continue
            area_px = float(poly.area)
            area_u = area_px * unit_factor
            if area_px > 0.0 and area_u > 0.0 and np.isfinite(area_u):
                g_idx = int(valid_global[k])
                polygons_yx[g_idx] = poly_yx
                areas_px2[g_idx] = area_px
                areas_unit[g_idx] = area_u
                local_density[g_idx] = 1.0 / area_u

    return VoronoiTessellationResult(
        polygons_yx=polygons_yx,
        areas_px2=areas_px2,
        areas_unit=areas_unit,
        local_density=local_density,
        sample_slices=sample_slices,
        unit_label=unit_label,
    )


def extract_graph_edge_segments_yx(
    graph_result: SpatialGraphResult,
    *,
    sample_name: Optional[str] = None,
    cell_mask: Optional[np.ndarray] = None,
    max_length_px: Optional[float] = None,
) -> np.ndarray:
    """Emit unique undirected graph edges as ``(E, 2, 2)`` ``(Y, X)`` line segments in px.

    - Symmetrizes ``graph_result.adjacency`` and extracts unique pairs via ``triu(adj, k=1)``
    - Filters by optional ``sample_name``, endpoint ``cell_mask``, and Euclidean ``max_length_px``
    """
    n_cells = int(graph_result.n_cells)
    adj = graph_result.adjacency
    if adj.shape != (n_cells, n_cells):
        raise ValueError(
            f"Adjacency shape {adj.shape} does not match n_cells {n_cells}."
        )
    if n_cells == 0 or adj.nnz == 0:
        return np.empty((0, 2, 2), dtype=np.float64)

    if graph_result.coords_yx is None:
        raise ValueError(
            "graph_result.coords_yx is None; build graph with build_spatial_graph() "
            "or attach (N, 2) pixel (Y, X) coordinates."
        )
    coords_yx = np.asarray(graph_result.coords_yx, dtype=np.float64)
    if coords_yx.shape != (n_cells, 2):
        raise ValueError(
            f"Expected coords_yx shape ({n_cells}, 2), got {coords_yx.shape}."
        )

    sym_adj = (adj + adj.T).astype(bool)
    upper = sp.triu(sym_adj, k=1)
    u, v = upper.nonzero()
    if u.size == 0:
        return np.empty((0, 2, 2), dtype=np.float64)

    s_idx: Optional[np.ndarray] = None
    if sample_name is not None:
        resolved = _lookup_sample_entry(graph_result.sample_slices, sample_name)
        if resolved is None:
            return np.empty((0, 2, 2), dtype=np.float64)
        s_idx = np.asarray(resolved, dtype=np.int64)
        if s_idx.size == 0:
            return np.empty((0, 2, 2), dtype=np.float64)
        in_sample = np.zeros(n_cells, dtype=bool)
        in_sample[s_idx] = True
        keep_sample = in_sample[u] & in_sample[v]
        u = u[keep_sample]
        v = v[keep_sample]
        if u.size == 0:
            return np.empty((0, 2, 2), dtype=np.float64)

    if cell_mask is not None:
        mask_arr = np.asarray(cell_mask, dtype=bool).ravel()
        if mask_arr.size == n_cells:
            keep_mask = mask_arr[u] & mask_arr[v]
        elif s_idx is not None and mask_arr.size == s_idx.size:
            global_mask = np.zeros(n_cells, dtype=bool)
            global_mask[s_idx] = mask_arr
            keep_mask = global_mask[u] & global_mask[v]
        else:
            raise ValueError(
                f"cell_mask length ({mask_arr.size}) must match n_cells ({n_cells})."
            )
        u = u[keep_mask]
        v = v[keep_mask]
        if u.size == 0:
            return np.empty((0, 2, 2), dtype=np.float64)

    finite = np.isfinite(coords_yx[u]).all(axis=1) & np.isfinite(coords_yx[v]).all(axis=1)
    u = u[finite]
    v = v[finite]
    if u.size == 0:
        return np.empty((0, 2, 2), dtype=np.float64)

    if max_length_px is not None:
        limit = float(max_length_px)
        if not np.isfinite(limit):
            raise ValueError(f"max_length_px must be finite, got {max_length_px!r}.")
        lengths = np.hypot(
            coords_yx[u, 0] - coords_yx[v, 0],
            coords_yx[u, 1] - coords_yx[v, 1],
        )
        keep_len = lengths <= limit
        u = u[keep_len]
        v = v[keep_len]
        if u.size == 0:
            return np.empty((0, 2, 2), dtype=np.float64)

    segments = np.empty((u.size, 2, 2), dtype=np.float64)
    segments[:, 0, :] = coords_yx[u]
    segments[:, 1, :] = coords_yx[v]
    return segments


def _normalize_layer_labels(labels: Sequence[Any], n_cells: int) -> np.ndarray:
    """Normalize per-cell labels into stripped strings (empty string when missing)."""
    raw_series = (
        labels
        if isinstance(labels, pd.Series)
        else pd.Series(list(labels) if not hasattr(labels, "__len__") else labels)
    )
    if len(raw_series) != n_cells:
        raise ValueError(
            f"labels length ({len(raw_series)}) must match graph_result.n_cells ({n_cells})."
        )
    if n_cells == 0:
        return np.empty(0, dtype=object)
    str_vals = raw_series.astype("string").str.strip()
    is_missing = (
        raw_series.isna()
        | (str_vals == "")
        | str_vals.str.lower().isin({"nan", "none", "<na>"})
    )
    return str_vals.where(~is_missing, other="").astype(str).to_numpy()


def compute_concentric_neighbor_layers(
    graph_result: SpatialGraphResult,
    labels: Sequence[Any],
    anchor_types: Sequence[str],
    *,
    max_layers: int = 3,
    sample_name: Optional[str] = None,
) -> ConcentricLayerResult:
    """Run sample-scoped multi-source BFS to quantify 1..*max_layers* neighbor shells.

    - Assigns ``0`` to anchor cells, ``1..max_layers`` to exact geodesic hop shells, and ``-1`` otherwise
    - Records inter-layer edges ``(u_in_layer_{k-1}, v_in_layer_k)`` and finite ``log2_enrichment`` vs scoped baseline
    """
    n_layers = int(max_layers)
    if n_layers < 1:
        raise ValueError(f"max_layers must be >= 1, got {max_layers!r}.")

    n_cells = int(graph_result.n_cells)
    if graph_result.adjacency.shape != (n_cells, n_cells):
        raise ValueError(
            f"Adjacency shape {graph_result.adjacency.shape} does not match n_cells {n_cells}."
        )

    if isinstance(anchor_types, str):
        anchor_list = [anchor_types.strip()] if anchor_types.strip() else []
    else:
        anchor_list = list(
            dict.fromkeys(
                str(a).strip()
                for a in anchor_types
                if a is not None and str(a).strip()
            )
        )

    clean_labels = _normalize_layer_labels(labels, n_cells)
    cell_layer = np.full(n_cells, -1, dtype=np.int32)
    empty_hops: Dict[int, Tuple[np.ndarray, np.ndarray]] = {
        k: (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64))
        for k in range(1, n_layers + 1)
    }

    if n_cells == 0 or not anchor_list:
        return ConcentricLayerResult(
            anchor_types=anchor_list,
            max_layers=n_layers,
            cell_layer=cell_layer,
            layer_summary_df=pd.DataFrame(columns=list(_LAYER_SUMMARY_COLUMNS)),
            hop_edges_by_layer=empty_hops,
        )

    if sample_name is not None:
        resolved = _lookup_sample_entry(graph_result.sample_slices, sample_name)
        if resolved is None:
            return ConcentricLayerResult(
                anchor_types=anchor_list,
                max_layers=n_layers,
                cell_layer=cell_layer,
                layer_summary_df=pd.DataFrame(columns=list(_LAYER_SUMMARY_COLUMNS)),
                hop_edges_by_layer=empty_hops,
            )
        s_arr = np.asarray(resolved, dtype=np.int64)
        sample_groups = [s_arr] if s_arr.size > 0 else []
        scoped_indices = s_arr
    elif graph_result.sample_slices:
        sample_groups = [
            np.asarray(idx, dtype=np.int64)
            for idx in graph_result.sample_slices.values()
            if len(idx) > 0
        ]
        scoped_indices = (
            np.concatenate(sample_groups) if sample_groups else np.empty(0, dtype=np.int64)
        )
    else:
        scoped_indices = np.arange(n_cells, dtype=np.int64)
        sample_groups = [scoped_indices]

    if scoped_indices.size == 0:
        return ConcentricLayerResult(
            anchor_types=anchor_list,
            max_layers=n_layers,
            cell_layer=cell_layer,
            layer_summary_df=pd.DataFrame(columns=list(_LAYER_SUMMARY_COLUMNS)),
            hop_edges_by_layer=empty_hops,
        )

    sym_adj = (graph_result.adjacency + graph_result.adjacency.T).astype(bool)
    sym_adj.setdiag(False)
    sym_adj.eliminate_zeros()

    hop_u_parts: Dict[int, List[np.ndarray]] = {k: [] for k in range(1, n_layers + 1)}
    hop_v_parts: Dict[int, List[np.ndarray]] = {k: [] for k in range(1, n_layers + 1)}

    for s_idx in sample_groups:
        s_mask = np.zeros(n_cells, dtype=bool)
        s_mask[s_idx] = True
        is_anchor = s_mask & np.isin(clean_labels, anchor_list)
        if not np.any(is_anchor):
            continue

        cell_layer[is_anchor] = 0
        frontier = np.flatnonzero(is_anchor).astype(np.int64)
        for k in range(1, n_layers + 1):
            if frontier.size == 0 or sym_adj.nnz == 0:
                break
            r_local, c_global = sym_adj[frontier].nonzero()
            if r_local.size == 0:
                break
            u_cand = frontier[r_local]
            v_cand = c_global.astype(np.int64, copy=False)
            keep = s_mask[v_cand] & (cell_layer[v_cand] == -1)
            if not np.any(keep):
                break
            u_layer = u_cand[keep]
            v_layer = v_cand[keep]
            hop_u_parts[k].append(u_layer)
            hop_v_parts[k].append(v_layer)
            next_frontier = np.unique(v_layer)
            cell_layer[next_frontier] = k
            frontier = next_frontier

    hop_edges_by_layer: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for k in range(1, n_layers + 1):
        if hop_u_parts[k]:
            hop_edges_by_layer[k] = (
                np.concatenate(hop_u_parts[k]).astype(np.int64, copy=False),
                np.concatenate(hop_v_parts[k]).astype(np.int64, copy=False),
            )
        else:
            hop_edges_by_layer[k] = empty_hops[k]

    if not np.any(cell_layer == 0):
        return ConcentricLayerResult(
            anchor_types=anchor_list,
            max_layers=n_layers,
            cell_layer=cell_layer,
            layer_summary_df=pd.DataFrame(columns=list(_LAYER_SUMMARY_COLUMNS)),
            hop_edges_by_layer=hop_edges_by_layer,
        )

    valid_scoped = scoped_indices[clean_labels[scoped_indices] != ""]
    if valid_scoped.size == 0:
        return ConcentricLayerResult(
            anchor_types=anchor_list,
            max_layers=n_layers,
            cell_layer=cell_layer,
            layer_summary_df=pd.DataFrame(columns=list(_LAYER_SUMMARY_COLUMNS)),
            hop_edges_by_layer=hop_edges_by_layer,
        )

    unique_types, base_counts = np.unique(clean_labels[valid_scoped], return_counts=True)
    cell_types = sorted(unique_types.tolist())
    total_scoped = float(valid_scoped.size)
    baseline_props = {
        str(ct): float(cnt) / total_scoped
        for ct, cnt in zip(unique_types.tolist(), base_counts.tolist())
    }

    eps = 1e-4
    rows: List[Dict[str, Any]] = []
    for k in range(1, n_layers + 1):
        layer_labels = clean_labels[(cell_layer == k) & (clean_labels != "")]
        layer_total = int(layer_labels.size)
        if layer_total > 0:
            l_types, l_counts = np.unique(layer_labels, return_counts=True)
            layer_counts = dict(zip(l_types.tolist(), l_counts.tolist()))
        else:
            layer_counts = {}

        for ct in cell_types:
            cnt = int(layer_counts.get(ct, 0))
            base_p = float(baseline_props[ct])
            if layer_total > 0:
                prop = float(cnt) / float(layer_total)
                pct = prop * 100.0
                log2_e = float(np.log2((prop + eps) / (base_p + eps)))
            else:
                prop = 0.0
                pct = 0.0
                log2_e = 0.0
            rows.append(
                {
                    "layer": k,
                    "cell_type": ct,
                    "count": cnt,
                    "layer_total": layer_total,
                    "proportion": prop,
                    "percentage": pct,
                    "baseline_proportion": base_p,
                    "log2_enrichment": log2_e,
                }
            )

    layer_summary_df = pd.DataFrame(rows, columns=list(_LAYER_SUMMARY_COLUMNS))
    return ConcentricLayerResult(
        anchor_types=anchor_list,
        max_layers=n_layers,
        cell_layer=cell_layer,
        layer_summary_df=layer_summary_df,
        hop_edges_by_layer=hop_edges_by_layer,
    )


__all__ = [
    "ConcentricLayerResult",
    "SpatialGraphResult",
    "VALID_GRAPH_MODES",
    "VoronoiTessellationResult",
    "build_spatial_graph",
    "compute_clipped_voronoi_cells",
    "compute_concentric_neighbor_layers",
    "extract_graph_edge_segments_yx",
    "extract_pair_edges_yx",
    "normalize_graph_mode",
]
