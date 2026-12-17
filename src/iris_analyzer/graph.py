"""IRIS Analyzer spatial cell graph construction, Voronoi tessellation, and edge extraction.

- ``build_spatial_graph``: sample-isolated Voronoi-Delaunay (1/2/3-hop exact or cumulative), ``knn``, ``knn_radius``, and ``radius`` CSR graphs
- ``normalize_graph_mode``: canonicalize UI graph mode strings and implied hop counts
- ``extract_pair_edges_yx``: deduplicated ``(E, 2, 2)`` ``[[y0, x0], [y1, x1]]`` segments for canvas overlays
- ``compute_clipped_voronoi_cells``: sample-isolated, radius- and ROI-clipped Voronoi polygons with local cell density
- ``extract_graph_edge_segments_yx``: unique undirected graph edge segments ``(E, 2, 2)`` in ``(Y, X)`` px
- ``compute_concentric_neighbor_layers``: sample-scoped multi-source BFS concentric neighbor layers and enrichment
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import scipy.sparse as sp
import shapely
from scipy.ndimage import distance_transform_edt
from scipy.spatial import Delaunay, QhullError, cKDTree
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry

from iris_common.schema import (
    COL_SAMPLE,
    COL_X,
    COL_Y,
    X_COORD_ALIASES,
    Y_COORD_ALIASES,
    detect_coordinate_columns_and_unit,
    ensure_canonical_dataframe,
    find_sample_column,
    normalize_sample_id,
)

VALID_GRAPH_MODES: Tuple[str, ...] = ("delaunay", "knn", "knn_radius", "radius")
VORONOI_RASTER_THRESHOLD: int = 15_000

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


_MISSING_DONOR_TOKENS: frozenset[str] = frozenset({"", "nan", "none", "<na>", "nat"})
_UM_UNIT_TOKENS: frozenset[str] = frozenset(
    {"um", "\u00b5m", "micron", "microns", "micrometer", "micrometers"}
)
_PX_UNIT_TOKENS: frozenset[str] = frozenset({"px", "pixel", "pixels"})


def _is_missing_donor_scalar(val: Any) -> bool:
    """Return True when a donor/replicate scalar is None, NaN, or a blank/NA token."""
    if val is None:
        return True
    try:
        if pd.isna(val):
            return True
    except (TypeError, ValueError):
        pass
    return str(val).strip().lower() in _MISSING_DONOR_TOKENS


def _extract_valid_donor_value(series: pd.Series) -> Any:
    """Return the first non-missing stripped donor identifier in *series*, or ``np.nan``."""
    for raw in series.dropna().tolist():
        txt = str(raw).strip()
        if txt.lower() not in _MISSING_DONOR_TOKENS:
            return txt
    return np.nan


def _drop_missing_donors(df: pd.DataFrame, donor_col: Optional[str]) -> pd.DataFrame:
    """Drop rows whose *donor_col* is NaN, None, or blank (excluding control cores)."""
    if donor_col is None or donor_col not in df.columns or df.empty:
        return df
    s = df[donor_col]
    valid = s.notna() & (
        ~s.where(s.notna(), "").astype(str).str.strip().str.lower().isin(_MISSING_DONOR_TOKENS)
    )
    return df[valid]


def _is_anndata_obj(obj: Any) -> bool:
    """Return True if *obj* is an ``anndata.AnnData`` without importing Qt or torch."""
    if obj is None or isinstance(obj, pd.DataFrame):
        return False
    from iris_common.anndata_io import is_anndata

    return bool(is_anndata(obj))


def _extract_input_iris_attrs(raw_data: Any) -> Dict[str, Any]:
    """Extract calibration metadata dict from ``df.attrs`` or ``adata.uns['iris']``."""
    if isinstance(raw_data, pd.DataFrame):
        attrs = getattr(raw_data, "attrs", None)
        return dict(attrs) if isinstance(attrs, Mapping) else {}
    if _is_anndata_obj(raw_data):
        uns = getattr(raw_data, "uns", None)
        if isinstance(uns, Mapping) and isinstance(uns.get("iris"), Mapping):
            return dict(uns["iris"])
    return {}


def _detect_pre_coercion_coord_unit(raw_data: Any) -> Tuple[Optional[str], Optional[str], str]:
    """Detect X/Y columns and coordinate unit (``'px'`` or ``'um'``) before canonicalization."""
    pre_x: Optional[str] = None
    pre_y: Optional[str] = None
    coord_unit = "px"
    if isinstance(raw_data, pd.DataFrame):
        pre_x, pre_y, coord_unit = detect_coordinate_columns_and_unit(raw_data)
    elif _is_anndata_obj(raw_data) and hasattr(raw_data, "obs") and isinstance(
        raw_data.obs, pd.DataFrame
    ):
        pre_x, pre_y, coord_unit = detect_coordinate_columns_and_unit(raw_data.obs)

    attrs = _extract_input_iris_attrs(raw_data)
    if bool(attrs.get("coordinates_converted_from_um", False)):
        return pre_x, pre_y, "px"
    raw_u = str(attrs.get("coordinate_units", "") or "").strip().lower().replace("\u03bc", "\u00b5")
    if raw_u in _UM_UNIT_TOKENS:
        coord_unit = "um"
    elif raw_u in _PX_UNIT_TOKENS:
        coord_unit = "px"
    return pre_x, pre_y, coord_unit


def _is_canonical_xy_in_um(raw_data: Any, coerced_df: Optional[pd.DataFrame] = None) -> bool:
    """Return True when ``Pos_X``/``Pos_Y`` in *coerced_df* remain in micrometers (``um``)."""
    _, _, pre_unit = _detect_pre_coercion_coord_unit(raw_data)
    if pre_unit != "um":
        return False
    raw_attrs = _extract_input_iris_attrs(raw_data)
    if bool(raw_attrs.get("coordinates_converted_from_um", False)):
        return False
    coerced_attrs = (
        getattr(coerced_df, "attrs", None) if isinstance(coerced_df, pd.DataFrame) else None
    )
    if isinstance(coerced_attrs, Mapping) and bool(
        coerced_attrs.get("coordinates_converted_from_um", False)
    ):
        raw_mpp = raw_attrs.get("microns_per_pixel")
        if raw_mpp is None and bool(raw_attrs.get("scale_calibrated", False)):
            raw_mpp = raw_attrs.get("scale_factor")
        try:
            if raw_mpp is not None and float(raw_mpp) != 1.0:
                return False
        except (TypeError, ValueError):
            return False
    return True


def _coerce_analyzer_df(
    data: Any,
    *,
    require_coordinates: bool = False,
    default_sample: Optional[str] = None,
) -> pd.DataFrame:
    """Convert a DataFrame or AnnData input into a DataFrame without densifying sparse ``X``."""
    if data is None:
        return pd.DataFrame()
    if isinstance(data, pd.DataFrame):
        return data
    if not _is_anndata_obj(data):
        raise TypeError(
            f"Expected pandas.DataFrame or anndata.AnnData, got {type(data).__name__}."
        )

    from iris_common.anndata_io import anndata_to_dataframe

    obs_index = data.obs.index
    df = anndata_to_dataframe(data, include_markers=False)
    canon = ensure_canonical_dataframe(
        df,
        inplace=False,
        default_sample=default_sample,
        require_coordinates=require_coordinates,
    )
    if df.attrs:
        canon.attrs.update(df.attrs)
    if len(canon) == len(obs_index) and not canon.index.equals(obs_index):
        canon.index = obs_index
    return canon


def _sanitize_df_for_h5ad_safe(df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Normalize DataFrame columns so AnnData ``write_h5ad`` succeeds cleanly."""
    if df is None:
        return pd.DataFrame()
    clean = df.copy()
    clean.columns = pd.Index([str(c) for c in clean.columns], name=None)
    clean.index = pd.Index(clean.index.astype(str), name=None)
    for col in clean.columns:
        s = clean[col]
        if isinstance(s.dtype, pd.BooleanDtype) or pd.api.types.is_bool_dtype(s.dtype):
            clean[col] = s.fillna(False).astype(bool)
        elif isinstance(s.dtype, pd.CategoricalDtype):
            if "" not in s.cat.categories:
                s = s.cat.add_categories([""])
            clean[col] = s.fillna("").astype(str)
        elif pd.api.types.is_integer_dtype(s.dtype):
            if s.isna().any():
                if str(col) in ("Cellular_Neighborhood_ID", "CN_ID"):
                    clean[col] = s.fillna(-1).astype(np.int64)
                else:
                    clean[col] = pd.to_numeric(s, errors="coerce").astype(np.float64)
            else:
                clean[col] = s.astype(np.int64)
        elif pd.api.types.is_float_dtype(s.dtype):
            clean[col] = s.astype(np.float64)
        else:
            clean[col] = s.where(s.notna(), "").astype(str)
    return clean


def _sanitize_uns_value(val: Any) -> Any:
    """Convert arbitrary Python/pandas/NumPy objects into h5ad-serializable ``uns`` entries."""
    from pathlib import Path

    if isinstance(val, Path):
        return str(val)
    if isinstance(val, pd.DataFrame):
        return _sanitize_df_for_h5ad_safe(val)
    if isinstance(val, pd.Series):
        arr = val.to_numpy()
        if arr.dtype == object:
            return np.asarray(["" if pd.isna(x) else str(x) for x in arr], dtype=str)
        return arr
    if isinstance(val, dict):
        out_dict: Dict[str, Any] = {}
        for k, v in val.items():
            if v is None:
                continue
            cleaned = _sanitize_uns_value(v)
            if cleaned is not None:
                out_dict[str(k)] = cleaned
        return out_dict
    if isinstance(val, (list, tuple)):
        items = [_sanitize_uns_value(v) for v in val if v is not None]
        if not items:
            return np.empty(0, dtype=np.float64)
        if all(isinstance(x, str) for x in items):
            return items
        if all(isinstance(x, (bool, np.bool_)) for x in items):
            return np.asarray(items, dtype=bool)
        if all(isinstance(x, (int, float, np.integer, np.floating)) for x in items):
            return np.asarray(items, dtype=np.float64)
        return [str(x) for x in items]
    if isinstance(val, np.ndarray):
        if val.dtype == object:
            return np.asarray(["" if x is None else str(x) for x in val.ravel()], dtype=str).reshape(
                val.shape
            )
        return val
    if isinstance(val, np.bool_):
        return bool(val)
    if isinstance(val, np.integer):
        return int(val)
    if isinstance(val, np.floating):
        return float(val)
    return val


def _assign_obs_column_safe(adata: Any, col_name: str, values: Any) -> None:
    """Assign *values* into ``adata.obs[col_name]`` in an h5ad-safe dtype."""
    series = pd.Series(values, index=adata.obs.index)
    if isinstance(series.dtype, pd.CategoricalDtype):
        if "" not in series.cat.categories:
            series = series.cat.add_categories([""])
        adata.obs[col_name] = series.fillna("").astype(str)
    elif pd.api.types.is_bool_dtype(series.dtype) or isinstance(series.dtype, pd.BooleanDtype):
        adata.obs[col_name] = series.fillna(False).astype(bool)
    elif pd.api.types.is_integer_dtype(series.dtype):
        adata.obs[col_name] = (
            series.fillna(-1).astype(np.int64) if series.isna().any() else series.astype(np.int64)
        )
    elif pd.api.types.is_float_dtype(series.dtype):
        adata.obs[col_name] = series.astype(np.float64)
    else:
        adata.obs[col_name] = series.where(series.notna(), "").astype(str)


def _sync_or_build_anndata(
    df: pd.DataFrame,
    adata_template: Optional[Any] = None,
) -> Any:
    """Sync *df* into a copy of *adata_template* (preserving sparse X) or build a new AnnData."""
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    if adata_template is not None and _is_anndata_obj(adata_template):
        try:
            from iris_common.anndata_io import sync_dataframe_to_anndata

            return sync_dataframe_to_anndata(adata_template.copy(), df)
        except ImportError:
            pass
        out = adata_template.copy()
        if len(df) == out.n_obs:
            clean = _sanitize_df_for_h5ad_safe(df)
            for col in clean.columns:
                out.obs[col] = clean[col].to_numpy()
            if COL_X in df.columns and COL_Y in df.columns:
                xy = np.column_stack(
                    [
                        pd.to_numeric(df[COL_X], errors="coerce").to_numpy(dtype=np.float64),
                        pd.to_numeric(df[COL_Y], errors="coerce").to_numpy(dtype=np.float64),
                    ]
                )
                out.obsm["spatial"] = xy
        return out

    try:
        from iris_common.anndata_io import dataframe_to_anndata

        return dataframe_to_anndata(df)
    except ImportError:
        pass
    import anndata as ad

    clean = _sanitize_df_for_h5ad_safe(df)
    obsm: Dict[str, Any] = {}
    if COL_X in df.columns and COL_Y in df.columns:
        obsm["spatial"] = np.column_stack(
            [
                pd.to_numeric(df[COL_X], errors="coerce").to_numpy(dtype=np.float64),
                pd.to_numeric(df[COL_Y], errors="coerce").to_numpy(dtype=np.float64),
            ]
        )
    return ad.AnnData(
        X=np.empty((len(clean), 0), dtype=np.float32),
        obs=clean,
        obsm=obsm,
    )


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

    def write_to_anndata(self, adata: Any) -> Any:
        """Write graph connectivities, distances, and parameters into *adata* (Squidpy-compatible)."""
        if not _is_anndata_obj(adata):
            raise TypeError(f"Expected anndata.AnnData, got {type(adata).__name__}.")
        if int(adata.n_obs) != int(self.n_cells):
            raise ValueError(
                f"AnnData n_obs ({adata.n_obs}) does not match graph n_cells ({self.n_cells})."
            )

        conn = self.adjacency.astype(np.float64).tocsr()
        adata.obsp["spatial_connectivities"] = conn

        r, c = conn.nonzero()
        if (
            self.coords_yx is not None
            and len(self.coords_yx) == self.n_cells
            and r.size > 0
        ):
            scale = float(self.params.get("microns_per_pixel", 1.0) or 1.0)
            dy = (self.coords_yx[r, 0] - self.coords_yx[c, 0]) * scale
            dx = (self.coords_yx[r, 1] - self.coords_yx[c, 1]) * scale
            d_vals = np.nan_to_num(np.hypot(dx, dy), nan=0.0, posinf=0.0, neginf=0.0)
            dist_csr = sp.csr_matrix((d_vals, (r, c)), shape=conn.shape, dtype=np.float64)
        else:
            dist_csr = sp.csr_matrix(conn.shape, dtype=np.float64)
        adata.obsp["spatial_distances"] = dist_csr

        if self.coords_yx is not None and len(self.coords_yx) == self.n_cells:
            if "spatial" not in adata.obsm:
                adata.obsm["spatial"] = np.column_stack(
                    [self.coords_yx[:, 1], self.coords_yx[:, 0]]
                ).astype(np.float64)

        clean_params = _sanitize_uns_value(dict(self.params))
        adata.uns["iris_spatial_graph"] = {
            "mode": str(self.mode),
            "n_cells": int(self.n_cells),
            "mean_degree": float(self.mean_degree),
            "edge_count": int(self.edge_count),
            "params": clean_params,
        }
        adata.uns["spatial_neighbors"] = {
            "connectivities_key": "spatial_connectivities",
            "distances_key": "spatial_distances",
            "params": clean_params,
        }
        return adata


@dataclass
class VoronoiTessellationResult:
    """Per-cell clipped Voronoi tessellation polygons in ``(Y, X)`` px and local density."""

    polygons_yx: List[Optional[np.ndarray]]
    areas_px2: np.ndarray
    areas_unit: np.ndarray
    local_density: np.ndarray
    sample_slices: Dict[str, np.ndarray]
    unit_label: str
    geometries_yx: Optional[List[Optional[BaseGeometry]]] = None
    hole_polygons_yx: Optional[List[List[np.ndarray]]] = None
    polygon_parts_yx: Optional[List[List[Tuple[np.ndarray, List[np.ndarray]]]]] = None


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
    grouped = clean_series.groupby(clean_series, sort=False).indices
    return {
        str(s_name): np.asarray(idx_arr, dtype=np.int64)
        for s_name, idx_arr in grouped.items()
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
    upper_bound: Optional[float] = None
    if radius_um is not None:
        upper_bound = float(np.nextafter(float(radius_um), np.inf)) * (1.0 + 1e-12)
        query_kwargs["distance_upper_bound"] = upper_bound

    dists, indices = tree.query(coords_um, **query_kwargs)
    dists = np.atleast_2d(dists)
    indices = np.atleast_2d(indices)
    if dists.shape[0] != n:
        dists = dists.reshape(n, query_k)
        indices = indices.reshape(n, query_k)

    row_arange = np.arange(n, dtype=np.int64)[:, None]
    valid = (indices < n) & (indices != row_arange) & np.isfinite(dists)
    if upper_bound is not None:
        valid &= dists <= upper_bound

    # Keep at most k_eff non-self neighbors per row (handles coincident points).
    keep = valid & (np.cumsum(valid, axis=1) <= k_eff)
    if not np.any(keep):
        return sp.csr_matrix((n, n), dtype=bool)

    rows_nz, slot_cols = np.nonzero(keep)
    rows = rows_nz.astype(np.int64, copy=False)
    cols = indices[rows_nz, slot_cols].astype(np.int64, copy=False)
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
    df: Union[pd.DataFrame, Any],
    mode: str = "delaunay",
    hop: int = 1,
    exact_ring: bool = True,
    k: int = 10,
    radius_um: float = 50.0,
    max_edge_um: Optional[float] = None,
    microns_per_pixel: float = 1.0,
    sample_col: Optional[str] = None,
    symmetric: bool = True,
    *,
    method: Optional[str] = None,
    scale_factor: Optional[float] = None,
    pixel_size_um: Optional[float] = None,
    calibrated: Optional[bool] = None,
    max_edge_px: Optional[float] = None,
) -> SpatialGraphResult:
    """Build a strictly per-sample block-diagonal spatial cell graph from a DataFrame or AnnData.

    Args:
        mode: ``"delaunay"``, ``"knn"``, ``"knn_radius"``, or ``"radius"`` (or UI aliases).
        radius_um: Distance cutoff in micrometers (``um``).
        max_edge_um: Optional max 1-hop Delaunay chord length in micrometers (``um``).
            When ``None`` for ``delaunay``, calibrated inputs default to ``75.0`` um
            and uncalibrated inputs default to ``150.0`` px; ``<= 0`` or ``inf`` disables pruning.
        microns_per_pixel: Coordinate scale factor (``um/px``).
    """
    if method is not None:
        mode = method
    if scale_factor is not None:
        microns_per_pixel = float(scale_factor)
    elif pixel_size_um is not None:
        microns_per_pixel = float(pixel_size_um)

    scale = float(microns_per_pixel)
    if calibrated is False:
        is_calibrated = False
        if not np.isfinite(scale) or scale <= 0.0:
            scale = 1.0
    else:
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError(
                f"microns_per_pixel must be positive and finite, got {microns_per_pixel!r}."
            )
        is_calibrated = True

    norm_mode, eff_hop = normalize_graph_mode(mode, hop=hop)
    if eff_hop < 1:
        raise ValueError(f"hop must be >= 1, got {eff_hop!r}.")

    # Detect original coordinate units BEFORE _coerce_analyzer_df adds canonical Pos_X/Pos_Y.
    pre_x_det, pre_y_det, coord_unit = _detect_pre_coercion_coord_unit(df)

    eff_max_edge_um: Optional[float]
    if max_edge_um is not None:
        raw_limit = float(max_edge_um)
        eff_max_edge_um = None if (not np.isfinite(raw_limit) or raw_limit <= 0.0) else raw_limit
    elif norm_mode == "delaunay":
        if max_edge_px is not None:
            px_limit = float(max_edge_px)
            if not np.isfinite(px_limit) or px_limit <= 0.0:
                eff_max_edge_um = None
            else:
                eff_max_edge_um = px_limit if (coord_unit == "um" or not is_calibrated) else px_limit * scale
        elif is_calibrated:
            eff_max_edge_um = 75.0
        else:
            eff_max_edge_um = 150.0
    else:
        eff_max_edge_um = None

    work_df = _coerce_analyzer_df(df)
    n_cells = len(work_df)
    if sample_col is not None:
        if sample_col not in work_df.columns:
            raise KeyError(f"Sample column {sample_col!r} not found in DataFrame.")
        resolved_sample_col: Optional[str] = sample_col
    else:
        resolved_sample_col = find_sample_column(work_df)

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
                "max_edge_um": float(eff_max_edge_um) if eff_max_edge_um is not None else None,
                "microns_per_pixel": scale,
                "calibrated": is_calibrated,
                "coordinate_unit": coord_unit,
                "sample_col": resolved_sample_col,
                "symmetric": bool(symmetric or norm_mode in ("delaunay", "radius")),
            },
            mean_degree=0.0,
            edge_count=0,
            sample_slices={},
            edge_lengths_um=np.empty(0, dtype=np.float64),
            coords_yx=np.empty((0, 2), dtype=np.float64),
        )

    if pre_x_det is not None and pre_y_det is not None and pre_x_det in work_df.columns and pre_y_det in work_df.columns:
        x_raw = pd.to_numeric(work_df[pre_x_det], errors="coerce").to_numpy(dtype=np.float64)
        y_raw = pd.to_numeric(work_df[pre_y_det], errors="coerce").to_numpy(dtype=np.float64)
    else:
        x_raw, y_raw = _extract_xy_pixels(work_df)
        if not _is_canonical_xy_in_um(df, work_df):
            det_x, det_y, det_unit = detect_coordinate_columns_and_unit(work_df)
            if det_x is not None and det_y is not None:
                coord_unit = det_unit

    if (
        coord_unit == "px"
        and scale == 1.0
        and scale_factor is None
        and pixel_size_um is None
        and calibrated is not False
    ):
        # Default scale on calibrated px data (e.g. AnnData um coords converted to px): use stored um/px.
        meta = _extract_input_iris_attrs(df)
        meta.update(work_df.attrs if isinstance(work_df.attrs, Mapping) else {})
        meta_mpp = meta.get("microns_per_pixel") or meta.get("scale_factor")
        try:
            meta_mpp = float(meta_mpp) if meta_mpp is not None else None
        except (TypeError, ValueError):
            meta_mpp = None
        if bool(meta.get("scale_calibrated", False)) and meta_mpp is not None and np.isfinite(meta_mpp) and meta_mpp > 0.0:
            scale = meta_mpp
            if max_edge_um is None and max_edge_px is not None and eff_max_edge_um is not None:
                eff_max_edge_um = float(max_edge_px) * scale

    if coord_unit == "um":
        # Already in micrometers: guard against double-scaling by microns_per_pixel.
        coords_um_all = np.column_stack([x_raw, y_raw])
        yx_scale = scale if (is_calibrated and scale > 0.0) else 1.0
        coords_yx_all = np.column_stack([y_raw / yx_scale, x_raw / yx_scale]).astype(
            np.float64, copy=False
        )
    else:
        eff_scale = scale if is_calibrated else 1.0
        coords_um_all = np.column_stack([x_raw * eff_scale, y_raw * eff_scale])
        coords_yx_all = np.column_stack([y_raw, x_raw]).astype(np.float64, copy=False)

    sample_slices = _partition_sample_slices(
        work_df,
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
            max_edge_um=eff_max_edge_um,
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

    n_valid_vertices = int(np.sum(np.isfinite(coords_um_all).all(axis=1)))
    mean_degree = float(adjacency.nnz) / float(max(1, n_valid_vertices)) if n_valid_vertices > 0 else 0.0

    params = {
        "mode": norm_mode,
        "hop": eff_hop,
        "exact_ring": bool(exact_ring),
        "k": int(k),
        "radius_um": float(radius_um),
        "max_edge_um": float(eff_max_edge_um) if eff_max_edge_um is not None else None,
        "microns_per_pixel": scale,
        "calibrated": is_calibrated,
        "coordinate_unit": coord_unit,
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
    df: Union[pd.DataFrame, Any],
    adjacency: sp.spmatrix,
    source_mask: np.ndarray | pd.Series | Sequence[bool] | Iterable[bool],
    target_mask: np.ndarray | pd.Series | Sequence[bool] | Iterable[bool],
    max_edges: Optional[int] = 5000,
    directed: Optional[bool] = None,
) -> np.ndarray:
    """Extract deduplicated ``(E, 2, 2)`` line segments ``[[y_src, x_src], [y_tgt, x_tgt]]`` in px."""
    work_df = _coerce_analyzer_df(df)
    n_cells = len(work_df)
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

    x_px, y_px = _extract_xy_pixels(work_df)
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

    # Preserve ordered (u, v) edges for directed/asymmetric graphs; deduplicate {u, v} when symmetric.
    if directed is None:
        adj_bool = adjacency.astype(bool)
        is_directed = bool((adj_bool != adj_bool.T).nnz != 0)
    else:
        is_directed = bool(directed)

    if is_directed:
        pair_keys = np.column_stack([u, v])
    else:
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
    return normalize_sample_id(value)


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


def _swap_geom_axes(geom: BaseGeometry) -> BaseGeometry:
    """Swap 2D Shapely coordinates ``(a, b) -> (b, a)`` while preserving interior holes."""
    return shapely.transform(geom, lambda coords: np.column_stack([coords[:, 1], coords[:, 0]]))


def _extract_polygons_xy_list(
    raw_polys: Optional[Sequence[Any]],
) -> List[BaseGeometry]:
    """Convert ``(K, 2)`` ``(Y, X)`` arrays or Shapely geometries into ``(X, Y)`` polygons."""
    out: List[BaseGeometry] = []
    if raw_polys is None:
        return out
    for poly_yx in raw_polys:
        if poly_yx is None:
            continue
        if isinstance(poly_yx, BaseGeometry):
            geom = _swap_geom_axes(poly_yx)
            if not geom.is_valid:
                geom = geom.buffer(0)
            out.extend(_extract_polygon_parts(geom))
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
            out.append(geom)
    return out


def _unpack_clip_and_exclusion_polys(
    clip_polygons_yx: Any,
    exclusion_polygons_yx: Optional[Sequence[np.ndarray]],
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Extract inclusion and exclusion ``(Y, X)`` polygon lists from arrays or ROISpec entries."""
    incl: List[np.ndarray] = []
    excl: List[np.ndarray] = []
    if clip_polygons_yx is not None:
        if hasattr(clip_polygons_yx, "inclusion_polygons"):
            incl.extend(getattr(clip_polygons_yx, "inclusion_polygons", []) or ())
            excl.extend(getattr(clip_polygons_yx, "exclusion_polygons", []) or ())
        elif isinstance(clip_polygons_yx, dict):
            incl.extend(clip_polygons_yx.get("inclusion_polygons", []) or ())
            excl.extend(clip_polygons_yx.get("exclusion_polygons", []) or ())
        else:
            for item in clip_polygons_yx:
                if item is None:
                    continue
                if hasattr(item, "inclusion_polygons"):
                    incl.extend(getattr(item, "inclusion_polygons", []) or ())
                    excl.extend(getattr(item, "exclusion_polygons", []) or ())
                else:
                    incl.append(item)
    if exclusion_polygons_yx is not None:
        for item in exclusion_polygons_yx:
            if item is not None:
                excl.append(item)
    return incl, excl


def _build_sample_clip_geometry_xy(
    pts_xy: np.ndarray,
    clip_polygons_yx: Optional[Any],
    image_shape_hw: Optional[Tuple[int, int]],
    pad_px: float,
    exclusion_polygons_yx: Optional[Sequence[np.ndarray]] = None,
) -> Optional[BaseGeometry]:
    """Construct valid Shapely ``(X, Y)`` clipping geometry for one sample, subtracting exclusions."""
    incl_raw, excl_raw = _unpack_clip_and_exclusion_polys(clip_polygons_yx, exclusion_polygons_yx)
    valid_polys = _extract_polygons_xy_list(incl_raw)

    clip: Optional[BaseGeometry] = None
    if valid_polys:
        unioned = shapely.unary_union(valid_polys)
        if not unioned.is_valid:
            unioned = unioned.buffer(0)
        if not unioned.is_empty and unioned.area > 0.0:
            clip = unioned

    if clip is None:
        hull = shapely.convex_hull(shapely.multipoints(pts_xy))
        clip = hull.buffer(float(pad_px), quad_segs=12)
        if image_shape_hw is not None and len(image_shape_hw) >= 2:
            h = float(image_shape_hw[0])
            w = float(image_shape_hw[1])
            if np.isfinite(h) and np.isfinite(w) and h > 0.0 and w > 0.0:
                clip = clip.intersection(shapely.box(0.0, 0.0, w, h))

    excl_polys = _extract_polygons_xy_list(excl_raw)
    if excl_polys and clip is not None and not clip.is_empty:
        excl_union = shapely.unary_union(excl_polys)
        if not excl_union.is_valid:
            excl_union = excl_union.buffer(0)
        if not excl_union.is_empty and excl_union.area > 0.0:
            clip = clip.difference(excl_union)

    if clip is None:
        return None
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


def _ring_xy_to_yx_array(ring: Any) -> Optional[np.ndarray]:
    """Convert a Shapely LinearRing in ``(X, Y)`` into open ``(V, 2)`` ``(Y, X)`` coords."""
    coords_xy = np.asarray(ring.coords, dtype=np.float64)[:, :2]
    if len(coords_xy) > 3 and np.allclose(coords_xy[0], coords_xy[-1]):
        coords_xy = coords_xy[:-1]
    if len(coords_xy) < 3 or not np.all(np.isfinite(coords_xy)):
        return None
    return coords_xy[:, [1, 0]].copy()


def _polygon_xy_to_yx_array(poly: Polygon) -> Optional[np.ndarray]:
    """Convert a Shapely Polygon exterior ring into open ``(V, 2)`` ``(Y, X)`` coordinates."""
    return _ring_xy_to_yx_array(poly.exterior)


def _extract_cell_rings_yx(
    parts: List[Polygon],
) -> Tuple[List[np.ndarray], List[Tuple[np.ndarray, List[np.ndarray]]]]:
    """Extract all ``(Y, X)`` hole rings and ``(exterior, holes)`` parts from polygons."""
    all_holes: List[np.ndarray] = []
    ring_parts: List[Tuple[np.ndarray, List[np.ndarray]]] = []
    for part in parts:
        ext_yx = _ring_xy_to_yx_array(part.exterior)
        if ext_yx is None:
            continue
        part_holes: List[np.ndarray] = []
        for interior in part.interiors:
            hole_yx = _ring_xy_to_yx_array(interior)
            if hole_yx is not None:
                part_holes.append(hole_yx)
                all_holes.append(hole_yx)
        ring_parts.append((ext_yx, part_holes))
    return all_holes, ring_parts


def _compute_sample_voronoi_geoms_xy(
    orig_xy: np.ndarray,
    clip_geom: BaseGeometry,
    r_px: Optional[float],
    pad_px: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute clipped ``(X, Y)`` Voronoi geometries for one sample's coordinates."""
    m = len(orig_xy)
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

    return cell_geoms, orig_pts, jitter_pts


def _clean_cell_geom_xy(geom_k: Optional[BaseGeometry]) -> Tuple[Optional[BaseGeometry], List[Polygon], float]:
    """Repair *geom_k* if needed and extract positive-area Polygon parts and net area."""
    if geom_k is None or geom_k.is_empty:
        return None, [], 0.0
    if not geom_k.is_valid:
        geom_k = geom_k.buffer(0)
        if geom_k is None or geom_k.is_empty:
            return None, [], 0.0
    parts = _extract_polygon_parts(geom_k)
    if not parts:
        return None, [], 0.0
    clean_geom: BaseGeometry = parts[0] if len(parts) == 1 else shapely.multipolygons(parts)
    area_px = float(sum(p.area for p in parts))
    return clean_geom, parts, area_px


def build_bounded_voronoi_polygons(
    coords_yx: np.ndarray,
    max_radius_px: Optional[float] = 50.0,
    *,
    clip_polygons_yx: Optional[Any] = None,
    exclusion_polygons_yx: Optional[Sequence[Any]] = None,
    image_shape_hw: Optional[Tuple[int, int]] = None,
    pixel_size_um: float = 1.0,
    calibrated: bool = False,
) -> Tuple[List[Optional[BaseGeometry]], np.ndarray, np.ndarray]:
    """Build exact vector Shapely Voronoi polygons in ``(Y, X)`` preserving interior holes.

    Returns ``(geometries_yx, areas_px2, areas_um2)`` with interior exclusion holes
    subtracted from area and preserved on each returned Shapely geometry.
    """
    coords_arr = np.asarray(coords_yx, dtype=np.float64)
    if coords_arr.size == 0:
        empty_f = np.empty(0, dtype=np.float64)
        return [], empty_f, empty_f.copy()
    if coords_arr.ndim != 2 or coords_arr.shape[1] < 2:
        raise ValueError(f"Expected (N, 2) coords_yx array, got shape {coords_arr.shape}.")

    n_cells = len(coords_arr)
    geometries_yx: List[Optional[BaseGeometry]] = [None] * n_cells
    areas_px2 = np.full(n_cells, np.nan, dtype=np.float64)
    areas_um2 = np.full(n_cells, np.nan, dtype=np.float64)

    finite_mask = np.isfinite(coords_arr[:, 0]) & np.isfinite(coords_arr[:, 1])
    if not np.any(finite_mask):
        return geometries_yx, areas_px2, areas_um2

    valid_idx = np.flatnonzero(finite_mask)
    orig_xy = coords_arr[valid_idx][:, [1, 0]].astype(np.float64, copy=False)
    r_px = (
        float(max_radius_px)
        if (max_radius_px is not None and np.isfinite(max_radius_px) and float(max_radius_px) > 0.0)
        else None
    )
    pad_px = _estimate_sample_pad_px(orig_xy, r_px)
    clip_geom = _build_sample_clip_geometry_xy(
        orig_xy,
        clip_polygons_yx,
        image_shape_hw,
        pad_px,
        exclusion_polygons_yx=exclusion_polygons_yx,
    )
    if clip_geom is None:
        return geometries_yx, areas_px2, areas_um2

    cell_geoms, _, _ = _compute_sample_voronoi_geoms_xy(orig_xy, clip_geom, r_px, pad_px)
    scale_um = float(pixel_size_um) if (calibrated and np.isfinite(pixel_size_um) and float(pixel_size_um) > 0.0) else 1.0
    um2_factor = scale_um ** 2

    for k, g_idx in enumerate(valid_idx):
        clean_xy, _, area_px = _clean_cell_geom_xy(cell_geoms[k])
        if clean_xy is None or area_px <= 0.0:
            continue
        geom_yx = _swap_geom_axes(clean_xy)
        geometries_yx[int(g_idx)] = geom_yx
        areas_px2[int(g_idx)] = area_px
        areas_um2[int(g_idx)] = area_px * um2_factor

    return geometries_yx, areas_px2, areas_um2


def _downsample_bool_mask(
    mask: np.ndarray,
    full_hw: Tuple[int, int],
    grid_hw: Tuple[int, int],
    sample_y: Optional[np.ndarray],
    sample_x: Optional[np.ndarray],
    name: str,
) -> np.ndarray:
    """Validate and optionally downsample a 2D boolean mask onto ``grid_hw``."""
    arr = np.asarray(mask)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D {name}, got shape {arr.shape}.")
    if arr.shape == grid_hw:
        return arr > 0
    if arr.shape == full_hw:
        if sample_y is None or sample_x is None:
            return arr > 0
        return arr[np.ix_(sample_y, sample_x)] > 0
    raise ValueError(
        f"{name} shape {arr.shape} does not match full shape {full_hw} or grid shape {grid_hw}."
    )


def build_bounded_voronoi_raster(
    coords_yx: np.ndarray,
    seed_ids: Optional[np.ndarray],
    shape_hw: Tuple[int, int],
    max_radius_px: Optional[float] = 50.0,
    roi_mask: Optional[np.ndarray] = None,
    exclusion_mask: Optional[np.ndarray] = None,
    max_grid_dim: int = 2048,
) -> Tuple[np.ndarray, Tuple[float, float], Tuple[float, float]]:
    """Rasterize bounded Voronoi territories via fast EDT on an adaptive grid.

    Returns ``(label_raster, scale_yx, translate_yx)`` aligned to full-res ``shape_hw``.
    """
    h = int(shape_hw[0])
    w = int(shape_hw[1])
    if h <= 0 or w <= 0:
        raise ValueError(f"shape_hw dimensions must be positive, got {shape_hw}.")

    grid_cap = int(max_grid_dim)
    max_dim = max(h, w)
    if grid_cap > 0 and max_dim > grid_cap:
        ds = float(max_dim) / float(grid_cap)
        gh = max(1, min(grid_cap, int(round(h / ds))))
        gw = max(1, min(grid_cap, int(round(w / ds))))
        sy = float(h) / float(gh)
        sx = float(w) / float(gw)
        ty = 0.5 * (sy - 1.0)
        tx = 0.5 * (sx - 1.0)
        sample_y = np.clip(np.round(ty + np.arange(gh, dtype=np.float64) * sy).astype(np.int64), 0, h - 1)
        sample_x = np.clip(np.round(tx + np.arange(gw, dtype=np.float64) * sx).astype(np.int64), 0, w - 1)
    else:
        gh, gw = h, w
        sy, sx = 1.0, 1.0
        ty, tx = 0.0, 0.0
        sample_y = None
        sample_x = None

    scale_yx = (float(sy), float(sx))
    translate_yx = (float(ty), float(tx))

    coords_arr = np.asarray(coords_yx, dtype=np.float64)
    if coords_arr.size == 0:
        return np.zeros((gh, gw), dtype=np.int32), scale_yx, translate_yx
    if coords_arr.ndim != 2 or coords_arr.shape[1] < 2:
        raise ValueError(f"Expected (N, 2) coords_yx array, got shape {coords_arr.shape}.")

    n_pts = len(coords_arr)
    if seed_ids is None:
        ids_arr = np.arange(1, n_pts + 1, dtype=np.int64)
    else:
        ids_arr = np.asarray(seed_ids, dtype=np.int64).ravel()
        if ids_arr.size != n_pts:
            raise ValueError(
                f"seed_ids length ({ids_arr.size}) must match coords_yx length ({n_pts})."
            )

    max_id = int(np.max(ids_arr)) if ids_arr.size > 0 else 0
    out_dtype = np.int32 if max_id <= 2_147_483_647 else np.int64

    r_limit: Optional[float] = None
    if max_radius_px is not None:
        r_val = float(max_radius_px)
        if np.isfinite(r_val):
            if r_val < 0.0:
                return np.zeros((gh, gw), dtype=out_dtype), scale_yx, translate_yx
            r_limit = r_val

    y_v = coords_arr[:, 0]
    x_v = coords_arr[:, 1]
    valid = (
        np.isfinite(y_v)
        & np.isfinite(x_v)
        & (y_v >= -0.5)
        & (y_v <= float(h))
        & (x_v >= -0.5)
        & (x_v <= float(w))
        & (ids_arr > 0)
    )
    if not np.any(valid):
        return np.zeros((gh, gw), dtype=out_dtype), scale_yx, translate_yx

    roi_grid: Optional[np.ndarray] = None
    if roi_mask is not None:
        roi_grid = _downsample_bool_mask(roi_mask, (h, w), (gh, gw), sample_y, sample_x, "roi_mask")
        if not np.any(roi_grid):
            return np.zeros((gh, gw), dtype=out_dtype), scale_yx, translate_yx

    excl_grid: Optional[np.ndarray] = None
    if exclusion_mask is not None:
        excl_grid = _downsample_bool_mask(
            exclusion_mask, (h, w), (gh, gw), sample_y, sample_x, "exclusion_mask"
        )

    valid_yx = np.column_stack([y_v[valid], x_v[valid]]).astype(np.float64, copy=False)
    valid_ids = ids_arr[valid].astype(out_dtype, copy=False)
    n_valid_seeds = int(len(valid_ids))

    active_mask = np.ones((gh, gw), dtype=bool)
    if roi_grid is not None:
        active_mask &= roi_grid
    if excl_grid is not None:
        active_mask &= ~excl_grid

    raster = np.zeros((gh, gw), dtype=out_dtype)
    if not np.any(active_mask):
        return raster, scale_yx, translate_yx

    active_rows = np.flatnonzero(np.any(active_mask, axis=1))
    active_cols = np.flatnonzero(np.any(active_mask, axis=0))
    r0, r1 = int(active_rows[0]), int(active_rows[-1]) + 1
    c0, c1 = int(active_cols[0]), int(active_cols[-1]) + 1
    if r_limit is not None:
        pad = int(math.ceil(r_limit / min(sy, sx))) + 2
        y0, y1 = max(0, r0 - pad), min(gh, r1 + pad)
        x0, x1 = max(0, c0 - pad), min(gw, c1 + pad)
    else:
        y0, y1, x0, x1 = 0, gh, 0, gw

    gy = np.clip(np.round((valid_yx[:, 0] - ty) / sy).astype(np.int64), 0, gh - 1)
    gx = np.clip(np.round((valid_yx[:, 1] - tx) / sx).astype(np.int64), 0, gw - 1)
    counts = np.bincount(gy * gw + gx, minlength=gh * gw)
    collided_grid = (counts > 1).reshape(gh, gw)

    seed_idx_grid = np.zeros((gh, gw), dtype=np.int64)
    seed_idx_grid[gy, gx] = np.arange(1, n_valid_seeds + 1, dtype=np.int64)

    seed_idx_crop = seed_idx_grid[y0:y1, x0:x1]
    if not np.any(seed_idx_crop):
        return raster, scale_yx, translate_yx

    collided_crop = collided_grid[y0:y1, x0:x1]
    active_crop = active_mask[y0:y1, x0:x1]

    if r_limit is not None:
        dists, (nr, nc) = distance_transform_edt(
            seed_idx_crop == 0,
            sampling=(sy, sx),
            return_distances=True,
            return_indices=True,
        )
    else:
        dists = None
        nr, nc = distance_transform_edt(
            seed_idx_crop == 0,
            sampling=(sy, sx),
            return_distances=False,
            return_indices=True,
        )

    nearest_seed_1based = seed_idx_crop[nr, nc]
    valid_assign = active_crop & (nearest_seed_1based > 0)
    if dists is not None:
        valid_assign &= dists <= r_limit

    out_crop = raster[y0:y1, x0:x1]
    if np.any(valid_assign):
        out_crop[valid_assign] = valid_ids[nearest_seed_1based[valid_assign] - 1]

    # Refine only active pixels mapped to collided grid cells (>=2 seeds rounded to one pixel).
    if np.any(collided_crop):
        refine_mask = active_crop & collided_crop[nr, nc]
        if dists is not None:
            sub_pad = (0.5 * math.hypot(sy, sx) + max(sy, sx)) if r_limit > 0.0 else 0.0
            refine_mask &= dists <= (r_limit + sub_pad)
        ref_r, ref_c = np.nonzero(refine_mask)
        if ref_r.size > 0:
            row_y = ty + np.arange(y0, y1, dtype=np.float64) * sy
            col_x = tx + np.arange(x0, x1, dtype=np.float64) * sx
            tree = cKDTree(valid_yx)
            bound = (
                float(r_limit) * (1.0 + 1e-12) + 1e-12
                if r_limit is not None
                else np.inf
            )
            chunk_size = 500_000
            n_query = int(ref_r.size)
            for start in range(0, n_query, chunk_size):
                stop = min(start + chunk_size, n_query)
                rr = ref_r[start:stop]
                cc = ref_c[start:stop]
                q_yx = np.column_stack([row_y[rr], col_x[cc]])
                d_ck, nn_idx = tree.query(q_yx, k=1, distance_upper_bound=bound)
                out_crop[rr, cc] = 0
                in_range = (nn_idx < n_valid_seeds) & (
                    (d_ck <= r_limit) if r_limit is not None else np.isfinite(d_ck)
                )
                if np.any(in_range):
                    out_crop[rr[in_range], cc[in_range]] = valid_ids[nn_idx[in_range]]

    return raster, scale_yx, translate_yx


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
    df: Union[pd.DataFrame, Any],
    *,
    sample_col: str = COL_SAMPLE,
    x_col: str = COL_X,
    y_col: str = COL_Y,
    pixel_size_um: float = 1.0,
    calibrated: bool = True,
    max_cell_radius_um: Optional[float] = 50.0,
    clip_polygons_yx_by_sample: Optional[Dict[str, Any]] = None,
    image_shapes_by_sample: Optional[Dict[str, Tuple[int, int]]] = None,
    exclusion_polygons_yx_by_sample: Optional[Dict[str, Sequence[np.ndarray]]] = None,
    rois: Optional[Sequence[Any]] = None,
) -> VoronoiTessellationResult:
    """Compute sample-isolated, boundary- and radius-clipped Voronoi cell polygons.

    - Partitions rows by sample so Voronoi cells never cross sample boundaries
    - Subtracts optional ``ROISpec.exclusion_polygons`` / exclusion holes before cell clipping
    - Computes exact ``areas_px2`` across full ``Polygon``/``MultiPolygon`` geometries prior to
      extracting display shell vertices
    - Jitters coincident coordinates deterministically and handles ``N < 3`` gracefully
    - Returns ``(V_i, 2)`` float64 rings in ``(Y, X)`` order plus calibrated local cell density
    """
    _, _, pre_coord_unit = _detect_pre_coercion_coord_unit(df)
    work_df = _coerce_analyzer_df(df)
    coords_in_um = pre_coord_unit == "um" and _is_canonical_xy_in_um(df, work_df)
    if not coords_in_um and isinstance(work_df, pd.DataFrame) and not work_df.empty:
        if x_col != COL_X or y_col != COL_Y:
            if x_col in work_df.columns and y_col in work_df.columns:
                _, _, sub_u = detect_coordinate_columns_and_unit(work_df[[x_col, y_col]])
                coords_in_um = sub_u == "um"

    raw_mpp = (
        float(pixel_size_um)
        if (np.isfinite(pixel_size_um) and float(pixel_size_um) > 0.0)
        else 1.0
    )
    is_calibrated = bool(
        calibrated and (coords_in_um or (np.isfinite(pixel_size_um) and float(pixel_size_um) > 0.0))
    )
    eff_mpp = 1.0 if coords_in_um else (raw_mpp if is_calibrated else 1.0)
    unit_label = "cells/mm\u00b2" if is_calibrated else "cells/px\u00b2"
    unit_factor = ((eff_mpp ** 2) / 1_000_000.0) if is_calibrated else 1.0

    r_px: Optional[float] = None
    if (
        max_cell_radius_um is not None
        and np.isfinite(max_cell_radius_um)
        and float(max_cell_radius_um) > 0.0
    ):
        r_px = (
            float(max_cell_radius_um) / eff_mpp
            if is_calibrated
            else float(max_cell_radius_um)
        )

    n_cells = len(work_df)
    if n_cells == 0:
        return VoronoiTessellationResult(
            polygons_yx=[],
            areas_px2=np.empty(0, dtype=np.float64),
            areas_unit=np.empty(0, dtype=np.float64),
            local_density=np.empty(0, dtype=np.float64),
            sample_slices={},
            unit_label=unit_label,
            geometries_yx=[],
            hole_polygons_yx=[],
            polygon_parts_yx=[],
        )

    x_px, y_px = _resolve_df_xy_pixels(work_df, x_col, y_col)
    if sample_col in work_df.columns:
        resolved_sample_col: Optional[str] = sample_col
    elif sample_col == COL_SAMPLE:
        resolved_sample_col = find_sample_column(work_df)
    else:
        resolved_sample_col = None

    sample_slices = _partition_sample_slices(
        work_df,
        resolved_sample_col,
        fallback_key="Sample_0",
    )

    polygons_yx: List[Optional[np.ndarray]] = [None] * n_cells
    geometries_yx: List[Optional[BaseGeometry]] = [None] * n_cells
    hole_polygons_yx: List[List[np.ndarray]] = [[] for _ in range(n_cells)]
    polygon_parts_yx: List[List[Tuple[np.ndarray, List[np.ndarray]]]] = [[] for _ in range(n_cells)]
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
        excl_polys = _lookup_sample_entry(exclusion_polygons_yx_by_sample, s_name)
        if rois:
            norm_s = _normalize_sample_key(s_name)
            roi_incl: List[np.ndarray] = []
            roi_excl: List[np.ndarray] = []
            for roi in rois:
                if roi is None:
                    continue
                r_samp = getattr(roi, "sample", None)
                if r_samp is None or not str(r_samp).strip():
                    if len(sample_slices) != 1:
                        continue
                elif str(r_samp) != s_name and _normalize_sample_key(r_samp) != norm_s:
                    continue
                roi_u = (
                    str(getattr(roi, "coordinate_unit", "px") or "px")
                    .strip()
                    .lower()
                    .replace("\u03bc", "u")
                    .replace("\u00b5", "u")
                )
                roi_in_um = roi_u == "um"
                roi_mpp_attr = getattr(roi, "microns_per_pixel", None)
                if coords_in_um and not roi_in_um:
                    conv = float(roi_mpp_attr) if roi_mpp_attr is not None else raw_mpp
                elif (not coords_in_um) and roi_in_um:
                    conv = 1.0 / raw_mpp if raw_mpp > 0.0 else 1.0
                else:
                    conv = 1.0
                for p_inc in getattr(roi, "inclusion_polygons", []) or ():
                    roi_incl.append(
                        np.asarray(p_inc, dtype=np.float64) * conv if conv != 1.0 else p_inc
                    )
                for p_exc in getattr(roi, "exclusion_polygons", []) or ():
                    roi_excl.append(
                        np.asarray(p_exc, dtype=np.float64) * conv if conv != 1.0 else p_exc
                    )
            if roi_incl:
                base_incl, base_excl = _unpack_clip_and_exclusion_polys(clip_polys, excl_polys)
                clip_polys = list(base_incl) + roi_incl
                excl_polys = list(base_excl) + roi_excl
            elif roi_excl:
                _, base_excl = _unpack_clip_and_exclusion_polys(clip_polys, excl_polys)
                excl_polys = list(base_excl) + roi_excl

        img_shape = _lookup_sample_entry(image_shapes_by_sample, s_name)
        clip_geom = _build_sample_clip_geometry_xy(
            orig_xy,
            clip_polys,
            img_shape,
            pad_px,
            exclusion_polygons_yx=excl_polys,
        )
        if clip_geom is None:
            continue

        cell_geoms, orig_pts, jitter_pts = _compute_sample_voronoi_geoms_xy(
            orig_xy, clip_geom, r_px, pad_px
        )

        for k in range(m):
            clean_xy, parts, area_px = _clean_cell_geom_xy(cell_geoms[k])
            if clean_xy is None or not parts:
                continue
            poly = _select_cell_polygon_xy(clean_xy, orig_pts[k], jitter_pts[k])
            if poly is None:
                continue
            poly_yx = _polygon_xy_to_yx_array(poly)
            if poly_yx is None:
                continue
            area_u = area_px * unit_factor
            if area_px > 0.0 and area_u > 0.0 and np.isfinite(area_u):
                g_idx = int(valid_global[k])
                holes_yx, ring_parts = _extract_cell_rings_yx(parts)
                polygons_yx[g_idx] = poly_yx
                geometries_yx[g_idx] = _swap_geom_axes(clean_xy)
                hole_polygons_yx[g_idx] = holes_yx
                polygon_parts_yx[g_idx] = ring_parts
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
        geometries_yx=geometries_yx,
        hole_polygons_yx=hole_polygons_yx,
        polygon_parts_yx=polygon_parts_yx,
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
    anchored_sample_indices: List[np.ndarray] = []

    for s_idx in sample_groups:
        s_mask = np.zeros(n_cells, dtype=bool)
        s_mask[s_idx] = True
        is_anchor = s_mask & np.isin(clean_labels, anchor_list)
        if not np.any(is_anchor):
            continue
        anchored_sample_indices.append(s_idx)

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

    if not np.any(cell_layer == 0) or not anchored_sample_indices:
        return ConcentricLayerResult(
            anchor_types=anchor_list,
            max_layers=n_layers,
            cell_layer=cell_layer,
            layer_summary_df=pd.DataFrame(columns=list(_LAYER_SUMMARY_COLUMNS)),
            hop_edges_by_layer=hop_edges_by_layer,
        )

    anchored_scoped = np.concatenate(anchored_sample_indices)
    valid_scoped = anchored_scoped[clean_labels[anchored_scoped] != ""]
    if valid_scoped.size == 0:
        return ConcentricLayerResult(
            anchor_types=anchor_list,
            max_layers=n_layers,
            cell_layer=cell_layer,
            layer_summary_df=pd.DataFrame(columns=list(_LAYER_SUMMARY_COLUMNS)),
            hop_edges_by_layer=hop_edges_by_layer,
        )

    anchor_set = set(anchor_list)
    unique_types, base_counts = np.unique(clean_labels[valid_scoped], return_counts=True)
    cell_types = sorted(unique_types.tolist())
    # Baseline among non-anchor cells across anchor-bearing samples so CSR gives log2_enrichment == 0.0
    non_anchor_total = float(
        sum(
            cnt
            for ct, cnt in zip(unique_types.tolist(), base_counts.tolist())
            if str(ct) not in anchor_set
        )
    )
    baseline_props = {
        str(ct): (
            float(cnt) / non_anchor_total
            if (str(ct) not in anchor_set and non_anchor_total > 0.0)
            else 0.0
        )
        for ct, cnt in zip(unique_types.tolist(), base_counts.tolist())
    }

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
            else:
                prop = 0.0
                pct = 0.0

            # Structural-zero anchor rows in shells k >= 1 and empty layers report finite 0.0 enrichment;
            # non-anchor types use empirical-Bayes smoothing against the non-anchor conditional baseline.
            if ct in anchor_set or layer_total == 0 or base_p <= 0.0:
                log2_e = 0.0
            else:
                smooth_p = (float(cnt) + 0.5 * base_p) / (float(layer_total) + 0.5)
                log2_e = float(np.log2(smooth_p / base_p))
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
    "VORONOI_RASTER_THRESHOLD",
    "VoronoiTessellationResult",
    "build_bounded_voronoi_polygons",
    "build_bounded_voronoi_raster",
    "build_spatial_graph",
    "compute_clipped_voronoi_cells",
    "compute_concentric_neighbor_layers",
    "extract_graph_edge_segments_yx",
    "extract_pair_edges_yx",
    "normalize_graph_mode",
]
