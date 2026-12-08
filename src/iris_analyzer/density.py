"""IRIS spatial cell density and tissue geometry engine.

- ``ROISpec`` & ``build_shapely_region``: polygonal inclusion/exclusion ROI unions in ``(Y, X)`` px
- ``compute_polygon_area_and_filter``: boundary-inclusive ROI filtering and calibrated area (``um2``/``mm2``)
- ``generate_concave_hull_region`` & ``generate_concave_hull_polygon``: MultiPolygon + hole concave hulls
- ``generate_intensity_tissue_mask_and_polygons`` & ``generate_intensity_tissue_polygons``: multi-channel Otsu/Triangle/Li tissue extraction
- ``rasterize_roi_polygons_to_mask``, ``save_tissue_mask_bundle``, ``load_tissue_mask_bundle``, ``generate_mask_roi_polygons``: tissue mask bundle persistence
- ``compute_cell_density``: sample- and ROI-level density quantification with cohort statistics
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import tifffile
from scipy.ndimage import binary_fill_holes
from scipy.ndimage import label as _ndimage_label
from scipy.spatial import ConvexHull, QhullError
from shapely import MultiPoint, concave_hull, intersects_xy
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union
from skimage import filters, measure, morphology, transform
from skimage.draw import polygon as _draw_polygon

from iris_analyzer.graph import (
    _coerce_analyzer_df,
    _is_anndata_obj,
    _sanitize_df_for_h5ad_safe,
    _sanitize_uns_value,
)
from iris_common.engine.statistics import (
    adjust_p_values,
    format_significance,
    run_group_comparison,
)
from iris_common.schema import (
    COL_CELL_TYPE,
    COL_SAMPLE,
    COL_X,
    COL_Y,
    ensure_canonical_dataframe,
    find_sample_column,
    normalize_sample_id,
)

_UNIT_SPECS: Dict[str, Tuple[str, float]] = {
    "mm2": ("cells/mm²", 1.0),
    "mm²": ("cells/mm²", 1.0),
    "cells/mm2": ("cells/mm²", 1.0),
    "cells/mm²": ("cells/mm²", 1.0),
    "10^4 um2": ("cells/10^4 µm²", 1e4 / 1e6),
    "10^4 µm²": ("cells/10^4 µm²", 1e4 / 1e6),
    "1e4_um2": ("cells/10^4 µm²", 1e4 / 1e6),
    "1e4 um2": ("cells/10^4 µm²", 1e4 / 1e6),
    "cells/10^4 um2": ("cells/10^4 µm²", 1e4 / 1e6),
    "cells/10^4 µm²": ("cells/10^4 µm²", 1e4 / 1e6),
    "um2": ("cells/µm²", 1.0 / 1e6),
    "µm²": ("cells/µm²", 1.0 / 1e6),
    "cells/um2": ("cells/µm²", 1.0 / 1e6),
    "cells/µm²": ("cells/µm²", 1.0 / 1e6),
    "1e6_px2": ("cells/10^6 px²", 1.0),
    "10^6 px2": ("cells/10^6 px²", 1.0),
    "10^6 px²": ("cells/10^6 px²", 1.0),
    "cells/10^6 px2": ("cells/10^6 px²", 1.0),
    "cells/10^6 px²": ("cells/10^6 px²", 1.0),
    "1e4_px2": ("cells/10^4 px²", 1e4 / 1e6),
    "10^4 px2": ("cells/10^4 px²", 1e4 / 1e6),
    "10^4 px²": ("cells/10^4 px²", 1e4 / 1e6),
    "cells/10^4 px2": ("cells/10^4 px²", 1e4 / 1e6),
    "cells/10^4 px²": ("cells/10^4 px²", 1e4 / 1e6),
    "px2": ("cells/px²", 1.0 / 1e6),
    "px²": ("cells/px²", 1.0 / 1e6),
    "cells/px2": ("cells/px²", 1.0 / 1e6),
    "cells/px²": ("cells/px²", 1.0 / 1e6),
}

_STATS_COLUMNS: List[str] = [
    "cell_type",
    "group1",
    "group2",
    "test_name",
    "statistic",
    "p_value",
    "q_value",
    "n1",
    "n2",
    "aggregation_level",
    "correction_method",
    "effect_size",
    "effect_size_name",
    "mean1",
    "mean2",
    "median1",
    "median2",
    "significant",
    "significance_label",
    "omnibus_test",
    "omnibus_statistic",
    "omnibus_p_value",
    "notes",
]


def _normalize_polygon_list(
    polygons: Optional[Union[Sequence[np.ndarray], np.ndarray]],
) -> List[np.ndarray]:
    """Coerce polygon inputs into a list of float64 NumPy coordinate arrays."""
    if polygons is None:
        return []
    if isinstance(polygons, np.ndarray):
        if polygons.ndim == 2:
            return [np.asarray(polygons, dtype=float)[:, :2]]
        return [np.asarray(p, dtype=float)[:, :2] for p in polygons if p is not None]
    out: List[np.ndarray] = []
    for poly in polygons:
        if poly is None:
            continue
        arr = np.asarray(poly, dtype=float)
        if arr.ndim == 2 and arr.shape[1] >= 2:
            out.append(arr[:, :2])
    return out


@dataclass
class ROISpec:
    """Polygonal region of interest with optional exclusion holes in ``(Y, X)`` px."""

    name: str
    sample: Optional[str] = None
    inclusion_polygons: List[np.ndarray] = field(default_factory=list)
    exclusion_polygons: List[np.ndarray] = field(default_factory=list)
    microns_per_pixel: Optional[float] = None

    def __post_init__(self) -> None:
        self.inclusion_polygons = _normalize_polygon_list(self.inclusion_polygons)
        self.exclusion_polygons = _normalize_polygon_list(self.exclusion_polygons)
        if self.microns_per_pixel is not None:
            val = float(self.microns_per_pixel)
            if val <= 0.0 or not np.isfinite(val):
                raise ValueError(
                    f"microns_per_pixel must be positive and finite, got {self.microns_per_pixel!r}."
                )
            self.microns_per_pixel = val


@dataclass
class DensityResult:
    """Container for calibrated spatial cell density outputs and cohort statistics."""

    summary_df: pd.DataFrame
    replicates_df: pd.DataFrame
    roi_areas_df: pd.DataFrame
    stats_df: pd.DataFrame
    cell_types: List[str]
    unit_label: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def write_to_anndata(self, adata: Any) -> Any:
        """Write density summaries, replicates, ROI areas, and stats into ``adata.uns``."""
        if not _is_anndata_obj(adata):
            raise TypeError(f"Expected anndata.AnnData, got {type(adata).__name__}.")
        adata.uns["iris_density"] = {
            "summary": _sanitize_df_for_h5ad_safe(self.summary_df),
            "replicates": _sanitize_df_for_h5ad_safe(self.replicates_df),
            "roi_areas": _sanitize_df_for_h5ad_safe(self.roi_areas_df),
            "stats": _sanitize_df_for_h5ad_safe(self.stats_df),
            "cell_types": [str(ct) for ct in self.cell_types],
            "unit_label": str(self.unit_label),
            "metadata": _sanitize_uns_value(self.metadata),
        }
        local_dens = self.metadata.get("local_density")
        if local_dens is not None and len(local_dens) == int(adata.n_obs):
            adata.obs["Local_Cell_Density"] = np.asarray(local_dens, dtype=np.float64)
        return adata


def _to_valid_polygon(vertices: np.ndarray) -> Optional[BaseGeometry]:
    """Convert ``(K, 2)`` vertices into a non-empty valid Shapely geometry."""
    arr = np.asarray(vertices, dtype=float)
    if arr.ndim != 2 or arr.shape[1] < 2:
        return None
    arr = arr[:, :2]
    arr = arr[np.all(np.isfinite(arr), axis=1)]
    if len(arr) < 3:
        return None
    poly = Polygon(arr)
    if not poly.is_valid:
        poly = poly.buffer(0)
    if poly.is_empty or poly.area <= 0.0:
        return None
    return poly


def _build_shapely_region_parts(
    inclusion_polygons: Optional[Union[Sequence[np.ndarray], np.ndarray]],
    exclusion_polygons: Optional[Union[Sequence[np.ndarray], np.ndarray]] = None,
) -> Tuple[BaseGeometry, Optional[BaseGeometry], Optional[BaseGeometry], float]:
    """Build combined region plus separate inclusion and exclusion unions in ``(Y, X)`` px."""
    incl_arrays = _normalize_polygon_list(inclusion_polygons)
    incl_polys = [g for arr in incl_arrays if (g := _to_valid_polygon(arr)) is not None]
    if not incl_polys:
        return Polygon(), None, None, 0.0

    incl_union = unary_union(incl_polys)
    if not incl_union.is_valid:
        incl_union = incl_union.buffer(0)

    excl_arrays = _normalize_polygon_list(exclusion_polygons)
    excl_polys = [g for arr in excl_arrays if (g := _to_valid_polygon(arr)) is not None]
    excl_union: Optional[BaseGeometry] = None
    if excl_polys:
        excl_union = unary_union(excl_polys)
        if not excl_union.is_valid:
            excl_union = excl_union.buffer(0)
        region = incl_union.difference(excl_union)
        if not region.is_valid:
            region = region.buffer(0)
    else:
        region = incl_union

    if region.is_empty:
        return Polygon(), incl_union, excl_union, 0.0
    return region, incl_union, excl_union, float(region.area)


def build_shapely_region(
    inclusion_polygons: Optional[Union[Sequence[np.ndarray], np.ndarray]],
    exclusion_polygons: Optional[Union[Sequence[np.ndarray], np.ndarray]] = None,
) -> Tuple[BaseGeometry, float]:
    """Construct union of ``(Y, X)`` inclusion polygons minus exclusion holes.

    Args:
        inclusion_polygons: Sequence or array of ``(K, 2)`` vertices in ``(Y, X)`` px.
        exclusion_polygons: Optional exclusion polygons in ``(Y, X)`` px.

    Returns:
        Tuple ``(region, pixel_area)`` in ``(Y, X)`` pixel coordinates.
    """
    region, _, _, pixel_area = _build_shapely_region_parts(
        inclusion_polygons, exclusion_polygons
    )
    return region, pixel_area


def compute_polygon_area_and_filter(
    df: Union[pd.DataFrame, Any],
    inclusion_polygons: Optional[Union[Sequence[np.ndarray], np.ndarray]],
    exclusion_polygons: Optional[Union[Sequence[np.ndarray], np.ndarray]] = None,
    scale_factor: float = 1.0,
    sample_col: Optional[str] = None,
    sample_name: Optional[str] = None,
) -> Tuple[pd.DataFrame, float, float]:
    """Filter cells inside ``(Y, X)`` inclusion polygons (boundary-inclusive) minus holes.

    Args:
        df: Single-cell DataFrame or AnnData with ``Pos_Y`` and ``Pos_X`` coordinates.
        inclusion_polygons: Inclusion polygons in ``(Y, X)`` px.
        exclusion_polygons: Optional exclusion polygons in ``(Y, X)`` px.
        scale_factor: Micrometers per pixel (``um/px``).

    Returns:
        Tuple ``(filtered_df, area_um2, area_mm2)``.
    """
    scale = float(scale_factor)
    if scale <= 0.0 or not np.isfinite(scale):
        raise ValueError(f"scale_factor must be a positive finite number, got {scale_factor!r}.")

    geom, _, _, pixel_area = _build_shapely_region_parts(
        inclusion_polygons, exclusion_polygons
    )
    area_um2 = float(pixel_area) * (scale ** 2)
    area_mm2 = area_um2 / 1_000_000.0

    work_input = _coerce_analyzer_df(df)
    if work_input.empty:
        return work_input.iloc[0:0].copy(), area_um2, area_mm2

    work = ensure_canonical_dataframe(work_input, require_coordinates=True)
    if sample_name is not None:
        s_col = (
            sample_col
            if (sample_col is not None and sample_col in work.columns)
            else (find_sample_column(work) or COL_SAMPLE)
        )
        if s_col in work.columns:
            sample_series = work[s_col].astype(str)
            sample_mask = sample_series == str(sample_name)
            if not sample_mask.any():
                norm_target = normalize_sample_id(sample_name)
                if norm_target:
                    sample_mask = sample_series.map(normalize_sample_id) == norm_target
            work = work[sample_mask]

    if work.empty or geom.is_empty or pixel_area <= 0.0:
        return work.iloc[0:0].copy(), area_um2, area_mm2

    y_vals = pd.to_numeric(work[COL_Y], errors="coerce").to_numpy(dtype=float)
    x_vals = pd.to_numeric(work[COL_X], errors="coerce").to_numpy(dtype=float)
    finite_mask = np.isfinite(y_vals) & np.isfinite(x_vals)

    inside = np.zeros(len(work), dtype=bool)
    if finite_mask.any():
        yv = y_vals[finite_mask]
        xv = x_vals[finite_mask]
        # Geometry vertices are built in (Y, X) order; intersects_xy on the
        # boolean-differenced geom honors exterior/interior boundaries and
        # excludes shared outer exclusion edges.
        inside[finite_mask] = intersects_xy(geom, yv, xv)

    return work.loc[inside].copy(), area_um2, area_mm2


def _convex_hull_vertices(unique_pts: np.ndarray) -> np.ndarray:
    """Return 2D convex hull vertices or input points on collinear fallback."""
    if len(unique_pts) < 3:
        return unique_pts.copy()
    try:
        hull = ConvexHull(unique_pts)
        return unique_pts[hull.vertices].astype(float)
    except QhullError:
        return unique_pts.copy()


def _extract_unique_hull_points(
    points_or_df: Union[pd.DataFrame, np.ndarray, Sequence[Sequence[float]], Any],
) -> np.ndarray:
    """Extract unique finite ``(N, 2)`` points in ``(Y, X)`` pixel coordinates."""
    if isinstance(points_or_df, pd.DataFrame) or _is_anndata_obj(points_or_df):
        coerced = _coerce_analyzer_df(points_or_df, require_coordinates=True)
        canon = ensure_canonical_dataframe(coerced, require_coordinates=True)
        pts = canon[[COL_Y, COL_X]].to_numpy(dtype=float)
    else:
        pts = np.asarray(points_or_df, dtype=float)
        if pts.size == 0:
            return np.empty((0, 2), dtype=float)
        if pts.ndim != 2 or pts.shape[1] < 2:
            raise ValueError(
                f"Expected a DataFrame or (N, 2) coordinate array, got shape {pts.shape}."
            )
        pts = pts[:, :2]

    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if len(pts) == 0:
        return np.empty((0, 2), dtype=float)
    return np.unique(pts, axis=0)


def _ring_coords(ring: Any) -> Optional[np.ndarray]:
    """Extract open ``(K, 2)`` float64 ring vertices from a Shapely LinearRing."""
    coords = np.asarray(ring.coords, dtype=float)[:, :2]
    if len(coords) > 3 and np.allclose(coords[0], coords[-1]):
        coords = coords[:-1]
    return coords if len(coords) >= 3 else None


def generate_concave_hull_region(
    points_or_df: Union[pd.DataFrame, np.ndarray, Sequence[Sequence[float]]],
    alpha_ratio: float = 0.3,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Compute concave hull inclusion islands and interior holes in ``(Y, X)`` px.

    Args:
        points_or_df: Single-cell DataFrame or ``(N, 2)`` coordinates in ``(Y, X)`` px.
        alpha_ratio: Concavity parameter in ``[0.0, 1.0]``.

    Returns:
        Tuple ``(inclusion_polygons, exclusion_polygons)`` ordered by descending island area.
    """
    unique_pts = _extract_unique_hull_points(points_or_df)
    if len(unique_pts) < 3:
        return [], []
    if len(unique_pts) == 3:
        tri = _convex_hull_vertices(unique_pts)
        return ([tri], []) if _to_valid_polygon(tri) is not None else ([], [])

    ratio = float(np.clip(alpha_ratio, 0.0, 1.0))
    try:
        hull_geom = concave_hull(MultiPoint(unique_pts), ratio=ratio, allow_holes=True)
        if not hull_geom.is_valid:
            hull_geom = hull_geom.buffer(0)
        if hull_geom.geom_type == "Polygon":
            poly_parts = [hull_geom] if hull_geom.area > 0.0 else []
        elif hull_geom.geom_type in ("MultiPolygon", "GeometryCollection"):
            poly_parts = [
                g for g in hull_geom.geoms if g.geom_type == "Polygon" and g.area > 0.0
            ]
        else:
            poly_parts = []

        if poly_parts:
            poly_parts.sort(key=lambda g: g.area, reverse=True)
            incl_polys: List[np.ndarray] = []
            excl_polys: List[np.ndarray] = []
            for poly in poly_parts:
                ext = _ring_coords(poly.exterior)
                if ext is None or _to_valid_polygon(ext) is None:
                    continue
                incl_polys.append(ext)
                for interior in poly.interiors:
                    hole = _ring_coords(interior)
                    if hole is not None and _to_valid_polygon(hole) is not None:
                        excl_polys.append(hole)
            if incl_polys:
                return incl_polys, excl_polys
    except Exception:
        pass

    cv = _convex_hull_vertices(unique_pts)
    return ([cv], []) if _to_valid_polygon(cv) is not None else ([], [])


def generate_concave_hull_polygon(
    points_or_df: Union[pd.DataFrame, np.ndarray, Sequence[Sequence[float]]],
    alpha_ratio: float = 0.3,
) -> np.ndarray:
    """Compute the single largest concave hull ``(K, 2)`` polygon in ``(Y, X)`` px."""
    unique_pts = _extract_unique_hull_points(points_or_df)
    if len(unique_pts) == 0:
        return np.empty((0, 2), dtype=float)
    if len(unique_pts) < 4:
        return _convex_hull_vertices(unique_pts)

    incl_polys, _ = generate_concave_hull_region(unique_pts, alpha_ratio=alpha_ratio)
    if incl_polys:
        return incl_polys[0]
    return _convex_hull_vertices(unique_pts)


def _extract_2d_channel(raw_image: np.ndarray, channel_idx: int) -> np.ndarray:
    """Resolve a 2D intensity plane from ``(H, W)`` or ``(C, H, W)`` image data."""
    arr = np.asarray(raw_image, dtype=float)
    while arr.ndim > 3:
        arr = arr[0]
    if arr.ndim == 2:
        if int(channel_idx) != 0:
            raise IndexError(
                f"channel_idx={channel_idx} out of range for 2D image shape {arr.shape}."
            )
        img2d = arr
    elif arr.ndim == 3:
        is_hwc = arr.shape[2] <= 32 and arr.shape[0] > 32 and arr.shape[1] > 32
        if is_hwc and 0 <= channel_idx < arr.shape[2]:
            img2d = arr[:, :, channel_idx]
        elif not is_hwc and 0 <= channel_idx < arr.shape[0]:
            img2d = arr[channel_idx]
        elif arr.shape[0] > 32 and 0 <= channel_idx < arr.shape[2]:
            img2d = arr[:, :, channel_idx]
        else:
            raise IndexError(
                f"channel_idx={channel_idx} out of range for image shape {arr.shape}."
            )
    else:
        raise ValueError(f"Expected 2D or 3D image array, got shape {arr.shape}.")

    return np.nan_to_num(img2d, nan=0.0, posinf=0.0, neginf=0.0)


def _normalize_plane_percentile(plane: np.ndarray) -> np.ndarray:
    """Robustly normalize a 2D plane to ``[0.0, 1.0]`` using ``[p1, p99.5]`` percentiles."""
    clean = np.nan_to_num(np.asarray(plane, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if clean.size == 0:
        return clean
    lo, hi = np.percentile(clean, [1.0, 99.5])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo + 1e-12:
        lo = float(np.min(clean))
        hi = float(np.max(clean))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo + 1e-12:
        return np.zeros_like(clean, dtype=np.float64)
    return np.clip((clean - float(lo)) / float(hi - lo), 0.0, 1.0)


def _extract_contours_from_binary(
    binary_mask: np.ndarray,
    min_poly_area: float = 1.0,
    simplify_tolerance: float = 0.5,
) -> List[np.ndarray]:
    """Extract simplified valid ``(K, 2)`` polygon contours from a binary mask."""
    if not np.any(binary_mask):
        return []

    padded = np.pad(binary_mask.astype(np.float32), pad_width=1, mode="constant", constant_values=0)
    raw_contours = measure.find_contours(padded, level=0.5)

    tol = max(0.0, float(simplify_tolerance))
    scored: List[Tuple[float, np.ndarray]] = []
    for contour in raw_contours:
        pts = contour - 1.0
        if len(pts) > 12 and tol > 0.0:
            pts = measure.approximate_polygon(pts, tolerance=tol)
        if len(pts) > 3 and np.allclose(pts[0], pts[-1]):
            pts = pts[:-1]
        poly = _to_valid_polygon(pts)
        if poly is not None and poly.area >= min_poly_area:
            scored.append((float(poly.area), np.asarray(pts, dtype=float)))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [pts for _, pts in scored]


def _coerce_2d_binary_mask(mask: np.ndarray) -> np.ndarray:
    """Coerce a 2D or singleton-channel mask array to boolean ``(H, W)``."""
    arr = np.asarray(mask)
    if arr.size == 0:
        return np.zeros((0, 0), dtype=bool)
    while arr.ndim > 2:
        arr = arr[0] if arr.shape[0] <= arr.shape[-1] else arr[..., 0]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D mask array, got shape {arr.shape}.")
    return arr > 0


def _coerce_cell_coords_yx(
    cell_coords_yx: Optional[Union[np.ndarray, Sequence[Sequence[float]], pd.DataFrame, Any]],
) -> Optional[np.ndarray]:
    """Coerce cell coordinates into a finite ``(N, 2)`` array in ``(Y, X)`` px."""
    if cell_coords_yx is None:
        return None
    if isinstance(cell_coords_yx, pd.DataFrame) or _is_anndata_obj(cell_coords_yx):
        coerced = _coerce_analyzer_df(cell_coords_yx, require_coordinates=True)
        if coerced.empty:
            return np.empty((0, 2), dtype=np.float64)
        canon = ensure_canonical_dataframe(coerced, require_coordinates=True)
        pts = canon[[COL_Y, COL_X]].to_numpy(dtype=np.float64)
    else:
        pts = np.asarray(cell_coords_yx, dtype=np.float64)
        if pts.size == 0:
            return np.empty((0, 2), dtype=np.float64)
        if pts.ndim == 1 and pts.size >= 2:
            pts = pts[:2][None, :]
        elif pts.ndim != 2 or pts.shape[1] < 2:
            raise ValueError(
                f"Expected (N, 2) cell_coords_yx array, got shape {pts.shape}."
            )
        pts = pts[:, :2]
    finite = np.all(np.isfinite(pts), axis=1)
    return pts[finite]


def _build_occupied_cell_mask(
    shape_hw_w: Tuple[int, int],
    *,
    sy: float = 1.0,
    sx: float = 1.0,
    cell_mask: Optional[np.ndarray] = None,
    cell_coords_yx: Optional[Union[np.ndarray, Sequence[Sequence[float]], pd.DataFrame, Any]] = None,
    cell_protection_radius_px: float = 8.0,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Build boolean cell-occupied protection mask and scaled ``(Y, X)`` coordinates."""
    h_w, w_w = int(shape_hw_w[0]), int(shape_hw_w[1])
    if h_w <= 0 or w_w <= 0:
        return None, None

    coords_arr = _coerce_cell_coords_yx(cell_coords_yx)
    has_mask = cell_mask is not None
    has_coords = coords_arr is not None and len(coords_arr) > 0
    if not has_mask and not (coords_arr is not None):
        return None, None

    occupied = np.zeros((h_w, w_w), dtype=bool)

    if has_mask and cell_mask is not None:
        cm_bin = _coerce_2d_binary_mask(cell_mask)
        if cm_bin.size > 0 and np.any(cm_bin):
            if cm_bin.shape != (h_w, w_w):
                cm_bin = (
                    transform.resize(
                        cm_bin.astype(np.float32),
                        (h_w, w_w),
                        order=1,
                        preserve_range=True,
                        anti_aliasing=False,
                    )
                    > 0.0
                )
            occupied |= morphology.binary_dilation(cm_bin)

    coords_w: Optional[np.ndarray] = None
    if coords_arr is not None:
        coords_w = np.column_stack(
            [coords_arr[:, 0] / float(sy), coords_arr[:, 1] / float(sx)]
        ).astype(np.float64, copy=False)
        if has_coords:
            dim_scale = max(1.0, 0.5 * (float(sy) + float(sx)))
            rad_w = max(1, int(round(max(0.0, float(cell_protection_radius_px)) / dim_scale)))
            yy, xx = np.ogrid[-rad_w : rad_w + 1, -rad_w : rad_w + 1]
            disk_mask = (yy * yy + xx * xx) <= (rad_w * rad_w)
            dy_off, dx_off = np.nonzero(disk_mask)
            dy_off = dy_off - rad_w
            dx_off = dx_off - rad_w

            cy_all = np.rint(coords_w[:, 0]).astype(np.int64)
            cx_all = np.rint(coords_w[:, 1]).astype(np.int64)
            in_range = (
                (cy_all >= -rad_w)
                & (cy_all < h_w + rad_w)
                & (cx_all >= -rad_w)
                & (cx_all < w_w + rad_w)
            )
            cy_valid = cy_all[in_range]
            cx_valid = cx_all[in_range]

            chunk_size = 4096
            for start in range(0, len(cy_valid), chunk_size):
                cy_c = cy_valid[start : start + chunk_size][:, None] + dy_off[None, :]
                cx_c = cx_valid[start : start + chunk_size][:, None] + dx_off[None, :]
                inside = (cy_c >= 0) & (cy_c < h_w) & (cx_c >= 0) & (cx_c < w_w)
                if np.any(inside):
                    occupied[cy_c[inside], cx_c[inside]] = True

    return occupied, coords_w


def _apply_acellular_hole_filter(
    fg_mask: np.ndarray,
    *,
    sy: float = 1.0,
    sx: float = 1.0,
    eff_min_hole: int = 0,
    subtract_holes: bool = True,
    cell_mask: Optional[np.ndarray] = None,
    cell_coords_yx: Optional[Union[np.ndarray, Sequence[Sequence[float]], pd.DataFrame, Any]] = None,
    cell_protection_radius_px: float = 8.0,
    exclude_cell_holes: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Ensure exclusion holes are strictly acellular by rejecting/filling cellular holes."""
    if not subtract_holes:
        filled_mask = binary_fill_holes(fg_mask)
        return filled_mask, filled_mask, None

    if eff_min_hole > 0:
        fg_mask = morphology.remove_small_holes(fg_mask, area_threshold=eff_min_hole)
    filled_mask = binary_fill_holes(fg_mask)
    holes_mask = filled_mask & (~fg_mask)

    if not exclude_cell_holes or (cell_mask is None and cell_coords_yx is None):
        return fg_mask, filled_mask, holes_mask

    occupied, coords_w = _build_occupied_cell_mask(
        fg_mask.shape,
        sy=sy,
        sx=sx,
        cell_mask=cell_mask,
        cell_coords_yx=cell_coords_yx,
        cell_protection_radius_px=cell_protection_radius_px,
    )

    if np.any(holes_mask):
        labeled_holes, n_holes = _ndimage_label(holes_mask)
        bad_hids: set[int] = set()
        if n_holes > 0:
            if occupied is not None and np.any(occupied):
                occ_hits = labeled_holes[occupied]
                bad_hids.update(int(v) for v in np.unique(occ_hits) if int(v) > 0)

            if coords_w is not None and len(coords_w) > 0:
                h_w, w_w = fg_mask.shape
                cy_rnd = np.rint(coords_w[:, 0]).astype(np.int64)
                cx_rnd = np.rint(coords_w[:, 1]).astype(np.int64)
                in_b = (cy_rnd >= 0) & (cy_rnd < h_w) & (cx_rnd >= 0) & (cx_rnd < w_w)
                if np.any(in_b):
                    pt_hits = labeled_holes[cy_rnd[in_b], cx_rnd[in_b]]
                    bad_hids.update(int(v) for v in np.unique(pt_hits) if int(v) > 0)

                cy_flr = np.floor(coords_w[:, 0]).astype(np.int64)
                cx_flr = np.floor(coords_w[:, 1]).astype(np.int64)
                in_f = (cy_flr >= 0) & (cy_flr < h_w) & (cx_flr >= 0) & (cx_flr < w_w)
                if np.any(in_f):
                    pt_hits_f = labeled_holes[cy_flr[in_f], cx_flr[in_f]]
                    bad_hids.update(int(v) for v in np.unique(pt_hits_f) if int(v) > 0)

                if len(bad_hids) < n_holes:
                    for prop in measure.regionprops(labeled_holes):
                        hid = int(prop.label)
                        if hid in bad_hids:
                            continue
                        r0, c0, r1, c1 = prop.bbox
                        in_box = (
                            (coords_w[:, 0] >= float(r0) - 0.5)
                            & (coords_w[:, 0] <= float(r1) + 0.5)
                            & (coords_w[:, 1] >= float(c0) - 0.5)
                            & (coords_w[:, 1] <= float(c1) + 0.5)
                        )
                        if not np.any(in_box):
                            continue
                        sub_filled = binary_fill_holes(labeled_holes[r0:r1, c0:c1] == hid)
                        sub_pts = coords_w[in_box]
                        ry = np.clip(np.rint(sub_pts[:, 0]).astype(np.int64) - r0, 0, r1 - r0 - 1)
                        rx = np.clip(np.rint(sub_pts[:, 1]).astype(np.int64) - c0, 0, c1 - c0 - 1)
                        if np.any(sub_filled[ry, rx]):
                            bad_hids.add(hid)

        if bad_hids:
            reject_mask = np.isin(labeled_holes, list(bad_hids))
            fg_mask = fg_mask | reject_mask

    if occupied is not None:
        fg_mask = fg_mask | (occupied & filled_mask)

    if eff_min_hole > 0:
        fg_mask = morphology.remove_small_holes(fg_mask, area_threshold=eff_min_hole)
    filled_mask = binary_fill_holes(fg_mask)
    holes_mask = filled_mask & (~fg_mask)
    return fg_mask, filled_mask, holes_mask


def generate_mask_roi_polygons(
    mask: np.ndarray,
    *,
    min_area_px: int = 10,
    min_hole_area_px: int = 10,
    simplify_tolerance: float = 1.5,
    subtract_holes: bool = True,
    cell_mask: Optional[np.ndarray] = None,
    cell_coords_yx: Optional[Union[np.ndarray, Sequence[Sequence[float]], pd.DataFrame, Any]] = None,
    cell_protection_radius_px: float = 8.0,
    exclude_cell_holes: bool = True,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Extract inclusion and strictly acellular exclusion hole polygons from a 2D mask."""
    fg_mask = _coerce_2d_binary_mask(mask)
    if fg_mask.size == 0 or not np.any(fg_mask):
        return [], []

    if min_area_px > 0:
        fg_mask = morphology.remove_small_objects(fg_mask, min_size=int(min_area_px))
    if not np.any(fg_mask):
        return [], []

    fg_mask, filled_mask, holes_mask = _apply_acellular_hole_filter(
        fg_mask,
        sy=1.0,
        sx=1.0,
        eff_min_hole=int(min_hole_area_px) if int(min_hole_area_px) > 0 else 0,
        subtract_holes=subtract_holes,
        cell_mask=cell_mask,
        cell_coords_yx=cell_coords_yx,
        cell_protection_radius_px=cell_protection_radius_px,
        exclude_cell_holes=exclude_cell_holes,
    )

    min_incl_area = max(1.0, float(min_area_px) * 0.25) if min_area_px > 0 else 1.0
    inclusion_polys = _extract_contours_from_binary(
        filled_mask,
        min_poly_area=min_incl_area,
        simplify_tolerance=simplify_tolerance,
    )

    exclusion_polys: List[np.ndarray] = []
    if holes_mask is not None and np.any(holes_mask):
        min_excl_area = max(1.0, float(min_hole_area_px) * 0.25) if min_hole_area_px > 0 else 1.0
        exclusion_polys = _extract_contours_from_binary(
            holes_mask,
            min_poly_area=min_excl_area,
            simplify_tolerance=simplify_tolerance,
        )

    return inclusion_polys, exclusion_polys


def generate_intensity_tissue_mask_and_polygons(
    image: np.ndarray,
    channel_idx: int = 0,
    *,
    channel_indices: Optional[Sequence[int]] = None,
    method: str = "otsu",
    threshold_scale: float = 1.0,
    gaussian_sigma: float = 2.0,
    min_area_px: int = 500,
    min_hole_area_px: int = 200,
    simplify_tolerance: float = 1.5,
    max_working_dim: Optional[int] = 1024,
    subtract_holes: bool = True,
    cell_mask: Optional[np.ndarray] = None,
    cell_coords_yx: Optional[Union[np.ndarray, Sequence[Sequence[float]], pd.DataFrame, Any]] = None,
    cell_protection_radius_px: float = 8.0,
    exclude_cell_holes: bool = True,
) -> Tuple[np.ndarray, List[np.ndarray], List[np.ndarray]]:
    """Extract multi-channel tissue mask and editable inclusion/exclusion polygons.

    Normalizes each selected channel to ``[p1, p99.5]``, projects pixelwise maximum
    across channels, applies Gaussian smoothing, thresholds via Otsu/Triangle/Li scaled
    by ``threshold_scale``, filters small objects/holes, and returns
    ``(binary_mask_uint8_hw, inclusion_polygons_yx, exclusion_polygons_yx)``.
    """
    selected = (
        list(dict.fromkeys(int(c) for c in channel_indices))
        if (channel_indices is not None and len(channel_indices) > 0)
        else [int(channel_idx)]
    )
    planes = [_extract_2d_channel(image, c) for c in selected]
    h, w = planes[0].shape
    if h == 0 or w == 0:
        return np.zeros((0, 0), dtype=np.uint8), [], []

    method_key = str(method).strip().lower()
    thresh_fns = {
        "otsu": filters.threshold_otsu,
        "triangle": filters.threshold_triangle,
        "li": filters.threshold_li,
    }
    if method_key not in thresh_fns:
        raise ValueError(
            f"Unsupported threshold method {method!r}. Expected one of {tuple(thresh_fns.keys())}."
        )

    t_scale = float(threshold_scale)
    if not np.isfinite(t_scale) or t_scale < 0.0:
        raise ValueError(f"threshold_scale must be finite and >= 0, got {threshold_scale!r}.")

    sy = 1.0
    sx = 1.0
    h_w, w_w = h, w
    if max_working_dim is not None and int(max_working_dim) > 0 and max(h, w) > int(max_working_dim):
        scale_down = float(max_working_dim) / float(max(h, w))
        h_w = max(1, int(round(h * scale_down)))
        w_w = max(1, int(round(w * scale_down)))
        sy = float(h) / float(h_w)
        sx = float(w) / float(w_w)
        work_planes = [
            transform.resize(
                p,
                (h_w, w_w),
                order=1,
                preserve_range=True,
                anti_aliasing=True,
            )
            for p in planes
        ]
    else:
        work_planes = planes

    norm_planes = [_normalize_plane_percentile(p) for p in work_planes]
    projected = norm_planes[0] if len(norm_planes) == 1 else np.maximum.reduce(norm_planes)

    dim_scale = max(1.0, 0.5 * (sy + sx))
    eff_sigma = float(gaussian_sigma) / dim_scale if float(gaussian_sigma) > 0.0 else 0.0
    smoothed = (
        filters.gaussian(projected, sigma=eff_sigma, preserve_range=True)
        if eff_sigma > 0.0
        else projected
    )
    if np.isclose(float(np.min(smoothed)), float(np.max(smoothed))):
        return np.zeros((h, w), dtype=np.uint8), [], []

    raw_t = float(thresh_fns[method_key](smoothed))
    eff_t = raw_t * t_scale
    fg_mask = smoothed > eff_t

    area_scale = sy * sx
    eff_min_area = (
        max(1, int(round(float(min_area_px) / area_scale))) if int(min_area_px) > 0 else 0
    )
    eff_min_hole = (
        max(1, int(round(float(min_hole_area_px) / area_scale)))
        if int(min_hole_area_px) > 0
        else 0
    )

    if eff_min_area > 0:
        fg_mask = morphology.remove_small_objects(fg_mask, min_size=eff_min_area)
    if not np.any(fg_mask):
        return np.zeros((h, w), dtype=np.uint8), [], []

    fg_mask, filled_mask, holes_mask = _apply_acellular_hole_filter(
        fg_mask,
        sy=sy,
        sx=sx,
        eff_min_hole=eff_min_hole,
        subtract_holes=subtract_holes,
        cell_mask=cell_mask,
        cell_coords_yx=cell_coords_yx,
        cell_protection_radius_px=cell_protection_radius_px,
        exclude_cell_holes=exclude_cell_holes,
    )

    tol_w = float(simplify_tolerance) / dim_scale if float(simplify_tolerance) > 0.0 else 0.0
    min_incl_area_w = max(1.0, float(eff_min_area) * 0.25) if eff_min_area > 0 else 1.0
    inclusion_polys = _extract_contours_from_binary(
        filled_mask,
        min_poly_area=min_incl_area_w,
        simplify_tolerance=tol_w,
    )

    exclusion_polys: List[np.ndarray] = []
    if holes_mask is not None and np.any(holes_mask):
        min_excl_area_w = max(1.0, float(eff_min_hole) * 0.25) if eff_min_hole > 0 else 1.0
        exclusion_polys = _extract_contours_from_binary(
            holes_mask,
            min_poly_area=min_excl_area_w,
            simplify_tolerance=tol_w,
        )

    if sy != 1.0 or sx != 1.0:
        scaled_incl: List[np.ndarray] = []
        for poly in inclusion_polys:
            arr = np.asarray(poly, dtype=float).copy()
            arr[:, 0] = np.clip(arr[:, 0] * sy, 0.0, float(h))
            arr[:, 1] = np.clip(arr[:, 1] * sx, 0.0, float(w))
            scaled_incl.append(arr)
        scaled_excl: List[np.ndarray] = []
        for poly in exclusion_polys:
            arr = np.asarray(poly, dtype=float).copy()
            arr[:, 0] = np.clip(arr[:, 0] * sy, 0.0, float(h))
            arr[:, 1] = np.clip(arr[:, 1] * sx, 0.0, float(w))
            scaled_excl.append(arr)
        inclusion_polys = scaled_incl
        exclusion_polys = scaled_excl
        full_mask = transform.resize(
            fg_mask.astype(np.uint8),
            (h, w),
            order=0,
            preserve_range=True,
            anti_aliasing=False,
        )
        binary_mask = (full_mask > 0).astype(np.uint8)
    else:
        binary_mask = fg_mask.astype(np.uint8)

    return binary_mask, inclusion_polys, exclusion_polys


def generate_intensity_tissue_polygons(
    raw_image: np.ndarray,
    channel_idx: int = 0,
    threshold_method: str = "otsu",
    gaussian_sigma: float = 2.0,
    min_area_px: int = 500,
    subtract_holes: bool = True,
    min_hole_area_px: int = 200,
    *,
    channel_indices: Optional[Sequence[int]] = None,
    method: Optional[str] = None,
    threshold_scale: float = 1.0,
    simplify_tolerance: float = 1.5,
    max_working_dim: Optional[int] = 1024,
    cell_mask: Optional[np.ndarray] = None,
    cell_coords_yx: Optional[Union[np.ndarray, Sequence[Sequence[float]], pd.DataFrame, Any]] = None,
    cell_protection_radius_px: float = 8.0,
    exclude_cell_holes: bool = True,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Extract outer tissue polygons and interior holes from ``(H, W)`` or ``(C, H, W)`` intensity.

    Returns:
        Tuple ``(inclusion_polygons, exclusion_polygons)`` of ``(K, 2)`` arrays in ``(Y, X)`` px.
    """
    eff_method = method if method is not None else threshold_method
    _, inclusion_polys, exclusion_polys = generate_intensity_tissue_mask_and_polygons(
        raw_image,
        channel_idx=channel_idx,
        channel_indices=channel_indices,
        method=eff_method,
        threshold_scale=threshold_scale,
        gaussian_sigma=gaussian_sigma,
        min_area_px=min_area_px,
        min_hole_area_px=min_hole_area_px,
        simplify_tolerance=simplify_tolerance,
        max_working_dim=max_working_dim,
        subtract_holes=subtract_holes,
        cell_mask=cell_mask,
        cell_coords_yx=cell_coords_yx,
        cell_protection_radius_px=cell_protection_radius_px,
        exclude_cell_holes=exclude_cell_holes,
    )
    return inclusion_polys, exclusion_polys


def rasterize_roi_polygons_to_mask(
    shape_hw: Tuple[int, int],
    inclusion_polygons: Optional[Union[Sequence[np.ndarray], np.ndarray]],
    exclusion_polygons: Optional[Union[Sequence[np.ndarray], np.ndarray]] = None,
) -> np.ndarray:
    """Rasterize ``(Y, X)`` inclusion polygons minus exclusion holes into a ``uint8`` binary mask."""
    if len(shape_hw) < 2:
        raise ValueError(f"shape_hw must contain at least (height, width), got {shape_hw!r}.")
    h, w = int(shape_hw[0]), int(shape_hw[1])
    if h <= 0 or w <= 0:
        raise ValueError(f"shape_hw dimensions must be positive, got {shape_hw!r}.")

    mask = np.zeros((h, w), dtype=np.uint8)
    for poly in _normalize_polygon_list(inclusion_polygons):
        finite = poly[np.all(np.isfinite(poly), axis=1)]
        if len(finite) < 3:
            continue
        rr, cc = _draw_polygon(finite[:, 0], finite[:, 1], shape=(h, w))
        mask[rr, cc] = 1

    for hole in _normalize_polygon_list(exclusion_polygons):
        finite = hole[np.all(np.isfinite(hole), axis=1)]
        if len(finite) < 3:
            continue
        rr, cc = _draw_polygon(finite[:, 0], finite[:, 1], shape=(h, w))
        mask[rr, cc] = 0

    return mask


def _infer_polygon_shape_hw(
    inclusion_polygons: Sequence[np.ndarray],
    exclusion_polygons: Sequence[np.ndarray],
) -> Tuple[int, int]:
    """Infer minimal positive ``(H, W)`` raster dimensions enclosing polygon coordinates."""
    max_y = 0.0
    max_x = 0.0
    has_pts = False
    for poly in list(inclusion_polygons) + list(exclusion_polygons):
        arr = np.asarray(poly, dtype=float)
        if arr.ndim == 2 and arr.shape[1] >= 2 and len(arr) > 0:
            finite = arr[np.all(np.isfinite(arr[:, :2]), axis=1)]
            if len(finite) > 0:
                has_pts = True
                max_y = max(max_y, float(np.max(finite[:, 0])))
                max_x = max(max_x, float(np.max(finite[:, 1])))
    if not has_pts:
        return (1, 1)
    return (max(1, int(np.ceil(max_y)) + 1), max(1, int(np.ceil(max_x)) + 1))


def _serialize_polygons(polygons: Sequence[np.ndarray]) -> List[List[List[float]]]:
    """Serialize ``(K, 2)`` polygon arrays into JSON-friendly float lists."""
    out: List[List[List[float]]] = []
    for poly in polygons:
        arr = np.asarray(poly, dtype=float)[:, :2]
        arr = arr[np.all(np.isfinite(arr), axis=1)]
        if len(arr) >= 3:
            out.append([[float(y), float(x)] for y, x in arr])
    return out


def _json_default(obj: Any) -> Any:
    """Convert NumPy scalars, arrays, and Paths cleanly for JSON serialization."""
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if hasattr(obj, "item"):
        return obj.item()
    return str(obj)


def save_tissue_mask_bundle(
    mask_tiff_path: Union[str, Path],
    inclusion_polygons: Optional[Union[Sequence[np.ndarray], np.ndarray]],
    exclusion_polygons: Optional[Union[Sequence[np.ndarray], np.ndarray]] = None,
    *,
    shape_hw: Optional[Tuple[int, int]] = None,
    sample_name: Optional[str] = None,
    microns_per_pixel: Optional[float] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Tuple[Path, Path]:
    """Save tissue mask as ``<stem>.tiff`` binary raster plus ``<stem>.json`` editable polygons."""
    raw_path = Path(mask_tiff_path)
    if raw_path.suffix.lower() in (".tif", ".tiff"):
        tiff_path = raw_path
    else:
        tiff_path = raw_path.with_suffix(".tiff")
    json_path = tiff_path.with_suffix(".json")
    tiff_path.parent.mkdir(parents=True, exist_ok=True)

    incl_list = _normalize_polygon_list(inclusion_polygons)
    excl_list = _normalize_polygon_list(exclusion_polygons)
    resolved_hw = (
        (int(shape_hw[0]), int(shape_hw[1]))
        if shape_hw is not None
        else _infer_polygon_shape_hw(incl_list, excl_list)
    )
    binary_mask = rasterize_roi_polygons_to_mask(resolved_hw, incl_list, excl_list)
    tifffile.imwrite(str(tiff_path), binary_mask, compression="zlib")

    mpp = float(microns_per_pixel) if microns_per_pixel is not None else None
    ser_incl = _serialize_polygons(incl_list)
    ser_excl = _serialize_polygons(excl_list)
    roi_name = f"{sample_name} Tissue Mask" if sample_name else "Tissue Mask"
    payload: Dict[str, Any] = {
        "format": "iris_tissue_mask_bundle_v1",
        "sample_name": sample_name,
        "shape_hw": [int(resolved_hw[0]), int(resolved_hw[1])],
        "microns_per_pixel": mpp,
        "inclusion_polygons": ser_incl,
        "exclusion_polygons": ser_excl,
        "rois": [
            {
                "name": roi_name,
                "sample": sample_name,
                "inclusion_polygons": ser_incl,
                "exclusion_polygons": ser_excl,
                "microns_per_pixel": mpp,
            }
        ],
        "metadata": dict(metadata or {}),
    }
    json_path.write_text(
        json.dumps(payload, indent=2, default=_json_default),
        encoding="utf-8",
    )
    return tiff_path, json_path


def load_tissue_mask_bundle(
    filepath: Union[str, Path],
    *,
    simplify_tolerance: float = 1.5,
) -> Dict[str, Any]:
    """Load editable tissue mask polygons from a ``.json`` sidecar or ``.tif``/``.tiff`` mask."""
    path = Path(filepath)
    is_json = path.suffix.lower() == ".json"
    sibling_json = path.with_suffix(".json")

    json_path: Optional[Path] = None
    tiff_path: Optional[Path] = None
    if is_json:
        if not path.is_file():
            raise FileNotFoundError(f"Tissue mask JSON file not found: {path}")
        json_path = path
        for cand in (path.with_suffix(".tiff"), path.with_suffix(".tif")):
            if cand.is_file():
                tiff_path = cand
                break
    else:
        if path.is_file():
            tiff_path = path
        if sibling_json.is_file():
            json_path = sibling_json
        elif tiff_path is None:
            raise FileNotFoundError(f"Tissue mask file not found: {path}")

    if json_path is not None:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        sample_name = payload.get("sample_name") if isinstance(payload, dict) else None
        raw_mpp = payload.get("microns_per_pixel") if isinstance(payload, dict) else None
        mpp = float(raw_mpp) if raw_mpp is not None else None
        raw_shape = payload.get("shape_hw") if isinstance(payload, dict) else None
        shape_hw: Optional[Tuple[int, int]] = (
            (int(raw_shape[0]), int(raw_shape[1]))
            if isinstance(raw_shape, (list, tuple)) and len(raw_shape) >= 2
            else None
        )
        extra_meta = dict(payload.get("metadata") or {}) if isinstance(payload, dict) else {}

        rois: List[ROISpec] = []
        if isinstance(payload, dict) and "inclusion_polygons" in payload:
            incl_polys = _normalize_polygon_list(payload.get("inclusion_polygons"))
            excl_polys = _normalize_polygon_list(payload.get("exclusion_polygons"))
            roi_items = payload.get("rois")
            if isinstance(roi_items, list) and roi_items:
                for idx, item in enumerate(roi_items):
                    if not isinstance(item, dict):
                        continue
                    item_mpp = item.get("microns_per_pixel", mpp)
                    rois.append(
                        ROISpec(
                            name=str(item.get("name", f"ROI_{idx + 1}")),
                            sample=item.get("sample", sample_name),
                            inclusion_polygons=item.get("inclusion_polygons", []),
                            exclusion_polygons=item.get("exclusion_polygons", []),
                            microns_per_pixel=float(item_mpp) if item_mpp is not None else None,
                        )
                    )
            elif incl_polys:
                rois.append(
                    ROISpec(
                        name=f"{sample_name} Tissue Mask" if sample_name else "Tissue Mask",
                        sample=sample_name,
                        inclusion_polygons=incl_polys,
                        exclusion_polygons=excl_polys,
                        microns_per_pixel=mpp,
                    )
                )
        else:
            items = (
                payload.get("rois", [])
                if isinstance(payload, dict) and "rois" in payload
                else (payload if isinstance(payload, list) else [])
            )
            incl_polys = []
            excl_polys = []
            for idx, item in enumerate(items):
                if not isinstance(item, dict):
                    continue
                item_mpp = item.get("microns_per_pixel", mpp)
                roi_spec = ROISpec(
                    name=str(item.get("name", f"ROI_{idx + 1}")),
                    sample=item.get("sample", sample_name),
                    inclusion_polygons=item.get("inclusion_polygons", []),
                    exclusion_polygons=item.get("exclusion_polygons", []),
                    microns_per_pixel=float(item_mpp) if item_mpp is not None else None,
                )
                rois.append(roi_spec)
                incl_polys.extend(roi_spec.inclusion_polygons)
                excl_polys.extend(roi_spec.exclusion_polygons)

        mask_arr: Optional[np.ndarray] = None
        if tiff_path is not None and tiff_path.is_file():
            raw_mask = tifffile.imread(str(tiff_path))
            mask_arr = _coerce_2d_binary_mask(raw_mask).astype(np.uint8)
            if shape_hw is None:
                shape_hw = (int(mask_arr.shape[0]), int(mask_arr.shape[1]))
        elif shape_hw is not None and shape_hw[0] > 0 and shape_hw[1] > 0:
            mask_arr = rasterize_roi_polygons_to_mask(shape_hw, incl_polys, excl_polys)

        return {
            "source": "json",
            "filepath": str(path),
            "json_path": str(json_path),
            "tiff_path": str(tiff_path) if tiff_path is not None else None,
            "sample_name": sample_name,
            "microns_per_pixel": mpp,
            "shape_hw": shape_hw,
            "inclusion_polygons": incl_polys,
            "exclusion_polygons": excl_polys,
            "rois": rois,
            "mask": mask_arr,
            "metadata": extra_meta,
        }

    assert tiff_path is not None
    raw_mask = tifffile.imread(str(tiff_path))
    mask_u8 = _coerce_2d_binary_mask(raw_mask).astype(np.uint8)
    incl_polys, excl_polys = generate_mask_roi_polygons(
        mask_u8,
        simplify_tolerance=simplify_tolerance,
    )
    rois = (
        [
            ROISpec(
                name=f"{tiff_path.stem} Tissue Mask",
                sample=None,
                inclusion_polygons=incl_polys,
                exclusion_polygons=excl_polys,
                microns_per_pixel=None,
            )
        ]
        if incl_polys
        else []
    )
    return {
        "source": "tiff",
        "filepath": str(path),
        "json_path": None,
        "tiff_path": str(tiff_path),
        "sample_name": None,
        "microns_per_pixel": None,
        "shape_hw": (int(mask_u8.shape[0]), int(mask_u8.shape[1])),
        "inclusion_polygons": incl_polys,
        "exclusion_polygons": excl_polys,
        "rois": rois,
        "mask": mask_u8,
        "metadata": {},
    }


def _resolve_density_unit(unit: str) -> Tuple[str, float]:
    """Return ``(display_label, scale_from_mm2_factor)`` for a density unit string."""
    key = str(unit).strip().lower()
    if key not in _UNIT_SPECS:
        raise ValueError(
            f"Unsupported density unit {unit!r}. Expected one of "
            "('mm2', '10^4 um2', 'um2', '1e6_px2', '1e4_px2', 'px2')."
        )
    return _UNIT_SPECS[key]


def _density_from_area(count: Union[int, float], area_um2: float, unit_key: str) -> float:
    """Convert raw count and area (``um2``, or ``px2`` when uncalibrated) to density (NaN if <= 0 or non-finite)."""
    if not np.isfinite(area_um2) or area_um2 <= 0.0:
        return float(np.nan)
    label, factor = _resolve_density_unit(unit_key)
    if label in ("cells/mm²", "cells/10^6 px²"):
        return float(count) / (float(area_um2) / 1_000_000.0)
    if label in ("cells/10^4 µm²", "cells/10^4 px²"):
        return float(count) / (float(area_um2) / 10_000.0)
    if label in ("cells/µm²", "cells/px²"):
        return float(count) / float(area_um2)
    return (float(count) / (float(area_um2) / 1_000_000.0)) * factor


def _aggregate_sample_density_rows(
    df_sub: pd.DataFrame,
    unit_key: Optional[str] = None,
) -> pd.DataFrame:
    """Aggregate multi-ROI replicates to area-conserving sample densities ``sum(Count) / sum(Area)``."""
    if df_sub.empty:
        return pd.DataFrame(columns=[COL_SAMPLE, "Group", "Density", "Count", "Area_um2"])

    group_keys = [c for c in ("Group", COL_SAMPLE) if c in df_sub.columns]
    if COL_SAMPLE not in group_keys:
        return df_sub.copy()

    rows: List[Dict[str, Any]] = []
    for keys, grp_df in df_sub.groupby(group_keys, observed=True, sort=False):
        if len(group_keys) == 2:
            grp_val, sample_val = keys
        else:
            sample_val = keys[0] if isinstance(keys, tuple) else keys
            grp_val = grp_df["Group"].iloc[0] if "Group" in grp_df.columns else "All"

        areas = pd.to_numeric(grp_df["Area_um2"], errors="coerce").to_numpy(dtype=float)
        counts = pd.to_numeric(grp_df["Count"], errors="coerce").to_numpy(dtype=float)
        densities = pd.to_numeric(grp_df["Density"], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(areas) & (areas > 0.0) & np.isfinite(counts) & np.isfinite(densities)
        if not np.any(valid):
            continue

        total_area = float(np.sum(areas[valid]))
        total_count = float(np.sum(counts[valid]))
        resolved_unit = unit_key
        if (
            resolved_unit is None
            and "Unit" in grp_df.columns
            and grp_df["Unit"].notna().any()
        ):
            cand = str(grp_df["Unit"].dropna().iloc[0]).strip().lower()
            if cand in _UNIT_SPECS:
                resolved_unit = cand

        if resolved_unit is not None:
            agg_density = _density_from_area(total_count, total_area, resolved_unit)
        else:
            agg_density = float(np.sum(areas[valid] * densities[valid]) / total_area)

        if not np.isfinite(agg_density):
            continue
        rows.append(
            {
                COL_SAMPLE: sample_val,
                "Group": grp_val,
                "Count": total_count,
                "Area_um2": total_area,
                "Density": agg_density,
            }
        )
    return pd.DataFrame(rows)


def aggregate_sample_densities_by_type(
    replicates_df: pd.DataFrame,
    unit_key: Optional[str] = None,
) -> pd.DataFrame:
    """Aggregate multi-ROI density replicates to area-weighted sample rows per cell type."""
    if replicates_df is None or replicates_df.empty:
        return pd.DataFrame(
            columns=[COL_SAMPLE, "Group", "cell_type", "Count", "Area_um2", "Density"]
        )
    if "cell_type" not in replicates_df.columns:
        agg = _aggregate_sample_density_rows(replicates_df, unit_key=unit_key)
        return agg

    frames: List[pd.DataFrame] = []
    for ct, sub_rep in replicates_df.groupby("cell_type", observed=True, sort=False):
        agg = _aggregate_sample_density_rows(sub_rep, unit_key=unit_key)
        if agg.empty:
            continue
        agg["cell_type"] = str(ct)
        frames.append(agg)
    if not frames:
        return pd.DataFrame(
            columns=[COL_SAMPLE, "Group", "cell_type", "Count", "Area_um2", "Density"]
        )
    return pd.concat(frames, ignore_index=True)


def _build_normalized_sample_lookup(
    mapping: Optional[Dict[str, Any]],
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """Build exact and unambiguous ``normalize_sample_id`` fallback lookup maps."""
    if mapping is None:
        return None, {}
    exact: Dict[str, Any] = {str(k): v for k, v in mapping.items()}
    buckets: Dict[str, List[Any]] = {}
    for k, v in exact.items():
        nid = normalize_sample_id(k)
        if nid:
            buckets.setdefault(nid, []).append(v)
    norm_unique: Dict[str, Any] = {
        nid: vals[0] for nid, vals in buckets.items() if len(vals) == 1
    }
    return exact, norm_unique


def _resolve_sample_lookup_value(
    sample_name: str,
    exact: Optional[Dict[str, Any]],
    norm_unique: Dict[str, Any],
    default: Any = None,
) -> Tuple[bool, Any]:
    """Resolve ``sample_name`` by exact key first, then unambiguous normalized sample ID."""
    if exact is None:
        return False, default
    key = str(sample_name)
    if key in exact:
        return True, exact[key]
    nid = normalize_sample_id(key)
    if nid and nid in norm_unique:
        return True, norm_unique[nid]
    return False, default


def _resolve_sample_and_type_columns(
    df: Union[pd.DataFrame, Any],
    cell_type_col: str,
    sample_col: Optional[str],
) -> Tuple[pd.DataFrame, str, str]:
    """Canonicalize DataFrame or AnnData and resolve sample and phenotype column names."""
    coerced = _coerce_analyzer_df(df)
    work = ensure_canonical_dataframe(coerced, default_sample="Sample_1")
    s_col = sample_col if (sample_col is not None and sample_col in work.columns) else None
    if s_col is None:
        s_col = find_sample_column(work) or COL_SAMPLE
    if s_col != COL_SAMPLE:
        work[COL_SAMPLE] = work[s_col].astype(object).fillna("Sample_1").astype(str)

    if cell_type_col in work.columns:
        ct_col = cell_type_col
    elif COL_CELL_TYPE in work.columns:
        ct_col = COL_CELL_TYPE
    else:
        raise KeyError(f"Cell type column {cell_type_col!r} not found in DataFrame.")

    if isinstance(work[ct_col].dtype, pd.CategoricalDtype):
        work[ct_col] = work[ct_col].astype(object).fillna("Unassigned").astype(str)
    else:
        work[ct_col] = work[ct_col].fillna("Unassigned").astype(str)
    if isinstance(work[COL_SAMPLE].dtype, pd.CategoricalDtype):
        work[COL_SAMPLE] = work[COL_SAMPLE].astype(object).fillna("Sample_1").astype(str)
    else:
        work[COL_SAMPLE] = work[COL_SAMPLE].fillna("Sample_1").astype(str)
    return work, COL_SAMPLE, ct_col


def _compute_group_stats_table(
    replicates_df: pd.DataFrame,
    value_col: str,
    categories: Sequence[str],
    group_map: Optional[Dict[str, str]],
    stat_test: str,
    p_adjust: str,
    *,
    include_all_cells: bool = False,
) -> pd.DataFrame:
    """Run sample-aggregated group comparisons across categories with FDR adjustment."""
    if replicates_df.empty or not group_map:
        return pd.DataFrame(columns=_STATS_COLUMNS)

    mapped_groups = {str(v) for v in group_map.values() if v is not None and str(v).strip()}
    if len(mapped_groups) < 2:
        return pd.DataFrame(columns=_STATS_COLUMNS)

    valid_rep = replicates_df[replicates_df["Group"].isin(mapped_groups)]
    if valid_rep["Group"].nunique() < 2:
        return pd.DataFrame(columns=_STATS_COLUMNS)

    test_targets = (["All Cells"] if include_all_cells else []) + list(categories)
    all_rows: List[Dict[str, Any]] = []
    per_type_indices: List[int] = []

    for cat in test_targets:
        sub = valid_rep[valid_rep["cell_type"] == cat]
        if sub["Group"].nunique() < 2:
            continue
        sub_input = sub
        if (
            value_col == "Density"
            and "Area_um2" in sub.columns
            and "Count" in sub.columns
        ):
            sub_input = _aggregate_sample_density_rows(sub)
            if sub_input.empty or sub_input["Group"].nunique() < 2:
                continue
        res_list = run_group_comparison(
            sub_input,
            value_col=value_col,
            group_col="Group",
            sample_col=COL_SAMPLE,
            aggregate_by_sample=True,
            test=stat_test,
            correction=p_adjust,
        )
        for item in res_list:
            row = item.to_dict()
            row["cell_type"] = cat
            if cat != "All Cells":
                per_type_indices.append(len(all_rows))
            all_rows.append(row)

    if not all_rows:
        return pd.DataFrame(columns=_STATS_COLUMNS)

    if len(per_type_indices) > 1 and p_adjust.lower().strip() != "tukey":
        raw_ps = [all_rows[idx]["p_value"] for idx in per_type_indices]
        adj_qs = adjust_p_values(raw_ps, method=p_adjust)
        for idx, q_val in zip(per_type_indices, adj_qs):
            q_clean = float(q_val) if np.isfinite(q_val) else 1.0
            all_rows[idx]["q_value"] = q_clean
            all_rows[idx]["significant"] = bool(q_clean < 0.05)
            all_rows[idx]["significance_label"] = format_significance(q_clean, mode="stars")

    stats_df = pd.DataFrame(all_rows)
    ordered_cols = [c for c in _STATS_COLUMNS if c in stats_df.columns]
    extra_cols = [c for c in stats_df.columns if c not in ordered_cols]
    return stats_df[ordered_cols + extra_cols]


def _auto_sample_area_px(
    sub_df: pd.DataFrame,
    alpha_ratio: float = 0.3,
) -> Tuple[float, str]:
    """Estimate tissue area in px² via multi-island concave hull, returning NaN for <3 non-collinear cells."""
    if COL_X in sub_df.columns and COL_Y in sub_df.columns and len(sub_df) >= 3:
        incl_polys, excl_polys = generate_concave_hull_region(sub_df, alpha_ratio=alpha_ratio)
        if incl_polys:
            _, px_area = build_shapely_region(incl_polys, excl_polys)
            if px_area > 0.0:
                return float(px_area), "concave_hull"
    return float(np.nan), "insufficient_cells"


def _extract_preserved_categorical_types(
    df_raw: pd.DataFrame,
    cell_type_col: str,
) -> List[str]:
    """Extract unused categorical phenotype levels before stringification drops them."""
    col_name = (
        cell_type_col
        if cell_type_col in df_raw.columns
        else (COL_CELL_TYPE if COL_CELL_TYPE in df_raw.columns else None)
    )
    if col_name is None:
        return []
    series = df_raw[col_name]
    if not isinstance(series.dtype, pd.CategoricalDtype):
        return []
    cats = [
        str(c).strip()
        for c in series.cat.categories
        if c is not None
        and str(c).strip()
        and str(c).strip().lower() not in {"nan", "none", "<na>", "nat"}
    ]
    if bool(series.isna().any()) and "Unassigned" not in cats:
        cats.append("Unassigned")
    return cats


def compute_cell_density(
    df: Union[pd.DataFrame, Any],
    cell_type_col: str = "cell_type",
    sample_col: Optional[str] = None,
    scale_factor: float = 1.0,
    rois: Optional[Sequence[ROISpec]] = None,
    image_shapes: Optional[Dict[str, Tuple[int, int]]] = None,
    group_map: Optional[Dict[str, str]] = None,
    unit: str = "mm2",
    stat_test: str = "mann_whitney",
    p_adjust: str = "fdr_bh",
    alpha_ratio: float = 0.3,
    area_mode: str = "auto_concave_hull",
) -> DensityResult:
    """Compute calibrated cell densities per ROI/sample, summaries, and cohort statistics.

    Args:
        scale_factor: Micrometers per pixel (``um/px``).
        unit: Output density unit (``mm2``, ``1e4_um2``, ``um2``, ``1e6_px2``, ``1e4_px2``, ``px2``).
        alpha_ratio: Concave-hull alpha ratio used for tissue footprint estimation.
        area_mode: Tissue area policy when *rois* is omitted (``"auto_concave_hull"``
            prioritizes concave hull over ``image_shapes``; ``"image_bounds"`` prioritizes
            ``image_shapes`` over concave hull).
    """
    unit_label, _ = _resolve_density_unit(unit)
    scale = float(scale_factor)
    if scale <= 0.0 or not np.isfinite(scale):
        raise ValueError(f"scale_factor must be positive and finite, got {scale_factor!r}.")

    norm_area_mode = str(area_mode or "auto_concave_hull").strip().lower()
    use_image_bounds = norm_area_mode in {"image_bounds", "image_shape", "bounds"}
    eff_area_mode = "image_bounds" if use_image_bounds else "auto_concave_hull"
    eff_alpha = float(np.clip(float(alpha_ratio), 0.0, 1.0))

    norm_group_map, group_norm_unique = _build_normalized_sample_lookup(group_map)
    exact_shapes_map, shapes_norm_unique = _build_normalized_sample_lookup(image_shapes)

    work_input = _coerce_analyzer_df(df)
    preserved_cats = _extract_preserved_categorical_types(work_input, cell_type_col)
    if work_input.empty and not rois:
        return DensityResult(
            summary_df=pd.DataFrame(),
            replicates_df=pd.DataFrame(),
            roi_areas_df=pd.DataFrame(),
            stats_df=pd.DataFrame(columns=_STATS_COLUMNS),
            cell_types=preserved_cats,
            unit_label=unit_label,
            metadata={
                "scale_factor": scale,
                "unit": unit,
                "unit_label": unit_label,
                "alpha_ratio": eff_alpha,
                "area_mode": eff_area_mode,
                "n_samples": 0,
                "n_rois": 0,
                "n_cells": 0,
            },
        )

    work, s_col, ct_col = _resolve_sample_and_type_columns(work_input, cell_type_col, sample_col)
    observed_types = [str(c) for c in work[ct_col].unique().tolist() if str(c).strip()]
    cell_types = sorted(set(observed_types) | set(preserved_cats))
    samples = list(dict.fromkeys(work[s_col].tolist()))

    def _resolve_group(sample_name: str) -> str:
        if norm_group_map is None:
            return "All"
        _, grp_val = _resolve_sample_lookup_value(
            sample_name, norm_group_map, group_norm_unique, default="Unassigned"
        )
        return str(grp_val)

    roi_units: List[Tuple[str, str, pd.DataFrame, float, float, float, float, str]] = []
    if rois:
        for roi in rois:
            roi_scale = float(roi.microns_per_pixel) if roi.microns_per_pixel is not None else scale
            target_sample = roi.sample
            if target_sample is None and len(samples) == 1:
                target_sample = samples[0]

            filtered, area_um2, area_mm2 = compute_polygon_area_and_filter(
                work,
                roi.inclusion_polygons,
                roi.exclusion_polygons,
                scale_factor=roi_scale,
                sample_col=s_col,
                sample_name=target_sample,
            )
            if target_sample is not None:
                sample_label = str(target_sample)
            elif not filtered.empty and filtered[s_col].nunique() == 1:
                sample_label = str(filtered[s_col].iloc[0])
            else:
                sample_label = roi.name
            pixel_area = area_um2 / (roi_scale ** 2)
            roi_units.append(
                (
                    sample_label,
                    roi.name,
                    filtered,
                    pixel_area,
                    area_um2,
                    area_mm2,
                    roi_scale,
                    "roi_polygon",
                )
            )
    else:
        raw_samples: List[Tuple[str, pd.DataFrame, float, str]] = []
        valid_cohort_px: List[float] = []
        for sample_name in samples:
            sub = work[work[s_col] == sample_name]
            found_shape, shape_val = _resolve_sample_lookup_value(
                sample_name, exact_shapes_map, shapes_norm_unique
            )
            has_shape = bool(
                found_shape
                and shape_val is not None
                and len(shape_val) >= 2
                and float(shape_val[0]) > 0.0
                and float(shape_val[1]) > 0.0
            )
            shape_px = float(shape_val[0]) * float(shape_val[1]) if has_shape and shape_val is not None else float(np.nan)

            if eff_area_mode == "image_bounds":
                if has_shape:
                    pixel_area = shape_px
                    area_source = "image_shape"
                else:
                    pixel_area, area_source = _auto_sample_area_px(sub, alpha_ratio=eff_alpha)
            else:
                pixel_area, area_source = _auto_sample_area_px(sub, alpha_ratio=eff_alpha)
                if (not np.isfinite(pixel_area) or pixel_area <= 0.0) and has_shape:
                    pixel_area = shape_px
                    area_source = "image_shape_fallback"

            if np.isfinite(pixel_area) and pixel_area > 0.0:
                valid_cohort_px.append(float(pixel_area))
            raw_samples.append((sample_name, sub, float(pixel_area), area_source))

        cohort_median_px = float(np.median(valid_cohort_px)) if valid_cohort_px else float(np.nan)
        for sample_name, sub, pixel_area, area_source in raw_samples:
            if (not np.isfinite(pixel_area) or pixel_area <= 0.0) and np.isfinite(cohort_median_px):
                pixel_area = cohort_median_px
                area_source = "cohort_median_fallback"
            area_um2 = float(pixel_area) * (scale ** 2)
            area_mm2 = area_um2 / 1_000_000.0
            roi_units.append(
                (
                    sample_name,
                    "Whole Sample",
                    sub,
                    pixel_area,
                    area_um2,
                    area_mm2,
                    scale,
                    area_source,
                )
            )

    area_rows: List[Dict[str, Any]] = []
    rep_rows: List[Dict[str, Any]] = []
    for sample_name, roi_name, sub_df, px_area, area_um2, area_mm2, r_scale, source in roi_units:
        grp = _resolve_group(sample_name)
        total_cells = int(len(sub_df))
        area_rows.append(
            {
                "Sample": sample_name,
                COL_SAMPLE: sample_name,
                "ROI": roi_name,
                "Group": grp,
                "Total_Cells": total_cells,
                "Pixel_Area": float(px_area),
                "Area_um2": float(area_um2),
                "Area_mm2": float(area_mm2),
                "Scale_um_per_px": float(r_scale),
                "Area_Source": source,
            }
        )

        counts_by_type = sub_df[ct_col].value_counts().to_dict() if total_cells > 0 else {}
        rep_rows.append(
            {
                COL_SAMPLE: sample_name,
                "Sample": sample_name,
                "ROI": roi_name,
                "Group": grp,
                "cell_type": "All Cells",
                "Count": total_cells,
                "Area_um2": float(area_um2),
                "Area_mm2": float(area_mm2),
                "Density": _density_from_area(total_cells, area_um2, unit),
                "Unit": unit_label,
            }
        )
        for ct in cell_types:
            cnt = int(counts_by_type.get(ct, 0))
            rep_rows.append(
                {
                    COL_SAMPLE: sample_name,
                    "Sample": sample_name,
                    "ROI": roi_name,
                    "Group": grp,
                    "cell_type": ct,
                    "Count": cnt,
                    "Area_um2": float(area_um2),
                    "Area_mm2": float(area_mm2),
                    "Density": _density_from_area(cnt, area_um2, unit),
                    "Unit": unit_label,
                }
            )

    roi_areas_df = pd.DataFrame(area_rows)
    replicates_df = pd.DataFrame(rep_rows)

    summary_rows: List[Dict[str, Any]] = []
    if not replicates_df.empty:
        all_cats = ["All Cells"] + cell_types
        groups_order = list(dict.fromkeys(replicates_df["Group"].tolist()))
        for grp in groups_order:
            for ct in all_cats:
                sub_rep = replicates_df[
                    (replicates_df["Group"] == grp) & (replicates_df["cell_type"] == ct)
                ]
                if sub_rep.empty:
                    continue
                finite_rep = sub_rep[
                    np.isfinite(pd.to_numeric(sub_rep["Density"], errors="coerce").to_numpy(dtype=float))
                ]
                if finite_rep.empty:
                    continue
                sample_agg = _aggregate_sample_density_rows(finite_rep, unit_key=unit)
                if sample_agg.empty:
                    continue
                vals = sample_agg["Density"].to_numpy(dtype=float)
                vals = vals[np.isfinite(vals)]
                n_samples = int(len(vals))
                if n_samples == 0:
                    continue
                sd_val = float(np.std(vals, ddof=1)) if n_samples > 1 else 0.0
                sem_val = sd_val / float(np.sqrt(n_samples)) if n_samples > 0 else 0.0
                q25, q75 = np.percentile(vals, [25.0, 75.0])
                summary_rows.append(
                    {
                        "Group": grp,
                        "cell_type": ct,
                        "N_Samples": n_samples,
                        "N_ROIs": int(len(finite_rep)),
                        "Total_Cells": int(finite_rep["Count"].sum()),
                        "Mean_Count": float(sample_agg["Count"].mean()),
                        "Mean_Density": float(np.mean(vals)),
                        "SD_Density": sd_val,
                        "SEM_Density": sem_val,
                        "Median_Density": float(np.median(vals)),
                        "IQR_Density": float(q75 - q25),
                        "Min_Density": float(np.min(vals)),
                        "Max_Density": float(np.max(vals)),
                        "Unit": unit_label,
                    }
                )
    summary_df = pd.DataFrame(summary_rows)

    stats_df = _compute_group_stats_table(
        replicates_df=replicates_df,
        value_col="Density",
        categories=cell_types,
        group_map=norm_group_map,
        stat_test=stat_test,
        p_adjust=p_adjust,
        include_all_cells=True,
    )

    return DensityResult(
        summary_df=summary_df,
        replicates_df=replicates_df,
        roi_areas_df=roi_areas_df,
        stats_df=stats_df,
        cell_types=cell_types,
        unit_label=unit_label,
        metadata={
            "scale_factor": scale,
            "unit": unit,
            "unit_label": unit_label,
            "alpha_ratio": eff_alpha,
            "area_mode": eff_area_mode,
            "stat_test": stat_test,
            "p_adjust": p_adjust,
            "n_samples": int(roi_areas_df[COL_SAMPLE].nunique()) if not roi_areas_df.empty else 0,
            "n_rois": int(len(roi_areas_df)),
            "n_cells": int(len(work)),
            "cell_type_col": ct_col,
            "sample_col": s_col,
            "has_groups": bool(not stats_df.empty),
        },
    )


__all__ = [
    "ROISpec",
    "DensityResult",
    "aggregate_sample_densities_by_type",
    "build_shapely_region",
    "compute_polygon_area_and_filter",
    "generate_concave_hull_polygon",
    "generate_concave_hull_region",
    "generate_mask_roi_polygons",
    "generate_intensity_tissue_mask_and_polygons",
    "generate_intensity_tissue_polygons",
    "rasterize_roi_polygons_to_mask",
    "save_tissue_mask_bundle",
    "load_tissue_mask_bundle",
    "compute_cell_density",
]
