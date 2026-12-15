"""Tissue boundary segmentation, convex hull extraction, and polygonal area computation.

- Validates/normalizes ``Pos_X`` and ``Pos_Y`` coordinates
- Computes convex-hull boundary masks, Shoelace edits, and artifact-viable areas
"""
from __future__ import annotations

from typing import Any, List, Tuple

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull, QhullError
from skimage.draw import polygon
from skimage.measure import grid_points_in_poly

from iris_common.schema import X_COORD_ALIASES, Y_COORD_ALIASES


def _resolve_coord_column(df: pd.DataFrame, aliases: Tuple[str, ...]) -> str | None:
    """Resolve the first matching coordinate column from ordered schema aliases."""
    for alias in aliases:
        if alias in df.columns:
            return alias
    lower_map = {str(col).strip().lower(): str(col) for col in df.columns}
    for alias in aliases:
        matched = lower_map.get(alias.lower())
        if matched is not None:
            return matched
    return None


def ensure_spatial_coordinates(df: pd.DataFrame) -> Tuple[str, str]:
    """Ensure canonical ``'Pos_X'`` and ``'Pos_Y'`` columns exist on *df*, returning both names."""
    if "Pos_X" in df.columns and "Pos_Y" in df.columns:
        return "Pos_X", "Pos_Y"

    x_col = _resolve_coord_column(df, X_COORD_ALIASES)
    y_col = _resolve_coord_column(df, Y_COORD_ALIASES)

    if x_col is None or y_col is None:
        raise ValueError("DataFrame missing spatial coordinate columns ('Pos_X', 'Pos_Y').")

    if "Pos_X" not in df.columns:
        df["Pos_X"] = df[x_col]
    if "Pos_Y" not in df.columns:
        df["Pos_Y"] = df[y_col]

    return "Pos_X", "Pos_Y"


def compute_tissue_boundary_mask(
    df: pd.DataFrame,
    mask_shape: Tuple[int, int],
    scale_factor: float = 1.0,
    calibrated: bool | None = None,
    microns_per_pixel: float | None = None,
) -> Tuple[np.ndarray, np.ndarray, float, str]:
    """Compute a 2D convex-hull tissue mask, returning ``(vertices, mask, area, area_text)``."""
    if len(df) < 3:
        raise ValueError("Convex hull generation requires at least 3 cell coordinates.")

    ensure_spatial_coordinates(df)
    points = df[["Pos_Y", "Pos_X"]].dropna().values
    if len(points) < 3:
        raise ValueError("Convex hull requires at least 3 non-NaN coordinate points.")

    try:
        hull = ConvexHull(points)
    except QhullError as exc:
        raise ValueError(
            f"Convex hull generation failed for collinear or degenerate points: {exc}"
        ) from exc
    hull_vertices = points[hull.vertices]

    if len(mask_shape) > 2:
        mask_shape = (mask_shape[-2], mask_shape[-1])
    h, w = int(mask_shape[0]), int(mask_shape[1])
    if h <= 0 or w <= 0:
        raise ValueError(f"mask_shape dimensions must be positive, got {mask_shape}.")

    tissue_mask = np.zeros((h, w), dtype=np.uint8)
    rr, cc = polygon(hull_vertices[:, 0], hull_vertices[:, 1], shape=(h, w))
    tissue_mask[rr, cc] = 1

    pixel_count = float(np.sum(tissue_mask))
    area_value, area_text = _format_area_output(
        pixel_count,
        scale_factor,
        calibrated=calibrated,
        microns_per_pixel=microns_per_pixel,
    )

    return hull_vertices, tissue_mask, area_value, area_text


def _format_area_output(
    pixel_count: float,
    scale_factor: float,
    calibrated: bool | None = None,
    microns_per_pixel: float | None = None,
) -> Tuple[float, str]:
    """Format area value and unit string consistently across geometry helpers."""
    if microns_per_pixel is not None:
        scale = float(microns_per_pixel)
        is_cal = (scale > 0.0) if calibrated is None else bool(calibrated)
    else:
        scale = float(scale_factor)
        is_cal = (scale != 1.0) if calibrated is None else bool(calibrated)
    if is_cal:
        physical_area = float(pixel_count) * (scale ** 2)
        return physical_area, f"{physical_area:.2f} µm²"
    px_val = float(pixel_count)
    return px_val, f"{int(round(px_val))} px²"


def recompute_area_from_vertices(
    vertices: np.ndarray,
    mask_shape: Tuple[int, int],
    scale_factor: float = 1.0,
    calibrated: bool | None = None,
    microns_per_pixel: float | None = None,
) -> Tuple[float, str]:
    """Recalculate boundary area via O(N) Shoelace evaluation, returning ``(area, text)``."""
    if vertices is None or len(vertices) < 3:
        return 0.0, "--"

    verts = np.asarray(vertices, dtype=np.float64)
    if verts.ndim != 2 or verts.shape[0] < 3 or verts.shape[1] < 2:
        return 0.0, "--"

    # Shoelace formula for polygonal area: 0.5 * |sum(x_i * y_{i+1} - x_{i+1} * y_i)|
    y = verts[:, -2]
    x = verts[:, -1]
    pixel_count = 0.5 * float(np.abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))
    return _format_area_output(
        pixel_count,
        scale_factor,
        calibrated=calibrated,
        microns_per_pixel=microns_per_pixel,
    )


def _normalize_polygon_list(polygons: Any) -> List[np.ndarray]:
    """Normalize a single polygon array or collection of polygons into ``(N, 2)`` arrays."""
    if polygons is None:
        return []
    if isinstance(polygons, np.ndarray):
        arr = np.asarray(polygons, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[0] >= 3 and arr.shape[1] >= 2:
            return [arr[:, -2:]]
        if arr.ndim == 3 and arr.shape[1] >= 3 and arr.shape[2] >= 2:
            return [np.asarray(p[:, -2:], dtype=np.float64) for p in arr]
        return []
    out: List[np.ndarray] = []
    try:
        seq = list(polygons)
    except TypeError:
        return []
    # Distinguish a flat coordinate list ``[[y, x], ...]`` from a list of polygons
    if seq and not isinstance(seq[0], np.ndarray):
        try:
            first_len = len(seq[0])
        except TypeError:
            first_len = 0
        if first_len >= 2:
            try:
                maybe_arr = np.asarray(seq, dtype=np.float64)
                if maybe_arr.ndim == 2 and maybe_arr.shape[0] >= 3 and maybe_arr.shape[1] >= 2:
                    return [maybe_arr[:, -2:]]
            except (TypeError, ValueError):
                pass
    for item in seq:
        if item is None:
            continue
        arr = np.asarray(item, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[0] >= 3 and arr.shape[1] >= 2:
            out.append(arr[:, -2:])
    return out


def _to_valid_shapely_union(poly_arrays: List[np.ndarray]):
    """Build a valid union geometry from ``(N, 2)`` coordinate arrays."""
    from shapely.geometry import Polygon as ShapelyPolygon
    from shapely.ops import unary_union

    geoms = []
    for coords in poly_arrays:
        if coords.shape[0] < 3:
            continue
        geom = ShapelyPolygon([(float(pt[0]), float(pt[1])) for pt in coords])
        if not geom.is_valid:
            geom = geom.buffer(0)
        if not geom.is_empty and geom.area > 0.0:
            geoms.append(geom)
    if not geoms:
        return None
    merged = unary_union(geoms)
    if merged.is_empty or merged.area <= 0.0:
        return None
    return merged


def _iter_shapely_polygons(geom):
    """Yield non-empty individual Shapely polygons from *geom*."""
    from shapely.geometry import Polygon as ShapelyPolygon

    if geom is None or geom.is_empty:
        return
    if isinstance(geom, ShapelyPolygon):
        if geom.area > 0.0:
            yield geom
        return
    for sub in getattr(geom, "geoms", ()):
        yield from _iter_shapely_polygons(sub)


def _rasterize_geom_pixel_centers(geom, r0: int, c0: int, sub_h: int, sub_w: int) -> np.ndarray:
    """Rasterize polygon(s) at pixel centers ``(r + 0.5, c + 0.5)`` on a cropped box."""
    mask = np.zeros((sub_h, sub_w), dtype=bool)
    offset = np.array([float(r0) + 0.5, float(c0) + 0.5], dtype=np.float64)
    for poly in _iter_shapely_polygons(geom):
        ext_coords = np.asarray(poly.exterior.coords, dtype=np.float64)[:, :2]
        if ext_coords.shape[0] < 3:
            continue
        sub_mask = grid_points_in_poly((sub_h, sub_w), ext_coords - offset)
        for interior in poly.interiors:
            hole_coords = np.asarray(interior.coords, dtype=np.float64)[:, :2]
            if hole_coords.shape[0] >= 3:
                sub_mask &= ~grid_points_in_poly((sub_h, sub_w), hole_coords - offset)
        mask |= sub_mask
    return mask


def compute_total_viable_area_px(
    polygons: Any,
    mask_shape: Tuple[int, int],
    exclusion_mask: np.ndarray | None = None,
    exclusion_polygons: Any = None,
) -> Tuple[float, float, float]:
    """Compute unified viable tissue area in pixels across inclusion/exclusion geometry.

    Unions arbitrary inclusion polygons cleanly, subtracts optional vector
    *exclusion_polygons* analytically via Shapely, and intersects only the
    bounding box against optional raster *exclusion_mask* using pixel-center
    containment so continuous Shoelace area and pixel masks match identically.

    Returns ``(viable_px, total_px, excluded_px)``.
    """
    inc_list = _normalize_polygon_list(polygons)
    if not inc_list:
        return 0.0, 0.0, 0.0

    if len(mask_shape) > 2:
        h, w = int(mask_shape[-2]), int(mask_shape[-1])
    else:
        h, w = int(mask_shape[0]), int(mask_shape[1])
    if h <= 0 or w <= 0:
        return 0.0, 0.0, 0.0

    inc_geom = _to_valid_shapely_union(inc_list)
    if inc_geom is None:
        return 0.0, 0.0, 0.0
    total_px = float(inc_geom.area)

    viable_geom = inc_geom
    excl_list = _normalize_polygon_list(exclusion_polygons)
    if excl_list:
        excl_geom = _to_valid_shapely_union(excl_list)
        if excl_geom is not None:
            viable_geom = viable_geom.difference(excl_geom)

    poly_viable_px = 0.0 if viable_geom.is_empty else float(viable_geom.area)
    poly_excluded_px = max(0.0, total_px - poly_viable_px)

    if exclusion_mask is None or poly_viable_px <= 0.0:
        return poly_viable_px, total_px, poly_excluded_px

    excl_shape = getattr(exclusion_mask, "shape", None)
    if excl_shape != (h, w):
        exclusion_mask = np.asarray(exclusion_mask)
        excl_shape = exclusion_mask.shape
    if excl_shape != (h, w):
        raise ValueError(
            f"exclusion_mask shape {excl_shape} does not match mask_shape {(h, w)}."
        )

    min_y, min_x, max_y, max_x = viable_geom.bounds
    r0 = max(0, int(np.floor(min_y)))
    c0 = max(0, int(np.floor(min_x)))
    r1 = min(h, int(np.ceil(max_y)))
    c1 = min(w, int(np.ceil(max_x)))
    if r1 <= r0 or c1 <= c0:
        return poly_viable_px, total_px, poly_excluded_px

    excl_crop = np.asarray(exclusion_mask[r0:r1, c0:c1]) > 0
    if not np.any(excl_crop):
        return poly_viable_px, total_px, poly_excluded_px

    # Narrow further to rows/cols with active exclusion pixels so huge WSIs stay compact
    row_hits = np.flatnonzero(np.any(excl_crop, axis=1))
    col_hits = np.flatnonzero(np.any(excl_crop, axis=0))
    rr0 = int(row_hits[0])
    rr1 = int(row_hits[-1]) + 1
    cc0 = int(col_hits[0])
    cc1 = int(col_hits[-1]) + 1
    er0 = r0 + rr0
    ec0 = c0 + cc0

    viable_crop_mask = _rasterize_geom_pixel_centers(
        viable_geom, er0, ec0, rr1 - rr0, cc1 - cc0
    )
    mask_excluded_px = float(np.count_nonzero(excl_crop[rr0:rr1, cc0:cc1] & viable_crop_mask))
    mask_excluded_px = min(poly_viable_px, mask_excluded_px)
    excluded_px = min(total_px, poly_excluded_px + mask_excluded_px)
    viable_px = max(0.0, total_px - excluded_px)
    return viable_px, total_px, excluded_px


def compute_viable_tissue_area(
    vertices: np.ndarray,
    mask_shape: Tuple[int, int],
    exclusion_mask: np.ndarray | None = None,
    scale_factor: float = 1.0,
    calibrated: bool | None = None,
    microns_per_pixel: float | None = None,
    exclusion_polygons: Any = None,
) -> Tuple[float, str, float]:
    """Compute tissue boundary area minus artifact/exclusion pixels inside the boundary.

    Returns ``(viable_area, viable_text, excluded_area)`` formatted identically to
    ``compute_tissue_boundary_mask`` and ``recompute_area_from_vertices``.
    """
    viable_px, total_px, excluded_px = compute_total_viable_area_px(
        vertices,
        mask_shape,
        exclusion_mask=exclusion_mask,
        exclusion_polygons=exclusion_polygons,
    )
    if total_px <= 0.0:
        return 0.0, "--", 0.0

    viable_area, viable_text = _format_area_output(
        viable_px,
        scale_factor,
        calibrated=calibrated,
        microns_per_pixel=microns_per_pixel,
    )
    excluded_area, _ = _format_area_output(
        excluded_px,
        scale_factor,
        calibrated=calibrated,
        microns_per_pixel=microns_per_pixel,
    )
    return viable_area, viable_text, excluded_area
