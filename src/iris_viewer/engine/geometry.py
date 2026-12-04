"""Tissue boundary segmentation, convex hull extraction, and polygonal area computation.

- Validates/normalizes ``Pos_X`` and ``Pos_Y`` coordinates
- Computes convex-hull boundary masks, Shoelace edits, and artifact-viable areas
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull, QhullError
from skimage.draw import polygon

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
        pixel_count, scale_factor, calibrated=calibrated
    )

    return hull_vertices, tissue_mask, area_value, area_text


def _format_area_output(
    pixel_count: float,
    scale_factor: float,
    calibrated: bool | None = None,
) -> Tuple[float, str]:
    """Format area value and unit string consistently across geometry helpers."""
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
    return _format_area_output(pixel_count, scale_factor, calibrated=calibrated)


def compute_viable_tissue_area(
    vertices: np.ndarray,
    mask_shape: Tuple[int, int],
    exclusion_mask: np.ndarray | None = None,
    scale_factor: float = 1.0,
    calibrated: bool | None = None,
) -> Tuple[float, str, float]:
    """Compute tissue boundary area minus artifact/exclusion pixels inside the boundary.

    Returns ``(viable_area, viable_text, excluded_area)`` formatted identically to
    ``compute_tissue_boundary_mask`` and ``recompute_area_from_vertices``.
    """
    if vertices is None or len(vertices) < 3:
        return 0.0, "--", 0.0

    verts = np.asarray(vertices, dtype=np.float64)
    if verts.ndim != 2 or verts.shape[0] < 3 or verts.shape[1] < 2:
        return 0.0, "--", 0.0
    verts_yx = verts[:, -2:]

    if len(mask_shape) > 2:
        h, w = int(mask_shape[-2]), int(mask_shape[-1])
    else:
        h, w = int(mask_shape[0]), int(mask_shape[1])
    if h <= 0 or w <= 0:
        return 0.0, "--", 0.0

    y = verts_yx[:, 0]
    x = verts_yx[:, 1]
    total_px = 0.5 * float(np.abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))

    if exclusion_mask is None:
        viable_area, viable_text = _format_area_output(
            total_px, scale_factor, calibrated=calibrated
        )
        return viable_area, viable_text, 0.0

    excl = np.asarray(exclusion_mask) > 0
    if excl.shape != (h, w):
        raise ValueError(
            f"exclusion_mask shape {excl.shape} does not match mask_shape {(h, w)}."
        )
    if not np.any(excl):
        viable_area, viable_text = _format_area_output(
            total_px, scale_factor, calibrated=calibrated
        )
        return viable_area, viable_text, 0.0

    rr, cc = polygon(verts_yx[:, 0], verts_yx[:, 1], shape=(h, w))
    if rr.size == 0:
        viable_area, viable_text = _format_area_output(
            total_px, scale_factor, calibrated=calibrated
        )
        return viable_area, viable_text, 0.0

    inclusion_mask = np.zeros((h, w), dtype=bool)
    inclusion_mask[rr, cc] = True
    excluded_px = min(total_px, float(np.count_nonzero(excl & inclusion_mask)))
    viable_px = max(0.0, total_px - excluded_px)
    viable_area, viable_text = _format_area_output(
        viable_px, scale_factor, calibrated=calibrated
    )
    excluded_area, _ = _format_area_output(
        excluded_px, scale_factor, calibrated=calibrated
    )
    return viable_area, viable_text, excluded_area
