"""
IRIS-Viewer Geometry Engine

Algorithms for tissue boundary segmentation, convex hull extraction,
and polygonal area computation.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull
from skimage.draw import polygon


def ensure_spatial_coordinates(df: pd.DataFrame) -> Tuple[str, str]:
    """Validate and ensure canonical 'Pos_X' and 'Pos_Y' spatial coordinates exist on df.

    Adheres strictly to the IRIS canonical spatial column naming standard ('Pos_X', 'Pos_Y').
    If alternative coordinate columns exist in the DataFrame (e.g. 'Centroid_X'/'Centroid_Y',
    'x'/'y', or case variants), they are mapped to 'Pos_X' and 'Pos_Y' in place so that
    all downstream analytics, overlays, and exports use 'Pos_X' and 'Pos_Y'.

    Args:
        df: Input DataFrame containing spatial cell coordinates.

    Returns:
        Tuple[str, str]: ('Pos_X', 'Pos_Y')

    Raises:
        ValueError: If neither ('Pos_X', 'Pos_Y') nor acceptable alternatives are present.
    """
    if "Pos_X" in df.columns and "Pos_Y" in df.columns:
        return "Pos_X", "Pos_Y"

    x_col = next((c for c in ['Pos_X', 'Centroid_X', 'x', 'X'] if c in df.columns), None)
    y_col = next((c for c in ['Pos_Y', 'Centroid_Y', 'y', 'Y'] if c in df.columns), None)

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
    """Compute a 2D convex hull around cell coordinates to delineate tissue boundaries.

    Args:
        df: Table containing spatial cell coordinates (Pos_Y, Pos_X or similar).
        mask_shape: (height, width) of the target mask canvas.
        scale_factor: Physical resolution in micrometers per pixel (µm/px).
        calibrated: Explicit calibration mode; when None, inferred from ``scale_factor != 1.0``.

    Returns:
        Tuple of:
            - hull_vertices: (N, 2) array of hull vertex coordinates in (Y, X) order.
            - tissue_mask: (H, W) uint8 binary rasterized polygon mask.
            - area_value: Calculated tissue area (physical µm² if calibrated, else px²).
            - area_text: Formatted human-readable area string with units.

    Raises:
        ValueError: If fewer than 3 spatial coordinates are present in df.
    """
    if len(df) < 3:
        raise ValueError("Convex hull generation requires at least 3 cell coordinates.")

    ensure_spatial_coordinates(df)
    points = df[["Pos_Y", "Pos_X"]].dropna().values
    if len(points) < 3:
        raise ValueError("Convex hull requires at least 3 non-NaN coordinate points.")

    hull = ConvexHull(points)
    hull_vertices = points[hull.vertices]

    if len(mask_shape) > 2: mask_shape = (mask_shape[-2], mask_shape[-1])

    tissue_mask = np.zeros(mask_shape, dtype=np.uint8)
    clamped_y = np.clip(hull_vertices[:, 0].astype(int), 0, mask_shape[0] - 1)
    clamped_x = np.clip(hull_vertices[:, 1].astype(int), 0, mask_shape[1] - 1)

    rr, cc = polygon(clamped_y, clamped_x, shape=mask_shape)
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
    """Recalculate geometric area when polygon boundary vertices are interactively edited.

    Uses the Shoelace formula for O(N) evaluation, bypassing full-canvas rasterization
    to prevent memory spikes and UI lag on gigapixel images.

    Args:
        vertices: (N, 2) array of vertex coordinates in (Y, X) order.
        mask_shape: (height, width) of the target mask canvas.
        scale_factor: Physical resolution in micrometers per pixel (µm/px).
        calibrated: Explicit calibration mode; when None, inferred from ``scale_factor != 1.0``.

    Returns:
        Tuple of (area_value, area_text).
    """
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

    clamped_y = np.clip(np.round(verts_yx[:, 0]).astype(int), 0, h - 1)
    clamped_x = np.clip(np.round(verts_yx[:, 1]).astype(int), 0, w - 1)
    rr, cc = polygon(clamped_y, clamped_x, shape=(h, w))
    if rr.size == 0:
        viable_area, viable_text = _format_area_output(
            total_px, scale_factor, calibrated=calibrated
        )
        return viable_area, viable_text, 0.0

    excluded_px = min(total_px, float(np.count_nonzero(excl[rr, cc])))
    viable_px = max(0.0, total_px - excluded_px)
    viable_area, viable_text = _format_area_output(
        viable_px, scale_factor, calibrated=calibrated
    )
    excluded_area, _ = _format_area_output(
        excluded_px, scale_factor, calibrated=calibrated
    )
    return viable_area, viable_text, excluded_area
