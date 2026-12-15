"""Interactive inspector widgets for the HITL Ensemble Phenotyping Studio.

Provides:
- ``render_composite_patch``: Multi-channel RGB patch renderer with crisp cell contours.
- ``draw_quantitative_profile_figure``: Single-cell or micro-cluster marker & vote plotter.
- ``QuantitativeProfileWidget``: Reusable quantitative marker & vote profile widget.
- ``PriorMarkerMatrixWidget``: Interactive cell-type by marker prior matrix editor
  (1 = Express, 0 = Exclude, NaN = Ignore) with Excel/CSV IO and gating seeding.
- ``SingleCellEvidenceWidget``: Stage 4 single-cell inspector combining telemetry
  badges, optional multichannel FOV patch crop with cell contours, arcsinh marker
  expression vs Stage 1 calibration thresholds, and base-learner vote breakdown.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Patch
from qtpy.QtCore import Qt, Signal
from qtpy.QtGui import QBrush, QColor
from qtpy.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from scipy.ndimage import binary_dilation, generate_binary_structure
from skimage.measure import find_contours
from skimage.segmentation import find_boundaries

from iris_common.logging import iris_log
from iris_common.widgets.publication_studio import create_safe_navigation_toolbar
from iris_common.widgets.theme import (
    BUTTON_DANGER,
    BUTTON_PRIMARY,
    BUTTON_SECONDARY,
    BUTTON_STUDIO,
    COLOR_CARD_BG,
    COLOR_CARD_BORDER,
    COLOR_DANGER,
    COLOR_INFO,
    COLOR_MUTED,
    COLOR_PRIMARY,
    COLOR_PRIMARY_HOVER,
    COLOR_STUDIO,
    COLOR_STUDIO_BORDER,
    COLOR_TEXT_HEADER,
    COLOR_WARNING,
    COLOR_WELL_BG,
    CONFIDENCE_HIGH_COLOR,
    DEFAULT_CELLTYPE_PALETTE,
    DEFAULT_MARKER_COLORS,
    POPOUT_BUTTON_STYLE,
    create_section_card,
    style_section_header,
)
from iris_phenotyper.hitl_ensemble.config import CONFLICT_VIOLATION_THRESHOLD
from iris_phenotyper.hitl_ensemble.schema_bridge import (
    load_prior_marker_info,
    save_prior_marker_info,
)
from iris_phenotyper.hitl_ensemble.stage1_seeds import _is_already_arcsinh
from iris_viewer.engine.disagreement import compose_multichannel_patch_rgb

_DEFAULT_COFACTOR: float = 5.0


def _extract_cal_is_arcsinh(cal_thresh_df: Optional[pd.DataFrame]) -> Optional[bool]:
    """Extract stored ``is_arcsinh`` boolean flag from *cal_thresh_df* when present."""
    if (
        isinstance(cal_thresh_df, pd.DataFrame)
        and not cal_thresh_df.empty
        and "is_arcsinh" in cal_thresh_df.columns
    ):
        raw_flag = cal_thresh_df["is_arcsinh"].iloc[0]
        if pd.notna(raw_flag):
            if isinstance(raw_flag, str):
                return raw_flag.strip().lower() in ("true", "1", "yes")
            return bool(raw_flag)
    return None

_PRIOR_STYLES: Dict[str, Tuple[str, str, str]] = {
    "ignore": ("Ignore", "#2C313C", "#9AA4B2"),
    "express": ("1", "#1565C0", "#E3F2FD"),
    "exclude": ("0", "#8E2424", "#FFEBEE"),
}

_FALLBACK_CHANNEL_HEX: Tuple[str, ...] = (
    "#448AFF",
    "#00E5FF",
    "#66BB6A",
    "#FFD54F",
    "#FF7043",
    "#CE93D8",
    "#FF80AB",
    "#80CBC4",
)


def _prior_state_key(val: Any) -> str:
    """Normalize a prior cell value to ``'express'``, ``'exclude'``, or ``'ignore'``."""
    if val is None or pd.isna(val):
        return "ignore"
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return "ignore"
    if not np.isfinite(fval) or fval < 0.0:
        return "ignore"
    return "express" if fval >= 0.5 else "exclude"


def _resolve_channel_hex(marker_name: str, ch_idx: int, state: Any = None) -> str:
    """Resolve a clean display hex color for *marker_name*."""
    state_colors = dict(getattr(state, "channel_colors", {}) or {}) if state is not None else {}
    for src_map in (state_colors, DEFAULT_MARKER_COLORS):
        for key in (marker_name, marker_name.upper(), marker_name.lower()):
            spec = src_map.get(key)
            if isinstance(spec, str) and mcolors.is_color_like(spec):
                if spec.lower() in ("gray", "grey"):
                    return "#D8DCE6"
                return mcolors.to_hex(spec)
            if isinstance(spec, str) and spec.lower().startswith("bop "):
                bop_base = spec.split(" ", 1)[1]
                if mcolors.is_color_like(bop_base):
                    return mcolors.to_hex(bop_base)
    return _FALLBACK_CHANNEL_HEX[ch_idx % len(_FALLBACK_CHANNEL_HEX)]


def _extract_first_finite(row: Mapping[str, Any], candidates: Sequence[str]) -> Optional[float]:
    """Return the first finite numeric value from *row* matching *candidates*."""
    for col in candidates:
        if col in row:
            val = row.get(col)
            if val is not None and not pd.isna(val):
                try:
                    fval = float(val)
                except (TypeError, ValueError):
                    continue
                if np.isfinite(fval):
                    return fval
    return None


def extract_positive_cell_id(
    row: Mapping[str, Any],
    candidates: Sequence[str] = (
        "_orig_object_number",
        "ObjectNumber",
        "object_number",
        "cell_id",
    ),
) -> Optional[int]:
    """Return the first finite integer strictly ``> 0`` across *candidates*."""
    for col in candidates:
        if col in row:
            val = row.get(col)
            if val is not None and not isinstance(val, (bool, np.bool_)) and not pd.isna(val):
                try:
                    fval = float(val)
                except (TypeError, ValueError):
                    continue
                if np.isfinite(fval):
                    ival = int(round(fval))
                    if ival > 0:
                        return ival
    return None


def split_compartment_masks(
    mask_arr: Optional[np.ndarray],
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], bool]:
    """Split a 2D or multi-plane mask into ``(whole_cell_2d, nuclear_2d, has_nuclear)``.

    Handles lazy Dask arrays via ``.compute()`` and squeezes singleton dimensions.
    For 3D masks with 2+ planes (``(2, H, W)`` or ``(H, W, 2)``), plane 0 is nuclear,
    plane 1 is cytoplasm, and ``whole_cell = np.where(cyto > 0, cyto, nuc)``.
    For 2D masks, returns ``(mask_2d, None, False)``.
    """
    if mask_arr is None:
        return None, None, False
    raw = mask_arr.compute() if hasattr(mask_arr, "compute") else mask_arr
    m_arr = np.squeeze(np.asarray(raw))
    if m_arr.ndim == 2:
        return m_arr, None, False
    if m_arr.ndim == 3:
        if (
            2 <= m_arr.shape[-1] <= 8
            and m_arr.shape[0] > 4
            and m_arr.shape[1] > 4
            and m_arr.shape[0] > m_arr.shape[-1]
            and m_arr.shape[1] > m_arr.shape[-1]
        ):
            nuc = m_arr[..., 0]
            cyto = m_arr[..., 1]
            whole_cell = np.where(cyto > 0, cyto, nuc)
            return whole_cell, nuc, True
        if m_arr.shape[0] >= 2 and m_arr.shape[1] > 4 and m_arr.shape[2] > 4:
            nuc = m_arr[0]
            cyto = m_arr[1]
            whole_cell = np.where(cyto > 0, cyto, nuc)
            return whole_cell, nuc, True
        if (
            2 <= m_arr.shape[0] <= 8
            and m_arr.shape[1] >= m_arr.shape[0]
            and m_arr.shape[2] >= m_arr.shape[0]
        ):
            nuc = m_arr[0]
            cyto = m_arr[1]
            whole_cell = np.where(cyto > 0, cyto, nuc)
            return whole_cell, nuc, True
        if m_arr.shape[-1] <= 4 and m_arr.shape[0] > 4 and m_arr.shape[1] > 4:
            return m_arr[..., 0], None, False
        return m_arr[0], None, False
    return None, None, False


def combine_whole_cell_mask(mask_arr: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """Combine nuclear + cytoplasm mask planes into a solid 2D whole-cell label array."""
    whole_cell, _nuc, _has_nuc = split_compartment_masks(mask_arr)
    return whole_cell


def _coerce_mask_2d(mask_hw: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """Coerce a 2D or multi-plane segmentation mask array into a whole-cell 2D mask."""
    return combine_whole_cell_mask(mask_hw)


_coerce_patch_mask_2d = _coerce_mask_2d


def _coerce_mask_2d_for_shape(
    mask_hw: Optional[np.ndarray],
    h: int,
    w: int,
) -> Optional[np.ndarray]:
    """Coerce *mask_hw* to a 2D array matching ``(h, w)`` when valid."""
    m_arr = _coerce_mask_2d(mask_hw)
    if m_arr is None or int(m_arr.shape[0]) != int(h) or int(m_arr.shape[1]) != int(w):
        return None
    return m_arr


def resolve_patch_mask_and_target_id(
    mask_hw: Optional[np.ndarray],
    pos_x: float,
    pos_y: float,
    radius: int,
    h: int,
    w: int,
    target_cell_id: Optional[int] = None,
    max_snap_px: float = 6.0,
) -> Tuple[Optional[np.ndarray], int, Tuple[int, int, int, int]]:
    """Slice ``sub_mask`` around ``(pos_x, pos_y)`` and resolve the target instance ID."""
    h_i = max(0, int(h))
    w_i = max(0, int(w))
    r = max(4, int(radius))
    px = int(round(float(pos_x))) if np.isfinite(pos_x) else w_i // 2
    py = int(round(float(pos_y))) if np.isfinite(pos_y) else h_i // 2

    pr0 = max(0, py - r)
    pr1 = min(h_i, py + r + 1)
    pc0 = max(0, px - r)
    pc1 = min(w_i, px + r + 1)
    crop_box = (pr0, pc0, pr1, pc1)

    mask_2d = _coerce_mask_2d_for_shape(mask_hw, h_i, w_i)
    if mask_2d is None or pr1 <= pr0 or pc1 <= pc0:
        return None, -1, crop_box

    sub_mask = np.asarray(mask_2d[pr0:pr1, pc0:pc1])
    cy = min(max(py - pr0, 0), sub_mask.shape[0] - 1)
    cx = min(max(px - pc0, 0), sub_mask.shape[1] - 1)

    center_id = int(sub_mask[cy, cx])
    target_id = -1
    if target_cell_id is not None:
        try:
            cand_id = int(target_cell_id)
        except (TypeError, ValueError):
            cand_id = -1
        if cand_id > 0:
            cand_ys, cand_xs = np.nonzero(sub_mask == cand_id)
            if cand_ys.size > 0:
                if center_id <= 0 or center_id == cand_id:
                    target_id = cand_id
                else:
                    snap_limit = max(float(max_snap_px), 6.0)
                    min_dist2 = float(
                        np.min(
                            (cand_ys.astype(np.float64) - float(cy)) ** 2
                            + (cand_xs.astype(np.float64) - float(cx)) ** 2
                        )
                    )
                    target_id = cand_id if min_dist2 <= snap_limit ** 2 + 1e-9 else center_id

    if target_id <= 0:
        if center_id > 0:
            target_id = center_id
        elif float(max_snap_px) > 0.0:
            snap_r = int(np.ceil(float(max_snap_px)))
            y0 = max(0, cy - snap_r)
            y1 = min(sub_mask.shape[0], cy + snap_r + 1)
            x0 = max(0, cx - snap_r)
            x1 = min(sub_mask.shape[1], cx + snap_r + 1)
            ys_rel, xs_rel = np.nonzero(sub_mask[y0:y1, x0:x1] > 0)
            if ys_rel.size > 0:
                yy = (ys_rel + y0).astype(np.float64)
                xx = (xs_rel + x0).astype(np.float64)
                dist2 = (yy - float(cy)) ** 2 + (xx - float(cx)) ** 2
                min_idx = int(np.argmin(dist2))
                if dist2[min_idx] <= float(max_snap_px) ** 2 + 1e-9:
                    target_id = int(sub_mask[int(yy[min_idx]), int(xx[min_idx])])

    return sub_mask, target_id, crop_box


def extract_patch_contour_polylines(
    sub_mask: Optional[np.ndarray],
    target_id: int,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Extract ``(target_polylines, neighbor_polylines)`` via ``find_contours(..., 0.5)``."""
    target_polylines: List[np.ndarray] = []
    neighbor_polylines: List[np.ndarray] = []
    if sub_mask is None or getattr(sub_mask, "ndim", 0) != 2 or sub_mask.size == 0:
        return target_polylines, neighbor_polylines

    unique_ids = [int(v) for v in np.unique(sub_mask) if v > 0]
    for cid in unique_ids:
        binary = (sub_mask == cid).astype(np.float32)
        contours = find_contours(binary, 0.5)
        is_target = target_id > 0 and cid == int(target_id)
        dest = target_polylines if is_target else neighbor_polylines
        for cnt in contours:
            if cnt.shape[0] >= 2:
                dest.append(cnt)
    return target_polylines, neighbor_polylines


def _normalize_prior_key(state_key: Any) -> str:
    """Coerce string or numeric prior state tokens into ``express``, ``exclude``, or ``ignore``."""
    if isinstance(state_key, str):
        low = state_key.strip().lower()
        if low in ("express", "1", "1.0", "pos", "positive", "+"):
            return "express"
        if low in ("exclude", "0", "0.0", "neg", "negative", "-"):
            return "exclude"
        if low in ("ignore", "nan", "na", "none", ""):
            return "ignore"
    return _prior_state_key(state_key)


def _color_value_to_hex(color_val: Any, fallback_hex: str) -> str:
    """Convert an RGB tuple, hex string, or color name into ``#RRGGBB``."""
    if color_val is None:
        return fallback_hex
    if isinstance(color_val, str):
        cleaned = color_val.strip()
        if mcolors.is_color_like(cleaned):
            return mcolors.to_hex(cleaned)
        return fallback_hex
    if isinstance(color_val, (tuple, list, np.ndarray)) and len(color_val) >= 3:
        vals = [float(color_val[0]), float(color_val[1]), float(color_val[2])]
        if max(vals) > 1.0:
            vals = [v / 255.0 for v in vals]
        vals = [float(np.clip(v, 0.0, 1.0)) for v in vals]
        return mcolors.to_hex(tuple(vals))
    return fallback_hex


def _color_value_to_rgb_tuple(
    color_val: Any,
    fallback_rgb: Tuple[float, float, float],
) -> Tuple[float, float, float]:
    """Convert an RGB tuple or color string into normalized ``(r, g, b)`` floats in [0, 1]."""
    if isinstance(color_val, (tuple, list, np.ndarray)) and len(color_val) >= 3:
        vals = [float(color_val[0]), float(color_val[1]), float(color_val[2])]
        if max(vals) > 1.0:
            vals = [v / 255.0 for v in vals]
        return (
            float(np.clip(vals[0], 0.0, 1.0)),
            float(np.clip(vals[1], 0.0, 1.0)),
            float(np.clip(vals[2], 0.0, 1.0)),
        )
    if isinstance(color_val, str) and mcolors.is_color_like(color_val.strip()):
        rgb = mcolors.to_rgb(color_val.strip())
        return (float(rgb[0]), float(rgb[1]), float(rgb[2]))
    return fallback_rgb


def _coerce_patch_image_chw(
    img: Any,
    mask_hw: Optional[np.ndarray] = None,
) -> Any:
    """Coerce ``(H, W)``, ``(H, W, C)``, or ``(C, H, W)`` image arrays into ``(C, H, W)`` lazily."""
    is_lazy = hasattr(img, "compute")
    arr = img if is_lazy else np.asarray(img)
    while arr.ndim > 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim == 2:
        return arr[np.newaxis, ...]
    if arr.ndim == 3:
        if mask_hw is not None and getattr(mask_hw, "ndim", 0) == 2:
            mh, mw = int(mask_hw.shape[0]), int(mask_hw.shape[1])
            if arr.shape[0] == mh and arr.shape[1] == mw and arr.shape[2] <= 64 and arr.shape[2] != mh:
                return arr.transpose((2, 0, 1)) if is_lazy else np.moveaxis(arr, -1, 0)
            if arr.shape[1] == mh and arr.shape[2] == mw:
                return arr
        if arr.shape[2] <= 64 and (
            (arr.shape[0] > 64 and arr.shape[1] > 64)
            or (arr.shape[0] > arr.shape[2] and arr.shape[1] > arr.shape[2])
        ):
            return arr.transpose((2, 0, 1)) if is_lazy else np.moveaxis(arr, -1, 0)
    return arr


def render_composite_patch(
    img_chw: np.ndarray,
    mask_hw: Optional[np.ndarray],
    ch_names: Sequence[str],
    pos_x: float,
    pos_y: float,
    target_cell_id: Optional[int] = None,
    radius: int = 40,
    active_channels: Optional[Sequence[Union[int, str]]] = None,
    local_contrast: bool = True,
    *,
    state: Any = None,
    contour_thickness: float = 2.0,
    target_contour_color: Tuple[float, float, float] = (0.0, 0.898, 1.0),
    neighbor_contour_color: Tuple[float, float, float] = (0.812, 0.847, 0.863),
    channel_colors: Optional[Dict[str, Tuple[float, float, float]]] = None,
    contrast_limits: Optional[Mapping[Union[int, str], Tuple[float, float]]] = None,
    return_uint8: bool = False,
) -> np.ndarray:
    """Render a multi-channel composite RGB patch centered at ``(pos_x, pos_y)`` with contours.

    Args:
        img_chw: Input image array in ``(C, H, W)``, ``(H, W, C)``, or ``(H, W)`` layout.
        mask_hw: Optional 2D segmentation label mask ``(H, W)``.
        ch_names: Ordered channel names corresponding to the channel axis.
        pos_x: Center cell X coordinate in image pixel space.
        pos_y: Center cell Y coordinate in image pixel space.
        target_cell_id: Mask ID for the target cell; falls back to the mask label at ``(pos_y, pos_x)``.
        radius: Half-width of the square patch around ``(pos_x, pos_y)``.
        active_channels: Channel names or indices to composite (defaults to first 4 channels).
        local_contrast: Whether to apply per-patch 1st-99.5th percentile contrast stretching.
        state: Optional IRIS viewer state providing per-channel colors and contrast settings.
        contour_thickness: Contour width control (``0.0`` disables contours; ``> 1.2`` dilates target ring).
        target_contour_color: Normalized RGB color in ``[0, 1]`` for target cell contour.
        neighbor_contour_color: Normalized RGB color in ``[0, 1]`` for neighboring cell contours.
        channel_colors: Optional per-channel RGB color overrides keyed by channel name.
        contrast_limits: Optional per-channel ``(vmin, vmax)`` intensity bounds keyed by name or index.
        return_uint8: When True, return ``uint8`` in ``[0, 255]``; otherwise ``float32`` in ``[0, 1]``.

    Returns:
        Composited RGB patch array in ``(H, W, 3)`` layout.
    """
    mask_2d = _coerce_mask_2d(mask_hw)
    img = _coerce_patch_image_chw(img_chw, mask_2d)
    if img.ndim < 3 or img.shape[1] <= 0 or img.shape[2] <= 0:
        empty = np.zeros((1, 1, 3), dtype=np.uint8 if return_uint8 else np.float32)
        return empty

    n_ch, h, w = int(img.shape[0]), int(img.shape[1]), int(img.shape[2])
    names = [str(c) for c in ch_names]
    if len(names) < n_ch:
        names.extend(f"Ch_{i}" for i in range(len(names), n_ch))
    else:
        names = names[:n_ch]

    r = max(4, int(radius))
    px = int(round(float(pos_x))) if np.isfinite(pos_x) else w // 2
    py = int(round(float(pos_y))) if np.isfinite(pos_y) else h // 2

    sub_mask, target_id, (pr0, pc0, pr1, pc1) = resolve_patch_mask_and_target_id(
        mask_hw,
        pos_x,
        pos_y,
        r,
        h,
        w,
        target_cell_id=target_cell_id,
    )
    if pr1 <= pr0 or pc1 <= pc0:
        side = 2 * r + 1
        return np.zeros((side, side, 3), dtype=np.uint8 if return_uint8 else np.float32)

    if active_channels is None:
        chosen_indices = list(range(min(n_ch, 4)))
    else:
        name_to_idx = {name: idx for idx, name in enumerate(names)}
        lower_to_idx = {name.lower(): idx for idx, name in enumerate(names)}
        chosen_indices = []
        seen_idx = set()
        for ch_spec in active_channels:
            resolved_idx: Optional[int] = None
            if isinstance(ch_spec, (int, np.integer)):
                cand = int(ch_spec)
                if 0 <= cand < n_ch:
                    resolved_idx = cand
            else:
                key = str(ch_spec).strip()
                if key in name_to_idx:
                    resolved_idx = name_to_idx[key]
                elif key.lower() in lower_to_idx:
                    resolved_idx = lower_to_idx[key.lower()]
            if resolved_idx is not None and resolved_idx not in seen_idx:
                seen_idx.add(resolved_idx)
                chosen_indices.append(resolved_idx)

    custom_lower = (
        {str(k).strip().lower(): v for k, v in channel_colors.items()}
        if channel_colors
        else {}
    )
    ch_hex_map: Dict[int, str] = {}
    for idx, ch_name in enumerate(names):
        fallback_hex = _resolve_channel_hex(ch_name, idx, state=state)
        override = None
        if channel_colors:
            if ch_name in channel_colors:
                override = channel_colors[ch_name]
            elif ch_name.lower() in custom_lower:
                override = custom_lower[ch_name.lower()]
            elif idx in channel_colors:
                override = channel_colors.get(idx)
        ch_hex_map[idx] = _color_value_to_hex(override, fallback_hex)

    resolved_clims: Optional[Dict[int, Tuple[float, float]]] = None
    if contrast_limits:
        clims_lower = {
            str(k).strip().lower(): v for k, v in contrast_limits.items() if not isinstance(k, (int, np.integer))
        }
        resolved_clims = {}
        for idx, ch_name in enumerate(names):
            pair = contrast_limits.get(idx)
            if pair is None:
                pair = contrast_limits.get(ch_name)
            if pair is None:
                pair = clims_lower.get(ch_name.lower())
            if isinstance(pair, (tuple, list)) and len(pair) >= 2:
                resolved_clims[idx] = (float(pair[0]), float(pair[1]))

    rgb = compose_multichannel_patch_rgb(
        img,
        (pr0, pc0, pr1, pc1),
        channel_indices=chosen_indices,
        channel_colors=ch_hex_map,
        contrast_limits=resolved_clims,
        local_autocontrast=bool(local_contrast),
    )
    if rgb is None:
        rgb = np.zeros((max(1, pr1 - pr0), max(1, pc1 - pc0), 3), dtype=np.float32)
    else:
        rgb = rgb.astype(np.float32, copy=True)

    thick = float(contour_thickness)
    if thick > 0.0:
        nb_rgb = np.array(
            _color_value_to_rgb_tuple(neighbor_contour_color, (0.812, 0.847, 0.863)),
            dtype=np.float32,
        )
        tgt_rgb = np.array(
            _color_value_to_rgb_tuple(target_contour_color, (0.0, 0.898, 1.0)),
            dtype=np.float32,
        )

        if sub_mask is not None and np.any(sub_mask > 0):
            neighbor_mask = np.where((sub_mask > 0) & (sub_mask != target_id), sub_mask, 0)
            if np.any(neighbor_mask > 0):
                nb_bounds = find_boundaries(neighbor_mask, mode="inner")
                if np.any(nb_bounds):
                    if thick >= 2.0:
                        nb_bounds = binary_dilation(
                            nb_bounds,
                            structure=generate_binary_structure(2, 1),
                            iterations=1,
                        )
                    rgb[nb_bounds] = 0.88 * nb_rgb + 0.12 * rgb[nb_bounds]

            if target_id > 0 and np.any(sub_mask == target_id):
                tgt_bounds = find_boundaries((sub_mask == target_id).astype(np.int32), mode="inner")
                if thick > 1.2 and np.any(tgt_bounds):
                    iters = max(1, int(np.ceil((thick - 1.2) / 1.1)))
                    tgt_bounds = binary_dilation(
                        tgt_bounds,
                        structure=generate_binary_structure(2, 1),
                        iterations=iters,
                    )
                if np.any(tgt_bounds):
                    rgb[tgt_bounds] = tgt_rgb
        else:
            cy = min(max(py - pr0, 0), rgb.shape[0] - 1)
            cx = min(max(px - pc0, 0), rgb.shape[1] - 1)
            reticle_r = float(min(10, max(4, r // 4)))
            reticle_thick = float(max(1.0, thick * 0.75))
            yy, xx = np.ogrid[: rgb.shape[0], : rgb.shape[1]]
            dist = np.sqrt((yy - float(cy)) ** 2 + (xx - float(cx)) ** 2)
            ring_mask = np.abs(dist - reticle_r) <= (0.5 * reticle_thick)
            if np.any(ring_mask):
                rgb[ring_mask] = tgt_rgb

    rgb = np.clip(rgb, 0.0, 1.0).astype(np.float32)
    if return_uint8:
        return (rgb * 255.0 + 0.5).astype(np.uint8)
    return rgb


def _format_vote_col_label(col_name: str) -> str:
    """Format a model vote or probability column name cleanly for display."""
    s = str(col_name).strip()
    low = s.lower()
    if low.startswith("pred_"):
        s = s[5:]
    elif low.startswith("prob_"):
        s = s[5:]
    aliases = {
        "xgboost": "XGB",
        "catboost": "CB",
        "lightgbm": "LGBM",
        "random_forest": "RF",
    }
    return aliases.get(s.lower(), s)


def draw_quantitative_profile_figure(
    fig: Figure,
    data: Any,
    markers: Sequence[str],
    *,
    model_vote_cols: Sequence[str] = (),
    prior_row: Optional[Mapping[str, Any]] = None,
    title: str = "",
    cofactor: float = _DEFAULT_COFACTOR,
    cal_thresh_df: Optional[pd.DataFrame] = None,
    class_names: Sequence[str] = (),
    probs_row: Optional[np.ndarray] = None,
    model_names: Sequence[str] = (),
    ensemble_weights: Optional[Mapping[str, float]] = None,
    is_dark: bool = True,
) -> None:
    """Draw marker intensity/Z-score bars and model vote probabilities on *fig*.

    Supports both single-cell records (``pd.Series`` / ``dict``) and micro-cluster
    subsets (``pd.DataFrame``, rendered as mean +/- SD error bars).
    """
    bg = COLOR_WELL_BG if is_dark else "#FFFFFF"
    fg = COLOR_TEXT_HEADER if is_dark else "#111111"
    sub_fg = COLOR_MUTED if is_dark else "#444444"
    err_color = "#CFD8DC" if is_dark else "#333333"
    fig.clear()
    fig.patch.set_facecolor(bg)

    if data is None or (isinstance(data, pd.DataFrame) and data.empty):
        ax = fig.add_subplot(111)
        ax.set_facecolor(bg)
        ax.text(
            0.5,
            0.5,
            "No cell or micro-cluster data selected.",
            ha="center",
            va="center",
            color=sub_fg,
            fontsize=10.5,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(COLOR_CARD_BORDER if is_dark else "#CCCCCC")
        return

    is_cluster = isinstance(data, pd.DataFrame)
    df_cluster: Optional[pd.DataFrame] = data if is_cluster else None
    row_map: Mapping[str, Any] = (
        data.iloc[0].to_dict()
        if isinstance(data, pd.DataFrame)
        else (data.to_dict() if isinstance(data, pd.Series) else data)
    )

    marker_list = [str(m) for m in markers if str(m).strip()]
    if not marker_list and df_cluster is not None:
        marker_list = [
            str(c) for c in df_cluster.columns if pd.api.types.is_numeric_dtype(df_cluster[c])
        ][:16]

    gs = fig.add_gridspec(2, 1, height_ratios=[1.2, 1.0], hspace=0.58)
    ax_m = fig.add_subplot(gs[0])
    ax_p = fig.add_subplot(gs[1])
    ax_m.set_facecolor(bg)
    ax_p.set_facecolor(bg)

    cal_map = (
        cal_thresh_df.set_index("marker")
        if cal_thresh_df is not None and not cal_thresh_df.empty and "marker" in cal_thresh_df.columns
        else None
    )

    z_means: List[float] = []
    z_sds: List[float] = []
    bar_colors: List[str] = []
    tau_vals: List[Optional[float]] = []
    excl_vals: List[Optional[float]] = []

    prior_lookup: Optional[Mapping[str, Any]] = None
    if prior_row is not None:
        prior_lookup = prior_row.to_dict() if isinstance(prior_row, pd.Series) else prior_row

    safe_cof = max(float(cofactor), 1e-6)
    cal_is_asinh = _extract_cal_is_arcsinh(cal_thresh_df)
    if df_cluster is not None:
        avail_cols = [
            m if m in df_cluster.columns else f"{m}_mean"
            for m in marker_list
            if (m in df_cluster.columns or f"{m}_mean" in df_cluster.columns)
        ]
        is_asinh = (
            _is_already_arcsinh(
                df_cluster[avail_cols].apply(pd.to_numeric, errors="coerce"),
                already_arcsinh=cal_is_asinh,
            )
            if avail_cols
            else bool(cal_is_asinh)
        )
    else:
        raw_vec = np.array(
            [
                float(v)
                for v in (_extract_first_finite(row_map, (m, f"{m}_mean")) for m in marker_list)
                if v is not None and np.isfinite(v)
            ],
            dtype=float,
        )
        is_asinh = _is_already_arcsinh(raw_vec, already_arcsinh=cal_is_asinh)

    for m in marker_list:
        if df_cluster is not None:
            col = m if m in df_cluster.columns else (f"{m}_mean" if f"{m}_mean" in df_cluster.columns else None)
            if col is not None:
                raw_arr = pd.to_numeric(df_cluster[col], errors="coerce").to_numpy(dtype=float)
                raw_arr = raw_arr[np.isfinite(raw_arr)]
                if raw_arr.size > 0:
                    z_arr = (
                        raw_arr.astype(float, copy=False)
                        if is_asinh
                        else np.arcsinh(np.maximum(raw_arr, 0.0) / safe_cof)
                    )
                    z_m = float(np.mean(z_arr))
                    z_sd = float(np.std(z_arr, ddof=1)) if z_arr.size > 1 else 0.0
                else:
                    z_m, z_sd = 0.0, 0.0
            else:
                z_m, z_sd = 0.0, 0.0
        else:
            raw_v = _extract_first_finite(row_map, (m, f"{m}_mean"))
            val_v = float(raw_v) if (raw_v is not None and np.isfinite(raw_v)) else 0.0
            z_m = val_v if is_asinh else float(np.arcsinh(max(val_v, 0.0) / safe_cof))
            z_sd = 0.0
        z_means.append(z_m)
        z_sds.append(z_sd)

        tau_v: Optional[float] = None
        excl_v: Optional[float] = None
        if cal_map is not None and m in cal_map.index:
            tau_v = float(cal_map.loc[m, "final_pos_threshold_z"])
            excl_v = float(cal_map.loc[m, "soft_excl_anchor_z"])
        tau_vals.append(tau_v)
        excl_vals.append(excl_v)

        if prior_lookup is not None:
            p_entry = _prior_state_key(prior_lookup.get(m, np.nan))
            if p_entry == "express":
                bar_colors.append(COLOR_PRIMARY_HOVER)
            elif p_entry == "exclude":
                bar_colors.append(COLOR_DANGER)
            else:
                bar_colors.append(COLOR_MUTED)
        else:
            bar_colors.append(COLOR_INFO)

    x_pos = np.arange(len(marker_list))
    if marker_list:
        has_sd = any(sd > 0.0 for sd in z_sds)
        ax_m.bar(
            x_pos,
            z_means,
            yerr=(z_sds if has_sd else None),
            capsize=(3 if has_sd else 0),
            error_kw={"elinewidth": 1.1, "ecolor": err_color, "alpha": 0.85},
            color=bar_colors,
            edgecolor="none",
            width=0.66,
            alpha=0.92,
        )
        tau_plotted = False
        excl_plotted = False
        for idx, (tv, ev) in enumerate(zip(tau_vals, excl_vals)):
            if tv is not None and np.isfinite(tv):
                ax_m.hlines(
                    tv,
                    idx - 0.36,
                    idx + 0.36,
                    colors=COLOR_INFO,
                    linestyles="--",
                    linewidth=1.6,
                    label="Pos Threshold (tau_z)" if not tau_plotted else None,
                )
                tau_plotted = True
            if ev is not None and np.isfinite(ev):
                ax_m.hlines(
                    ev,
                    idx - 0.36,
                    idx + 0.36,
                    colors=COLOR_WARNING,
                    linestyles=":",
                    linewidth=1.6,
                    label="Excl Anchor (excl_z)" if not excl_plotted else None,
                )
                excl_plotted = True

        ax_m.set_xticks(x_pos)
        ax_m.set_xticklabels(marker_list, rotation=32, ha="right", color=fg, fontsize=8.5)
        legend_handles: List[Any] = []
        if prior_lookup is not None:
            legend_handles.extend(
                [
                    Patch(facecolor=COLOR_PRIMARY_HOVER, label="Prior: 1 (Pos)"),
                    Patch(facecolor=COLOR_DANGER, label="Prior: 0 (Neg)"),
                    Patch(facecolor=COLOR_MUTED, label="Prior: Ignore"),
                ]
            )
        if legend_handles or tau_plotted or excl_plotted:
            if legend_handles and not (tau_plotted or excl_plotted):
                ax_m.legend(
                    handles=legend_handles,
                    frameon=False,
                    labelcolor=fg,
                    fontsize=7.5,
                    loc="upper right",
                    ncol=3,
                )
            else:
                handles, labels = ax_m.get_legend_handles_labels()
                ax_m.legend(
                    handles=legend_handles + handles,
                    frameon=False,
                    labelcolor=fg,
                    fontsize=7.5,
                    loc="upper right",
                )
    else:
        ax_m.text(0.5, 0.5, "No markers provided.", ha="center", va="center", color=sub_fg)

    cand = str(row_map.get("candidate_label", row_map.get("ensemble_label", "")) or "")
    if df_cluster is not None:
        n_cells = len(df_cluster)
        panel_a_title = f"(a) Micro-Cluster Marker Profile (n={n_cells:,}, mean +/- SD)"
    else:
        panel_a_title = f"(a) Marker Profile vs Prior '{cand or 'N/A'}'"
    ax_m.set_ylabel("arcsinh(Intensity)", color=fg, fontsize=9)
    ax_m.set_title(panel_a_title, color=fg, fontsize=9.8, fontweight="bold", pad=6)
    ax_m.tick_params(colors=fg, labelsize=8.5)
    for sp in ("top", "right"):
        ax_m.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax_m.spines[sp].set_color(COLOR_CARD_BORDER if is_dark else "#222222")

    # Panel (b): Ensemble probabilities or model vote breakdown
    plotted_b = False
    vote_subtitle = ""

    if probs_row is not None and len(class_names) > 0:
        prob_arr = np.asarray(probs_row, dtype=float)
        if prob_arr.ndim == 2 and prob_arr.shape[1] == len(class_names) and prob_arr.shape[0] > 0:
            mean_p = np.nanmean(prob_arr, axis=0)
            sd_p = np.nanstd(prob_arr, axis=0, ddof=1) if prob_arr.shape[0] > 1 else np.zeros_like(mean_p)
            top_k = min(7, len(class_names))
            order = np.argsort(mean_p)[::-1][:top_k]
            disp_classes = [str(class_names[i]) for i in order][::-1]
            disp_probs = [float(mean_p[i]) * 100.0 for i in order][::-1]
            disp_sds = [float(sd_p[i]) * 100.0 for i in order][::-1]
            cls_colors = [
                COLOR_INFO if i == 0 else (COLOR_WARNING if i == 1 else COLOR_MUTED)
                for i in range(len(order))
            ][::-1]
            y_pos = np.arange(len(disp_classes))
            ax_p.barh(
                y_pos,
                disp_probs,
                xerr=(disp_sds if prob_arr.shape[0] > 1 else None),
                capsize=(3 if prob_arr.shape[0] > 1 else 0),
                error_kw={"elinewidth": 1.1, "ecolor": err_color, "alpha": 0.85},
                color=cls_colors,
                height=0.64,
                alpha=0.92,
            )
            for y_i, p_val in enumerate(disp_probs):
                ax_p.text(min(p_val + 1.5, 98.0), y_i, f"{p_val:.1f}%", va="center", ha="left", color=fg, fontsize=8)
            ax_p.set_yticks(y_pos)
            ax_p.set_yticklabels(disp_classes, color=fg, fontsize=8.5)
            ax_p.set_xlim(0.0, 112.0)
            plotted_b = True
        elif prob_arr.ndim == 1 and len(class_names) == len(prob_arr):
            top_k = min(7, len(class_names))
            order = np.argsort(prob_arr)[::-1][:top_k]
            disp_classes = [str(class_names[i]) for i in order][::-1]
            disp_probs = [float(prob_arr[i]) * 100.0 for i in order][::-1]
            cls_colors = []
            for cname in disp_classes:
                if cname == cand:
                    cls_colors.append(COLOR_INFO)
                elif len(order) > 1 and cname == class_names[int(order[1])]:
                    cls_colors.append(COLOR_WARNING)
                else:
                    cls_colors.append(COLOR_MUTED)
            y_pos = np.arange(len(disp_classes))
            ax_p.barh(y_pos, disp_probs, color=cls_colors, height=0.64, alpha=0.92)
            for y_i, p_val in enumerate(disp_probs):
                ax_p.text(min(p_val + 1.5, 98.0), y_i, f"{p_val:.1f}%", va="center", ha="left", color=fg, fontsize=8)
            ax_p.set_yticks(y_pos)
            ax_p.set_yticklabels(disp_classes, color=fg, fontsize=8.5)
            ax_p.set_xlim(0.0, 110.0)
            plotted_b = True

    if not plotted_b:
        eff_vote_cols = [str(c) for c in model_vote_cols if str(c).strip()]
        if not eff_vote_cols:
            src_cols = list(df_cluster.columns) if df_cluster is not None else list(row_map.keys())
            eff_vote_cols = [
                str(c)
                for c in src_cols
                if str(c).startswith(("prob_", "pred_"))
            ]

        numeric_prob_cols: List[str] = []
        cat_vote_cols: List[str] = []
        for col in eff_vote_cols:
            if df_cluster is not None and col in df_cluster.columns:
                if pd.api.types.is_numeric_dtype(df_cluster[col]):
                    numeric_prob_cols.append(col)
                else:
                    cat_vote_cols.append(col)
            elif col in row_map and row_map.get(col) is not None and not pd.isna(row_map.get(col)):
                try:
                    float(row_map[col])
                    numeric_prob_cols.append(col)
                except (TypeError, ValueError):
                    cat_vote_cols.append(col)

        if numeric_prob_cols:
            lbls = [_format_vote_col_label(c) for c in numeric_prob_cols]
            means_b: List[float] = []
            sds_b: List[float] = []
            for c in numeric_prob_cols:
                if df_cluster is not None:
                    vals = pd.to_numeric(df_cluster[c], errors="coerce").to_numpy(dtype=float)
                    vals = vals[np.isfinite(vals)]
                    m_v = float(np.mean(vals)) if vals.size > 0 else 0.0
                    s_v = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
                else:
                    m_v = float(row_map[c])
                    s_v = 0.0
                means_b.append(m_v)
                sds_b.append(s_v)

            scale_pct = 100.0 if max(means_b, default=0.0) <= 1.05 else 1.0
            means_pct = [m * scale_pct for m in means_b]
            sds_pct = [s * scale_pct for s in sds_b]
            order_b = np.argsort(means_pct)[::-1][:8][::-1]
            disp_lbls = [lbls[i] for i in order_b]
            disp_vals = [means_pct[i] for i in order_b]
            disp_err = [sds_pct[i] for i in order_b]
            y_pos = np.arange(len(disp_lbls))
            has_err = any(e > 0.0 for e in disp_err)
            ax_p.barh(
                y_pos,
                disp_vals,
                xerr=(disp_err if has_err else None),
                capsize=(3 if has_err else 0),
                error_kw={"elinewidth": 1.1, "ecolor": err_color, "alpha": 0.85},
                color=COLOR_INFO,
                height=0.64,
                alpha=0.92,
            )
            for y_i, p_val in enumerate(disp_vals):
                ax_p.text(min(p_val + 1.5, 98.0), y_i, f"{p_val:.1f}%", va="center", ha="left", color=fg, fontsize=8)
            ax_p.set_yticks(y_pos)
            ax_p.set_yticklabels(disp_lbls, color=fg, fontsize=8.5)
            ax_p.set_xlim(0.0, 112.0)
            plotted_b = True
        elif cat_vote_cols:
            vote_counts_map: Dict[str, int] = {}
            total_votes = 0
            for c in cat_vote_cols:
                if df_cluster is not None and c in df_cluster.columns:
                    vals_s = df_cluster[c].dropna().astype(str)
                    for v in vals_s:
                        vs = v.strip()
                        if vs:
                            vote_counts_map[vs] = vote_counts_map.get(vs, 0) + 1
                            total_votes += 1
                elif c in row_map and row_map.get(c) is not None and not pd.isna(row_map.get(c)):
                    vs = str(row_map[c]).strip()
                    if vs:
                        vote_counts_map[vs] = vote_counts_map.get(vs, 0) + 1
                        total_votes += 1
            if vote_counts_map and total_votes > 0:
                sorted_votes = sorted(vote_counts_map.items(), key=lambda kv: kv[1], reverse=True)[:7][::-1]
                disp_lbls = [k for k, _ in sorted_votes]
                disp_vals = [100.0 * v / total_votes for _, v in sorted_votes]
                y_pos = np.arange(len(disp_lbls))
                colors_v = [
                    COLOR_INFO if i == len(disp_lbls) - 1 else COLOR_MUTED
                    for i in range(len(disp_lbls))
                ]
                ax_p.barh(y_pos, disp_vals, color=colors_v, height=0.64, alpha=0.92)
                for y_i, p_val in enumerate(disp_vals):
                    ax_p.text(min(p_val + 1.5, 98.0), y_i, f"{p_val:.1f}%", va="center", ha="left", color=fg, fontsize=8)
                ax_p.set_yticks(y_pos)
                ax_p.set_yticklabels(disp_lbls, color=fg, fontsize=8.5)
                ax_p.set_xlim(0.0, 112.0)
                plotted_b = True

    if not plotted_b:
        ax_p.text(
            0.5,
            0.5,
            "No ensemble probability vector or model vote columns available.",
            ha="center",
            va="center",
            color=sub_fg,
        )

    vote_parts: List[str] = []
    model_iter = list(model_names) if model_names else [
        str(c)[5:] for c in model_vote_cols if str(c).startswith("pred_")
    ]
    for mname in model_iter:
        col = f"pred_{mname}" if not str(mname).startswith("pred_") else str(mname)
        if df_cluster is not None and col in df_cluster.columns:
            s_non = df_cluster[col].dropna().astype(str)
            if not s_non.empty:
                top_vote = s_non.mode().iloc[0]
                frac = float((s_non == top_vote).mean() * 100.0)
                vote_parts.append(f"{_format_vote_col_label(col)}: {top_vote} ({frac:.0f}%)")
        elif col in row_map and row_map.get(col) is not None and not pd.isna(row_map.get(col)):
            w_pct = (ensemble_weights or {}).get(mname, 0.0) * 100.0
            w_txt = f"({w_pct:.0f}%)" if w_pct > 0 else ""
            vote_parts.append(f"{_format_vote_col_label(col)}{w_txt}: {row_map.get(col)}")
    vote_subtitle = " | ".join(vote_parts) if vote_parts else "Base votes summary"

    ax_p.set_xlabel("Vote Share / Probability (%)", color=fg, fontsize=9)
    ax_p.set_title(
        f"(b) Ensemble Model Votes [{vote_subtitle}]",
        color=fg,
        fontsize=9.2,
        fontweight="bold",
        pad=6,
    )
    ax_p.tick_params(colors=fg, labelsize=8.5)
    for sp in ("top", "right"):
        ax_p.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax_p.spines[sp].set_color(COLOR_CARD_BORDER if is_dark else "#222222")

    if title:
        fig.suptitle(title, color=fg, fontsize=10.5, fontweight="bold", y=0.98)
        fig.subplots_adjust(left=0.22, right=0.96, top=0.86, bottom=0.14, hspace=0.58)
    else:
        fig.subplots_adjust(left=0.22, right=0.96, top=0.90, bottom=0.14, hspace=0.55)


class QuantitativeProfileWidget(QWidget):
    """Reusable widget displaying Marker Z-Score and Ensemble Model Vote profiles."""

    figureStudioRequested = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._last_args: Optional[Dict[str, Any]] = None
        self._studio_dialog: Optional[Any] = None
        self._build_ui()
        self.clear()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(4)

        top_bar = QHBoxLayout()
        top_bar.setSpacing(6)
        self.lbl_profile_title = QLabel("Quantitative Marker & Vote Profile")
        style_section_header(self.lbl_profile_title, subtitle=True)
        top_bar.addWidget(self.lbl_profile_title, 1)

        self.btn_figure_studio = QPushButton("Figure Studio")
        self.btn_figure_studio.setStyleSheet(BUTTON_STUDIO)
        self.btn_figure_studio.clicked.connect(self.open_figure_studio)
        top_bar.addWidget(self.btn_figure_studio)
        root.addLayout(top_bar)

        self.fig = Figure(figsize=(6.4, 4.2), dpi=100)
        self.fig.patch.set_facecolor(COLOR_WELL_BG)
        self.canvas = FigureCanvas(self.fig)
        self.canvas.setMinimumHeight(230)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        self.toolbar = create_safe_navigation_toolbar(self.canvas, self)
        if self.toolbar is not None:
            self.toolbar.setStyleSheet(
                f"QToolBar {{ background-color: {COLOR_CARD_BG}; border: 1px solid {COLOR_CARD_BORDER}; "
                "spacing: 4px; padding: 2px; } "
                "QToolButton { background-color: transparent; border: none; padding: 2px; } "
                f"QToolButton:hover {{ background-color: {COLOR_PRIMARY}; border: 1px solid {COLOR_STUDIO_BORDER}; }}"
            )
            root.addWidget(self.toolbar)
        root.addWidget(self.canvas, 1)

    def clear(self, message: str = "Select a cell or micro-cluster to inspect marker & vote profile.") -> None:
        """Reset plot canvas to a dark informational placeholder.

        Args:
            message: Placeholder text displayed centered inside the cleared axes.
        """
        self._last_args = None
        self.btn_figure_studio.setEnabled(False)
        self.lbl_profile_title.setText("Quantitative Marker & Vote Profile")
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        ax.set_facecolor(COLOR_WELL_BG)
        ax.text(0.5, 0.5, message, color=COLOR_MUTED, ha="center", va="center", fontsize=10.5, wrap=True)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(COLOR_CARD_BORDER)
        self.canvas.draw_idle()

    def update_profile(
        self,
        data: Any,
        markers: Sequence[str],
        *,
        model_vote_cols: Sequence[str] = (),
        prior_row: Optional[Mapping[str, Any]] = None,
        title: str = "",
        cofactor: float = _DEFAULT_COFACTOR,
        cal_thresh_df: Optional[pd.DataFrame] = None,
        class_names: Sequence[str] = (),
        probs_row: Optional[np.ndarray] = None,
        model_names: Sequence[str] = (),
        ensemble_weights: Optional[Mapping[str, float]] = None,
    ) -> None:
        """Render single-cell or micro-cluster profile onto the embedded canvas."""
        self._last_args = {
            "data": data.copy() if isinstance(data, (pd.DataFrame, pd.Series)) else dict(data or {}),
            "markers": [str(m) for m in markers],
            "model_vote_cols": tuple(model_vote_cols),
            "prior_row": dict(prior_row) if isinstance(prior_row, Mapping) else prior_row,
            "title": str(title or ""),
            "cofactor": float(cofactor),
            "cal_thresh_df": cal_thresh_df,
            "class_names": [str(c) for c in class_names],
            "probs_row": np.asarray(probs_row, dtype=float) if probs_row is not None else None,
            "model_names": [str(m) for m in model_names],
            "ensemble_weights": dict(ensemble_weights or {}),
        }
        self.lbl_profile_title.setText(title or "Quantitative Marker & Vote Profile")
        self.btn_figure_studio.setEnabled(data is not None)
        draw_quantitative_profile_figure(
            self.fig,
            data,
            markers,
            model_vote_cols=model_vote_cols,
            prior_row=prior_row,
            title=title,
            cofactor=cofactor,
            cal_thresh_df=cal_thresh_df,
            class_names=class_names,
            probs_row=probs_row,
            model_names=model_names,
            ensemble_weights=ensemble_weights,
            is_dark=True,
        )
        self.canvas.draw_idle()

    def open_figure_studio(self) -> Optional[Any]:
        """Launch IRIS Figure Studio for the active quantitative profile."""
        self.figureStudioRequested.emit()
        if self._last_args is None:
            return None
        from iris_common.widgets.publication_studio import (
            THEME_PRESETS,
            PlotStyleConfig,
            PublicationPlotStudioDialog,
        )

        payload = dict(self._last_args)
        raw_data = payload["data"]
        if isinstance(raw_data, pd.DataFrame):
            summary_df = raw_data.copy()
        elif isinstance(raw_data, Mapping):
            summary_df = pd.DataFrame([dict(raw_data)])
        else:
            summary_df = None

        def _studio_plot(fig: Figure, style_cfg: PlotStyleConfig) -> None:
            preset = THEME_PRESETS.get(style_cfg.theme, THEME_PRESETS["IRIS Dark"])
            draw_quantitative_profile_figure(
                fig,
                payload["data"],
                payload["markers"],
                model_vote_cols=payload["model_vote_cols"],
                prior_row=payload["prior_row"],
                title=payload["title"],
                cofactor=payload["cofactor"],
                cal_thresh_df=payload["cal_thresh_df"],
                class_names=payload["class_names"],
                probs_row=payload["probs_row"],
                model_names=payload["model_names"],
                ensemble_weights=payload["ensemble_weights"],
                is_dark=bool(preset.get("is_dark", True)),
            )

        if self._studio_dialog is not None:
            try:
                self._studio_dialog.close()
            except Exception:
                pass
        self._studio_dialog = PublicationPlotStudioDialog(
            plot_fn=_studio_plot,
            summary_df=summary_df,
            categories=payload["class_names"] or None,
            config=PlotStyleConfig(theme="IRIS Dark"),
            title=f"{payload['title'] or 'Quantitative Marker & Vote Profile'} - Figure Studio",
            parent=self,
        )
        self._studio_dialog.show()
        self._studio_dialog.raise_()
        self._studio_dialog.activateWindow()
        return self._studio_dialog


class PriorMarkerMatrixWidget(QWidget):
    """Interactive QTableWidget editor for cell-type by marker prior matrices."""

    priorChanged = Signal()
    seedFromGatingRequested = Signal()
    popoutRequested = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._markers: List[str] = []
        self._cell_types: List[str] = []
        self._all_markers_filter: Optional[List[str]] = None
        self._preferred_col_width: Optional[int] = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        # Toolbar Row 1: Structure, IO, Gating, Pop-out
        toolbar = QHBoxLayout()
        toolbar.setSpacing(5)

        self.btn_add_phenotype = QPushButton("Add Phenotype")
        self.btn_add_phenotype.setStyleSheet(BUTTON_PRIMARY)
        self.btn_add_phenotype.setToolTip("Append a new cell phenotype row to the prior matrix")
        self.btn_add_phenotype.clicked.connect(self._on_add_phenotype_clicked)
        toolbar.addWidget(self.btn_add_phenotype)

        self.btn_remove_selected = QPushButton("Remove Selected")
        self.btn_remove_selected.setStyleSheet(BUTTON_DANGER)
        self.btn_remove_selected.setToolTip("Remove selected phenotype row(s)")
        self.btn_remove_selected.clicked.connect(self._on_remove_selected_clicked)
        toolbar.addWidget(self.btn_remove_selected)

        self.btn_import_prior = QPushButton("Import Prior")
        self.btn_import_prior.setStyleSheet(BUTTON_SECONDARY)
        self.btn_import_prior.setToolTip("Load prior marker matrix from .xlsx or .csv")
        self.btn_import_prior.clicked.connect(self._on_import_prior_clicked)
        toolbar.addWidget(self.btn_import_prior)

        self.btn_export_prior = QPushButton("Export Prior")
        self.btn_export_prior.setStyleSheet(BUTTON_SECONDARY)
        self.btn_export_prior.setToolTip("Save prior marker matrix to .xlsx or .csv")
        self.btn_export_prior.clicked.connect(self._on_export_prior_clicked)
        toolbar.addWidget(self.btn_export_prior)

        self.btn_seed_gating = QPushButton("Populate from Gating")
        self.btn_seed_gating.setStyleSheet(BUTTON_SECONDARY)
        self.btn_seed_gating.setToolTip("Generate prior rows from manual gating hierarchy rules")
        self.btn_seed_gating.clicked.connect(
            lambda _checked=False: self.seedFromGatingRequested.emit()
        )
        toolbar.addWidget(self.btn_seed_gating)

        toolbar.addStretch(1)

        self.btn_popout_matrix = QPushButton("\u2922 Expand")
        self.btn_popout_matrix.setStyleSheet(POPOUT_BUTTON_STYLE)
        self.btn_popout_matrix.setToolTip("Open Prior Marker Matrix in a full resizable pop-up window")
        self.btn_popout_matrix.clicked.connect(
            lambda _checked=False: self.popoutRequested.emit()
        )
        toolbar.addWidget(self.btn_popout_matrix)
        root.addLayout(toolbar)

        # Toolbar Row 2: Multi-cell batch selection controls
        batch_row = QHBoxLayout()
        batch_row.setSpacing(5)

        self.lbl_batch_cells = QLabel("Batch Selected:")
        style_section_header(self.lbl_batch_cells, subtitle=True)
        batch_row.addWidget(self.lbl_batch_cells)

        self.btn_set_one = QPushButton("Set 1")
        self.btn_set_one.setStyleSheet(
            "QPushButton { background-color: #1565C0; color: #E3F2FD; font-weight: bold; "
            "border-radius: 4px; padding: 3px 8px; border: 1px solid #2196F3; font-size: 11px; } "
            "QPushButton:hover { background-color: #1E88E5; }"
        )
        self.btn_set_one.setToolTip("Set selected cells to 1 (Required/Positive)")
        self.btn_set_one.clicked.connect(lambda: self.set_selected_cells_state("express"))
        batch_row.addWidget(self.btn_set_one)

        self.btn_set_zero = QPushButton("Set 0")
        self.btn_set_zero.setStyleSheet(
            "QPushButton { background-color: #8E2424; color: #FFEBEE; font-weight: bold; "
            "border-radius: 4px; padding: 3px 8px; border: 1px solid #C62828; font-size: 11px; } "
            "QPushButton:hover { background-color: #B71C1C; }"
        )
        self.btn_set_zero.setToolTip("Set selected cells to 0 (Excluded/Negative)")
        self.btn_set_zero.clicked.connect(lambda: self.set_selected_cells_state("exclude"))
        batch_row.addWidget(self.btn_set_zero)

        self.btn_set_ignore = QPushButton("Set Ignore")
        self.btn_set_ignore.setStyleSheet(BUTTON_SECONDARY)
        self.btn_set_ignore.setToolTip("Set selected cells to Ignore (Unconstrained)")
        self.btn_set_ignore.clicked.connect(lambda: self.set_selected_cells_state("ignore"))
        batch_row.addWidget(self.btn_set_ignore)

        self.btn_set_unset_zero = QPushButton("Set Unset to 0")
        self.btn_set_unset_zero.setStyleSheet(BUTTON_SECONDARY)
        self.btn_set_unset_zero.setToolTip("Convert all Ignore cells to 0 (Exclude)")
        self.btn_set_unset_zero.clicked.connect(self.set_unset_to_zero)
        batch_row.addWidget(self.btn_set_unset_zero)

        batch_row.addStretch(1)
        root.addLayout(batch_row)

        self.lbl_matrix_hint = QLabel(
            "1 = Required/Positive (Blue) | 0 = Excluded/Negative (Red) | Ignore = Unconstrained (Grey)"
        )
        style_section_header(self.lbl_matrix_hint, subtitle=True)
        self.lbl_matrix_hint.setWordWrap(True)
        root.addWidget(self.lbl_matrix_hint)

        self.table_prior = QTableWidget(0, 0)
        self.table_prior.setAlternatingRowColors(False)
        self.table_prior.setSelectionBehavior(QAbstractItemView.SelectItems)
        self.table_prior.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table_prior.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table_prior.verticalHeader().setDefaultSectionSize(26)
        self.table_prior.horizontalHeader().setDefaultSectionSize(64)
        self.table_prior.cellClicked.connect(self._on_cell_clicked)
        self.table_prior.verticalHeader().sectionDoubleClicked.connect(
            self._on_row_header_double_clicked
        )
        root.addWidget(self.table_prior, 1)
        for btn in self.findChildren(QPushButton):
            btn.setAutoDefault(False)
            btn.setDefault(False)

    @staticmethod
    def _apply_state_to_item(item: QTableWidgetItem, state_key: str) -> QTableWidgetItem:
        norm_key = _normalize_prior_key(state_key)
        text, bg_hex, fg_hex = _PRIOR_STYLES[norm_key]
        val = 1.0 if norm_key == "express" else (0.0 if norm_key == "exclude" else np.nan)
        item.setText(text)
        item.setTextAlignment(Qt.AlignCenter)
        item.setFlags(Qt.ItemIsSelectable | Qt.ItemIsEnabled)
        item.setData(Qt.UserRole, val)
        item.setBackground(QBrush(QColor(bg_hex)))
        item.setForeground(QBrush(QColor(fg_hex)))
        return item

    @classmethod
    def _make_state_item(cls, state_key: str) -> QTableWidgetItem:
        item = QTableWidgetItem()
        return cls._apply_state_to_item(item, state_key)

    def _update_summary_label(self) -> None:
        self.lbl_matrix_hint.setText(
            f"Prior Matrix: {len(self._cell_types)} phenotypes x {len(self._markers)} markers. "
            "1 = Required/Positive (Blue) | 0 = Excluded/Negative (Red) | "
            "Ignore = Unconstrained (Grey)"
        )

    def set_column_width(self, width: int) -> None:
        """Update uniform column width across all marker columns."""
        w = max(36, int(width))
        self._preferred_col_width = w
        self.table_prior.horizontalHeader().setDefaultSectionSize(w)
        for c in range(self.table_prior.columnCount()):
            self.table_prior.setColumnWidth(c, w)

    def filter_view(self, phenotype_query: str = "", marker_query: str = "") -> None:
        """Filter visible rows and columns by substring without altering stored values."""
        p_q = str(phenotype_query or "").strip().lower()
        m_q = str(marker_query or "").strip().lower()
        for r, ct in enumerate(self._cell_types):
            hide_r = bool(p_q) and p_q not in str(ct).lower()
            self.table_prior.setRowHidden(r, hide_r)
        for c, mk in enumerate(self._markers):
            hide_c = bool(m_q) and m_q not in str(mk).lower()
            self.table_prior.setColumnHidden(c, hide_c)

    def set_selected_cells_state(self, state_key: str) -> None:
        """Batch-assign ``'express'``, ``'exclude'``, or ``'ignore'`` to all selected cells."""
        norm_key = _normalize_prior_key(state_key)
        selected = self.table_prior.selectedIndexes()
        if not selected:
            cur_r = self.table_prior.currentRow()
            cur_c = self.table_prior.currentColumn()
            if cur_r >= 0 and cur_c >= 0:
                selected = [self.table_prior.model().index(cur_r, cur_c)]
        if not selected:
            return

        changed = 0
        self.table_prior.blockSignals(True)
        try:
            seen_coords = set()
            for idx in selected:
                r, c = idx.row(), idx.column()
                if (r, c) in seen_coords:
                    continue
                seen_coords.add((r, c))
                if self.table_prior.isRowHidden(r) or self.table_prior.isColumnHidden(c):
                    continue
                item = self.table_prior.item(r, c)
                if item is None:
                    self.table_prior.setItem(r, c, self._make_state_item(norm_key))
                    changed += 1
                else:
                    old_key = _prior_state_key(item.data(Qt.UserRole))
                    if old_key != norm_key:
                        self._apply_state_to_item(item, norm_key)
                        changed += 1
        finally:
            self.table_prior.blockSignals(False)

        if changed > 0:
            self.priorChanged.emit()

    def set_prior(
        self,
        prior_df: Optional[pd.DataFrame],
        all_markers: Optional[Sequence[str]] = None,
    ) -> None:
        """Populate the interactive matrix from *prior_df* aligned to *all_markers*."""
        if all_markers is not None:
            self._all_markers_filter = [str(m).strip() for m in all_markers if str(m).strip()]

        if prior_df is None or prior_df.empty:
            cols = (
                list(self._all_markers_filter)
                if self._all_markers_filter is not None
                else (list(prior_df.columns) if prior_df is not None else list(self._markers))
            )
            self._markers = [str(c) for c in cols]
            self._cell_types = []
            self.table_prior.blockSignals(True)
            try:
                self.table_prior.setRowCount(0)
                self.table_prior.setColumnCount(len(self._markers))
                self.table_prior.setHorizontalHeaderLabels(self._markers)
            finally:
                self.table_prior.blockSignals(False)
            self._update_summary_label()
            return

        if all_markers is not None:
            markers = [str(m).strip() for m in all_markers if str(m).strip()]
        else:
            markers = [str(c) for c in prior_df.columns]

        work = prior_df.copy()
        work.index = pd.Index([str(idx).strip() for idx in work.index], name="CellTypes")
        work = work.reindex(columns=markers)

        self._markers = markers
        self._cell_types = list(work.index)

        self.table_prior.blockSignals(True)
        try:
            self.table_prior.setRowCount(len(self._cell_types))
            self.table_prior.setColumnCount(len(self._markers))
            self.table_prior.setHorizontalHeaderLabels(self._markers)
            self.table_prior.setVerticalHeaderLabels(self._cell_types)

            for r, ct in enumerate(self._cell_types):
                for c, m in enumerate(self._markers):
                    key = _prior_state_key(work.loc[ct, m])
                    self.table_prior.setItem(r, c, self._make_state_item(key))
            if self._preferred_col_width is not None:
                for c in range(len(self._markers)):
                    self.table_prior.setColumnWidth(c, self._preferred_col_width)
            else:
                self.table_prior.resizeColumnsToContents()
                for c in range(len(self._markers)):
                    if self.table_prior.columnWidth(c) < 58:
                        self.table_prior.setColumnWidth(c, 58)
        finally:
            self.table_prior.blockSignals(False)

        self._update_summary_label()

    def get_prior(self) -> pd.DataFrame:
        """Return the current prior matrix as a float64 DataFrame (1.0, 0.0, np.nan)."""
        n_rows = self.table_prior.rowCount()
        n_cols = self.table_prior.columnCount()
        markers = list(self._markers[:n_cols])
        cell_types = list(self._cell_types[:n_rows])

        data = np.full((n_rows, len(markers)), np.nan, dtype=np.float64)
        for r in range(n_rows):
            for c in range(len(markers)):
                item = self.table_prior.item(r, c)
                if item is None:
                    continue
                raw_val = item.data(Qt.UserRole)
                if raw_val is None or pd.isna(raw_val):
                    data[r, c] = np.nan
                else:
                    data[r, c] = float(raw_val)

        out = pd.DataFrame(data, index=pd.Index(cell_types, name="CellTypes"), columns=markers)
        return out

    def _on_cell_clicked(self, row: int, col: int) -> None:
        mods = QApplication.keyboardModifiers()
        if mods & (Qt.ShiftModifier | Qt.ControlModifier | Qt.MetaModifier):
            return
        if len(self.table_prior.selectedIndexes()) > 1:
            return
        item = self.table_prior.item(row, col)
        cur_key = _prior_state_key(item.data(Qt.UserRole) if item is not None else np.nan)
        next_key = {"ignore": "express", "express": "exclude", "exclude": "ignore"}[cur_key]
        if item is None:
            self.table_prior.setItem(row, col, self._make_state_item(next_key))
        else:
            self._apply_state_to_item(item, next_key)
        self.priorChanged.emit()

    def _on_row_header_double_clicked(self, row: int) -> None:
        if not (0 <= row < len(self._cell_types)):
            return
        old_name = self._cell_types[row]
        new_name, ok = QInputDialog.getText(
            self,
            "Rename Phenotype",
            "Phenotype name:",
            text=old_name,
        )
        cleaned = str(new_name).strip()
        if not ok or not cleaned or cleaned == old_name:
            return
        if cleaned in self._cell_types:
            QMessageBox.warning(
                self,
                "Duplicate Phenotype",
                f"Phenotype '{cleaned}' already exists in the matrix.",
            )
            return
        self._cell_types[row] = cleaned
        self.table_prior.setVerticalHeaderLabels(self._cell_types)
        self.priorChanged.emit()

    def add_phenotype(self, name: str) -> bool:
        """Append a new phenotype row initialized to Ignore across all markers."""
        cleaned = str(name).strip()
        if not cleaned or cleaned in self._cell_types:
            return False
        row = self.table_prior.rowCount()
        self._cell_types.append(cleaned)
        self.table_prior.blockSignals(True)
        try:
            self.table_prior.insertRow(row)
            self.table_prior.setVerticalHeaderLabels(self._cell_types)
            for c in range(len(self._markers)):
                self.table_prior.setItem(row, c, self._make_state_item("ignore"))
        finally:
            self.table_prior.blockSignals(False)
        self._update_summary_label()
        self.priorChanged.emit()
        return True

    def _on_add_phenotype_clicked(self) -> None:
        name, ok = QInputDialog.getText(self, "Add Phenotype", "New phenotype name:")
        if ok and str(name).strip():
            if not self.add_phenotype(name):
                QMessageBox.warning(
                    self,
                    "Invalid Phenotype",
                    f"Phenotype '{str(name).strip()}' is empty or already exists.",
                )

    def _on_remove_selected_clicked(self) -> None:
        rows = sorted({idx.row() for idx in self.table_prior.selectedIndexes()}, reverse=True)
        if not rows:
            cur = self.table_prior.currentRow()
            if cur >= 0:
                rows = [cur]
        if not rows:
            return
        self.table_prior.blockSignals(True)
        try:
            for r in rows:
                if 0 <= r < len(self._cell_types):
                    self.table_prior.removeRow(r)
                    self._cell_types.pop(r)
            self.table_prior.setVerticalHeaderLabels(self._cell_types)
        finally:
            self.table_prior.blockSignals(False)
        self._update_summary_label()
        self.priorChanged.emit()

    def set_unset_to_zero(self) -> int:
        """Convert all Ignore cells in the matrix to 0 (Exclude) and return count changed."""
        changed = 0
        self.table_prior.blockSignals(True)
        try:
            for r in range(self.table_prior.rowCount()):
                for c in range(self.table_prior.columnCount()):
                    item = self.table_prior.item(r, c)
                    cur_key = _prior_state_key(item.data(Qt.UserRole) if item is not None else None)
                    if cur_key == "ignore":
                        self.table_prior.setItem(r, c, self._make_state_item("exclude"))
                        changed += 1
        finally:
            self.table_prior.blockSignals(False)
        if changed > 0:
            self.priorChanged.emit()
        return changed

    def _on_import_prior_clicked(self) -> None:
        filepath, _ = QFileDialog.getOpenFileName(
            self,
            "Import Prior Marker Matrix",
            "",
            "Spreadsheets & Tables (*.xlsx *.xls *.csv *.tsv);;All Files (*)",
        )
        if not filepath:
            return
        try:
            loaded = load_prior_marker_info(filepath)
        except Exception as exc:
            QMessageBox.critical(self, "Import Prior Failed", f"Failed to load prior: {exc}")
            return
        self.set_prior(loaded, all_markers=self._all_markers_filter)
        self.priorChanged.emit()
        iris_log("IRIS-Phenotyper", "HITL Ensemble", f"Imported prior matrix from {filepath}.")

    def _on_export_prior_clicked(self) -> None:
        prior_df = self.get_prior()
        if prior_df.empty:
            QMessageBox.information(self, "Empty Prior", "Add at least one phenotype first.")
            return
        filepath, _ = QFileDialog.getSaveFileName(
            self,
            "Export Prior Marker Matrix",
            "prior_marker_info.xlsx",
            "Excel Workbook (*.xlsx);;CSV File (*.csv)",
        )
        if not filepath:
            return
        try:
            saved = save_prior_marker_info(prior_df, filepath)
            iris_log("IRIS-Phenotyper", "HITL Ensemble", f"Exported prior matrix to {saved}.")
        except Exception as exc:
            QMessageBox.critical(self, "Export Prior Failed", f"Failed to export prior: {exc}")


class SingleCellEvidenceWidget(QWidget):
    """Multi-modal Stage 4 single-cell inspector: telemetry, FOV crop, and marker/vote plots."""

    jumpToCanvasRequested = Signal(str, float, float, int)

    def __init__(
        self,
        *,
        host_panel: Optional[Any] = None,
        ctx: Optional[Any] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.host_panel = host_panel
        self.ctx = ctx

        self._fov_cache: Dict[str, Optional[Tuple[np.ndarray, Optional[np.ndarray], List[str]]]] = {}
        self._channel_pills: List[QPushButton] = []
        self._channel_names: List[str] = []
        self._selected_channel_indices: Optional[List[int]] = None

        self.current_sample: str = ""
        self.current_pos_x: float = 0.0
        self.current_pos_y: float = 0.0
        self.current_cell_id: int = -1
        self._last_render_payload: Optional[Dict[str, Any]] = None

        self._build_ui()
        self.clear()

    def set_host(self, host_panel: Optional[Any], ctx: Optional[Any] = None) -> None:
        """Update host panel and viewer context references and reset cached FOVs."""
        self.host_panel = host_panel
        self.ctx = ctx
        self._fov_cache.clear()

    def clear_fov_cache(self) -> None:
        """Clear cached FOV crops (call when IRIS dataset changes)."""
        self._fov_cache.clear()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        # Telemetry Banner
        self.telemetry_frame = QFrame()
        self.telemetry_frame.setObjectName("hitlTelemetryCard")
        self.telemetry_frame.setStyleSheet(
            f"QFrame#hitlTelemetryCard {{ background-color: {COLOR_WELL_BG}; "
            f"border: 1px solid {COLOR_CARD_BORDER}; border-radius: 6px; padding: 6px; }}"
        )
        t_lyt = QVBoxLayout(self.telemetry_frame)
        t_lyt.setContentsMargins(8, 6, 8, 6)
        t_lyt.setSpacing(3)

        self.lbl_telem_primary = QLabel("No cell selected.")
        self.lbl_telem_primary.setStyleSheet(
            f"color: {COLOR_TEXT_HEADER}; font-size: 12px; font-weight: bold; "
            "background-color: transparent;"
        )
        self.lbl_telem_primary.setWordWrap(True)
        t_lyt.addWidget(self.lbl_telem_primary)

        self.lbl_telem_secondary = QLabel(
            "Select a flagged cell from the triage queue to inspect multi-modal evidence."
        )
        self.lbl_telem_secondary.setStyleSheet(
            f"color: {COLOR_MUTED}; font-size: 11px; background-color: transparent;"
        )
        self.lbl_telem_secondary.setWordWrap(True)
        t_lyt.addWidget(self.lbl_telem_secondary)

        self.lbl_telem_conflicts = QLabel("")
        self.lbl_telem_conflicts.setStyleSheet(
            f"color: {COLOR_DANGER}; font-size: 11px; font-weight: bold; "
            "background-color: transparent;"
        )
        self.lbl_telem_conflicts.setWordWrap(True)
        self.lbl_telem_conflicts.setVisible(False)
        t_lyt.addWidget(self.lbl_telem_conflicts)

        root.addWidget(self.telemetry_frame)

        # Main Vertical Splitter: FOV Patch Crop (Top) + Quantitative Plots (Bottom)
        splitter = QSplitter(Qt.Vertical)

        # Top Block: Spatial Patch Crop
        crop_card, crop_lyt = create_section_card(
            "Spatial FOV Patch Inspection",
            margins=(8, 6, 8, 8),
            spacing=6,
        )

        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(8)
        self.chk_local_contrast = QCheckBox("Local Contrast")
        self.chk_local_contrast.setChecked(True)
        self.chk_local_contrast.setToolTip("Apply 1st-99.5th percentile stretch on local patch")
        self.chk_local_contrast.toggled.connect(self._render_fov_crop_only)
        ctrl_row.addWidget(self.chk_local_contrast)

        self.btn_crop_all_ch = QPushButton("All Channels")
        self.btn_crop_all_ch.setStyleSheet(BUTTON_SECONDARY)
        self.btn_crop_all_ch.clicked.connect(self._select_all_channels)
        ctrl_row.addWidget(self.btn_crop_all_ch)

        self.btn_crop_top_ch = QPushButton("Top Expressed")
        self.btn_crop_top_ch.setStyleSheet(BUTTON_SECONDARY)
        self.btn_crop_top_ch.clicked.connect(self._select_top_channels)
        ctrl_row.addWidget(self.btn_crop_top_ch)

        ctrl_row.addStretch(1)

        self.btn_jump_canvas = QPushButton("Jump to Cell on IRIS Canvas")
        self.btn_jump_canvas.setStyleSheet(BUTTON_PRIMARY)
        self.btn_jump_canvas.setEnabled(False)
        self.btn_jump_canvas.clicked.connect(self._on_jump_clicked)
        ctrl_row.addWidget(self.btn_jump_canvas)
        crop_lyt.addLayout(ctrl_row)

        self.lbl_canvas_jump_status = QLabel("")
        self.lbl_canvas_jump_status.setStyleSheet(
            "color: #9AA4B2; font-size: 11px; background-color: transparent;"
        )
        self.lbl_canvas_jump_status.setWordWrap(True)
        self.lbl_canvas_jump_status.setVisible(False)
        crop_lyt.addWidget(self.lbl_canvas_jump_status)

        # Channel selector pills scroll bar
        pills_scroll = QScrollArea()
        pills_scroll.setWidgetResizable(True)
        pills_scroll.setFixedHeight(34)
        pills_scroll.setFrameShape(QFrame.NoFrame)
        pills_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.pills_container = QWidget()
        self.pills_layout = QHBoxLayout(self.pills_container)
        self.pills_layout.setContentsMargins(0, 0, 0, 0)
        self.pills_layout.setSpacing(4)
        self.pills_layout.addStretch(1)
        pills_scroll.setWidget(self.pills_container)
        crop_lyt.addWidget(pills_scroll)

        self.fig_crop = Figure(figsize=(5.2, 2.8), dpi=100)
        self.fig_crop.patch.set_facecolor(COLOR_WELL_BG)
        self.canvas_crop = FigureCanvas(self.fig_crop)
        self.canvas_crop.setMinimumHeight(170)
        self.canvas_crop.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        crop_lyt.addWidget(self.canvas_crop, 1)

        splitter.addWidget(crop_card)

        # Bottom Block: Quantitative Dual-Panel Plot (shared QuantitativeProfileWidget)
        quant_card, quant_lyt = create_section_card(
            "Quantitative Marker Profile & Ensemble Votes",
            margins=(8, 6, 8, 8),
            spacing=4,
        )
        self.quant_profile_widget = QuantitativeProfileWidget(parent=self)
        self.quant_profile_widget.btn_figure_studio.setVisible(False)
        self.quant_profile_widget.lbl_profile_title.setVisible(False)
        self.fig_quant = self.quant_profile_widget.fig
        self.canvas_quant = self.quant_profile_widget.canvas
        self.toolbar_quant = self.quant_profile_widget.toolbar
        quant_lyt.addWidget(self.quant_profile_widget, 1)

        splitter.addWidget(quant_card)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 3)

        root.addWidget(splitter, 1)

    def set_canvas_jump_status(self, msg: str, ok: bool = True) -> None:
        """Display non-blocking status feedback for IRIS canvas jump actions.

        Args:
            msg: Status text to show; clears banner when empty.
            ok: Whether the feedback indicates success rather than failure.
        """
        cleaned = str(msg or "").strip()
        if not cleaned:
            self.lbl_canvas_jump_status.clear()
            self.lbl_canvas_jump_status.setVisible(False)
            return
        color = CONFIDENCE_HIGH_COLOR if ok else COLOR_DANGER
        self.lbl_canvas_jump_status.setStyleSheet(
            f"color: {color}; font-size: 11px; font-weight: bold; background-color: transparent;"
        )
        self.lbl_canvas_jump_status.setText(cleaned)
        self.lbl_canvas_jump_status.setVisible(True)

    @staticmethod
    def _draw_canvas_message(fig: Figure, canvas: FigureCanvas, message: str) -> None:
        fig.clear()
        ax = fig.add_subplot(111)
        ax.set_facecolor(COLOR_WELL_BG)
        ax.text(
            0.5,
            0.5,
            message,
            color=COLOR_MUTED,
            ha="center",
            va="center",
            fontsize=10.5,
            wrap=True,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(COLOR_CARD_BORDER)
        canvas.draw_idle()

    def clear(self, message: str = "Select a cell from the triage queue to inspect.") -> None:
        """Reset banner, crop, and quantitative plots to an empty informational state."""
        self.current_sample = ""
        self.current_pos_x = 0.0
        self.current_pos_y = 0.0
        self.current_cell_id = -1
        self._last_render_payload = None
        self.btn_jump_canvas.setEnabled(False)
        self.set_canvas_jump_status("")
        self.lbl_telem_primary.setText("No cell selected.")
        self.lbl_telem_secondary.setText(message)
        self.lbl_telem_conflicts.setVisible(False)
        self._draw_canvas_message(
            self.fig_crop,
            self.canvas_crop,
            "FOV patch crop will appear here when a cell and image FOV are active.",
        )
        self._draw_canvas_message(self.fig_quant, self.canvas_quant, message)

    def _rebuild_channel_pills(
        self,
        channel_names: Sequence[str],
        default_indices: Optional[Sequence[int]] = None,
    ) -> None:
        names = [str(c) for c in channel_names]
        if names == self._channel_names and self._channel_pills:
            return

        while self.pills_layout.count():
            child = self.pills_layout.takeAt(0)
            w = child.widget()
            if w is not None:
                w.deleteLater()
        self._channel_pills.clear()
        self._channel_names = names

        state = getattr(self.ctx, "state", None) if self.ctx is not None else None
        if default_indices is not None:
            active_set = set(int(i) for i in default_indices)
        else:
            active_set = set(range(min(len(names), 4)))

        for idx, ch_name in enumerate(names):
            hex_c = _resolve_channel_hex(ch_name, idx, state=state)
            pill = QPushButton(ch_name)
            pill.setCheckable(True)
            pill.setChecked(idx in active_set)
            pill.setMinimumHeight(24)
            pill.setStyleSheet(
                f"QPushButton {{ background-color: {COLOR_CARD_BG}; color: {COLOR_TEXT_HEADER}; "
                f"border: 1px solid {COLOR_CARD_BORDER}; border-left: 4px solid {hex_c}; "
                "border-radius: 4px; padding: 2px 8px; font-size: 11px; } "
                f"QPushButton:checked {{ background-color: {COLOR_STUDIO}; color: #FFFFFF; "
                f"border: 1px solid {hex_c}; border-left: 4px solid {hex_c}; }}"
            )
            pill.toggled.connect(self._on_channel_pill_toggled)
            self.pills_layout.addWidget(pill)
            self._channel_pills.append(pill)

        self.pills_layout.addStretch(1)
        self._selected_channel_indices = [
            i for i, p in enumerate(self._channel_pills) if p.isChecked()
        ]

    def _on_channel_pill_toggled(self, _checked: bool = False) -> None:
        self._selected_channel_indices = [
            i for i, p in enumerate(self._channel_pills) if p.isChecked()
        ]
        self._render_fov_crop_only()

    def _select_all_channels(self) -> None:
        for p in self._channel_pills:
            p.blockSignals(True)
            p.setChecked(True)
            p.blockSignals(False)
        self._on_channel_pill_toggled()

    def _select_top_channels(self) -> None:
        if not self._channel_names or self._last_render_payload is None:
            return
        row = self._last_render_payload["row"]
        ranked: List[Tuple[float, int]] = []
        for idx, ch in enumerate(self._channel_names):
            val = _extract_first_finite(row, (ch, f"{ch}_mean"))
            score = float(val) if val is not None else 0.0
            if ch.upper() in ("DAPI", "HOECHST", "HOECHST33342"):
                score += 1e6
            ranked.append((score, idx))
        ranked.sort(reverse=True)
        keep = {idx for _, idx in ranked[: min(4, len(ranked))]}
        for i, p in enumerate(self._channel_pills):
            p.blockSignals(True)
            p.setChecked(i in keep)
            p.blockSignals(False)
        self._on_channel_pill_toggled()

    def _resolve_fov_cached(
        self, sample_name: str
    ) -> Optional[Tuple[np.ndarray, Optional[np.ndarray], List[str]]]:
        key = str(sample_name or "").strip()
        if key in self._fov_cache:
            return self._fov_cache[key]
        resolved: Optional[Tuple[np.ndarray, Optional[np.ndarray], List[str]]] = None
        if self.host_panel is not None and hasattr(self.host_panel, "resolve_fov_for_cell_crop"):
            try:
                resolved = self.host_panel.resolve_fov_for_cell_crop(key or None)
            except Exception:
                resolved = None
        self._fov_cache[key] = resolved
        return resolved

    def _on_jump_clicked(self) -> None:
        if self.current_cell_id < 0 and not self.current_sample:
            return
        self.jumpToCanvasRequested.emit(
            self.current_sample,
            float(self.current_pos_x),
            float(self.current_pos_y),
            int(self.current_cell_id),
        )
        if self.host_panel is not None and hasattr(self.host_panel, "jump_to_cell_on_canvas"):
            try:
                jumped = bool(
                    self.host_panel.jump_to_cell_on_canvas(
                        self.current_sample,
                        float(self.current_pos_x),
                        float(self.current_pos_y),
                        int(self.current_cell_id),
                    )
                )
                if jumped:
                    self.set_canvas_jump_status(
                        f"Centered IRIS canvas on {self.current_sample} (cell {self.current_cell_id}).",
                        ok=True,
                    )
                    return
                self.set_canvas_jump_status(
                    f"Unable to locate '{self.current_sample}' on active IRIS canvas.",
                    ok=False,
                )
                return
            except Exception as exc:
                self.set_canvas_jump_status(f"Canvas jump failed: {exc}", ok=False)
                return
        viewer = getattr(self.ctx, "viewer", None) if self.ctx is not None else None
        if viewer is not None and hasattr(viewer, "camera"):
            try:
                viewer.camera.center = (float(self.current_pos_y), float(self.current_pos_x))
                viewer.camera.zoom = max(float(getattr(viewer.camera, "zoom", 1.0)), 4.0)
                self.set_canvas_jump_status(
                    f"Centered IRIS canvas on cell {self.current_cell_id}.",
                    ok=True,
                )
                return
            except Exception as exc:
                self.set_canvas_jump_status(f"Canvas jump failed: {exc}", ok=False)
                return
        self.set_canvas_jump_status("No active IRIS canvas available.", ok=False)

    def _render_fov_crop_only(self) -> None:
        if self._last_render_payload is None:
            return
        self._render_fov_crop(self._last_render_payload["row"])

    def _render_fov_crop(self, row: Mapping[str, Any]) -> None:
        fov = self._resolve_fov_cached(self.current_sample)
        if fov is None:
            self._rebuild_channel_pills([])
            self._draw_canvas_message(
                self.fig_crop,
                self.canvas_crop,
                f"Image FOV unavailable for '{self.current_sample or 'Sample'}' "
                "(external tabular cohort or unloaded image).",
            )
            return

        img_chw, mask_hw, ch_names = fov
        if img_chw is None or getattr(img_chw, "size", 0) == 0:
            self._draw_canvas_message(
                self.fig_crop,
                self.canvas_crop,
                "Active FOV image array is unavailable for patch rendering.",
            )
            return

        mask_2d = _coerce_mask_2d(mask_hw)
        img_coerced = _coerce_patch_image_chw(img_chw, mask_2d)
        if img_coerced.ndim < 3 or img_coerced.shape[1] <= 0 or img_coerced.shape[2] <= 0:
            self._draw_canvas_message(
                self.fig_crop,
                self.canvas_crop,
                "Active FOV lacks valid image dimensions for patch rendering.",
            )
            return

        h, w = int(img_coerced.shape[1]), int(img_coerced.shape[2])
        px = int(round(self.current_pos_x)) if np.isfinite(self.current_pos_x) else -1
        py = int(round(self.current_pos_y)) if np.isfinite(self.current_pos_y) else -1
        if (
            not np.isfinite(self.current_pos_x)
            or not np.isfinite(self.current_pos_y)
            or px < 0
            or py < 0
            or px >= w
            or py >= h
            or (px == 0 and py == 0 and mask_2d is not None and not np.any(mask_2d))
        ):
            self._draw_canvas_message(
                self.fig_crop,
                self.canvas_crop,
                f"Spatial coordinates ({self.current_pos_x:.1f}, {self.current_pos_y:.1f}) "
                f"are unavailable or outside FOV bounds ({w} x {h}).",
            )
            return

        self._rebuild_channel_pills(ch_names)
        chosen_indices = (
            list(self._selected_channel_indices)
            if self._selected_channel_indices is not None
            else list(range(min(len(ch_names), 4)))
        )

        state = getattr(self.ctx, "state", None) if self.ctx is not None else None
        radius = 46
        target_id_cand = extract_positive_cell_id(
            row, ("_orig_object_number", "ObjectNumber", "object_number", "cell_id")
        )
        sub_mask, target_id_int, (pr0, pc0, pr1, pc1) = resolve_patch_mask_and_target_id(
            mask_2d,
            self.current_pos_x,
            self.current_pos_y,
            radius,
            h,
            w,
            target_cell_id=target_id_cand,
        )

        rgb = render_composite_patch(
            img_coerced,
            mask_2d,
            ch_names,
            self.current_pos_x,
            self.current_pos_y,
            target_cell_id=target_id_cand,
            radius=radius,
            active_channels=chosen_indices,
            local_contrast=bool(self.chk_local_contrast.isChecked()),
            state=state,
            contour_thickness=0.0,
        )

        self.fig_crop.clear()
        ax = self.fig_crop.add_subplot(111)
        ax.set_facecolor(COLOR_WELL_BG)
        ax.imshow(rgb, origin="upper", interpolation="nearest")

        target_polylines, neighbor_polylines = extract_patch_contour_polylines(
            sub_mask, target_id_int
        )
        for cnt in neighbor_polylines:
            ax.plot(
                cnt[:, 1],
                cnt[:, 0],
                color="#CFD8DC",
                linewidth=0.9,
                linestyle="--",
                alpha=0.55,
            )
        target_drawn = False
        for cnt in target_polylines:
            ax.plot(
                cnt[:, 1],
                cnt[:, 0],
                color="#00E5FF",
                linewidth=2.0,
                linestyle="-",
                alpha=0.95,
            )
            target_drawn = True

        if not target_drawn:
            cx_loc = self.current_pos_x - pc0
            cy_loc = self.current_pos_y - pr0
            ax.plot(
                cx_loc,
                cy_loc,
                marker="+",
                markersize=12,
                color="#00E5FF",
                markeredgewidth=1.8,
            )
            reticle_r = min(10.0, max(4.0, float(radius) / 4.0))
            ax.add_patch(
                Circle(
                    (cx_loc, cy_loc),
                    radius=reticle_r,
                    fill=False,
                    edgecolor="#00E5FF",
                    linewidth=1.5,
                    linestyle="--",
                    alpha=0.9,
                )
            )

        ax.set_xlim(-0.5, (pc1 - pc0) - 0.5)
        ax.set_ylim((pr1 - pr0) - 0.5, -0.5)
        ax.tick_params(colors=COLOR_MUTED, labelsize=7)
        for sp in ax.spines.values():
            sp.set_color(COLOR_CARD_BORDER)
        ax.set_title(
            f"{self.current_sample} | cell_id={self.current_cell_id} "
            f"(X={self.current_pos_x:.1f}, Y={self.current_pos_y:.1f})",
            color=COLOR_TEXT_HEADER,
            fontsize=9.5,
            fontweight="bold",
        )
        self.fig_crop.tight_layout()
        self.canvas_crop.draw_idle()

    def draw_quantitative_figure(
        self,
        fig: Figure,
        payload: Optional[Dict[str, Any]] = None,
        *,
        is_dark: bool = True,
        title: Optional[str] = None,
    ) -> None:
        """Render the dual-panel quantitative evidence plot onto *fig*."""
        data = payload or self._last_render_payload
        if data is None:
            return

        row: Mapping[str, Any] = data["row"]
        markers: List[str] = list(data["markers"])
        cal_thresh_df: Optional[pd.DataFrame] = data.get("cal_thresh_df")
        prior: Optional[pd.DataFrame] = data.get("prior")
        cofactor: float = float(data.get("cofactor", _DEFAULT_COFACTOR))
        class_names: List[str] = list(data.get("class_names", []))
        probs_row: Optional[np.ndarray] = data.get("probs_row")
        model_names: List[str] = list(data.get("model_names", []))
        ensemble_weights: Dict[str, float] = dict(data.get("ensemble_weights", {}))

        candidate = str(row.get("candidate_label", row.get("ensemble_label", "")))
        prior_row = (
            prior.loc[candidate]
            if prior is not None and candidate in prior.index
            else None
        )
        vote_cols = [f"pred_{m}" for m in model_names if f"pred_{m}" in row]

        draw_quantitative_profile_figure(
            fig,
            row,
            markers,
            model_vote_cols=vote_cols,
            prior_row=prior_row,
            title=title or "",
            cofactor=cofactor,
            cal_thresh_df=cal_thresh_df,
            class_names=class_names,
            probs_row=probs_row,
            model_names=model_names,
            ensemble_weights=ensemble_weights,
            is_dark=is_dark,
        )

    def set_cell_evidence(
        self,
        row: Mapping[str, Any],
        *,
        markers: Sequence[str],
        cal_thresh_df: Optional[pd.DataFrame] = None,
        prior: Optional[pd.DataFrame] = None,
        cofactor: float = _DEFAULT_COFACTOR,
        conflict_thresh: float = CONFLICT_VIOLATION_THRESHOLD,
        class_names: Sequence[str] = (),
        probs_row: Optional[np.ndarray] = None,
        model_names: Sequence[str] = (),
        ensemble_weights: Optional[Mapping[str, float]] = None,
    ) -> None:
        """Populate telemetry banner, spatial patch crop, and dual-panel plots for a cell."""
        cid_val = extract_positive_cell_id(row, ("cell_id", "_orig_object_number", "ObjectNumber"))
        if cid_val is None:
            fallback_cid = _extract_first_finite(row, ("cell_id", "_orig_object_number", "ObjectNumber"))
            self.current_cell_id = int(round(fallback_cid)) if fallback_cid is not None else -1
        else:
            self.current_cell_id = cid_val
        self.current_sample = str(row.get("file", row.get("sample_id", "Sample_1")) or "Sample_1")
        px = _extract_first_finite(
            row, ("voron_x", "Pos_X", "pos_x", "centroid_x", "Centroid_X", "x")
        )
        py = _extract_first_finite(
            row, ("voron_y", "Pos_Y", "pos_y", "centroid_y", "Centroid_Y", "y")
        )
        self.current_pos_x = float(px) if px is not None else 0.0
        self.current_pos_y = float(py) if py is not None else 0.0

        has_viewer_or_coords = (px is not None and py is not None) and (
            self.host_panel is not None or getattr(self.ctx, "viewer", None) is not None
        )
        self.btn_jump_canvas.setEnabled(bool(has_viewer_or_coords))

        cand = str(row.get("candidate_label", row.get("ensemble_label", "Unassigned")))
        top2 = str(row.get("top2_candidates", "N/A"))
        agree = float(row.get("ensemble_agreement", 0.0) or 0.0)
        conf = float(row.get("ensemble_confidence", 0.0) or 0.0)
        conf_lvl = str(row.get("confidence_level", "LOW"))
        flags = str(row.get("triage_flags", "none"))
        conflicts = str(row.get("conflict_details", "") or "").strip()
        h_label = str(row.get("human_label", "") or "").strip()
        r_status = str(row.get("review_status", "pending"))

        review_tag = f" | Review: {r_status}" + (f" ({h_label})" if h_label else "")
        self.lbl_telem_primary.setText(
            f"cell_id={self.current_cell_id} | Sample: {self.current_sample} | "
            f"Candidate: {cand} [{conf_lvl}]{review_tag}"
        )
        self.lbl_telem_secondary.setText(
            f"Top-2: {top2} | Agreement: {agree * 100.0:.0f}% | "
            f"Confidence: {conf * 100.0:.1f}% | Triage Flags: {flags}"
        )
        if conflicts:
            self.lbl_telem_conflicts.setText(f"Conflict Details: {conflicts}")
            self.lbl_telem_conflicts.setVisible(True)
        else:
            self.lbl_telem_conflicts.setVisible(False)

        self._last_render_payload = {
            "row": dict(row),
            "markers": [str(m) for m in markers],
            "cal_thresh_df": cal_thresh_df,
            "prior": prior,
            "cofactor": float(cofactor),
            "conflict_thresh": float(conflict_thresh),
            "class_names": [str(c) for c in class_names],
            "probs_row": np.asarray(probs_row, dtype=float) if probs_row is not None else None,
            "model_names": [str(m) for m in model_names],
            "ensemble_weights": dict(ensemble_weights or {}),
        }

        self._render_fov_crop(row)
        candidate = str(row.get("candidate_label", row.get("ensemble_label", "")))
        prior_row = (
            prior.loc[candidate]
            if prior is not None and candidate in prior.index
            else None
        )
        vote_cols = [f"pred_{m}" for m in model_names if f"pred_{m}" in row]
        self.quant_profile_widget.update_profile(
            row,
            markers,
            model_vote_cols=vote_cols,
            prior_row=prior_row,
            title="",
            cofactor=float(cofactor),
            cal_thresh_df=cal_thresh_df,
            class_names=class_names,
            probs_row=probs_row,
            model_names=model_names,
            ensemble_weights=ensemble_weights,
        )
        self.set_canvas_jump_status("")


__all__ = [
    "DEFAULT_CELLTYPE_PALETTE",
    "PriorMarkerMatrixWidget",
    "QuantitativeProfileWidget",
    "SingleCellEvidenceWidget",
    "combine_whole_cell_mask",
    "draw_quantitative_profile_figure",
    "extract_patch_contour_polylines",
    "extract_positive_cell_id",
    "render_composite_patch",
    "resolve_patch_mask_and_target_id",
    "split_compartment_masks",
]
