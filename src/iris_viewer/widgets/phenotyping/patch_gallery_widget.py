"""Interactive Spatial Patch Gallery and Configuration Pop-up Dialogs for HITL Phenotyping.

Provides:
- ``DiskBackedFOVPatchProvider``: LRU-cached image & mask resolver across host IRIS state
  and an optional recursive external image/mask folder.
- ``SpatialPatchGalleryWidget``: Multi-tile composite FOV patch browser with stay-open
  channel menu, live color/contour controls, canvas jump, and IRIS Grid mosaic pop-out.
- ``IRISGridDialog``: Interactive pan/zoom mosaic window supporting 2x2..8x8 spatial
  patch grids with crisp vector contours and optional Stage 4 quick-adjudication hooks.
- ``ChannelRolesDialog``: Pop-up batch channel-role manager (Phenotyping / Exclude / Technical).
- ``PriorMarkerMatrixDialog``: Pop-up full-screen prior matrix editor with live filtering.
- ``QuantitativeProfileDialog``: Pop-up quantitative marker Z-score & vote profile dialog.
"""
from __future__ import annotations

import inspect
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
import tifffile
from qtpy.QtCore import QPoint, QPointF, QRect, QRectF, QSize, Qt, Signal
from qtpy.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetrics,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from qtpy.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGraphicsPathItem,
    QGraphicsPixmapItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsSimpleTextItem,
    QGraphicsTextItem,
    QGraphicsView,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLayout,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)
from scipy.ndimage import find_objects
from skimage.measure import find_contours

from iris_common.logging import iris_log
from iris_common.widgets.theme import (
    BUTTON_CTA,
    BUTTON_DANGER,
    BUTTON_PRIMARY,
    BUTTON_SECONDARY,
    COLOR_CARD_BG,
    COLOR_CARD_BORDER,
    COLOR_DANGER,
    COLOR_INFO,
    COLOR_INPUT_BORDER,
    COLOR_MUTED,
    COLOR_STUDIO,
    COLOR_STUDIO_BORDER,
    COLOR_TEXT_HEADER,
    COLOR_WELL_BG,
    CONFIDENCE_HIGH_COLOR,
    DIALOG_DARK_THEME,
    POPOUT_BUTTON_STYLE,
    configure_independent_window,
    create_section_card,
    style_section_header,
)
from iris_phenotyper.hitl_ensemble.schema_bridge import (
    build_prior_from_rules,
    classify_default_channel_roles,
)
from iris_viewer.io.loaders import (
    load_multichannel_tiff,
    probe_ome_channel_names,
    probe_panel_metadata,
)
from iris_viewer.widgets.phenotyping.ensemble_inspector_widgets import (
    PriorMarkerMatrixWidget,
    QuantitativeProfileWidget,
    _extract_first_finite,
    _resolve_channel_hex,
    combine_whole_cell_mask,
    extract_positive_cell_id,
    render_composite_patch,
    resolve_patch_mask_and_target_id,
    split_compartment_masks,
)

_IMAGE_SUFFIXES: Tuple[str, ...] = (
    "_image.ome.tiff",
    "_image.ome.tif",
    "_image.qptiff",
    "_image.tiff",
    "_image.tif",
)
_OME_SUFFIXES: Tuple[str, ...] = (".ome.tiff", ".ome.tif")
_MASK_SUFFIXES: Tuple[str, ...] = (
    "_final_curated_mask.ome.tiff",
    "_final_curated_mask.ome.tif",
    "_final_curated_mask.tiff",
    "_final_curated_mask.tif",
    "_curated_mask.ome.tiff",
    "_curated_mask.ome.tif",
    "_curated_mask.tiff",
    "_curated_mask.tif",
    "_whole_cell_mask.ome.tiff",
    "_whole_cell_mask.ome.tif",
    "_whole_cell_mask.tiff",
    "_whole_cell_mask.tif",
    "_cellpose_cyto_mask.ome.tiff",
    "_cellpose_cyto_mask.ome.tif",
    "_cellpose_cyto_mask.tiff",
    "_cellpose_cyto_mask.tif",
    "_segmentation_mask.ome.tiff",
    "_segmentation_mask.ome.tif",
    "_segmentation_mask.tiff",
    "_segmentation_mask.tif",
    "_cyto_mask.tiff",
    "_cyto_mask.tif",
    "_nuclear_mask.tiff",
    "_nuclear_mask.tif",
    "_whole_cell.tiff",
    "_whole_cell.tif",
    "_cellpose_cyto.tiff",
    "_cellpose_cyto.tif",
    "_mask.ome.tiff",
    "_mask.ome.tif",
    "_mask.tiff",
    "_mask.tif",
)
_GENERIC_MASK_STEMS = frozenset(
    {
        "mask",
        "whole_cell",
        "whole_cell_mask",
        "cellpose_cyto",
        "cellpose_cyto_mask",
        "cyto_mask",
        "nuclear_mask",
        "segmentation_mask",
    }
)
_MASK_DIR_NAMES = frozenset({"iris_masks", "masks", "segmentation"})
_EXCLUDED_QC_NAMES = frozenset(
    {
        "exclusion_mask.tiff",
        "exclusion_mask.tif",
        "annotated_regions_mask.tiff",
        "annotated_regions_mask.tif",
    }
)
_ROLE_DISPLAY_TO_CANON: Dict[str, str] = {
    "Phenotyping": "phenotyping",
    "Exclude": "functional_state",
    "Technical": "technical",
}

_CHANNELS_MENU_QSS = (
    f"QMenu {{ background-color: {COLOR_CARD_BG}; color: {COLOR_TEXT_HEADER}; "
    f"border: 1px solid {COLOR_INPUT_BORDER}; border-radius: 6px; padding: 6px; }}"
)


def _normalize_sample_key(name: Any) -> str:
    """Normalize sample identifiers across filenames, OME/QPTIFF suffixes, and whitespace."""
    s = str(name or "").strip()
    if not s:
        return ""
    s = Path(s).name
    low = s.lower()
    for sfx in (
        *_IMAGE_SUFFIXES,
        *_MASK_SUFFIXES,
        *_OME_SUFFIXES,
        ".qptiff",
        ".tiff",
        ".tif",
    ):
        if low.endswith(sfx):
            s = s[: -len(sfx)]
            low = s.lower()
            break
    if low.endswith("_image"):
        s = s[:-6]
    return s.strip().lower()


def _strip_tiff_ext(filename: str) -> str:
    low = filename.lower()
    for sfx in (".ome.tiff", ".ome.tif", ".qptiff", ".tiff", ".tif"):
        if low.endswith(sfx):
            return filename[: -len(sfx)]
    return Path(filename).stem


def _coerce_chw(arr: Any, mask_hw: Optional[np.ndarray] = None) -> Any:
    """Coerce ``(C, H, W)``, ``(H, W, C)`` (``C <= 64``), or ``(H, W)`` to ``(C, H, W)`` lazily."""
    is_lazy = hasattr(arr, "compute")
    out = arr if is_lazy else np.asarray(arr)
    while out.ndim > 3 and out.shape[0] == 1:
        out = out[0]
    if out.ndim == 4:
        out = out[0]
    if out.ndim == 2:
        return out[np.newaxis, ...]
    if out.ndim == 3:
        if mask_hw is not None and getattr(mask_hw, "ndim", 0) == 2:
            mh, mw = int(mask_hw.shape[0]), int(mask_hw.shape[1])
            if (
                out.shape[0] == mh
                and out.shape[1] == mw
                and out.shape[2] <= 64
                and out.shape[2] != mh
            ):
                return out.transpose((2, 0, 1)) if is_lazy else np.moveaxis(out, -1, 0)
            if out.shape[1] == mh and out.shape[2] == mw:
                return out
        if out.shape[2] <= 64 and (
            (out.shape[0] > 64 and out.shape[1] > 64)
            or (out.shape[0] > out.shape[2] and out.shape[1] > out.shape[2])
        ):
            return out.transpose((2, 0, 1)) if is_lazy else np.moveaxis(out, -1, 0)
    return out


def _coerce_2d_mask(mask_arr: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """Coerce a 2D or multi-plane nuclear+cytoplasm mask into a solid whole-cell 2D mask."""
    return combine_whole_cell_mask(mask_arr)


def _sanitize_scale_calibration(
    scale_factor: float,
    calibrated: bool,
) -> Tuple[float, bool]:
    """Normalize a physical scale factor (µm/px) and boolean calibration flag."""
    try:
        sf = float(scale_factor)
    except (TypeError, ValueError):
        sf = 1.0
    if not np.isfinite(sf) or sf <= 0.0:
        sf = 1.0
    return sf, bool(calibrated)


def _rescale_radius_spinbox(
    spin: QDoubleSpinBox,
    prev_scale: float,
    prev_calibrated: bool,
    new_scale: float,
    new_calibrated: bool,
    *,
    base_min_px: float = 20.0,
    base_max_px: float = 100.0,
    base_step_px: float = 5.0,
) -> Tuple[float, bool]:
    """Rescale a pixel/µm radius spinbox while preserving underlying pixel radius."""
    sf, is_cal = _sanitize_scale_calibration(new_scale, new_calibrated)
    prev_eff = (
        float(prev_scale)
        if (prev_calibrated and float(prev_scale) > 0.0)
        else 1.0
    )
    new_eff = sf if is_cal else 1.0

    spin.blockSignals(True)
    try:
        val = float(spin.value())
        px_val = val / prev_eff if prev_eff > 0.0 else val
        new_val = px_val * new_eff
        if not is_cal:
            new_val = float(round(new_val))
        min_val = round(base_min_px * new_eff, 1) if is_cal else float(base_min_px)
        if min_val <= 0.0:
            min_val = 0.5
        max_val = (
            max(float(base_max_px), round(base_max_px * new_eff, 1))
            if is_cal
            else float(base_max_px)
        )
        spin.setRange(min_val, max_val)
        spin.setDecimals(1 if is_cal else 0)
        spin.setSingleStep(
            round(max(0.5, base_step_px * new_eff), 1)
            if is_cal
            else float(base_step_px)
        )
        spin.setSuffix(" \u00b5m" if is_cal else " px")
        spin.setValue(max(min_val, min(max_val, new_val)))
    finally:
        spin.blockSignals(False)
    return sf, is_cal


def _resolve_radius_px(
    spin: QDoubleSpinBox,
    scale_factor: float,
    calibrated: bool,
    *,
    min_px: int = 4,
) -> int:
    """Convert a pixel/µm radius spinbox value back to integer pixels."""
    eff = (
        float(scale_factor)
        if (calibrated and float(scale_factor) > 0.0)
        else 1.0
    )
    return max(min_px, int(round(float(spin.value()) / eff)))


def _extract_patch_contour_polylines(
    sub_mask: Optional[np.ndarray],
    target_id: int,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Extract per-instance target and neighbor contour polylines via marching squares."""
    if sub_mask is None or sub_mask.size == 0:
        return [], []

    sh, sw = int(sub_mask.shape[0]), int(sub_mask.shape[1])
    if not np.any(sub_mask > 0):
        return [], []

    target_polys: List[np.ndarray] = []
    neighbor_polys: List[np.ndarray] = []

    lbl_arr = sub_mask if np.issubdtype(sub_mask.dtype, np.integer) and np.min(sub_mask) >= 0 else np.maximum(sub_mask, 0).astype(np.int64)
    obj_slices = find_objects(lbl_arr)
    for cid_idx, sl in enumerate(obj_slices):
        if sl is None:
            continue
        cid = cid_idx + 1
        r0 = max(0, int(sl[0].start) - 1)
        r1 = min(sh, int(sl[0].stop) + 1)
        c0 = max(0, int(sl[1].start) - 1)
        c1 = min(sw, int(sl[1].stop) + 1)
        patch_bin = (lbl_arr[r0:r1, c0:c1] == cid).astype(np.float32)
        if not np.any(patch_bin > 0):
            continue
        contours = find_contours(patch_bin, 0.5)
        dest = target_polys if cid == target_id else neighbor_polys
        for cnt in contours:
            if len(cnt) >= 2:
                shifted = cnt.copy()
                shifted[:, 0] += float(r0)
                shifted[:, 1] += float(c0)
                dest.append(shifted)

    return target_polys, neighbor_polys


def _build_contour_path(
    polylines: Sequence[np.ndarray],
    scale_x: float,
    scale_y: float,
    left_pad: float,
    top_pad: float,
) -> QPainterPath:
    """Build a display-space ``QPainterPath`` from ``(row, col)`` contour polylines."""
    path = QPainterPath()
    for cnt in polylines:
        if len(cnt) < 2:
            continue
        x0 = (float(cnt[0, 1]) + left_pad + 0.5) * scale_x
        y0 = (float(cnt[0, 0]) + top_pad + 0.5) * scale_y
        path.moveTo(x0, y0)
        for pt in cnt[1:]:
            path.lineTo(
                (float(pt[1]) + left_pad + 0.5) * scale_x,
                (float(pt[0]) + top_pad + 0.5) * scale_y,
            )
    return path


def _rgb_float_to_qpixmap(rgb: np.ndarray) -> QPixmap:
    arr = np.clip(np.asarray(rgb, dtype=np.float32), 0.0, 1.0)
    u8 = np.ascontiguousarray((arr * 255.0 + 0.5).astype(np.uint8))
    h, w = int(u8.shape[0]), int(u8.shape[1])
    qimg = QImage(u8.data, w, h, w * 3, QImage.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


def _color_to_hex_and_rgb(
    color_val: Any,
    fallback_hex: str = "#448AFF",
) -> Tuple[str, Tuple[float, float, float]]:
    """Normalize a QColor, hex string, color name, or RGB tuple to ``(#RRGGBB, (r, g, b))``."""
    if isinstance(color_val, QColor) and color_val.isValid():
        hx = color_val.name()
        rgb = mcolors.to_rgb(hx)
        return hx, (float(rgb[0]), float(rgb[1]), float(rgb[2]))
    if isinstance(color_val, str) and mcolors.is_color_like(color_val.strip()):
        hx = mcolors.to_hex(color_val.strip())
        rgb = mcolors.to_rgb(hx)
        return hx, (float(rgb[0]), float(rgb[1]), float(rgb[2]))
    if isinstance(color_val, (tuple, list, np.ndarray)) and len(color_val) >= 3:
        vals = [float(color_val[0]), float(color_val[1]), float(color_val[2])]
        if max(vals) > 1.0:
            vals = [v / 255.0 for v in vals]
        clipped = (
            float(np.clip(vals[0], 0.0, 1.0)),
            float(np.clip(vals[1], 0.0, 1.0)),
            float(np.clip(vals[2], 0.0, 1.0)),
        )
        return mcolors.to_hex(clipped), clipped
    rgb = mcolors.to_rgb(fallback_hex)
    return fallback_hex, (float(rgb[0]), float(rgb[1]), float(rgb[2]))


def _contrast_text_for_hex(hex_color: str) -> str:
    """Return WCAG-contrasting dark or white foreground hex for *hex_color*."""
    rgb = mcolors.to_rgb(hex_color)
    lum = 0.2126 * float(rgb[0]) + 0.7152 * float(rgb[1]) + 0.0722 * float(rgb[2])
    return "#111111" if lum > 0.50 else "#FFFFFF"


def _solid_swatch_qss(hex_color: str) -> str:
    """Return vivid solid color swatch button QSS with WCAG contrast text."""
    fg = _contrast_text_for_hex(hex_color)
    return (
        f"QPushButton {{ background-color: {hex_color}; color: {fg}; font-weight: bold; "
        f"border: 1px solid {COLOR_INPUT_BORDER}; border-radius: 4px; padding: 3px 8px; font-size: 11px; }} "
        "QPushButton:hover { border: 1px solid #FFFFFF; }"
    )


def _channel_swatch_qss(hex_color: str) -> str:
    """Return compact square channel color swatch button QSS."""
    return (
        f"QPushButton {{ background-color: {hex_color}; border: 1px solid {COLOR_INPUT_BORDER}; "
        "border-radius: 3px; padding: 0px; }"
    )


def _channel_pill_qss(hex_color: str) -> str:
    """Return checkable channel selector pill QSS with a left color accent."""
    return (
        f"QPushButton {{ background-color: {COLOR_CARD_BG}; color: {COLOR_TEXT_HEADER}; text-align: left; "
        f"border: 1px solid {COLOR_CARD_BORDER}; border-left: 3px solid {hex_color}; "
        "border-radius: 4px; padding: 2px 7px; font-size: 11px; } "
        f"QPushButton:checked {{ background-color: {COLOR_STUDIO}; color: #FFFFFF; "
        f"border: 1px solid {hex_color}; border-left: 3px solid {hex_color}; }}"
    )


def _invoke_adjudication_callback(cb: Optional[Callable[..., Any]], *args: Any) -> Any:
    """Invoke an adjudication callback gracefully across 0-, 1-, or 2-argument signatures."""
    if cb is None:
        return None
    try:
        sig = inspect.signature(cb)
        params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
    except (TypeError, ValueError):
        params = []
        has_varargs = True

    if has_varargs:
        return cb(*args)
    n_pos = len(params)
    if n_pos == 0:
        return cb()
    if n_pos == 1:
        # Handle single-argument apply_phenotype(label) vs action(rows/row)
        if len(args) >= 2 and params[0].name.lower() in ("label", "phenotype", "name", "target_label"):
            return cb(args[1])
        first_name = params[0].name.lower()
        if first_name in ("row", "cell", "cell_row") and isinstance(args[0], list):
            return cb(args[0][0] if args[0] else None)
        return cb(args[0])
    if len(args) >= 2 and params[0].name.lower() in ("row", "cell", "cell_row") and isinstance(args[0], list):
        return cb(args[0][0] if args[0] else None, *args[1:n_pos])
    return cb(*args[:n_pos])


class DiskBackedFOVPatchProvider:
    """LRU-cached FOV image & mask resolver backed by host IRIS panel and/or disk folder."""

    def __init__(
        self,
        host_panel: Optional[Any] = None,
        external_folder: Optional[str] = None,
        *,
        max_entries: int = 8,
    ) -> None:
        self.host_panel = host_panel
        self.external_folder: Optional[Path] = None
        self._max_entries = max(1, int(max_entries))
        self._default_channel_names: List[str] = []
        self._image_index: Dict[str, Tuple[int, Path]] = {}
        self._mask_index: Dict[str, Tuple[int, Path]] = {}
        self._mask_candidates: Dict[str, List[Tuple[int, Path]]] = {}
        self._expected_sample_cell_counts: Dict[str, int] = {}
        self._mask_cell_count_cache: Dict[Path, Optional[int]] = {}
        self._resolved_mask_cache: Dict[str, Optional[Path]] = {}
        self._fov_contrast_limits: Dict[str, List[Tuple[float, float]]] = {}
        self._cache: OrderedDict[
            str, Tuple[Any, Optional[np.ndarray], List[str]]
        ] = OrderedDict()
        self._nuclear_mask_cache: OrderedDict[str, Optional[np.ndarray]] = OrderedDict()

        if external_folder:
            self.set_external_folder(external_folder)

    def set_host_panel(self, host_panel: Optional[Any]) -> None:
        """Update the optional host panel and clear the FOV LRU cache."""
        self.host_panel = host_panel
        self.clear_cache()

    def set_default_channel_names(self, channel_names: Sequence[str]) -> None:
        """Provide fallback marker names for non-OME disk TIFFs."""
        self._default_channel_names = [str(c).strip() for c in channel_names if str(c).strip()]

    def set_expected_sample_cell_counts(self, counts: Mapping[str, int]) -> None:
        """Store expected per-sample cell counts to disambiguate multiple mask candidates."""
        updated: Dict[str, int] = {}
        for raw_key, raw_val in (counts or {}).items():
            norm_key = _normalize_sample_key(raw_key)
            if not norm_key or raw_val is None:
                continue
            try:
                ival = int(raw_val)
            except (TypeError, ValueError):
                continue
            if ival > 0:
                updated[norm_key] = ival
        if updated != self._expected_sample_cell_counts:
            self._expected_sample_cell_counts = updated
            self._resolved_mask_cache.clear()
            self._cache.clear()
            self._nuclear_mask_cache.clear()

    def clear_cache(self) -> None:
        """Evict all cached FOV arrays and whole-FOV contrast limits."""
        self._cache.clear()
        self._nuclear_mask_cache.clear()
        self._resolved_mask_cache.clear()
        self._fov_contrast_limits.clear()

    def has_external_folder(self) -> bool:
        """Return True if an external folder is linked."""
        return self.external_folder is not None and self.external_folder.is_dir()

    def indexed_samples(self) -> List[str]:
        """Return sorted normalized sample keys discovered in the linked folder."""
        return sorted(self._image_index.keys())

    @staticmethod
    def _classify_tiff_file(path: Path, root: Path) -> Tuple[str, int, str]:
        """Classify a TIFF file as ``('mask' | 'image' | 'skip', priority, sample_key)``."""
        fname = path.name
        low = fname.lower()
        if fname.startswith(".") or low in _EXCLUDED_QC_NAMES:
            return "skip", 99, ""

        try:
            rel_parts = [p.lower() for p in path.relative_to(root).parts[:-1]]
        except ValueError:
            rel_parts = [p.lower() for p in path.parts[:-1]]

        if any(part.startswith(".") for part in rel_parts):
            return "skip", 99, ""

        root_low = root.name.lower()
        in_mask_dir = any(part in _MASK_DIR_NAMES for part in rel_parts) or (
            root_low in _MASK_DIR_NAMES
        )
        is_image_explicit = any(low.endswith(sfx) for sfx in _IMAGE_SUFFIXES)
        is_mask_named = any(low.endswith(sfx) for sfx in _MASK_SUFFIXES) or (
            not is_image_explicit
            and (
                "final_curated" in low
                or "curated" in low
                or "whole_cell" in low
                or ("cellpose" in low and "cyto" in low)
                or "mask" in low
                or in_mask_dir
            )
        )

        if is_mask_named:
            if "final_curated" in low or "curated" in low:
                prio = -1
            elif "whole_cell" in low:
                prio = 0
            elif "cellpose" in low and "cyto" in low:
                prio = 1
            elif in_mask_dir and "mask" in low:
                prio = 2
            elif "cyto" in low:
                prio = 3
            else:
                prio = 4

            parent_name = path.parent.name
            parent_low = parent_name.lower()
            is_sample_subdir = (
                path.parent != root
                and parent_low not in _MASK_DIR_NAMES
                and parent_low != root_low
            )
            if in_mask_dir and is_sample_subdir:
                return "mask", prio, _normalize_sample_key(parent_name)

            stem_no_ext = _strip_tiff_ext(fname)
            if stem_no_ext.lower() in _GENERIC_MASK_STEMS and rel_parts and is_sample_subdir:
                return "mask", prio, _normalize_sample_key(parent_name)
            return "mask", prio, _normalize_sample_key(fname)

        if is_image_explicit:
            prio = 0 if ".ome." in low else 1
        elif any(low.endswith(sfx) for sfx in _OME_SUFFIXES):
            prio = 2
        else:
            prio = 3
        return "image", prio, _normalize_sample_key(fname)

    def set_external_folder(self, folder_path: Optional[str]) -> Dict[str, int]:
        """Recursively index TIFF/OME-TIFF image and mask files inside *folder_path*."""
        self._image_index.clear()
        self._mask_index.clear()
        self._mask_candidates.clear()
        self._mask_cell_count_cache.clear()
        self.clear_cache()

        if not folder_path:
            self.external_folder = None
            return {"images": 0, "masks": 0}

        root = Path(folder_path)
        if not root.is_dir():
            self.external_folder = None
            return {"images": 0, "masks": 0}

        self.external_folder = root
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix.lower() not in (".tif", ".tiff", ".qptiff"):
                continue
            kind, prio, key = self._classify_tiff_file(path, root)
            if kind == "skip" or not key:
                continue
            if kind == "image":
                prev = self._image_index.get(key)
                if prev is None or prio < prev[0]:
                    self._image_index[key] = (prio, path)
            elif kind == "mask":
                self._mask_candidates.setdefault(key, []).append((prio, path))
                prev = self._mask_index.get(key)
                if prev is None or prio < prev[0]:
                    self._mask_index[key] = (prio, path)

        for key, cands in self._mask_candidates.items():
            cands.sort(key=lambda item: (item[0], str(item[1])))

        return {"images": len(self._image_index), "masks": len(self._mask_index)}

    @staticmethod
    def _lookup_indexed(
        index: Mapping[str, Tuple[int, Path]],
        sample_id: Optional[str],
    ) -> Optional[Path]:
        if not index:
            return None
        key = _normalize_sample_key(sample_id)
        if key and key in index:
            return index[key][1]
        if not key and len(index) == 1:
            return next(iter(index.values()))[1]
        if key:
            prefix_hits = [
                p for k, (_, p) in index.items() if k.startswith(f"{key}_") or key.startswith(f"{k}_")
            ]
            if len(prefix_hits) == 1:
                return prefix_hits[0]
        return None

    def _lookup_mask_candidates(
        self,
        sample_id: Optional[str],
    ) -> Tuple[str, List[Tuple[int, Path]]]:
        if not self._mask_candidates:
            return "", []
        key = _normalize_sample_key(sample_id)
        if key and key in self._mask_candidates:
            return key, self._mask_candidates[key]
        if not key and len(self._mask_candidates) == 1:
            sole_k = next(iter(self._mask_candidates))
            return sole_k, self._mask_candidates[sole_k]
        if key:
            prefix_hits = [
                (k, cands)
                for k, cands in self._mask_candidates.items()
                if k.startswith(f"{key}_") or key.startswith(f"{k}_")
            ]
            if len(prefix_hits) == 1:
                return prefix_hits[0]
        return key, []

    def _count_unique_positive_labels(self, mask_path: Path) -> Optional[int]:
        if mask_path in self._mask_cell_count_cache:
            return self._mask_cell_count_cache[mask_path]
        try:
            raw = tifffile.imread(str(mask_path))
            combined = combine_whole_cell_mask(raw)
            if combined is None or combined.size == 0:
                count = 0
            elif (
                np.issubdtype(combined.dtype, np.unsignedinteger)
                or (np.issubdtype(combined.dtype, np.integer) and int(combined.min()) >= 0)
            ) and int(combined.max()) <= 2_000_000:
                max_v = int(combined.max())
                if max_v <= 0:
                    count = 0
                else:
                    bins = np.bincount(combined.ravel())
                    count = int(np.count_nonzero(bins[1:] > 0))
            else:
                uniq = np.unique(combined)
                count = int(np.count_nonzero(uniq > 0))
        except Exception:
            count = None
        self._mask_cell_count_cache[mask_path] = count
        return count

    def _select_mask_path(
        self,
        sample_id: Optional[str],
        img_path: Optional[Path] = None,
    ) -> Optional[Path]:
        cache_key = _normalize_sample_key(sample_id) or (
            _normalize_sample_key(img_path.name) if img_path is not None else "__default__"
        )
        if cache_key in self._resolved_mask_cache:
            return self._resolved_mask_cache[cache_key]

        matched_key, candidates = self._lookup_mask_candidates(sample_id)
        if not candidates and img_path is not None:
            matched_key, candidates = self._lookup_mask_candidates(img_path.name)

        if not candidates:
            chosen = self._lookup_indexed(self._mask_index, sample_id)
            if chosen is None and img_path is not None:
                chosen = self._lookup_indexed(self._mask_index, img_path.name)
            self._resolved_mask_cache[cache_key] = chosen
            return chosen

        expected = None
        for probe_key in (
            _normalize_sample_key(sample_id),
            matched_key,
            _normalize_sample_key(img_path.name) if img_path is not None else "",
        ):
            if probe_key and probe_key in self._expected_sample_cell_counts:
                expected = self._expected_sample_cell_counts[probe_key]
                break

        if expected is not None and len(candidates) > 1:
            best_score: Optional[Tuple[int, int, str]] = None
            best_path: Optional[Path] = None
            for prio, cand_path in candidates:
                if not cand_path.is_file():
                    continue
                n_cells = self._count_unique_positive_labels(cand_path)
                diff = abs(n_cells - expected) if n_cells is not None else 10**12
                score = (diff, prio, str(cand_path))
                if best_score is None or score < best_score:
                    best_score = score
                    best_path = cand_path
            if best_path is not None:
                self._resolved_mask_cache[cache_key] = best_path
                return best_path

        chosen = candidates[0][1]
        self._resolved_mask_cache[cache_key] = chosen
        return chosen

    def _put_cache(
        self,
        cache_key: str,
        payload: Tuple[Any, Optional[np.ndarray], List[str]],
        nuclear_2d: Optional[np.ndarray] = None,
    ) -> None:
        self._cache[cache_key] = payload
        self._cache.move_to_end(cache_key)
        self._nuclear_mask_cache[cache_key] = nuclear_2d
        self._nuclear_mask_cache.move_to_end(cache_key)
        while len(self._cache) > self._max_entries:
            evicted_key, _ = self._cache.popitem(last=False)
            self._nuclear_mask_cache.pop(evicted_key, None)

    @staticmethod
    def _lookup_sample_mapping(mapping: Any, sample_id: Optional[str]) -> Any:
        if not isinstance(mapping, Mapping) or not mapping:
            return None
        if sample_id is not None and sample_id in mapping:
            return mapping[sample_id]
        norm_target = _normalize_sample_key(sample_id)
        if norm_target:
            for k, v in mapping.items():
                if _normalize_sample_key(k) == norm_target:
                    return v
        elif len(mapping) == 1:
            return next(iter(mapping.values()))
        return None

    @staticmethod
    def _coerce_nuclear_candidate(
        arr: Any,
        whole_cell_2d: Optional[np.ndarray] = None,
        *,
        require_diff_if_2d: bool = False,
    ) -> Optional[np.ndarray]:
        if arr is None:
            return None
        wc, nuc, has_nuc = split_compartment_masks(arr)
        if has_nuc and nuc is not None:
            return nuc
        if wc is None:
            return None
        if whole_cell_2d is not None and wc.shape != whole_cell_2d.shape:
            return None
        if require_diff_if_2d and whole_cell_2d is not None:
            if np.array_equal(wc, whole_cell_2d):
                return None
        return wc

    def _extract_nuclear_from_dict(
        self,
        entry: Any,
        whole_cell_2d: Optional[np.ndarray],
        *,
        preferred_method: Optional[str] = None,
    ) -> Optional[np.ndarray]:
        if entry is None:
            return None
        if not isinstance(entry, Mapping):
            return self._coerce_nuclear_candidate(
                entry, whole_cell_2d, require_diff_if_2d=True
            )

        mask_keys = ("cytoplasm", "cytoplasm_mask", "nuclear", "nuclear_mask", "mask")
        if any(k in entry for k in mask_keys):
            nuc_raw = next(
                (entry[k] for k in ("nuclear", "nuclear_mask") if entry.get(k) is not None),
                None,
            )
            cyto_raw = next(
                (entry[k] for k in ("cytoplasm", "cytoplasm_mask") if entry.get(k) is not None),
                None,
            )
            if nuc_raw is not None:
                cand = self._coerce_nuclear_candidate(
                    nuc_raw,
                    whole_cell_2d,
                    require_diff_if_2d=(cyto_raw is None),
                )
                if cand is not None:
                    return cand
            gen_raw = entry.get("mask")
            if gen_raw is not None:
                _wc, nuc, has_nuc = split_compartment_masks(gen_raw)
                if has_nuc and nuc is not None:
                    return nuc
            return None

        ordered: List[Any] = []
        for pref in (preferred_method, "Final Curated", "Whole Cell"):
            if pref and pref in entry and pref not in ordered:
                ordered.append(pref)
        for k in entry.keys():
            if k not in ordered:
                ordered.append(k)
        for key in ordered:
            val = entry.get(key)
            if isinstance(val, Mapping) or hasattr(val, "shape") or hasattr(val, "compute"):
                sub = self._extract_nuclear_from_dict(
                    val, whole_cell_2d, preferred_method=preferred_method
                )
                if sub is not None:
                    return sub
        return None

    def _extract_nuclear_mask_from_host(
        self,
        sample_id: Optional[str],
        whole_cell_2d: Optional[np.ndarray],
        raw_msk: Any = None,
    ) -> Optional[np.ndarray]:
        """Extract 2D nuclear mask from host panel state, layers, or 3D masks when available."""
        if raw_msk is not None:
            _wc, nuc_raw, has_nuc = split_compartment_masks(raw_msk)
            if has_nuc and nuc_raw is not None:
                return nuc_raw

        ctx = getattr(self.host_panel, "ctx", None) if self.host_panel is not None else None
        state = getattr(ctx, "state", None) if ctx is not None else None
        if state is None:
            return None

        active_method = getattr(state, "active_segmentation_method", None)
        batch_entry = self._lookup_sample_mapping(getattr(state, "batch_results", None), sample_id)
        if batch_entry is not None:
            nuc = self._extract_nuclear_from_dict(
                batch_entry, whole_cell_2d, preferred_method=active_method
            )
            if nuc is not None:
                return nuc

        masks_entry = self._lookup_sample_mapping(getattr(state, "masks_map", None), sample_id)
        if masks_entry is not None:
            nuc = self._extract_nuclear_from_dict(
                masks_entry, whole_cell_2d, preferred_method=active_method
            )
            if nuc is not None:
                return nuc

        cur_name = getattr(state, "current_sample_name", None)
        norm_req = _normalize_sample_key(sample_id)
        norm_cur = _normalize_sample_key(cur_name)
        multi_imgs = getattr(state, "multi_sample_images", None) or {}
        file_map = getattr(state, "file_map", None) or {}
        is_active_sample = (
            not norm_req
            or (norm_cur and norm_req == norm_cur)
            or (len(multi_imgs) <= 1 and len(file_map) <= 1)
        )
        if is_active_sample:
            get_masks = getattr(state, "get_active_masks", None)
            if callable(get_masks):
                try:
                    res = get_masks()
                except Exception:
                    res = None
                if isinstance(res, tuple):
                    nuc_m = res[0] if len(res) > 0 else None
                    cyto_m = res[1] if len(res) > 1 else None
                    cand = self._coerce_nuclear_candidate(
                        nuc_m, whole_cell_2d, require_diff_if_2d=(cyto_m is None)
                    )
                    if cand is not None:
                        return cand
                elif res is not None:
                    _wc, nuc_m, has_nuc = split_compartment_masks(res)
                    if has_nuc and nuc_m is not None:
                        return nuc_m

            nuc_attr = getattr(state, "nuclear_mask", None)
            if nuc_attr is None:
                nuc_attr = getattr(state, "current_mask", None)
            cyto_attr = getattr(state, "cytoplasm_mask", None)
            if nuc_attr is not None:
                cand = self._coerce_nuclear_candidate(
                    nuc_attr, whole_cell_2d, require_diff_if_2d=(cyto_attr is None)
                )
                if cand is not None:
                    return cand

            seg_nuc = self._extract_nuclear_from_dict(
                getattr(state, "segmentation_results", None),
                whole_cell_2d,
                preferred_method=active_method,
            )
            if seg_nuc is not None:
                return seg_nuc

        # Check explicit nuclear mask layers in state.sample_layers_map or viewer.layers
        candidate_layers: List[Any] = []
        smap = getattr(state, "sample_layers_map", None) or {}
        mapped_layers = self._lookup_sample_mapping(smap, sample_id)
        if isinstance(mapped_layers, (list, tuple)):
            candidate_layers.extend(mapped_layers)
        elif not norm_req and smap:
            for lyr_list in smap.values():
                if isinstance(lyr_list, (list, tuple)):
                    candidate_layers.extend(lyr_list)
        viewer = getattr(ctx, "viewer", None) if ctx is not None else None
        if viewer is not None:
            for lyr in getattr(viewer, "layers", []):
                if lyr not in candidate_layers:
                    candidate_layers.append(lyr)

        has_cyto_layer = any(
            ("cyto" in str(getattr(lyr, "name", "") or "").lower())
            or ("whole" in str(getattr(lyr, "name", "") or "").lower())
            for lyr in candidate_layers
        )
        for lyr in candidate_layers:
            l_name = str(getattr(lyr, "name", "") or "").lower()
            meta = getattr(lyr, "metadata", None)
            meta_comp = str(meta.get("compartment", "")).lower() if isinstance(meta, dict) else ""
            meta_base = str(meta.get("base_name", "")).lower() if isinstance(meta, dict) else ""
            meta_sample = _normalize_sample_key(
                meta.get("sample_name") if isinstance(meta, dict) else ""
            )
            if norm_req and meta_sample and meta_sample != norm_req:
                continue
            if "nuclear" in l_name or meta_comp == "nuclear" or "nuclear" in meta_base:
                data = getattr(lyr, "data", None)
                if data is not None:
                    cand = self._coerce_nuclear_candidate(
                        data, whole_cell_2d, require_diff_if_2d=not has_cyto_layer
                    )
                    if cand is not None:
                        return cand

        # Check companion multi-plane mask TIFF via host_panel if image came from file_map
        img_entry = self._lookup_sample_mapping(file_map, sample_id or cur_name)
        if img_entry is not None and hasattr(self.host_panel, "_find_companion_mask_path"):
            try:
                img_p = Path(img_entry)
                if img_p.is_file():
                    m_path = self.host_panel._find_companion_mask_path(
                        sample_id or cur_name, img_p
                    )
                    if m_path is not None and Path(m_path).is_file():
                        with tifffile.TiffFile(str(m_path)) as tif:
                            shp = tuple(tif.series[0].shape)
                        if len(shp) >= 3 and min(shp) >= 2:
                            m_raw = tifffile.imread(str(m_path))
                            _wc, nuc_disk, has_nuc = split_compartment_masks(m_raw)
                            if has_nuc and nuc_disk is not None:
                                return nuc_disk
            except Exception:
                pass
        return None

    def resolve_nuclear_mask(self, sample_id: Optional[str]) -> Optional[np.ndarray]:
        """Return cached or freshly resolved 2D nuclear mask for *sample_id* if multi-plane."""
        cache_key = _normalize_sample_key(sample_id) or "__default__"
        if cache_key not in self._nuclear_mask_cache or cache_key not in self._cache:
            self.resolve_fov(sample_id)
        if cache_key in self._nuclear_mask_cache:
            self._nuclear_mask_cache.move_to_end(cache_key)
        return self._nuclear_mask_cache.get(cache_key)

    def resolve_fov(
        self,
        sample_id: Optional[str],
    ) -> Optional[Tuple[Any, Optional[np.ndarray], List[str]]]:
        """Resolve ``(img_chw, mask_hw, ch_names)`` lazily from cache, host panel, or disk."""
        cache_key = _normalize_sample_key(sample_id) or "__default__"
        if cache_key in self._cache:
            self._cache.move_to_end(cache_key)
            if cache_key in self._nuclear_mask_cache:
                self._nuclear_mask_cache.move_to_end(cache_key)
            return self._cache[cache_key]

        # 1. Try active IRIS host panel
        if self.host_panel is not None and hasattr(self.host_panel, "resolve_fov_for_cell_crop"):
            try:
                host_res = self.host_panel.resolve_fov_for_cell_crop(sample_id or None)
            except Exception:
                host_res = None
            if host_res is not None:
                raw_img, raw_msk, ch_names = host_res
                mask_2d, nuc_from_raw, has_nuc = (
                    split_compartment_masks(raw_msk)
                    if raw_msk is not None
                    else (None, None, False)
                )
                nuclear_2d = (
                    nuc_from_raw
                    if has_nuc
                    else self._extract_nuclear_mask_from_host(
                        sample_id, mask_2d, raw_msk=raw_msk
                    )
                )
                img_chw = _coerce_chw(raw_img, mask_2d)
                names = [str(c) for c in (ch_names or ())]
                n_ch = int(img_chw.shape[0])
                if len(names) < n_ch:
                    names.extend(f"Ch_{i}" for i in range(len(names), n_ch))
                payload = (img_chw, mask_2d, names[:n_ch])
                self._put_cache(cache_key, payload, nuclear_2d=nuclear_2d)
                return payload

        # 2. Try indexed external folder (lazy Dask image + smart whole-cell mask)
        img_path = self._lookup_indexed(self._image_index, sample_id)
        if img_path is None or not img_path.is_file():
            return None

        mask_path = self._select_mask_path(sample_id, img_path)

        mask_2d: Optional[np.ndarray] = None
        nuclear_2d: Optional[np.ndarray] = None
        if mask_path is not None and mask_path.is_file():
            try:
                mask_raw = tifffile.imread(str(mask_path))
                mask_2d, nuclear_2d, _has_nuc = split_compartment_masks(mask_raw)
            except Exception as exc:
                iris_log(
                    "IRIS-Phenotyper",
                    "Patch Gallery",
                    f"Failed reading mask {mask_path}: {exc}",
                    level="WARN",
                )

        try:
            img_raw, _ = load_multichannel_tiff(img_path)
        except Exception:
            try:
                img_raw = tifffile.imread(str(img_path))
            except Exception as exc:
                iris_log(
                    "IRIS-Phenotyper",
                    "Patch Gallery",
                    f"Failed reading image {img_path}: {exc}",
                    level="WARN",
                )
                return None

        img_chw = _coerce_chw(img_raw, mask_2d)
        n_ch = int(img_chw.shape[0]) if img_chw.ndim >= 3 else 1

        ch_names = probe_ome_channel_names(img_path)
        if len(ch_names) < n_ch:
            try:
                meta = probe_panel_metadata(img_path, directory=img_path.parent)
                meta_names = [
                    str(c).strip()
                    for c in (meta.get("channel_names") or ())
                    if str(c).strip()
                ]
            except Exception:
                meta_names = []
            if len(meta_names) >= n_ch:
                ch_names = meta_names[:n_ch]
            elif len(meta_names) > len(ch_names):
                ch_names = meta_names
        if len(ch_names) != n_ch:
            if len(self._default_channel_names) == n_ch:
                ch_names = list(self._default_channel_names)
            elif len(ch_names) > n_ch:
                ch_names = ch_names[:n_ch]
            else:
                ch_names = [f"Ch_{i}" for i in range(n_ch)]

        payload = (img_chw, mask_2d, ch_names)
        self._put_cache(cache_key, payload, nuclear_2d=nuclear_2d)
        return payload

    def _resolve_channel_names(
        self,
        base_names: Sequence[str],
        n_ch: int,
        channel_names_hint: Sequence[str] = (),
    ) -> List[str]:
        hint = [str(c).strip() for c in (channel_names_hint or ()) if str(c).strip()]
        if len(hint) >= n_ch and n_ch > 0:
            return hint[:n_ch]
        if hint and len(base_names) != n_ch:
            out = list(hint)
            if len(out) < n_ch:
                out.extend(f"Ch_{i}" for i in range(len(out), n_ch))
            return out[:n_ch]
        out = [str(c) for c in (base_names or ())]
        if len(out) < n_ch:
            out.extend(f"Ch_{i}" for i in range(len(out), n_ch))
        return out[:n_ch]

    @staticmethod
    def _compute_fov_contrast_limits(small_chw: np.ndarray) -> List[Tuple[float, float]]:
        """Compute whole-FOV ``[lo, hi]`` over non-zero tissue pixels with noise-floor guard."""
        arr = np.asarray(small_chw)
        if arr.ndim == 2:
            arr = arr[np.newaxis, ...]
        n_ch = int(arr.shape[0])
        tissue_mask = np.any(arr > 0, axis=0)
        has_tissue = bool(np.any(tissue_mask))

        is_float = np.issubdtype(arr.dtype, np.floating)
        is_int = np.issubdtype(arr.dtype, np.integer)
        arr_min = float(np.min(arr)) if arr.size else 0.0
        arr_max = float(np.max(arr)) if arr.size else 0.0
        is_uint8_like = arr.dtype == np.uint8 or (
            is_int
            and arr.dtype not in (np.uint16, np.uint32, np.uint64)
            and arr_min >= 0.0
            and arr_max <= 255.0
        )

        limits_list: List[Tuple[float, float]] = []
        for idx in range(n_ch):
            ch_sub = arr[idx]
            pos_vals = ch_sub[tissue_mask] if has_tissue else ch_sub[ch_sub > 0]
            if pos_vals.size == 0:
                pos_vals = ch_sub[ch_sub > 0]

            if is_float:
                if pos_vals.size > 0:
                    lo = float(np.percentile(pos_vals, 1.0))
                    hi = float(max(np.percentile(pos_vals, 99.9), lo + 1e-3))
                else:
                    lo, hi = 0.0, 1.0
            elif is_uint8_like:
                if pos_vals.size > 0:
                    lo = float(min(np.percentile(pos_vals, 1.0), 15.0))
                    hi = float(min(255.0, max(np.percentile(pos_vals, 99.9), lo + 64.0)))
                    if hi <= lo:
                        hi = min(255.0, lo + 64.0)
                else:
                    lo, hi = 0.0, 255.0
            else:
                if pos_vals.size > 0:
                    lo = float(np.percentile(pos_vals, 1.0))
                    max_pos = float(np.max(pos_vals))
                    hi = float(
                        max(
                            np.percentile(pos_vals, 99.9),
                            lo + max(100.0, 0.05 * max_pos),
                        )
                    )
                else:
                    lo, hi = 0.0, 4095.0

            if lo >= hi:
                hi = lo + (1e-3 if is_float else 1.0)
            limits_list.append((lo, hi))
        return limits_list

    def resolve_fov_contrast_limits(
        self,
        sample_id: Optional[str],
        channel_names_hint: Sequence[str] = (),
    ) -> Dict[str, Tuple[float, float]]:
        """Compute and cache whole-FOV contrast limits strictly over non-zero tissue pixels."""
        fov = self.resolve_fov(sample_id)
        if fov is None:
            return {}
        img_chw, _mask_hw, ch_names = fov
        if img_chw is None or getattr(img_chw, "size", 0) == 0:
            return {}

        n_ch = int(img_chw.shape[0]) if img_chw.ndim >= 3 else 1
        eff_names = self._resolve_channel_names(ch_names, n_ch, channel_names_hint)
        cache_key = _normalize_sample_key(sample_id) or "__default__"

        cached = self._fov_contrast_limits.get(cache_key)
        if cached is None or len(cached) != n_ch:
            h = int(img_chw.shape[-2])
            w = int(img_chw.shape[-1])
            step_h = max(1, h // 500)
            step_w = max(1, w // 500)
            if img_chw.ndim == 2:
                small = img_chw[::step_h, ::step_w]
                if hasattr(small, "compute"):
                    small = small.compute()
                small_chw = np.asarray(small)[np.newaxis, ...]
            else:
                small = img_chw[:, ::step_h, ::step_w]
                if hasattr(small, "compute"):
                    small = small.compute()
                small_chw = np.asarray(small)

            limits_list = self._compute_fov_contrast_limits(small_chw)
            self._fov_contrast_limits[cache_key] = limits_list
            cached = limits_list

        return {name: lim for name, lim in zip(eff_names, cached)}

    @staticmethod
    def _pad_crop_2d(
        sub_raw: Optional[np.ndarray],
        side: int,
        top_pad: int,
        left_pad: int,
        crop_h: int,
        crop_w: int,
    ) -> Optional[np.ndarray]:
        """Zero-pad a 2D mask crop to ``(side, side)`` aligned with ``patch_chw``."""
        if sub_raw is None:
            return None
        if sub_raw.shape == (side, side) and top_pad == 0 and left_pad == 0:
            return np.asarray(sub_raw)
        out = np.zeros((side, side), dtype=sub_raw.dtype)
        y_end = min(side, top_pad + crop_h)
        x_end = min(side, left_pad + crop_w)
        out[top_pad:y_end, left_pad:x_end] = sub_raw[: y_end - top_pad, : x_end - left_pad]
        return out

    def extract_patch_bundle(
        self,
        sample_id: Optional[str],
        pos_x: float,
        pos_y: float,
        radius: int = 45,
        target_cell_id: Optional[int] = None,
        channel_names_hint: Sequence[str] = (),
    ) -> Optional[Dict[str, Any]]:
        """Lazily slice a ``(C, side, side)`` patch bundle with zero-padding and shifted contours."""
        fov = self.resolve_fov(sample_id)
        if fov is None:
            return None
        img_chw, mask_hw, ch_names = fov
        if img_chw is None or getattr(img_chw, "ndim", 0) < 2 or getattr(img_chw, "size", 0) == 0:
            return None

        if img_chw.ndim == 2:
            n_ch, h, w = 1, int(img_chw.shape[0]), int(img_chw.shape[1])
        else:
            n_ch = int(img_chw.shape[0])
            h = int(img_chw.shape[1])
            w = int(img_chw.shape[2])

        try:
            fx = float(pos_x)
            fy = float(pos_y)
        except (TypeError, ValueError):
            return None
        if not (np.isfinite(fx) and np.isfinite(fy)) or fx < 0.0 or fy < 0.0 or fx >= w or fy >= h:
            return None

        r = max(4, int(radius))
        side = 2 * r + 1
        ix = int(round(fx))
        iy = int(round(fy))

        cand_id = (
            extract_positive_cell_id(target_cell_id)
            if isinstance(target_cell_id, Mapping)
            else (
                extract_positive_cell_id({"cell_id": target_cell_id})
                if target_cell_id is not None
                else None
            )
        )
        sub_mask_raw, target_id, (pr0, pc0, pr1, pc1) = resolve_patch_mask_and_target_id(
            mask_hw,
            fx,
            fy,
            r,
            h,
            w,
            target_cell_id=cand_id,
            max_snap_px=6.0,
        )
        if pr1 <= pr0 or pc1 <= pc0:
            return None

        if img_chw.ndim == 2:
            raw_slice = img_chw[pr0:pr1, pc0:pc1]
            if hasattr(raw_slice, "compute"):
                raw_slice = raw_slice.compute()
            patch_slice = np.asarray(raw_slice)[np.newaxis, ...]
        else:
            raw_slice = img_chw[:, pr0:pr1, pc0:pc1]
            if hasattr(raw_slice, "compute"):
                raw_slice = raw_slice.compute()
            patch_slice = np.asarray(raw_slice)

        top_pad = max(0, pr0 - (iy - r))
        left_pad = max(0, pc0 - (ix - r))
        crop_h = pr1 - pr0
        crop_w = pc1 - pc0

        if (
            patch_slice.shape[1] == side
            and patch_slice.shape[2] == side
            and top_pad == 0
            and left_pad == 0
        ):
            patch_chw = patch_slice
        else:
            patch_chw = np.zeros((n_ch, side, side), dtype=patch_slice.dtype)
            y_end = min(side, top_pad + crop_h)
            x_end = min(side, left_pad + crop_w)
            patch_chw[:, top_pad:y_end, left_pad:x_end] = patch_slice[
                :, : y_end - top_pad, : x_end - left_pad
            ]

        sub_mask: Optional[np.ndarray] = None
        if sub_mask_raw is not None:
            sub_mask = self._pad_crop_2d(
                sub_mask_raw, side, top_pad, left_pad, crop_h, crop_w
            )

        sub_nuc: Optional[np.ndarray] = None
        nuclear_hw = self.resolve_nuclear_mask(sample_id)
        if nuclear_hw is not None:
            nuc_raw_arr = nuclear_hw.compute() if hasattr(nuclear_hw, "compute") else nuclear_hw
            nuc_2d = np.squeeze(np.asarray(nuc_raw_arr))
            if nuc_2d.ndim == 2 and int(nuc_2d.shape[0]) == h and int(nuc_2d.shape[1]) == w:
                sub_nuc_raw = np.asarray(nuc_2d[pr0:pr1, pc0:pc1])
                sub_nuc = self._pad_crop_2d(
                    sub_nuc_raw, side, top_pad, left_pad, crop_h, crop_w
                )

        cyto_t_polys, cyto_n_polys = _extract_patch_contour_polylines(sub_mask, int(target_id))
        if sub_nuc is not None and (sub_mask is None or sub_nuc.shape == sub_mask.shape):
            nuc_t_polys, nuc_n_polys = _extract_patch_contour_polylines(sub_nuc, int(target_id))
        else:
            nuc_t_polys, nuc_n_polys = [], []

        eff_names = self._resolve_channel_names(ch_names, n_ch, channel_names_hint)
        clims = self.resolve_fov_contrast_limits(sample_id, channel_names_hint=eff_names)

        return {
            "patch_chw": patch_chw,
            "sub_mask": sub_mask,
            "target_id": int(target_id),
            "target_polylines": cyto_t_polys,
            "neighbor_polylines": cyto_n_polys,
            "target_cyto_polylines": cyto_t_polys,
            "neighbor_cyto_polylines": cyto_n_polys,
            "target_nuclear_polylines": nuc_t_polys,
            "neighbor_nuclear_polylines": nuc_n_polys,
            "has_nuclear_mask": bool(
                sub_nuc is not None and (len(nuc_t_polys) + len(nuc_n_polys) > 0)
            ),
            "channel_names": eff_names,
            "contrast_limits": clims,
            "top_pad": int(top_pad),
            "left_pad": int(left_pad),
            "crop_box": (int(pr0), int(pc0), int(pr1), int(pc1)),
        }

    resolve_fov_for_cell_crop = resolve_fov


class _FlowLayout(QLayout):
    """Responsive wrapping horizontal layout so compact toolbars never clip or force width."""

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        margin: int = 0,
        h_spacing: int = 5,
        v_spacing: int = 4,
    ) -> None:
        super().__init__(parent)
        self._items: List[Any] = []
        self._h_space = int(h_spacing)
        self._v_space = int(v_spacing)
        self.setContentsMargins(margin, margin, margin, margin)

    def __del__(self) -> None:
        item = self.takeAt(0)
        while item is not None:
            item = self.takeAt(0)

    def addItem(self, item: Any) -> None:
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int) -> Any:
        if 0 <= index < len(self._items):
            return self._items[index]
        return None

    def takeAt(self, index: int) -> Any:
        if 0 <= index < len(self._items):
            return self._items.pop(index)
        return None

    def expandingDirections(self) -> Any:
        return Qt.Orientations() if hasattr(Qt, "Orientations") else Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        return self._do_layout(QRect(0, 0, width, 0), test_only=True)

    def setGeometry(self, rect: QRect) -> None:
        super().setGeometry(rect)
        self._do_layout(rect, test_only=False)

    def sizeHint(self) -> QSize:
        return self.minimumSize()

    def minimumSize(self) -> QSize:
        size = QSize(0, 0)
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        m = self.contentsMargins()
        size += QSize(m.left() + m.right(), m.top() + m.bottom())
        return size

    def _do_layout(self, rect: QRect, *, test_only: bool) -> int:
        left, top, right, bottom = self.getContentsMargins()
        eff = rect.adjusted(left, top, -right, -bottom)
        x = eff.x()
        y = eff.y()
        line_h = 0

        for item in self._items:
            w = item.widget()
            if w is not None and not w.isVisibleTo(w.parentWidget()):
                continue
            hint = item.sizeHint()
            next_x = x + hint.width() + self._h_space
            if next_x - self._h_space > eff.right() and line_h > 0:
                x = eff.x()
                y = y + line_h + self._v_space
                next_x = x + hint.width() + self._h_space
                line_h = 0
            if not test_only:
                item.setGeometry(QRect(QPoint(x, y), hint))
            x = next_x
            line_h = max(line_h, hint.height())

        return y + line_h - rect.y() + bottom


class _ChannelSelectorMenu(QMenu):
    """Stay-open ``QMenu`` + ``QWidgetAction`` housing channel filter, quick toggles, and swatches."""

    channelToggled = Signal(str, bool)
    colorPickRequested = Signal(str)
    topRequested = Signal()
    allRequested = Signal()
    noneRequested = Signal()
    localContrastToggled = Signal(bool)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setStyleSheet(_CHANNELS_MENU_QSS)
        self.swatches: Dict[str, QPushButton] = {}
        self.pills: Dict[str, QPushButton] = {}
        self._row_widgets: Dict[str, QWidget] = {}

        panel = QWidget(self)
        lyt = QVBoxLayout(panel)
        lyt.setContentsMargins(6, 6, 6, 6)
        lyt.setSpacing(6)

        self.edit_search = QLineEdit()
        self.edit_search.setPlaceholderText("Filter channels...")
        self.edit_search.setClearButtonEnabled(True)
        self.edit_search.textChanged.connect(self._apply_filter)
        lyt.addWidget(self.edit_search)

        quick_row = QHBoxLayout()
        quick_row.setSpacing(4)

        self.btn_top = QPushButton("Top Expressed")
        self.btn_top.setStyleSheet(BUTTON_SECONDARY)
        self.btn_top.clicked.connect(lambda _checked=False: self.topRequested.emit())
        quick_row.addWidget(self.btn_top)

        self.btn_all = QPushButton("All")
        self.btn_all.setStyleSheet(BUTTON_SECONDARY)
        self.btn_all.clicked.connect(lambda _checked=False: self.allRequested.emit())
        quick_row.addWidget(self.btn_all)

        self.btn_none = QPushButton("None")
        self.btn_none.setStyleSheet(BUTTON_SECONDARY)
        self.btn_none.clicked.connect(lambda _checked=False: self.noneRequested.emit())
        quick_row.addWidget(self.btn_none)

        self.chk_local_contrast = QCheckBox("Local Contrast")
        self.chk_local_contrast.setChecked(True)
        self.chk_local_contrast.toggled.connect(self.localContrastToggled.emit)
        quick_row.addWidget(self.chk_local_contrast)
        lyt.addLayout(quick_row)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setMinimumWidth(285)
        scroll.setMaximumHeight(260)
        self._list_container = QWidget()
        self._list_layout = QVBoxLayout(self._list_container)
        self._list_layout.setContentsMargins(2, 2, 2, 2)
        self._list_layout.setSpacing(4)
        self._list_layout.addStretch(1)
        scroll.setWidget(self._list_container)
        lyt.addWidget(scroll)

        act = QWidgetAction(self)
        act.setDefaultWidget(panel)
        self.addAction(act)

    def popup_below(self, anchor_btn: QPushButton) -> None:
        if self.isVisible():
            self.hide()
            return
        pos = anchor_btn.mapToGlobal(QPoint(0, anchor_btn.height() + 2))
        self.popup(pos)

    def rebuild(
        self,
        channel_names: Sequence[str],
        active_set: set[str],
        hex_map: Mapping[str, str],
    ) -> None:
        while self._list_layout.count():
            child = self._list_layout.takeAt(0)
            w = child.widget()
            if w is not None:
                w.deleteLater()

        self.swatches.clear()
        self.pills.clear()
        self._row_widgets.clear()

        for ch_name in channel_names:
            hx = hex_map.get(ch_name, "#448AFF")
            row_w = QWidget()
            row_lyt = QHBoxLayout(row_w)
            row_lyt.setContentsMargins(0, 0, 0, 0)
            row_lyt.setSpacing(5)

            swatch = QPushButton("")
            swatch.setFixedSize(20, 22)
            swatch.setToolTip(f"Change color for {ch_name}")
            swatch.setStyleSheet(_channel_swatch_qss(hx))
            swatch.clicked.connect(lambda _c=False, ch=ch_name: self._on_swatch_clicked(ch))
            row_lyt.addWidget(swatch)

            pill = QPushButton(ch_name)
            pill.setCheckable(True)
            pill.setChecked(ch_name in active_set)
            pill.setMinimumHeight(22)
            pill.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            pill.setStyleSheet(_channel_pill_qss(hx))
            pill.toggled.connect(lambda checked, ch=ch_name: self.channelToggled.emit(ch, checked))
            row_lyt.addWidget(pill, 1)

            self._list_layout.addWidget(row_w)
            self._row_widgets[ch_name] = row_w
            self.swatches[ch_name] = swatch
            self.pills[ch_name] = pill

        self._list_layout.addStretch(1)
        self._apply_filter(self.edit_search.text())

    def sync_checked(self, active_set: set[str]) -> None:
        for ch_name, pill in self.pills.items():
            pill.blockSignals(True)
            pill.setChecked(ch_name in active_set)
            pill.blockSignals(False)

    def update_channel_color(self, ch_name: str, hex_color: str) -> None:
        swatch = self.swatches.get(ch_name)
        if swatch is not None:
            swatch.setStyleSheet(_channel_swatch_qss(hex_color))
        pill = self.pills.get(ch_name)
        if pill is not None:
            pill.setStyleSheet(_channel_pill_qss(hex_color))

    def _on_swatch_clicked(self, ch_name: str) -> None:
        if self.isVisible():
            self.hide()
        self.colorPickRequested.emit(ch_name)

    def _apply_filter(self, text: str) -> None:
        q = str(text or "").strip().lower()
        for ch_name, row_w in self._row_widgets.items():
            row_w.setVisible((not q) or (q in ch_name.lower()))


class _PatchTileCard(QFrame):
    """Clickable patch tile card rendering cell telemetry header and composite patch pixmap."""

    clicked = Signal(int, object)

    def __init__(self, page_pos: int, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.page_pos = int(page_pos)
        self.setCursor(Qt.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(90, 96)

        lyt = QVBoxLayout(self)
        lyt.setContentsMargins(4, 4, 4, 4)
        lyt.setSpacing(3)

        self.lbl_header = QLabel("")
        self.lbl_header.setStyleSheet(
            f"color: {COLOR_TEXT_HEADER}; font-size: 10.5px; font-weight: bold; "
            "background-color: transparent;"
        )
        self.lbl_header.setAlignment(Qt.AlignCenter)
        self.lbl_header.setWordWrap(False)
        lyt.addWidget(self.lbl_header)

        self.lbl_image = QLabel("")
        self.lbl_image.setAlignment(Qt.AlignCenter)
        self.lbl_image.setMinimumSize(64, 64)
        self.lbl_image.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.lbl_image.setStyleSheet(
            f"background-color: {COLOR_WELL_BG}; color: {COLOR_MUTED}; "
            "border-radius: 4px; font-size: 10px;"
        )
        lyt.addWidget(self.lbl_image, 1)

        self.set_selected(False)

    def set_selected(self, selected: bool) -> None:
        if selected:
            self.setStyleSheet(
                f"_PatchTileCard {{ background-color: #212c3c; border: 2px solid {COLOR_INFO}; "
                "border-radius: 6px; }"
            )
        else:
            self.setStyleSheet(
                f"_PatchTileCard {{ background-color: #1b1f27; border: 1px solid {COLOR_CARD_BORDER}; "
                "border-radius: 6px; } "
                f"_PatchTileCard:hover {{ border: 1px solid {COLOR_STUDIO_BORDER}; }}"
            )

    def mousePressEvent(self, event: Any) -> None:
        if event.button() == Qt.LeftButton:
            self.clicked.emit(self.page_pos, event.modifiers())
        super().mousePressEvent(event)


class SpatialPatchGalleryWidget(QWidget):
    """Multi-tile spatial patch gallery with stay-open channel controls & IRIS Grid mosaic."""

    cellClicked = Signal(object)
    selectionChanged = Signal(list)
    jumpToCanvasRequested = Signal(str, float, float, int)
    folderLinked = Signal(str)

    def __init__(
        self,
        *,
        provider: Optional[DiskBackedFOVPatchProvider] = None,
        host_panel: Optional[Any] = None,
        ctx: Optional[Any] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.host_panel = host_panel
        self.provider: DiskBackedFOVPatchProvider = (
            provider
            if provider is not None
            else DiskBackedFOVPatchProvider(host_panel=host_panel)
        )

        self._df_cells: pd.DataFrame = pd.DataFrame()
        self._gallery_title: str = ""
        self._grid_rows: int = 3
        self._grid_cols: int = 3
        self._page_idx: int = 0
        self._selected_global_indices: List[int] = []
        self._last_clicked_global: Optional[int] = None

        self._channel_names: List[str] = []
        self._active_channels: Optional[List[str]] = None
        self._channel_colors: Dict[str, Tuple[float, float, float]] = {}
        self._channel_hex: Dict[str, str] = {}

        self._target_contour_hex: str = "#00E5FF"
        self._neighbor_contour_hex: str = "#CFD8DC"
        self._tile_cards: List[_PatchTileCard] = []
        self._last_tile_px: int = 0

        self.iris_grid_dialog: Optional[IRISGridDialog] = None
        self._adjudication_callbacks: Dict[str, Any] = {}
        self._phenotype_options: Union[List[str], Callable[[], Sequence[str]]] = []
        self._scale_factor: float = 1.0
        self._scale_calibrated: bool = False

        self._build_ui()
        ctx_state = getattr(self.ctx, "state", None) if self.ctx is not None else None
        if self.host_panel is not None and hasattr(self.host_panel, "_scale_calibrated"):
            self.set_scale_calibration(
                getattr(self.host_panel, "_scale_factor", 1.0),
                bool(getattr(self.host_panel, "_scale_calibrated", False)),
            )
        elif ctx_state is not None and hasattr(ctx_state, "scale_calibrated"):
            self.set_scale_calibration(
                getattr(ctx_state, "scale_factor", 1.0),
                bool(getattr(ctx_state, "scale_calibrated", False)),
            )
        else:
            state = self._get_state()
            if state is not None and hasattr(state, "scale_calibrated"):
                self.set_scale_calibration(
                    getattr(state, "scale_factor", 1.0),
                    bool(getattr(state, "scale_calibrated", False)),
                )
        self._render_empty_state("Select a cell or micro-cluster to inspect spatial FOV patches.")

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        # Single compact top control card (two tight strips + auto-hiding status line)
        ctrl_card, ctrl_lyt = create_section_card(margins=(8, 6, 8, 6), spacing=4)

        nav_row = QHBoxLayout()
        nav_row.setSpacing(5)

        self.lbl_gallery_title = QLabel("Spatial Patch Gallery")
        style_section_header(self.lbl_gallery_title, subtitle=False)
        self.lbl_gallery_title.setMinimumWidth(80)
        nav_row.addWidget(self.lbl_gallery_title, 1)

        nav_row.addWidget(QLabel("Grid:"))
        self.combo_grid = QComboBox()
        self.combo_grid.addItems(["2x2", "3x3", "4x4", "5x5"])
        self.combo_grid.setCurrentText("3x3")
        self.combo_grid.currentTextChanged.connect(self._on_grid_combo_changed)
        nav_row.addWidget(self.combo_grid)

        self.lbl_radius = QLabel("Radius:")
        nav_row.addWidget(self.lbl_radius)
        self.spin_radius = QDoubleSpinBox()
        self.spin_radius.setDecimals(0)
        self.spin_radius.setRange(20.0, 100.0)
        self.spin_radius.setSingleStep(5.0)
        self.spin_radius.setValue(40.0)
        self.spin_radius.setSuffix(" px")
        self.spin_radius.valueChanged.connect(self._on_display_option_changed)
        nav_row.addWidget(self.spin_radius)

        self.btn_prev = QPushButton("Prev")
        self.btn_prev.setStyleSheet(BUTTON_SECONDARY)
        self.btn_prev.clicked.connect(self._on_prev_page)
        nav_row.addWidget(self.btn_prev)

        self.lbl_page = QLabel("Page 1 / 1")
        style_section_header(self.lbl_page, subtitle=True)
        nav_row.addWidget(self.lbl_page)

        self.btn_next = QPushButton("Next")
        self.btn_next.setStyleSheet(BUTTON_SECONDARY)
        self.btn_next.clicked.connect(self._on_next_page)
        nav_row.addWidget(self.btn_next)
        ctrl_lyt.addLayout(nav_row)

        # Strip 2: Stay-open Channels menu, Mask styling + vivid solid swatches, and actions
        tools_flow = _FlowLayout(h_spacing=5, v_spacing=4)

        self._channels_menu = _ChannelSelectorMenu(self)
        self.channels_menu = self._channels_menu
        self.edit_channel_search = self._channels_menu.edit_search
        self.btn_top_channels = self._channels_menu.btn_top
        self.btn_all_channels = self._channels_menu.btn_all
        self.btn_none_channels = self._channels_menu.btn_none
        self.chk_local_contrast = self._channels_menu.chk_local_contrast
        self._channel_swatches = self._channels_menu.swatches
        self._channel_pills = self._channels_menu.pills

        self._channels_menu.channelToggled.connect(self._on_channel_toggled)
        self._channels_menu.colorPickRequested.connect(self._on_pick_channel_color)
        self._channels_menu.topRequested.connect(self._select_top_channels)
        self._channels_menu.allRequested.connect(self._select_all_channels)
        self._channels_menu.noneRequested.connect(self._select_no_channels)
        self._channels_menu.localContrastToggled.connect(self._on_display_option_changed)

        self.btn_channels_menu = QPushButton("Channels (0/0) \u25be")
        self.btn_channels_menu.setStyleSheet(BUTTON_SECONDARY)
        self.btn_channels_menu.clicked.connect(
            lambda: self._channels_menu.popup_below(self.btn_channels_menu)
        )
        tools_flow.addWidget(self.btn_channels_menu)

        mask_lbl = QLabel("Mask:")
        tools_flow.addWidget(mask_lbl)

        self.spin_mask_width = QDoubleSpinBox()
        self.spin_mask_width.setRange(0.0, 4.0)
        self.spin_mask_width.setSingleStep(0.5)
        self.spin_mask_width.setDecimals(1)
        self.spin_mask_width.setValue(2.0)
        self.spin_mask_width.valueChanged.connect(self._on_display_option_changed)
        tools_flow.addWidget(self.spin_mask_width)

        self.btn_target_color = QPushButton("Target")
        self.btn_target_color.setStyleSheet(_solid_swatch_qss(self._target_contour_hex))
        self.btn_target_color.setToolTip("Pick target cell contour color")
        self.btn_target_color.clicked.connect(self._on_pick_target_color)
        tools_flow.addWidget(self.btn_target_color)

        self.btn_neighbor_color = QPushButton("Neighbor")
        self.btn_neighbor_color.setStyleSheet(_solid_swatch_qss(self._neighbor_contour_hex))
        self.btn_neighbor_color.setToolTip("Pick neighbor cell contour color")
        self.btn_neighbor_color.clicked.connect(self._on_pick_neighbor_color)
        tools_flow.addWidget(self.btn_neighbor_color)

        self.btn_link_folder = QPushButton("Link Folder")
        self.btn_link_folder.setStyleSheet(BUTTON_SECONDARY)
        self.btn_link_folder.setToolTip(
            "Recursively index TIFF/OME-TIFF images and segmentation masks on disk"
        )
        self.btn_link_folder.clicked.connect(self._on_link_folder_clicked)
        tools_flow.addWidget(self.btn_link_folder)

        self.btn_iris_grid = QPushButton("\u2922 IRIS Grid")
        self.btn_napari_grid = self.btn_iris_grid
        self.btn_iris_grid.setStyleSheet(POPOUT_BUTTON_STYLE)
        self.btn_iris_grid.setEnabled(False)
        self.btn_iris_grid.setToolTip("Open interactive zoomable spatial patch mosaic window")
        self.btn_iris_grid.clicked.connect(lambda: self.open_in_iris_grid())
        tools_flow.addWidget(self.btn_iris_grid)

        self.btn_jump_canvas = QPushButton("Jump to Cell on IRIS Canvas")
        self.btn_jump_canvas.setStyleSheet(BUTTON_PRIMARY)
        self.btn_jump_canvas.setEnabled(False)
        self.btn_jump_canvas.clicked.connect(self._on_jump_clicked)
        tools_flow.addWidget(self.btn_jump_canvas)

        ctrl_lyt.addLayout(tools_flow)

        self.lbl_jump_status = QLabel("")
        self.lbl_jump_status.setStyleSheet(
            f"color: {COLOR_MUTED}; font-size: 11px; background-color: transparent;"
        )
        self.lbl_jump_status.setWordWrap(True)
        self.lbl_jump_status.setVisible(False)
        ctrl_lyt.addWidget(self.lbl_jump_status)

        root.addWidget(ctrl_card)

        # Center: Scrollable Patch Grid or Fallback Banner
        self.gallery_scroll = QScrollArea()
        self.gallery_scroll.setWidgetResizable(True)
        self.gallery_scroll.setFrameShape(QFrame.NoFrame)
        self.gallery_content = QWidget()
        self.gallery_vbox = QVBoxLayout(self.gallery_content)
        self.gallery_vbox.setContentsMargins(2, 2, 2, 2)
        self.gallery_vbox.setSpacing(6)

        self.lbl_fallback = QLabel("")
        self.lbl_fallback.setAlignment(Qt.AlignCenter)
        self.lbl_fallback.setWordWrap(True)
        self.lbl_fallback.setStyleSheet(
            f"background-color: {COLOR_WELL_BG}; color: {COLOR_MUTED}; "
            f"border: 1px dashed {COLOR_CARD_BORDER}; border-radius: 6px; "
            "padding: 24px; font-size: 11.5px;"
        )
        self.gallery_vbox.addWidget(self.lbl_fallback)

        self.grid_widget = QWidget()
        self.grid_layout = QGridLayout(self.grid_widget)
        self.grid_layout.setContentsMargins(0, 0, 0, 0)
        self.grid_layout.setSpacing(6)
        self.gallery_vbox.addWidget(self.grid_widget, 1)

        self.gallery_scroll.setWidget(self.gallery_content)
        root.addWidget(self.gallery_scroll, 1)

    # Public API

    def set_adjudication_callbacks(
        self,
        callbacks: Optional[Mapping[str, Any]] = None,
        *,
        accept_candidate: Optional[Callable[..., Any]] = None,
        assign_runner_up: Optional[Callable[..., Any]] = None,
        mark_unassigned: Optional[Callable[..., Any]] = None,
        apply_phenotype: Optional[Callable[..., Any]] = None,
        open_quant_profile: Optional[Callable[..., Any]] = None,
        phenotype_options: Optional[Union[Sequence[str], Callable[[], Sequence[str]]]] = None,
    ) -> None:
        """Configure Stage 4 quick-adjudication callbacks exposed in ``IRISGridDialog``."""
        merged: Dict[str, Any] = dict(callbacks or {})
        aliases = {
            "accept_candidate": ("accept_candidate", "on_accept_candidate", "accept"),
            "assign_runner_up": ("assign_runner_up", "on_assign_runner_up", "runner_up"),
            "mark_unassigned": ("mark_unassigned", "on_mark_unassigned", "unassigned"),
            "apply_phenotype": ("apply_phenotype", "on_apply_phenotype", "apply_label"),
            "open_quant_profile": (
                "open_quant_profile",
                "on_open_quant_profile",
                "quant_profile",
            ),
        }
        resolved: Dict[str, Any] = {}
        direct_args = {
            "accept_candidate": accept_candidate,
            "assign_runner_up": assign_runner_up,
            "mark_unassigned": mark_unassigned,
            "apply_phenotype": apply_phenotype,
            "open_quant_profile": open_quant_profile,
        }
        for key, fn in direct_args.items():
            if fn is not None:
                resolved[key] = fn
                continue
            for alias in aliases[key]:
                if callable(merged.get(alias)):
                    resolved[key] = merged[alias]
                    break
        self._adjudication_callbacks = resolved

        opts = phenotype_options
        if opts is None:
            for k in ("phenotype_options", "phenotypes", "class_names", "get_phenotype_options"):
                if k in merged and merged[k] is not None:
                    opts = merged[k]
                    break
        if callable(opts):
            self._phenotype_options = opts
        elif opts is not None:
            self._phenotype_options = [str(x).strip() for x in opts if str(x).strip()]
        else:
            self._phenotype_options = []

        if self.iris_grid_dialog is not None:
            self.iris_grid_dialog.refresh_adjudication_bar()

    def has_adjudication_callbacks(self) -> bool:
        """Return True if any Stage 4 adjudication callback is configured."""
        return bool(self._adjudication_callbacks)

    def get_phenotype_options(self) -> List[str]:
        """Return ordered phenotype choices for IRIS Grid quick adjudication."""
        opts: List[str] = []
        if callable(self._phenotype_options):
            try:
                opts = [str(x).strip() for x in (self._phenotype_options() or ()) if str(x).strip()]
            except Exception:
                opts = []
        elif self._phenotype_options:
            opts = [str(x).strip() for x in self._phenotype_options if str(x).strip()]

        seen = set(opts)
        if not self._df_cells.empty:
            for col in ("candidate_label", "ensemble_label", "human_label", "final_phenotype"):
                if col in self._df_cells.columns:
                    for v in self._df_cells[col].dropna().astype(str):
                        s = v.strip()
                        if s and s not in seen:
                            seen.add(s)
                            opts.append(s)
        if "Unassigned" not in seen:
            opts.append("Unassigned")
        return opts

    def set_patch_provider(self, provider: DiskBackedFOVPatchProvider) -> None:
        """Replace the active FOV patch provider and re-render current tiles."""
        self.provider = provider
        if self.host_panel is None and getattr(provider, "host_panel", None) is not None:
            self.host_panel = provider.host_panel
        self._render_current_page()

    def set_gallery_cells(
        self,
        df_cells: Optional[pd.DataFrame],
        *,
        markers: Sequence[str] = (),
        active_channels: Optional[Sequence[Union[int, str]]] = None,
        title: str = "",
    ) -> None:
        """Populate the gallery from *df_cells* and render the first page."""
        self._gallery_title = str(title or "").strip()
        self.lbl_gallery_title.setText(self._gallery_title or "Spatial Patch Gallery")

        if df_cells is None or df_cells.empty:
            self._df_cells = pd.DataFrame()
            self._selected_global_indices = []
            self._last_clicked_global = None
            self._page_idx = 0
            self._update_channel_list([str(m) for m in markers if str(m).strip()], active_channels)
            self._render_empty_state("No cells queued for spatial patch inspection.")
            self._sync_iris_grid_dialog()
            return

        self._df_cells = df_cells.reset_index(drop=True).copy()
        marker_list = [str(m).strip() for m in markers if str(m).strip()]
        if marker_list:
            self.provider.set_default_channel_names(marker_list)

        self._page_idx = 0
        self._selected_global_indices = [0]
        self._last_clicked_global = 0

        resolved_ch = list(marker_list)
        if not resolved_ch:
            first_sample = self._extract_sample(self._df_cells.iloc[0])
            fov = self.provider.resolve_fov(first_sample)
            if fov is not None:
                resolved_ch = list(fov[2])
        self._update_channel_list(resolved_ch, active_channels)
        self._render_current_page()
        self._emit_selection_signals(primary_idx=0)

    def set_grid_dimensions(self, rows: int, cols: int) -> None:
        """Update gallery grid dimensions and refresh the current page."""
        r = max(1, int(rows))
        c = max(1, int(cols))
        self._grid_rows = r
        self._grid_cols = c
        label = f"{r}x{c}"
        if self.combo_grid.findText(label) >= 0:
            self.combo_grid.blockSignals(True)
            self.combo_grid.setCurrentText(label)
            self.combo_grid.blockSignals(False)
        self._page_idx = 0
        self._render_current_page()
        self._sync_iris_grid_dialog()

    def set_channel_color(self, channel: str, color: Any) -> None:
        """Set display color for *channel* and update swatch UI + all rendered tiles live."""
        ch_name = str(channel).strip()
        if not ch_name:
            return
        idx = self._channel_names.index(ch_name) if ch_name in self._channel_names else 0
        fallback = _resolve_channel_hex(ch_name, idx, state=self._get_state())
        hx, rgb = _color_to_hex_and_rgb(color, fallback)
        self._channel_colors[ch_name] = rgb
        self._channel_hex[ch_name] = hx

        self._channels_menu.update_channel_color(ch_name, hx)
        self._render_current_page()
        self._sync_iris_grid_dialog()

    def set_contour_style(
        self,
        thickness: float,
        target_hex: Optional[str] = None,
        neighbor_hex: Optional[str] = None,
    ) -> None:
        """Update contour line width and target/neighbor contour colors live across tiles."""
        clamped = float(np.clip(float(thickness), 0.0, 4.0))
        self.spin_mask_width.blockSignals(True)
        self.spin_mask_width.setValue(clamped)
        self.spin_mask_width.blockSignals(False)

        if target_hex is not None:
            hx, _ = _color_to_hex_and_rgb(target_hex, self._target_contour_hex)
            self._target_contour_hex = hx
            self.btn_target_color.setStyleSheet(_solid_swatch_qss(hx))
        if neighbor_hex is not None:
            hx, _ = _color_to_hex_and_rgb(neighbor_hex, self._neighbor_contour_hex)
            self._neighbor_contour_hex = hx
            self.btn_neighbor_color.setStyleSheet(_solid_swatch_qss(hx))
        self._render_current_page()
        self._sync_iris_grid_dialog()

    def get_selected_cell_row(self) -> Optional[Dict[str, Any]]:
        """Return the primary selected cell row dictionary or ``None``."""
        if self._df_cells.empty or not self._selected_global_indices:
            return None
        idx = self._selected_global_indices[0]
        if 0 <= idx < len(self._df_cells):
            return self._df_cells.iloc[idx].to_dict()
        return None

    def get_selected_cell_rows(self) -> List[Dict[str, Any]]:
        """Return all currently selected cell row dictionaries in selection order."""
        if self._df_cells.empty:
            return []
        return [
            self._df_cells.iloc[i].to_dict()
            for i in self._selected_global_indices
            if 0 <= i < len(self._df_cells)
        ]

    def set_canvas_jump_status(self, msg: str, ok: bool = True) -> None:
        """Display non-blocking status feedback, hiding the label cleanly when empty."""
        cleaned = str(msg or "").strip()
        if not cleaned:
            self.lbl_jump_status.clear()
            self.lbl_jump_status.setVisible(False)
            return
        color = CONFIDENCE_HIGH_COLOR if ok else COLOR_DANGER
        self.lbl_jump_status.setStyleSheet(
            f"color: {color}; font-size: 11px; font-weight: bold; background-color: transparent;"
        )
        self.lbl_jump_status.setText(cleaned)
        self.lbl_jump_status.setVisible(True)
        if self.iris_grid_dialog is not None and self.iris_grid_dialog.isVisible():
            self.iris_grid_dialog.set_status(cleaned, ok=ok)

    def _get_crop_radius_px(self) -> int:
        """Return the configured spatial patch crop radius in integer pixels."""
        return _resolve_radius_px(
            self.spin_radius, self._scale_factor, self._scale_calibrated
        )

    def set_scale_calibration(self, scale_factor: float, calibrated: bool) -> None:
        """Rescale patch crop radius between px and µm and sync any open IRIS Grid dialog."""
        sf, is_cal = _rescale_radius_spinbox(
            self.spin_radius,
            self._scale_factor,
            self._scale_calibrated,
            scale_factor,
            calibrated,
            base_min_px=20.0,
            base_max_px=100.0,
            base_step_px=5.0,
        )
        self._scale_factor = sf
        self._scale_calibrated = is_cal
        if self.iris_grid_dialog is not None and hasattr(
            self.iris_grid_dialog, "set_scale_calibration"
        ):
            self.iris_grid_dialog.set_scale_calibration(sf, is_cal)

    def open_in_iris_grid(self) -> Optional[IRISGridDialog]:
        """Open or refresh the interactive ``IRISGridDialog`` mosaic window."""
        if self._df_cells.empty:
            self.set_canvas_jump_status("No cells loaded to display in IRIS Grid.", ok=False)
            return None

        if self.iris_grid_dialog is None:
            self.iris_grid_dialog = IRISGridDialog(self, parent=self)

        self.iris_grid_dialog.sync_from_gallery(fit_view=True)
        self.iris_grid_dialog.show()
        self.iris_grid_dialog.raise_()
        self.iris_grid_dialog.activateWindow()

        r, c = self.iris_grid_dialog.grid_dimensions()
        n_shown = self.iris_grid_dialog.rendered_patch_count()
        self.set_canvas_jump_status(
            f"Opened {n_shown} patches in IRIS Grid ({r}x{c}).",
            ok=True,
        )
        return self.iris_grid_dialog

    def open_in_napari_grid(self, viewer: Optional[Any] = None) -> bool:
        """Compatibility wrapper delegating to ``open_in_iris_grid`` without touching viewer."""
        _ = viewer
        return self.open_in_iris_grid() is not None

    # Internal helpers

    def _get_state(self) -> Any:
        if self.ctx is not None:
            return getattr(self.ctx, "state", None)
        if self.host_panel is not None and getattr(self.host_panel, "ctx", None) is not None:
            return getattr(self.host_panel.ctx, "state", None)
        return None

    def _resolve_viewer(self) -> Any:
        if self.ctx is not None and getattr(self.ctx, "viewer", None) is not None:
            return self.ctx.viewer
        if self.host_panel is not None and getattr(self.host_panel, "ctx", None) is not None:
            return getattr(self.host_panel.ctx, "viewer", None)
        return None

    @staticmethod
    def _extract_sample(row: Mapping[str, Any]) -> str:
        for col in ("file", "sample_id", "Image", "image", "Sample"):
            val = row.get(col)
            if val is not None and str(val).strip():
                return str(val).strip()
        return "Sample_1"

    def _update_channels_menu_label(self) -> None:
        n_active = len(self._active_channels or [])
        n_total = len(self._channel_names)
        self.btn_channels_menu.setText(f"Channels ({n_active}/{n_total}) \u25be")

    def _update_channel_list(
        self,
        channel_names: Sequence[str],
        active_channels: Optional[Sequence[Union[int, str]]] = None,
    ) -> None:
        names = [str(c).strip() for c in channel_names if str(c).strip()]
        if names != self._channel_names:
            self._rebuild_channel_pills(names, active_channels=active_channels)
        elif active_channels is not None:
            self._apply_active_channels_selection(active_channels)
        else:
            self._update_channels_menu_label()

    def _apply_active_channels_selection(
        self,
        active_channels: Sequence[Union[int, str]],
    ) -> None:
        active_names = set()
        for spec in active_channels:
            if isinstance(spec, (int, np.integer)):
                idx = int(spec)
                if 0 <= idx < len(self._channel_names):
                    active_names.add(self._channel_names[idx])
            else:
                s = str(spec).strip().lower()
                for ch in self._channel_names:
                    if ch.lower() == s:
                        active_names.add(ch)
        self._channels_menu.sync_checked(active_names)
        self._active_channels = [ch for ch in self._channel_names if ch in active_names]
        self._update_channels_menu_label()

    def _rebuild_channel_pills(
        self,
        channel_names: Sequence[str],
        active_channels: Optional[Sequence[Union[int, str]]] = None,
    ) -> None:
        self._channel_names = list(channel_names)
        state = self._get_state()
        if active_channels is not None:
            desired_set = set()
            for spec in active_channels:
                if isinstance(spec, (int, np.integer)) and 0 <= int(spec) < len(self._channel_names):
                    desired_set.add(self._channel_names[int(spec)])
                else:
                    s = str(spec).strip().lower()
                    for ch in self._channel_names:
                        if ch.lower() == s:
                            desired_set.add(ch)
        elif self._active_channels is not None:
            desired_set = set(self._active_channels) & set(self._channel_names)
        else:
            desired_set = set(self._channel_names[: min(len(self._channel_names), 4)])

        for idx, ch_name in enumerate(self._channel_names):
            if ch_name not in self._channel_hex:
                fallback = _resolve_channel_hex(ch_name, idx, state=state)
                hx, rgb = _color_to_hex_and_rgb(fallback, fallback)
                self._channel_hex[ch_name] = hx
                self._channel_colors[ch_name] = rgb

        self._channels_menu.rebuild(self._channel_names, desired_set, self._channel_hex)
        self._active_channels = [
            ch for ch in self._channel_names if self._channel_pills[ch].isChecked()
        ]
        self._update_channels_menu_label()

    def _on_channel_toggled(self, *_args: Any) -> None:
        self._active_channels = [
            ch for ch in self._channel_names if self._channel_pills[ch].isChecked()
        ]
        self._update_channels_menu_label()
        self._render_current_page()
        self._sync_iris_grid_dialog()

    def _on_display_option_changed(self, *_args: Any) -> None:
        self._render_current_page()
        self._sync_iris_grid_dialog()

    def _on_pick_channel_color(self, ch_name: str) -> None:
        cur_hex = self._channel_hex.get(ch_name, "#448AFF")
        chosen = QColorDialog.getColor(QColor(cur_hex), self, f"Select Color for {ch_name}")
        if chosen.isValid():
            self.set_channel_color(ch_name, chosen)

    def _on_pick_target_color(self) -> None:
        chosen = QColorDialog.getColor(
            QColor(self._target_contour_hex), self, "Select Target Cell Contour Color"
        )
        if chosen.isValid():
            self.set_contour_style(float(self.spin_mask_width.value()), target_hex=chosen.name())

    def _on_pick_neighbor_color(self) -> None:
        chosen = QColorDialog.getColor(
            QColor(self._neighbor_contour_hex), self, "Select Neighbor Cell Contour Color"
        )
        if chosen.isValid():
            self.set_contour_style(float(self.spin_mask_width.value()), neighbor_hex=chosen.name())

    def _select_all_channels(self) -> None:
        self._channels_menu.sync_checked(set(self._channel_names))
        self._on_channel_toggled()

    def _select_no_channels(self) -> None:
        self._channels_menu.sync_checked(set())
        self._on_channel_toggled()

    def _select_top_channels(self) -> None:
        if not self._channel_names:
            return
        row = self.get_selected_cell_row()
        if row is None and not self._df_cells.empty:
            row = self._df_cells.iloc[0].to_dict()
        if row is None:
            return

        ranked: List[Tuple[float, str]] = []
        for ch in self._channel_names:
            val = _extract_first_finite(row, (ch, f"{ch}_mean"))
            score = float(val) if val is not None else 0.0
            if ch.upper() in ("DAPI", "HOECHST", "HOECHST33342"):
                score += 1e6
            ranked.append((score, ch))
        ranked.sort(reverse=True)
        keep = {ch for _, ch in ranked[: min(4, len(ranked))]}
        self._channels_menu.sync_checked(keep)
        self._on_channel_toggled()

    def _on_grid_combo_changed(self, text: str) -> None:
        parts = str(text).lower().split("x")
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            self.set_grid_dimensions(int(parts[0]), int(parts[1]))

    def _on_prev_page(self) -> None:
        if self._page_idx > 0:
            self._page_idx -= 1
            self._render_current_page()
            self._sync_iris_grid_dialog()

    def _on_next_page(self) -> None:
        total_pages = self._total_pages()
        if self._page_idx + 1 < total_pages:
            self._page_idx += 1
            self._render_current_page()
            self._sync_iris_grid_dialog()

    def _total_pages(self) -> int:
        if self._df_cells.empty:
            return 1
        per_page = max(1, self._grid_rows * self._grid_cols)
        return max(1, int(np.ceil(len(self._df_cells) / per_page)))

    def _on_link_folder_clicked(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select Image & Mask Folder")
        if not folder:
            return
        counts = self.provider.set_external_folder(folder)
        self.folderLinked.emit(folder)
        self.set_canvas_jump_status(
            f"Linked {Path(folder).name}: {counts['images']} images, {counts['masks']} masks indexed.",
            ok=counts["images"] > 0,
        )
        if not self._channel_names and not self._df_cells.empty:
            fov = self.provider.resolve_fov(self._extract_sample(self._df_cells.iloc[0]))
            if fov is not None:
                self._update_channel_list(fov[2])
        self._render_current_page()
        self._sync_iris_grid_dialog()

    def _render_empty_state(self, message: str) -> None:
        self._clear_grid_cards()
        self.grid_widget.setVisible(False)
        self.lbl_fallback.setText(message)
        self.lbl_fallback.setVisible(True)
        self.lbl_page.setText("Page 1 / 1 (0 cells)")
        self.btn_prev.setEnabled(False)
        self.btn_next.setEnabled(False)
        self.btn_jump_canvas.setEnabled(False)
        self.btn_iris_grid.setEnabled(False)

    def _clear_grid_cards(self) -> None:
        while self.grid_layout.count():
            child = self.grid_layout.takeAt(0)
            w = child.widget()
            if w is not None:
                w.deleteLater()
        self._tile_cards.clear()

    def _prepare_tile_render_data(
        self,
        row: Mapping[str, Any],
        *,
        contour_thickness: float = 0.0,
    ) -> Optional[Dict[str, Any]]:
        """Resolve FOV crop, padded fluorescence RGB, cropped mask, and snapped target ID."""
        sample_str = self._extract_sample(row)
        fov = self.provider.resolve_fov(sample_str)
        if fov is None:
            return None
        img_chw, mask_hw, ch_names = fov
        if img_chw is None or getattr(img_chw, "size", 0) == 0:
            return None

        if not self._channel_names and ch_names:
            self._update_channel_list(ch_names)

        px = _extract_first_finite(
            row, ("voron_x", "Pos_X", "pos_x", "centroid_x", "Centroid_X", "x")
        )
        py = _extract_first_finite(
            row, ("voron_y", "Pos_Y", "pos_y", "centroid_y", "Centroid_Y", "y")
        )
        h = int(img_chw.shape[1]) if img_chw.ndim >= 3 else int(img_chw.shape[0])
        w = int(img_chw.shape[2]) if img_chw.ndim >= 3 else int(img_chw.shape[1])
        if px is None or py is None or px < 0 or py < 0 or px >= w or py >= h:
            return None

        pos_id = extract_positive_cell_id(row)
        radius = self._get_crop_radius_px()
        sub_mask, target_id, (pr0, pc0, pr1, pc1) = resolve_patch_mask_and_target_id(
            mask_hw,
            float(px),
            float(py),
            radius,
            h,
            w,
            target_cell_id=pos_id,
            max_snap_px=6.0,
        )
        if pr1 <= pr0 or pc1 <= pc0:
            return None

        _, tgt_rgb = _color_to_hex_and_rgb(self._target_contour_hex, "#00E5FF")
        _, nb_rgb = _color_to_hex_and_rgb(self._neighbor_contour_hex, "#CFD8DC")

        use_local = bool(self.chk_local_contrast.isChecked())
        fov_clims = (
            None
            if use_local
            else self.provider.resolve_fov_contrast_limits(sample_str, channel_names_hint=ch_names)
        )

        if hasattr(img_chw, "compute"):
            sliced = img_chw[:, pr0:pr1, pc0:pc1] if img_chw.ndim >= 3 else img_chw[pr0:pr1, pc0:pc1]
            patch_src = np.asarray(sliced.compute())
            patch_mask = sub_mask
            patch_px = float(px) - float(pc0)
            patch_py = float(py) - float(pr0)
        else:
            patch_src = img_chw
            patch_mask = mask_hw
            patch_px = float(px)
            patch_py = float(py)

        rgb = render_composite_patch(
            patch_src,
            patch_mask,
            ch_names,
            patch_px,
            patch_py,
            target_cell_id=target_id,
            radius=radius,
            active_channels=self._active_channels,
            local_contrast=use_local,
            state=self._get_state(),
            contour_thickness=float(contour_thickness),
            target_contour_color=tgt_rgb,
            neighbor_contour_color=nb_rgb,
            channel_colors=self._channel_colors,
            contrast_limits=fov_clims,
        )

        side = 2 * radius + 1
        ix = int(round(float(px)))
        iy = int(round(float(py)))
        top_pad = max(0, pr0 - (iy - radius))
        left_pad = max(0, pc0 - (ix - radius))

        ph, pw = int(rgb.shape[0]), int(rgb.shape[1])
        if ph != side or pw != side:
            padded = np.zeros((side, side, 3), dtype=np.float32)
            y_end = min(side, top_pad + ph)
            x_end = min(side, left_pad + pw)
            padded[top_pad:y_end, left_pad:x_end] = rgb[: y_end - top_pad, : x_end - left_pad]
            rgb = padded

        return {
            "rgb": rgb,
            "mask_hw": mask_hw,
            "sub_mask": sub_mask,
            "target_id": target_id,
            "side": side,
            "pr0": pr0,
            "pc0": pc0,
            "top_pad": top_pad,
            "left_pad": left_pad,
            "px": float(px),
            "py": float(py),
        }

    def _render_tile_rgb(self, row: Mapping[str, Any]) -> Optional[np.ndarray]:
        data = self._prepare_tile_render_data(
            row, contour_thickness=float(self.spin_mask_width.value())
        )
        return None if data is None else data["rgb"]

    def _render_tile_pixmap(self, row: Mapping[str, Any], target_px: int) -> Optional[QPixmap]:
        """Render smoothly scaled fluorescence pixmap with crisp anti-aliased QPainter contours."""
        data = self._prepare_tile_render_data(row, contour_thickness=0.0)
        if data is None:
            return None

        tgt_px = max(32, int(target_px))
        side = max(1, int(data["side"]))
        pix = _rgb_float_to_qpixmap(data["rgb"]).scaled(
            tgt_px,
            tgt_px,
            Qt.IgnoreAspectRatio,
            Qt.SmoothTransformation,
        )

        mask_width = float(self.spin_mask_width.value())
        if mask_width <= 0.0:
            return pix

        scale = float(tgt_px) / float(side)
        sub_mask = data["sub_mask"]
        target_id = int(data["target_id"])
        left_pad = float(data["left_pad"])
        top_pad = float(data["top_pad"])

        painter = QPainter(pix)
        painter.setRenderHint(QPainter.Antialiasing, True)
        try:
            if data["mask_hw"] is not None and sub_mask is not None and np.any(sub_mask > 0):
                tgt_polys, nb_polys = _extract_patch_contour_polylines(sub_mask, target_id)
                if nb_polys:
                    nb_color = QColor(self._neighbor_contour_hex)
                    nb_color.setAlpha(225)
                    nb_pen = QPen(
                        nb_color,
                        max(1.0, mask_width * 0.7),
                        Qt.DashLine,
                        Qt.RoundCap,
                        Qt.RoundJoin,
                    )
                    painter.setPen(nb_pen)
                    painter.drawPath(_build_contour_path(nb_polys, scale, scale, left_pad, top_pad))

                if tgt_polys:
                    tgt_color = QColor(self._target_contour_hex)
                    tgt_color.setAlpha(255)
                    tgt_pen = QPen(
                        tgt_color,
                        max(1.4, mask_width * 1.15),
                        Qt.SolidLine,
                        Qt.RoundCap,
                        Qt.RoundJoin,
                    )
                    painter.setPen(tgt_pen)
                    painter.drawPath(_build_contour_path(tgt_polys, scale, scale, left_pad, top_pad))
                elif not nb_polys:
                    self._paint_reticle(painter, tgt_px, mask_width)
            else:
                self._paint_reticle(painter, tgt_px, mask_width)
        finally:
            painter.end()

        return pix

    def _paint_reticle(self, painter: QPainter, tgt_px: int, mask_width: float) -> None:
        tgt_color = QColor(self._target_contour_hex)
        tgt_color.setAlpha(240)
        pen = QPen(tgt_color, max(1.4, mask_width * 0.9), Qt.DashLine, Qt.RoundCap, Qt.RoundJoin)
        painter.setPen(pen)
        reticle_r = max(8.0, min(float(tgt_px) * 0.14, 24.0))
        c = float(tgt_px) * 0.5
        painter.drawEllipse(QPointF(c, c), reticle_r, reticle_r)

    def _compute_tile_target_px(self) -> int:
        vp = self.gallery_scroll.viewport()
        vp_w = int(vp.width()) if vp is not None else 0
        vp_h = int(vp.height()) if vp is not None else 0
        if vp_w < 120:
            vp_w = 560
        if vp_h < 120:
            vp_h = 440
        spacing = max(0, int(self.grid_layout.spacing()))
        avail_h = max(
            72,
            (vp_h - spacing * max(0, self._grid_rows - 1) - 8) // max(1, self._grid_rows) - 34,
        )
        avail_w = max(
            72,
            (vp_w - spacing * max(0, self._grid_cols - 1) - 8) // max(1, self._grid_cols) - 12,
        )
        return max(72, min(260, avail_h, avail_w))

    def _render_current_page(self, *_args: Any) -> None:
        if self._df_cells.empty:
            self._render_empty_state("No cells queued for spatial patch inspection.")
            return

        total_cells = len(self._df_cells)
        total_pages = self._total_pages()
        self._page_idx = max(0, min(self._page_idx, total_pages - 1))
        per_page = max(1, self._grid_rows * self._grid_cols)
        start = self._page_idx * per_page
        end = min(total_cells, start + per_page)

        self.lbl_page.setText(f"Page {self._page_idx + 1} / {total_pages} ({total_cells:,} cells)")
        self.btn_prev.setEnabled(self._page_idx > 0)
        self.btn_next.setEnabled(self._page_idx + 1 < total_pages)

        self._clear_grid_cards()
        self.lbl_fallback.setVisible(False)
        self.grid_widget.setVisible(True)

        selected_set = set(self._selected_global_indices)
        tile_target_px = self._compute_tile_target_px()
        self._last_tile_px = tile_target_px

        for local_i, g_idx in enumerate(range(start, end)):
            row = self._df_cells.iloc[g_idx].to_dict()
            card = _PatchTileCard(local_i, parent=self.grid_widget)
            card.clicked.connect(self._on_tile_clicked)

            cid = extract_positive_cell_id(row, ("cell_id", "_orig_object_number", "ObjectNumber"))
            cid_str = str(cid) if cid is not None else str(g_idx)
            sample_str = self._extract_sample(row)
            conf = _extract_first_finite(row, ("ensemble_confidence", "confidence", "Confidence"))
            if conf is not None:
                conf_pct = conf * 100.0 if conf <= 1.0 else conf
                conf_str = f"{conf_pct:.0f}%"
            else:
                conf_str = "N/A"
            card.lbl_header.setText(f"Cell {cid_str} | {sample_str} | {conf_str}")

            cand = str(row.get("candidate_label", row.get("ensemble_label", "")) or "").strip()
            reason = str(row.get("triage_reason", "") or "").strip()
            if cand or reason:
                card.setToolTip(f"Candidate: {cand or 'N/A'}\nReason: {reason or 'N/A'}")

            pix = self._render_tile_pixmap(row, tile_target_px)
            if pix is not None:
                card.lbl_image.setPixmap(pix)
            else:
                card.lbl_image.setText(
                    f"FOV unavailable\n({sample_str})\nLink Folder to view"
                )

            card.set_selected(g_idx in selected_set)
            r_pos = local_i // self._grid_cols
            c_pos = local_i % self._grid_cols
            self.grid_layout.addWidget(card, r_pos, c_pos)
            self._tile_cards.append(card)

        self.btn_iris_grid.setEnabled(total_cells > 0)
        self._update_jump_button_enabled()

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        if not self._df_cells.empty and self.isVisible():
            new_px = self._compute_tile_target_px()
            if abs(new_px - self._last_tile_px) >= 14:
                self._render_current_page()

    def _update_jump_button_enabled(self) -> None:
        row = self.get_selected_cell_row()
        if row is None:
            self.btn_jump_canvas.setEnabled(False)
            return
        px = _extract_first_finite(
            row, ("voron_x", "Pos_X", "pos_x", "centroid_x", "Centroid_X", "x")
        )
        py = _extract_first_finite(
            row, ("voron_y", "Pos_Y", "pos_y", "centroid_y", "Centroid_Y", "y")
        )
        has_host_or_viewer = (
            self.host_panel is not None
            or getattr(self.provider, "host_panel", None) is not None
            or self._resolve_viewer() is not None
        )
        self.btn_jump_canvas.setEnabled(px is not None and py is not None and has_host_or_viewer)

    def _apply_global_selection(self, g_idx: int, modifiers: Any = None) -> None:
        if not (0 <= g_idx < len(self._df_cells)):
            return
        if not modifiers:
            modifiers = Qt.NoModifier
        elif isinstance(modifiers, int) and hasattr(Qt, "KeyboardModifier"):
            modifiers = Qt.KeyboardModifier(modifiers)

        if bool(modifiers & Qt.ControlModifier):
            if g_idx in self._selected_global_indices:
                self._selected_global_indices = [
                    i for i in self._selected_global_indices if i != g_idx
                ]
            else:
                self._selected_global_indices.append(g_idx)
        elif bool(modifiers & Qt.ShiftModifier) and self._last_clicked_global is not None:
            lo = min(self._last_clicked_global, g_idx)
            hi = max(self._last_clicked_global, g_idx)
            self._selected_global_indices = list(range(lo, hi + 1))
        else:
            self._selected_global_indices = [g_idx]

        self._last_clicked_global = g_idx
        per_page = max(1, self._grid_rows * self._grid_cols)
        start = self._page_idx * per_page
        selected_set = set(self._selected_global_indices)
        for local_i, card in enumerate(self._tile_cards):
            card.set_selected((start + local_i) in selected_set)

        self._update_jump_button_enabled()
        self._emit_selection_signals(primary_idx=g_idx)
        if self.iris_grid_dialog is not None and self.iris_grid_dialog.isVisible():
            self.iris_grid_dialog.refresh_selection_ui()

    def _on_tile_clicked(self, page_pos: int, modifiers: Any) -> None:
        per_page = max(1, self._grid_rows * self._grid_cols)
        start = self._page_idx * per_page
        g_idx = start + int(page_pos)
        self._apply_global_selection(g_idx, modifiers)

    def _emit_selection_signals(self, primary_idx: int) -> None:
        if 0 <= primary_idx < len(self._df_cells):
            self.cellClicked.emit(self._df_cells.iloc[primary_idx].to_dict())
        self.selectionChanged.emit(self.get_selected_cell_rows())

    def _on_jump_clicked(self) -> None:
        row = self.get_selected_cell_row()
        if row is None:
            return
        sample = self._extract_sample(row)
        px = _extract_first_finite(
            row, ("voron_x", "Pos_X", "pos_x", "centroid_x", "Centroid_X", "x")
        )
        py = _extract_first_finite(
            row, ("voron_y", "Pos_Y", "pos_y", "centroid_y", "Centroid_Y", "y")
        )
        cid = extract_positive_cell_id(row, ("cell_id", "_orig_object_number", "ObjectNumber"))
        cid_int = int(cid) if cid is not None else -1
        if px is None or py is None:
            self.set_canvas_jump_status("Selected cell lacks spatial coordinates.", ok=False)
            return

        self.jumpToCanvasRequested.emit(sample, float(px), float(py), cid_int)

        host = self.host_panel or getattr(self.provider, "host_panel", None)
        if host is not None and hasattr(host, "jump_to_cell_on_canvas"):
            try:
                ok = bool(host.jump_to_cell_on_canvas(sample, float(px), float(py), cid_int))
                if ok:
                    self.set_canvas_jump_status(
                        f"Centered IRIS canvas on {sample} (cell {cid_int}).", ok=True
                    )
                else:
                    self.set_canvas_jump_status(
                        f"Could not locate '{sample}' on IRIS canvas.", ok=False
                    )
                return
            except Exception as exc:
                self.set_canvas_jump_status(f"Canvas jump failed: {exc}", ok=False)
                return

        viewer = self._resolve_viewer()
        if viewer is not None and hasattr(viewer, "camera"):
            try:
                viewer.camera.center = (float(py), float(px))
                viewer.camera.zoom = max(float(getattr(viewer.camera, "zoom", 1.0)), 4.0)
                self.set_canvas_jump_status(f"Centered IRIS canvas on cell {cid_int}.", ok=True)
                return
            except Exception as exc:
                self.set_canvas_jump_status(f"Canvas jump failed: {exc}", ok=False)
                return
        self.set_canvas_jump_status("No active IRIS canvas available.", ok=False)

    def _sync_iris_grid_dialog(self) -> None:
        if self.iris_grid_dialog is not None and self.iris_grid_dialog.isVisible():
            self.iris_grid_dialog.sync_from_gallery(fit_view=False)

    def closeEvent(self, event: Any) -> None:
        if self.iris_grid_dialog is not None:
            try:
                self.iris_grid_dialog.close()
            except Exception:
                pass
        super().closeEvent(event)


class ChannelRolesDialog(QDialog):
    """Pop-up batch channel-role manager for Phenotyping, Exclude, and Technical markers."""

    rolesChanged = Signal(dict)

    def __init__(
        self,
        channel_roles: Dict[str, str],
        auto_detect_fn: Optional[Callable[..., Dict[str, str]]] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        """Initialize the Channel Roles Manager dialog.

        Args:
            channel_roles: Initial mapping from marker name to canonical role key.
            auto_detect_fn: Optional callable returning auto-detected roles.
            parent: Optional parent Qt widget.
        """
        super().__init__(parent)
        self.setWindowTitle("Channel Roles Manager")
        configure_independent_window(self)
        self.setWindowFlags(
            self.windowFlags() | Qt.WindowMinMaxButtonsHint | Qt.WindowCloseButtonHint
        )
        self.resize(680, 540)
        self.setMinimumSize(520, 420)
        self.setStyleSheet(DIALOG_DARK_THEME)

        self._roles: Dict[str, str] = {str(k): str(v) for k, v in (channel_roles or {}).items()}
        self._markers: List[str] = list(self._roles.keys())
        self._auto_detect_fn = auto_detect_fn
        self._exclude_key = (
            "exclude" if "exclude" in self._roles.values() else "functional_state"
        )
        self._row_combos: Dict[str, QComboBox] = {}

        self._build_ui()
        self._populate_table()

    def _canonical_to_display(self, role_key: str) -> str:
        low = str(role_key or "").strip().lower()
        if low in ("functional_state", "exclude"):
            return "Exclude"
        if low == "technical":
            return "Technical"
        return "Phenotyping"

    def _display_to_canonical(self, display: str) -> str:
        if display == "Exclude":
            return self._exclude_key
        return _ROLE_DISPLAY_TO_CANON.get(display, "phenotyping")

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(8)

        card_flt, flt_lyt = create_section_card(
            "Channel Role Assignment",
            "Filter channels and batch-assign roles as Phenotyping, Exclude, or Technical.",
            margins=(10, 6, 10, 8),
            spacing=6,
        )
        flt_row = QHBoxLayout()
        flt_row.setSpacing(6)

        flt_row.addWidget(QLabel("Search:"))
        self.edit_search = QLineEdit()
        self.edit_search.setPlaceholderText("Filter channel names...")
        self.edit_search.textChanged.connect(self._apply_filters)
        flt_row.addWidget(self.edit_search, 1)

        flt_row.addWidget(QLabel("Role:"))
        self.combo_role_filter = QComboBox()
        self.combo_role_filter.addItems(["All Roles", "Phenotyping", "Exclude", "Technical"])
        self.combo_role_filter.currentIndexChanged.connect(self._apply_filters)
        flt_row.addWidget(self.combo_role_filter)
        flt_lyt.addLayout(flt_row)

        batch_row = QHBoxLayout()
        batch_row.setSpacing(6)

        self.btn_set_pheno = QPushButton("Set Phenotyping")
        self.btn_set_pheno.setStyleSheet(BUTTON_PRIMARY)
        self.btn_set_pheno.clicked.connect(lambda: self._batch_set_role("Phenotyping"))
        batch_row.addWidget(self.btn_set_pheno)

        self.btn_set_exclude = QPushButton("Set Exclude")
        self.btn_set_exclude.setStyleSheet(BUTTON_DANGER)
        self.btn_set_exclude.clicked.connect(lambda: self._batch_set_role("Exclude"))
        batch_row.addWidget(self.btn_set_exclude)

        self.btn_set_technical = QPushButton("Set Technical")
        self.btn_set_technical.setStyleSheet(BUTTON_SECONDARY)
        self.btn_set_technical.clicked.connect(lambda: self._batch_set_role("Technical"))
        batch_row.addWidget(self.btn_set_technical)

        batch_row.addStretch(1)

        self.btn_auto_detect = QPushButton("Auto-Detect Roles")
        self.btn_auto_detect.setStyleSheet(BUTTON_SECONDARY)
        self.btn_auto_detect.clicked.connect(self._on_auto_detect_clicked)
        batch_row.addWidget(self.btn_auto_detect)
        flt_lyt.addLayout(batch_row)
        root.addWidget(card_flt)

        self.table_roles = QTableWidget(0, 2)
        self.table_roles.setHorizontalHeaderLabels(["Marker", "Role"])
        self.table_roles.setAlternatingRowColors(True)
        self.table_roles.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table_roles.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table_roles.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table_roles.verticalHeader().setVisible(False)
        self.table_roles.verticalHeader().setDefaultSectionSize(28)
        self.table_roles.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table_roles.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        root.addWidget(self.table_roles, 1)

        foot = QHBoxLayout()
        foot.setSpacing(8)
        self.lbl_counts = QLabel("")
        style_section_header(self.lbl_counts, subtitle=True)
        foot.addWidget(self.lbl_counts, 1)

        self.btn_apply_close = QPushButton("Close")
        self.btn_close = self.btn_apply_close
        self.btn_apply_close.setStyleSheet(BUTTON_CTA)
        self.btn_apply_close.clicked.connect(self._on_apply_close)
        foot.addWidget(self.btn_apply_close)
        root.addLayout(foot)

    def _populate_table(self) -> None:
        self.table_roles.blockSignals(True)
        self._row_combos.clear()
        try:
            self.table_roles.setRowCount(len(self._markers))
            for r_idx, marker in enumerate(self._markers):
                item_m = QTableWidgetItem(marker)
                item_m.setFlags(Qt.ItemIsSelectable | Qt.ItemIsEnabled)
                self.table_roles.setItem(r_idx, 0, item_m)

                combo = QComboBox()
                combo.addItems(["Phenotyping", "Exclude", "Technical"])
                combo.setCurrentText(self._canonical_to_display(self._roles.get(marker, "phenotyping")))
                combo.currentTextChanged.connect(
                    lambda txt, m=marker: self._on_row_role_changed(m, txt)
                )
                self.table_roles.setCellWidget(r_idx, 1, combo)
                self._row_combos[marker] = combo
        finally:
            self.table_roles.blockSignals(False)

        self._apply_filters()
        self._update_counts_label()

    def _update_counts_label(self) -> None:
        n_ph = sum(1 for v in self._roles.values() if self._canonical_to_display(v) == "Phenotyping")
        n_ex = sum(1 for v in self._roles.values() if self._canonical_to_display(v) == "Exclude")
        n_tc = sum(1 for v in self._roles.values() if self._canonical_to_display(v) == "Technical")
        self.lbl_counts.setText(
            f"Total: {len(self._markers)} | Phenotyping: {n_ph} | Exclude: {n_ex} | Technical: {n_tc}"
        )

    def _on_row_role_changed(self, marker: str, display_role: str) -> None:
        self._roles[marker] = self._display_to_canonical(display_role)
        self._update_counts_label()
        self._apply_filters()

    def _apply_filters(self) -> None:
        query = self.edit_search.text().strip().lower()
        role_flt = self.combo_role_filter.currentText()
        for r_idx, marker in enumerate(self._markers):
            disp = self._canonical_to_display(self._roles.get(marker, "phenotyping"))
            match_q = (not query) or (query in marker.lower())
            match_r = (role_flt == "All Roles") or (disp == role_flt)
            self.table_roles.setRowHidden(r_idx, not (match_q and match_r))

    def _batch_set_role(self, display_role: str) -> None:
        rows = sorted({idx.row() for idx in self.table_roles.selectedIndexes()})
        if not rows:
            cur = self.table_roles.currentRow()
            if cur >= 0:
                rows = [cur]
        if not rows:
            return
        canon = self._display_to_canonical(display_role)
        for r in rows:
            if not (0 <= r < len(self._markers)) or self.table_roles.isRowHidden(r):
                continue
            marker = self._markers[r]
            self._roles[marker] = canon
            combo = self._row_combos.get(marker)
            if combo is not None:
                combo.blockSignals(True)
                combo.setCurrentText(display_role)
                combo.blockSignals(False)
        self._update_counts_label()
        self._apply_filters()

    def _on_auto_detect_clicked(self) -> None:
        detected: Optional[Dict[str, str]] = None
        if self._auto_detect_fn is not None:
            try:
                detected = self._auto_detect_fn(list(self._markers))
            except TypeError:
                detected = self._auto_detect_fn()
        if not detected:
            detected = classify_default_channel_roles(self._markers)
        if "functional_state" in detected.values() and "exclude" not in detected.values():
            self._exclude_key = "functional_state"
        for marker in self._markers:
            if marker in detected:
                self._roles[marker] = str(detected[marker])
                combo = self._row_combos.get(marker)
                if combo is not None:
                    combo.blockSignals(True)
                    combo.setCurrentText(self._canonical_to_display(self._roles[marker]))
                    combo.blockSignals(False)
        self._update_counts_label()
        self._apply_filters()

    def _on_apply_close(self) -> None:
        self.rolesChanged.emit(self.get_roles())
        self.accept()

    def get_roles(self) -> Dict[str, str]:
        """Return a copy of the edited ``{channel_name: role_key}`` mapping."""
        return dict(self._roles)


class PriorMarkerMatrixDialog(QDialog):
    """Pop-up full-size editor hosting a live-synced ``PriorMarkerMatrixWidget``."""

    matrixApplied = Signal(object)
    matrixChanged = Signal(object)

    def __init__(
        self,
        prior_df: Optional[pd.DataFrame],
        available_markers: Sequence[str],
        auto_populate_fn: Optional[Callable[[], Optional[pd.DataFrame]]] = None,
        seed_gating_fn: Optional[Callable[[], Optional[pd.DataFrame]]] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        """Initialize the Prior Marker Knowledge Matrix editor dialog.

        Args:
            prior_df: Initial phenotype-by-marker prior matrix DataFrame.
            available_markers: Ordered marker names displayed as matrix columns.
            auto_populate_fn: Optional callback generating heuristic prior rows.
            seed_gating_fn: Optional callback seeding prior entries from Manual Gating.
            parent: Optional parent Qt widget.
        """
        super().__init__(parent)
        self.setWindowTitle("Prior Marker Knowledge Matrix Editor")
        configure_independent_window(self)
        self.setWindowFlags(
            self.windowFlags() | Qt.WindowMinMaxButtonsHint | Qt.WindowCloseButtonHint
        )
        self.resize(1100, 700)
        self.setMinimumSize(780, 500)
        self.setStyleSheet(DIALOG_DARK_THEME)

        self._available_markers = [str(m).strip() for m in available_markers if str(m).strip()]
        self._auto_populate_fn = auto_populate_fn
        self._seed_gating_fn = seed_gating_fn

        self._build_ui()
        self.matrix_widget.set_prior(prior_df, all_markers=self._available_markers)
        self.matrix_widget.set_column_width(int(self.spin_col_width.value()))

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(8)

        ctrl_card, ctrl_lyt = create_section_card(
            "Prior Matrix Filters & Batch Actions",
            margins=(10, 6, 10, 8),
            spacing=6,
        )

        filter_row = QHBoxLayout()
        filter_row.setSpacing(6)
        filter_row.addWidget(QLabel("Phenotype:"))
        self.edit_search_phenotype = QLineEdit()
        self.edit_search_phenotype.setPlaceholderText("Filter phenotypes...")
        self.edit_search_phenotype.textChanged.connect(self._apply_filters)
        filter_row.addWidget(self.edit_search_phenotype, 1)

        filter_row.addWidget(QLabel("Marker:"))
        self.edit_search_marker = QLineEdit()
        self.edit_search_marker.setPlaceholderText("Filter markers...")
        self.edit_search_marker.textChanged.connect(self._apply_filters)
        filter_row.addWidget(self.edit_search_marker, 1)

        filter_row.addWidget(QLabel("Column Width:"))
        self.spin_col_width = QSpinBox()
        self.spin_col_width.setRange(42, 180)
        self.spin_col_width.setSingleStep(4)
        self.spin_col_width.setValue(68)
        self.spin_col_width.setSuffix(" px")
        self.spin_col_width.valueChanged.connect(self._on_col_width_changed)
        filter_row.addWidget(self.spin_col_width)
        ctrl_lyt.addLayout(filter_row)

        batch_row = QHBoxLayout()
        batch_row.setSpacing(6)

        self.btn_set_one = QPushButton("Set Selected -> 1")
        self.btn_set_one.setStyleSheet(
            "QPushButton { background-color: #1565C0; color: #E3F2FD; font-weight: bold; "
            "border-radius: 4px; padding: 5px 10px; border: 1px solid #2196F3; } "
            "QPushButton:hover { background-color: #1E88E5; }"
        )
        self.btn_set_one.clicked.connect(lambda: self.matrix_widget.set_selected_cells_state("express"))
        batch_row.addWidget(self.btn_set_one)

        self.btn_set_zero = QPushButton("Set Selected -> 0")
        self.btn_set_zero.setStyleSheet(
            "QPushButton { background-color: #8E2424; color: #FFEBEE; font-weight: bold; "
            "border-radius: 4px; padding: 5px 10px; border: 1px solid #C62828; } "
            "QPushButton:hover { background-color: #B71C1C; }"
        )
        self.btn_set_zero.clicked.connect(lambda: self.matrix_widget.set_selected_cells_state("exclude"))
        batch_row.addWidget(self.btn_set_zero)

        self.btn_set_ignore = QPushButton("Set Selected -> Ignore")
        self.btn_set_ignore.setStyleSheet(BUTTON_SECONDARY)
        self.btn_set_ignore.clicked.connect(lambda: self.matrix_widget.set_selected_cells_state("ignore"))
        batch_row.addWidget(self.btn_set_ignore)

        self.btn_add_phenotype = QPushButton("Add Phenotype")
        self.btn_add_phenotype.setStyleSheet(BUTTON_PRIMARY)
        self.btn_add_phenotype.clicked.connect(self._on_add_phenotype)
        batch_row.addWidget(self.btn_add_phenotype)

        self.btn_remove_phenotype = QPushButton("Remove Phenotype")
        self.btn_remove_phenotype.setStyleSheet(BUTTON_DANGER)
        self.btn_remove_phenotype.clicked.connect(self._on_remove_phenotype)
        batch_row.addWidget(self.btn_remove_phenotype)

        self.btn_auto_populate = QPushButton("Auto-Populate Priors")
        self.btn_auto_populate.setStyleSheet(BUTTON_SECONDARY)
        self.btn_auto_populate.clicked.connect(self._on_auto_populate)
        batch_row.addWidget(self.btn_auto_populate)

        self.btn_populate_gating = QPushButton("Populate from Gating")
        self.btn_populate_gating.setStyleSheet(BUTTON_SECONDARY)
        self.btn_populate_gating.clicked.connect(self._on_seed_gating)
        batch_row.addWidget(self.btn_populate_gating)

        batch_row.addStretch(1)
        ctrl_lyt.addLayout(batch_row)
        root.addWidget(ctrl_card)

        self.matrix_widget = PriorMarkerMatrixWidget(parent=self)
        self.matrix_widget.btn_popout_matrix.setVisible(False)
        self.matrix_widget.btn_add_phenotype.setVisible(False)
        self.matrix_widget.btn_remove_selected.setVisible(False)
        self.matrix_widget.btn_seed_gating.setVisible(False)
        self.matrix_widget.btn_set_one.setVisible(False)
        self.matrix_widget.btn_set_zero.setVisible(False)
        self.matrix_widget.btn_set_ignore.setVisible(False)
        self.matrix_widget.lbl_batch_cells.setVisible(False)
        self.matrix_widget.priorChanged.connect(self._on_matrix_changed)
        self.matrix_widget.seedFromGatingRequested.connect(self._on_seed_gating)
        root.addWidget(self.matrix_widget, 1)

        foot = QHBoxLayout()
        foot.addStretch(1)
        self.btn_apply_close = QPushButton("Close")
        self.btn_close = self.btn_apply_close
        self.btn_apply_close.setStyleSheet(BUTTON_CTA)
        self.btn_apply_close.clicked.connect(self._on_apply_close)
        foot.addWidget(self.btn_apply_close)
        root.addLayout(foot)

    def _on_col_width_changed(self, width: int) -> None:
        self.matrix_widget.set_column_width(int(width))

    def _apply_filters(self) -> None:
        self.matrix_widget.filter_view(
            self.edit_search_phenotype.text(),
            self.edit_search_marker.text(),
        )

    def _on_matrix_changed(self) -> None:
        self.matrixChanged.emit(self.get_prior_df())

    def _on_add_phenotype(self) -> None:
        name, ok = QInputDialog.getText(self, "Add Phenotype", "New phenotype name:")
        if ok and str(name).strip():
            if not self.matrix_widget.add_phenotype(name):
                QMessageBox.warning(
                    self,
                    "Invalid Phenotype",
                    f"Phenotype '{str(name).strip()}' is empty or already exists.",
                )
            else:
                self._apply_filters()

    def _on_remove_phenotype(self) -> None:
        self.matrix_widget._on_remove_selected_clicked()
        self._apply_filters()

    def _on_auto_populate(self) -> None:
        res: Optional[pd.DataFrame] = None
        if self._auto_populate_fn is not None:
            res = self._auto_populate_fn()
        else:
            res = build_prior_from_rules([], self._available_markers)
        if isinstance(res, pd.DataFrame) and not res.empty:
            self.matrix_widget.set_prior(res, all_markers=self._available_markers)
            self._apply_filters()
            self.matrixChanged.emit(self.get_prior_df())

    def _on_seed_gating(self) -> None:
        if self._seed_gating_fn is not None:
            res = self._seed_gating_fn()
            if isinstance(res, pd.DataFrame):
                self.matrix_widget.set_prior(res, all_markers=self._available_markers)
                self._apply_filters()
                self.matrixChanged.emit(self.get_prior_df())
                return
        self._on_auto_populate()

    def _on_apply_close(self) -> None:
        self.matrixApplied.emit(self.get_prior_df())
        self.accept()

    def get_prior_df(self) -> pd.DataFrame:
        """Return the edited prior matrix as a ``pd.DataFrame``."""
        return self.matrix_widget.get_prior()


class QuantitativeProfileDialog(QDialog):
    """Resizable pop-up dialog rendering marker Z-score & vote profile with Figure Studio handoff."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        """Initialize the Quantitative Marker & Vote Profile dialog.

        Args:
            parent: Optional parent Qt widget.
        """
        super().__init__(parent)
        self.setWindowTitle("Quantitative Marker & Vote Profile")
        configure_independent_window(self)
        self.setWindowFlags(
            self.windowFlags() | Qt.WindowMinMaxButtonsHint | Qt.WindowCloseButtonHint
        )
        self.resize(940, 680)
        self.setMinimumSize(640, 480)
        self.setStyleSheet(DIALOG_DARK_THEME)

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(6)

        self.profile_widget = QuantitativeProfileWidget(parent=self)
        self.fig = self.profile_widget.fig
        self.canvas = self.profile_widget.canvas
        self.btn_figure_studio = self.profile_widget.btn_figure_studio
        root.addWidget(self.profile_widget, 1)

    def update_profile(
        self,
        data: Any,
        markers: Sequence[str],
        model_vote_cols: Sequence[str] = (),
        prior_row: Optional[Mapping[str, Any]] = None,
        title: str = "",
        **kwargs: Any,
    ) -> None:
        """Update the embedded quantitative marker & model vote figure."""
        if title:
            self.setWindowTitle(f"Quantitative Profile - {title}")
        self.profile_widget.update_profile(
            data,
            markers,
            model_vote_cols=model_vote_cols,
            prior_row=prior_row,
            title=title,
            **kwargs,
        )

    def closeEvent(self, event: Any) -> None:
        if self.profile_widget._studio_dialog is not None:
            try:
                self.profile_widget._studio_dialog.close()
            except Exception:
                pass
        super().closeEvent(event)


class _MosaicGraphicsView(QGraphicsView):
    """Pan-and-zoom QGraphicsView supporting cursor-anchored wheel zoom and click selection."""

    tileClicked = Signal(int, object)

    def __init__(self, scene: QGraphicsScene, parent: Optional[QWidget] = None) -> None:
        super().__init__(scene, parent)
        self.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setBackgroundBrush(QBrush(QColor(COLOR_WELL_BG)))
        self.setFrameShape(QFrame.NoFrame)
        self._press_pos: Optional[QPoint] = None

    def current_zoom(self) -> float:
        return float(self.transform().m11())

    def scale_by(self, factor: float) -> None:
        cur = self.current_zoom()
        new_z = max(0.15, min(8.0, cur * float(factor)))
        if cur > 0.0:
            eff = new_z / cur
            self.scale(eff, eff)

    def wheelEvent(self, event: Any) -> None:
        delta = event.angleDelta().y()
        if delta == 0:
            delta = event.pixelDelta().y()
        if delta > 0:
            self.scale_by(1.15)
            event.accept()
            return
        if delta < 0:
            self.scale_by(1.0 / 1.15)
            event.accept()
            return
        super().wheelEvent(event)

    def mousePressEvent(self, event: Any) -> None:
        if event.button() == Qt.LeftButton:
            self._press_pos = QPoint(event.pos())
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: Any) -> None:
        if event.button() == Qt.LeftButton and self._press_pos is not None:
            if (event.pos() - self._press_pos).manhattanLength() <= 5:
                for itm in self.items(event.pos()):
                    g_idx = itm.data(0)
                    if g_idx is not None:
                        self.tileClicked.emit(int(g_idx), event.modifiers())
                        break
        self._press_pos = None
        super().mouseReleaseEvent(event)


class IRISGridDialog(QDialog):
    """Interactive pop-up mosaic viewer for inspecting 2x2..8x8 spatial patches with vector contours."""

    TILE_PX: int = 220
    CARD_GAP: int = 14
    CARD_PAD: int = 8
    HEADER_H: int = 26

    def __init__(
        self,
        gallery: SpatialPatchGalleryWidget,
        parent: Optional[QWidget] = None,
    ) -> None:
        """Initialize the IRIS Grid spatial patch mosaic dialog.

        Args:
            gallery: Backing ``SpatialPatchGalleryWidget`` providing cell rows and settings.
            parent: Optional parent Qt widget.
        """
        super().__init__(parent)
        self._gallery = gallery
        self._grid_rows: int = max(2, int(gallery._grid_rows))
        self._grid_cols: int = max(2, int(gallery._grid_cols))
        self._last_parent_grid: Tuple[int, int] = (gallery._grid_rows, gallery._grid_cols)
        self._page_idx: int = int(gallery._page_idx)
        self._syncing: bool = False
        self._pending_fit: bool = True
        self._scale_factor: float = 1.0
        self._scale_calibrated: bool = False

        self._tile_cards: Dict[int, QGraphicsRectItem] = {}
        self._tile_has_fov: Dict[int, bool] = {}

        self.setWindowTitle("IRIS Grid - Spatial Patch Mosaic")
        configure_independent_window(self)
        self.setWindowFlags(
            self.windowFlags() | Qt.WindowMinMaxButtonsHint | Qt.WindowCloseButtonHint
        )
        self.resize(1280, 860)
        self.setMinimumSize(820, 560)
        self.setStyleSheet(DIALOG_DARK_THEME)

        self._build_ui()
        self.sync_from_gallery(fit_view=True)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(6)

        ctrl_card, ctrl_lyt = create_section_card(margins=(10, 6, 10, 6), spacing=5)

        row1 = QHBoxLayout()
        row1.setSpacing(6)

        self.lbl_title = QLabel("IRIS Grid - Spatial Patch Mosaic")
        style_section_header(self.lbl_title, subtitle=False)
        row1.addWidget(self.lbl_title, 1)

        row1.addWidget(QLabel("Grid:"))
        self.combo_grid = QComboBox()
        self.combo_grid.addItems(["2x2", "3x3", "4x4", "5x5", "6x6", "8x8"])
        self.combo_grid.currentTextChanged.connect(self._on_grid_changed)
        row1.addWidget(self.combo_grid)

        self.lbl_radius = QLabel("Radius:")
        row1.addWidget(self.lbl_radius)
        self.spin_radius = QDoubleSpinBox()
        self.spin_radius.setDecimals(0)
        self.spin_radius.setRange(20.0, 100.0)
        self.spin_radius.setSingleStep(5.0)
        self.spin_radius.setValue(40.0)
        self.spin_radius.setSuffix(" px")
        self.spin_radius.valueChanged.connect(self._on_radius_changed)
        row1.addWidget(self.spin_radius)

        self.btn_prev = QPushButton("Prev")
        self.btn_prev.setStyleSheet(BUTTON_SECONDARY)
        self.btn_prev.clicked.connect(self._on_prev_page)
        row1.addWidget(self.btn_prev)

        self.lbl_page = QLabel("Page 1 / 1")
        style_section_header(self.lbl_page, subtitle=True)
        row1.addWidget(self.lbl_page)

        self.btn_next = QPushButton("Next")
        self.btn_next.setStyleSheet(BUTTON_SECONDARY)
        self.btn_next.clicked.connect(self._on_next_page)
        row1.addWidget(self.btn_next)

        self.btn_fit_grid = QPushButton("Fit Grid")
        self.btn_fit_grid.setStyleSheet(BUTTON_SECONDARY)
        self.btn_fit_grid.clicked.connect(self.fit_grid)
        row1.addWidget(self.btn_fit_grid)

        self.btn_zoom_reset = QPushButton("1:1")
        self.btn_zoom_reset.setStyleSheet(BUTTON_SECONDARY)
        self.btn_zoom_reset.clicked.connect(self.zoom_reset)
        row1.addWidget(self.btn_zoom_reset)

        self.btn_zoom_in = QPushButton("Zoom +")
        self.btn_zoom_in.setStyleSheet(BUTTON_SECONDARY)
        self.btn_zoom_in.clicked.connect(self.zoom_in)
        row1.addWidget(self.btn_zoom_in)

        self.btn_zoom_out = QPushButton("Zoom -")
        self.btn_zoom_out.setStyleSheet(BUTTON_SECONDARY)
        self.btn_zoom_out.clicked.connect(self.zoom_out)
        row1.addWidget(self.btn_zoom_out)
        ctrl_lyt.addLayout(row1)

        row2 = _FlowLayout(h_spacing=6, v_spacing=4)

        self._channels_menu = _ChannelSelectorMenu(self)
        self.channels_menu = self._channels_menu
        self.edit_channel_search = self._channels_menu.edit_search
        self.btn_top_channels = self._channels_menu.btn_top
        self.btn_all_channels = self._channels_menu.btn_all
        self.btn_none_channels = self._channels_menu.btn_none
        self.chk_local_contrast = self._channels_menu.chk_local_contrast
        self._channel_swatches = self._channels_menu.swatches
        self._channel_pills = self._channels_menu.pills

        self._channels_menu.channelToggled.connect(self._on_channel_toggled)
        self._channels_menu.colorPickRequested.connect(self._on_pick_channel_color)
        self._channels_menu.topRequested.connect(self._on_top_channels)
        self._channels_menu.allRequested.connect(self._on_all_channels)
        self._channels_menu.noneRequested.connect(self._on_none_channels)
        self._channels_menu.localContrastToggled.connect(self._on_local_contrast_toggled)

        self.btn_channels_menu = QPushButton("Channels (0/0) \u25be")
        self.btn_channels_menu.setStyleSheet(BUTTON_SECONDARY)
        self.btn_channels_menu.clicked.connect(
            lambda: self._channels_menu.popup_below(self.btn_channels_menu)
        )
        row2.addWidget(self.btn_channels_menu)

        row2.addWidget(QLabel("Mask:"))
        self.spin_mask_width = QDoubleSpinBox()
        self.spin_mask_width.setRange(0.0, 4.0)
        self.spin_mask_width.setSingleStep(0.5)
        self.spin_mask_width.setDecimals(1)
        self.spin_mask_width.valueChanged.connect(self._on_mask_width_changed)
        row2.addWidget(self.spin_mask_width)

        self.btn_target_color = QPushButton("Target")
        self.btn_target_color.setStyleSheet(_solid_swatch_qss(self._gallery._target_contour_hex))
        self.btn_target_color.clicked.connect(self._gallery._on_pick_target_color)
        row2.addWidget(self.btn_target_color)

        self.btn_neighbor_color = QPushButton("Neighbor")
        self.btn_neighbor_color.setStyleSheet(_solid_swatch_qss(self._gallery._neighbor_contour_hex))
        self.btn_neighbor_color.clicked.connect(self._gallery._on_pick_neighbor_color)
        row2.addWidget(self.btn_neighbor_color)

        self.btn_link_folder = QPushButton("Link Folder")
        self.btn_link_folder.setStyleSheet(BUTTON_SECONDARY)
        self.btn_link_folder.clicked.connect(self._gallery._on_link_folder_clicked)
        row2.addWidget(self.btn_link_folder)

        self.btn_jump_canvas = QPushButton("Jump to Cell on IRIS Canvas")
        self.btn_jump_canvas.setStyleSheet(BUTTON_PRIMARY)
        self.btn_jump_canvas.clicked.connect(self._gallery._on_jump_clicked)
        row2.addWidget(self.btn_jump_canvas)

        ctrl_lyt.addLayout(row2)

        self.lbl_status = QLabel("")
        self.lbl_status.setStyleSheet(
            f"color: {COLOR_MUTED}; font-size: 11px; background-color: transparent;"
        )
        self.lbl_status.setWordWrap(True)
        self.lbl_status.setVisible(False)
        ctrl_lyt.addWidget(self.lbl_status)

        root.addWidget(ctrl_card)

        self.scene = QGraphicsScene(self)
        self.view = _MosaicGraphicsView(self.scene, self)
        self.view.tileClicked.connect(self._on_scene_tile_clicked)
        root.addWidget(self.view, 1)

        # Bottom Quick Adjudication Bar (visible only when adjudication_callbacks are set)
        adj_card, adj_lyt = create_section_card(margins=(10, 6, 10, 6), spacing=6)
        self.adjudication_bar = adj_card
        adj_row = QHBoxLayout()
        adj_row.setSpacing(6)

        self.lbl_grid_target = QLabel("Target: None")
        style_section_header(self.lbl_grid_target, subtitle=True)
        self.lbl_grid_target.setMinimumWidth(180)
        adj_row.addWidget(self.lbl_grid_target, 1)

        self.btn_accept_candidate = QPushButton("Accept Candidate")
        self.btn_accept_candidate.setStyleSheet(BUTTON_CTA)
        self.btn_accept_candidate.clicked.connect(self._on_accept_candidate)
        adj_row.addWidget(self.btn_accept_candidate)

        self.btn_assign_runner_up = QPushButton("Assign Runner-Up")
        self.btn_assign_runner_up.setStyleSheet(BUTTON_PRIMARY)
        self.btn_assign_runner_up.clicked.connect(self._on_assign_runner_up)
        adj_row.addWidget(self.btn_assign_runner_up)

        self.btn_mark_unassigned = QPushButton("Mark Unassigned")
        self.btn_mark_unassigned.setStyleSheet(BUTTON_DANGER)
        self.btn_mark_unassigned.clicked.connect(self._on_mark_unassigned)
        adj_row.addWidget(self.btn_mark_unassigned)

        adj_row.addWidget(QLabel("Phenotype:"))
        self.combo_phenotype = QComboBox()
        self.combo_phenotype.setEditable(True)
        self.combo_phenotype.setInsertPolicy(QComboBox.NoInsert)
        self.combo_phenotype.setMinimumWidth(160)
        adj_row.addWidget(self.combo_phenotype)

        self.btn_apply_phenotype = QPushButton("Apply Phenotype")
        self.btn_apply_phenotype.setStyleSheet(BUTTON_PRIMARY)
        self.btn_apply_phenotype.clicked.connect(self._on_apply_phenotype)
        adj_row.addWidget(self.btn_apply_phenotype)

        self.btn_quant_profile = QPushButton("\u2922 Quantitative Profile")
        self.btn_quant_profile.setStyleSheet(POPOUT_BUTTON_STYLE)
        self.btn_quant_profile.clicked.connect(self._on_open_quant_profile)
        adj_row.addWidget(self.btn_quant_profile)

        adj_lyt.addLayout(adj_row)
        root.addWidget(self.adjudication_bar)
        self.refresh_adjudication_bar()

    # Public View Controls

    def grid_dimensions(self) -> Tuple[int, int]:
        """Return ``(rows, cols)`` of the current mosaic layout."""
        return (self._grid_rows, self._grid_cols)

    def rendered_patch_count(self) -> int:
        """Return the number of rendered cell patch cards in the scene."""
        return len(self._tile_cards)

    def fit_grid(self) -> None:
        """Fit the full mosaic scene rectangle cleanly inside the viewport."""
        rect = self.scene.sceneRect()
        if rect.isValid() and rect.width() > 0.0 and rect.height() > 0.0:
            self.view.resetTransform()
            self.view.fitInView(rect, Qt.KeepAspectRatio)

    def zoom_reset(self) -> None:
        """Reset viewport zoom and pan transform to 1:1."""
        self.view.resetTransform()

    def zoom_in(self) -> None:
        """Zoom the mosaic viewport in by 25%."""
        self.view.scale_by(1.25)

    def zoom_out(self) -> None:
        """Zoom the mosaic viewport out by 20%."""
        self.view.scale_by(1.0 / 1.25)

    def set_status(self, msg: str, ok: bool = True) -> None:
        """Display non-blocking status feedback, hiding the label when empty.

        Args:
            msg: Status message text.
            ok: Whether the message denotes a successful operation.
        """
        cleaned = str(msg or "").strip()
        if not cleaned:
            self.lbl_status.clear()
            self.lbl_status.setVisible(False)
            return
        color = CONFIDENCE_HIGH_COLOR if ok else COLOR_DANGER
        self.lbl_status.setStyleSheet(
            f"color: {color}; font-size: 11px; font-weight: bold; background-color: transparent;"
        )
        self.lbl_status.setText(cleaned)
        self.lbl_status.setVisible(True)

    # Sync & Rendering

    def sync_from_gallery(self, *, fit_view: bool = False) -> None:
        """Synchronize grid, display controls, channels, selection, and mosaic scene from parent."""
        if self._syncing:
            return
        self._syncing = True
        try:
            g = self._gallery
            title_txt = g._gallery_title or "Spatial Patch Mosaic"
            self.lbl_title.setText(f"IRIS Grid - {title_txt}")

            parent_grid = (g._grid_rows, g._grid_cols)
            if parent_grid != self._last_parent_grid:
                self._grid_rows, self._grid_cols = parent_grid
                self._last_parent_grid = parent_grid
                self._page_idx = g._page_idx

            grid_label = f"{self._grid_rows}x{self._grid_cols}"
            if self.combo_grid.findText(grid_label) >= 0:
                self.combo_grid.blockSignals(True)
                self.combo_grid.setCurrentText(grid_label)
                self.combo_grid.blockSignals(False)

            self.set_scale_calibration(g._scale_factor, g._scale_calibrated)
            self.spin_radius.blockSignals(True)
            self.spin_radius.setValue(float(g.spin_radius.value()))
            self.spin_radius.blockSignals(False)

            self.spin_mask_width.blockSignals(True)
            self.spin_mask_width.setValue(float(g.spin_mask_width.value()))
            self.spin_mask_width.blockSignals(False)

            self.chk_local_contrast.blockSignals(True)
            self.chk_local_contrast.setChecked(bool(g.chk_local_contrast.isChecked()))
            self.chk_local_contrast.blockSignals(False)

            self.btn_target_color.setStyleSheet(_solid_swatch_qss(g._target_contour_hex))
            self.btn_neighbor_color.setStyleSheet(_solid_swatch_qss(g._neighbor_contour_hex))

            active_set = set(g._active_channels or ())
            if list(self._channel_pills.keys()) != list(g._channel_names):
                self._channels_menu.rebuild(g._channel_names, active_set, g._channel_hex)
            else:
                self._channels_menu.sync_checked(active_set)
                for ch_name, hx in g._channel_hex.items():
                    self._channels_menu.update_channel_color(ch_name, hx)

            n_active = len(g._active_channels or ())
            n_total = len(g._channel_names)
            self.btn_channels_menu.setText(f"Channels ({n_active}/{n_total}) \u25be")

            self._render_mosaic()
            self.refresh_adjudication_bar()
            if fit_view:
                self._pending_fit = True
                self.fit_grid()
        finally:
            self._syncing = False

    def _total_pages(self) -> int:
        df = self._gallery._df_cells
        if df.empty:
            return 1
        per_page = max(1, self._grid_rows * self._grid_cols)
        return max(1, int(np.ceil(len(df) / per_page)))

    def _render_mosaic(self) -> None:
        self.scene.clear()
        self._tile_cards.clear()
        self._tile_has_fov.clear()

        df = self._gallery._df_cells
        if df.empty:
            self.lbl_page.setText("Page 1 / 1 (0 cells)")
            self.btn_prev.setEnabled(False)
            self.btn_next.setEnabled(False)
            self.scene.setSceneRect(QRectF(0, 0, 400, 200))
            return

        total_cells = len(df)
        total_pages = self._total_pages()
        self._page_idx = max(0, min(self._page_idx, total_pages - 1))
        per_page = max(1, self._grid_rows * self._grid_cols)
        start = self._page_idx * per_page
        end = min(total_cells, start + per_page)

        self.lbl_page.setText(f"Page {self._page_idx + 1} / {total_pages} ({total_cells:,} cells)")
        self.btn_prev.setEnabled(self._page_idx > 0)
        self.btn_next.setEnabled(self._page_idx + 1 < total_pages)

        card_w = self.TILE_PX + 2 * self.CARD_PAD
        card_h = self.HEADER_H + self.TILE_PX + self.CARD_PAD
        gap = self.CARD_GAP
        mask_width = float(self._gallery.spin_mask_width.value())

        hdr_font = QFont()
        hdr_font.setPointSize(9)
        hdr_font.setBold(True)
        fm = QFontMetrics(hdr_font)

        max_col = 0
        max_row = 0
        for local_i, g_idx in enumerate(range(start, end)):
            row = df.iloc[g_idx].to_dict()
            r_pos = local_i // self._grid_cols
            c_pos = local_i % self._grid_cols
            max_row = max(max_row, r_pos)
            max_col = max(max_col, c_pos)

            x0 = float(c_pos * (card_w + gap))
            y0 = float(r_pos * (card_h + gap))

            card = QGraphicsRectItem(0.0, 0.0, float(card_w), float(card_h))
            card.setPos(x0, y0)
            card.setData(0, g_idx)
            card.setCursor(Qt.PointingHandCursor)

            cid = extract_positive_cell_id(row, ("cell_id", "_orig_object_number", "ObjectNumber"))
            cid_str = str(cid) if cid is not None else str(g_idx)
            sample_str = self._gallery._extract_sample(row)
            cand = str(row.get("candidate_label", row.get("ensemble_label", "")) or "").strip()
            conf = _extract_first_finite(row, ("ensemble_confidence", "confidence", "Confidence"))
            if conf is not None:
                conf_pct = conf * 100.0 if conf <= 1.0 else conf
                conf_str = f"{conf_pct:.0f}%"
            else:
                conf_str = "N/A"
            cand_txt = cand or "Unassigned"
            hdr_full = f"Cell {cid_str} | {sample_str} | {cand_txt} ({conf_str})"
            hdr_elided = fm.elidedText(hdr_full, Qt.ElideRight, card_w - 14)

            hdr_item = QGraphicsSimpleTextItem(hdr_elided, card)
            hdr_item.setFont(hdr_font)
            hdr_item.setBrush(QBrush(QColor(COLOR_TEXT_HEADER)))
            hdr_item.setPos(7.0, 5.0)
            hdr_item.setData(0, g_idx)

            reason = str(row.get("triage_reason", "") or "").strip()
            tip = hdr_full + (f"\nReason: {reason}" if reason else "")
            card.setToolTip(tip)

            data = self._gallery._prepare_tile_render_data(row, contour_thickness=0.0)
            if data is not None:
                self._tile_has_fov[g_idx] = True
                pix = _rgb_float_to_qpixmap(data["rgb"]).scaled(
                    self.TILE_PX,
                    self.TILE_PX,
                    Qt.IgnoreAspectRatio,
                    Qt.SmoothTransformation,
                )
                pix_item = QGraphicsPixmapItem(pix, card)
                pix_item.setTransformationMode(Qt.SmoothTransformation)
                pix_item.setPos(float(self.CARD_PAD), float(self.HEADER_H))
                pix_item.setData(0, g_idx)

                if mask_width > 0.0:
                    self._add_vector_contours_to_card(
                        card,
                        g_idx,
                        data,
                        mask_width,
                    )
            else:
                self._tile_has_fov[g_idx] = False
                bg_box = QGraphicsRectItem(
                    float(self.CARD_PAD),
                    float(self.HEADER_H),
                    float(self.TILE_PX),
                    float(self.TILE_PX),
                    card,
                )
                bg_box.setBrush(QBrush(QColor(COLOR_WELL_BG)))
                bg_box.setPen(QPen(Qt.NoPen))
                bg_box.setData(0, g_idx)

                msg_item = QGraphicsTextItem(
                    f"FOV unavailable\n({sample_str})\nLink Folder to view", card
                )
                msg_item.setDefaultTextColor(QColor(COLOR_MUTED))
                msg_item.setTextWidth(float(self.TILE_PX - 16))
                msg_item.setPos(float(self.CARD_PAD + 8), float(self.HEADER_H + self.TILE_PX * 0.34))
                msg_item.setData(0, g_idx)

            self.scene.addItem(card)
            self._tile_cards[g_idx] = card

        total_w = float((max_col + 1) * card_w + max_col * gap)
        total_h = float((max_row + 1) * card_h + max_row * gap)
        self.scene.setSceneRect(QRectF(-12.0, -12.0, total_w + 24.0, total_h + 24.0))
        self.refresh_selection_ui()

    def _add_vector_contours_to_card(
        self,
        card: QGraphicsRectItem,
        g_idx: int,
        data: Mapping[str, Any],
        mask_width: float,
    ) -> None:
        side = max(1, int(data["side"]))
        scale = float(self.TILE_PX) / float(side)
        sub_mask = data["sub_mask"]
        target_id = int(data["target_id"])
        left_pad = float(data["left_pad"])
        top_pad = float(data["top_pad"])

        drawn_any = False
        if data["mask_hw"] is not None and sub_mask is not None and np.any(sub_mask > 0):
            tgt_polys, nb_polys = _extract_patch_contour_polylines(sub_mask, target_id)
            if nb_polys:
                nb_color = QColor(self._gallery._neighbor_contour_hex)
                nb_color.setAlpha(225)
                nb_pen = QPen(
                    nb_color,
                    max(1.0, mask_width * 0.7),
                    Qt.DashLine,
                    Qt.RoundCap,
                    Qt.RoundJoin,
                )
                nb_item = QGraphicsPathItem(
                    _build_contour_path(nb_polys, scale, scale, left_pad, top_pad), card
                )
                nb_item.setPen(nb_pen)
                nb_item.setPos(float(self.CARD_PAD), float(self.HEADER_H))
                nb_item.setData(0, g_idx)
                drawn_any = True

            if tgt_polys:
                tgt_color = QColor(self._gallery._target_contour_hex)
                tgt_color.setAlpha(255)
                tgt_pen = QPen(
                    tgt_color,
                    max(1.4, mask_width * 1.15),
                    Qt.SolidLine,
                    Qt.RoundCap,
                    Qt.RoundJoin,
                )
                tgt_item = QGraphicsPathItem(
                    _build_contour_path(tgt_polys, scale, scale, left_pad, top_pad), card
                )
                tgt_item.setPen(tgt_pen)
                tgt_item.setPos(float(self.CARD_PAD), float(self.HEADER_H))
                tgt_item.setData(0, g_idx)
                drawn_any = True

        if not drawn_any:
            tgt_color = QColor(self._gallery._target_contour_hex)
            tgt_color.setAlpha(240)
            ret_pen = QPen(
                tgt_color,
                max(1.4, mask_width * 0.9),
                Qt.DashLine,
                Qt.RoundCap,
                Qt.RoundJoin,
            )
            r_px = max(12.0, float(self.TILE_PX) * 0.13)
            c_xy = float(self.TILE_PX) * 0.5
            ret_path = QPainterPath()
            ret_path.addEllipse(QPointF(c_xy, c_xy), r_px, r_px)
            ret_item = QGraphicsPathItem(ret_path, card)
            ret_item.setPen(ret_pen)
            ret_item.setPos(float(self.CARD_PAD), float(self.HEADER_H))
            ret_item.setData(0, g_idx)

    def refresh_selection_ui(self) -> None:
        """Update mosaic tile selection highlights, canvas jump state, and adjudication bar."""
        selected_set = set(self._gallery._selected_global_indices)
        sel_pen = QPen(QColor(COLOR_INFO), 2.5)
        unsel_pen = QPen(QColor(COLOR_CARD_BORDER), 1.0)
        sel_brush = QBrush(QColor("#212c3c"))
        unsel_brush = QBrush(QColor("#1b1f27"))

        for g_idx, card in self._tile_cards.items():
            is_sel = g_idx in selected_set
            card.setPen(sel_pen if is_sel else unsel_pen)
            card.setBrush(sel_brush if is_sel else unsel_brush)

        self.btn_jump_canvas.setEnabled(self._gallery.btn_jump_canvas.isEnabled())
        self._update_adjudication_target_ui()

    def refresh_adjudication_bar(self) -> None:
        has_cb = self._gallery.has_adjudication_callbacks()
        self.adjudication_bar.setVisible(has_cb)
        if not has_cb:
            return
        cbs = self._gallery._adjudication_callbacks
        self.btn_accept_candidate.setEnabled("accept_candidate" in cbs)
        self.btn_assign_runner_up.setEnabled("assign_runner_up" in cbs)
        self.btn_mark_unassigned.setEnabled("mark_unassigned" in cbs)
        self.btn_apply_phenotype.setEnabled("apply_phenotype" in cbs)
        self.btn_quant_profile.setEnabled("open_quant_profile" in cbs)

        cur_txt = self.combo_phenotype.currentText().strip()
        opts = self._gallery.get_phenotype_options()
        self.combo_phenotype.blockSignals(True)
        self.combo_phenotype.clear()
        self.combo_phenotype.addItems(opts)
        if cur_txt:
            self.combo_phenotype.setCurrentText(cur_txt)
        self.combo_phenotype.blockSignals(False)
        self._update_adjudication_target_ui()

    def _update_adjudication_target_ui(self) -> None:
        if not self._gallery.has_adjudication_callbacks():
            return
        rows = self._gallery.get_selected_cell_rows()
        if not rows:
            self.lbl_grid_target.setText("Target: None")
            return
        primary = rows[0]
        cid = extract_positive_cell_id(primary, ("cell_id", "_orig_object_number", "ObjectNumber"))
        cid_str = str(cid) if cid is not None else "?"
        sample_str = self._gallery._extract_sample(primary)
        cand = str(primary.get("candidate_label", primary.get("ensemble_label", "")) or "Unassigned")
        if len(rows) == 1:
            self.lbl_grid_target.setText(f"Target: Cell {cid_str} ({sample_str}) | {cand}")
        else:
            self.lbl_grid_target.setText(f"Selected: {len(rows)} cells (Primary: Cell {cid_str})")
        if cand and not self.combo_phenotype.hasFocus():
            self.combo_phenotype.setCurrentText(cand)

    # Interactive Handlers

    def _on_scene_tile_clicked(self, g_idx: int, modifiers: Any) -> None:
        self._gallery._apply_global_selection(g_idx, modifiers)

    def _on_grid_changed(self, text: str) -> None:
        if self._syncing:
            return
        parts = str(text).lower().split("x")
        if len(parts) != 2 or not (parts[0].isdigit() and parts[1].isdigit()):
            return
        r, c = max(1, int(parts[0])), max(1, int(parts[1]))
        self._grid_rows = r
        self._grid_cols = c
        self._page_idx = 0
        if self._gallery.combo_grid.findText(f"{r}x{c}") >= 0:
            self._syncing = True
            try:
                self._gallery.set_grid_dimensions(r, c)
                self._last_parent_grid = (r, c)
            finally:
                self._syncing = False
        self._render_mosaic()
        self.fit_grid()

    def _get_crop_radius_px(self) -> int:
        """Return the configured mosaic patch crop radius in integer pixels."""
        return _resolve_radius_px(
            self.spin_radius, self._scale_factor, self._scale_calibrated
        )

    def set_scale_calibration(self, scale_factor: float, calibrated: bool) -> None:
        """Rescale mosaic patch crop radius spinbox between px and µm units."""
        sf, is_cal = _rescale_radius_spinbox(
            self.spin_radius,
            self._scale_factor,
            self._scale_calibrated,
            scale_factor,
            calibrated,
            base_min_px=20.0,
            base_max_px=100.0,
            base_step_px=5.0,
        )
        self._scale_factor = sf
        self._scale_calibrated = is_cal

    def _on_radius_changed(self, val: float) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            self._gallery.spin_radius.setValue(float(val))
        finally:
            self._syncing = False
        self._render_mosaic()

    def _on_mask_width_changed(self, val: float) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            self._gallery.spin_mask_width.setValue(float(val))
        finally:
            self._syncing = False
        self._render_mosaic()

    def _on_local_contrast_toggled(self, checked: bool) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            self._gallery.chk_local_contrast.setChecked(bool(checked))
        finally:
            self._syncing = False
        self._render_mosaic()

    def _on_channel_toggled(self, ch_name: str, checked: bool) -> None:
        if self._syncing:
            return
        pill = self._gallery._channel_pills.get(ch_name)
        if pill is not None:
            pill.setChecked(bool(checked))
        self.sync_from_gallery(fit_view=False)

    def _on_pick_channel_color(self, ch_name: str) -> None:
        self._gallery._on_pick_channel_color(ch_name)
        self.sync_from_gallery(fit_view=False)

    def _on_top_channels(self) -> None:
        self._gallery._select_top_channels()
        self.sync_from_gallery(fit_view=False)

    def _on_all_channels(self) -> None:
        self._gallery._select_all_channels()
        self.sync_from_gallery(fit_view=False)

    def _on_none_channels(self) -> None:
        self._gallery._select_no_channels()
        self.sync_from_gallery(fit_view=False)

    def _on_prev_page(self) -> None:
        if self._page_idx > 0:
            self._page_idx -= 1
            if (self._grid_rows, self._grid_cols) == (
                self._gallery._grid_rows,
                self._gallery._grid_cols,
            ):
                self._syncing = True
                try:
                    self._gallery._page_idx = self._page_idx
                    self._gallery._render_current_page()
                finally:
                    self._syncing = False
            self._render_mosaic()

    def _on_next_page(self) -> None:
        if self._page_idx + 1 < self._total_pages():
            self._page_idx += 1
            if (self._grid_rows, self._grid_cols) == (
                self._gallery._grid_rows,
                self._gallery._grid_cols,
            ):
                self._syncing = True
                try:
                    self._gallery._page_idx = self._page_idx
                    self._gallery._render_current_page()
                finally:
                    self._syncing = False
            self._render_mosaic()

    def _on_accept_candidate(self) -> None:
        cb = self._gallery._adjudication_callbacks.get("accept_candidate")
        rows = self._gallery.get_selected_cell_rows()
        if cb is not None and rows:
            _invoke_adjudication_callback(cb, rows)
            self._update_adjudication_target_ui()

    def _on_assign_runner_up(self) -> None:
        cb = self._gallery._adjudication_callbacks.get("assign_runner_up")
        rows = self._gallery.get_selected_cell_rows()
        if cb is not None and rows:
            _invoke_adjudication_callback(cb, rows)
            self._update_adjudication_target_ui()

    def _on_mark_unassigned(self) -> None:
        cb = self._gallery._adjudication_callbacks.get("mark_unassigned")
        rows = self._gallery.get_selected_cell_rows()
        if cb is not None and rows:
            _invoke_adjudication_callback(cb, rows)
            self._update_adjudication_target_ui()

    def _on_apply_phenotype(self) -> None:
        cb = self._gallery._adjudication_callbacks.get("apply_phenotype")
        rows = self._gallery.get_selected_cell_rows()
        label = self.combo_phenotype.currentText().strip()
        if cb is not None and rows and label:
            _invoke_adjudication_callback(cb, rows, label)
            self._update_adjudication_target_ui()

    def _on_open_quant_profile(self) -> None:
        cb = self._gallery._adjudication_callbacks.get("open_quant_profile")
        rows = self._gallery.get_selected_cell_rows()
        if cb is not None:
            _invoke_adjudication_callback(cb, rows)

    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        if self._pending_fit:
            self.fit_grid()

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        if self._pending_fit and self.view.viewport().width() > 100 and self.view.viewport().height() > 100:
            self._pending_fit = False
            self.fit_grid()


__all__ = [
    "ChannelRolesDialog",
    "DiskBackedFOVPatchProvider",
    "IRISGridDialog",
    "PriorMarkerMatrixDialog",
    "QuantitativeProfileDialog",
    "SpatialPatchGalleryWidget",
]
