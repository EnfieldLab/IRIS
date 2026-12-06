"""Canvas-native Napari patch-grid projection controller for HITL phenotyping.

- Projects paginated multi-cell mosaics or single-cell channel splits onto the main Napari canvas.
- Syncs raw intensity contrast, colormaps, and contours bidirectionally with ``ViewerLegendWidget``.
- Provides floating review HUD, outlier painting, and right-click cell inspection menus.
"""
from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
from napari.utils.colormaps import Colormap
from qtpy.QtCore import QEvent, QObject, Qt, Signal
from qtpy.QtGui import QCursor
from qtpy.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from iris_common.widgets.theme import (
    BUTTON_CTA,
    BUTTON_DANGER,
    BUTTON_SECONDARY,
    BUTTON_STUDIO,
    COLOR_CARD_BG,
    COLOR_CARD_BORDER,
    COLOR_CTA,
    COLOR_INPUT_BG,
    COLOR_INPUT_BORDER,
    COLOR_STUDIO,
    COLOR_TEXT_HEADER,
    COLOR_WARNING,
    CONFIDENCE_HIGH_COLOR,
    DEFAULT_MARKER_COLORS,
)
from iris_viewer.core.layers import get_layer_base_name, get_layer_sample_name, get_layer_type
from iris_viewer.widgets.phenotyping.ensemble_inspector_widgets import (
    _extract_first_finite,
    _resolve_channel_hex,
    extract_positive_cell_id,
)
from iris_viewer.widgets.phenotyping.patch_gallery_widget import DiskBackedFOVPatchProvider

GRID_MODE_ALL_CLUSTERS = "All Micro-Clusters"
GRID_MODE_SELECTED_CLUSTER = "Selected Cluster"
GRID_MODE_MARKER_SPLIT = "Marker Split"
CANVAS_GRID_MODES: Tuple[str, ...] = (
    GRID_MODE_SELECTED_CLUSTER,
    GRID_MODE_MARKER_SPLIT,
)
_SUPPORTED_GRID_MODES = frozenset(
    (GRID_MODE_ALL_CLUSTERS, GRID_MODE_SELECTED_CLUSTER, GRID_MODE_MARKER_SPLIT)
)
CONTOUR_LINE_STYLES: Tuple[str, ...] = ("Solid", "Dashed", "Dotted", "Hidden")

_DEFAULT_VISIBLE_MARKERS = frozenset(
    {"DAPI", "HOECHST", "HOECHST33342", "CK", "PANCK", "ASMA", "SMA", "CD45"}
)
_PAINTED_FRAME_HEX = CONFIDENCE_HIGH_COLOR
_ACTIVE_FRAME_HEX = "#FFFFFF"
_MULTI_FRAME_HEX = COLOR_WARNING
_INACTIVE_FRAME_HEX = COLOR_CARD_BORDER
_TOP2_TOKEN_RE = re.compile(r"([^()]+?)\s*\(\s*([0-9]+(?:\.[0-9]+)?)\s*(%?)\s*\)")
_CLUSTER_ID_PREFIX_RE = re.compile(r"^(?:Bio|MC)-", re.IGNORECASE)

_HUD_FRAME_QSS = (
    "QFrame#CanvasPatchReviewHUD { "
    "background-color: rgba(20, 22, 29, 234); "
    f"border: 1px solid {COLOR_CARD_BORDER}; "
    "border-radius: 8px; "
    "} "
    "QFrame#CanvasPatchReviewHUD QLabel { "
    f"color: {COLOR_TEXT_HEADER}; font-size: 11px; font-weight: bold; "
    "background-color: transparent; "
    "} "
    "QFrame#CanvasPatchReviewHUD QCheckBox { "
    f"color: {COLOR_TEXT_HEADER}; font-size: 11px; spacing: 4px; "
    "background-color: transparent; "
    "} "
    "QFrame#CanvasPatchReviewHUD QComboBox { "
    f"background-color: {COLOR_INPUT_BG}; color: #FFFFFF; "
    f"border: 1px solid {COLOR_INPUT_BORDER}; border-radius: 4px; "
    "padding: 2px 22px 2px 6px; font-size: 11px; min-height: 22px; "
    "} "
    "QFrame#CanvasPatchReviewHUD QComboBox:editable { "
    f"background-color: {COLOR_INPUT_BG}; color: #FFFFFF; "
    "} "
    "QFrame#CanvasPatchReviewHUD QComboBox QLineEdit { "
    "background-color: transparent; color: #FFFFFF; "
    "border: none; padding: 0px; "
    f"selection-background-color: {COLOR_STUDIO}; selection-color: #FFFFFF; "
    "} "
    "QFrame#CanvasPatchReviewHUD QComboBox::drop-down { "
    "subcontrol-origin: padding; subcontrol-position: top right; "
    f"width: 18px; border-left: 1px solid {COLOR_INPUT_BORDER}; "
    "border-top-right-radius: 4px; border-bottom-right-radius: 4px; "
    f"background-color: {COLOR_INPUT_BG}; "
    "} "
    "QFrame#CanvasPatchReviewHUD QComboBox::down-arrow { "
    "subcontrol-origin: padding; subcontrol-position: center; "
    "width: 0px; height: 0px; "
    "border-left: 4px solid transparent; "
    "border-right: 4px solid transparent; "
    f"border-top: 5px solid {COLOR_TEXT_HEADER}; "
    "} "
    "QFrame#CanvasPatchReviewHUD QComboBox QAbstractItemView { "
    f"background-color: {COLOR_INPUT_BG}; color: #FFFFFF; "
    f"border: 1px solid {COLOR_INPUT_BORDER}; "
    f"selection-background-color: {COLOR_STUDIO}; selection-color: #FFFFFF; "
    "}"
)
_HUD_BTN_PAINT_QSS = (
    f"QPushButton {{ background-color: {COLOR_INPUT_BG}; color: {COLOR_TEXT_HEADER}; "
    f"font-weight: bold; border: 1px solid {COLOR_CARD_BORDER}; "
    "border-radius: 4px; padding: 5px 10px; font-size: 11px; } "
    "QPushButton:hover { background-color: #343A48; color: #FFFFFF; } "
    f"QPushButton:checked {{ background-color: {COLOR_CTA}; color: #FFFFFF; "
    f"border: 1px solid {CONFIDENCE_HIGH_COLOR}; }}"
)
_CTX_MENU_QSS = (
    f"QMenu {{ background-color: {COLOR_CARD_BG}; color: {COLOR_TEXT_HEADER}; "
    f"border: 1px solid {COLOR_INPUT_BORDER}; border-radius: 6px; padding: 4px; font-size: 11px; }} "
    "QMenu::item { padding: 5px 14px; border-radius: 4px; } "
    f"QMenu::item:selected {{ background-color: {COLOR_STUDIO}; color: #FFFFFF; }} "
    f"QMenu::separator {{ height: 1px; background-color: {COLOR_CARD_BORDER}; margin: 4px 8px; }}"
)


def _normalize_contour_style(style: Optional[str], fallback: str = "Solid") -> str:
    """Normalize a contour line style token against ``CONTOUR_LINE_STYLES``."""
    raw = str(style or "").strip().lower()
    for cand in CONTOUR_LINE_STYLES:
        if cand.lower() == raw:
            return cand
    return fallback if fallback in CONTOUR_LINE_STYLES else "Solid"


def _segment_polyline_by_arc_length(
    pts: np.ndarray,
    dash_len: float,
    gap_len: float,
) -> List[np.ndarray]:
    """Subdivide an ``(N, 2)`` polyline into arc-length dash/dot sub-segments."""
    arr = np.asarray(pts, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
        return []

    diffs_raw = np.diff(arr[:, :2], axis=0)
    steps_raw = np.hypot(diffs_raw[:, 0], diffs_raw[:, 1])
    keep_mask = np.concatenate(([True], steps_raw > 1e-6))
    clean = arr[keep_mask, :2]
    if clean.shape[0] < 2:
        return []

    diffs = np.diff(clean, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
    total_len = float(cum[-1])
    if total_len <= 1e-6:
        return []
    if total_len <= dash_len:
        return [clean.astype(np.float32)]

    out: List[np.ndarray] = []
    period = float(dash_len) + float(gap_len)
    n_segs = len(seg_lens)
    pos = 0.0
    while pos < total_len - 1e-4:
        s0 = pos
        s1 = min(total_len, pos + float(dash_len))
        if (s1 - s0) > 1e-4:
            i0 = max(0, min(int(np.searchsorted(cum, s0, side="right")) - 1, n_segs - 1))
            t0 = (s0 - float(cum[i0])) / max(float(seg_lens[i0]), 1e-9)
            p_start = clean[i0] + t0 * diffs[i0]

            i1 = max(0, min(int(np.searchsorted(cum, s1, side="left")) - 1, n_segs - 1))
            t1 = (s1 - float(cum[i1])) / max(float(seg_lens[i1]), 1e-9)
            p_end = clean[i1] + t1 * diffs[i1]

            parts = [p_start[np.newaxis, :]]
            if i1 > i0:
                parts.append(clean[i0 + 1 : i1 + 1])
            parts.append(p_end[np.newaxis, :])
            seg = np.vstack(parts).astype(np.float32)
            if seg.shape[0] > 2 or (
                seg.shape[0] == 2
                and float(np.hypot(seg[1, 0] - seg[0, 0], seg[1, 1] - seg[0, 1])) > 1e-5
            ):
                out.append(seg)
        pos += period
    return out


def style_contour_polylines(
    polylines: Sequence[np.ndarray],
    style: str,
) -> List[np.ndarray]:
    """Format contour ``(N, 2)`` polylines as ``Solid``, ``Dashed``, ``Dotted``, or ``Hidden``."""
    norm = _normalize_contour_style(style, fallback="Solid")
    if norm == "Hidden" or not polylines:
        return []
    if norm == "Solid":
        return [
            np.asarray(p, dtype=np.float32)
            for p in polylines
            if p is not None and getattr(p, "ndim", 0) == 2 and len(p) >= 2
        ]
    dash_len, gap_len = (4.2, 2.6) if norm == "Dashed" else (1.2, 2.0)
    styled: List[np.ndarray] = []
    for poly in polylines:
        if poly is None:
            continue
        styled.extend(_segment_polyline_by_arc_length(poly, dash_len, gap_len))
    return styled


def _is_patch_grid_layer(layer: Any) -> bool:
    """Return True if *layer* was created by ``CanvasPatchGridController``."""
    if layer is None:
        return False
    meta = getattr(layer, "metadata", None)
    if isinstance(meta, dict) and meta.get("patch_grid_layer"):
        return True
    layer_type = get_layer_type(layer)
    if layer_type in ("patch_grid_frame", "patch_grid_contour", "patch_split_channel"):
        return True
    name = str(getattr(layer, "name", "") or "")
    return name.startswith("Patch Grid - ")


def _clean_str(val: Any) -> str:
    """Return stripped string or empty string when *val* is None, NaN, or missing."""
    if val is None:
        return ""
    try:
        if pd.isna(val):
            return ""
    except Exception:
        pass
    s = str(val).strip()
    return "" if s.lower() == "nan" else s


def _extract_sample_from_row(row: Mapping[str, Any], fallback: Optional[str] = None) -> str:
    """Extract sample identifier across common tabular column conventions."""
    for col in ("file", "sample_id", "Image", "image", "Sample", "sample"):
        val = _clean_str(row.get(col))
        if val:
            return val
    fb = _clean_str(fallback)
    if fb:
        return fb
    return "Sample_1"


def _color_spec_to_hex(spec: Any, fallback_hex: str = "#FFFFFF") -> str:
    """Convert a Napari Colormap, hex string, named color, or RGB tuple to ``#RRGGBB``."""
    if isinstance(spec, Colormap):
        try:
            colors = getattr(spec, "colors", None)
            if colors is not None and len(colors) > 0:
                rgb = np.clip(np.asarray(colors[-1][:3], dtype=float), 0.0, 1.0)
                return mcolors.to_hex(rgb)
        except Exception:
            pass
    if isinstance(spec, str):
        cleaned = spec.strip()
        if cleaned.lower().startswith("bop "):
            base = cleaned.split(" ", 1)[1].strip()
            if mcolors.is_color_like(base):
                return mcolors.to_hex(base)
        if mcolors.is_color_like(cleaned):
            return mcolors.to_hex(cleaned)
    if isinstance(spec, (tuple, list, np.ndarray)) and len(spec) >= 3:
        vals = [float(spec[0]), float(spec[1]), float(spec[2])]
        if max(vals) > 1.0:
            vals = [v / 255.0 for v in vals]
        clipped = tuple(float(np.clip(v, 0.0, 1.0)) for v in vals)
        return mcolors.to_hex(clipped)
    return fallback_hex


def _to_napari_colormap(color_val: Any, name: str) -> Any:
    """Convert hex color / color name / Colormap to a Napari-compatible colormap."""
    if isinstance(color_val, Colormap):
        return color_val
    if isinstance(color_val, str):
        cleaned = color_val.strip()
        if cleaned.lower() in (
            "gray",
            "grey",
            "red",
            "green",
            "blue",
            "cyan",
            "magenta",
            "yellow",
            "bop orange",
            "bop purple",
            "bop blue",
        ):
            return "gray" if cleaned.lower() == "grey" else cleaned.lower()
        if cleaned.startswith("#") or mcolors.is_color_like(cleaned):
            try:
                rgb = list(mcolors.to_rgb(cleaned))
                colors = np.array([[0.0, 0.0, 0.0, 0.0], rgb + [1.0]], dtype=np.float32)
                return Colormap(colors, name=f"custom_{name}")
            except Exception:
                pass
    return color_val


def _normalize_hex_str(color_val: Any, fallback: str) -> str:
    """Normalize any valid color specification into standard hex string."""
    if color_val is None:
        return fallback
    return _color_spec_to_hex(color_val, fallback)


def _normalize_clim_pair(val: Any) -> Optional[Tuple[float, float]]:
    """Coerce a 2-element contrast_limits sequence into ``(lo, hi)`` when valid."""
    if val is None:
        return None
    try:
        if len(val) >= 2:
            lo, hi = float(val[0]), float(val[1])
            if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
                return (lo, hi)
    except Exception:
        pass
    return None


def _disconnect_event(event_emitter: Any, cb: Any) -> None:
    """Disconnect a Napari or Qt callback defensively."""
    if event_emitter is None or cb is None:
        return
    if hasattr(event_emitter, "disconnect"):
        try:
            event_emitter.disconnect(cb)
        except Exception:
            pass


def _has_multi_select_modifier(event: Any) -> bool:
    """Return True if Shift, Control, or Meta modifier is active on a mouse event."""
    mods = getattr(event, "modifiers", None) or ()
    for mod in mods:
        m_str = str(getattr(mod, "name", mod)).strip().lower()
        if m_str in ("shift", "control", "ctrl", "meta", "super"):
            return True
    try:
        qmods = QApplication.keyboardModifiers()
        if qmods & (Qt.ShiftModifier | Qt.ControlModifier | Qt.MetaModifier):
            return True
    except Exception:
        pass
    return False


class CanvasPatchReviewHUD(QFrame):
    """Floating top-centered review and navigation HUD parented onto the Napari canvas."""

    actionRequested = Signal(str, dict)

    def __init__(
        self,
        canvas_native: Optional[QWidget] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        eff_parent: Optional[QWidget] = (
            canvas_native
            if isinstance(canvas_native, QWidget)
            else (parent if isinstance(parent, QWidget) else None)
        )
        super().__init__(eff_parent)
        self._canvas_native: Optional[QWidget] = (
            canvas_native if isinstance(canvas_native, QWidget) else None
        )
        self._syncing_ui: bool = False
        self._review_mode: bool = True
        self._repositioning: bool = False

        self.setObjectName("CanvasPatchReviewHUD")
        self.setFrameShape(QFrame.StyledPanel)
        self.setStyleSheet(_HUD_FRAME_QSS)
        self._build_ui()

        if self._canvas_native is not None:
            self._canvas_native.installEventFilter(self)
        self.hide()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 5, 8, 5)
        root.setSpacing(4)

        # Row 1: target readout + navigation + channel focus + exit
        row1 = QHBoxLayout()
        row1.setContentsMargins(0, 0, 0, 0)
        row1.setSpacing(4)

        self.lbl_hud_target = QLabel("Grid Active")
        self.lbl_hud_target.setMinimumWidth(140)
        self.lbl_hud_target.setMaximumWidth(360)
        row1.addWidget(self.lbl_hud_target, 1)

        self.btn_hud_prev = QPushButton("< Prev")
        self.btn_hud_prev.setStyleSheet(BUTTON_SECONDARY)
        self.btn_hud_prev.setMinimumHeight(24)
        self.btn_hud_prev.clicked.connect(lambda: self.actionRequested.emit("prev", {}))
        row1.addWidget(self.btn_hud_prev)

        self.btn_hud_next = QPushButton("Next >")
        self.btn_hud_next.setStyleSheet(BUTTON_SECONDARY)
        self.btn_hud_next.setMinimumHeight(24)
        self.btn_hud_next.clicked.connect(lambda: self.actionRequested.emit("next", {}))
        row1.addWidget(self.btn_hud_next)

        self.btn_hud_fit = QPushButton("Fit")
        self.btn_hud_fit.setStyleSheet(BUTTON_SECONDARY)
        self.btn_hud_fit.setMinimumHeight(24)
        self.btn_hud_fit.setToolTip("Fit canvas camera to current patch grid")
        self.btn_hud_fit.clicked.connect(lambda: self.actionRequested.emit("fit", {}))
        row1.addWidget(self.btn_hud_fit)

        self.chk_hud_auto_channels = QCheckBox("Auto-Channels")
        self.chk_hud_auto_channels.setToolTip(
            "Automatically focus defining marker channels when inspecting a cluster"
        )
        self.chk_hud_auto_channels.toggled.connect(self._on_auto_channels_toggled)
        row1.addWidget(self.chk_hud_auto_channels)

        self.btn_hud_focus_channels = QPushButton("Focus")
        self.btn_hud_focus_channels.setStyleSheet(BUTTON_STUDIO)
        self.btn_hud_focus_channels.setMinimumHeight(24)
        self.btn_hud_focus_channels.setToolTip("Show nuclear + cluster-defining channels")
        self.btn_hud_focus_channels.clicked.connect(
            lambda: self.actionRequested.emit("focus_channels", {})
        )
        row1.addWidget(self.btn_hud_focus_channels)

        self.btn_hud_exit = QPushButton("Exit Grid")
        self.btn_hud_exit.setStyleSheet(BUTTON_DANGER)
        self.btn_hud_exit.setMinimumHeight(24)
        self.btn_hud_exit.clicked.connect(lambda: self.actionRequested.emit("exit", {}))
        row1.addWidget(self.btn_hud_exit)
        root.addLayout(row1)

        # Row 2: review adjudication + Paint Tile + Retrain
        self.review_controls_widget = QWidget(self)
        row2 = QHBoxLayout(self.review_controls_widget)
        row2.setContentsMargins(0, 0, 0, 0)
        row2.setSpacing(4)

        self.btn_hud_accept = QPushButton("Accept")
        self.btn_hud_accept.setStyleSheet(BUTTON_CTA)
        self.btn_hud_accept.setMinimumHeight(24)
        self.btn_hud_accept.clicked.connect(
            lambda: self.actionRequested.emit("accept_cluster", {})
        )
        row2.addWidget(self.btn_hud_accept)

        self.btn_hud_runner_up = QPushButton("Runner-Up")
        self.btn_hud_runner_up.setStyleSheet(BUTTON_STUDIO)
        self.btn_hud_runner_up.setMinimumHeight(24)
        self.btn_hud_runner_up.clicked.connect(
            lambda: self.actionRequested.emit("runner_up_cluster", {})
        )
        row2.addWidget(self.btn_hud_runner_up)

        self.btn_hud_unassigned = QPushButton("Unassigned")
        self.btn_hud_unassigned.setStyleSheet(BUTTON_DANGER)
        self.btn_hud_unassigned.setMinimumHeight(24)
        self.btn_hud_unassigned.clicked.connect(
            lambda: self.actionRequested.emit("unassigned_cluster", {})
        )
        row2.addWidget(self.btn_hud_unassigned)

        self.combo_hud_phenotype = QComboBox()
        self.combo_hud_phenotype.setEditable(True)
        self.combo_hud_phenotype.setInsertPolicy(QComboBox.NoInsert)
        self.combo_hud_phenotype.setMinimumWidth(120)
        row2.addWidget(self.combo_hud_phenotype, 1)

        self.btn_hud_assign = QPushButton("Assign")
        self.btn_hud_assign.setStyleSheet(BUTTON_STUDIO)
        self.btn_hud_assign.setMinimumHeight(24)
        self.btn_hud_assign.clicked.connect(self._on_assign_clicked)
        row2.addWidget(self.btn_hud_assign)

        self.btn_hud_paint = QPushButton("Paint Tile")
        self.btn_hud_paint.setCheckable(True)
        self.btn_hud_paint.setStyleSheet(_HUD_BTN_PAINT_QSS)
        self.btn_hud_paint.setMinimumHeight(24)
        self.btn_hud_paint.setToolTip(
            "Click individual outlier tiles on canvas to paint them with the selected phenotype"
        )
        row2.addWidget(self.btn_hud_paint)

        self.btn_hud_retrain = QPushButton("Retrain (0)")
        self.btn_hud_retrain.setStyleSheet(BUTTON_SECONDARY)
        self.btn_hud_retrain.setMinimumHeight(24)
        self.btn_hud_retrain.clicked.connect(lambda: self.actionRequested.emit("retrain", {}))
        row2.addWidget(self.btn_hud_retrain)

        root.addWidget(self.review_controls_widget)

    def _on_auto_channels_toggled(self, checked: bool) -> None:
        if not self._syncing_ui:
            self.actionRequested.emit("auto_channels_toggled", {"checked": bool(checked)})

    def _on_assign_clicked(self) -> None:
        label = self.combo_hud_phenotype.currentText().strip()
        if label:
            self.actionRequested.emit("custom_cluster", {"label": label})

    def attach_to_canvas(self, canvas_native: Optional[QWidget]) -> None:
        """Attach or reparent the HUD onto *canvas_native* with resize tracking."""
        new_native = canvas_native if isinstance(canvas_native, QWidget) else None
        if new_native is self._canvas_native:
            if new_native is not None and not self.isHidden():
                self.reposition()
            return
        if self._canvas_native is not None:
            try:
                self._canvas_native.removeEventFilter(self)
            except Exception:
                pass
        was_shown = not self.isHidden()
        self._canvas_native = new_native
        if new_native is not None:
            self.setParent(new_native)
            new_native.installEventFilter(self)
            if was_shown:
                self.show()
                self.reposition()
        else:
            self.setParent(None)
            self.hide()

    def eventFilter(self, watched: Any, event: Any) -> bool:
        """Keep the HUD anchored over the Napari canvas across resize and show events.

        Args:
            watched: Monitored Qt object.
            event: Dispatched Qt event.

        Returns:
            Result of ``QFrame.eventFilter(watched, event)``.
        """
        if (
            watched is self._canvas_native
            and event is not None
            and event.type() in (QEvent.Resize, QEvent.Show)
        ):
            self.reposition()
        return super().eventFilter(watched, event)

    def reposition(self) -> None:
        """Center the HUD cleanly near the top edge of its parent canvas widget."""
        if getattr(self, "_repositioning", False):
            return
        self._repositioning = True
        try:
            if self._canvas_native is None:
                hint = self.sizeHint()
                self.resize(max(hint.width(), 360), max(hint.height(), 32))
                return
            try:
                cw = max(1, int(self._canvas_native.width()))
                ch = max(1, int(self._canvas_native.height()))
            except RuntimeError:
                return
            hint = self.sizeHint()
            w = min(max(hint.width(), 360), max(260, cw - 16))
            h = min(max(hint.height(), 32), max(32, ch - 16))
            x = max(8, (cw - w) // 2)
            y = 8
            self.setGeometry(x, y, w, h)
            self.raise_()
        finally:
            self._repositioning = False

    def set_review_mode(self, review_mode: bool) -> None:
        """Show or hide Stage 4 adjudication controls in the second HUD row."""
        self._review_mode = bool(review_mode)
        self.review_controls_widget.setVisible(self._review_mode)
        self.reposition()

    @staticmethod
    def _clean_hud_text(raw: str) -> str:
        s = str(raw or "").strip()
        s = re.sub(r"\b(?:Bio|MC)-(\d+)\b", r"\1", s, flags=re.IGNORECASE)
        s = re.sub(r"\bC\d{3,}\b\s*\|\s*", "", s)
        return re.sub(r"\s{2,}", " ", s).strip()

    @staticmethod
    def _short_label(label: str, max_len: int = 18) -> str:
        txt = str(label or "").strip()
        if len(txt) <= max_len:
            return txt
        return txt[:max_len].strip()

    def update_state(self, state: Mapping[str, Any]) -> None:
        """Sync HUD labels, button captions, phenotypes, and toggles from *state*."""
        self._syncing_ui = True
        try:
            disp = self._clean_hud_text(
                str(
                    state.get("display_name")
                    or state.get("top2_summary")
                    or state.get("target_summary")
                    or ""
                )
            )
            nav = self._clean_hud_text(
                str(state.get("canvas_nav_text") or state.get("page_info") or "")
            )
            full_target = f"{disp} [{nav}]" if (disp and nav) else (disp or nav or "Grid Active")
            short_target = full_target[:68].strip() if len(full_target) > 68 else full_target
            self.lbl_hud_target.setText(short_target)
            self.lbl_hud_target.setToolTip(full_target)

            cand = str(state.get("candidate_label") or "").strip()
            rup = str(state.get("runner_up_label") or "").strip()
            if cand:
                self.btn_hud_accept.setText(f"Accept: {self._short_label(cand)}")
                self.btn_hud_accept.setToolTip(f"Accept candidate phenotype: {cand}")
            else:
                self.btn_hud_accept.setText("Accept")
                self.btn_hud_accept.setToolTip("Accept candidate phenotype")

            if rup and rup != cand and rup != "Mixed Runner-Up":
                self.btn_hud_runner_up.setText(f"Runner-Up: {self._short_label(rup, 14)}")
                self.btn_hud_runner_up.setToolTip(f"Assign runner-up phenotype: {rup}")
            else:
                self.btn_hud_runner_up.setText("Runner-Up")
                self.btn_hud_runner_up.setToolTip("Assign runner-up phenotype")

            n_ver = int(state.get("n_verified", 0) or 0)
            self.btn_hud_retrain.setText(f"Retrain ({n_ver})")

            if "auto_focus_channels" in state:
                self.chk_hud_auto_channels.blockSignals(True)
                self.chk_hud_auto_channels.setChecked(bool(state["auto_focus_channels"]))
                self.chk_hud_auto_channels.blockSignals(False)

            if "paint_mode" in state:
                self.btn_hud_paint.blockSignals(True)
                self.btn_hud_paint.setChecked(bool(state["paint_mode"]))
                self.btn_hud_paint.blockSignals(False)

            if "phenotypes" in state and state["phenotypes"] is not None:
                opts = [str(x).strip() for x in state["phenotypes"] if str(x).strip()]
                cur_txt = self.combo_hud_phenotype.currentText().strip()
                self.combo_hud_phenotype.blockSignals(True)
                self.combo_hud_phenotype.clear()
                self.combo_hud_phenotype.addItems(opts)
                target_txt = str(state.get("paint_phenotype") or cur_txt or cand or "").strip()
                if target_txt:
                    self.combo_hud_phenotype.setCurrentText(target_txt)
                self.combo_hud_phenotype.blockSignals(False)
        finally:
            self._syncing_ui = False
        self.reposition()


class CanvasPatchGridController(QObject):
    """Projects HITL cell patch mosaics directly onto the main IRIS Napari canvas."""

    tileSelected = Signal(dict)
    gridStateChanged = Signal(bool, str)

    def __init__(
        self,
        ctx: Any = None,
        provider: Optional[DiskBackedFOVPatchProvider] = None,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.provider: Optional[DiskBackedFOVPatchProvider] = provider

        # Configurable layout & independent contour properties
        self.radius: int = 45
        self.grid_rows: int = 4
        self.grid_cols: int = 4
        self.col_gap: int = 14
        self.row_gap: int = 32
        self.top_header_pad: int = 20
        self.max_tiles_per_page: int = 16
        self.target_contour_width: float = 2.0
        self.neighbor_contour_width: float = 1.2
        self.target_color: str = "#00E5FF"
        self.neighbor_color: str = "#CFD8DC"
        self.nuclear_contour_style: str = "Solid"
        self.cyto_contour_style: str = "Dashed"
        self.show_target_contours: bool = True
        self.show_neighbor_contours: bool = True
        self.page_idx: int = 0

        # HUD & interactive paint/review state
        self.show_hud: bool = True
        self.hud_review_mode: bool = True
        self.paint_mode_enabled: bool = False
        self.paint_phenotype: str = ""
        self._available_phenotypes: List[str] = []
        self._painted_tiles: Dict[int, str] = {}

        # Optional host callbacks
        self.on_channel_params_changed: Optional[Callable[[str, Dict[str, Any]], None]] = None
        self.on_multi_tiles_selected: Optional[
            Callable[[List[int], List[Dict[str, Any]]], None]
        ] = None
        self.on_canvas_review_action: Optional[Callable[[str, Dict[str, Any]], None]] = None

        # Active grid state
        self._is_active: bool = False
        self._active_mode: str = ""
        self._active_title: str = ""
        self._active_tile_idx: Optional[int] = None
        self._selected_tile_indices: List[int] = []
        self._tiles: List[Dict[str, Any]] = []
        self._canvas_shape: Tuple[int, int] = (0, 0)
        self._last_layout_signature: Optional[Tuple[int, int, int, int]] = None
        self._raw_target_cyto_paths: List[np.ndarray] = []
        self._raw_target_nuclear_paths: List[np.ndarray] = []
        self._raw_neighbor_cyto_paths: List[np.ndarray] = []
        self._raw_neighbor_nuclear_paths: List[np.ndarray] = []
        self._raw_target_cyto_is_single: List[bool] = []
        self._raw_neighbor_cyto_is_single: List[bool] = []

        # Active grid layers & callbacks
        self._patch_layers: List[Any] = []
        self._channel_layers: Dict[str, Any] = {}
        self._split_layers: Dict[str, Any] = {}
        self._neighbor_contour_layer: Optional[Any] = None
        self._target_contour_layer: Optional[Any] = None
        self._tile_frame_layer: Optional[Any] = None
        self._mouse_cb: Optional[Any] = None
        self._legend_color_cb: Optional[Any] = None
        self._legend_layer_selected_cb: Optional[Any] = None
        self._channel_sync_conns: List[Tuple[Any, Any]] = []
        self._syncing_channel_params: bool = False

        # Two-way channel parameter state
        self._channel_params: Dict[str, Dict[str, Any]] = {}
        self._initial_channel_params: Dict[str, Dict[str, Any]] = {}

        # Pre-grid snapshot for non-destructive exit_grid()
        self._restoring_snapshot: bool = False
        self._orig_grid_enabled: bool = False
        self._orig_camera_center: Optional[Tuple[float, ...]] = None
        self._orig_camera_zoom: Optional[float] = None
        self._orig_layer_visibility: List[Tuple[Any, bool]] = []
        self._orig_channel_meta: Dict[str, Dict[str, Any]] = {}
        self._slide_channel_layers: Dict[str, List[Any]] = {}
        self._orig_legend_snapshot: Dict[str, Dict[str, Any]] = {}
        self._orig_added_legend_entries: Optional[set] = None
        self._orig_vis_guards: List[Tuple[Any, Any]] = []

        self.hud: Optional[CanvasPatchReviewHUD] = self._init_hud()

    @property
    def tile_gap(self) -> int:
        """Compatibility alias returning ``col_gap``."""
        return int(self.col_gap)

    @tile_gap.setter
    def tile_gap(self, value: int) -> None:
        self.col_gap = max(2, int(value))

    def set_grid_dimensions(self, rows: int, cols: int) -> Tuple[int, int]:
        """Clamp grid rows (1..10) and columns (1..12) and update ``max_tiles_per_page``."""
        self.grid_rows = max(1, min(10, int(rows)))
        self.grid_cols = max(1, min(12, int(cols)))
        self.max_tiles_per_page = int(self.grid_rows * self.grid_cols)
        return (self.grid_rows, self.grid_cols)

    @property
    def contour_width(self) -> float:
        """Compatibility alias returning ``target_contour_width``."""
        return float(self.target_contour_width)

    @contour_width.setter
    def contour_width(self, value: float) -> None:
        self.target_contour_width = max(0.0, float(value))

    @property
    def show_neighbors(self) -> bool:
        """Compatibility alias returning ``show_neighbor_contours``."""
        return bool(self.show_neighbor_contours)

    @show_neighbors.setter
    def show_neighbors(self, value: bool) -> None:
        self.show_neighbor_contours = bool(value)

    @property
    def is_active(self) -> bool:
        """Return True while a patch grid is currently projected on the canvas."""
        return self._is_active

    @property
    def active_mode(self) -> str:
        """Return the active grid mode string or empty string when inactive."""
        return self._active_mode

    @property
    def active_title(self) -> str:
        """Return the active projection title."""
        return self._active_title

    @property
    def active_tile_index(self) -> Optional[int]:
        """Return the currently highlighted primary tile index."""
        return self._active_tile_idx

    @property
    def selected_tile_indices(self) -> List[int]:
        """Return ordered list of selected tile indices (primary + multi-selected)."""
        return list(self._selected_tile_indices)

    @property
    def tiles(self) -> List[Dict[str, Any]]:
        """Return shallow copy of current projected tile metadata dictionaries."""
        return [dict(t) for t in self._tiles]

    def set_ctx(self, ctx: Any) -> None:
        """Update the application context reference and reattach the canvas HUD if needed."""
        self.ctx = ctx
        viewer = getattr(ctx, "viewer", None) if ctx is not None else None
        native = self._resolve_canvas_native(viewer)
        if self.hud is not None:
            try:
                self.hud.attach_to_canvas(native)
            except RuntimeError:
                self.hud = self._init_hud()

    def set_provider(self, provider: Optional[DiskBackedFOVPatchProvider]) -> None:
        """Update the FOV patch provider."""
        self.provider = provider

    def _ensure_provider(self) -> DiskBackedFOVPatchProvider:
        if self.provider is None:
            host_panel = getattr(self.ctx, "phenotyper_panel", None) if self.ctx is not None else None
            self.provider = DiskBackedFOVPatchProvider(host_panel=host_panel)
        return self.provider

    # HUD & Review Actions

    @staticmethod
    def _resolve_canvas_native(viewer: Any) -> Optional[QWidget]:
        if viewer is None:
            return None
        try:
            qt_viewer = getattr(getattr(viewer, "window", None), "_qt_viewer", None)
            canvas = getattr(qt_viewer, "canvas", None)
            native = getattr(canvas, "native", None)
            if isinstance(native, QWidget):
                return native
        except Exception:
            pass
        return None

    def _init_hud(self) -> Optional[CanvasPatchReviewHUD]:
        viewer = getattr(self.ctx, "viewer", None) if self.ctx is not None else None
        native = self._resolve_canvas_native(viewer)
        try:
            hud = CanvasPatchReviewHUD(canvas_native=native)
        except Exception:
            return None
        self._wire_hud_signals(hud)
        return hud

    def _wire_hud_signals(self, hud: CanvasPatchReviewHUD) -> None:
        hud.actionRequested.connect(self._on_hud_action_requested)
        hud.btn_hud_paint.toggled.connect(self._on_hud_paint_toggled)
        hud.combo_hud_phenotype.currentTextChanged.connect(self._on_hud_phenotype_changed)
        hud.destroyed.connect(self._on_hud_destroyed)

    def _on_hud_destroyed(self, *_args: Any) -> None:
        self.hud = None

    def _ensure_hud(self, viewer: Any = None) -> Optional[CanvasPatchReviewHUD]:
        eff_viewer = viewer or (getattr(self.ctx, "viewer", None) if self.ctx is not None else None)
        native = self._resolve_canvas_native(eff_viewer)
        if self.hud is not None:
            try:
                _ = self.hud.isVisible()
                self.hud.attach_to_canvas(native)
                return self.hud
            except RuntimeError:
                self.hud = None
        try:
            hud = CanvasPatchReviewHUD(canvas_native=native)
        except Exception:
            return None
        self._wire_hud_signals(hud)
        self.hud = hud
        return hud

    def _on_hud_paint_toggled(self, checked: bool) -> None:
        self.paint_mode_enabled = bool(checked)
        if self.hud is not None:
            try:
                txt = self.hud.combo_hud_phenotype.currentText().strip()
                if txt:
                    self.paint_phenotype = txt
            except RuntimeError:
                pass

    def _on_hud_phenotype_changed(self, text: str) -> None:
        cleaned = str(text or "").strip()
        if cleaned:
            self.paint_phenotype = cleaned

    def _on_hud_action_requested(self, action: str, payload: Dict[str, Any]) -> None:
        act = str(action or "").strip()
        if act == "fit":
            self.fit_to_grid()
        elif act == "exit" and self.on_canvas_review_action is None:
            self.exit_grid()
            return
        self._emit_review_action(act, payload)

    def _emit_review_action(self, action: str, payload: Mapping[str, Any]) -> None:
        if self.on_canvas_review_action is not None:
            try:
                self.on_canvas_review_action(str(action), dict(payload))
            except Exception:
                pass

    def update_hud_state(self, state: Mapping[str, Any]) -> None:
        """Update floating HUD and controller review state from Studio snapshot."""
        if not isinstance(state, Mapping):
            return
        if "phenotypes" in state and state["phenotypes"] is not None:
            self._available_phenotypes = list(
                dict.fromkeys(
                    str(p).strip() for p in state["phenotypes"] if str(p).strip()
                )
            )
        if "paint_mode" in state:
            self.paint_mode_enabled = bool(state["paint_mode"])
        if "paint_phenotype" in state and str(state["paint_phenotype"]).strip():
            self.paint_phenotype = str(state["paint_phenotype"]).strip()
        elif not self.paint_phenotype and str(state.get("candidate_label") or "").strip():
            self.paint_phenotype = str(state["candidate_label"]).strip()
        if "hud_review_mode" in state:
            self.hud_review_mode = bool(state["hud_review_mode"])
        elif "review_mode" in state:
            self.hud_review_mode = bool(state["review_mode"])

        hud = self._ensure_hud()
        if hud is not None:
            try:
                hud.set_review_mode(self.hud_review_mode)
                hud.update_state(state)
                if self._is_active and self.show_hud:
                    hud.show()
                    hud.reposition()
            except RuntimeError:
                self.hud = None

    # Tile Headers & Formatting

    @staticmethod
    def _parse_top2_badge(row: Mapping[str, Any]) -> str:
        """Extract or format ``Top1 (xx%) / Top2 (yy%)`` without cell IDs."""
        explicit = _clean_str(row.get("_studio_top2_badge"))
        if explicit:
            return explicit

        raw_top2 = _clean_str(row.get("top2_candidates"))
        if raw_top2:
            pairs: List[Tuple[str, float]] = []
            for m in _TOP2_TOKEN_RE.finditer(raw_top2):
                lbl = m.group(1).strip()
                for prefix in ("vs ", "/ ", ", "):
                    if lbl.lower().startswith(prefix):
                        lbl = lbl[len(prefix) :].strip()
                lbl = lbl.lstrip("/,").strip()
                if not lbl:
                    continue
                val = float(m.group(2))
                pct = val if (m.group(3) == "%" or val > 1.0) else val * 100.0
                pairs.append((lbl, pct))
                if len(pairs) >= 2:
                    break
            if len(pairs) >= 2 and pairs[1][1] >= 5.0:
                return f"{pairs[0][0]} ({pairs[0][1]:.0f}%) / {pairs[1][0]} ({pairs[1][1]:.0f}%)"
            if pairs:
                return f"{pairs[0][0]} ({pairs[0][1]:.0f}%)"

        cand = (
            _clean_str(row.get("candidate_label"))
            or _clean_str(row.get("ensemble_label"))
            or _clean_str(row.get("hc_label"))
            or _clean_str(row.get("GROUP"))
            or "Unknown"
        )
        conf_val = _extract_first_finite(
            row, ("ensemble_confidence", "sim_best_score", "confidence")
        )
        conf_pct = (
            (conf_val * 100.0 if 0.0 <= conf_val <= 1.0 else conf_val)
            if conf_val is not None
            else 0.0
        )
        return f"{cand} ({conf_pct:.0f}%)"

    @staticmethod
    def _strip_cluster_id_prefix(cluster_id: str) -> str:
        cid = str(cluster_id or "").strip()
        return _CLUSTER_ID_PREFIX_RE.sub("", cid).strip()

    @classmethod
    def _format_tile_header(
        cls,
        row: Mapping[str, Any],
        norm_mode: str = GRID_MODE_SELECTED_CLUSTER,
    ) -> str:
        """Format clean tile header without exposing ``Cxxxx``, ``Bio-``, or ``MC-`` IDs."""
        badge = cls._strip_cluster_id_prefix(cls._parse_top2_badge(row))
        badge = re.sub(r"\b(?:Bio|MC)-(\d+)\b", r"\1", badge, flags=re.IGNORECASE)
        if norm_mode == GRID_MODE_ALL_CLUSTERS:
            cluster_id = cls._strip_cluster_id_prefix(_clean_str(row.get("_studio_cluster_id")))
            n_cells = row.get("_studio_cluster_n_cells")
            if n_cells is None or (isinstance(n_cells, float) and np.isnan(n_cells)):
                n_cells = row.get("n_cells", row.get("n_pending"))
            if cluster_id and n_cells is not None:
                try:
                    if np.isfinite(float(n_cells)):
                        return f"{cluster_id}: {badge} [n={int(n_cells)}]"
                except (TypeError, ValueError):
                    pass
            if cluster_id:
                return f"{cluster_id}: {badge}"
        return badge

    # Live Contour Styling

    def _build_styled_contour_paths(self) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Build styled target and neighbor path lists from raw compartment polylines."""
        nuc_style = _normalize_contour_style(self.nuclear_contour_style, fallback="Solid")
        cyto_style = _normalize_contour_style(self.cyto_contour_style, fallback="Dashed")
        single_style = cyto_style if cyto_style != "Hidden" else nuc_style

        t_dual_cyto = [
            p
            for p, is_s in zip(self._raw_target_cyto_paths, self._raw_target_cyto_is_single)
            if not is_s
        ]
        t_single = [
            p
            for p, is_s in zip(self._raw_target_cyto_paths, self._raw_target_cyto_is_single)
            if is_s
        ]
        n_dual_cyto = [
            p
            for p, is_s in zip(self._raw_neighbor_cyto_paths, self._raw_neighbor_cyto_is_single)
            if not is_s
        ]
        n_single = [
            p
            for p, is_s in zip(self._raw_neighbor_cyto_paths, self._raw_neighbor_cyto_is_single)
            if is_s
        ]

        target_paths = (
            style_contour_polylines(self._raw_target_nuclear_paths, nuc_style)
            + style_contour_polylines(t_dual_cyto, cyto_style)
            + style_contour_polylines(t_single, single_style)
        )
        neighbor_paths = (
            style_contour_polylines(self._raw_neighbor_nuclear_paths, nuc_style)
            + style_contour_polylines(n_dual_cyto, cyto_style)
            + style_contour_polylines(n_single, single_style)
        )
        return target_paths, neighbor_paths

    def set_contour_style(
        self,
        width: Optional[float] = None,
        *,
        target_width: Optional[float] = None,
        neighbor_width: Optional[float] = None,
        target_color: Optional[str] = None,
        neighbor_color: Optional[str] = None,
        show_target: Optional[bool] = None,
        show_neighbor: Optional[bool] = None,
        show_neighbors: Optional[bool] = None,
        nuclear_style: Optional[str] = None,
        cyto_style: Optional[str] = None,
    ) -> None:
        """Update contour visibility, widths, colors, and nuclear/cytoplasm line styles."""
        if target_width is not None:
            self.target_contour_width = max(0.0, float(target_width))
        elif width is not None:
            self.target_contour_width = max(0.0, float(width))
        if neighbor_width is not None:
            self.neighbor_contour_width = max(0.0, float(neighbor_width))
        if target_color is not None:
            self.target_color = _normalize_hex_str(target_color, self.target_color)
        if neighbor_color is not None:
            self.neighbor_color = _normalize_hex_str(neighbor_color, self.neighbor_color)
        if show_target is not None:
            self.show_target_contours = bool(show_target)
        if show_neighbor is not None:
            self.show_neighbor_contours = bool(show_neighbor)
        elif show_neighbors is not None:
            self.show_neighbor_contours = bool(show_neighbors)

        styles_changed = False
        if nuclear_style is not None:
            norm_nuc = _normalize_contour_style(nuclear_style, fallback="Solid")
            if norm_nuc != self.nuclear_contour_style:
                self.nuclear_contour_style = norm_nuc
                styles_changed = True
        if cyto_style is not None:
            norm_cyto = _normalize_contour_style(cyto_style, fallback="Dashed")
            if norm_cyto != self.cyto_contour_style:
                self.cyto_contour_style = norm_cyto
                styles_changed = True

        viewer = getattr(self.ctx, "viewer", None) if self.ctx is not None else None
        layers_set = set(getattr(viewer, "layers", [])) if viewer is not None else set()

        tgt_w = float(self.target_contour_width)
        nb_w = float(self.neighbor_contour_width)
        both_hidden = (
            self.nuclear_contour_style == "Hidden" and self.cyto_contour_style == "Hidden"
        )
        tgt_vis = bool(self.show_target_contours) and tgt_w > 0.0 and not both_hidden
        nb_vis = bool(self.show_neighbor_contours) and nb_w > 0.0 and not both_hidden

        tgt_lyr = self._target_contour_layer
        nb_lyr = self._neighbor_contour_layer
        if styles_changed:
            target_paths, neighbor_paths = self._build_styled_contour_paths()
            if tgt_lyr is not None and (not layers_set or tgt_lyr in layers_set):
                try:
                    self._update_path_shapes_in_place(
                        tgt_lyr,
                        target_paths,
                        self.target_color,
                        tgt_w,
                        tgt_vis,
                    )
                except Exception:
                    pass
            if nb_lyr is not None and (not layers_set or nb_lyr in layers_set):
                try:
                    self._update_path_shapes_in_place(
                        nb_lyr,
                        neighbor_paths,
                        self.neighbor_color,
                        nb_w,
                        nb_vis,
                    )
                except Exception:
                    pass
            return

        if tgt_lyr is not None and (not layers_set or tgt_lyr in layers_set):
            try:
                tgt_lyr.visible = tgt_vis
                if tgt_vis:
                    tgt_lyr.edge_width = tgt_w
                    tgt_lyr.edge_color = self.target_color
            except Exception:
                pass

        if nb_lyr is not None and (not layers_set or nb_lyr in layers_set):
            try:
                nb_lyr.visible = nb_vis
                if nb_vis:
                    nb_lyr.edge_width = nb_w
                    nb_lyr.edge_color = self.neighbor_color
            except Exception:
                pass

    # Camera Fit

    def fit_to_grid(self) -> bool:
        """Center and zoom the Napari camera onto the projected patch mosaic."""
        viewer = getattr(self.ctx, "viewer", None) if self.ctx is not None else None
        if viewer is None:
            return False
        cam = getattr(viewer, "camera", None)
        if cam is None:
            return False
        canvas_h, canvas_w = self._canvas_shape
        if canvas_h <= 0 or canvas_w <= 0:
            return False

        vw, vh = 960.0, 720.0
        try:
            qt_viewer = getattr(getattr(viewer, "window", None), "_qt_viewer", None)
            canvas = getattr(qt_viewer, "canvas", None)
            if canvas is not None:
                got_size = False
                sz_attr = getattr(canvas, "size", None)
                if callable(sz_attr):
                    sz = sz_attr()
                    if hasattr(sz, "width") and hasattr(sz, "height"):
                        cand_w, cand_h = float(sz.width()), float(sz.height())
                        if cand_w > 20.0 and cand_h > 20.0:
                            vw, vh = cand_w, cand_h
                            got_size = True
                    elif isinstance(sz, (tuple, list)) and len(sz) >= 2:
                        cand_w, cand_h = float(sz[0]), float(sz[1])
                        if cand_w > 20.0 and cand_h > 20.0:
                            vw, vh = cand_w, cand_h
                            got_size = True
                if not got_size:
                    native = getattr(canvas, "native", None)
                    if native is not None and hasattr(native, "size"):
                        nsz = native.size()
                        cand_w, cand_h = float(nsz.width()), float(nsz.height())
                        if cand_w > 20.0 and cand_h > 20.0:
                            vw, vh = cand_w, cand_h
                            got_size = True
                if not got_size and isinstance(sz_attr, (tuple, list)) and len(sz_attr) >= 2:
                    cand_w, cand_h = float(sz_attr[0]), float(sz_attr[1])
                    if cand_w > 20.0 and cand_h > 20.0:
                        vw, vh = cand_w, cand_h
        except Exception:
            vw, vh = 960.0, 720.0

        try:
            cam.center = (float(canvas_h) / 2.0, float(canvas_w) / 2.0)
            cam.zoom = float(0.88 * min(vw / max(float(canvas_w), 1.0), vh / max(float(canvas_h), 1.0)))
            return True
        except Exception:
            return False

    # Snapshot & Restore

    @staticmethod
    def _read_layer_params(lyr: Any, fallback_hex: str = "#FFFFFF") -> Dict[str, Any]:
        """Extract normalized channel rendering attributes from a Napari Image layer."""
        vis = bool(getattr(lyr, "visible", True))
        cmap = getattr(lyr, "colormap", None)
        hex_c = _color_spec_to_hex(cmap, fallback_hex) if cmap is not None else fallback_hex
        clim = _normalize_clim_pair(getattr(lyr, "contrast_limits", None)) or (0.0, 1.0)
        clim_rng = _normalize_clim_pair(getattr(lyr, "contrast_limits_range", None)) or clim
        opacity = float(getattr(lyr, "opacity", 1.0))
        gamma = float(getattr(lyr, "gamma", 1.0))
        blending = str(getattr(lyr, "blending", "additive") or "additive")
        interp = str(getattr(lyr, "interpolation2d", "nearest") or "nearest")
        return {
            "visible": vis,
            "color": hex_c,
            "contrast_limits": clim,
            "contrast_limits_range": clim_rng,
            "opacity": opacity,
            "gamma": gamma,
            "blending": blending,
            "interpolation2d": interp,
        }

    def _snapshot_original_state(self, viewer: Any) -> None:
        """Snapshot pre-grid viewer state, slide channel params, and legend bindings."""
        grid_obj = getattr(viewer, "grid", None)
        self._orig_grid_enabled = (
            bool(getattr(grid_obj, "enabled", False)) if grid_obj is not None else False
        )
        if grid_obj is not None:
            try:
                grid_obj.enabled = False
            except Exception:
                pass

        cam = getattr(viewer, "camera", None)
        if cam is not None:
            try:
                self._orig_camera_center = tuple(float(v) for v in cam.center)
                self._orig_camera_zoom = float(cam.zoom)
            except Exception:
                self._orig_camera_center = None
                self._orig_camera_zoom = None
        else:
            self._orig_camera_center = None
            self._orig_camera_zoom = None

        self._orig_layer_visibility.clear()
        self._orig_channel_meta.clear()
        self._slide_channel_layers.clear()
        self._channel_params.clear()
        self._initial_channel_params.clear()
        self._clear_orig_vis_guards()

        # Snapshot Legend registry and pre-grid visibility BEFORE hiding any slide layers
        self._orig_legend_snapshot.clear()
        lw = getattr(self.ctx, "legend_widget", None) if self.ctx is not None else None
        if lw is not None and hasattr(lw, "_channel_registry"):
            for marker, entry in lw._channel_registry.items():
                vis_val = bool(entry.get("visible", True))
                mirrors = getattr(lw, "_channel_row_mirrors", {}).get(marker, [])
                if mirrors and hasattr(mirrors[0], "checkbox"):
                    vis_val = bool(mirrors[0].checkbox.isChecked())
                self._orig_legend_snapshot[marker] = {
                    "layer": entry.get("layer"),
                    "layers": list(entry.get("layers", [])),
                    "color": entry.get("color"),
                    "visible": vis_val,
                }

        added = getattr(self.ctx, "added_legend_entries", None) if self.ctx is not None else None
        self._orig_added_legend_entries = set(added) if isinstance(added, set) else None

        orig_layers: List[Any] = []
        for lyr in list(getattr(viewer, "layers", [])):
            if _is_patch_grid_layer(lyr):
                continue
            orig_layers.append(lyr)
            was_vis = bool(getattr(lyr, "visible", True))
            self._orig_layer_visibility.append((lyr, was_vis))

            l_type = get_layer_type(lyr)
            base = get_layer_base_name(lyr)
            if base and (l_type == "channel" or type(lyr).__name__ == "Image"):
                self._slide_channel_layers.setdefault(base, []).append(lyr)
                if base not in self._orig_channel_meta:
                    snap_params = self._read_layer_params(lyr)
                    meta_snap: Dict[str, Any] = {
                        "layer": lyr,
                        "visible": was_vis,
                        "sample_name": get_layer_sample_name(lyr),
                        "colormap": getattr(lyr, "colormap", None),
                        "contrast_limits": list(snap_params["contrast_limits"]),
                        "contrast_limits_range": list(snap_params["contrast_limits_range"]),
                        "gamma": snap_params["gamma"],
                        "opacity": snap_params["opacity"],
                        "blending": snap_params["blending"],
                        "interpolation2d": snap_params["interpolation2d"],
                        "color": snap_params["color"],
                    }
                    self._orig_channel_meta[base] = meta_snap
                    self._channel_params[base] = dict(snap_params)
                    self._initial_channel_params[base] = dict(snap_params)

        # Pull persistent_settings for any marker not present on slide layers
        state = getattr(self.ctx, "state", None) if self.ctx is not None else None
        ps = getattr(state, "persistent_settings", None) or {}
        for marker_key, ps_dict in ps.items():
            if not isinstance(ps_dict, dict):
                continue
            m_clean = str(marker_key).strip()
            if not m_clean or m_clean in self._channel_params:
                continue
            if not any(k in ps_dict for k in ("contrast_limits", "colormap", "opacity", "gamma")):
                continue
            clim = _normalize_clim_pair(ps_dict.get("contrast_limits"))
            if clim is None:
                continue
            hx = _color_spec_to_hex(ps_dict.get("colormap"), "#FFFFFF")
            entry_p = {
                "visible": bool(ps_dict.get("visible", True)),
                "color": hx,
                "contrast_limits": clim,
                "contrast_limits_range": _normalize_clim_pair(ps_dict.get("contrast_limits_range"))
                or clim,
                "opacity": float(ps_dict.get("opacity", 1.0)),
                "gamma": float(ps_dict.get("gamma", 1.0)),
                "blending": str(ps_dict.get("blending", "additive") or "additive"),
                "interpolation2d": str(ps_dict.get("interpolation2d", "nearest") or "nearest"),
            }
            self._channel_params[m_clean] = dict(entry_p)
            self._initial_channel_params[m_clean] = dict(entry_p)

        prev_ch_sync = getattr(lw, "_syncing_channel_vis", False) if lw is not None else False
        prev_seg_sync = getattr(lw, "_syncing_seg_vis", False) if lw is not None else False
        if lw is not None:
            if hasattr(lw, "_syncing_channel_vis"):
                lw._syncing_channel_vis = True
            if hasattr(lw, "_syncing_seg_vis"):
                lw._syncing_seg_vis = True
        try:
            for lyr in orig_layers:
                if hasattr(lyr, "visible"):
                    try:
                        lyr.visible = False
                    except Exception:
                        pass
                self._attach_orig_vis_guard(lyr)
        finally:
            if lw is not None:
                if hasattr(lw, "_syncing_channel_vis"):
                    lw._syncing_channel_vis = prev_ch_sync
                if hasattr(lw, "_syncing_seg_vis"):
                    lw._syncing_seg_vis = prev_seg_sync

    def _attach_orig_vis_guard(self, layer: Any) -> None:
        events = getattr(layer, "events", None)
        vis_ev = getattr(events, "visible", None)
        if vis_ev is None or not hasattr(vis_ev, "connect"):
            return

        def _guard(_event: Any = None, target: Any = layer) -> None:
            if self._is_active and not self._restoring_snapshot:
                if getattr(target, "visible", False):
                    lw = getattr(self.ctx, "legend_widget", None) if self.ctx is not None else None
                    prev_ch = getattr(lw, "_syncing_channel_vis", False) if lw is not None else False
                    prev_seg = getattr(lw, "_syncing_seg_vis", False) if lw is not None else False
                    if lw is not None:
                        if hasattr(lw, "_syncing_channel_vis"):
                            lw._syncing_channel_vis = True
                        if hasattr(lw, "_syncing_seg_vis"):
                            lw._syncing_seg_vis = True
                    try:
                        target.visible = False
                    except Exception:
                        pass
                    finally:
                        if lw is not None:
                            if hasattr(lw, "_syncing_channel_vis"):
                                lw._syncing_channel_vis = prev_ch
                            if hasattr(lw, "_syncing_seg_vis"):
                                lw._syncing_seg_vis = prev_seg

        try:
            vis_ev.connect(_guard)
            self._orig_vis_guards.append((layer, _guard))
        except Exception:
            pass

    def _clear_orig_vis_guards(self) -> None:
        for lyr, cb in self._orig_vis_guards:
            events = getattr(lyr, "events", None)
            _disconnect_event(getattr(events, "visible", None), cb)
        self._orig_vis_guards.clear()

    def _clear_channel_sync_conns(self) -> None:
        for emitter, cb in self._channel_sync_conns:
            _disconnect_event(emitter, cb)
        self._channel_sync_conns.clear()

    def _disconnect_legend_signals(self) -> None:
        if self.ctx is not None:
            lw = getattr(self.ctx, "legend_widget", None)
            if lw is not None:
                if self._legend_color_cb is not None and hasattr(lw, "channelColorChanged"):
                    _disconnect_event(lw.channelColorChanged, self._legend_color_cb)
                if self._legend_layer_selected_cb is not None and hasattr(lw, "layerSelected"):
                    _disconnect_event(lw.layerSelected, self._legend_layer_selected_cb)
        self._legend_color_cb = None
        self._legend_layer_selected_cb = None

    def _remove_patch_grid_layers(self, viewer: Any) -> None:
        """Remove all patch-grid layers from *viewer* and detach temporary legend refs."""
        self._clear_channel_sync_conns()
        patch_set = set(id(lyr) for lyr in self._patch_layers)
        to_remove = [
            lyr
            for lyr in list(getattr(viewer, "layers", []))
            if id(lyr) in patch_set or _is_patch_grid_layer(lyr)
        ]

        lw = getattr(self.ctx, "legend_widget", None) if self.ctx is not None else None
        if lw is not None and hasattr(lw, "_channel_registry"):
            rem_ids = {id(lyr) for lyr in to_remove}
            for entry in lw._channel_registry.values():
                entry["layers"] = [lyr for lyr in entry.get("layers", []) if id(lyr) not in rem_ids]
                if id(entry.get("layer")) in rem_ids:
                    entry["layer"] = entry["layers"][0] if entry["layers"] else None
            if hasattr(lw, "_bound_channel_layers"):
                kept_bindings: List[Tuple[Any, Any]] = []
                for b_lyr, b_cb in lw._bound_channel_layers:
                    if id(b_lyr) in rem_ids:
                        _disconnect_event(
                            getattr(getattr(b_lyr, "events", None), "visible", None), b_cb
                        )
                    else:
                        kept_bindings.append((b_lyr, b_cb))
                lw._bound_channel_layers = kept_bindings

        layers_list = getattr(viewer, "layers", None)
        if layers_list is not None:
            for lyr in to_remove:
                if lyr in layers_list:
                    try:
                        layers_list.remove(lyr)
                    except Exception:
                        pass

        self._patch_layers.clear()
        self._channel_layers.clear()
        self._split_layers.clear()
        self._neighbor_contour_layer = None
        self._target_contour_layer = None
        self._tile_frame_layer = None

    def _restore_legend_to_original(self, viewer: Any) -> None:
        """Rebind ``ViewerLegendWidget`` back to original slide layers after exiting grid."""
        lw = getattr(self.ctx, "legend_widget", None) if self.ctx is not None else None
        if lw is None or not hasattr(lw, "_channel_registry"):
            return

        viewer_layers = set(getattr(viewer, "layers", []))
        current_markers = list(lw._channel_registry.keys())
        for marker in current_markers:
            if marker not in self._orig_legend_snapshot:
                if hasattr(lw, "remove_row"):
                    lw.remove_row(marker)
                continue

            orig_entry = self._orig_legend_snapshot[marker]
            orig_layer = orig_entry.get("layer")
            if orig_layer is not None and viewer_layers and orig_layer not in viewer_layers:
                orig_layer = None
            orig_layers = [
                lyr
                for lyr in orig_entry.get("layers", [])
                if (not viewer_layers or lyr in viewer_layers)
            ]
            if orig_layer is None and orig_layers:
                orig_layer = orig_layers[0]

            reg_entry = lw._channel_registry[marker]
            reg_entry["layer"] = orig_layer
            reg_entry["layers"] = orig_layers

            if orig_layer is not None and hasattr(orig_layer, "visible"):
                restored_vis = bool(orig_layer.visible)
            else:
                restored_vis = bool(orig_entry.get("visible", True))
            reg_entry["visible"] = restored_vis

            restored_color = orig_entry.get("color") or "#FFFFFF"
            if orig_layer is not None and hasattr(orig_layer, "colormap"):
                restored_color = _color_spec_to_hex(orig_layer.colormap, restored_color)
            reg_entry["color"] = restored_color

            for row in lw._channel_row_mirrors.get(marker, []):
                row._bound_layer = orig_layer
                row.set_checked_silent(restored_vis)
                if restored_color:
                    row.update_swatch_display(restored_color)
            if orig_layer is not None and hasattr(lw, "_bind_channel_layer_visibility"):
                lw._bind_channel_layer_visibility(marker, orig_layer)

        if hasattr(lw, "_refresh_channel_group_headers"):
            lw._refresh_channel_group_headers()
        if hasattr(lw, "_apply_channel_filters"):
            lw._apply_channel_filters()

        if self._orig_added_legend_entries is not None and hasattr(self.ctx, "added_legend_entries"):
            if isinstance(self.ctx.added_legend_entries, set):
                self.ctx.added_legend_entries.clear()
                self.ctx.added_legend_entries.update(self._orig_added_legend_entries)

    def _refresh_canvas_legend(self) -> None:
        """Refresh on-canvas active legend overlay if attached."""
        cw = getattr(self.ctx, "control_widget", None) if self.ctx is not None else None
        if cw is None:
            return
        seen: set[int] = set()
        for attr in ("custom_legend", "canvas_legend", "legend_overlay"):
            overlay = getattr(cw, attr, None)
            if overlay is None or id(overlay) in seen:
                continue
            seen.add(id(overlay))
            if hasattr(overlay, "refresh"):
                overlay.refresh()
            elif hasattr(overlay, "_update_legend"):
                overlay._update_legend()

    # Two-Way Channel Params API

    def available_channels(self) -> List[str]:
        """Return ordered channel names currently registered on the patch grid."""
        if self._channel_layers:
            return list(self._channel_layers.keys())
        if self._channel_params:
            return list(self._channel_params.keys())
        if self._split_layers:
            return list(self._split_layers.keys())
        return []

    def get_channel_params(self, marker: str) -> Dict[str, Any]:
        """Return a copy of current rendering parameters for *marker*."""
        lyr = self._channel_layers.get(marker) or self._split_layers.get(marker)
        if marker in self._channel_params:
            out = dict(self._channel_params[marker])
            if lyr is not None:
                live = self._read_layer_params(lyr, out.get("color", "#FFFFFF"))
                # Preserve _channel_layers visible when reading split layer
                if lyr is self._split_layers.get(marker) and marker in self._channel_layers:
                    live["visible"] = bool(getattr(self._channel_layers[marker], "visible", out.get("visible", True)))
                elif marker in self._channel_params:
                    pass
                out.update(live)
                self._channel_params[marker].update(out)
            return dict(out)
        if lyr is not None:
            return self._read_layer_params(lyr)
        return {}

    def _persist_channel_params_to_ctx_and_slides(
        self,
        marker: str,
        params: Mapping[str, Any],
        *,
        sync_slide_layers: bool = True,
    ) -> None:
        """Persist non-visibility rendering settings to ``ctx.state`` and slide layers."""
        hex_c = str(params.get("color") or "#FFFFFF")
        cmap = _to_napari_colormap(hex_c, marker)
        clim = _normalize_clim_pair(params.get("contrast_limits"))
        clim_rng = _normalize_clim_pair(params.get("contrast_limits_range"))
        opacity = params.get("opacity")
        gamma = params.get("gamma")
        blending = params.get("blending")
        interp = params.get("interpolation2d")

        state = getattr(self.ctx, "state", None) if self.ctx is not None else None
        if state is not None:
            cc = getattr(state, "channel_colors", None)
            if isinstance(cc, dict):
                cc[marker] = hex_c
            ccl = getattr(state, "channel_contrast_limits", None)
            if isinstance(ccl, dict) and clim is not None:
                ccl[marker] = [float(clim[0]), float(clim[1])]
            ps = getattr(state, "persistent_settings", None)
            if isinstance(ps, dict):
                bucket = ps.setdefault(marker, {})
                if isinstance(bucket, dict):
                    bucket["colormap"] = cmap
                    if clim is not None:
                        bucket["contrast_limits"] = [float(clim[0]), float(clim[1])]
                    if clim_rng is not None:
                        bucket["contrast_limits_range"] = [float(clim_rng[0]), float(clim_rng[1])]
                    if opacity is not None:
                        bucket["opacity"] = float(opacity)
                    if gamma is not None:
                        bucket["gamma"] = float(gamma)
                    if blending is not None:
                        bucket["blending"] = str(blending)
                    if interp is not None:
                        bucket["interpolation2d"] = str(interp)

        if sync_slide_layers:
            viewer = getattr(self.ctx, "viewer", None) if self.ctx is not None else None
            layers_set = set(getattr(viewer, "layers", [])) if viewer is not None else set()
            slide_targets = list(self._slide_channel_layers.get(marker, []))
            if not slide_targets and viewer is not None:
                for lyr in getattr(viewer, "layers", []):
                    if not _is_patch_grid_layer(lyr) and get_layer_base_name(lyr) == marker:
                        slide_targets.append(lyr)
            for s_lyr in slide_targets:
                if layers_set and s_lyr not in layers_set:
                    continue
                self._apply_params_to_layer(
                    s_lyr,
                    marker,
                    params,
                    apply_visible=False,
                )

    @staticmethod
    def _apply_params_to_layer(
        layer: Any,
        marker: str,
        params: Mapping[str, Any],
        *,
        apply_visible: bool = True,
    ) -> None:
        """Apply channel rendering attributes onto a Napari Image layer defensively."""
        if layer is None:
            return
        if apply_visible and "visible" in params and hasattr(layer, "visible"):
            val_vis = bool(params["visible"])
            if bool(layer.visible) != val_vis:
                try:
                    layer.visible = val_vis
                except Exception:
                    pass
        if "color" in params and params["color"] is not None and hasattr(layer, "colormap"):
            target_hex = _color_spec_to_hex(params["color"], "#FFFFFF")
            cur_hex = _color_spec_to_hex(getattr(layer, "colormap", None), "")
            if cur_hex.lower() != target_hex.lower():
                try:
                    layer.colormap = _to_napari_colormap(target_hex, marker)
                except Exception:
                    pass
        if "contrast_limits" in params and hasattr(layer, "contrast_limits"):
            clim = _normalize_clim_pair(params["contrast_limits"])
            if clim is not None:
                cur = _normalize_clim_pair(getattr(layer, "contrast_limits", None))
                if cur is None or abs(cur[0] - clim[0]) > 1e-9 or abs(cur[1] - clim[1]) > 1e-9:
                    try:
                        if hasattr(layer, "contrast_limits_range"):
                            rng = _normalize_clim_pair(getattr(layer, "contrast_limits_range", None))
                            if rng is not None and (clim[0] < rng[0] or clim[1] > rng[1]):
                                layer.contrast_limits_range = [
                                    min(rng[0], clim[0]),
                                    max(rng[1], clim[1]),
                                ]
                        layer.contrast_limits = [float(clim[0]), float(clim[1])]
                    except Exception:
                        pass
        if "opacity" in params and params["opacity"] is not None and hasattr(layer, "opacity"):
            op_val = float(np.clip(float(params["opacity"]), 0.0, 1.0))
            if abs(float(layer.opacity) - op_val) > 1e-9:
                try:
                    layer.opacity = op_val
                except Exception:
                    pass
        if "gamma" in params and params["gamma"] is not None and hasattr(layer, "gamma"):
            gm_val = float(np.clip(float(params["gamma"]), 0.05, 5.0))
            if abs(float(layer.gamma) - gm_val) > 1e-9:
                try:
                    layer.gamma = gm_val
                except Exception:
                    pass
        if "blending" in params and params["blending"] is not None and hasattr(layer, "blending"):
            bl_val = str(params["blending"])
            if str(layer.blending) != bl_val:
                try:
                    layer.blending = bl_val
                except Exception:
                    pass
        if (
            "interpolation2d" in params
            and params["interpolation2d"] is not None
            and hasattr(layer, "interpolation2d")
        ):
            in_val = str(params["interpolation2d"])
            if str(layer.interpolation2d) != in_val:
                try:
                    layer.interpolation2d = in_val
                except Exception:
                    pass

    def _sync_legend_for_marker(self, marker: str, params: Mapping[str, Any]) -> None:
        """Sync ViewerLegendWidget registry and mirror rows without triggering recursion."""
        lw = getattr(self.ctx, "legend_widget", None) if self.ctx is not None else None
        if lw is None or not hasattr(lw, "_channel_registry"):
            return
        entry = lw._channel_registry.get(marker)
        if entry is None:
            return
        if "visible" in params:
            vis_val = bool(params["visible"])
            entry["visible"] = vis_val
            for row in getattr(lw, "_channel_row_mirrors", {}).get(marker, []):
                if hasattr(row, "checkbox") and row.checkbox.isChecked() != vis_val:
                    row.set_checked_silent(vis_val)
            if hasattr(lw, "_refresh_channel_group_headers"):
                lw._refresh_channel_group_headers()
            if hasattr(lw, "btn_filter_active_channels") and lw.btn_filter_active_channels.isChecked():
                lw._apply_channel_filters()
        if "color" in params and params["color"]:
            hx = str(params["color"])
            entry["color"] = hx
            for row in getattr(lw, "_channel_row_mirrors", {}).get(marker, []):
                row.update_swatch_display(hx)

    def set_channel_params(
        self,
        marker: str,
        *,
        visible: Optional[bool] = None,
        color: Optional[str] = None,
        contrast_limits: Optional[Tuple[float, float]] = None,
        opacity: Optional[float] = None,
        gamma: Optional[float] = None,
        blending: Optional[str] = None,
        interpolation2d: Optional[str] = None,
    ) -> bool:
        """Programmatically update rendering parameters for *marker* with two-way sync."""
        if (
            marker not in self._channel_params
            and marker not in self._channel_layers
            and marker not in self._split_layers
        ):
            return False

        cur = dict(self.get_channel_params(marker))
        if not cur:
            cur = {
                "visible": True,
                "color": "#FFFFFF",
                "contrast_limits": (0.0, 1.0),
                "contrast_limits_range": (0.0, 1.0),
                "opacity": 1.0,
                "gamma": 1.0,
                "blending": "additive",
                "interpolation2d": "nearest",
            }

        vis_or_color_changed = False
        if visible is not None:
            new_vis = bool(visible)
            if cur.get("visible") != new_vis:
                vis_or_color_changed = True
            cur["visible"] = new_vis
        if color is not None:
            new_hex = _normalize_hex_str(color, cur.get("color", "#FFFFFF"))
            if cur.get("color", "").lower() != new_hex.lower():
                vis_or_color_changed = True
            cur["color"] = new_hex
        if contrast_limits is not None:
            clim = _normalize_clim_pair(contrast_limits)
            if clim is not None:
                cur["contrast_limits"] = clim
                rng = _normalize_clim_pair(cur.get("contrast_limits_range")) or clim
                cur["contrast_limits_range"] = (min(rng[0], clim[0]), max(rng[1], clim[1]))
        if opacity is not None:
            cur["opacity"] = float(np.clip(float(opacity), 0.0, 1.0))
        if gamma is not None:
            cur["gamma"] = float(np.clip(float(gamma), 0.05, 5.0))
        if blending is not None:
            cur["blending"] = str(blending)
        if interpolation2d is not None:
            cur["interpolation2d"] = str(interpolation2d)

        self._channel_params[marker] = dict(cur)

        prev_sync = self._syncing_channel_params
        self._syncing_channel_params = True
        try:
            ch_lyr = self._channel_layers.get(marker)
            if ch_lyr is not None:
                self._apply_params_to_layer(ch_lyr, marker, cur, apply_visible=True)
            sp_lyr = self._split_layers.get(marker)
            if sp_lyr is not None:
                self._apply_params_to_layer(sp_lyr, marker, cur, apply_visible=False)
            self._sync_legend_for_marker(marker, cur)
            self._persist_channel_params_to_ctx_and_slides(marker, cur, sync_slide_layers=True)
        finally:
            self._syncing_channel_params = prev_sync

        if vis_or_color_changed:
            self._refresh_canvas_legend()
        if self.on_channel_params_changed is not None:
            try:
                self.on_channel_params_changed(marker, dict(self._channel_params[marker]))
            except Exception:
                pass
        return True

    def reset_channel_params(self, marker: str) -> Dict[str, Any]:
        """Reset *marker* parameters back to initial grid-entry / pre-grid values."""
        base = self._initial_channel_params.get(marker)
        if base is None:
            return {}
        self.set_channel_params(
            marker,
            visible=base.get("visible"),
            color=base.get("color"),
            contrast_limits=base.get("contrast_limits"),
            opacity=base.get("opacity"),
            gamma=base.get("gamma"),
            blending=base.get("blending"),
            interpolation2d=base.get("interpolation2d"),
        )
        return self.get_channel_params(marker)

    def select_channel_layer(self, marker: str) -> bool:
        """Set Napari's active layer selection to the grid layer for *marker*."""
        viewer = getattr(self.ctx, "viewer", None) if self.ctx is not None else None
        if viewer is None or not hasattr(viewer, "layers"):
            return False
        sel = getattr(viewer.layers, "selection", None)
        if sel is None:
            return False
        layers_set = set(getattr(viewer, "layers", []))
        target = self._channel_layers.get(marker)
        if target is None or (layers_set and target not in layers_set):
            target = self._split_layers.get(marker)
        if target is None or (layers_set and target not in layers_set):
            return False
        try:
            sel.active = target
            return True
        except Exception:
            return False

    def _bind_grid_layer_events(self, marker: str, layer: Any, *, is_split: bool) -> None:
        """Connect Napari layer property events for two-way sync across grid, legend, and slide."""
        events = getattr(layer, "events", None)
        if events is None:
            return

        def _on_event(_event: Any = None, src: Any = layer, m: str = marker, split_flag: bool = is_split) -> None:
            if self._syncing_channel_params or self._restoring_snapshot or not self._is_active:
                return
            self._syncing_channel_params = True
            vis_or_col = False
            try:
                cur = dict(self._channel_params.get(m, {}))
                live = self._read_layer_params(src, cur.get("color", "#FFFFFF"))
                if split_flag:
                    # Keep composite channel visibility independent of always-visible split tiles
                    live["visible"] = cur.get("visible", True)
                if cur.get("visible") != live["visible"] or cur.get("color", "").lower() != live["color"].lower():
                    vis_or_col = True
                cur.update(live)
                self._channel_params[m] = dict(cur)

                peer = self._channel_layers.get(m) if split_flag else self._split_layers.get(m)
                if peer is not None and peer is not src:
                    self._apply_params_to_layer(peer, m, cur, apply_visible=False)

                self._sync_legend_for_marker(m, cur)
                self._persist_channel_params_to_ctx_and_slides(m, cur, sync_slide_layers=True)
            finally:
                self._syncing_channel_params = False

            if vis_or_col:
                self._refresh_canvas_legend()
            if self.on_channel_params_changed is not None:
                try:
                    self.on_channel_params_changed(m, dict(self._channel_params[m]))
                except Exception:
                    pass

        for ev_name in (
            "visible",
            "colormap",
            "contrast_limits",
            "opacity",
            "gamma",
            "blending",
            "interpolation2d",
        ):
            emitter = getattr(events, ev_name, None)
            if emitter is not None and hasattr(emitter, "connect"):
                try:
                    emitter.connect(_on_event)
                    self._channel_sync_conns.append((emitter, _on_event))
                except Exception:
                    pass

    def _on_legend_layer_selected(self, layer_name: str) -> None:
        if self._is_active:
            self.select_channel_layer(layer_name)

    def _bind_legend_to_grid_layers(
        self,
        markers: Sequence[str],
        marker_hexes: Mapping[str, str],
    ) -> None:
        """Bind ``ViewerLegendWidget`` entries and ``row._bound_layer`` to active grid layers."""
        lw = getattr(self.ctx, "legend_widget", None) if self.ctx is not None else None
        if lw is None:
            return
        for m in markers:
            lyr = self._channel_layers.get(m)
            if lyr is None:
                continue
            if hasattr(lw, "_channel_registry") and m in lw._channel_registry:
                entry = lw._channel_registry[m]
                entry["layer"] = lyr
                if all(existing is not lyr for existing in entry.get("layers", [])):
                    entry.setdefault("layers", []).append(lyr)
                params = self._channel_params.get(m, {})
                vis_val = bool(params.get("visible", getattr(lyr, "visible", True)))
                hx_val = str(params.get("color") or marker_hexes.get(m, "#FFFFFF"))
                entry["visible"] = vis_val
                entry["color"] = hx_val
                for row in getattr(lw, "_channel_row_mirrors", {}).get(m, []):
                    row._bound_layer = lyr
                    row.set_checked_silent(vis_val)
                    row.update_swatch_display(hx_val)
                if hasattr(lw, "_bind_channel_layer_visibility"):
                    lw._bind_channel_layer_visibility(m, lyr)
            elif hasattr(lw, "add_channel_row"):
                lw.add_channel_row(lyr, m, marker_hexes.get(m, "#FFFFFF"))

        if hasattr(lw, "_refresh_channel_group_headers"):
            lw._refresh_channel_group_headers()
        if hasattr(lw, "_apply_channel_filters"):
            lw._apply_channel_filters()

        if hasattr(lw, "layerSelected") and self._legend_layer_selected_cb is None:
            try:
                lw.layerSelected.connect(self._on_legend_layer_selected)
                self._legend_layer_selected_cb = self._on_legend_layer_selected
            except Exception:
                pass

    # Rendering Metadata

    def _resolve_marker_colormap_and_hex(
        self,
        marker: str,
        ch_idx: int,
    ) -> Tuple[Any, str]:
        """Resolve Napari colormap and swatch hex matching channel params, slide, or ColorService."""
        if marker in self._channel_params and self._channel_params[marker].get("color"):
            hx = str(self._channel_params[marker]["color"])
            return _to_napari_colormap(hx, marker), hx

        snap = self._orig_channel_meta.get(marker)
        if snap and snap.get("colormap") is not None:
            cmap = snap["colormap"]
            return cmap, _color_spec_to_hex(cmap, "#FFFFFF")

        ctx = self.ctx
        state = getattr(ctx, "state", None) if ctx is not None else None
        color_svc = getattr(ctx, "color_svc", None) if ctx is not None else None
        if color_svc is not None and hasattr(color_svc, "get_marker_color"):
            try:
                cval = color_svc.get_marker_color(marker)
                cmap = (
                    color_svc.get_layer_colormap(cval, marker)
                    if hasattr(color_svc, "get_layer_colormap")
                    else _to_napari_colormap(cval, marker)
                )
                return cmap, _color_spec_to_hex(cval, "#FFFFFF")
            except Exception:
                pass

        if state is not None:
            cc = getattr(state, "channel_colors", None) or {}
            for key in (marker, marker.lower(), marker.upper()):
                if key in cc:
                    cval = cc[key]
                    return _to_napari_colormap(cval, marker), _color_spec_to_hex(cval, "#FFFFFF")
            ps = getattr(state, "persistent_settings", None) or {}
            for key in (marker, marker.lower(), marker.upper()):
                if isinstance(ps.get(key), dict) and "colormap" in ps[key]:
                    cm = ps[key]["colormap"]
                    return cm, _color_spec_to_hex(cm, "#FFFFFF")

        def_spec = DEFAULT_MARKER_COLORS.get(marker.upper())
        if def_spec is not None:
            return _to_napari_colormap(def_spec, marker), _color_spec_to_hex(def_spec, "#FFFFFF")

        fallback_hex = _resolve_channel_hex(marker, ch_idx, state=state)
        return _to_napari_colormap(fallback_hex, marker), fallback_hex

    def _resolve_initial_visibility(self, markers: Sequence[str]) -> Dict[str, bool]:
        """Determine initial per-marker visibility from channel params, slide snapshot, or defaults."""
        lw = getattr(self.ctx, "legend_widget", None) if self.ctx is not None else None
        vis_map: Dict[str, bool] = {}

        for marker in markers:
            if marker in self._channel_params and "visible" in self._channel_params[marker]:
                vis_map[marker] = bool(self._channel_params[marker]["visible"])
            elif marker in self._orig_channel_meta:
                vis_map[marker] = bool(self._orig_channel_meta[marker].get("visible", True))
            elif marker in self._orig_legend_snapshot:
                vis_map[marker] = bool(self._orig_legend_snapshot[marker].get("visible", True))
            elif lw is not None and hasattr(lw, "_channel_registry") and marker in lw._channel_registry:
                vis_map[marker] = bool(lw._channel_registry[marker].get("visible", True))

        if len(vis_map) == len(markers):
            return vis_map

        has_default_marker = any(m.upper() in _DEFAULT_VISIBLE_MARKERS for m in markers)
        for idx, marker in enumerate(markers):
            if marker in vis_map:
                continue
            if has_default_marker:
                vis_map[marker] = marker.upper() in _DEFAULT_VISIBLE_MARKERS
            else:
                vis_map[marker] = idx < 4
        return vis_map

    def _resolve_pooled_contrast_limits(
        self,
        markers: Sequence[str],
        sample_names: Sequence[str],
        sample_bundle_clims: Mapping[str, Mapping[str, Tuple[float, float]]],
    ) -> Dict[str, Tuple[float, float]]:
        """Resolve per-marker contrast limits, pooling across batch samples only as fallback."""
        out: Dict[str, Tuple[float, float]] = {}
        state = getattr(self.ctx, "state", None) if self.ctx is not None else None
        state_cl = getattr(state, "channel_contrast_limits", None) or {}
        ps = getattr(state, "persistent_settings", None) or {}

        # 1. Existing _channel_params / snapshotted slide layers / state limits
        for m in markers:
            if m in self._channel_params:
                cl = _normalize_clim_pair(self._channel_params[m].get("contrast_limits"))
                if cl is not None:
                    out[m] = cl
                    continue
            snap = self._orig_channel_meta.get(m)
            if snap:
                cl = _normalize_clim_pair(snap.get("contrast_limits"))
                if cl is not None:
                    out[m] = cl
                    continue
            if m in state_cl:
                cl = _normalize_clim_pair(state_cl[m])
                if cl is not None:
                    out[m] = cl
                    continue
            if isinstance(ps.get(m), dict):
                cl = _normalize_clim_pair(ps[m].get("contrast_limits"))
                if cl is not None:
                    out[m] = cl

        missing = [m for m in markers if m not in out]
        if not missing:
            return out

        # 2. Pool [min(lo_s), max(hi_s)] across all samples in the batch
        prov = self._ensure_provider()
        per_sample: Dict[str, Dict[str, Tuple[float, float]]] = {}
        for s_name in sample_names:
            merged: Dict[str, Tuple[float, float]] = {}
            b_clims = sample_bundle_clims.get(s_name) or {}
            for m in missing:
                cl = _normalize_clim_pair(b_clims.get(m))
                if cl is not None:
                    merged[m] = cl
            if len(merged) < len(missing):
                prov_clims = prov.resolve_fov_contrast_limits(s_name, channel_names_hint=markers)
                for m in missing:
                    if m not in merged and m in prov_clims:
                        cl = _normalize_clim_pair(prov_clims[m])
                        if cl is not None:
                            merged[m] = cl
            per_sample[s_name] = merged

        for m in missing:
            los: List[float] = []
            his: List[float] = []
            for s_map in per_sample.values():
                if m in s_map:
                    los.append(float(s_map[m][0]))
                    his.append(float(s_map[m][1]))
            if los and his:
                lo = min(los)
                hi = max(his)
                if lo >= hi:
                    hi = lo + 1.0
                out[m] = (lo, hi)
            else:
                out[m] = (0.0, 1.0)
        return out

    # Projection

    def _resolve_markers_list(
        self,
        markers: Sequence[str],
        first_bundle: Optional[Mapping[str, Any]] = None,
    ) -> List[str]:
        explicit = [str(m).strip() for m in (markers or ()) if str(m).strip()]
        if explicit:
            return explicit
        state = getattr(self.ctx, "state", None) if self.ctx is not None else None
        if state is not None and getattr(state, "markers", None):
            st_markers = [str(m).strip() for m in state.markers if str(m).strip()]
            if st_markers:
                return st_markers
        prov = self._ensure_provider()
        if getattr(prov, "_default_channel_names", None):
            return list(prov._default_channel_names)
        if first_bundle and first_bundle.get("channel_names"):
            return [str(c) for c in first_bundle["channel_names"]]
        return []

    @staticmethod
    def _build_reticle_polyline(cy: float, cx: float, radius: float) -> np.ndarray:
        """Build a small circular polyline around ``(cy, cx)`` for unmasked cells."""
        r = max(4.0, min(10.0, float(radius) * 0.22))
        angles = np.linspace(0.0, 2.0 * np.pi, 25, endpoint=True)
        ys = cy + r * np.sin(angles)
        xs = cx + r * np.cos(angles)
        return np.column_stack([ys, xs]).astype(np.float32)

    @staticmethod
    def _place_channel_tile(
        mosaic: np.ndarray,
        plane: np.ndarray,
        y0: int,
        x0: int,
    ) -> None:
        """Copy raw *plane* intensities directly into *mosaic* without per-sample rescaling."""
        ph, pw = int(plane.shape[0]), int(plane.shape[1])
        mosaic[y0 : y0 + ph, x0 : x0 + pw] = np.asarray(plane, dtype=np.float32)

    @staticmethod
    def _update_path_shapes_in_place(
        layer: Any,
        paths: List[np.ndarray],
        edge_color: str,
        edge_width: float,
        visible: bool,
    ) -> None:
        """Update a Shapes path layer's geometry and style in-place without recreating it."""
        layer.data = []
        if paths:
            layer.add_paths(
                paths,
                edge_color=edge_color,
                edge_width=max(0.1, float(edge_width)),
            )
        layer.edge_color = edge_color
        layer.edge_width = max(0.1, float(edge_width))
        layer.visible = bool(visible)

    @staticmethod
    def _update_tile_frames_in_place(
        layer: Any,
        frame_rects: List[np.ndarray],
        frame_labels: List[str],
        frame_colors: List[str],
        frame_widths: List[float],
    ) -> None:
        """Update tile frame rectangles, colors, widths, and headers in-place."""
        layer.data = []
        if frame_rects:
            layer.add_rectangles(
                frame_rects,
                edge_color=frame_colors,
                edge_width=frame_widths,
                face_color="transparent",
            )
        try:
            layer.features = {"tile_label": list(frame_labels)}
            if hasattr(layer, "text") and hasattr(layer.text, "refresh"):
                layer.text.refresh(layer.features)
        except Exception:
            try:
                if hasattr(layer, "text"):
                    layer.text.string = list(frame_labels)
            except Exception:
                pass

    def project_grid(
        self,
        mode: str,
        items_df: Any,
        *,
        markers: Sequence[str] = (),
        title: str = "",
        active_row_pos: int = 0,
        reset_camera: bool = False,
    ) -> bool:
        """Project a spatial patch mosaic or single-cell marker split onto ``ctx.viewer``."""
        viewer = getattr(self.ctx, "viewer", None) if self.ctx is not None else None
        if viewer is None:
            self.gridStateChanged.emit(False, "No active IRIS canvas.")
            return False

        if items_df is None:
            df = pd.DataFrame()
        elif isinstance(items_df, pd.DataFrame):
            df = items_df.reset_index(drop=True)
        else:
            df = pd.DataFrame(list(items_df))

        if df.empty:
            self.gridStateChanged.emit(False, "No cells available to project.")
            return False

        norm_mode = mode if mode in _SUPPORTED_GRID_MODES else GRID_MODE_SELECTED_CLUSTER
        provider = self._ensure_provider()
        state = getattr(self.ctx, "state", None) if self.ctx is not None else None
        fallback_sample = getattr(state, "current_sample_name", None) if state is not None else None

        radius = max(4, int(self.radius))
        side = 2 * radius + 1
        col_gap = max(2, int(self.col_gap))
        row_gap = max(4, int(self.row_gap))
        top_pad = max(0, int(self.top_header_pad))

        # Capture current camera before touching layers
        was_active = bool(self._is_active)
        cam = getattr(viewer, "camera", None)
        prev_center: Optional[Tuple[float, ...]] = None
        prev_zoom: Optional[float] = None
        if was_active and cam is not None:
            try:
                prev_center = tuple(float(v) for v in cam.center)
                prev_zoom = float(cam.zoom)
            except Exception:
                prev_center = None
                prev_zoom = None

        hint_markers = self._resolve_markers_list(markers)

        # Extract tile payloads before touching viewer so empty/unavailable FOVs fail cleanly
        tiles_spec: List[Dict[str, Any]] = []
        if norm_mode == GRID_MODE_MARKER_SPLIT:
            row_pos = max(0, min(int(active_row_pos), len(df) - 1))
            row = df.iloc[row_pos].to_dict()
            sample = _extract_sample_from_row(row, fallback=fallback_sample)
            px = _extract_first_finite(
                row, ("voron_x", "Pos_X", "pos_x", "centroid_x", "Centroid_X", "x")
            )
            py = _extract_first_finite(
                row, ("voron_y", "Pos_Y", "pos_y", "centroid_y", "Centroid_Y", "y")
            )
            cid = extract_positive_cell_id(row)
            if px is None or py is None:
                self.gridStateChanged.emit(False, "Selected cell lacks spatial coordinates.")
                return False
            bundle = provider.extract_patch_bundle(
                sample,
                float(px),
                float(py),
                radius=radius,
                target_cell_id=cid,
                channel_names_hint=hint_markers,
            )
            if bundle is None:
                self.gridStateChanged.emit(False, f"Image FOV unavailable for '{sample}'.")
                return False

            resolved_markers = self._resolve_markers_list(hint_markers, first_bundle=bundle)
            if not resolved_markers:
                self.gridStateChanged.emit(False, "No marker channels resolved.")
                return False

            cid_disp = extract_positive_cell_id(
                row, ("cell_id", "_orig_object_number", "ObjectNumber")
            )
            tiles_spec.append(
                {
                    "tile_index": 0,
                    "global_index": row_pos,
                    "tile_type": "composite",
                    "marker": None,
                    "label": "Composite",
                    "sample": sample,
                    "pos_x": float(px),
                    "pos_y": float(py),
                    "cell_id": cid_disp,
                    "target_id": int(bundle["target_id"]),
                    "row": row,
                    "bundle": bundle,
                    "has_fov": True,
                }
            )
            for k_idx, m_name in enumerate(resolved_markers):
                tiles_spec.append(
                    {
                        "tile_index": k_idx + 1,
                        "global_index": row_pos,
                        "tile_type": "channel_split",
                        "marker": m_name,
                        "label": m_name,
                        "sample": sample,
                        "pos_x": float(px),
                        "pos_y": float(py),
                        "cell_id": cid_disp,
                        "target_id": int(bundle["target_id"]),
                        "row": row,
                        "bundle": bundle,
                        "has_fov": True,
                    }
                )
        else:
            per_page = max(1, int(self.max_tiles_per_page))
            total_items = len(df)
            total_pages = max(1, int(np.ceil(total_items / per_page)))
            self.page_idx = max(0, min(int(self.page_idx), total_pages - 1))
            start = self.page_idx * per_page
            end = min(total_items, start + per_page)
            page_df = df.iloc[start:end]

            first_valid_bundle: Optional[Dict[str, Any]] = None
            for local_i, (_, row_s) in enumerate(page_df.iterrows()):
                row = row_s.to_dict()
                g_idx = start + local_i
                sample = _extract_sample_from_row(row, fallback=fallback_sample)
                px = _extract_first_finite(
                    row, ("voron_x", "Pos_X", "pos_x", "centroid_x", "Centroid_X", "x")
                )
                py = _extract_first_finite(
                    row, ("voron_y", "Pos_Y", "pos_y", "centroid_y", "Centroid_Y", "y")
                )
                cid = extract_positive_cell_id(row)
                bundle = None
                if px is not None and py is not None:
                    bundle = provider.extract_patch_bundle(
                        sample,
                        float(px),
                        float(py),
                        radius=radius,
                        target_cell_id=cid,
                        channel_names_hint=hint_markers,
                    )
                if first_valid_bundle is None and bundle is not None:
                    first_valid_bundle = bundle

                cid_disp = extract_positive_cell_id(
                    row, ("cell_id", "_orig_object_number", "ObjectNumber")
                )
                tile_lbl = self._format_tile_header(row, norm_mode)
                tiles_spec.append(
                    {
                        "tile_index": local_i,
                        "global_index": g_idx,
                        "tile_type": "cell",
                        "marker": None,
                        "label": tile_lbl,
                        "sample": sample,
                        "pos_x": float(px) if px is not None else None,
                        "pos_y": float(py) if py is not None else None,
                        "cell_id": cid_disp,
                        "target_id": int(bundle["target_id"]) if bundle is not None else -1,
                        "row": row,
                        "bundle": bundle,
                        "has_fov": bundle is not None,
                    }
                )

            if not any(t["has_fov"] for t in tiles_spec):
                self.gridStateChanged.emit(
                    False, "No image FOV data available for the selected cells."
                )
                return False

            resolved_markers = self._resolve_markers_list(
                hint_markers, first_bundle=first_valid_bundle
            )
            if not resolved_markers:
                self.gridStateChanged.emit(False, "No marker channels resolved.")
                return False

        # Snapshot original state on initial entry
        if not was_active:
            self._snapshot_original_state(viewer)

        n_tiles = len(tiles_spec)
        n_cols = max(1, min(int(self.grid_cols), max(1, n_tiles)))
        n_rows = max(1, int(np.ceil(n_tiles / n_cols)))
        canvas_h = top_pad + n_rows * side + max(0, n_rows - 1) * row_gap + 6
        canvas_w = n_cols * side + max(0, n_cols - 1) * col_gap
        self._canvas_shape = (canvas_h, canvas_w)
        self._last_layout_signature = (n_rows, n_cols, canvas_h, canvas_w)

        # Collect unique samples in batch and resolve pooled fallback contrast limits
        batch_samples: List[str] = []
        sample_bundle_clims: Dict[str, Dict[str, Tuple[float, float]]] = {}
        for t in tiles_spec:
            if not t["has_fov"]:
                continue
            s_name = t["sample"]
            if s_name not in sample_bundle_clims:
                batch_samples.append(s_name)
                b_clims = t["bundle"].get("contrast_limits") if t["bundle"] else None
                sample_bundle_clims[s_name] = dict(b_clims) if b_clims else {}

        ref_clims = self._resolve_pooled_contrast_limits(
            resolved_markers, batch_samples or [fallback_sample or "Sample_1"], sample_bundle_clims
        )

        # Initialize _channel_params and _initial_channel_params for any new markers
        vis_map = self._resolve_initial_visibility(resolved_markers)
        marker_cmaps: Dict[str, Any] = {}
        marker_hexes: Dict[str, str] = {}
        for idx, m in enumerate(resolved_markers):
            cm, hx = self._resolve_marker_colormap_and_hex(m, idx)
            marker_cmaps[m] = cm
            marker_hexes[m] = hx
            if m not in self._channel_params:
                entry_p = {
                    "visible": bool(vis_map[m]),
                    "color": hx,
                    "contrast_limits": ref_clims[m],
                    "contrast_limits_range": ref_clims[m],
                    "opacity": 1.0,
                    "gamma": 1.0,
                    "blending": "additive",
                    "interpolation2d": "nearest",
                }
                self._channel_params[m] = dict(entry_p)
                self._initial_channel_params[m] = dict(entry_p)
            else:
                if _normalize_clim_pair(self._channel_params[m].get("contrast_limits")) is None:
                    self._channel_params[m]["contrast_limits"] = ref_clims[m]
                if _normalize_clim_pair(self._channel_params[m].get("contrast_limits_range")) is None:
                    self._channel_params[m]["contrast_limits_range"] = self._channel_params[m]["contrast_limits"]
                if m not in self._initial_channel_params:
                    self._initial_channel_params[m] = dict(self._channel_params[m])

        # Build mosaic buffers with raw unscaled intensities
        channel_mosaics: Dict[str, np.ndarray] = {
            m: np.zeros((canvas_h, canvas_w), dtype=np.float32) for m in resolved_markers
        }
        split_mosaics: Dict[str, np.ndarray] = {}
        if norm_mode == GRID_MODE_MARKER_SPLIT:
            split_mosaics = {
                m: np.zeros((canvas_h, canvas_w), dtype=np.float32) for m in resolved_markers
            }

        self._raw_target_cyto_paths.clear()
        self._raw_target_nuclear_paths.clear()
        self._raw_neighbor_cyto_paths.clear()
        self._raw_neighbor_nuclear_paths.clear()
        self._raw_target_cyto_is_single.clear()
        self._raw_neighbor_cyto_is_single.clear()

        prev_tiles = list(self._tiles)
        prev_painted = dict(self._painted_tiles)
        new_painted: Dict[int, str] = {}

        frame_rects: List[np.ndarray] = []
        frame_labels: List[str] = []
        built_tiles: List[Dict[str, Any]] = []

        for local_i, t in enumerate(tiles_spec):
            r_pos = local_i // n_cols
            c_pos = local_i % n_cols
            y0 = top_pad + r_pos * (side + row_gap)
            x0 = c_pos * (side + col_gap)
            bbox = (y0, x0, y0 + side, x0 + side)

            rect = np.array(
                [
                    [float(y0) - 0.5, float(x0) - 0.5],
                    [float(y0) - 0.5, float(x0 + side) - 0.5],
                    [float(y0 + side) - 0.5, float(x0 + side) - 0.5],
                    [float(y0 + side) - 0.5, float(x0) - 0.5],
                ],
                dtype=np.float32,
            )
            frame_rects.append(rect)

            base_label = str(t["label"])
            if (
                was_active
                and local_i in prev_painted
                and local_i < len(prev_tiles)
                and self._same_tile_cell(prev_tiles[local_i], t)
            ):
                p_lbl = prev_painted[local_i]
                new_painted[local_i] = p_lbl
                eff_label = f"[{p_lbl}] {base_label}"
            else:
                eff_label = base_label
            frame_labels.append(eff_label)

            bundle = t["bundle"]
            if bundle is not None:
                patch_chw = bundle["patch_chw"]
                b_names = bundle["channel_names"]
                name_to_idx = {str(nm): i for i, nm in enumerate(b_names)}
                lower_to_idx = {str(nm).lower(): i for i, nm in enumerate(b_names)}

                if t["tile_type"] == "channel_split":
                    split_m = str(t["marker"])
                    ch_i = name_to_idx.get(split_m, lower_to_idx.get(split_m.lower()))
                    if ch_i is not None and ch_i < patch_chw.shape[0]:
                        self._place_channel_tile(split_mosaics[split_m], patch_chw[ch_i], y0, x0)
                else:
                    for m in resolved_markers:
                        ch_i = name_to_idx.get(m, lower_to_idx.get(m.lower()))
                        if ch_i is not None and ch_i < patch_chw.shape[0]:
                            self._place_channel_tile(channel_mosaics[m], patch_chw[ch_i], y0, x0)

                offset = np.array([[float(y0), float(x0)]], dtype=np.float32)
                has_nuc = bool(bundle.get("has_nuclear_mask"))
                t_cyto = bundle.get("target_cyto_polylines") or bundle.get("target_polylines") or []
                n_cyto = (
                    bundle.get("neighbor_cyto_polylines") or bundle.get("neighbor_polylines") or []
                )
                t_nuc = bundle.get("target_nuclear_polylines") or []
                n_nuc = bundle.get("neighbor_nuclear_polylines") or []

                if has_nuc:
                    for cnt in n_nuc:
                        self._raw_neighbor_nuclear_paths.append(
                            np.asarray(cnt, dtype=np.float32) + offset
                        )
                    for cnt in t_nuc:
                        self._raw_target_nuclear_paths.append(
                            np.asarray(cnt, dtype=np.float32) + offset
                        )
                    for cnt in n_cyto:
                        self._raw_neighbor_cyto_paths.append(
                            np.asarray(cnt, dtype=np.float32) + offset
                        )
                        self._raw_neighbor_cyto_is_single.append(False)
                    for cnt in t_cyto:
                        self._raw_target_cyto_paths.append(
                            np.asarray(cnt, dtype=np.float32) + offset
                        )
                        self._raw_target_cyto_is_single.append(False)
                else:
                    for cnt in n_cyto:
                        self._raw_neighbor_cyto_paths.append(
                            np.asarray(cnt, dtype=np.float32) + offset
                        )
                        self._raw_neighbor_cyto_is_single.append(True)
                    if t_cyto:
                        for cnt in t_cyto:
                            self._raw_target_cyto_paths.append(
                                np.asarray(cnt, dtype=np.float32) + offset
                            )
                            self._raw_target_cyto_is_single.append(True)
                    elif not n_cyto:
                        self._raw_target_cyto_paths.append(
                            self._build_reticle_polyline(
                                float(y0 + radius), float(x0 + radius), radius
                            )
                        )
                        self._raw_target_cyto_is_single.append(True)

            meta_out = {k: v for k, v in t.items() if k != "bundle"}
            meta_out["base_label"] = base_label
            meta_out["label"] = eff_label
            meta_out["bbox"] = bbox
            built_tiles.append(meta_out)

        self._painted_tiles = new_painted
        target_paths, neighbor_paths = self._build_styled_contour_paths()

        self._tiles = built_tiles
        if norm_mode == GRID_MODE_MARKER_SPLIT:
            self._active_tile_idx = 0 if built_tiles else None
        else:
            first_global = built_tiles[0]["global_index"] if built_tiles else 0
            desired_idx = max(0, min(int(active_row_pos) - first_global, len(built_tiles) - 1))
            self._active_tile_idx = desired_idx if built_tiles else None
        self._selected_tile_indices = (
            [self._active_tile_idx] if self._active_tile_idx is not None else []
        )

        # Decide whether existing layers can be updated in-place
        prev_family = "split" if self._active_mode == GRID_MODE_MARKER_SPLIT else "composite"
        cur_family = "split" if norm_mode == GRID_MODE_MARKER_SPLIT else "composite"
        layers_set = set(getattr(viewer, "layers", []))
        can_reuse = (
            was_active
            and prev_family == cur_family
            and list(self._channel_layers.keys()) == list(resolved_markers)
            and all(self._channel_layers.get(m) in layers_set for m in resolved_markers)
            and (
                cur_family != "split"
                or all(self._split_layers.get(m) in layers_set for m in resolved_markers)
            )
            and self._neighbor_contour_layer in layers_set
            and self._target_contour_layer in layers_set
            and self._tile_frame_layer in layers_set
        )

        frame_colors, frame_widths = self._compute_frame_styles()
        both_hidden = (
            self.nuclear_contour_style == "Hidden" and self.cyto_contour_style == "Hidden"
        )
        tgt_w = float(self.target_contour_width)
        tgt_vis = bool(self.show_target_contours) and tgt_w > 0.0 and not both_hidden
        nb_w = float(self.neighbor_contour_width)
        nb_vis = bool(self.show_neighbor_contours) and nb_w > 0.0 and not both_hidden

        prev_sync = self._syncing_channel_params
        self._syncing_channel_params = True
        try:
            if can_reuse:
                for m in resolved_markers:
                    ch_lyr = self._channel_layers[m]
                    ch_lyr.data = channel_mosaics[m]
                    if isinstance(getattr(ch_lyr, "metadata", None), dict):
                        ch_lyr.metadata["patch_grid_mode"] = norm_mode
                    if norm_mode == GRID_MODE_MARKER_SPLIT:
                        s_lyr = self._split_layers[m]
                        s_lyr.data = split_mosaics[m]
                        if isinstance(getattr(s_lyr, "metadata", None), dict):
                            s_lyr.metadata["patch_grid_mode"] = norm_mode

                self._update_path_shapes_in_place(
                    self._neighbor_contour_layer,
                    neighbor_paths,
                    self.neighbor_color,
                    nb_w,
                    nb_vis,
                )
                self._update_path_shapes_in_place(
                    self._target_contour_layer,
                    target_paths,
                    self.target_color,
                    tgt_w,
                    tgt_vis,
                )
                self._update_tile_frames_in_place(
                    self._tile_frame_layer,
                    frame_rects,
                    frame_labels,
                    frame_colors,
                    frame_widths,
                )
                self._bind_legend_to_grid_layers(resolved_markers, marker_hexes)
            else:
                if was_active:
                    self._remove_patch_grid_layers(viewer)

                first_channel_layer: Optional[Any] = None
                for m in resolved_markers:
                    p = self._channel_params[m]
                    lo_r, hi_r = p["contrast_limits"]
                    lyr = viewer.add_image(
                        channel_mosaics[m],
                        name=m,
                        colormap=_to_napari_colormap(p["color"], m),
                        contrast_limits=[float(lo_r), float(hi_r)],
                        opacity=float(p.get("opacity", 1.0)),
                        gamma=float(p.get("gamma", 1.0)),
                        blending=str(p.get("blending", "additive")),
                        interpolation2d=str(p.get("interpolation2d", "nearest")),
                        scale=(1.0, 1.0),
                        visible=bool(p["visible"]),
                        metadata={
                            "marker": m,
                            "base_name": m,
                            "layer_type": "channel",
                            "patch_grid_layer": True,
                            "patch_grid_mode": norm_mode,
                        },
                    )
                    self._patch_layers.append(lyr)
                    self._channel_layers[m] = lyr
                    if first_channel_layer is None:
                        first_channel_layer = lyr
                    self._bind_grid_layer_events(m, lyr, is_split=False)

                if norm_mode == GRID_MODE_MARKER_SPLIT:
                    for m in resolved_markers:
                        p = self._channel_params[m]
                        lo_r, hi_r = p["contrast_limits"]
                        split_name = f"Patch Grid - Split {m}"
                        s_lyr = viewer.add_image(
                            split_mosaics[m],
                            name=split_name,
                            colormap=_to_napari_colormap(p["color"], m),
                            contrast_limits=[float(lo_r), float(hi_r)],
                            opacity=float(p.get("opacity", 1.0)),
                            gamma=float(p.get("gamma", 1.0)),
                            blending=str(p.get("blending", "additive")),
                            interpolation2d=str(p.get("interpolation2d", "nearest")),
                            scale=(1.0, 1.0),
                            visible=True,
                            metadata={
                                "split_marker": m,
                                "base_name": split_name,
                                "layer_type": "patch_split_channel",
                                "patch_grid_layer": True,
                                "patch_grid_mode": norm_mode,
                            },
                        )
                        self._patch_layers.append(s_lyr)
                        self._split_layers[m] = s_lyr
                        self._bind_grid_layer_events(m, s_lyr, is_split=True)

                nb_lyr = viewer.add_shapes(
                    neighbor_paths,
                    shape_type="path",
                    name="Patch Grid - Neighbor Contours",
                    edge_color=self.neighbor_color,
                    edge_width=max(0.1, nb_w) if nb_vis else 1.0,
                    face_color="transparent",
                    scale=(1.0, 1.0),
                    visible=nb_vis,
                    metadata={
                        "layer_type": "patch_grid_contour",
                        "base_name": "Patch Grid - Neighbor Contours",
                        "patch_grid_layer": True,
                    },
                )
                self._set_shapes_pan_zoom(nb_lyr)
                self._patch_layers.append(nb_lyr)
                self._neighbor_contour_layer = nb_lyr

                tgt_lyr = viewer.add_shapes(
                    target_paths,
                    shape_type="path",
                    name="Patch Grid - Target Contours",
                    edge_color=self.target_color,
                    edge_width=max(0.1, tgt_w) if tgt_vis else 1.0,
                    face_color="transparent",
                    scale=(1.0, 1.0),
                    visible=tgt_vis,
                    metadata={
                        "layer_type": "patch_grid_contour",
                        "base_name": "Patch Grid - Target Contours",
                        "patch_grid_layer": True,
                    },
                )
                self._set_shapes_pan_zoom(tgt_lyr)
                self._patch_layers.append(tgt_lyr)
                self._target_contour_layer = tgt_lyr

                frame_lyr = self._create_tile_frame_layer(
                    viewer, frame_rects, frame_labels, frame_colors, frame_widths
                )
                self._set_shapes_pan_zoom(frame_lyr)
                self._patch_layers.append(frame_lyr)
                self._tile_frame_layer = frame_lyr

                self._bind_legend_to_grid_layers(resolved_markers, marker_hexes)

                if first_channel_layer is not None and hasattr(viewer.layers, "selection"):
                    try:
                        viewer.layers.selection.active = first_channel_layer
                    except Exception:
                        pass
        finally:
            self._syncing_channel_params = prev_sync

        self._install_mouse_callback(viewer)
        self._is_active = True
        self._active_mode = norm_mode
        self._active_title = str(title or norm_mode)

        # Static camera lock: fit ONLY on first entry or explicit reset_camera=True
        if (not was_active) or bool(reset_camera):
            self.fit_to_grid()
        elif cam is not None:
            try:
                if prev_center is not None:
                    cam.center = prev_center
                if prev_zoom is not None:
                    cam.zoom = float(prev_zoom)
            except Exception:
                pass

        self._refresh_canvas_legend()
        hud = self._ensure_hud(viewer)
        if hud is not None:
            try:
                hud.set_review_mode(self.hud_review_mode)
                if self.show_hud:
                    hud.show()
                    hud.reposition()
                    hud.raise_()
                else:
                    hud.hide()
            except RuntimeError:
                self.hud = None
        status = f"Canvas Grid ({norm_mode}): {len(built_tiles)} tiles ({n_rows}x{n_cols})."
        self.gridStateChanged.emit(True, status)
        return True

    @staticmethod
    def _same_tile_cell(tile_a: Mapping[str, Any], tile_b: Mapping[str, Any]) -> bool:
        if tile_a.get("tile_type") != tile_b.get("tile_type"):
            return False
        if tile_a.get("tile_type") != "cell":
            return False
        row_a = tile_a.get("row") or {}
        row_b = tile_b.get("row") or {}
        df_a = row_a.get("_studio_df_idx")
        df_b = row_b.get("_studio_df_idx")
        if df_a is not None and df_b is not None:
            return df_a == df_b
        return (
            tile_a.get("sample") == tile_b.get("sample")
            and tile_a.get("cell_id") == tile_b.get("cell_id")
            and tile_a.get("global_index") == tile_b.get("global_index")
        )

    @staticmethod
    def _set_shapes_pan_zoom(layer: Any) -> None:
        if layer is not None and hasattr(layer, "mode"):
            try:
                layer.mode = "pan_zoom"
            except Exception:
                pass

    def _compute_frame_styles(self) -> Tuple[List[str], List[float]]:
        colors: List[str] = []
        widths: List[float] = []
        multi_set = set(self._selected_tile_indices)
        for idx in range(len(self._tiles)):
            if idx in self._painted_tiles:
                colors.append(_PAINTED_FRAME_HEX)
                widths.append(2.6)
            elif idx == self._active_tile_idx:
                colors.append(_ACTIVE_FRAME_HEX)
                widths.append(2.6)
            elif idx in multi_set:
                colors.append(_MULTI_FRAME_HEX)
                widths.append(2.2)
            else:
                colors.append(_INACTIVE_FRAME_HEX)
                widths.append(1.0)
        return colors, widths

    def _refresh_tile_frame_styles(self) -> None:
        frame_lyr = self._tile_frame_layer
        viewer = getattr(self.ctx, "viewer", None) if self.ctx is not None else None
        layers_set = set(getattr(viewer, "layers", [])) if viewer is not None else set()
        if frame_lyr is not None and (not layers_set or frame_lyr in layers_set) and self._tiles:
            colors, widths = self._compute_frame_styles()
            labels: List[str] = []
            for idx, tile in enumerate(self._tiles):
                base = str(tile.get("base_label", tile.get("label", "")))
                if idx in self._painted_tiles:
                    lbl = f"[{self._painted_tiles[idx]}] {base}"
                else:
                    lbl = base
                tile["label"] = lbl
                labels.append(lbl)
            try:
                frame_lyr.edge_color = colors
                frame_lyr.edge_width = widths
                frame_lyr.features = {"tile_label": labels}
                if hasattr(frame_lyr, "text") and hasattr(frame_lyr.text, "refresh"):
                    frame_lyr.text.refresh(frame_lyr.features)
            except Exception:
                try:
                    if hasattr(frame_lyr, "text"):
                        frame_lyr.text.string = labels
                except Exception:
                    pass

    @staticmethod
    def _create_tile_frame_layer(
        viewer: Any,
        frame_rects: List[np.ndarray],
        frame_labels: List[str],
        frame_colors: List[str],
        frame_widths: List[float],
    ) -> Any:
        common_kwargs: Dict[str, Any] = {
            "shape_type": "rectangle",
            "name": "Patch Grid - Tile Frames",
            "edge_color": frame_colors if frame_rects else _INACTIVE_FRAME_HEX,
            "edge_width": frame_widths if frame_rects else 1.0,
            "face_color": "transparent",
            "scale": (1.0, 1.0),
            "metadata": {
                "layer_type": "patch_grid_frame",
                "base_name": "Patch Grid - Tile Frames",
                "patch_grid_layer": True,
            },
        }
        try:
            return viewer.add_shapes(
                frame_rects,
                features={"tile_label": frame_labels},
                text={
                    "string": "{tile_label}",
                    "size": 9,
                    "color": "#F0F2F5",
                    "anchor": "upper_left",
                    "translation": [-4.0, 2.0],
                },
                **common_kwargs,
            )
        except Exception:
            try:
                return viewer.add_shapes(
                    frame_rects,
                    text={"string": frame_labels, "size": 9, "color": "#F0F2F5"},
                    **common_kwargs,
                )
            except Exception:
                return viewer.add_shapes(frame_rects, **common_kwargs)

    # Tile Selection

    def selected_tile_rows(self) -> List[Dict[str, Any]]:
        """Return shallow copies of row dicts for all currently selected tiles."""
        out: List[Dict[str, Any]] = []
        for idx in self._selected_tile_indices:
            if 0 <= idx < len(self._tiles):
                row = self._tiles[idx].get("row")
                if isinstance(row, Mapping):
                    out.append(dict(row))
        return out

    def clear_multi_selection(self) -> None:
        """Collapse multi-tile selection back to the primary active tile."""
        if self._active_tile_idx is not None and 0 <= self._active_tile_idx < len(self._tiles):
            self._selected_tile_indices = [self._active_tile_idx]
        else:
            self._selected_tile_indices = []
        self._refresh_tile_frame_styles()
        if self.on_multi_tiles_selected is not None:
            try:
                self.on_multi_tiles_selected(
                    list(self._selected_tile_indices), self.selected_tile_rows()
                )
            except Exception:
                pass

    def tile_index_at(self, y: float, x: float) -> Optional[int]:
        """Return the tile index covering canvas ``(y, x)``, or ``None``."""
        for idx, t in enumerate(self._tiles):
            y0, x0, y1, x1 = t["bbox"]
            if (y0 - 0.5) <= y <= (y1 - 0.5) and (x0 - 0.5) <= x <= (x1 - 0.5):
                return idx
        return None

    def _resolve_paint_label(self, tile_row: Mapping[str, Any], label: Optional[str] = None) -> str:
        eff = str(label or "").strip()
        if not eff:
            eff = str(self.paint_phenotype or "").strip()
        if not eff and self.hud is not None:
            try:
                eff = self.hud.combo_hud_phenotype.currentText().strip()
            except RuntimeError:
                pass
        if not eff and self._available_phenotypes:
            eff = self._available_phenotypes[0]
        if not eff:
            eff = _clean_str(tile_row.get("candidate_label")) or "Unassigned"
        return eff

    def paint_tile_index(
        self,
        tile_idx: int,
        label: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Paint a cell tile with *label*, highlight it green, and fire ``paint_tile``."""
        idx = int(tile_idx)
        if not (0 <= idx < len(self._tiles)):
            return None
        tile = self._tiles[idx]
        if tile.get("tile_type", "cell") != "cell":
            return None
        tile_row = dict(tile.get("row") or {})
        eff_label = self._resolve_paint_label(tile_row, label=label)
        self._painted_tiles[idx] = eff_label
        self._refresh_tile_frame_styles()
        self._emit_review_action(
            "paint_tile",
            {
                "tile_index": idx,
                "rows": [tile_row],
                "label": eff_label,
            },
        )
        return dict(self._tiles[idx])

    def _resolve_menu_phenotypes(self, tile_row: Mapping[str, Any]) -> List[str]:
        candidates: List[str] = list(self._available_phenotypes)
        for key in ("candidate_label", "ensemble_label", "human_label"):
            val = _clean_str(tile_row.get(key))
            if val and val not in candidates:
                candidates.append(val)
        if "Unassigned" not in candidates:
            candidates.append("Unassigned")
        return list(dict.fromkeys(c for c in candidates if c))

    def build_tile_context_menu(self, tile_idx: int) -> Optional[QMenu]:
        """Build (without executing) a right-click context ``QMenu`` for *tile_idx*."""
        idx = int(tile_idx)
        if not (0 <= idx < len(self._tiles)):
            return None

        if idx in self._selected_tile_indices and len(self._selected_tile_indices) > 1:
            target_indices = list(self._selected_tile_indices)
        else:
            target_indices = [idx]

        target_rows = [
            dict(self._tiles[i]["row"])
            for i in target_indices
            if 0 <= i < len(self._tiles) and isinstance(self._tiles[i].get("row"), Mapping)
        ]
        tile_row = dict(self._tiles[idx].get("row") or {})

        # Leave popup QMenu unparented so Qt does not polish or propagate popup
        # layout events through the HUD or underlying QOpenGLWidget hierarchy.
        menu = QMenu()
        menu.setStyleSheet(_CTX_MENU_QSS)

        act_accept = menu.addAction("Accept Tile(s)")
        act_accept.triggered.connect(
            lambda _c=False, idxs=list(target_indices), rows=list(target_rows): (
                self._emit_review_action(
                    "accept_tiles", {"tile_indices": idxs, "rows": rows}
                )
            )
        )

        act_rup = menu.addAction("Assign Runner-Up")
        act_rup.triggered.connect(
            lambda _c=False, idxs=list(target_indices), rows=list(target_rows): (
                self._emit_review_action(
                    "runner_up_tiles", {"tile_indices": idxs, "rows": rows}
                )
            )
        )

        act_unassigned = menu.addAction("Mark Tile(s) Unassigned")
        act_unassigned.triggered.connect(
            lambda _c=False, idxs=list(target_indices), rows=list(target_rows): (
                self._emit_review_action(
                    "unassigned_tiles", {"tile_indices": idxs, "rows": rows}
                )
            )
        )

        sub_pheno = menu.addMenu("Assign Phenotype")
        sub_pheno.setStyleSheet(_CTX_MENU_QSS)
        for lbl in self._resolve_menu_phenotypes(tile_row):
            act_lbl = sub_pheno.addAction(lbl)
            act_lbl.triggered.connect(
                lambda _c=False, ph=lbl, idxs=list(target_indices), rows=list(target_rows): (
                    self._emit_review_action(
                        "custom_tiles", {"tile_indices": idxs, "rows": rows, "label": ph}
                    )
                )
            )

        menu.addSeparator()
        act_cluster = menu.addAction("Accept Whole Cluster")
        act_cluster.triggered.connect(
            lambda _c=False, i=idx, r=dict(tile_row): self._emit_review_action(
                "accept_cluster", {"tile_index": i, "row": r}
            )
        )

        menu.addSeparator()
        act_focus = menu.addAction("Focus Defining Channels")
        act_focus.triggered.connect(
            lambda _c=False, i=idx, r=dict(tile_row): self._emit_review_action(
                "focus_channels", {"tile_index": i, "row": r}
            )
        )

        act_locate = menu.addAction("Locate Cell on Slide")
        act_locate.triggered.connect(
            lambda _c=False, i=idx, r=dict(tile_row): self._emit_review_action(
                "locate_tile", {"tile_index": i, "row": r}
            )
        )
        return menu

    def _on_viewer_mouse_click(self, event: Any, y: float, x: float) -> Optional[Dict[str, Any]]:
        """Dispatch a resolved canvas click for paint mode or tile selection."""
        if self.paint_mode_enabled:
            idx = self.tile_index_at(y, x)
            if idx is not None and self._tiles[idx].get("tile_type", "cell") == "cell":
                return self.paint_tile_index(idx)
        toggle_multi = _has_multi_select_modifier(event)
        return self.select_tile_at(y, x, toggle_multi=toggle_multi)

    def _on_canvas_mouse_drag(self, viewer: Any, event: Any):
        """Napari mouse-drag generator detecting left-click select/paint and right-click menus."""
        if not self._is_active:
            return
        btn = getattr(event, "button", 1)
        if btn is not None and btn not in (1, 2):
            return
        has_pos = getattr(event, "pos", None) is not None
        start_px = tuple(float(x) for x in event.pos[:2]) if has_pos else (0.0, 0.0)
        start_data = getattr(event, "position", None)
        yield
        while getattr(event, "type", None) == "mouse_move":
            yield
        end_pos_attr = getattr(event, "pos", None)
        end_data = getattr(event, "position", None) or start_data
        if end_data is None or len(end_data) < 2:
            return
        if has_pos and end_pos_attr is not None:
            end_px = tuple(float(x) for x in end_pos_attr[:2])
            if float(np.hypot(end_px[0] - start_px[0], end_px[1] - start_px[1])) > 6.0:
                return
        elif start_data is not None and len(start_data) >= 2:
            dy = float(end_data[-2]) - float(start_data[-2])
            dx = float(end_data[-1]) - float(start_data[-1])
            if float(np.hypot(dy, dx)) > 6.0:
                return
        y_val, x_val = float(end_data[-2]), float(end_data[-1])
        if btn == 2:
            idx = self.tile_index_at(y_val, x_val)
            if idx is not None:
                menu = self.build_tile_context_menu(idx)
                if menu is not None:
                    try:
                        menu.exec(QCursor.pos())
                    finally:
                        menu.close()
                        menu.deleteLater()
            return
        self._on_viewer_mouse_click(event, y_val, x_val)

    def _install_mouse_callback(self, viewer: Any) -> None:
        cbs = getattr(viewer, "mouse_drag_callbacks", None)
        if cbs is None:
            return
        if self._mouse_cb is None:
            self._mouse_cb = self._on_canvas_mouse_drag
        if self._mouse_cb not in cbs:
            cbs.append(self._mouse_cb)

    def _uninstall_mouse_callback(self, viewer: Any) -> None:
        cbs = getattr(viewer, "mouse_drag_callbacks", None)
        if cbs is not None and self._mouse_cb is not None and self._mouse_cb in cbs:
            try:
                cbs.remove(self._mouse_cb)
            except Exception:
                pass

    def select_tile_index(
        self,
        tile_idx: int,
        *,
        toggle_multi: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Highlight *tile_idx* (or toggle in multi-selection) and emit selection signals."""
        idx = int(tile_idx)
        if not (0 <= idx < len(self._tiles)):
            return None

        had_multi = len(self._selected_tile_indices) > 1
        primary_changed = False

        if not toggle_multi:
            self._active_tile_idx = idx
            self._selected_tile_indices = [idx]
            primary_changed = True
        else:
            if idx in self._selected_tile_indices:
                if len(self._selected_tile_indices) > 1:
                    self._selected_tile_indices.remove(idx)
                    if self._active_tile_idx == idx:
                        self._active_tile_idx = self._selected_tile_indices[-1]
                        primary_changed = True
            else:
                if (
                    self._active_tile_idx is not None
                    and 0 <= self._active_tile_idx < len(self._tiles)
                    and self._active_tile_idx not in self._selected_tile_indices
                ):
                    self._selected_tile_indices.append(self._active_tile_idx)
                self._selected_tile_indices.append(idx)
                if self._active_tile_idx is None:
                    self._active_tile_idx = idx
                    primary_changed = True

        self._refresh_tile_frame_styles()
        primary_idx = self._active_tile_idx if self._active_tile_idx is not None else idx
        meta = dict(self._tiles[primary_idx])

        if primary_changed:
            self.tileSelected.emit(meta)

        if (toggle_multi or had_multi) and self.on_multi_tiles_selected is not None:
            try:
                self.on_multi_tiles_selected(
                    list(self._selected_tile_indices), self.selected_tile_rows()
                )
            except Exception:
                pass
        return meta

    def select_tile_at(
        self,
        y: float,
        x: float,
        *,
        toggle_multi: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Map canvas ``(y, x)`` coordinates to a tile and select it."""
        for idx, t in enumerate(self._tiles):
            y0, x0, y1, x1 = t["bbox"]
            if (y0 - 0.5) <= y <= (y1 - 0.5) and (x0 - 0.5) <= x <= (x1 - 0.5):
                return self.select_tile_index(idx, toggle_multi=toggle_multi)
        return None

    # Exit

    def exit_grid(self) -> bool:
        """Remove patch-grid layers and restore slide visibility while keeping synced channel params."""
        if not self._is_active:
            return False

        viewer = getattr(self.ctx, "viewer", None) if self.ctx is not None else None
        self._restoring_snapshot = True
        try:
            self._disconnect_legend_signals()
            self._clear_orig_vis_guards()

            # Flush two-way synced non-visibility params onto whole-slide layers before exit
            for m, params in self._channel_params.items():
                self._persist_channel_params_to_ctx_and_slides(m, params, sync_slide_layers=True)

            if viewer is not None:
                self._uninstall_mouse_callback(viewer)
                self._remove_patch_grid_layers(viewer)

                layers_set = set(getattr(viewer, "layers", []))
                lw = getattr(self.ctx, "legend_widget", None) if self.ctx is not None else None
                prev_ch_sync = getattr(lw, "_syncing_channel_vis", False) if lw is not None else False
                prev_seg_sync = getattr(lw, "_syncing_seg_vis", False) if lw is not None else False
                if lw is not None:
                    if hasattr(lw, "_syncing_channel_vis"):
                        lw._syncing_channel_vis = True
                    if hasattr(lw, "_syncing_seg_vis"):
                        lw._syncing_seg_vis = True
                try:
                    for lyr, was_vis in self._orig_layer_visibility:
                        if lyr in layers_set and hasattr(lyr, "visible"):
                            try:
                                lyr.visible = bool(was_vis)
                            except Exception:
                                pass
                finally:
                    if lw is not None:
                        if hasattr(lw, "_syncing_channel_vis"):
                            lw._syncing_channel_vis = prev_ch_sync
                        if hasattr(lw, "_syncing_seg_vis"):
                            lw._syncing_seg_vis = prev_seg_sync

                self._restore_legend_to_original(viewer)

                grid_obj = getattr(viewer, "grid", None)
                if grid_obj is not None:
                    try:
                        grid_obj.enabled = bool(self._orig_grid_enabled)
                    except Exception:
                        pass

                cam = getattr(viewer, "camera", None)
                if cam is not None:
                    try:
                        if self._orig_camera_center is not None:
                            cam.center = self._orig_camera_center
                        if self._orig_camera_zoom is not None:
                            cam.zoom = float(self._orig_camera_zoom)
                    except Exception:
                        pass

            if self.hud is not None:
                try:
                    self.hud.btn_hud_paint.blockSignals(True)
                    self.hud.btn_hud_paint.setChecked(False)
                    self.hud.btn_hud_paint.blockSignals(False)
                    self.hud.hide()
                except RuntimeError:
                    self.hud = None

            self._tiles.clear()
            self._painted_tiles.clear()
            self.paint_mode_enabled = False
            self._raw_target_cyto_paths.clear()
            self._raw_target_nuclear_paths.clear()
            self._raw_neighbor_cyto_paths.clear()
            self._raw_neighbor_nuclear_paths.clear()
            self._raw_target_cyto_is_single.clear()
            self._raw_neighbor_cyto_is_single.clear()
            self._active_tile_idx = None
            self._selected_tile_indices.clear()
            self._active_mode = ""
            self._active_title = ""
            self._canvas_shape = (0, 0)
            self._last_layout_signature = None
            self._orig_layer_visibility.clear()
            self._orig_channel_meta.clear()
            self._slide_channel_layers.clear()
            self._channel_params.clear()
            self._initial_channel_params.clear()
            self._orig_legend_snapshot.clear()
            self._orig_added_legend_entries = None
            self._is_active = False

            self._refresh_canvas_legend()
            self.gridStateChanged.emit(False, "Returned to slide view.")
            return True
        finally:
            self._restoring_snapshot = False


__all__ = [
    "CANVAS_GRID_MODES",
    "CONTOUR_LINE_STYLES",
    "CanvasPatchGridController",
    "CanvasPatchReviewHUD",
    "GRID_MODE_ALL_CLUSTERS",
    "GRID_MODE_MARKER_SPLIT",
    "GRID_MODE_SELECTED_CLUSTER",
    "style_contour_polylines",
]
