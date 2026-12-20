"""Layer visibility and color legend widget using the unified IRIS dark theme.

- Supports many-to-many user channel groups, search, active filtering, and solo toggles
- Provides 2-tier global + collapsible per-sample segmentation mask rows
"""
from __future__ import annotations

import re
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import matplotlib.colors as mcolors
import numpy as np
from napari.utils.colormaps import Colormap
from qtpy.QtCore import QEvent, QSize, Qt, Signal
from qtpy.QtGui import QColor, QFontMetrics, QPainter, QPalette
from qtpy.QtWidgets import (
    QAction,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QCompleter,
    QDialog,
    QDoubleSpinBox,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

import iris_common.widgets.theme as _theme_mod
from iris_viewer.core.layers import (
    get_layer_base_name,
    get_layer_metadata,
    get_layer_type,
    get_viewer_layer_index,
    hex_to_rgba_tuple,
    is_consolidated_centroid_layer,
    is_phenotype_labels_layer,
    refresh_consolidated_centroid_layer,
    update_phenotype_labels_colormap,
)
from iris_viewer.widgets.styles import (
    BUTTON_CTA,
    BUTTON_SECONDARY,
    COLOR_CARD_BG,
    COLOR_CARD_BORDER,
    COLOR_MUTED,
    COLOR_PRIMARY,
    DEFAULT_CELLTYPE_PALETTE,
    DIALOG_DARK_THEME,
    SECTION_TITLE_STYLE,
    SHARED_DARK_THEME,
    create_section_card,
)


def _qt_flag_int(*flags: Any) -> int:
    """Combine Qt flags or enums into an integer across PyQt5, PyQt6, and PySide."""
    total = 0
    for flag in flags:
        total |= int(getattr(flag, "value", flag))
    return total

_CHEVRON_COLLAPSED = "\u25b8"
_CHEVRON_EXPANDED = "\u25be"

_TRISTATE_CHECKBOX_STYLE = """
    QCheckBox {
        spacing: 0px;
        margin: 0px;
        padding: 0px;
    }
    QCheckBox::indicator:indeterminate {
        border: 1px solid #4B82B5;
        background-color: #2A4B6E;
        border-radius: 3px;
    }
"""

_FILTER_TOGGLE_STYLE = """
    QPushButton {
        background-color: #2A2E39;
        color: #C8D0DC;
        border: 1px solid #4B5364;
        border-radius: 4px;
        padding: 2px 7px;
        font-size: 11px;
        font-weight: bold;
    }
    QPushButton:hover {
        background-color: #343A48;
        color: #FFFFFF;
    }
    QPushButton:checked {
        background-color: #3A6A9A;
        color: #FFFFFF;
        border: 1px solid #5B9BD5;
    }
"""

_COMPACT_LEGEND_BTN_STYLE = """
    QPushButton {
        background-color: #2D333F;
        color: #E0E0E0;
        font-weight: bold;
        border-radius: 4px;
        padding: 2px 6px;
        font-size: 11px;
        border: 1px solid #444C5C;
    }
    QPushButton:hover {
        background-color: #3D4454;
    }
    QPushButton:disabled {
        background-color: #2A3A4A;
        color: #777777;
        border-color: #3c4352;
    }
"""

_COMPACT_ICON_BTN_STYLE = f"""
    QPushButton {{
        background-color: transparent;
        color: {COLOR_MUTED};
        border: none;
        border-radius: 3px;
        padding: 0px 2px;
        font-size: 13px;
        font-weight: bold;
    }}
    QPushButton:hover {{
        background-color: #323744;
        color: #FFFFFF;
    }}
"""

_REMOVE_BTN_STYLE = """
    QPushButton {
        background-color: transparent;
        color: #6E7787;
        border: none;
        border-radius: 3px;
        padding: 0px;
        font-size: 13px;
        font-weight: bold;
    }
    QPushButton:hover {
        background-color: rgba(255, 69, 58, 0.18);
        color: #FF6B6B;
    }
"""

_GROUP_CONTAINER_STYLE = f"""
    QFrame#LegendSubGroup {{
        background-color: {COLOR_CARD_BG};
        border: 1px solid {COLOR_CARD_BORDER};
        border-radius: 6px;
    }}
"""

_MASK_QUICKBAR_STYLE = f"""
    QFrame#MaskQuickBar {{
        background-color: {COLOR_CARD_BG};
        border: 1px solid {COLOR_CARD_BORDER};
        border-radius: 6px;
    }}
"""

_VIEW_QUICKBAR_STYLE = f"""
    QFrame#LegendViewQuickBar {{
        background-color: {COLOR_CARD_BG};
        border: 1px solid {COLOR_CARD_BORDER};
        border-radius: 6px;
    }}
"""


def _state_matches(raw_state: Any, target: Qt.CheckState) -> bool:
    """Compare Qt stateChanged integer or CheckState safely across Qt5/Qt6."""
    target_val = getattr(target, "value", target)
    raw_val = getattr(raw_state, "value", raw_state)
    return raw_val == target_val


def _unique_ordered(items: Sequence[str]) -> List[str]:
    """Return unique stripped non-empty strings while preserving order."""
    seen: set[str] = set()
    out: List[str] = []
    for item in items:
        clean = str(item or "").strip()
        if clean and clean not in seen:
            seen.add(clean)
            out.append(clean)
    return out


def _clear_layout(layout: QVBoxLayout) -> None:
    """Detach and schedule deletion for all child widgets and nested layouts."""
    while layout.count():
        child = layout.takeAt(0)
        w = child.widget()
        if w is not None:
            w.hide()
            w.setParent(None)
            w.deleteLater()
        elif child.layout() is not None:
            _clear_layout(child.layout())


def _is_spatial_overlay_layer(layer: Any) -> bool:
    """Return True when *layer* carries IRIS overlay or colorbar metadata."""
    if layer is None:
        return False
    meta = getattr(layer, "metadata", None)
    return isinstance(meta, dict) and bool(
        meta.get("_iris_overlay")
        or meta.get("layer_type") == "spatial_overlay"
        or isinstance(meta.get("_iris_colorbar_spec"), dict)
    )


def _is_labels_seg_layer(layer: Any) -> bool:
    """Return True when *layer* behaves as a segmentation Labels layer."""
    if layer is None:
        return False
    meta = getattr(layer, "metadata", None)
    if isinstance(meta, dict) and (
        meta.get("iris_neighborhood_overlay")
        or meta.get("analyzer_tab")
        or meta.get("_iris_overlay")
        or isinstance(meta.get("_iris_colorbar_spec"), dict)
    ):
        return False
    l_type = get_layer_type(layer)
    if l_type in (
        "bounds",
        "tissue_boundary",
        "centroids",
        "channel",
        "phenotype",
        "disagreement",
        "disagreement_method_overlay",
        "disagreement_isolation",
        "niche",
        "niches",
        "spatial_overlay",
    ):
        return False
    return (
        hasattr(layer, "contour")
        or type(layer).__name__ == "Labels"
        or l_type == "segmentation"
    )


def _is_points_layer(layer: Any) -> bool:
    """Return True when *layer* is a Napari Points layer (or centroid phenotype mock)."""
    if layer is None:
        return False
    try:
        from napari.layers import Points

        if isinstance(layer, Points):
            return True
    except ImportError:
        pass
    if type(layer).__name__ == "Points" or getattr(layer, "layer_type", None) == "points":
        return True
    meta = getattr(layer, "metadata", None)
    if isinstance(meta, dict) and meta.get("representation") == "centroid":
        return True
    return bool(
        hasattr(layer, "face_color")
        and not hasattr(layer, "colormap")
        and not hasattr(layer, "shape_type")
    )


def _resolve_seg_global_name(layer: Any, name: str) -> str:
    """Map per-sample Bounds/Boundary or layer names to consolidated Tier 1 keys."""
    if name.startswith("Bounds - ") or name == "Bounds":
        return "Sample Bounds"
    if name.startswith("Boundary - ") or name == "Tissue Boundary":
        return "Tissue Boundaries"
    if layer is not None:
        l_type = get_layer_type(layer)
        if l_type == "bounds":
            return "Sample Bounds"
        if l_type == "tissue_boundary":
            return "Tissue Boundaries"
        meta_base = get_layer_metadata(layer, "base_name")
        if meta_base:
            return str(meta_base).strip()
    return name


def _resolve_seg_sample_info(layer: Any, name: str) -> Tuple[Optional[str], str]:
    """Return ``(sample_name, tier2_display_name)`` for segmentation/ref layers."""
    meta_sample = get_layer_metadata(layer, "sample_name") if layer is not None else None
    sample_name = str(meta_sample).strip() if meta_sample else None

    if name.startswith("Bounds - ") or (
        layer is not None and get_layer_type(layer) == "bounds"
    ):
        if not sample_name and name.startswith("Bounds - "):
            suffix = name[len("Bounds - "):].strip()
            sample_name = suffix or None
        return sample_name, "Bounds"

    if name.startswith("Boundary - ") or (
        layer is not None and get_layer_type(layer) == "tissue_boundary"
    ):
        if not sample_name and name.startswith("Boundary - "):
            suffix = name[len("Boundary - "):].strip()
            sample_name = suffix or None
        return sample_name, "Tissue Boundary"

    display = (
        get_layer_metadata(layer, "base_name") if layer is not None else None
    ) or name
    return sample_name, str(display).strip()


_PROTECTED_LEGEND_TYPES = frozenset({"channel", "bounds"})
_PROTECTED_LEGEND_NAMES = frozenset({"Sample Bounds", "Bounds"})
_QC_AND_BOUNDARY_TYPES = frozenset(
    {
        "tissue_boundary",
        "annotated_regions",
        "artifact_exclusion",
        "artifact_annotations",
    }
)
_QC_AND_BOUNDARY_NAMES = frozenset(
    {
        "Tissue Boundaries",
        "Tissue Boundary",
        "Annotated Regions Mask",
        "Artifact Exclusion Mask",
        "Artifact QC Annotations",
        "Density Inclusion ROIs",
        "Density Exclusion Holes",
    }
)


def _matches_layer_target(
    layer: Any = None,
    name: str = "",
    layer_type: str = "",
    *,
    target_types: frozenset[str],
    exact_names: frozenset[str],
    prefixes: Tuple[str, ...] = (),
) -> bool:
    """Return True when *layer*, *name*, or *layer_type* matches the supplied criteria."""
    lt = str(layer_type or "").strip().lower()
    if lt in target_types:
        return True
    if layer is not None and get_layer_type(layer) in target_types:
        return True

    candidates = [str(name or "").strip()]
    if layer is not None:
        candidates.append(str(getattr(layer, "name", "") or "").strip())
        candidates.append(get_layer_base_name(layer))
    for cand in candidates:
        if not cand:
            continue
        if cand in exact_names or (prefixes and cand.startswith(prefixes)):
            return True
    return False


def _is_protected_legend_target(
    layer: Any = None,
    name: str = "",
    layer_type: str = "",
) -> bool:
    """Return True for raw Channels and Sample Bounds that must never be removable."""
    return _matches_layer_target(
        layer,
        name,
        layer_type,
        target_types=_PROTECTED_LEGEND_TYPES,
        exact_names=_PROTECTED_LEGEND_NAMES,
        prefixes=("Bounds - ",),
    )


def _is_boundary_or_qc_target(
    layer: Any = None,
    name: str = "",
    layer_type: str = "",
) -> bool:
    """Return True for Tissue Boundaries, Artifact QC, and Density ROI layers."""
    return _matches_layer_target(
        layer,
        name,
        layer_type,
        target_types=_QC_AND_BOUNDARY_TYPES,
        exact_names=_QC_AND_BOUNDARY_NAMES,
        prefixes=("Boundary - ", "Annotated Regions Mask", "Artifact Exclusion Mask", "Artifact QC"),
    )


def _is_roi_preview_target(
    layer: Any = None,
    name: str = "",
    layer_type: str = "",
) -> bool:
    """Return True for Segmentation ROI preview shapes or preview mask layers."""
    if _is_boundary_or_qc_target(layer, name, layer_type):
        return False
    return _matches_layer_target(
        layer,
        name,
        layer_type,
        target_types=frozenset({"roi_preview"}),
        exact_names=frozenset({"Segmentation Preview ROI"}),
        prefixes=("ROI Preview",),
    )


def _parse_pipeline_and_compartment(
    name: str = "",
    layer: Any = None,
) -> Tuple[Optional[str], Optional[str]]:
    """Extract ``(pipeline_name, compartment)`` from a mask layer or legend row name."""
    candidates: List[str] = []
    if layer is not None:
        lbase = get_layer_base_name(layer)
        if lbase:
            candidates.append(lbase)
        lname = str(getattr(layer, "name", "") or "").strip()
        if lname and lname not in candidates:
            candidates.append(lname)
    clean = str(name or "").strip()
    if clean and clean not in candidates:
        candidates.append(clean)

    for cand in candidates:
        if (
            _is_protected_legend_target(layer, cand)
            or _is_boundary_or_qc_target(layer, cand)
            or _is_roi_preview_target(layer, cand)
            or cand == "Curation Selection ROI"
        ):
            return None, None
        if cand in ("Nuclear Segmentation", "Nuclear Mask"):
            return "Loaded", "nuclear"
        if cand in ("Cytoplasm Segmentation", "Cyto Mask", "Cytoplasm Mask", "Whole-Cell Mask"):
            return "Loaded", "cytoplasm"
        if cand.startswith("Segmentation Ch"):
            return "Loaded", None
        for sfx, comp in (
            (" Nuclear Mask", "nuclear"),
            (" Cyto Mask", "cytoplasm"),
            (" Cytoplasm Mask", "cytoplasm"),
        ):
            if cand.endswith(sfx) and len(cand) > len(sfx):
                prefix = cand[: -len(sfx)].strip()
                if prefix:
                    return prefix, comp
    return None, None


class _TriStateCheckBox(QCheckBox):
    """CheckBox whose interactive clicks toggle cleanly across its full 18x18 hit box."""

    userToggled = Signal(bool)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setFixedSize(18, 18)
        self.setStyleSheet(_TRISTATE_CHECKBOX_STYLE)

    def hitButton(self, pos: Any) -> bool:  # noqa: N802
        return self.rect().contains(pos)

    def nextCheckState(self) -> None:
        if self.isTristate() and self.checkState() == Qt.PartiallyChecked:
            self.setCheckState(Qt.Checked)
        elif self.checkState() == Qt.Checked:
            self.setCheckState(Qt.Unchecked)
        else:
            self.setCheckState(Qt.Checked)
        self.userToggled.emit(self.checkState() == Qt.Checked)


class _ElidedLegendLabel(QLabel):
    """Single-line legend label that elides right while preserving full text()."""

    def __init__(self, text: str = "", parent: Optional[QWidget] = None) -> None:
        self._full_text = "" if text is None else str(text)
        self._custom_tooltip: Optional[str] = None
        super().__init__(self._full_text, parent)
        self.setTextFormat(Qt.PlainText)
        self.setWordWrap(False)
        self.setSizePolicy(QSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred))
        self._sync_elided_tooltip()

    def _sync_elided_tooltip(self) -> None:
        if self._custom_tooltip is not None:
            super().setToolTip(self._custom_tooltip)
            return
        super().setToolTip(
            self._full_text
            if (self._full_text and self.displayed_text() != self._full_text)
            else ""
        )

    def setToolTip(self, tip: str) -> None:  # noqa: N802
        clean = "" if tip is None else str(tip)
        if clean == "":
            self._custom_tooltip = None
            super().setToolTip("")
        elif clean != self._full_text:
            self._custom_tooltip = clean
            super().setToolTip(clean)
        else:
            self._custom_tooltip = None
            self._sync_elided_tooltip()

    def setText(self, text: str) -> None:
        self._full_text = "" if text is None else str(text)
        super().setText(self._full_text)
        self._sync_elided_tooltip()
        self.updateGeometry()
        self.update()

    def resizeEvent(self, event: Any) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._sync_elided_tooltip()

    def event(self, event: Any) -> bool:
        if event is not None and event.type() == QEvent.ToolTip:
            self._sync_elided_tooltip()
        return super().event(event)

    def text(self) -> str:
        return self._full_text

    def displayed_text(self) -> str:
        """Return the width-elided text rendered inside the label's contents rect."""
        self.ensurePolished()
        avail = self.contentsRect().width() or self.width()
        return QFontMetrics(self.font()).elidedText(
            self._full_text, Qt.ElideRight, max(16, int(avail))
        )

    def minimumSizeHint(self) -> QSize:
        self.ensurePolished()
        base_h = super().minimumSizeHint().height()
        return QSize(36, max(16, base_h))

    def sizeHint(self) -> QSize:
        self.ensurePolished()
        sh = super().sizeHint()
        return QSize(min(sh.width(), 170), max(16, sh.height()))

    def paintEvent(self, event: Any) -> None:
        self.ensurePolished()
        if event is None:
            return None
        rect = self.contentsRect()
        if not rect.isValid() or rect.width() <= 0 or rect.height() <= 0:
            return None
        painter = QPainter(self)
        if not painter.isActive():
            return None
        try:
            painter.setFont(self.font())
            color = (
                self.palette().color(QPalette.WindowText)
                if self.isEnabled()
                else self.palette().color(QPalette.Disabled, QPalette.WindowText)
            )
            if not color.isValid():
                color = QColor("#E0E0E0")
            painter.setPen(color)
            painter.drawText(
                rect,
                _qt_flag_int(Qt.AlignLeft, Qt.AlignVCenter, Qt.TextSingleLine),
                self.displayed_text(),
            )
        finally:
            painter.end()
        return None

    def mousePressEvent(self, event: Any) -> None:
        super().mousePressEvent(event)
        return None

    def mouseDoubleClickEvent(self, event: Any) -> None:
        super().mouseDoubleClickEvent(event)
        return None


class ViewerLegendRow(QWidget):
    """Single row in the legend panel with color swatch and visibility toggle."""

    colorChanged = Signal(str, str)
    visibilityChanged = Signal(str, bool)
    layerClicked = Signal(str)
    layerDoubleClicked = Signal(str)
    removeRequested = Signal()
    selectionRequested = Signal(object)

    def __init__(
        self,
        name: str,
        hex_color: str,
        initial_visible: bool = True,
        is_clickable: bool = True,
        tristate: bool = False,
        removable: bool = False,
    ):
        super().__init__()
        self.name = name
        self.hex_color = "#FFFFFF"
        self.removable: bool = bool(removable)
        self._is_qc_method_row = False
        self._bound_layer = None
        self._bound_layers: List[Any] = []
        self._cn_id: Optional[int] = None
        self._vis_callback = None
        self._layer_type = "image"
        self._shapes_click_wired = False
        self._channel_group_name: Optional[str] = None
        self._sample_name: Optional[str] = None
        self._is_active_row: bool = False
        self._is_selected_row: bool = False

        self.setObjectName("LegendRow")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setSizePolicy(QSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred))
        self.layout = QHBoxLayout()
        self.layout.setContentsMargins(2, 2, 2, 2)
        self.layout.setSpacing(6)
        self.setLayout(self.layout)
        self._refresh_row_style()

        self.checkbox = _TriStateCheckBox()
        self.checkbox.setSizePolicy(QSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed))
        self.checkbox.setStyleSheet(_TRISTATE_CHECKBOX_STYLE)
        if tristate:
            self.checkbox.setTristate(True)
        self.checkbox.setChecked(initial_visible)
        self.checkbox.stateChanged.connect(self._on_state_changed)
        self.layout.addWidget(self.checkbox)

        self.swatch = QLabel()
        self.swatch.setFixedSize(18, 18)
        self.update_swatch_display(hex_color)

        if is_clickable:
            self.swatch.mousePressEvent = self._on_swatch_click
            self.swatch.setCursor(Qt.PointingHandCursor)
        self.layout.addWidget(self.swatch)

        self.label = _ElidedLegendLabel(name)
        self.label.setObjectName("LegendRowLabel")
        self.label.setCursor(Qt.PointingHandCursor)
        self.label.setStyleSheet(
            "QLabel#LegendRowLabel { color: #E0E0E0; font-size: 12px; font-weight: bold; background-color: transparent; }"
        )
        self.label.mousePressEvent = self._on_label_click
        self.label.mouseDoubleClickEvent = self._on_double_click
        self.layout.addWidget(self.label, 1)

        self.btn_remove: Optional[QPushButton] = None
        if self.removable:
            self.btn_remove = QPushButton("\u00d7")
            self.btn_remove.setObjectName("LegendRemoveButton")
            self.btn_remove.setFixedSize(18, 18)
            self.btn_remove.setToolTip("Remove layer")
            self.btn_remove.setCursor(Qt.PointingHandCursor)
            self.btn_remove.setStyleSheet(_REMOVE_BTN_STYLE)
            self.btn_remove.clicked.connect(lambda _checked=False: self.removeRequested.emit())
            self.layout.addWidget(self.btn_remove)

    @property
    def color_btn(self) -> QLabel:
        """Compatibility alias exposing the color swatch widget."""
        return self.swatch

    @property
    def layer(self) -> Any:
        """Compatibility alias exposing the bound Napari layer."""
        return self._bound_layer

    def update_color(self, color_val: Any) -> None:
        """Compatibility alias updating the row's displayed color swatch."""
        self.update_swatch_display(color_val)

    def set_check_state_silent(self, state: Qt.CheckState) -> None:
        """Update checkbox CheckState without emitting visibilityChanged."""
        self.checkbox.blockSignals(True)
        self.checkbox.setCheckState(state)
        self.checkbox.blockSignals(False)

    def set_checked_silent(self, checked: bool) -> None:
        """Update checkbox checked boolean without emitting visibilityChanged."""
        self.set_check_state_silent(Qt.Checked if checked else Qt.Unchecked)

    def _refresh_row_style(self) -> None:
        """Apply row background style reflecting multi-selection and active layer states."""
        if self._is_selected_row:
            self.setStyleSheet(
                "QWidget#LegendRow { background-color: rgba(75, 130, 181, 0.35); "
                "border: 1px solid rgba(91, 155, 213, 0.65); border-radius: 4px; color: #FFFFFF; }"
            )
        elif self._is_active_row:
            self.setStyleSheet(
                "QWidget#LegendRow { background-color: rgba(58, 106, 154, 0.34); "
                "border: 1px solid rgba(91, 155, 213, 0.65); border-radius: 4px; color: #FFFFFF; }"
            )
        else:
            self.setStyleSheet(
                "QWidget#LegendRow { background-color: transparent; color: #E0E0E0; }"
            )

    def set_active_highlight(self, active: bool) -> None:
        """Highlight row when its backing Napari layer is actively selected."""
        is_act = bool(active)
        if self._is_active_row == is_act:
            return
        self._is_active_row = is_act
        self._refresh_row_style()

    def set_selected_highlight(self, selected: bool) -> None:
        """Highlight row when selected for multi-row removal."""
        is_sel = bool(selected) and self.removable
        if self._is_selected_row == is_sel:
            return
        self._is_selected_row = is_sel
        self._refresh_row_style()

    def _on_label_click(self, event) -> None:
        if hasattr(event, "button") and event.button() == Qt.LeftButton:
            mods = event.modifiers() if hasattr(event, "modifiers") else Qt.NoModifier
            self.layerClicked.emit(self.name)
            self.selectionRequested.emit(mods)
        QLabel.mousePressEvent(self.label, event)
        if hasattr(event, "accept"):
            event.accept()
        return None

    def _on_double_click(self, event) -> None:
        if hasattr(event, "button") and event.button() == Qt.LeftButton:
            self.layerDoubleClicked.emit(self.name)
        QLabel.mouseDoubleClickEvent(self.label, event)
        if hasattr(event, "accept"):
            event.accept()
        return None

    def mousePressEvent(self, event: Any) -> None:
        if hasattr(event, "button") and event.button() == Qt.LeftButton:
            pos = event.pos()
            if (
                not self.checkbox.geometry().contains(pos)
                and not self.swatch.geometry().contains(pos)
                and not (
                    self.btn_remove is not None
                    and self.btn_remove.geometry().contains(pos)
                )
            ):
                mods = event.modifiers() if hasattr(event, "modifiers") else Qt.NoModifier
                self.layerClicked.emit(self.name)
                self.selectionRequested.emit(mods)
        super().mousePressEvent(event)
        return None

    def mouseDoubleClickEvent(self, event: Any) -> None:
        if hasattr(event, "button") and event.button() == Qt.LeftButton:
            pos = event.pos()
            if (
                not self.checkbox.geometry().contains(pos)
                and not self.swatch.geometry().contains(pos)
                and not (
                    self.btn_remove is not None
                    and self.btn_remove.geometry().contains(pos)
                )
            ):
                self.layerDoubleClicked.emit(self.name)
        super().mouseDoubleClickEvent(event)
        return None

    def update_swatch_display(self, color_val: Any) -> None:
        """Update the color swatch widget dynamically."""
        is_transparent = False

        if color_val is None:
            is_transparent = True
        elif isinstance(color_val, str):
            if color_val == "transparent":
                is_transparent = True
            else:
                self.hex_color = color_val
        else:
            try:
                self.hex_color = mcolors.to_hex(color_val)
            except (ValueError, TypeError):
                self.hex_color = "#FFFFFF"

        css_color = "transparent" if is_transparent else self.hex_color
        border = "1px dashed #666" if is_transparent else "1px solid #C8D0DC"
        self.swatch.setStyleSheet(
            f"background-color: {css_color}; border: {border}; border-radius: 3px;"
        )

    def _on_state_changed(self, state: int) -> None:
        if _state_matches(state, Qt.PartiallyChecked):
            return
        self.visibilityChanged.emit(self.name, _state_matches(state, Qt.Checked))

    def _on_swatch_click(self, event) -> None:
        if hasattr(event, "button") and event.button() != Qt.LeftButton:
            return
        new_color = QColorDialog.getColor(
            QColor(self.hex_color), self, f"Select Color: {self.name}"
        )
        if new_color.isValid():
            self.update_swatch_display(new_color.name())
            self.colorChanged.emit(self.name, new_color.name())


class _CheckableMarkerListWidget(QListWidget):
    """Marker list whose full row width toggles item checkState without selection highlight."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._press_item: Optional[QListWidgetItem] = None
        self._press_state: Any = None

    def mousePressEvent(self, event: Any) -> None:  # noqa: N802
        if hasattr(event, "button") and event.button() == Qt.LeftButton:
            self._press_item = self.itemAt(event.pos())
            self._press_state = (
                self._press_item.checkState() if self._press_item is not None else None
            )
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: Any) -> None:  # noqa: N802
        is_left = hasattr(event, "button") and event.button() == Qt.LeftButton
        item = self.itemAt(event.pos()) if is_left else None
        press_item, press_state = self._press_item, self._press_state
        self._press_item = None
        self._press_state = None
        super().mouseReleaseEvent(event)
        if item is not None and item is press_item and item.checkState() == press_state:
            item.setCheckState(
                Qt.Unchecked if _state_matches(press_state, Qt.Checked) else Qt.Checked
            )


class _ChannelGroupDialog(QDialog):
    """Dark-themed modal dialog to create or edit a user-defined channel group."""

    def __init__(
        self,
        markers: Sequence[str],
        initial_name: str = "",
        selected_markers: Optional[Sequence[str]] = None,
        title: str = "New Channel Group",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(340)
        self.setMinimumHeight(400)
        self.setStyleSheet(DIALOG_DARK_THEME)

        selected_set = set(selected_markers or [])
        all_markers = _unique_ordered(list(markers) + list(selected_markers or []))

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        lbl_name = QLabel("Group Name:")
        lbl_name.setStyleSheet("font-weight: bold;")
        layout.addWidget(lbl_name)

        self.txt_name = QLineEdit(initial_name)
        self.txt_name.setPlaceholderText("e.g., Tumor Panel, Immune Checkpoint")
        layout.addWidget(self.txt_name)

        lbl_markers = QLabel("Select Channels (markers can belong to multiple groups):")
        lbl_markers.setWordWrap(True)
        lbl_markers.setStyleSheet("font-weight: bold;")
        layout.addWidget(lbl_markers)

        filter_row = QHBoxLayout()
        filter_row.setSpacing(6)
        self.txt_filter = QLineEdit()
        self.txt_filter.setPlaceholderText("Filter markers...")
        filter_row.addWidget(self.txt_filter, stretch=1)

        self.btn_all = QPushButton("All")
        self.btn_none = QPushButton("None")
        self.btn_all.setStyleSheet(BUTTON_SECONDARY)
        self.btn_none.setStyleSheet(BUTTON_SECONDARY)
        self.btn_all.setFixedHeight(24)
        self.btn_none.setFixedHeight(24)
        filter_row.addWidget(self.btn_all)
        filter_row.addWidget(self.btn_none)
        layout.addLayout(filter_row)

        self.list_markers = _CheckableMarkerListWidget()
        for m in all_markers:
            item = QListWidgetItem(m)
            item.setFlags(
                (item.flags() | Qt.ItemIsUserCheckable) & ~Qt.ItemIsSelectable
            )
            item.setCheckState(Qt.Checked if m in selected_set else Qt.Unchecked)
            self.list_markers.addItem(item)
        layout.addWidget(self.list_markers, stretch=1)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setStyleSheet(BUTTON_SECONDARY)
        self.btn_ok = QPushButton("Save Group")
        self.btn_ok.setStyleSheet(BUTTON_CTA)
        btn_row.addWidget(self.btn_cancel)
        btn_row.addWidget(self.btn_ok)
        layout.addLayout(btn_row)

        self.txt_filter.textChanged.connect(self._filter_items)
        self.btn_all.clicked.connect(lambda: self._set_visible_checked(True))
        self.btn_none.clicked.connect(lambda: self._set_visible_checked(False))
        self.btn_cancel.clicked.connect(self.reject)
        self.btn_ok.clicked.connect(self._on_accept)

    def _filter_items(self, text: str) -> None:
        query = text.strip().lower()
        for idx in range(self.list_markers.count()):
            item = self.list_markers.item(idx)
            item.setHidden(bool(query) and query not in item.text().lower())

    def _set_visible_checked(self, checked: bool) -> None:
        state = Qt.Checked if checked else Qt.Unchecked
        for idx in range(self.list_markers.count()):
            item = self.list_markers.item(idx)
            if not item.isHidden():
                item.setCheckState(state)

    def _on_accept(self) -> None:
        if not self.txt_name.text().strip():
            self.txt_name.setFocus()
            return
        self.accept()

    def get_group_name(self) -> str:
        """Return the trimmed group name entered by the user."""
        return self.txt_name.text().strip()

    def get_selected_markers(self) -> List[str]:
        """Return ordered marker names checked in the dialog."""
        out: List[str] = []
        for idx in range(self.list_markers.count()):
            item = self.list_markers.item(idx)
            if item.checkState() == Qt.Checked:
                out.append(item.text())
        return out


class _ChannelGroupSection(QFrame):
    """Collapsible channel group card with tri-state checkbox and count label."""

    def __init__(
        self,
        group_name: str,
        expanded: bool = True,
        show_solo: bool = False,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.group_name = group_name
        self.expanded = expanded
        self.rows: List[ViewerLegendRow] = []

        self.setObjectName("LegendSubGroup")
        self.setStyleSheet(_GROUP_CONTAINER_STYLE)
        self.setSizePolicy(QSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred))

        outer = QVBoxLayout(self)
        outer.setContentsMargins(6, 5, 6, 5)
        outer.setSpacing(4)

        self.header_widget = QWidget()
        self.header_widget.setObjectName("LegendGroupHeader")
        self.header_widget.setStyleSheet(
            "QWidget#LegendGroupHeader { background-color: transparent; }"
        )
        header = QHBoxLayout(self.header_widget)
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(5)

        self.btn_expand = QPushButton(_CHEVRON_EXPANDED if expanded else _CHEVRON_COLLAPSED)
        self.btn_expand.setStyleSheet(_COMPACT_ICON_BTN_STYLE)
        self.btn_expand.setFixedSize(20, 20)
        self.btn_expand.clicked.connect(self.toggle_expanded)
        header.addWidget(self.btn_expand)

        self.checkbox = _TriStateCheckBox()
        self.checkbox.setSizePolicy(QSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed))
        self.checkbox.setTristate(True)
        self.checkbox.setStyleSheet(_TRISTATE_CHECKBOX_STYLE)
        header.addWidget(self.checkbox)

        self.lbl_title = _ElidedLegendLabel(f"{group_name} (0/0)")
        self.lbl_title.setObjectName("LegendGroupTitle")
        self.lbl_title.setStyleSheet(
            "QLabel#LegendGroupTitle { color: #F0F2F5; font-size: 12px; font-weight: bold; background-color: transparent; }"
        )
        header.addWidget(self.lbl_title, stretch=1)

        self.btn_solo: Optional[QPushButton] = None
        if show_solo:
            self.btn_solo = QPushButton("Solo")
            self.btn_solo.setStyleSheet(_COMPACT_LEGEND_BTN_STYLE)
            self.btn_solo.setFixedHeight(20)
            self.btn_solo.setToolTip(f"Show only channels in '{group_name}'")
            header.addWidget(self.btn_solo)

        outer.addWidget(self.header_widget)

        self.body_widget = QWidget()
        self.body_widget.setObjectName("LegendGroupBody")
        self.body_widget.setStyleSheet(
            "QWidget#LegendGroupBody { background-color: transparent; }"
        )
        self.body_layout = QVBoxLayout(self.body_widget)
        self.body_layout.setContentsMargins(10, 2, 2, 2)
        self.body_layout.setSpacing(2)
        self.body_widget.setVisible(expanded)
        outer.addWidget(self.body_widget)

    def set_expanded(self, expanded: bool) -> None:
        """Expand or collapse the group's channel list."""
        self.expanded = bool(expanded)
        self.btn_expand.setText(_CHEVRON_EXPANDED if self.expanded else _CHEVRON_COLLAPSED)
        self.body_widget.setVisible(self.expanded)

    def toggle_expanded(self) -> None:
        """Toggle collapsed/expanded state."""
        self.set_expanded(not self.expanded)

    def update_summary(self, active_count: int, total_count: int) -> None:
        """Refresh the header count label and tri-state checkbox without signal loops."""
        self.lbl_title.setText(f"{self.group_name} ({active_count}/{total_count})")
        if total_count <= 0 or active_count <= 0:
            state = Qt.Unchecked
        elif active_count >= total_count:
            state = Qt.Checked
        else:
            state = Qt.PartiallyChecked
        self.checkbox.blockSignals(True)
        self.checkbox.setCheckState(state)
        self.checkbox.blockSignals(False)


class _LazyChildRowDict(dict):
    """Dictionary wrapper materializing collapsed child rows only when accessed."""

    def __init__(self, owner: "_SampleMaskGroupWidget") -> None:
        super().__init__()
        self._owner = owner

    def __contains__(self, key: object) -> bool:
        return super().__contains__(key) or key in self._owner._pending_specs

    def __len__(self) -> int:
        return super().__len__() + len(self._owner._pending_specs)

    def __bool__(self) -> bool:
        return bool(super().__len__() or self._owner._pending_specs)

    def __getitem__(self, key: str) -> ViewerLegendRow:
        if not super().__contains__(key) and key in self._owner._pending_specs:
            self._owner._materialize_child_row(key)
        return super().__getitem__(key)

    def get(self, key: str, default: Any = None) -> Any:
        if not super().__contains__(key) and key in self._owner._pending_specs:
            self._owner._materialize_child_row(key)
        return super().get(key, default)

    def keys(self):  # type: ignore[override]
        return list(super().keys()) + [
            k for k in self._owner._pending_specs if not super().__contains__(k)
        ]

    def items(self):  # type: ignore[override]
        self._owner._materialize_all_pending()
        return super().items()

    def values(self):  # type: ignore[override]
        self._owner._materialize_all_pending()
        return super().values()

    def pop(self, key: str, default: Any = None) -> Any:  # type: ignore[override]
        self._owner._pending_specs.pop(key, None)
        return super().pop(key, default)


class _SampleMaskGroupWidget(QFrame):
    """Collapsible per-sample segmentation/reference accordion group (collapsed by default)."""

    def __init__(
        self,
        sample_name: str,
        on_zoom: Callable[[str], None],
        on_master_toggle: Callable[[str, bool], None],
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.sample_name = sample_name
        self.expanded = False
        self._on_master_toggle = on_master_toggle
        self._pending_specs: Dict[str, Dict[str, Any]] = {}
        self.child_rows: Dict[str, ViewerLegendRow] = _LazyChildRowDict(self)
        self.child_layers: Dict[str, List[Any]] = {}

        self.setObjectName("LegendSubGroup")
        self.setStyleSheet(_GROUP_CONTAINER_STYLE)
        self.setSizePolicy(QSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred))

        outer = QVBoxLayout(self)
        outer.setContentsMargins(6, 4, 6, 4)
        outer.setSpacing(3)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(4)

        self.btn_expand = QPushButton(_CHEVRON_COLLAPSED)
        self.btn_expand.setStyleSheet(_COMPACT_ICON_BTN_STYLE)
        self.btn_expand.setFixedSize(20, 20)
        self.btn_expand.clicked.connect(self.toggle_expanded)
        header.addWidget(self.btn_expand)

        self.master_checkbox = _TriStateCheckBox()
        self.master_checkbox.setSizePolicy(QSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed))
        self.master_checkbox.setTristate(True)
        self.master_checkbox.setStyleSheet(_TRISTATE_CHECKBOX_STYLE)
        self.master_checkbox.stateChanged.connect(self._handle_master_state_changed)
        header.addWidget(self.master_checkbox)

        self.lbl_name = _ElidedLegendLabel(sample_name)
        self.lbl_name.setObjectName("LegendSampleName")
        self.lbl_name.setStyleSheet(
            "QLabel#LegendSampleName { color: #F0F2F5; font-size: 11px; font-weight: bold; background-color: transparent; }"
        )
        header.addWidget(self.lbl_name, stretch=1)

        self.btn_zoom = QPushButton("Zoom")
        self.btn_zoom.setStyleSheet(_COMPACT_LEGEND_BTN_STYLE)
        self.btn_zoom.setFixedHeight(20)
        self.btn_zoom.setToolTip(f"Zoom canvas to '{sample_name}'")
        self.btn_zoom.clicked.connect(lambda: on_zoom(self.sample_name))
        header.addWidget(self.btn_zoom)

        outer.addLayout(header)

        self.body_widget = QWidget()
        self.body_widget.setObjectName("SampleMaskGroupBody")
        self.body_widget.setStyleSheet(
            "QWidget#SampleMaskGroupBody { background-color: transparent; }"
        )
        self.body_layout = QVBoxLayout(self.body_widget)
        self.body_layout.setContentsMargins(10, 2, 2, 2)
        self.body_layout.setSpacing(2)
        self.body_widget.setVisible(False)
        outer.addWidget(self.body_widget)

    def set_pending_child_spec(
        self,
        display_name: str,
        *,
        color: str,
        initial_vis: bool,
        layer_type: str,
        layer: Any,
        row_factory: Callable[[str, str, bool, str, Any], ViewerLegendRow],
        removable: Optional[bool] = None,
    ) -> None:
        """Record or update a deferred child row spec without creating Qt widgets yet."""
        if removable is None:
            removable = not _is_protected_legend_target(layer, display_name, layer_type)
        if dict.__contains__(self.child_rows, display_name):
            child_row = dict.__getitem__(self.child_rows, display_name)
            child_row._layer_type = layer_type
            if layer is not None:
                child_row._bound_layer = layer
            if color:
                child_row.update_swatch_display(color)
            if layer is not None and hasattr(layer, "visible"):
                child_row.set_checked_silent(initial_vis)
            return
        self._pending_specs[display_name] = {
            "color": color,
            "initial_vis": bool(initial_vis),
            "layer_type": layer_type,
            "layer": layer,
            "row_factory": row_factory,
            "removable": bool(removable),
        }

    def _materialize_child_row(self, display_name: str) -> Optional[ViewerLegendRow]:
        spec = self._pending_specs.pop(display_name, None)
        if spec is None:
            return dict.get(self.child_rows, display_name)
        child_row = spec["row_factory"](
            display_name,
            spec["color"],
            spec["initial_vis"],
            spec["layer_type"],
            spec["layer"],
        )
        self.body_layout.addWidget(child_row)
        dict.__setitem__(self.child_rows, display_name, child_row)
        return child_row

    def _materialize_all_pending(self) -> None:
        if not self._pending_specs:
            return
        for disp_name in list(self._pending_specs.keys()):
            self._materialize_child_row(disp_name)

    def iter_child_keys(self) -> List[str]:
        """Return all child display names without forcing widget creation."""
        return list(dict.keys(self.child_rows)) + [
            k for k in self._pending_specs if not dict.__contains__(self.child_rows, k)
        ]

    def set_child_checked_silent(self, display_name: str, checked: bool) -> None:
        """Update child check state cleanly whether materialized or deferred."""
        if dict.__contains__(self.child_rows, display_name):
            dict.__getitem__(self.child_rows, display_name).set_checked_silent(checked)
        elif display_name in self._pending_specs:
            self._pending_specs[display_name]["initial_vis"] = bool(checked)

    def set_child_color_display(self, display_name: str, hex_c: str) -> None:
        """Update child swatch color cleanly whether materialized or deferred."""
        if dict.__contains__(self.child_rows, display_name):
            dict.__getitem__(self.child_rows, display_name).update_swatch_display(hex_c)
        elif display_name in self._pending_specs:
            self._pending_specs[display_name]["color"] = hex_c

    def remove_child_entry(self, display_name: str) -> Optional[ViewerLegendRow]:
        """Remove a child entry cleanly from either pending specs or materialized rows."""
        self._pending_specs.pop(display_name, None)
        return dict.pop(self.child_rows, display_name, None)

    def set_expanded(self, expanded: bool) -> None:
        """Show or hide per-sample child layer toggles."""
        self.expanded = bool(expanded)
        if self.expanded:
            self._materialize_all_pending()
        self.btn_expand.setText(_CHEVRON_EXPANDED if self.expanded else _CHEVRON_COLLAPSED)
        self.body_widget.setVisible(self.expanded)

    def toggle_expanded(self) -> None:
        """Toggle expanded state."""
        self.set_expanded(not self.expanded)

    def _handle_master_state_changed(self, state: int) -> None:
        if _state_matches(state, Qt.PartiallyChecked):
            return
        self._on_master_toggle(self.sample_name, _state_matches(state, Qt.Checked))

    def refresh_master_state(self) -> None:
        """Compute tri-state CheckState from child rows without emitting signals."""
        if not self.child_rows:
            state = Qt.Unchecked
        else:
            vis_flags = [
                r.checkbox.checkState() != Qt.Unchecked
                for r in dict.values(self.child_rows)
            ]
            vis_flags.extend(
                bool(spec["initial_vis"])
                for k, spec in self._pending_specs.items()
                if not dict.__contains__(self.child_rows, k)
            )
            if all(vis_flags):
                state = Qt.Checked
            elif any(vis_flags):
                state = Qt.PartiallyChecked
            else:
                state = Qt.Unchecked
        self.master_checkbox.blockSignals(True)
        self.master_checkbox.setCheckState(state)
        self.master_checkbox.blockSignals(False)


class ViewerLegendWidget(QWidget):
    """Layer legend panel for IRIS-Viewer channels, masks, QC, and overlays.

    - Channels (user-defined groups, search, active filter, solo)
    - Segmentation Masks (global controls + per-sample accordion)
    - Disagreement & QC, Phenotypes, and Cellular Neighborhoods
    """

    layerSelected = Signal(str)
    layerControlsRequested = Signal(object)
    layersRemoveRequested = Signal(object)
    channelColorChanged = Signal(str, str)
    celltypeColorChanged = Signal(str, str)
    channelGroupsChanged = Signal(dict)
    sampleZoomRequested = Signal(str)
    centroidSizeChanged = Signal(float)
    outerContourChanged = Signal(bool, str, int)
    viewLockToggled = Signal(bool)
    resetViewRequested = Signal()

    def __init__(self, viewer, parent=None):
        super().__init__(parent)
        self.viewer = viewer
        self._viewer = viewer
        _apply_tip_fn = getattr(_theme_mod, "apply_dark_tooltip_theme", None)
        if callable(_apply_tip_fn):
            _apply_tip_fn()
        self.setStyleSheet(SHARED_DARK_THEME)
        self.setSizePolicy(QSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding))
        self.setFocusPolicy(Qt.StrongFocus)
        self._scale_factor: float = 1.0
        self._scale_calibrated: bool = False
        self._centroid_mode_active: bool = False
        self._outer_contour_color: str = "#111111"

        # Channel grouping & synchronization state
        self.channel_groups: Dict[str, List[str]] = {}
        self._group_expanded: Dict[str, bool] = {}
        self._ungrouped_expanded: bool = True
        self._channel_registry: Dict[str, Dict[str, Any]] = {}
        self._channel_row_mirrors: Dict[str, List[ViewerLegendRow]] = {}
        self._channel_group_widgets: Dict[str, _ChannelGroupSection] = {}
        self._ungrouped_section: Optional[_ChannelGroupSection] = None
        self._bound_channel_layers: List[Tuple[Any, Callable]] = []
        self._syncing_channel_vis = False
        self._syncing_channel_color = False

        # Segmentation Tier 1 & Tier 2 tracking state
        self._mask_render_mode: str = "filled"
        self._global_seg_layers: Dict[str, List[Any]] = {}
        self._bound_seg_layers: List[Tuple[Any, Callable]] = []
        self.sample_group_widgets: Dict[str, _SampleMaskGroupWidget] = {}
        self._mosaic_sample_names: List[str] = []
        self._syncing_seg_vis = False
        self._suspend_refresh_depth: int = 0
        self._canvas_legend_dirty: bool = False
        self._dirty_phenotype_layers: List[Any] = []
        self._active_layer: Any = None
        self._reset_view_handled_externally: bool = False
        self._selected_removable_rows: set[ViewerLegendRow] = set()
        self._last_selected_removable_row: Optional[ViewerLegendRow] = None

        self.main_layout = QVBoxLayout()
        self.main_layout.setContentsMargins(6, 8, 6, 8)
        self.main_layout.setSpacing(6)
        self.setLayout(self.main_layout)

        self.view_quick_bar = QFrame()
        self.view_quick_bar.setObjectName("LegendViewQuickBar")
        self.view_quick_bar.setStyleSheet(_VIEW_QUICKBAR_STYLE)
        view_bar_layout = QHBoxLayout(self.view_quick_bar)
        view_bar_layout.setContentsMargins(8, 5, 8, 5)
        view_bar_layout.setSpacing(6)

        self.chk_lock_camera = QCheckBox("Lock Camera View")
        self.chk_lock_camera.setStyleSheet(
            "QCheckBox { font-size: 11px; font-weight: bold; spacing: 4px; background-color: transparent; }"
        )
        self.chk_lock_camera.setToolTip("Lock canvas camera pan and zoom")
        self.chk_lock_camera.toggled.connect(
            lambda locked: self.viewLockToggled.emit(bool(locked))
        )
        view_bar_layout.addWidget(self.chk_lock_camera)

        view_bar_layout.addStretch(1)

        self.btn_reset_view = QPushButton("Reset View")
        self.btn_reset_view.setStyleSheet(_COMPACT_LEGEND_BTN_STYLE)
        self.btn_reset_view.setFixedHeight(22)
        self.btn_reset_view.setToolTip("Reset canvas camera zoom and center to fit data")
        self.btn_reset_view.clicked.connect(self._on_reset_view_clicked)
        view_bar_layout.addWidget(self.btn_reset_view)

        self.main_layout.addWidget(self.view_quick_bar)

        self.scroll = QScrollArea()
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.scroll.setStyleSheet(
            "QScrollArea { background-color: transparent; border: none; }"
        )
        vp = self.scroll.viewport()
        if vp is not None:
            vp.setObjectName("LegendScrollViewport")
            vp.setAutoFillBackground(False)
            vp.setStyleSheet(
                "QWidget#LegendScrollViewport { background-color: transparent; }"
            )
        self.content_widget = QWidget()
        self.content_widget.setObjectName("LegendScrollContent")
        self.content_widget.setMinimumWidth(0)
        self.content_widget.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.content_widget.setAutoFillBackground(False)
        self.content_widget.setStyleSheet(
            "QWidget#LegendScrollContent { background-color: transparent; }"
        )
        self.content_layout = QVBoxLayout()
        self.content_layout.setContentsMargins(0, 0, 0, 0)
        self.content_layout.setSpacing(8)
        self.content_layout.setAlignment(Qt.AlignTop)
        self.content_widget.setLayout(self.content_layout)
        self.scroll.setWidget(self.content_widget)
        self.main_layout.addWidget(self.scroll)

        # Initialize Groups
        self._init_mosaic_samples_card()
        (
            self.channel_group,
            self.channel_layout,
            self.channel_rows,
            self._channel_card_vbox,
        ) = self._create_group("Channels", return_vbox=True)
        self._init_channel_controls(self._channel_card_vbox)

        (
            self.seg_group,
            self.seg_layout,
            self.seg_rows,
            self._seg_card_vbox,
        ) = self._create_group("Segmentation Masks", return_vbox=True, show_remove=True)
        self.btn_seg_remove_menu: Optional[QPushButton] = getattr(
            self.seg_group, "_btn_remove_menu", None
        )
        if self.btn_seg_remove_menu is not None:
            self.btn_seg_remove_menu.clicked.connect(self._show_seg_remove_menu)
        self._init_segmentation_controls(self._seg_card_vbox)

        (
            self.disagreement_group,
            self.disagreement_layout,
            self.disagreement_rows,
        ) = self._create_group("Disagreement & QC", show_remove=True)
        self.btn_disagreement_remove_menu: Optional[QPushButton] = getattr(
            self.disagreement_group, "_btn_remove_menu", None
        )
        if self.btn_disagreement_remove_menu is not None:
            self.btn_disagreement_remove_menu.clicked.connect(
                self._show_disagreement_remove_menu
            )
        self.disagreement_method_rows = []
        (
            self.ref_ct_group,
            self.ref_ct_layout,
            self.ref_ct_rows,
            self._ref_ct_card_vbox,
        ) = self._create_group("Phenotypes", return_vbox=True, show_remove=True)
        self.btn_ref_ct_remove_menu: Optional[QPushButton] = getattr(
            self.ref_ct_group, "_btn_remove_menu", None
        )
        if self.btn_ref_ct_remove_menu is not None:
            self.btn_ref_ct_remove_menu.clicked.connect(self._show_ref_ct_remove_menu)
        self._init_phenotype_controls(self._ref_ct_card_vbox)
        self.cn_group, self.cn_layout, self.cn_rows = self._create_group(
            "Cellular Neighborhoods", show_remove=True
        )
        self.btn_cn_remove_menu: Optional[QPushButton] = getattr(
            self.cn_group, "_btn_remove_menu", None
        )
        if self.btn_cn_remove_menu is not None:
            self.btn_cn_remove_menu.clicked.connect(self._show_cn_remove_menu)
        (
            self.spatial_overlay_group,
            self.spatial_overlay_layout,
            self.spatial_overlay_rows,
        ) = self._create_group("Spatial Overlays", show_remove=True)
        self.btn_spatial_remove_menu: Optional[QPushButton] = getattr(
            self.spatial_overlay_group, "_btn_remove_menu", None
        )
        if self.btn_spatial_remove_menu is not None:
            self.btn_spatial_remove_menu.clicked.connect(self._show_spatial_remove_menu)

    def sizeHint(self) -> QSize:
        """Return compact default dock dimensions for the left Legend panel."""
        return QSize(260, 600)

    def minimumSizeHint(self) -> QSize:
        """Keep minimum dock width compact so narrow panes do not squeeze the canvas."""
        return QSize(185, 200)

    def _on_reset_view_clicked(self) -> None:
        """Emit resetViewRequested and reset viewer camera directly when standalone."""
        self.resetViewRequested.emit()
        if (
            not self._reset_view_handled_externally
            and self.viewer is not None
            and hasattr(self.viewer, "reset_view")
        ):
            self.viewer.reset_view()

    def set_active_layer(self, active_layer: Any) -> None:
        """Highlight legend rows corresponding to the actively selected Napari layer."""
        self._active_layer = active_layer
        active_base = get_layer_base_name(active_layer) if active_layer is not None else ""
        active_global = (
            _resolve_seg_global_name(active_layer, str(getattr(active_layer, "name", "") or ""))
            if active_layer is not None
            else ""
        )

        for marker, mirrors in self._channel_row_mirrors.items():
            entry = self._channel_registry.get(marker) or {}
            is_match = active_layer is not None and (
                entry.get("layer") is active_layer
                or any(lyr is active_layer for lyr in entry.get("layers", ()))
                or marker == active_base
            )
            for row in mirrors:
                row.set_active_highlight(is_match)

        for row in self.seg_rows:
            is_match = active_layer is not None and (
                row._bound_layer is active_layer
                or any(lyr is active_layer for lyr in (getattr(row, "_bound_layers", ()) or ()))
                or row.name == active_global
            )
            row.set_active_highlight(is_match)

        for sg in self.sample_group_widgets.values():
            for disp_name in list(dict.keys(sg.child_rows)):
                c_row = dict.__getitem__(sg.child_rows, disp_name)
                s_lyrs = sg.child_layers.get(disp_name, ())
                c_row.set_active_highlight(
                    active_layer is not None
                    and (
                        c_row._bound_layer is active_layer
                        or any(lyr is active_layer for lyr in s_lyrs)
                    )
                )

        for row_list, match_by_base in (
            (self.disagreement_rows, True),
            (self.disagreement_method_rows, False),
            (self.ref_ct_rows, False),
            (self.cn_rows, False),
            (self.spatial_overlay_rows, True),
        ):
            for row in row_list:
                bound_match = active_layer is not None and (
                    row._bound_layer is active_layer
                    or any(
                        lyr is active_layer
                        for lyr in (getattr(row, "_bound_layers", ()) or ())
                    )
                )
                if not match_by_base and row_list in (self.ref_ct_rows, self.cn_rows):
                    # Shared multi-category layers only match directly named per-category layers
                    is_match = active_layer is not None and row.name == active_base
                else:
                    is_match = bound_match or (
                        match_by_base and bool(active_base) and row.name == active_base
                    )
                row.set_active_highlight(is_match)

    def sync_seg_quick_controls_from_layer(self, layer: Any, prop_name: str) -> None:
        """Reflect native Napari Labels opacity or contour edits in the Legend quick-bar."""
        if not _is_labels_seg_layer(layer):
            return
        if prop_name == "opacity" and hasattr(layer, "opacity"):
            l_name = str(getattr(layer, "name", "") or "").lower()
            l_base = get_layer_base_name(layer).lower()
            target_spin = (
                self.spin_cyto_opacity
                if ("cyto" in l_name or "cyto" in l_base)
                else self.spin_nuc_opacity
            )
            try:
                val = max(0.0, min(1.0, float(layer.opacity)))
            except (TypeError, ValueError):
                return
            if abs(float(target_spin.value()) - val) > 1e-3:
                target_spin.blockSignals(True)
                target_spin.setValue(val)
                target_spin.blockSignals(False)
        elif prop_name == "contour" and hasattr(layer, "contour"):
            try:
                is_outline = int(getattr(layer, "contour", 0) or 0) > 0
            except (TypeError, ValueError):
                return
            self._mask_render_mode = "outline" if is_outline else "filled"
            self.btn_mask_filled.blockSignals(True)
            self.btn_mask_outline.blockSignals(True)
            self.btn_mask_filled.setChecked(not is_outline)
            self.btn_mask_outline.setChecked(is_outline)
            self.btn_mask_filled.blockSignals(False)
            self.btn_mask_outline.blockSignals(False)

    @property
    def celltype_rows(self) -> List[ViewerLegendRow]:
        """Compatibility alias returning phenotype/cell-type rows."""
        return self.ref_ct_rows

    def _create_group(
        self,
        title_text: str,
        return_vbox: bool = False,
        show_remove: bool = False,
    ):
        """Create a Control-styled card group with Show/Hide All and optional Remove buttons."""
        group, vbox = create_section_card(margins=(8, 6, 8, 8), spacing=6)
        group.setSizePolicy(QSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred))

        header = QHBoxLayout()
        header.setSpacing(4)
        label = _ElidedLegendLabel(title_text)
        label.setStyleSheet(SECTION_TITLE_STYLE)
        header.addWidget(label, 1)

        btn_show = QPushButton("Show All")
        btn_hide = QPushButton("Hide All")
        btn_show.setStyleSheet(_COMPACT_LEGEND_BTN_STYLE)
        btn_hide.setStyleSheet(_COMPACT_LEGEND_BTN_STYLE)
        btn_show.setFixedHeight(22)
        btn_hide.setFixedHeight(22)
        header.addWidget(btn_show)
        header.addWidget(btn_hide)

        group._btn_remove_menu = None
        if show_remove:
            btn_remove = QPushButton("Remove \u25be")
            btn_remove.setStyleSheet(_COMPACT_LEGEND_BTN_STYLE)
            btn_remove.setFixedHeight(22)
            btn_remove.setToolTip(f"Remove layers from {title_text}")
            header.addWidget(btn_remove)
            group._btn_remove_menu = btn_remove

        vbox.addLayout(header)

        row_container = QVBoxLayout()
        row_container.setContentsMargins(0, 2, 0, 0)
        row_container.setSpacing(3)
        vbox.addLayout(row_container)

        self.content_layout.addWidget(group)
        group.hide()
        row_list: List[ViewerLegendRow] = []

        btn_show.clicked.connect(lambda: self._toggle_group(row_list, True))
        btn_hide.clicked.connect(lambda: self._toggle_group(row_list, False))

        if return_vbox:
            return group, row_container, row_list, vbox
        return group, row_container, row_list

    def _init_mosaic_samples_card(self) -> None:
        """Create compact searchable sample jump bar for fused Virtual Mosaic cohorts."""
        group, vbox = create_section_card(margins=(8, 6, 8, 8), spacing=6)
        group.setObjectName("MosaicSamplesCard")
        group.setSizePolicy(QSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred))

        hdr = QHBoxLayout()
        hdr.setContentsMargins(0, 0, 0, 0)
        hdr.setSpacing(4)
        self.lbl_mosaic_samples_header = _ElidedLegendLabel("Samples (0)")
        self.lbl_mosaic_samples_header.setStyleSheet(SECTION_TITLE_STYLE)
        hdr.addWidget(self.lbl_mosaic_samples_header, 1)

        self.btn_fit_mosaic = QPushButton("Fit Grid")
        self.btn_fit_mosaic.setStyleSheet(_COMPACT_LEGEND_BTN_STYLE)
        self.btn_fit_mosaic.setFixedHeight(22)
        self.btn_fit_mosaic.setToolTip("Fit full assembled mosaic grid in canvas view")
        self.btn_fit_mosaic.clicked.connect(self._on_reset_view_clicked)
        hdr.addWidget(self.btn_fit_mosaic)

        self.btn_zoom_mosaic_sample = QPushButton("Zoom")
        self.btn_zoom_mosaic_sample.setStyleSheet(_COMPACT_LEGEND_BTN_STYLE)
        self.btn_zoom_mosaic_sample.setFixedHeight(22)
        self.btn_zoom_mosaic_sample.setToolTip("Zoom canvas to selected sample")
        self.btn_zoom_mosaic_sample.clicked.connect(self._zoom_current_mosaic_sample)
        hdr.addWidget(self.btn_zoom_mosaic_sample)
        vbox.addLayout(hdr)

        nav = QHBoxLayout()
        nav.setContentsMargins(0, 0, 0, 0)
        nav.setSpacing(4)

        self.combo_mosaic_sample = QComboBox()
        cfg_combo_fn = getattr(_theme_mod, "configure_dark_combobox", None)
        if callable(cfg_combo_fn):
            cfg_combo_fn(self.combo_mosaic_sample)
        self.combo_mosaic_sample.setEditable(True)
        self.combo_mosaic_sample.setInsertPolicy(QComboBox.NoInsert)
        self.combo_mosaic_sample.setMinimumWidth(0)
        self.combo_mosaic_sample.setSizePolicy(
            QSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        )
        line_edit = self.combo_mosaic_sample.lineEdit()
        if line_edit is not None:
            line_edit.setPlaceholderText("Jump to sample...")
            line_edit.setClearButtonEnabled(True)
            line_edit.returnPressed.connect(self._zoom_current_mosaic_sample)
        completer = self.combo_mosaic_sample.completer()
        if completer is None:
            completer = QCompleter(self.combo_mosaic_sample.model(), self.combo_mosaic_sample)
            self.combo_mosaic_sample.setCompleter(completer)
        completer.setCaseSensitivity(Qt.CaseInsensitive)
        completer.setFilterMode(Qt.MatchContains)
        completer.setCompletionMode(QCompleter.PopupCompletion)
        completer.activated.connect(self._zoom_to_mosaic_sample_text)
        self.combo_mosaic_sample.activated.connect(self._on_mosaic_combo_activated)
        nav.addWidget(self.combo_mosaic_sample, 1)

        self.btn_prev_mosaic_sample = QPushButton("\u25c0")
        self.btn_prev_mosaic_sample.setStyleSheet(_COMPACT_LEGEND_BTN_STYLE)
        self.btn_prev_mosaic_sample.setFixedSize(22, 22)
        self.btn_prev_mosaic_sample.setToolTip("Previous sample in mosaic")
        self.btn_prev_mosaic_sample.clicked.connect(lambda: self._step_mosaic_sample(-1))
        nav.addWidget(self.btn_prev_mosaic_sample)

        self.btn_next_mosaic_sample = QPushButton("\u25b6")
        self.btn_next_mosaic_sample.setStyleSheet(_COMPACT_LEGEND_BTN_STYLE)
        self.btn_next_mosaic_sample.setFixedSize(22, 22)
        self.btn_next_mosaic_sample.setToolTip("Next sample in mosaic")
        self.btn_next_mosaic_sample.clicked.connect(lambda: self._step_mosaic_sample(1))
        nav.addWidget(self.btn_next_mosaic_sample)
        vbox.addLayout(nav)

        self.mosaic_samples_group = group
        self.content_layout.addWidget(self.mosaic_samples_group)
        self.mosaic_samples_group.hide()

    def _resolve_mosaic_sample_match(self, raw_text: str) -> Optional[str]:
        query = str(raw_text or "").strip()
        if not query or not self._mosaic_sample_names:
            return None
        if query in self._mosaic_sample_names:
            return query
        q_low = query.lower()
        for name in self._mosaic_sample_names:
            if name.lower() == q_low:
                return name
        for name in self._mosaic_sample_names:
            if q_low in name.lower():
                return name
        return None

    def _zoom_to_mosaic_sample_text(self, text: Any) -> None:
        matched = self._resolve_mosaic_sample_match(str(text or ""))
        if matched is None:
            return
        idx = self._mosaic_sample_names.index(matched)
        self.combo_mosaic_sample.blockSignals(True)
        self.combo_mosaic_sample.setCurrentIndex(idx)
        self.combo_mosaic_sample.setEditText(matched)
        self.combo_mosaic_sample.blockSignals(False)
        self.sampleZoomRequested.emit(matched)

    def _on_mosaic_combo_activated(self, index: int) -> None:
        if 0 <= int(index) < len(self._mosaic_sample_names):
            self.sampleZoomRequested.emit(self._mosaic_sample_names[int(index)])
        else:
            self._zoom_current_mosaic_sample()

    def _zoom_current_mosaic_sample(self) -> None:
        self._zoom_to_mosaic_sample_text(self.combo_mosaic_sample.currentText())

    def _step_mosaic_sample(self, delta: int) -> None:
        n = len(self._mosaic_sample_names)
        if n <= 0:
            return
        cur_match = self._resolve_mosaic_sample_match(
            self.combo_mosaic_sample.currentText()
        )
        cur_idx = (
            self._mosaic_sample_names.index(cur_match)
            if cur_match in self._mosaic_sample_names
            else max(0, self.combo_mosaic_sample.currentIndex())
        )
        next_idx = (cur_idx + int(delta)) % n
        target = self._mosaic_sample_names[next_idx]
        self.combo_mosaic_sample.blockSignals(True)
        self.combo_mosaic_sample.setCurrentIndex(next_idx)
        self.combo_mosaic_sample.setEditText(target)
        self.combo_mosaic_sample.blockSignals(False)
        self.sampleZoomRequested.emit(target)

    def _init_channel_controls(self, card_vbox: QVBoxLayout) -> None:
        """Insert the persistent channel search / Active / + Group bar into Channels card."""
        ctrl_bar = QHBoxLayout()
        ctrl_bar.setContentsMargins(0, 0, 0, 0)
        ctrl_bar.setSpacing(4)

        self.txt_channel_search = QLineEdit()
        self.txt_channel_search.setMinimumWidth(0)
        self.txt_channel_search.setPlaceholderText("Filter markers...")
        self.txt_channel_search.setClearButtonEnabled(True)
        self.txt_channel_search.textChanged.connect(lambda _t: self._apply_channel_filters())
        ctrl_bar.addWidget(self.txt_channel_search, stretch=1)

        self.btn_filter_active_channels = QPushButton("Active")
        self.btn_filter_active_channels.setCheckable(True)
        self.btn_filter_active_channels.setFixedHeight(22)
        self.btn_filter_active_channels.setStyleSheet(_FILTER_TOGGLE_STYLE)
        self.btn_filter_active_channels.setToolTip("Show only currently visible markers")
        self.btn_filter_active_channels.toggled.connect(
            lambda _checked: self._apply_channel_filters()
        )
        ctrl_bar.addWidget(self.btn_filter_active_channels)

        self.btn_new_channel_group = QPushButton("+ Group")
        self.btn_new_channel_group.setStyleSheet(_COMPACT_LEGEND_BTN_STYLE)
        self.btn_new_channel_group.setFixedHeight(22)
        self.btn_new_channel_group.setToolTip("Create a custom channel marker group")
        self.btn_new_channel_group.clicked.connect(self._on_new_channel_group_clicked)
        ctrl_bar.addWidget(self.btn_new_channel_group)

        # Insert right above self.channel_layout (index 1 after header)
        card_vbox.insertLayout(1, ctrl_bar)

    def _init_seg_quick_controls(self, quick_vbox: QVBoxLayout) -> None:
        """Populate mask render mode, opacity controls, and independent outer contour row."""
        mode_row = QHBoxLayout()
        mode_row.setContentsMargins(0, 0, 0, 0)
        mode_row.setSpacing(4)
        lbl_mode = _ElidedLegendLabel("Mask Mode:")
        lbl_mode.setSizePolicy(QSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred))
        lbl_mode.setStyleSheet(
            f"color: {COLOR_MUTED}; font-size: 11px; font-weight: bold; background-color: transparent;"
        )
        mode_row.addWidget(lbl_mode)

        self.btn_mask_filled = QPushButton("Filled")
        self.btn_mask_filled.setCheckable(True)
        self.btn_mask_filled.setChecked(True)
        self.btn_mask_filled.setFixedHeight(22)
        self.btn_mask_filled.setStyleSheet(_FILTER_TOGGLE_STYLE)
        self.btn_mask_filled.clicked.connect(lambda: self.set_mask_render_mode("filled"))
        mode_row.addWidget(self.btn_mask_filled)

        self.btn_mask_outline = QPushButton("Outline")
        self.btn_mask_outline.setCheckable(True)
        self.btn_mask_outline.setChecked(False)
        self.btn_mask_outline.setFixedHeight(22)
        self.btn_mask_outline.setStyleSheet(_FILTER_TOGGLE_STYLE)
        self.btn_mask_outline.clicked.connect(lambda: self.set_mask_render_mode("outline"))
        mode_row.addWidget(self.btn_mask_outline)
        mode_row.addStretch()
        quick_vbox.addLayout(mode_row)

        opac_row = QHBoxLayout()
        opac_row.setContentsMargins(0, 0, 0, 0)
        opac_row.setSpacing(4)

        lbl_nuc = QLabel("Nuc:")
        lbl_nuc.setStyleSheet(f"color: {COLOR_MUTED}; font-size: 11px; font-weight: bold;")
        opac_row.addWidget(lbl_nuc)

        self.spin_nuc_opacity = QDoubleSpinBox()
        self.spin_nuc_opacity.setRange(0.0, 1.0)
        self.spin_nuc_opacity.setSingleStep(0.05)
        self.spin_nuc_opacity.setDecimals(2)
        self.spin_nuc_opacity.setValue(0.80)
        self.spin_nuc_opacity.setMinimumWidth(52)
        self.spin_nuc_opacity.setMaximumWidth(64)
        self.spin_nuc_opacity.valueChanged.connect(
            lambda val: self._apply_mask_opacity("nuclear", float(val))
        )
        opac_row.addWidget(self.spin_nuc_opacity)

        lbl_cyto = QLabel("Cyto:")
        lbl_cyto.setStyleSheet(f"color: {COLOR_MUTED}; font-size: 11px; font-weight: bold;")
        opac_row.addWidget(lbl_cyto)

        self.spin_cyto_opacity = QDoubleSpinBox()
        self.spin_cyto_opacity.setRange(0.0, 1.0)
        self.spin_cyto_opacity.setSingleStep(0.05)
        self.spin_cyto_opacity.setDecimals(2)
        self.spin_cyto_opacity.setValue(0.50)
        self.spin_cyto_opacity.setMinimumWidth(52)
        self.spin_cyto_opacity.setMaximumWidth(64)
        self.spin_cyto_opacity.valueChanged.connect(
            lambda val: self._apply_mask_opacity("cytoplasm", float(val))
        )
        opac_row.addWidget(self.spin_cyto_opacity)
        opac_row.addStretch()
        quick_vbox.addLayout(opac_row)

        contour_row = QHBoxLayout()
        contour_row.setContentsMargins(0, 0, 0, 0)
        contour_row.setSpacing(4)

        self.chk_outer_contour = QCheckBox("Outer Contour")
        self.chk_outer_contour.setMinimumWidth(0)
        self.chk_outer_contour.setChecked(False)
        self.chk_outer_contour.setToolTip(
            "Overlay an independent outer cell boundary contour above mask, phenotype, and analyzer layers"
        )
        self.chk_outer_contour.toggled.connect(
            lambda _checked: self._emit_outer_contour_changed()
        )
        contour_row.addWidget(self.chk_outer_contour)

        self.btn_outer_contour_color = QLabel()
        self.btn_outer_contour_color.setFixedSize(16, 16)
        self.btn_outer_contour_color.setCursor(Qt.PointingHandCursor)
        self.btn_outer_contour_color.setToolTip("Select outer contour line color")
        self.btn_outer_contour_color.mousePressEvent = self._on_outer_contour_color_click
        self._refresh_outer_contour_swatch()
        contour_row.addWidget(self.btn_outer_contour_color)

        self.spin_outer_contour_width = QSpinBox()
        self.spin_outer_contour_width.setRange(1, 5)
        self.spin_outer_contour_width.setValue(1)
        self.spin_outer_contour_width.setSuffix(" px")
        self.spin_outer_contour_width.setMinimumWidth(52)
        self.spin_outer_contour_width.setMaximumWidth(64)
        self.spin_outer_contour_width.setToolTip("Outer contour thickness in pixels")
        self.spin_outer_contour_width.valueChanged.connect(
            lambda _val: self._emit_outer_contour_changed()
        )
        contour_row.addWidget(self.spin_outer_contour_width)
        contour_row.addStretch()
        quick_vbox.addLayout(contour_row)

    def _refresh_outer_contour_swatch(self) -> None:
        """Update stylesheet on the outer contour color swatch label."""
        self.btn_outer_contour_color.setStyleSheet(
            f"background-color: {self._outer_contour_color}; "
            "border: 1px solid #C8D0DC; border-radius: 3px;"
        )

    def _on_outer_contour_color_click(self, event: Any) -> None:
        """Open a color picker for the outer segmentation contour overlay."""
        if event is not None and hasattr(event, "button") and event.button() != Qt.LeftButton:
            return
        chosen = QColorDialog.getColor(
            QColor(self._outer_contour_color), self, "Select Outer Contour Color"
        )
        if chosen.isValid():
            self._outer_contour_color = chosen.name()
            self._refresh_outer_contour_swatch()
            self._emit_outer_contour_changed()
        return

    def _emit_outer_contour_changed(self) -> None:
        self.outerContourChanged.emit(
            bool(self.chk_outer_contour.isChecked()),
            str(self._outer_contour_color),
            int(self.spin_outer_contour_width.value()),
        )

    def set_outer_contour_state(
        self,
        enabled: bool,
        color: str = "#111111",
        width: int = 1,
        *,
        emit: bool = False,
    ) -> None:
        """Programmatically sync Outer Contour checkbox, swatch color, and width."""
        try:
            norm_color = mcolors.to_hex(str(color or "#111111"), keep_alpha=False)
        except Exception:
            norm_color = "#111111"
        try:
            clamped_w = max(1, min(5, int(width)))
        except (TypeError, ValueError):
            clamped_w = 1
        self._outer_contour_color = norm_color
        self._refresh_outer_contour_swatch()
        self.chk_outer_contour.blockSignals(True)
        self.spin_outer_contour_width.blockSignals(True)
        try:
            self.chk_outer_contour.setChecked(bool(enabled))
            self.spin_outer_contour_width.setValue(clamped_w)
        finally:
            self.chk_outer_contour.blockSignals(False)
            self.spin_outer_contour_width.blockSignals(False)
        if emit:
            self._emit_outer_contour_changed()

    def _init_segmentation_controls(self, card_vbox: QVBoxLayout) -> None:
        """Insert Tier 1 rendering quick-bar and Tier 2 collapsible sample accordion."""
        quick_frame = QFrame()
        quick_frame.setObjectName("MaskQuickBar")
        quick_frame.setStyleSheet(_MASK_QUICKBAR_STYLE)
        quick_vbox = QVBoxLayout(quick_frame)
        quick_vbox.setContentsMargins(6, 5, 6, 5)
        quick_vbox.setSpacing(4)
        self._init_seg_quick_controls(quick_vbox)

        # Insert quick bar above self.seg_layout
        card_vbox.insertWidget(1, quick_frame)

        # Tier 2 — Searchable Collapsible Per-Sample Accordion (below Tier 1 seg_layout)
        self.sample_masks_section = QWidget()
        self.sample_masks_section.setObjectName("SampleMasksSection")
        self.sample_masks_section.setStyleSheet(
            "QWidget#SampleMasksSection { background-color: transparent; }"
        )
        sample_vbox = QVBoxLayout(self.sample_masks_section)
        sample_vbox.setContentsMargins(0, 6, 0, 0)
        sample_vbox.setSpacing(5)

        sample_hdr = QHBoxLayout()
        sample_hdr.setContentsMargins(0, 0, 0, 0)
        sample_hdr.setSpacing(4)
        self.lbl_samples_header = _ElidedLegendLabel("Samples (0)")
        self.lbl_samples_header.setStyleSheet(
            f"color: {COLOR_PRIMARY}; font-size: 12px; font-weight: bold; background-color: transparent;"
        )
        sample_hdr.addWidget(self.lbl_samples_header, 1)

        self.btn_show_all_samples = QPushButton("Show All")
        self.btn_show_all_samples.setStyleSheet(_COMPACT_LEGEND_BTN_STYLE)
        self.btn_show_all_samples.setFixedHeight(22)
        self.btn_show_all_samples.clicked.connect(
            lambda: self.set_all_samples_visibility(True)
        )
        sample_hdr.addWidget(self.btn_show_all_samples)

        self.btn_hide_all_samples = QPushButton("Hide All")
        self.btn_hide_all_samples.setStyleSheet(_COMPACT_LEGEND_BTN_STYLE)
        self.btn_hide_all_samples.setFixedHeight(22)
        self.btn_hide_all_samples.clicked.connect(
            lambda: self.set_all_samples_visibility(False)
        )
        sample_hdr.addWidget(self.btn_hide_all_samples)
        sample_vbox.addLayout(sample_hdr)

        self.txt_sample_search = QLineEdit()
        self.txt_sample_search.setMinimumWidth(0)
        self.txt_sample_search.setPlaceholderText("Filter samples...")
        self.txt_sample_search.setClearButtonEnabled(True)
        self.txt_sample_search.textChanged.connect(self._filter_sample_groups)
        sample_vbox.addWidget(self.txt_sample_search)

        self.sample_accordion_layout = QVBoxLayout()
        self.sample_accordion_layout.setContentsMargins(0, 0, 0, 0)
        self.sample_accordion_layout.setSpacing(4)
        sample_vbox.addLayout(self.sample_accordion_layout)

        self.sample_masks_section.hide()
        card_vbox.addWidget(self.sample_masks_section)

    def _init_phenotype_controls(self, card_vbox: QVBoxLayout) -> None:
        """Insert compact Centroid Size control inside the Phenotypes card."""
        self.centroid_size_container = QWidget()
        self.centroid_size_container.setObjectName("CentroidSizeContainer")
        self.centroid_size_container.setStyleSheet(
            "QWidget#CentroidSizeContainer { background-color: transparent; }"
        )
        row = QHBoxLayout(self.centroid_size_container)
        row.setContentsMargins(0, 0, 0, 2)
        row.setSpacing(4)

        self.lbl_centroid_size = _ElidedLegendLabel("Centroid Size (px):")
        self.lbl_centroid_size.setSizePolicy(
            QSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
        )
        self.lbl_centroid_size.setStyleSheet(
            f"color: {COLOR_MUTED}; font-size: 11px; font-weight: bold; background-color: transparent;"
        )
        row.addWidget(self.lbl_centroid_size)

        self.spin_centroid_size = QDoubleSpinBox()
        self.spin_centroid_size.setRange(1.0, 200.0)
        self.spin_centroid_size.setDecimals(0)
        self.spin_centroid_size.setSingleStep(1.0)
        self.spin_centroid_size.setSuffix(" px")
        self.spin_centroid_size.setValue(6.0)
        self.spin_centroid_size.setMinimumWidth(68)
        self.spin_centroid_size.setMaximumWidth(84)
        self.spin_centroid_size.setToolTip(
            "Point diameter (px) for maskless centroid phenotype layers"
        )
        self.spin_centroid_size.valueChanged.connect(
            lambda val: self.centroidSizeChanged.emit(float(val))
        )
        row.addWidget(self.spin_centroid_size)
        row.addStretch()

        self.centroid_size_container.hide()
        card_vbox.insertWidget(1, self.centroid_size_container)

    def _effective_scale(self) -> float:
        return (
            self._scale_factor
            if (self._scale_calibrated and self._scale_factor > 0.0)
            else 1.0
        )

    def get_centroid_size_px(self) -> float:
        """Return the centroid point diameter converted back to pixel units."""
        eff = self._effective_scale()
        return max(1.0, float(self.spin_centroid_size.value()) / eff)

    def set_centroid_size_px(self, size_px: float, *, emit: bool = False) -> None:
        """Update centroid size spinbox from a pixel value, honoring active µm calibration."""
        try:
            px_val = max(1.0, min(200.0, float(size_px)))
        except (TypeError, ValueError):
            px_val = 6.0
        eff = self._effective_scale()
        disp_val = (px_val * eff) if self._scale_calibrated else float(round(px_val))
        clamped = max(
            float(self.spin_centroid_size.minimum()),
            min(float(self.spin_centroid_size.maximum()), disp_val),
        )
        if not emit:
            self.spin_centroid_size.blockSignals(True)
        try:
            self.spin_centroid_size.setValue(clamped)
        finally:
            if not emit:
                self.spin_centroid_size.blockSignals(False)

    def set_scale_calibration(self, scale_factor: float, calibrated: bool) -> None:
        """Rescale centroid size controls cleanly between px and µm units."""
        try:
            safe_scale = float(scale_factor)
        except (TypeError, ValueError):
            safe_scale = 1.0
        if not np.isfinite(safe_scale) or safe_scale <= 0.0:
            safe_scale = 1.0

        prev_eff = self._effective_scale()
        new_cal = bool(calibrated)
        new_eff = safe_scale if new_cal else 1.0
        px_val = max(1.0, float(self.spin_centroid_size.value()) / prev_eff)

        self._scale_factor = safe_scale
        self._scale_calibrated = new_cal

        self.lbl_centroid_size.setText(
            "Centroid Size (µm):" if new_cal else "Centroid Size (px):"
        )
        min_val = max(0.01, round(1.0 * new_eff, 2)) if new_cal else 1.0
        max_val = max(200.0, round(200.0 * new_eff, 2)) if new_cal else 200.0
        new_val = (px_val * new_eff) if new_cal else float(round(px_val))
        clamped = max(min_val, min(max_val, new_val))

        self.spin_centroid_size.blockSignals(True)
        try:
            self.spin_centroid_size.setRange(min_val, max_val)
            self.spin_centroid_size.setDecimals(2 if new_cal else 0)
            self.spin_centroid_size.setSuffix(" µm" if new_cal else " px")
            self.spin_centroid_size.setSingleStep(0.25 if new_cal else 1.0)
            self.spin_centroid_size.setValue(clamped)
        finally:
            self.spin_centroid_size.blockSignals(False)
        self.spin_centroid_size.setToolTip(
            "Point diameter (µm) for maskless centroid phenotype layers"
            if new_cal
            else "Point diameter (px) for maskless centroid phenotype layers"
        )

    def set_centroid_mode_active(
        self, active: bool, size: Optional[float] = None
    ) -> None:
        """Toggle visibility of Centroid Size control and optionally sync its px value."""
        self._centroid_mode_active = bool(active)
        if size is not None:
            self.set_centroid_size_px(float(size), emit=False)
        self.centroid_size_container.setVisible(self._centroid_mode_active)

    @contextmanager
    def suspend_refresh(self) -> Iterator[None]:
        """Batch high-frequency legend/colormap updates until the outermost block exits."""
        self._suspend_refresh_depth += 1
        was_updates_enabled = self.updatesEnabled()
        if self._suspend_refresh_depth == 1:
            self.setUpdatesEnabled(False)
        try:
            yield
        finally:
            self._suspend_refresh_depth = max(0, self._suspend_refresh_depth - 1)
            if self._suspend_refresh_depth == 0:
                if self._dirty_phenotype_layers:
                    from iris_viewer.core.layers import update_phenotype_labels_colormap

                    pending = list(self._dirty_phenotype_layers)
                    self._dirty_phenotype_layers.clear()
                    seen_ids: set[int] = set()
                    for p_lyr in pending:
                        if id(p_lyr) in seen_ids:
                            continue
                        seen_ids.add(id(p_lyr))
                        update_phenotype_labels_colormap(p_lyr, sync_visibility=True)
                if was_updates_enabled:
                    self.setUpdatesEnabled(True)
                if self._canvas_legend_dirty:
                    self._canvas_legend_dirty = False
                    self._refresh_canvas_legend_if_present()

    def _toggle_group(self, row_list: list, state: bool) -> None:
        target = Qt.Checked if state else Qt.Unchecked
        with self.suspend_refresh():
            for row in list(row_list):
                if row.checkbox.checkState() != target:
                    row.checkbox.setCheckState(target)
            if row_list is self.disagreement_rows:
                for row in list(self.disagreement_method_rows):
                    if row.checkbox.checkState() != target:
                        row.checkbox.setCheckState(target)

    # Layer event helpers

    @staticmethod
    def _disconnect_layer_callback(layer: Any, cb: Any) -> None:
        if layer is None or cb is None:
            return
        events = getattr(layer, "events", None)
        vis_ev = getattr(events, "visible", None)
        if vis_ev is not None and hasattr(vis_ev, "disconnect"):
            try:
                vis_ev.disconnect(cb)
            except Exception:
                pass

    def _unbind_layer_visibility(self, row: ViewerLegendRow) -> None:
        old_layer = getattr(row, "_bound_layer", None)
        old_cb = getattr(row, "_vis_callback", None)
        self._disconnect_layer_callback(old_layer, old_cb)
        for extra_lyr, extra_cb in getattr(row, "_extra_vis_bindings", ()) or ():
            self._disconnect_layer_callback(extra_lyr, extra_cb)
        row._bound_layer = None
        row._vis_callback = None
        row._extra_vis_bindings = []

    def _bind_layer_visibility(
        self,
        row: ViewerLegendRow,
        layer: Any,
        layers: Optional[Sequence[Any]] = None,
    ) -> None:
        if getattr(row, "_cn_id", None) is not None:
            self._unbind_layer_visibility(row)
            row._bound_layer = layer
            return
        extra_list = [lyr for lyr in (layers or ()) if lyr is not None]
        if (
            not extra_list
            and getattr(row, "_bound_layer", None) is layer
            and getattr(row, "_vis_callback", None)
        ):
            return
        self._unbind_layer_visibility(row)
        row._bound_layer = layer
        all_layers: List[Any] = []
        seen_ids: set[int] = set()
        for cand in [layer, *extra_list]:
            if cand is not None and id(cand) not in seen_ids:
                seen_ids.add(id(cand))
                all_layers.append(cand)
        if not all_layers:
            return

        if len(all_layers) == 1:
            target = all_layers[0]
            if hasattr(target, "events") and hasattr(target.events, "visible"):
                def on_layer_vis_change(
                    _event=None, target_lyr=target, target_row=row
                ) -> None:
                    if getattr(target_row, "_bound_layer", None) is not target_lyr:
                        return
                    if getattr(target_row, "_syncing_multi_vis", False):
                        return
                    if hasattr(target_lyr, "visible"):
                        vis = bool(target_lyr.visible)
                        if is_phenotype_labels_layer(target_lyr):
                            vis_map = (getattr(target_lyr, "metadata", None) or {}).get(
                                "phenotype_visible"
                            ) or {}
                            vis = vis and bool(vis_map.get(target_row.name, True))
                        if target_row.checkbox.isChecked() != vis:
                            target_row.set_checked_silent(vis)

                target.events.visible.connect(on_layer_vis_change)
                row._vis_callback = on_layer_vis_change
            return

        extra_bindings: List[Tuple[Any, Any]] = []
        for idx, target in enumerate(all_layers):
            if not (hasattr(target, "events") and hasattr(target.events, "visible")):
                continue

            def on_multi_vis_change(
                _event=None,
                target_row=row,
                bound_seq=tuple(all_layers),
            ) -> None:
                if getattr(target_row, "_syncing_multi_vis", False):
                    return
                vis_vals = []
                for lyr in bound_seq:
                    if not hasattr(lyr, "visible"):
                        continue
                    v = bool(lyr.visible)
                    if is_phenotype_labels_layer(lyr):
                        vis_map = (getattr(lyr, "metadata", None) or {}).get(
                            "phenotype_visible"
                        ) or {}
                        v = v and bool(vis_map.get(target_row.name, True))
                    vis_vals.append(v)
                if not vis_vals:
                    return
                vis = any(vis_vals)
                if target_row.checkbox.isChecked() != vis:
                    target_row.set_checked_silent(vis)

            target.events.visible.connect(on_multi_vis_change)
            if idx == 0 and target is layer:
                row._vis_callback = on_multi_vis_change
            else:
                extra_bindings.append((target, on_multi_vis_change))
        row._extra_vis_bindings = extra_bindings

    def _activate_bound_shapes_layer(self, row: ViewerLegendRow) -> None:
        """Select and activate the bound Shapes layer so the user can edit polygons directly."""
        viewer = getattr(self, "viewer", None) or getattr(self, "_viewer", None)
        if viewer is None or not hasattr(viewer, "layers"):
            return
        layers = viewer.layers
        layer = getattr(row, "_bound_layer", None)
        if layer is None or (hasattr(layers, "__contains__") and layer not in layers):
            for candidate in layers:
                if (
                    get_layer_base_name(candidate) == row.name
                    or getattr(candidate, "name", "") == row.name
                ):
                    layer = candidate
                    row._bound_layer = candidate
                    break
        if layer is None:
            return
        sel = getattr(layers, "selection", None)
        if sel is not None:
            try:
                sel.active = layer
            except Exception:
                pass
        layer_name = str(getattr(layer, "name", "") or row.name)
        if row.name in (
            "Segmentation Preview ROI",
            "Curation Selection ROI",
            "Density Inclusion ROIs",
            "Density Exclusion Holes",
        ) or layer_name in (
            "Segmentation Preview ROI",
            "Curation Selection ROI",
            "Density Inclusion ROIs",
            "Density Exclusion Holes",
        ):
            try:
                layer.visible = True
                if hasattr(layer, "mode"):
                    layer.mode = "select"
            except Exception:
                pass

    def _wire_shapes_click(self, row: ViewerLegendRow) -> None:
        if not getattr(row, "_shapes_click_wired", False):
            row.layerClicked.connect(
                lambda _name, target_row=row: self._activate_bound_shapes_layer(target_row)
            )
            row._shapes_click_wired = True
            row.setCursor(Qt.PointingHandCursor)
            row.label.setCursor(Qt.PointingHandCursor)
            row.label.setToolTip(f"{row.label.text()} - Click to select and edit ROI on canvas")

    # Layer Removal Selection, Shortcuts & Menus

    def _iter_all_removable_rows(self) -> List[ViewerLegendRow]:
        """Return all live removable rows across Legend sections."""
        out: List[ViewerLegendRow] = []
        for row_list in (
            self.seg_rows,
            self.disagreement_rows,
            self.disagreement_method_rows,
            self.ref_ct_rows,
            self.cn_rows,
            self.spatial_overlay_rows,
        ):
            for r in row_list:
                if getattr(r, "removable", False):
                    out.append(r)
        for sg in self.sample_group_widgets.values():
            for r in dict.values(sg.child_rows):
                if getattr(r, "removable", False):
                    out.append(r)
        return out

    def _iter_ordered_removable_rows(self) -> List[ViewerLegendRow]:
        """Return visible removable rows in top-to-bottom display order for Shift-selection."""
        ordered: List[ViewerLegendRow] = []
        for r in self.seg_rows:
            if getattr(r, "removable", False) and not r.isHidden():
                ordered.append(r)
        for sg in self.sample_group_widgets.values():
            if sg.expanded and not sg.isHidden():
                for disp in sg.iter_child_keys():
                    if dict.__contains__(sg.child_rows, disp):
                        cr = dict.__getitem__(sg.child_rows, disp)
                        if getattr(cr, "removable", False) and not cr.isHidden():
                            ordered.append(cr)
        for row_list in (
            self.disagreement_rows,
            self.disagreement_method_rows,
            self.ref_ct_rows,
            self.cn_rows,
            self.spatial_overlay_rows,
        ):
            for r in row_list:
                if getattr(r, "removable", False) and not r.isHidden():
                    ordered.append(r)
        return ordered

    def _discard_selected_row(self, row: Optional[ViewerLegendRow]) -> None:
        """Discard *row* from multi-selection tracking before widget deletion."""
        if row is None:
            return
        self._selected_removable_rows.discard(row)
        if self._last_selected_removable_row is row:
            self._last_selected_removable_row = None

    def _sync_selected_row_highlights(self) -> None:
        """Refresh visual selection highlights across all removable rows."""
        live_rows = set(self._iter_all_removable_rows())
        self._selected_removable_rows.intersection_update(live_rows)
        if self._last_selected_removable_row not in live_rows:
            self._last_selected_removable_row = None
        for r in live_rows:
            r.set_selected_highlight(r in self._selected_removable_rows)

    def _clear_removable_selection(self) -> None:
        """Clear multi-row selection without altering active-layer highlight."""
        if not self._selected_removable_rows and self._last_selected_removable_row is None:
            return
        self._selected_removable_rows.clear()
        self._last_selected_removable_row = None
        self._sync_selected_row_highlights()

    def _on_row_selection_clicked(
        self, row: ViewerLegendRow, modifiers: Any
    ) -> None:
        """Handle plain, Ctrl/Cmd, and Shift clicks for multi-row removal selection."""
        try:
            mods_int = int(getattr(modifiers, "value", modifiers) or 0)
        except (TypeError, ValueError):
            mods_int = 0
        ctrl_mask = _qt_flag_int(Qt.ControlModifier, Qt.MetaModifier)
        shift_mask = _qt_flag_int(Qt.ShiftModifier)
        is_ctrl = bool(mods_int & ctrl_mask)
        is_shift = bool(mods_int & shift_mask)

        self.setFocus(Qt.MouseFocusReason)

        if not getattr(row, "removable", False):
            self._clear_removable_selection()
            return

        if is_shift:
            ordered = self._iter_ordered_removable_rows()
            if (
                self._last_selected_removable_row in ordered
                and row in ordered
            ):
                idx_a = ordered.index(self._last_selected_removable_row)
                idx_b = ordered.index(row)
                lo, hi = min(idx_a, idx_b), max(idx_a, idx_b)
                if not is_ctrl:
                    self._selected_removable_rows.clear()
                for target_r in ordered[lo : hi + 1]:
                    self._selected_removable_rows.add(target_r)
            else:
                if not is_ctrl:
                    self._selected_removable_rows.clear()
                self._selected_removable_rows.add(row)
                self._last_selected_removable_row = row
        elif is_ctrl:
            if row in self._selected_removable_rows:
                self._selected_removable_rows.discard(row)
                if self._last_selected_removable_row is row:
                    self._last_selected_removable_row = next(
                        iter(self._selected_removable_rows), None
                    )
            else:
                self._selected_removable_rows.add(row)
                self._last_selected_removable_row = row
        else:
            self._selected_removable_rows = {row}
            self._last_selected_removable_row = row

        self._sync_selected_row_highlights()

    def keyPressEvent(self, event: Any) -> None:  # noqa: N802
        """Delete selected removable rows when Delete or Backspace is pressed."""
        key = event.key() if hasattr(event, "key") else None
        if key in (Qt.Key_Delete, Qt.Key_Backspace):
            if (
                not self.txt_channel_search.hasFocus()
                and not self.txt_sample_search.hasFocus()
                and self._selected_removable_rows
            ):
                self._request_remove_selected()
                event.accept()
                return
        super().keyPressEvent(event)

    def _resolve_row_click_target_name(self, row: ViewerLegendRow) -> str:
        """Resolve the layer or marker name to emit via ``layerSelected`` when *row* is clicked."""
        if (
            row.name in self._channel_registry
            or row in self.channel_rows
            or getattr(row, "_channel_group_name", None) is not None
        ):
            return row.name
        resolved = self._resolve_row_target_layers(row)
        if len(resolved) == 1:
            lname = str(getattr(resolved[0], "name", "") or "").strip()
            if lname:
                return lname
        if len(resolved) > 1:
            return row.name
        bound = getattr(row, "_bound_layer", None)
        bname = str(getattr(bound, "name", "") or "").strip() if bound is not None else ""
        return bname or row.name

    def _wire_row_interactions(self, row: ViewerLegendRow) -> None:
        """Connect click selection, multi-selection, remove button, and context menu on *row* once."""
        if getattr(row, "_iris_remove_wired", False):
            return
        row._iris_remove_wired = True
        row.layerClicked.connect(
            lambda _n, r=row: self.layerSelected.emit(
                self._resolve_row_click_target_name(r)
            )
        )
        row.selectionRequested.connect(
            lambda mods, r=row: self._on_row_selection_clicked(r, mods)
        )
        if getattr(row, "removable", False):
            row.removeRequested.connect(
                lambda r=row: self._request_remove_single_row(r)
            )
            row.setContextMenuPolicy(Qt.CustomContextMenu)
            row.customContextMenuRequested.connect(
                lambda pos, r=row: self._show_removable_row_context_menu(r, pos)
            )

    @staticmethod
    def _dedup_removable_layers(layers: Sequence[Any]) -> List[Any]:
        """Deduplicate layers while dropping protected raw channel and bounds layers."""
        out: List[Any] = []
        seen: set[int] = set()
        for lyr in layers:
            if lyr is None or id(lyr) in seen:
                continue
            if _is_protected_legend_target(lyr):
                continue
            seen.add(id(lyr))
            out.append(lyr)
        return out

    @staticmethod
    def _is_discrete_cn_layer(layer: Any) -> bool:
        """Return True when *layer* is a shared discrete Cellular Neighborhood overlay."""
        if layer is None:
            return False
        meta = getattr(layer, "metadata", None)
        if isinstance(meta, dict) and (
            isinstance(meta.get("niche_colors"), dict)
            or meta.get("overlay_mode") == "Discrete CNs (Moving Window / Leiden)"
            or bool(meta.get("iris_neighborhood_voronoi"))
            or bool(meta.get("iris_neighborhood_voronoi_raster"))
            or bool(meta.get("iris_neighborhood_points"))
        ):
            return True
        if get_layer_type(layer) in ("niche", "niches"):
            return True
        return get_layer_base_name(layer) in (
            "CN Labels",
            "CN Voronoi",
            "CN Centroids",
            "CN Overlay - Discrete",
        )

    @classmethod
    def _is_any_cn_layer(cls, layer: Any) -> bool:
        """Return True when *layer* is any discrete or continuous neighborhood overlay."""
        if cls._is_discrete_cn_layer(layer):
            return True
        meta = getattr(layer, "metadata", None)
        return isinstance(meta, dict) and bool(meta.get("iris_neighborhood_overlay"))

    def _resolve_phenotype_row_layers(self, row: ViewerLegendRow) -> List[Any]:
        """Resolve all bound or consolidated phenotype/centroid layers matching *row*."""
        out = list(self._resolve_row_target_layers(row))
        seen = {id(lyr) for lyr in out}
        if self.viewer is not None and hasattr(self.viewer, "layers"):
            for lyr in self.viewer.layers:
                if id(lyr) in seen:
                    continue
                if is_phenotype_labels_layer(lyr):
                    p_meta = getattr(lyr, "metadata", None) or {}
                    if row.name in (p_meta.get("type_to_rgba") or {}) or row.name in (
                        p_meta.get("phenotype_visible") or {}
                    ):
                        seen.add(id(lyr))
                        out.append(lyr)
                elif is_consolidated_centroid_layer(lyr):
                    c_meta = getattr(lyr, "metadata", None) or {}
                    leg = c_meta.get("_iris_phenotype_legend")
                    in_leg = (
                        row.name in leg
                        if isinstance(leg, dict)
                        else any(
                            (isinstance(it, dict) and it.get("name") == row.name)
                            or (
                                isinstance(it, (list, tuple))
                                and len(it) >= 1
                                and it[0] == row.name
                            )
                            for it in (leg or ())
                        )
                    )
                    if in_leg or row.name in (c_meta.get("phenotype_visible") or {}):
                        seen.add(id(lyr))
                        out.append(lyr)
        return out

    def _resolve_discrete_cn_layers_for_rows(
        self, cn_rows_subset: Sequence[ViewerLegendRow]
    ) -> List[Any]:
        """Resolve all shared discrete CN layers across *cn_rows_subset* and viewer."""
        out: List[Any] = []
        seen: set[int] = set()
        for r in cn_rows_subset:
            for lyr in self._resolve_row_target_layers(r):
                if lyr is not None and id(lyr) not in seen:
                    seen.add(id(lyr))
                    out.append(lyr)
        if self.viewer is not None and hasattr(self.viewer, "layers"):
            for lyr in self.viewer.layers:
                if id(lyr) not in seen and self._is_discrete_cn_layer(lyr):
                    seen.add(id(lyr))
                    out.append(lyr)
        return self._dedup_removable_layers(out)

    def _collect_targets_for_rows(
        self, rows: Sequence[ViewerLegendRow]
    ) -> Dict[str, Any]:
        """Collect full vs. partial removal targets and deferred specs for *rows*."""
        raw_layers: List[Any] = []
        pending_specs: List[Tuple[str, str]] = []
        seen_specs: set[Tuple[str, str]] = set()
        phenotype_categories: List[Tuple[str, List[Any]]] = []
        cn_categories: List[Tuple[int, str, List[Any]]] = []
        qc_methods: List[str] = []

        valid_rows = [
            r
            for r in rows
            if getattr(r, "removable", False)
            and not _is_protected_legend_target(r._bound_layer, r.name, r._layer_type)
        ]
        removing_set = set(valid_rows)

        live_ref_rows = [
            r for r in self.ref_ct_rows if getattr(r, "removable", False)
        ]
        ref_row_layers: Dict[ViewerLegendRow, List[Any]] = (
            {r: self._resolve_phenotype_row_layers(r) for r in live_ref_rows}
            if any(r in self.ref_ct_rows for r in valid_rows)
            else {}
        )

        live_disc_cn_rows = [
            r
            for r in self.cn_rows
            if getattr(r, "removable", False) and getattr(r, "_cn_id", None) is not None
        ]
        removing_disc_cn = [r for r in live_disc_cn_rows if r in removing_set]
        all_disc_cn_removed = bool(removing_disc_cn) and len(removing_disc_cn) == len(
            live_disc_cn_rows
        )
        shared_disc_cn_layers = (
            self._resolve_discrete_cn_layers_for_rows(live_disc_cn_rows)
            if removing_disc_cn
            else []
        )

        live_qc_method_rows = [
            r for r in self.disagreement_method_rows if getattr(r, "removable", False)
        ]
        removing_qc_methods = [r for r in live_qc_method_rows if r in removing_set]
        all_qc_methods_removed = bool(removing_qc_methods) and len(
            removing_qc_methods
        ) == len(live_qc_method_rows)

        if all_disc_cn_removed:
            raw_layers.extend(shared_disc_cn_layers)

        if all_qc_methods_removed:
            mc_layers: List[Any] = []
            for r in removing_qc_methods:
                mc_layers.extend(self._resolve_row_target_layers(r))
            if (
                not mc_layers
                and self.viewer is not None
                and hasattr(self.viewer, "layers")
                and "Method Comparison Overlay" in self.viewer.layers
            ):
                mc_layers.append(self.viewer.layers["Method Comparison Overlay"])
            if mc_layers:
                raw_layers.extend(mc_layers)
            else:
                qc_methods.extend(r.name for r in removing_qc_methods)

        for row in valid_rows:
            if row in self.ref_ct_rows:
                r_layers = ref_row_layers.get(row, [])
                partial_shared: List[Any] = []
                for lyr in r_layers:
                    sharing = [
                        other
                        for other, o_lyrs in ref_row_layers.items()
                        if any(x is lyr for x in o_lyrs)
                    ]
                    is_shared_multi = (
                        is_phenotype_labels_layer(lyr)
                        or is_consolidated_centroid_layer(lyr)
                        or len(sharing) > 1
                    )
                    if is_shared_multi and not all(s in removing_set for s in sharing):
                        partial_shared.append(lyr)
                    else:
                        raw_layers.append(lyr)
                if partial_shared or not r_layers:
                    phenotype_categories.append(
                        (row.name, self._dedup_removable_layers(partial_shared))
                    )
                continue

            if row in self.cn_rows and getattr(row, "_cn_id", None) is not None:
                if not all_disc_cn_removed or not shared_disc_cn_layers:
                    cn_categories.append(
                        (int(row._cn_id), row.name, list(shared_disc_cn_layers))
                    )
                continue

            if row in self.disagreement_method_rows:
                if not all_qc_methods_removed:
                    qc_methods.append(row.name)
                continue

            raw_layers.extend(self._resolve_row_target_layers(row))
            if row in self.seg_rows:
                raw_layers.extend(self._global_seg_layers.get(row.name, ()))
                for sn, sg in self.sample_group_widgets.items():
                    for disp, spec in sg._pending_specs.items():
                        if not spec.get("removable", True):
                            continue
                        spec_lyr = spec.get("layer")
                        if _is_protected_legend_target(
                            spec_lyr, disp, spec.get("layer_type", "")
                        ):
                            continue
                        if _resolve_seg_global_name(spec_lyr, disp) == row.name:
                            if spec_lyr is not None:
                                raw_layers.append(spec_lyr)
                            key = (sn, disp)
                            if key not in seen_specs:
                                seen_specs.add(key)
                                pending_specs.append(key)
            else:
                row_sn = getattr(row, "_sample_name", None)
                if row_sn and row_sn in self.sample_group_widgets:
                    sg = self.sample_group_widgets[row_sn]
                    if row.name in sg._pending_specs:
                        key = (row_sn, row.name)
                        if key not in seen_specs:
                            seen_specs.add(key)
                            pending_specs.append(key)

        return {
            "layers": self._dedup_removable_layers(raw_layers),
            "pending_specs": pending_specs,
            "phenotype_categories": phenotype_categories,
            "cn_categories": cn_categories,
            "qc_methods": _unique_ordered(qc_methods),
        }

    def _emit_remove_request(
        self,
        layers: Sequence[Any],
        *,
        pipelines: Sequence[str] = (),
        pending_specs: Sequence[Tuple[str, str]] = (),
        phenotype_categories: Sequence[Tuple[str, List[Any]]] = (),
        cn_categories: Sequence[Tuple[int, str, List[Any]]] = (),
        qc_methods: Sequence[str] = (),
        mode: str = "single",
    ) -> None:
        """Emit structured ``layersRemoveRequested`` payload."""
        clean_layers = self._dedup_removable_layers(layers)
        clean_pipelines = _unique_ordered(list(pipelines))
        clean_specs = list(dict.fromkeys((str(sn), str(dn)) for sn, dn in pending_specs))
        self.layersRemoveRequested.emit(
            {
                "layers": clean_layers,
                "pipelines": clean_pipelines,
                "pending_specs": clean_specs,
                "phenotype_categories": [
                    (str(cat), self._dedup_removable_layers(s_lyrs))
                    for cat, s_lyrs in phenotype_categories
                ],
                "cn_categories": [
                    (int(cid), str(cname), self._dedup_removable_layers(s_lyrs))
                    for cid, cname, s_lyrs in cn_categories
                ],
                "qc_methods": _unique_ordered(list(qc_methods)),
                "mode": str(mode or "single"),
            }
        )

    def _request_remove_single_row(self, row: ViewerLegendRow) -> None:
        if not getattr(row, "removable", False):
            return
        targets = self._collect_targets_for_rows([row])
        self._emit_remove_request(
            targets["layers"],
            pipelines=(),
            pending_specs=targets["pending_specs"],
            phenotype_categories=targets["phenotype_categories"],
            cn_categories=targets["cn_categories"],
            qc_methods=targets["qc_methods"],
            mode="single",
        )

    def _request_remove_selected(self) -> None:
        live_rows = [
            r
            for r in self._iter_all_removable_rows()
            if r in self._selected_removable_rows
        ]
        if not live_rows:
            return
        targets = self._collect_targets_for_rows(live_rows)
        self._emit_remove_request(
            targets["layers"],
            pipelines=(),
            pending_specs=targets["pending_specs"],
            phenotype_categories=targets["phenotype_categories"],
            cn_categories=targets["cn_categories"],
            qc_methods=targets["qc_methods"],
            mode="selected",
        )

    def remove_category_row(
        self,
        section: str,
        name: Optional[str] = None,
        *,
        cn_id: Optional[int] = None,
    ) -> None:
        """Remove one or all category sub-rows from ``ref_ct``, ``cn``, or ``qc_method``."""
        if section == "ref_ct":
            group, layout, row_list = (
                self.ref_ct_group,
                self.ref_ct_layout,
                self.ref_ct_rows,
            )
        elif section == "cn":
            group, layout, row_list = self.cn_group, self.cn_layout, self.cn_rows
        elif section == "qc_method":
            group, layout, row_list = (
                self.disagreement_group,
                self.disagreement_layout,
                self.disagreement_method_rows,
            )
        else:
            return

        for row in list(row_list):
            matched = (
                True
                if (name is None and cn_id is None)
                else (
                    (cn_id is not None and getattr(row, "_cn_id", None) == int(cn_id))
                    or (name is not None and row.name == name)
                )
            )
            if not matched:
                continue
            self._discard_selected_row(row)
            self._unbind_layer_visibility(row)
            row_list.remove(row)
            layout.removeWidget(row)
            row.hide()
            row.setParent(None)
            row.deleteLater()
            ctx = getattr(self, "ctx", None)
            if ctx is not None and section == "ref_ct":
                ms_svc = getattr(ctx, "multi_sample_svc", None)
                if ms_svc is not None and hasattr(ms_svc, "_added_master_legends"):
                    ms_svc._added_master_legends.discard(row.name)

        if section == "qc_method":
            if not self.disagreement_rows and not self.disagreement_method_rows:
                group.hide()
        elif not row_list:
            group.hide()

    def _collect_loaded_pipelines(self) -> Dict[str, Dict[str, bool]]:
        """Collect loaded segmentation pipelines and compartment flags in display order."""
        pipelines: Dict[str, Dict[str, bool]] = {}

        def _record(name: str, lyr: Any) -> None:
            p_name, comp = _parse_pipeline_and_compartment(name, lyr)
            if not p_name:
                return
            entry = pipelines.setdefault(
                p_name, {"nuclear": False, "cytoplasm": False}
            )
            if comp in ("nuclear", "cytoplasm"):
                entry[comp] = True

        for row in self.seg_rows:
            _record(row.name, row._bound_layer)
            for lyr in self._global_seg_layers.get(row.name, ()):
                _record(row.name, lyr)
        for sg in self.sample_group_widgets.values():
            for disp in sg.iter_child_keys():
                if dict.__contains__(sg.child_rows, disp):
                    cr = dict.__getitem__(sg.child_rows, disp)
                    _record(disp, cr._bound_layer)
                elif disp in sg._pending_specs:
                    _record(disp, sg._pending_specs[disp].get("layer"))
                for lyr in sg.child_layers.get(disp, ()):
                    _record(disp, lyr)
        if self.viewer is not None and hasattr(self.viewer, "layers"):
            for lyr in self.viewer.layers:
                _record(getattr(lyr, "name", ""), lyr)

        ctx = getattr(self, "ctx", None)
        state = getattr(ctx, "state", None) if ctx is not None else None
        seg_res = getattr(state, "segmentation_results", None) if state else None
        if isinstance(seg_res, dict):
            for p_name, res in seg_res.items():
                if not p_name or not isinstance(res, dict):
                    continue
                if res.get("nuclear") is None and res.get("cytoplasm") is None:
                    continue
                entry = pipelines.setdefault(
                    str(p_name), {"nuclear": False, "cytoplasm": False}
                )
                if res.get("nuclear") is not None:
                    entry["nuclear"] = True
                if res.get("cytoplasm") is not None:
                    entry["cytoplasm"] = True

        return pipelines

    @staticmethod
    def _format_pipeline_menu_label(
        pipeline_name: str, comps: Dict[str, bool]
    ) -> str:
        has_nuc = bool(comps.get("nuclear"))
        has_cyto = bool(comps.get("cytoplasm"))
        if has_nuc and has_cyto:
            return f"{pipeline_name} (Nuclear + Cyto)"
        if has_nuc:
            return f"{pipeline_name} (Nuclear)"
        if has_cyto:
            return f"{pipeline_name} (Cyto)"
        return pipeline_name

    def _collect_mask_targets_matching(
        self,
        predicate: Callable[[str, Any, str], Tuple[bool, Optional[str]]],
        *,
        require_removable: bool = True,
        initial_pipelines: Sequence[str] = (),
    ) -> Tuple[List[Any], List[str], List[Tuple[str, str]]]:
        """Collect matching segmentation/preview layers, pipelines, and Tier-2 pending specs."""
        raw_layers: List[Any] = []
        pipelines: List[str] = []
        seen_pipes: set[str] = set()
        pending_specs: List[Tuple[str, str]] = []
        seen_specs: set[Tuple[str, str]] = set()

        def _add_pipe(p_name: Optional[str]) -> None:
            if p_name and p_name not in seen_pipes:
                seen_pipes.add(p_name)
                pipelines.append(p_name)

        def _add_spec(sn: str, disp: str) -> None:
            key = (sn, disp)
            if key not in seen_specs:
                seen_specs.add(key)
                pending_specs.append(key)

        for p_init in initial_pipelines:
            _add_pipe(p_init)

        for row in self.seg_rows:
            if require_removable and not getattr(row, "removable", False):
                continue
            hit, p_name = predicate(row.name, row._bound_layer, row._layer_type)
            if hit:
                _add_pipe(p_name)
                targets = self._collect_targets_for_rows([row])
                raw_layers.extend(targets["layers"])
                raw_layers.extend(self._global_seg_layers.get(row.name, ()))
                for sp_sn, sp_disp in targets["pending_specs"]:
                    _add_spec(sp_sn, sp_disp)

        for sn, sg in self.sample_group_widgets.items():
            for disp, cr in list(dict.items(sg.child_rows)):
                if require_removable and not getattr(cr, "removable", False):
                    continue
                s_lyrs = sg.child_layers.get(disp, ())
                rep = s_lyrs[0] if s_lyrs else cr._bound_layer
                hit, p_name = predicate(disp, rep, cr._layer_type)
                if hit:
                    _add_pipe(p_name)
                    raw_layers.extend(self._resolve_row_target_layers(cr))
                    raw_layers.extend(s_lyrs)

            for disp, spec in list(sg._pending_specs.items()):
                if require_removable and not spec.get("removable", True):
                    continue
                s_lyrs = sg.child_layers.get(disp, ())
                rep = s_lyrs[0] if s_lyrs else spec.get("layer")
                spec_lt = str(spec.get("layer_type", "") or "")
                hit, p_name = predicate(disp, rep, spec_lt)
                if hit:
                    _add_pipe(p_name)
                    if rep is not None:
                        raw_layers.append(rep)
                    raw_layers.extend(s_lyrs)
                    _add_spec(sn, disp)

        if self.viewer is not None and hasattr(self.viewer, "layers"):
            for lyr in self.viewer.layers:
                hit, p_name = predicate(
                    getattr(lyr, "name", ""),
                    lyr,
                    get_layer_type(lyr) or "",
                )
                if hit:
                    _add_pipe(p_name)
                    raw_layers.append(lyr)

        return self._dedup_removable_layers(raw_layers), pipelines, pending_specs

    def _collect_layers_and_specs_for_pipeline(
        self, pipeline_name: str
    ) -> Tuple[List[Any], List[Tuple[str, str]]]:
        """Collect all layers and deferred specs belonging to *pipeline_name*."""
        layers, _, pending_specs = self._collect_mask_targets_matching(
            lambda name, lyr, _lt: (
                _parse_pipeline_and_compartment(name, lyr)[0] == pipeline_name,
                None,
            ),
            require_removable=False,
        )
        return layers, pending_specs

    def _collect_roi_preview_targets(
        self,
    ) -> Tuple[List[Any], List[Tuple[str, str]]]:
        """Collect all ROI preview layers and specs."""
        layers, _, pending_specs = self._collect_mask_targets_matching(
            lambda name, lyr, lt: (_is_roi_preview_target(lyr, name, lt), None),
        )
        return layers, pending_specs

    def _collect_all_mask_targets(
        self,
    ) -> Tuple[List[Any], List[str], List[Tuple[str, str]]]:
        """Collect all segmentation mask & preview targets, preserving bounds, boundaries, and QC."""
        init_pipes = list(self._collect_loaded_pipelines().keys())

        def _pred(name: str, lyr: Any, lt: str) -> Tuple[bool, Optional[str]]:
            if _is_protected_legend_target(lyr, name, lt) or _is_boundary_or_qc_target(
                lyr, name, lt
            ):
                return False, None
            p_name, _ = _parse_pipeline_and_compartment(name, lyr)
            if not p_name and not _is_roi_preview_target(lyr, name, lt):
                # In direct viewer scan, skip non-mask non-preview layers
                if lt not in ("", "segmentation", "roi_preview"):
                    return False, None
                if not p_name and lyr is not None and not _is_labels_seg_layer(lyr):
                    return False, None
            return True, p_name

        return self._collect_mask_targets_matching(_pred, initial_pipelines=init_pipes)

    def remove_pending_specs(self, pending_specs: Sequence[Any]) -> None:
        """Remove Tier-2 deferred child specs and empty sample cards cleanly."""
        if not pending_specs or not getattr(self, "sample_group_widgets", None):
            return
        for spec_ref in pending_specs:
            if isinstance(spec_ref, dict):
                sn = spec_ref.get("sample_name")
                disp = spec_ref.get("display_name")
            elif isinstance(spec_ref, (tuple, list)) and len(spec_ref) >= 2:
                sn, disp = spec_ref[0], spec_ref[1]
            else:
                continue
            sg = self.sample_group_widgets.get(sn)
            if sg is None:
                continue
            c_row = sg.remove_child_entry(disp)
            if c_row is not None:
                self._discard_selected_row(c_row)
                sg.body_layout.removeWidget(c_row)
                c_row.hide()
                c_row.setParent(None)
                c_row.deleteLater()
            sg.child_layers.pop(disp, None)
            if not sg.child_rows:
                self.sample_group_widgets.pop(sn, None)
                self.sample_accordion_layout.removeWidget(sg)
                sg.hide()
                sg.setParent(None)
                sg.deleteLater()
            else:
                sg.refresh_master_state()
        self.lbl_samples_header.setText(f"Samples ({len(self.sample_group_widgets)})")
        if not self.sample_group_widgets:
            self.sample_masks_section.hide()
        self._refresh_tier1_seg_checkboxes()
        if not self.seg_rows and not self.sample_group_widgets:
            self.seg_group.hide()

    def _collect_spatial_overlay_targets(self) -> List[Any]:
        """Collect removable layers from the Spatial Overlays section."""
        targets = [
            row for row in self.spatial_overlay_rows if getattr(row, "removable", False)
        ]
        return self._collect_targets_for_rows(targets)["layers"]

    def _collect_qc_overlay_targets(self) -> Tuple[List[Any], List[str]]:
        """Collect removable layers and QC methods from Disagreement & QC."""
        rows = [
            row
            for row in [*self.disagreement_rows, *self.disagreement_method_rows]
            if getattr(row, "removable", False)
        ]
        targets = self._collect_targets_for_rows(rows)
        raw_layers = list(targets["layers"])
        if self.viewer is not None and hasattr(self.viewer, "layers"):
            for lyr in self.viewer.layers:
                lt = get_layer_type(lyr)
                lbase = get_layer_base_name(lyr)
                if lt in (
                    "disagreement",
                    "disagreement_method_overlay",
                    "disagreement_isolation",
                    "review_bbox",
                ) or lbase in (
                    "Disagreement Heatmap",
                    "Disagreement Contours",
                    "Method Comparison Overlay",
                    "Active Disagreement Isolation",
                    "Review BBox",
                ):
                    raw_layers.append(lyr)
        return self._dedup_removable_layers(raw_layers), targets["qc_methods"]

    def _collect_all_phenotype_targets(
        self,
    ) -> Tuple[List[Any], List[Tuple[str, List[Any]]]]:
        """Collect removable backing phenotype/centroid layers and category entries."""
        rows = [row for row in self.ref_ct_rows if getattr(row, "removable", False)]
        targets = self._collect_targets_for_rows(rows)
        raw_layers = list(targets["layers"])
        if self.viewer is not None and hasattr(self.viewer, "layers"):
            for lyr in self.viewer.layers:
                if (
                    is_phenotype_labels_layer(lyr)
                    or is_consolidated_centroid_layer(lyr)
                    or get_layer_type(lyr) == "phenotype"
                ):
                    raw_layers.append(lyr)
        return self._dedup_removable_layers(raw_layers), targets["phenotype_categories"]

    def _collect_all_cn_targets(
        self,
    ) -> Tuple[List[Any], List[Tuple[int, str, List[Any]]]]:
        """Collect removable discrete & continuous neighborhood layers and category entries."""
        rows = [row for row in self.cn_rows if getattr(row, "removable", False)]
        targets = self._collect_targets_for_rows(rows)
        raw_layers = list(targets["layers"])
        if self.viewer is not None and hasattr(self.viewer, "layers"):
            for lyr in self.viewer.layers:
                if self._is_any_cn_layer(lyr):
                    raw_layers.append(lyr)
        return self._dedup_removable_layers(raw_layers), targets["cn_categories"]

    def _add_remove_selected_action(self, menu: QMenu) -> None:
        selected_rows = [
            r
            for r in self._iter_all_removable_rows()
            if r in self._selected_removable_rows
        ]
        n_sel = len(selected_rows)
        act_sel = QAction(f"Remove Selected ({n_sel})", menu)
        act_sel.setEnabled(n_sel > 0)
        act_sel.triggered.connect(lambda: self._request_remove_selected())
        menu.addAction(act_sel)

    def _build_seg_remove_menu(self) -> QMenu:
        """Build the dark-themed Segmentation Masks header Remove dropdown menu."""
        menu = QMenu(self)
        menu.setStyleSheet(DIALOG_DARK_THEME)
        self._add_remove_selected_action(menu)

        pipe_sub = QMenu("Remove Pipeline", menu)
        pipe_sub.setStyleSheet(DIALOG_DARK_THEME)
        loaded_pipes = self._collect_loaded_pipelines()
        if not loaded_pipes:
            act_none = QAction("(No pipelines loaded)", pipe_sub)
            act_none.setEnabled(False)
            pipe_sub.addAction(act_none)
        else:
            for p_name, comps in loaded_pipes.items():
                lbl = self._format_pipeline_menu_label(p_name, comps)
                act_p = QAction(lbl, pipe_sub)

                def _trigger_pipe(_checked=False, target_p=p_name) -> None:
                    p_layers, p_specs = self._collect_layers_and_specs_for_pipeline(
                        target_p
                    )
                    self._emit_remove_request(
                        p_layers,
                        pipelines=[target_p],
                        pending_specs=p_specs,
                        mode="pipeline",
                    )

                act_p.triggered.connect(_trigger_pipe)
                pipe_sub.addAction(act_p)
        menu.addMenu(pipe_sub)

        roi_layers, roi_specs = self._collect_roi_preview_targets()
        act_roi = QAction("Clear ROI Previews", menu)
        act_roi.setEnabled(bool(roi_layers or roi_specs))
        act_roi.triggered.connect(
            lambda _checked=False, lyrs=roi_layers, specs=roi_specs: self._emit_remove_request(
                lyrs,
                pipelines=(),
                pending_specs=specs,
                mode="clear_roi_previews",
            )
        )
        menu.addAction(act_roi)

        menu.addSeparator()

        all_layers, all_pipes, all_specs = self._collect_all_mask_targets()
        act_all = QAction("Remove All Masks", menu)
        act_all.setEnabled(bool(all_layers or all_pipes or all_specs))
        act_all.triggered.connect(
            lambda _checked=False, lyrs=all_layers, pipes=all_pipes, specs=all_specs: self._emit_remove_request(
                lyrs,
                pipelines=pipes,
                pending_specs=specs,
                mode="remove_all_masks",
            )
        )
        menu.addAction(act_all)
        return menu

    def _show_seg_remove_menu(self) -> None:
        btn = getattr(self, "btn_seg_remove_menu", None)
        if btn is None:
            return
        menu = self._build_seg_remove_menu()
        menu.exec(btn.mapToGlobal(btn.rect().bottomLeft()))

    def _build_disagreement_remove_menu(self) -> QMenu:
        """Build the dark-themed Disagreement & QC header Remove dropdown menu."""
        menu = QMenu(self)
        menu.setStyleSheet(DIALOG_DARK_THEME)
        self._add_remove_selected_action(menu)
        menu.addSeparator()

        all_layers, qc_methods = self._collect_qc_overlay_targets()
        act_all = QAction("Clear All QC Overlays", menu)
        act_all.setEnabled(
            bool(all_layers or self.disagreement_rows or self.disagreement_method_rows)
        )
        act_all.triggered.connect(
            lambda _checked=False, lyrs=all_layers, qm=qc_methods: self._emit_remove_request(
                lyrs,
                qc_methods=qm,
                mode="clear_all_qc",
            )
        )
        menu.addAction(act_all)
        return menu

    def _show_disagreement_remove_menu(self) -> None:
        btn = getattr(self, "btn_disagreement_remove_menu", None)
        if btn is None:
            return
        menu = self._build_disagreement_remove_menu()
        menu.exec(btn.mapToGlobal(btn.rect().bottomLeft()))

    def _build_ref_ct_remove_menu(self) -> QMenu:
        """Build the dark-themed Phenotypes header Remove dropdown menu."""
        menu = QMenu(self)
        menu.setStyleSheet(DIALOG_DARK_THEME)
        self._add_remove_selected_action(menu)
        menu.addSeparator()

        all_layers, pheno_cats = self._collect_all_phenotype_targets()
        act_all = QAction("Clear All Phenotypes", menu)
        act_all.setEnabled(bool(all_layers or self.ref_ct_rows))
        act_all.triggered.connect(
            lambda _checked=False, lyrs=all_layers, pc=pheno_cats: self._emit_remove_request(
                lyrs,
                phenotype_categories=pc,
                mode="clear_all_phenotypes",
            )
        )
        menu.addAction(act_all)
        return menu

    def _show_ref_ct_remove_menu(self) -> None:
        btn = getattr(self, "btn_ref_ct_remove_menu", None)
        if btn is None:
            return
        menu = self._build_ref_ct_remove_menu()
        menu.exec(btn.mapToGlobal(btn.rect().bottomLeft()))

    def _build_cn_remove_menu(self) -> QMenu:
        """Build the dark-themed Cellular Neighborhoods header Remove dropdown menu."""
        menu = QMenu(self)
        menu.setStyleSheet(DIALOG_DARK_THEME)
        self._add_remove_selected_action(menu)
        menu.addSeparator()

        all_layers, cn_cats = self._collect_all_cn_targets()
        act_all = QAction("Clear All Neighborhoods", menu)
        act_all.setEnabled(bool(all_layers or self.cn_rows))
        act_all.triggered.connect(
            lambda _checked=False, lyrs=all_layers, cc=cn_cats: self._emit_remove_request(
                lyrs,
                cn_categories=cc,
                mode="clear_all_cn",
            )
        )
        menu.addAction(act_all)
        return menu

    def _show_cn_remove_menu(self) -> None:
        btn = getattr(self, "btn_cn_remove_menu", None)
        if btn is None:
            return
        menu = self._build_cn_remove_menu()
        menu.exec(btn.mapToGlobal(btn.rect().bottomLeft()))

    def _build_spatial_remove_menu(self) -> QMenu:
        """Build the dark-themed Spatial Overlays header Remove dropdown menu."""
        menu = QMenu(self)
        menu.setStyleSheet(DIALOG_DARK_THEME)
        self._add_remove_selected_action(menu)
        menu.addSeparator()

        all_layers = self._collect_spatial_overlay_targets()
        act_all = QAction("Clear All Spatial Overlays", menu)
        act_all.setEnabled(bool(all_layers or self.spatial_overlay_rows))
        act_all.triggered.connect(
            lambda _checked=False, lyrs=all_layers: self._emit_remove_request(
                lyrs,
                pipelines=(),
                pending_specs=(),
                mode="clear_all_overlays",
            )
        )
        menu.addAction(act_all)
        return menu

    def _show_spatial_remove_menu(self) -> None:
        btn = getattr(self, "btn_spatial_remove_menu", None)
        if btn is None:
            return
        menu = self._build_spatial_remove_menu()
        menu.exec(btn.mapToGlobal(btn.rect().bottomLeft()))

    def _build_removable_row_context_menu(self, row: ViewerLegendRow) -> QMenu:
        """Build right-click removal context menu for a removable *ViewerLegendRow*."""
        menu = QMenu(self)
        menu.setStyleSheet(DIALOG_DARK_THEME)

        act_single = QAction("Remove Layer", menu)
        act_single.triggered.connect(
            lambda _checked=False, target_r=row: self._request_remove_single_row(target_r)
        )
        menu.addAction(act_single)

        p_name, _ = _parse_pipeline_and_compartment(row.name, row._bound_layer)
        if p_name:
            act_pipe = QAction(f'Remove Pipeline "{p_name}"', menu)

            def _trigger_row_pipe(_checked=False, target_p=p_name) -> None:
                p_layers, p_specs = self._collect_layers_and_specs_for_pipeline(target_p)
                self._emit_remove_request(
                    p_layers,
                    pipelines=[target_p],
                    pending_specs=p_specs,
                    mode="pipeline",
                )

            act_pipe.triggered.connect(_trigger_row_pipe)
            menu.addAction(act_pipe)

        self._add_remove_selected_action(menu)
        return menu

    def _show_removable_row_context_menu(self, row: ViewerLegendRow, pos: Any) -> None:
        if not getattr(row, "removable", False):
            return
        menu = self._build_removable_row_context_menu(row)
        menu.exec(row.mapToGlobal(pos))

    # Part A: Non-Exclusive User-Defined Channel Grouping

    def get_channel_groups(self) -> Dict[str, List[str]]:
        """Return a deep-ish copy of user-defined channel groups."""
        return {g: list(ms) for g, ms in self.channel_groups.items()}

    def set_channel_groups(
        self, groups: Optional[Dict[str, Sequence[str]]], emit: bool = False
    ) -> None:
        """Replace user-defined channel groups and rebuild channel display."""
        normalized: Dict[str, List[str]] = {}
        if isinstance(groups, dict):
            for g_name, members in groups.items():
                clean_g = str(g_name or "").strip()
                if not clean_g:
                    continue
                if isinstance(members, (list, tuple, set)):
                    normalized[clean_g] = _unique_ordered(list(members))
                else:
                    normalized[clean_g] = []
        self.channel_groups = normalized
        for g_name in normalized:
            self._group_expanded.setdefault(g_name, True)
        self._rebuild_channel_panel()
        if emit:
            self.channelGroupsChanged.emit(self.get_channel_groups())

    def create_channel_group(
        self, group_name: str, markers: Optional[List[str]] = None
    ) -> None:
        """Create a user-defined channel group (or append markers if it exists)."""
        clean_g = str(group_name or "").strip()
        if not clean_g:
            return
        new_markers = _unique_ordered(markers or [])
        if clean_g not in self.channel_groups:
            self.channel_groups[clean_g] = new_markers
        elif new_markers:
            existing = self.channel_groups[clean_g]
            for m in new_markers:
                if m not in existing:
                    existing.append(m)
        self._group_expanded[clean_g] = True
        self._rebuild_channel_panel()
        self.channelGroupsChanged.emit(self.get_channel_groups())

    def assign_marker_to_group(
        self, marker: str, group_name: str, member: bool = True
    ) -> None:
        """Add or remove *marker* from *group_name* without affecting other groups."""
        clean_m = str(marker or "").strip()
        clean_g = str(group_name or "").strip()
        if not clean_m or not clean_g:
            return
        changed = False
        if member:
            if clean_g not in self.channel_groups:
                self.channel_groups[clean_g] = [clean_m]
                self._group_expanded[clean_g] = True
                changed = True
            elif clean_m not in self.channel_groups[clean_g]:
                self.channel_groups[clean_g].append(clean_m)
                changed = True
        else:
            if clean_g in self.channel_groups and clean_m in self.channel_groups[clean_g]:
                self.channel_groups[clean_g].remove(clean_m)
                changed = True
        if changed:
            self._rebuild_channel_panel()
            self.channelGroupsChanged.emit(self.get_channel_groups())

    def remove_channel_group(self, group_name: str) -> None:
        """Delete a user-defined channel group (markers stay registered)."""
        if group_name in self.channel_groups:
            del self.channel_groups[group_name]
            self._group_expanded.pop(group_name, None)
            self._rebuild_channel_panel()
            self.channelGroupsChanged.emit(self.get_channel_groups())

    def rename_channel_group(self, old_name: str, new_name: str) -> None:
        """Rename a user-defined channel group cleanly while preserving order."""
        clean_new = str(new_name or "").strip()
        if old_name not in self.channel_groups or not clean_new or clean_new == old_name:
            return
        rebuilt: Dict[str, List[str]] = {}
        old_markers = list(self.channel_groups[old_name])
        old_exp = self._group_expanded.pop(old_name, True)
        if clean_new in self.channel_groups:
            for g, ms in self.channel_groups.items():
                if g == old_name:
                    continue
                if g == clean_new:
                    rebuilt[g] = _unique_ordered(list(ms) + old_markers)
                else:
                    rebuilt[g] = list(ms)
        else:
            for g, ms in self.channel_groups.items():
                if g == old_name:
                    rebuilt[clean_new] = old_markers
                else:
                    rebuilt[g] = list(ms)
        self.channel_groups = rebuilt
        self._group_expanded[clean_new] = old_exp
        self._rebuild_channel_panel()
        self.channelGroupsChanged.emit(self.get_channel_groups())

    def clear_channel_groups(self, emit: bool = True) -> None:
        """Clear all user-defined channel group definitions and render flat."""
        if not self.channel_groups:
            return
        self.channel_groups.clear()
        self._group_expanded.clear()
        self._rebuild_channel_panel()
        if emit:
            self.channelGroupsChanged.emit({})

    def solo_channel_group(self, group_name: str) -> None:
        """Show every registered marker in *group_name* and hide all other channels."""
        if group_name not in self.channel_groups:
            return
        target_set = set(self.channel_groups[group_name])
        with self.suspend_refresh():
            for marker in list(self._channel_registry.keys()):
                self._set_channel_visibility(marker, marker in target_set)

    def solo_single_channel(self, marker: str) -> None:
        """Show only *marker* and hide all other registered channels."""
        with self.suspend_refresh():
            for m in list(self._channel_registry.keys()):
                self._set_channel_visibility(m, m == marker)

    def _on_new_channel_group_clicked(self) -> None:
        markers = list(self._channel_registry.keys())
        dlg = _ChannelGroupDialog(
            markers=markers,
            title="Create Channel Group",
            parent=self,
        )
        if dlg.exec() == QDialog.Accepted:
            g_name = dlg.get_group_name()
            if g_name:
                self.create_channel_group(g_name, dlg.get_selected_markers())

    def _open_edit_group_dialog(self, group_name: str) -> None:
        if group_name not in self.channel_groups:
            return
        current_members = list(self.channel_groups[group_name])
        dlg = _ChannelGroupDialog(
            markers=list(self._channel_registry.keys()),
            initial_name=group_name,
            selected_markers=current_members,
            title=f"Edit Group: {group_name}",
            parent=self,
        )
        if dlg.exec() == QDialog.Accepted:
            new_name = dlg.get_group_name()
            new_members = _unique_ordered(dlg.get_selected_markers())
            if not new_name:
                return
            if new_name != group_name:
                self.channel_groups[group_name] = new_members
                self.rename_channel_group(group_name, new_name)
            else:
                self.channel_groups[group_name] = new_members
                self._rebuild_channel_panel()
                self.channelGroupsChanged.emit(self.get_channel_groups())

    def _prompt_rename_channel_group(self, group_name: str) -> None:
        if group_name not in self.channel_groups:
            return
        dlg = QInputDialog(self)
        dlg.setStyleSheet(DIALOG_DARK_THEME)
        dlg.setWindowTitle("Rename Channel Group")
        dlg.setLabelText(f"New name for '{group_name}':")
        dlg.setTextValue(group_name)
        if dlg.exec() == QInputDialog.Accepted:
            new_name = dlg.textValue().strip()
            if new_name and new_name != group_name:
                self.rename_channel_group(group_name, new_name)

    def _prompt_add_marker_to_new_group(self, marker: str) -> None:
        dlg = QInputDialog(self)
        dlg.setStyleSheet(DIALOG_DARK_THEME)
        dlg.setWindowTitle("Add to New Group")
        dlg.setLabelText(f"New group name for '{marker}':")
        if dlg.exec() == QInputDialog.Accepted:
            g_name = dlg.textValue().strip()
            if g_name:
                self.create_channel_group(g_name, [marker])

    def _remove_marker_from_all_groups(self, marker: str) -> None:
        changed = False
        for g_name in list(self.channel_groups.keys()):
            if marker in self.channel_groups[g_name]:
                self.channel_groups[g_name].remove(marker)
                changed = True
        if changed:
            self._rebuild_channel_panel()
            self.channelGroupsChanged.emit(self.get_channel_groups())

    def _build_group_context_menu(self, group_name: str) -> QMenu:
        """Build right-click context menu for a channel group header."""
        menu = QMenu(self)
        menu.setStyleSheet(DIALOG_DARK_THEME)

        act_rename = QAction("Rename Group...", menu)
        act_rename.triggered.connect(lambda: self._prompt_rename_channel_group(group_name))
        menu.addAction(act_rename)

        act_edit = QAction("Edit Group Markers...", menu)
        act_edit.triggered.connect(lambda: self._open_edit_group_dialog(group_name))
        menu.addAction(act_edit)

        menu.addSeparator()

        act_delete = QAction("Delete Group", menu)
        act_delete.triggered.connect(lambda: self.remove_channel_group(group_name))
        menu.addAction(act_delete)
        return menu

    def _show_group_context_menu(self, section: _ChannelGroupSection, pos) -> None:
        menu = self._build_group_context_menu(section.group_name)
        menu.exec(section.header_widget.mapToGlobal(pos))

    def _build_channel_context_menu(
        self, marker: str, current_group: Optional[str] = None
    ) -> QMenu:
        """Build right-click context menu for assigning a channel to groups."""
        menu = QMenu(self)
        menu.setStyleSheet(DIALOG_DARK_THEME)

        act_new_grp = QAction("+ Add to New Group...", menu)
        act_new_grp.triggered.connect(lambda: self._prompt_add_marker_to_new_group(marker))
        menu.addAction(act_new_grp)

        assign_sub = QMenu("Assign to Groups", menu)
        assign_sub.setStyleSheet(DIALOG_DARK_THEME)
        if not self.channel_groups:
            act_empty = QAction("(No groups defined)", assign_sub)
            act_empty.setEnabled(False)
            assign_sub.addAction(act_empty)
        else:
            for g_name, members in self.channel_groups.items():
                act_g = QAction(g_name, assign_sub)
                act_g.setCheckable(True)
                act_g.setChecked(marker in members)
                act_g.toggled.connect(
                    lambda checked, m=marker, g=g_name: self.assign_marker_to_group(
                        m, g, bool(checked)
                    )
                )
                assign_sub.addAction(act_g)
        menu.addMenu(assign_sub)

        if current_group and marker in self.channel_groups.get(current_group, []):
            act_rem_cur = QAction(f'Remove from "{current_group}"', menu)
            act_rem_cur.triggered.connect(
                lambda: self.assign_marker_to_group(marker, current_group, False)
            )
            menu.addAction(act_rem_cur)

        if any(marker in ms for ms in self.channel_groups.values()):
            act_rem_all = QAction("Remove from All Groups", menu)
            act_rem_all.triggered.connect(lambda: self._remove_marker_from_all_groups(marker))
            menu.addAction(act_rem_all)

        return menu

    def _show_channel_context_menu(self, row: ViewerLegendRow, pos) -> None:
        menu = self._build_channel_context_menu(
            row.name, current_group=getattr(row, "_channel_group_name", None)
        )
        menu.exec(row.mapToGlobal(pos))

    def _pick_channel_color(self, marker: str) -> None:
        entry = self._channel_registry.get(marker)
        cur_hex = entry["color"] if entry else "#FFFFFF"
        new_color = QColorDialog.getColor(
            QColor(cur_hex), self, f"Select Color: {marker}"
        )
        if new_color.isValid():
            self._apply_channel_color(marker, new_color.name())

    def _create_channel_row_instance(
        self, marker: str, group_name: Optional[str] = None
    ) -> ViewerLegendRow:
        entry = self._channel_registry[marker]
        row = ViewerLegendRow(
            marker,
            entry["color"],
            initial_visible=bool(entry["visible"]),
            removable=False,
        )
        row._layer_type = "image"
        row._bound_layer = entry["layer"]
        row._bound_layers = list(entry.get("layers") or [])
        row._channel_group_name = group_name
        row.setContextMenuPolicy(Qt.CustomContextMenu)
        row.customContextMenuRequested.connect(
            lambda pos, r=row: self._show_channel_context_menu(r, pos)
        )
        self._wire_row_interactions(row)
        row.layerDoubleClicked.connect(
            lambda _n, r=row: self._emit_row_layer_controls(r)
        )
        row.visibilityChanged.connect(
            lambda m, is_vis: self._set_channel_visibility(m, is_vis)
        )

        def _on_channel_user_toggled(checked: bool, m: str = marker) -> None:
            if checked:
                self._clear_removable_selection()
                self.layerSelected.emit(m)

        row.checkbox.userToggled.connect(_on_channel_user_toggled)
        row.colorChanged.connect(lambda m, hex_c: self._apply_channel_color(m, hex_c))
        self._channel_row_mirrors.setdefault(marker, []).append(row)
        return row

    def _clear_channel_ui(self) -> None:
        self.channel_rows.clear()
        self._channel_row_mirrors.clear()
        self._channel_group_widgets.clear()
        self._ungrouped_section = None
        _clear_layout(self.channel_layout)

    def _rebuild_channel_panel(self) -> None:
        """Rebuild Channels card widgets for current markers and user groups."""
        self._clear_channel_ui()
        if not self._channel_registry:
            self.channel_group.hide()
            return

        self.channel_group.show()
        canonical_by_marker: Dict[str, ViewerLegendRow] = {}

        if not self.channel_groups:
            for marker in self._channel_registry:
                row = self._create_channel_row_instance(marker, group_name=None)
                self.channel_layout.addWidget(row)
                canonical_by_marker[marker] = row
        else:
            for g_name, members in self.channel_groups.items():
                expanded = self._group_expanded.get(g_name, True)
                section = _ChannelGroupSection(g_name, expanded=expanded, show_solo=False)
                section.btn_expand.clicked.connect(
                    lambda _checked=False, g=g_name, s=section: self._on_group_expand_toggled(
                        g, s.expanded
                    )
                )
                if section.btn_solo is not None:
                    section.btn_solo.clicked.connect(
                        lambda _checked=False, g=g_name: self.solo_channel_group(g)
                    )
                section.checkbox.stateChanged.connect(
                    lambda st, g=g_name: self._on_channel_group_master_changed(g, st)
                )
                section.header_widget.setContextMenuPolicy(Qt.CustomContextMenu)
                section.header_widget.customContextMenuRequested.connect(
                    lambda pos, s=section: self._show_group_context_menu(s, pos)
                )

                for marker in members:
                    if marker not in self._channel_registry:
                        continue
                    row = self._create_channel_row_instance(marker, group_name=g_name)
                    section.body_layout.addWidget(row)
                    section.rows.append(row)

                self._channel_group_widgets[g_name] = section
                self.channel_layout.addWidget(section)

            u_sec = _ChannelGroupSection(
                "Channels",
                expanded=self._ungrouped_expanded,
                show_solo=False,
            )
            u_sec.btn_expand.clicked.connect(
                lambda _checked=False, s=u_sec: setattr(
                    self, "_ungrouped_expanded", s.expanded
                )
            )
            u_sec.checkbox.stateChanged.connect(self._on_ungrouped_master_changed)
            for marker in self._channel_registry:
                row = self._create_channel_row_instance(marker, group_name=None)
                u_sec.body_layout.addWidget(row)
                u_sec.rows.append(row)
                canonical_by_marker[marker] = row
            self._ungrouped_section = u_sec
            self.channel_layout.addWidget(u_sec)

        # Keep self.channel_rows holding exactly 1 canonical row per unique marker
        for marker in self._channel_registry:
            if marker in canonical_by_marker:
                self.channel_rows.append(canonical_by_marker[marker])

        self._refresh_channel_group_headers()
        self._apply_channel_filters()
        if self._active_layer is not None:
            self.set_active_layer(self._active_layer)

    def _on_group_expand_toggled(self, group_name: str, expanded: bool) -> None:
        self._group_expanded[group_name] = expanded

    def _on_channel_group_master_changed(self, group_name: str, state: int) -> None:
        if _state_matches(state, Qt.PartiallyChecked):
            return
        target_vis = _state_matches(state, Qt.Checked)
        with self.suspend_refresh():
            for marker in self.channel_groups.get(group_name, []):
                if marker in self._channel_registry:
                    self._set_channel_visibility(marker, target_vis)

    def _on_ungrouped_master_changed(self, state: int) -> None:
        if _state_matches(state, Qt.PartiallyChecked) or self._ungrouped_section is None:
            return
        target_vis = _state_matches(state, Qt.Checked)
        with self.suspend_refresh():
            for row in self._ungrouped_section.rows:
                self._set_channel_visibility(row.name, target_vis)

    def _refresh_channel_group_headers(self) -> None:
        for g_name, section in self._channel_group_widgets.items():
            registered_members = [
                m for m in self.channel_groups.get(g_name, []) if m in self._channel_registry
            ]
            active = sum(
                1 for m in registered_members if self._channel_registry[m]["visible"]
            )
            section.update_summary(active, len(registered_members))

        if self._ungrouped_section is not None:
            rows = self._ungrouped_section.rows
            active = sum(
                1
                for r in rows
                if self._channel_registry.get(r.name, {}).get("visible", False)
            )
            self._ungrouped_section.update_summary(active, len(rows))

    def _apply_channel_filters(self) -> None:
        query = self.txt_channel_search.text().strip().lower()
        active_only = self.btn_filter_active_channels.isChecked()

        def _row_matches(marker: str) -> bool:
            if query and query not in marker.lower():
                return False
            if active_only and not self._channel_registry.get(marker, {}).get("visible", False):
                return False
            return True

        if not self.channel_groups:
            for row in self.channel_rows:
                row.setVisible(_row_matches(row.name))
            return

        filtering = bool(query) or active_only
        for section in list(self._channel_group_widgets.values()) + (
            [self._ungrouped_section] if self._ungrouped_section is not None else []
        ):
            visible_in_sec = 0
            for row in section.rows:
                match = _row_matches(row.name)
                row.setVisible(match)
                if match:
                    visible_in_sec += 1
            if filtering:
                section.setVisible(visible_in_sec > 0)
                if visible_in_sec > 0:
                    section.body_widget.setVisible(True)
                    section.btn_expand.setText(_CHEVRON_EXPANDED)
            else:
                section.setVisible(True)
                section.set_expanded(
                    self._group_expanded.get(section.group_name, True)
                    if section is not self._ungrouped_section
                    else self._ungrouped_expanded
                )

    def _bind_channel_layer_visibility(self, marker: str, layer: Any) -> None:
        if layer is None:
            return
        for existing_lyr, _cb in self._bound_channel_layers:
            if existing_lyr is layer:
                return
        events = getattr(layer, "events", None)
        vis_ev = getattr(events, "visible", None)
        if vis_ev is not None and hasattr(vis_ev, "connect"):
            def _on_layer_vis(_event=None, target_lyr=layer, target_marker=marker) -> None:
                if self._syncing_channel_vis:
                    return
                if hasattr(target_lyr, "visible"):
                    self._sync_channel_vis_from_external(
                        target_marker, bool(target_lyr.visible)
                    )

            vis_ev.connect(_on_layer_vis)
            self._bound_channel_layers.append((layer, _on_layer_vis))

    def _sync_channel_vis_from_external(self, marker: str, is_vis: bool) -> None:
        entry = self._channel_registry.get(marker)
        if entry is None:
            return
        entry["visible"] = bool(is_vis)
        for row in self._channel_row_mirrors.get(marker, []):
            if row.checkbox.isChecked() != bool(is_vis):
                row.set_checked_silent(bool(is_vis))
        self._refresh_channel_group_headers()
        if self.btn_filter_active_channels.isChecked():
            self._apply_channel_filters()

    def _set_channel_visibility(self, marker: str, is_vis: bool) -> None:
        entry = self._channel_registry.get(marker)
        if entry is None:
            return
        if self._syncing_channel_vis:
            return
        self._syncing_channel_vis = True
        try:
            vis = bool(is_vis)
            entry["visible"] = vis
            if self.viewer is not None:
                for lyr in getattr(self.viewer, "layers", []):
                    if get_layer_base_name(lyr) == marker:
                        lyr.visible = vis
            for lyr in entry.get("layers", []):
                if hasattr(lyr, "visible") and bool(lyr.visible) != vis:
                    lyr.visible = vis
            for row in self._channel_row_mirrors.get(marker, []):
                if row.checkbox.isChecked() != vis:
                    row.set_checked_silent(vis)
            self._refresh_channel_group_headers()
            if self.btn_filter_active_channels.isChecked():
                self._apply_channel_filters()
        finally:
            self._syncing_channel_vis = False

    def _apply_channel_color(self, marker: str, hex_c: str) -> None:
        if self._syncing_channel_color:
            return
        self._syncing_channel_color = True
        try:
            entry = self._channel_registry.get(marker)
            if entry is not None:
                entry["color"] = hex_c
                for lyr in entry.get("layers", []):
                    self._apply_image_colormap(lyr, hex_c)
            if self.viewer is not None:
                for target_layer in getattr(self.viewer, "layers", []):
                    if get_layer_base_name(target_layer) == marker:
                        self._apply_image_colormap(target_layer, hex_c)

            self._persist_color_to_ctx(marker, hex_c, "image")

            for row in self._channel_row_mirrors.get(marker, []):
                row.update_swatch_display(hex_c)
            self.channelColorChanged.emit(marker, hex_c)
        finally:
            self._syncing_channel_color = False

    @staticmethod
    def _apply_image_colormap(layer: Any, hex_c: str) -> None:
        if layer is None or not hasattr(layer, "colormap"):
            return
        try:
            colors = np.array([[0, 0, 0, 0], list(mcolors.to_rgb(hex_c)) + [1]])
            layer.colormap = Colormap(colors, name=f"custom_{getattr(layer, 'name', 'layer')}")
        except Exception:
            pass

    def _persist_color_to_ctx(self, name: str, hex_c: str, cur_type: str) -> None:
        ctx = getattr(self, "ctx", None)
        if not ctx:
            return
        if cur_type == "image":
            if hasattr(ctx, "state"):
                if hasattr(ctx.state, "channel_colors"):
                    ctx.state.channel_colors[name] = hex_c
                    ctx.state.channel_colors[name.lower()] = hex_c
                    ctx.state.channel_colors[name.upper()] = hex_c
                if hasattr(ctx.state, "persistent_settings"):
                    colors = np.array([[0, 0, 0, 0], list(mcolors.to_rgb(hex_c)) + [1]])
                    cmap = Colormap(colors, name=f"custom_{name}")
                    ctx.state.persistent_settings.setdefault(name, {})["colormap"] = cmap
                    ctx.state.persistent_settings.setdefault(name.lower(), {})[
                        "colormap"
                    ] = cmap
                    ctx.state.persistent_settings.setdefault(name.upper(), {})[
                        "colormap"
                    ] = cmap
            if hasattr(ctx, "color_svc"):
                ctx.color_svc.default_colors[name] = hex_c
                ctx.color_svc.default_colors[name.lower()] = hex_c
                ctx.color_svc.default_colors[name.upper()] = hex_c
            if hasattr(ctx, "multi_sample_svc"):
                ctx.multi_sample_svc.DEFAULT_COLORS[name] = hex_c
                ctx.multi_sample_svc.DEFAULT_COLORS[name.lower()] = hex_c
                ctx.multi_sample_svc.DEFAULT_COLORS[name.upper()] = hex_c
        elif cur_type != "shapes":
            if hasattr(ctx, "state") and hasattr(ctx.state, "celltype_colors"):
                ctx.state.celltype_colors[name] = hex_c
                ctx.state.celltype_colors[name.lower()] = hex_c
            if hasattr(ctx, "color_svc"):
                ctx.color_svc.celltype_colors[name] = hex_c
                ctx.color_svc.celltype_colors[name.lower()] = hex_c
            if hasattr(ctx, "multi_sample_svc"):
                ctx.multi_sample_svc.CELLTYPE_COLORS[name] = hex_c
                ctx.multi_sample_svc.CELLTYPE_COLORS[name.lower()] = hex_c

    def add_channel_row(self, layer: Any, name: str, initial_color: str) -> None:
        """Add or update an imaging channel entry in the channels section."""
        self.channel_group.show()
        initial_vis = (
            bool(layer.visible) if (layer is not None and hasattr(layer, "visible")) else True
        )

        if name in self._channel_registry:
            entry = self._channel_registry[name]
            if initial_color:
                entry["color"] = initial_color
            if layer is not None:
                entry["layer"] = layer
                if all(lyr is not layer for lyr in entry["layers"]):
                    entry["layers"].append(layer)
                self._bind_channel_layer_visibility(name, layer)
            if layer is not None and hasattr(layer, "visible"):
                entry["visible"] = bool(layer.visible)
            for row in self._channel_row_mirrors.get(name, []):
                row._bound_layer = entry["layer"]
                row._bound_layers = list(entry.get("layers") or [])
                if initial_color:
                    row.update_swatch_display(initial_color)
                row.set_checked_silent(bool(entry["visible"]))
            self._refresh_channel_group_headers()
            self._apply_channel_filters()
            if self._active_layer is not None:
                self.set_active_layer(self._active_layer)
            return

        self._channel_registry[name] = {
            "layer": layer,
            "color": initial_color or "#FFFFFF",
            "visible": initial_vis,
            "layers": [layer] if layer is not None else [],
        }
        self._bind_channel_layer_visibility(name, layer)

        if not self.channel_groups:
            row = self._create_channel_row_instance(name, group_name=None)
            self.channel_layout.addWidget(row)
            self.channel_rows.append(row)
            self._apply_channel_filters()
            if self._active_layer is not None:
                self.set_active_layer(self._active_layer)
            return

        # Append incrementally to matching groups AND permanent Channels section
        matching_groups = [g for g, ms in self.channel_groups.items() if name in ms]
        if self._ungrouped_section is None or any(
            g_name not in self._channel_group_widgets for g_name in matching_groups
        ):
            self._rebuild_channel_panel()
            return
        for g_name in matching_groups:
            section = self._channel_group_widgets[g_name]
            g_row = self._create_channel_row_instance(name, group_name=g_name)
            section.body_layout.addWidget(g_row)
            section.rows.append(g_row)
        main_row = self._create_channel_row_instance(name, group_name=None)
        self._ungrouped_section.body_layout.addWidget(main_row)
        self._ungrouped_section.rows.append(main_row)
        self.channel_rows.append(main_row)
        self._refresh_channel_group_headers()
        self._apply_channel_filters()
        if self._active_layer is not None:
            self.set_active_layer(self._active_layer)

    def add_grouped_channel_row(
        self, layer: Any, name: str, initial_color: str, group_name: str = "Channels"
    ) -> None:
        """Register channel row without creating an automatic dictionary group."""
        self.add_channel_row(layer, name, initial_color)

    # Part B: 2-Tier Global + Collapsible Per-Sample Segmentation Masks

    def set_mask_render_mode(self, mode: str) -> None:
        """Toggle segmentation Labels layers between 'filled' (0) and 'outline' (2)."""
        norm = str(mode or "filled").strip().lower()
        is_outline = norm == "outline"
        self._mask_render_mode = "outline" if is_outline else "filled"
        contour_val = 2 if is_outline else 0

        self.btn_mask_filled.blockSignals(True)
        self.btn_mask_outline.blockSignals(True)
        self.btn_mask_filled.setChecked(not is_outline)
        self.btn_mask_outline.setChecked(is_outline)
        self.btn_mask_filled.blockSignals(False)
        self.btn_mask_outline.blockSignals(False)

        for lyr in self._iter_all_seg_layers():
            if _is_labels_seg_layer(lyr):
                try:
                    lyr.contour = contour_val
                except Exception:
                    pass

    def _apply_mask_opacity(self, compartment: str, value: float) -> None:
        is_cyto = compartment == "cytoplasm"
        for lyr in self._iter_all_seg_layers():
            if not _is_labels_seg_layer(lyr) or not hasattr(lyr, "opacity"):
                continue
            l_name = str(getattr(lyr, "name", "") or "").lower()
            l_base = get_layer_base_name(lyr)
            l_base_lower = l_base.lower()
            layer_is_cyto = "cyto" in l_name or "cyto" in l_base_lower
            if layer_is_cyto == is_cyto:
                try:
                    lyr.opacity = float(value)
                except Exception:
                    pass
                ctx = getattr(self, "ctx", None)
                if ctx is not None and hasattr(ctx, "state") and hasattr(
                    ctx.state, "persistent_settings"
                ):
                    ctx.state.persistent_settings.setdefault(l_base, {})["opacity"] = float(
                        value
                    )

    def _iter_all_seg_layers(self) -> List[Any]:
        seen_ids: set[int] = set()
        out: List[Any] = []
        if self.viewer is not None:
            for lyr in getattr(self.viewer, "layers", []):
                if id(lyr) not in seen_ids:
                    seen_ids.add(id(lyr))
                    out.append(lyr)
        for layers in self._global_seg_layers.values():
            for lyr in layers:
                if lyr is not None and id(lyr) not in seen_ids:
                    seen_ids.add(id(lyr))
                    out.append(lyr)
        for sg in self.sample_group_widgets.values():
            for layers in sg.child_layers.values():
                for lyr in layers:
                    if lyr is not None and id(lyr) not in seen_ids:
                        seen_ids.add(id(lyr))
                        out.append(lyr)
        return out

    def _find_matching_global_layers(self, global_name: str) -> List[Any]:
        seen_ids: set[int] = set()
        matches: List[Any] = []
        for lyr in self._global_seg_layers.get(global_name, []):
            if lyr is not None and id(lyr) not in seen_ids:
                seen_ids.add(id(lyr))
                matches.append(lyr)
        if self.viewer is not None:
            for lyr in getattr(self.viewer, "layers", []):
                if id(lyr) in seen_ids:
                    continue
                l_name = getattr(lyr, "name", "")
                if _resolve_seg_global_name(lyr, l_name) == global_name:
                    seen_ids.add(id(lyr))
                    matches.append(lyr)
        return matches

    def _find_sample_layers_for_display(
        self, sample_name: str, display_name: str
    ) -> List[Any]:
        sg = self.sample_group_widgets.get(sample_name)
        seen_ids: set[int] = set()
        matches: List[Any] = []
        if sg is not None:
            for lyr in sg.child_layers.get(display_name, []):
                if lyr is not None and id(lyr) not in seen_ids:
                    seen_ids.add(id(lyr))
                    matches.append(lyr)
        if self.viewer is not None:
            for lyr in getattr(self.viewer, "layers", []):
                if id(lyr) in seen_ids:
                    continue
                l_sn, l_disp = _resolve_seg_sample_info(lyr, getattr(lyr, "name", ""))
                if l_sn == sample_name and l_disp == display_name:
                    seen_ids.add(id(lyr))
                    matches.append(lyr)
        return matches

    def _bind_seg_layer_visibility(self, layer: Any) -> None:
        if layer is None:
            return
        for existing_lyr, _cb in self._bound_seg_layers:
            if existing_lyr is layer:
                return
        events = getattr(layer, "events", None)
        vis_ev = getattr(events, "visible", None)
        if vis_ev is not None and hasattr(vis_ev, "connect"):
            def _on_seg_layer_vis(_event=None, target_lyr=layer) -> None:
                if self._syncing_seg_vis:
                    return
                self._sync_seg_ui_from_layer(target_lyr)

            vis_ev.connect(_on_seg_layer_vis)
            self._bound_seg_layers.append((layer, _on_seg_layer_vis))

    def _sync_seg_ui_from_layer(self, layer: Any) -> None:
        if layer is None:
            return
        l_name = getattr(layer, "name", "")
        global_name = _resolve_seg_global_name(layer, l_name)
        sample_name, display_name = _resolve_seg_sample_info(layer, l_name)
        if sample_name and sample_name in self.sample_group_widgets:
            sg = self.sample_group_widgets[sample_name]
            child_row = sg.child_rows.get(display_name)
            if child_row is not None and hasattr(layer, "visible"):
                child_row.set_checked_silent(bool(layer.visible))
            sg.refresh_master_state()
        self._refresh_tier1_seg_checkboxes(only_name=global_name)

    def _refresh_tier1_seg_checkboxes(self, only_name: Optional[str] = None) -> None:
        for row in self.seg_rows:
            if only_name is not None and row.name != only_name:
                continue
            layers = self._find_matching_global_layers(row.name)
            vis_list = [bool(lyr.visible) for lyr in layers if hasattr(lyr, "visible")]
            if not vis_list:
                continue
            if all(vis_list):
                state = Qt.Checked
            elif any(vis_list):
                state = Qt.PartiallyChecked
            else:
                state = Qt.Unchecked
            if row.checkbox.checkState() != state:
                row.set_check_state_silent(state)

    @staticmethod
    def _set_layer_selection_scope(layer: Any, scope: str) -> None:
        """Record whether a mask layer was last toggled globally or per-sample."""
        if layer is None:
            return
        meta = getattr(layer, "metadata", None)
        if isinstance(meta, dict):
            meta["selection_scope"] = scope
        elif meta is None:
            try:
                layer.metadata = {"selection_scope": scope}
            except Exception:
                pass

    def _refresh_canvas_legend_if_present(self) -> None:
        """Refresh the attached on-canvas legend overlay when present."""
        if getattr(self, "_suspend_refresh_depth", 0) > 0:
            self._canvas_legend_dirty = True
            return
        cw = getattr(getattr(self, "ctx", None), "control_widget", None)
        if cw is None:
            return
        seen_ids: set[int] = set()
        for attr in ("custom_legend", "canvas_legend", "legend_overlay"):
            overlay = getattr(cw, attr, None)
            if overlay is None or id(overlay) in seen_ids:
                continue
            seen_ids.add(id(overlay))
            if hasattr(overlay, "refresh"):
                overlay.refresh()
            elif hasattr(overlay, "_update_legend"):
                overlay._update_legend()

    def _on_tier1_seg_toggled(self, global_name: str, is_vis: bool) -> None:
        if self._syncing_seg_vis:
            return
        self._syncing_seg_vis = True
        try:
            with self.suspend_refresh():
                vis = bool(is_vis)
                matched = self._find_matching_global_layers(global_name)
                for lyr in matched:
                    self._set_layer_selection_scope(lyr, "global")
                for lyr in matched:
                    if hasattr(lyr, "visible"):
                        lyr.visible = vis
                for sg in self.sample_group_widgets.values():
                    for disp_name in sg.iter_child_keys():
                        sample_lyrs = sg.child_layers.get(disp_name, ())
                        rep = sample_lyrs[0] if sample_lyrs else None
                        if rep is None and dict.__contains__(sg.child_rows, disp_name):
                            rep = getattr(dict.__getitem__(sg.child_rows, disp_name), "_bound_layer", None)
                        if _resolve_seg_global_name(rep, disp_name) == global_name:
                            sg.set_child_checked_silent(disp_name, vis)
                    sg.refresh_master_state()
                self._refresh_tier1_seg_checkboxes(only_name=global_name)
                self._refresh_canvas_legend_if_present()
        finally:
            self._syncing_seg_vis = False

    def _on_sample_child_toggled(
        self, sample_name: str, display_name: str, is_vis: bool
    ) -> None:
        if self._syncing_seg_vis:
            return
        self._syncing_seg_vis = True
        ms = getattr(getattr(self, "ctx", None), "multi_sample_svc", None)
        prev_suppress = getattr(ms, "_suppress_global_vis_sync", False) if ms else False
        try:
            if ms is not None:
                ms._suppress_global_vis_sync = True
            vis = bool(is_vis)
            sample_layers = self._find_sample_layers_for_display(sample_name, display_name)
            global_name = _resolve_seg_global_name(
                sample_layers[0] if sample_layers else None,
                display_name,
            )
            for lyr in self._find_matching_global_layers(global_name):
                self._set_layer_selection_scope(lyr, "sample")
            for lyr in sample_layers:
                self._set_layer_selection_scope(lyr, "sample")
            for lyr in sample_layers:
                if hasattr(lyr, "visible"):
                    lyr.visible = vis
            sg = self.sample_group_widgets.get(sample_name)
            if sg is not None:
                sg.refresh_master_state()
            self._refresh_tier1_seg_checkboxes()
            self._refresh_canvas_legend_if_present()
        finally:
            if ms is not None:
                ms._suppress_global_vis_sync = prev_suppress
            self._syncing_seg_vis = False

    def _set_samples_visibility_impl(
        self,
        sample_names: Sequence[str],
        visible: bool,
        *,
        selection_scope: Optional[str] = None,
    ) -> None:
        if self._syncing_seg_vis:
            return
        targets = [sn for sn in sample_names if sn in self.sample_group_widgets]
        if not targets and selection_scope != "global":
            return
        self._syncing_seg_vis = True
        ms = getattr(getattr(self, "ctx", None), "multi_sample_svc", None)
        prev_suppress = getattr(ms, "_suppress_global_vis_sync", False) if ms else False
        try:
            if ms is not None:
                ms._suppress_global_vis_sync = True
            vis = bool(visible)
            target_set = set(targets)
            layers_to_toggle: List[Any] = []
            seen_ids: set[int] = set()

            def _queue_layer(lyr: Any) -> None:
                if lyr is None or id(lyr) in seen_ids:
                    return
                seen_ids.add(id(lyr))
                layers_to_toggle.append(lyr)

            with self.suspend_refresh():
                for sample_name in targets:
                    sg = self.sample_group_widgets[sample_name]
                    for disp_name in sg.iter_child_keys():
                        for lyr in sg.child_layers.get(disp_name, []):
                            _queue_layer(lyr)
                        if dict.__contains__(sg.child_rows, disp_name):
                            _queue_layer(getattr(dict.__getitem__(sg.child_rows, disp_name), "_bound_layer", None))
                        sg.set_child_checked_silent(disp_name, vis)
                    sg.refresh_master_state()

                # Also catch any sample-tagged mask/bounds/boundary layers in viewer
                if self.viewer is not None:
                    layer_idx = get_viewer_layer_index(self.viewer)
                    candidate_layers = []
                    if layer_idx is not None and len(targets) <= 8:
                        seen_cand: set[int] = set()
                        for sn in targets:
                            for lyr in layer_idx.get_by_sample(sn):
                                if id(lyr) not in seen_cand:
                                    seen_cand.add(id(lyr))
                                    candidate_layers.append(lyr)
                    else:
                        candidate_layers = list(getattr(self.viewer, "layers", []))
                    for lyr in candidate_layers:
                        l_type = get_layer_type(lyr)
                        if l_type in ("channel", "phenotype"):
                            continue
                        l_sn, _ = _resolve_seg_sample_info(lyr, getattr(lyr, "name", ""))
                        if l_sn in target_set:
                            _queue_layer(lyr)

                if selection_scope == "global":
                    for lyr in self._iter_all_seg_layers():
                        if get_layer_type(lyr) not in ("channel", "phenotype"):
                            self._set_layer_selection_scope(lyr, "global")
                elif selection_scope:
                    for lyr in layers_to_toggle:
                        self._set_layer_selection_scope(lyr, selection_scope)

                for lyr in layers_to_toggle:
                    if hasattr(lyr, "visible"):
                        lyr.visible = vis

                self._refresh_tier1_seg_checkboxes()
                self._refresh_canvas_legend_if_present()
        finally:
            if ms is not None:
                ms._suppress_global_vis_sync = prev_suppress
            self._syncing_seg_vis = False

    def _on_sample_master_toggled(self, sample_name: str, is_vis: bool) -> None:
        self._set_samples_visibility_impl(
            [sample_name], is_vis, selection_scope="sample"
        )

    def set_all_samples_visibility(self, visible: bool) -> None:
        """Set visibility of all per-sample segmentation/reference layers and sync UI."""
        self._set_samples_visibility_impl(
            list(self.sample_group_widgets.keys()),
            visible,
            selection_scope="global",
        )

    def _on_seg_color_changed(
        self, global_name: str, hex_c: str, cur_type: str
    ) -> None:
        for target_layer in self._find_matching_global_layers(global_name):
            self._apply_seg_layer_color(target_layer, hex_c, cur_type)
        for row in self.seg_rows:
            if row.name == global_name:
                row.update_swatch_display(hex_c)
        for sg in self.sample_group_widgets.values():
            for disp_name in sg.iter_child_keys():
                s_lyrs = sg.child_layers.get(disp_name, ())
                rep = s_lyrs[0] if s_lyrs else None
                if rep is None and dict.__contains__(sg.child_rows, disp_name):
                    rep = getattr(dict.__getitem__(sg.child_rows, disp_name), "_bound_layer", None)
                if _resolve_seg_global_name(rep, disp_name) == global_name:
                    sg.set_child_color_display(disp_name, hex_c)
        self._refresh_canvas_legend_if_present()

    @staticmethod
    def _apply_seg_layer_color(target_layer: Any, hex_c: str, cur_type: str) -> None:
        if target_layer is None:
            return
        meta = getattr(target_layer, "metadata", None)
        prev_sync = getattr(target_layer, "_iris_prop_syncing", False)
        target_layer._iris_prop_syncing = True
        try:
            if cur_type == "points" or _is_points_layer(target_layer):
                try:
                    color_val: Any = hex_c
                    alpha: Optional[float] = None
                    if isinstance(meta, dict) and (
                        "phenotype_alpha" in meta or "cell_phenotypes" in meta
                    ):
                        try:
                            alpha = float(meta.get("phenotype_alpha", 0.5))
                        except (TypeError, ValueError):
                            alpha = 0.5
                        rgb = mcolors.to_rgb(hex_c)
                        color_val = [float(rgb[0]), float(rgb[1]), float(rgb[2]), alpha]
                    if hasattr(target_layer, "current_face_color"):
                        target_layer.current_face_color = color_val
                    data = getattr(target_layer, "data", None)
                    if (data is None or len(data) > 0) and hasattr(
                        target_layer, "face_color"
                    ):
                        if alpha is not None and data is not None and len(data) > 0:
                            target_layer.face_color = np.tile(
                                np.array(color_val, dtype=np.float32),
                                (len(data), 1),
                            )
                        else:
                            target_layer.face_color = color_val
                    if isinstance(meta, dict):
                        meta["legend_color"] = hex_c
                except Exception:
                    pass
                return
            if hasattr(target_layer, "shape_type") or (
                cur_type == "shapes"
                and not hasattr(target_layer, "colormap")
                and not _is_labels_seg_layer(target_layer)
            ):
                shape_types = {
                    str(st).lower()
                    for st in (getattr(target_layer, "shape_type", None) or [])
                }
                shapes_style = (
                    meta.get("shapes_style") if isinstance(meta, dict) else None
                )
                layer_type_meta = (
                    meta.get("layer_type") if isinstance(meta, dict) else None
                )
                layer_name = str(getattr(target_layer, "name", "") or "")
                is_line = (shapes_style == "line") or (
                    bool(shape_types) and shape_types <= {"line", "path"}
                )
                is_roi_outline = layer_type_meta in (
                    "bounds",
                    "tissue_boundary",
                    "review_bbox",
                    "roi_preview",
                    "artifact_annotations",
                ) or layer_name.startswith(
                    (
                        "Bounds",
                        "Boundary -",
                        "Review BBox",
                        "Segmentation Preview ROI",
                        "Curation Selection ROI",
                    )
                )
                is_density_roi = layer_name in (
                    "Density Inclusion ROIs",
                    "Density Exclusion Holes",
                )
                is_filled_polygon = (
                    not is_line
                    and not is_roi_outline
                    and not is_density_roi
                    and (
                        shapes_style == "filled_polygon"
                        or layer_type_meta == "spatial_overlay"
                    )
                )

                existing_alpha: Optional[float] = None
                try:
                    fc_arr = np.asarray(
                        getattr(target_layer, "face_color", []), dtype=float
                    )
                    if fc_arr.ndim == 2 and fc_arr.shape[0] > 0 and fc_arr.shape[1] >= 4:
                        alphas = fc_arr[:, 3]
                        pos_alphas = alphas[alphas > 0.0]
                        existing_alpha = (
                            float(np.median(pos_alphas))
                            if pos_alphas.size > 0
                            else float(fc_arr[0, 3])
                        )
                    elif fc_arr.ndim == 1 and fc_arr.shape[0] >= 4:
                        existing_alpha = float(fc_arr[3])
                except Exception:
                    existing_alpha = None

                if existing_alpha is None:
                    try:
                        cur_fc = getattr(target_layer, "current_face_color", None)
                        if cur_fc is not None:
                            existing_alpha = float(mcolors.to_rgba(cur_fc)[3])
                    except Exception:
                        existing_alpha = None

                if (
                    not is_line
                    and not is_roi_outline
                    and not is_density_roi
                    and not is_filled_polygon
                    and existing_alpha is not None
                    and existing_alpha >= 0.2
                ):
                    is_filled_polygon = True

                data = getattr(target_layer, "data", None)
                has_items = data is None or len(data) > 0

                if is_line:
                    if hasattr(target_layer, "current_edge_color"):
                        target_layer.current_edge_color = hex_c
                    if has_items:
                        target_layer.edge_color = hex_c
                elif is_density_roi:
                    default_alpha = 0.20 if "Exclusion" in layer_name else 0.15
                    alpha = (
                        existing_alpha
                        if (existing_alpha is not None and existing_alpha > 0.05)
                        else default_alpha
                    )
                    rgba = list(mcolors.to_rgb(hex_c)) + [alpha]
                    if hasattr(target_layer, "current_edge_color"):
                        target_layer.current_edge_color = hex_c
                    if hasattr(target_layer, "current_face_color"):
                        target_layer.current_face_color = rgba
                    if has_items:
                        target_layer.edge_color = hex_c
                        target_layer.face_color = rgba
                elif is_filled_polygon:
                    alpha = (
                        existing_alpha
                        if (existing_alpha is not None and existing_alpha > 0.10)
                        else 0.68
                    )
                    rgba = list(mcolors.to_rgb(hex_c)) + [alpha]
                    if hasattr(target_layer, "current_face_color"):
                        target_layer.current_face_color = rgba
                    if has_items:
                        target_layer.face_color = rgba
                else:
                    rgba_outline = list(mcolors.to_rgb(hex_c)) + [0.08]
                    if hasattr(target_layer, "current_edge_color"):
                        target_layer.current_edge_color = hex_c
                    if hasattr(target_layer, "current_face_color"):
                        target_layer.current_face_color = rgba_outline
                    if has_items:
                        target_layer.edge_color = hex_c
                        target_layer.face_color = rgba_outline

                if isinstance(meta, dict):
                    meta["legend_color"] = hex_c
            elif _is_labels_seg_layer(target_layer) and hasattr(target_layer, "refresh"):
                target_layer.refresh()
            elif (
                hasattr(target_layer, "colormap")
                and not hasattr(target_layer, "selected_label")
                and type(target_layer).__name__ != "Labels"
                and cur_type != "labels"
                and (cur_type == "image" or not _is_labels_seg_layer(target_layer))
            ):
                is_scalar_continuous = isinstance(meta, dict) and (
                    meta.get("scalar_mask") is True
                    or bool(meta.get("iris_neighborhood_overlay"))
                )
                if is_scalar_continuous:
                    rgb = np.asarray(mcolors.to_rgb(hex_c), dtype=np.float32)
                    colors = np.zeros((256, 4), dtype=np.float32)
                    ramps = np.linspace(0.15, 1.0, 255, dtype=np.float32)[:, None]
                    colors[1:, :3] = np.clip(ramps * rgb[None, :], 0.0, 1.0)
                    colors[1:, 3] = 1.0
                    interp = (
                        "zero"
                        if (isinstance(meta, dict) and meta.get("scalar_mask") is True)
                        else "linear"
                    )
                    target_layer.colormap = Colormap(
                        colors,
                        name=f"custom_{target_layer.name}",
                        interpolation=interp,
                    )
                else:
                    colors = np.array([[0, 0, 0, 0], list(mcolors.to_rgb(hex_c)) + [1]])
                    target_layer.colormap = Colormap(
                        colors, name=f"custom_{target_layer.name}"
                    )
                if isinstance(meta, dict):
                    meta["legend_color"] = hex_c
        finally:
            target_layer._iris_prop_syncing = prev_sync

    def _upsert_tier1_seg_row(
        self,
        layer: Any,
        global_name: str,
        initial_color: Optional[str] = "#888888",
        layer_type: str = "labels",
    ) -> ViewerLegendRow:
        self.seg_group.show()
        resolved_color = initial_color or "#888888"
        effective_type = (
            "shapes"
            if (layer_type == "shapes" or (layer is not None and hasattr(layer, "shape_type")))
            else layer_type
        )
        if layer is not None:
            tracked = self._global_seg_layers.setdefault(global_name, [])
            if all(lyr is not layer for lyr in tracked):
                tracked.append(layer)
            self._bind_seg_layer_visibility(layer)

        for existing in self.seg_rows:
            if existing.name == global_name:
                existing._layer_type = effective_type
                if layer is not None:
                    existing._bound_layer = layer
                if initial_color:
                    existing.update_swatch_display(initial_color)
                elif not existing.hex_color:
                    existing.update_swatch_display(resolved_color)
                if effective_type == "shapes":
                    self._wire_shapes_click(existing)
                self._refresh_tier1_seg_checkboxes(only_name=global_name)
                return existing

        initial_vis = (
            bool(layer.visible) if (layer is not None and hasattr(layer, "visible")) else True
        )
        removable = not _is_protected_legend_target(layer, global_name, effective_type)
        row = ViewerLegendRow(
            global_name,
            resolved_color,
            initial_visible=initial_vis,
            tristate=True,
            removable=removable,
        )
        row._layer_type = effective_type
        row._bound_layer = layer
        row._bound_layers = list(self._global_seg_layers.get(global_name, ()))
        self._wire_row_interactions(row)
        row.layerDoubleClicked.connect(
            lambda _n, r=row: self._emit_row_layer_controls(r)
        )
        if effective_type == "shapes":
            self._wire_shapes_click(row)

        row.visibilityChanged.connect(
            lambda n, is_vis: self._on_tier1_seg_toggled(n, is_vis)
        )
        row.colorChanged.connect(
            lambda n, hex_c, r=row: self._on_seg_color_changed(
                n, hex_c, getattr(r, "_layer_type", effective_type)
            )
        )
        self.seg_layout.addWidget(row)
        self.seg_rows.append(row)
        self._refresh_tier1_seg_checkboxes(only_name=global_name)
        return row

    def register_sample_mask_layer(
        self,
        sample_name: str,
        layer: Any,
        display_name: str,
        color: Optional[str] = "#888888",
        layer_type: str = "labels",
    ) -> None:
        """Register a per-sample mask/bounds/boundary layer in Tier 2 (collapsed) and Tier 1."""
        if _is_spatial_overlay_layer(layer):
            self.add_spatial_overlay_row(
                layer,
                display_name,
                initial_color=color or "#44AAFF",
                layer_type=layer_type,
            )
            return
        clean_sample = str(sample_name or "").strip()
        if not clean_sample:
            return
        resolved_color = color or "#888888"
        self.seg_group.show()
        self.sample_masks_section.show()

        global_name = _resolve_seg_global_name(layer, display_name)
        self._upsert_tier1_seg_row(
            layer, global_name, resolved_color, layer_type=layer_type
        )

        if clean_sample not in self.sample_group_widgets:
            sg = _SampleMaskGroupWidget(
                clean_sample,
                on_zoom=self.sampleZoomRequested.emit,
                on_master_toggle=self._on_sample_master_toggled,
            )
            self.sample_group_widgets[clean_sample] = sg
            self.sample_accordion_layout.addWidget(sg)
            self.lbl_samples_header.setText(f"Samples ({len(self.sample_group_widgets)})")
            self._filter_sample_groups(self.txt_sample_search.text())
        else:
            sg = self.sample_group_widgets[clean_sample]

        if layer is not None:
            s_layers = sg.child_layers.setdefault(display_name, [])
            if all(lyr is not layer for lyr in s_layers):
                s_layers.append(layer)
            self._bind_seg_layer_visibility(layer)

        initial_vis = (
            bool(layer.visible) if (layer is not None and hasattr(layer, "visible")) else True
        )

        def _build_child_row(
            dn: str,
            col: str,
            vis_flag: bool,
            ltype: str,
            lyr_obj: Any,
        ) -> ViewerLegendRow:
            c_removable = not _is_protected_legend_target(lyr_obj, dn, ltype)
            c_row = ViewerLegendRow(
                dn,
                col,
                initial_visible=vis_flag,
                removable=c_removable,
            )
            c_row._layer_type = ltype
            c_row._sample_name = clean_sample
            c_row._bound_layer = lyr_obj
            c_row._bound_layers = list(sg.child_layers.get(dn, ()))
            self._wire_row_interactions(c_row)
            c_row.layerDoubleClicked.connect(
                lambda _n, r=c_row: self._emit_row_layer_controls(r)
            )
            c_row.visibilityChanged.connect(
                lambda _n, is_vis, sn=clean_sample, dname=dn: self._on_sample_child_toggled(
                    sn, dname, is_vis
                )
            )

            def _on_child_color(
                _n: str,
                hex_c: str,
                sn: str = clean_sample,
                dname: str = dn,
                r: ViewerLegendRow = c_row,
            ) -> None:
                c_type = getattr(r, "_layer_type", ltype)
                for match_lyr in self._find_sample_layers_for_display(sn, dname):
                    self._apply_seg_layer_color(match_lyr, hex_c, c_type)
                self._refresh_canvas_legend_if_present()

            c_row.colorChanged.connect(_on_child_color)
            return c_row

        if sg.expanded or dict.__contains__(sg.child_rows, display_name):
            if dict.__contains__(sg.child_rows, display_name):
                child_row = dict.__getitem__(sg.child_rows, display_name)
                child_row._layer_type = layer_type
                if layer is not None:
                    child_row._bound_layer = layer
                if color:
                    child_row.update_swatch_display(color)
                elif not child_row.hex_color:
                    child_row.update_swatch_display(resolved_color)
                if layer is not None and hasattr(layer, "visible"):
                    child_row.set_checked_silent(initial_vis)
            else:
                child_row = _build_child_row(
                    display_name, resolved_color, initial_vis, layer_type, layer
                )
                sg.body_layout.addWidget(child_row)
                dict.__setitem__(sg.child_rows, display_name, child_row)
        else:
            sg.set_pending_child_spec(
                display_name,
                color=color or resolved_color,
                initial_vis=initial_vis,
                layer_type=layer_type,
                layer=layer,
                row_factory=_build_child_row,
                removable=not _is_protected_legend_target(
                    layer, display_name, layer_type
                ),
            )

        sg.refresh_master_state()
        self._refresh_tier1_seg_checkboxes(only_name=global_name)

    def set_mosaic_samples(self, sample_names: Sequence[str]) -> None:
        """Populate the compact top-level Samples navigator for Virtual Mosaic cohorts."""
        cleaned = _unique_ordered(
            [str(sn or "").strip() for sn in (sample_names or ()) if str(sn or "").strip()]
        )
        prev_sel = self.combo_mosaic_sample.currentText().strip()
        self._mosaic_sample_names = cleaned
        self.combo_mosaic_sample.blockSignals(True)
        try:
            self.combo_mosaic_sample.clear()
            if cleaned:
                self.combo_mosaic_sample.addItems(cleaned)
                idx = cleaned.index(prev_sel) if prev_sel in cleaned else 0
                self.combo_mosaic_sample.setCurrentIndex(idx)
        finally:
            self.combo_mosaic_sample.blockSignals(False)
        n = len(cleaned)
        self.lbl_mosaic_samples_header.setText(f"Samples ({n})")
        self.btn_prev_mosaic_sample.setEnabled(n > 1)
        self.btn_next_mosaic_sample.setEnabled(n > 1)
        self.btn_zoom_mosaic_sample.setEnabled(n > 0)
        self.mosaic_samples_group.setVisible(n > 0)

    def register_mosaic_sample(self, sample_name: str) -> None:
        """Register a Virtual Mosaic sample in the compact Samples navigator card."""
        clean_sample = str(sample_name or "").strip()
        if not clean_sample:
            return
        if clean_sample not in self._mosaic_sample_names:
            self.set_mosaic_samples([*self._mosaic_sample_names, clean_sample])

    def _collapse_all_samples(self) -> None:
        for sg in self.sample_group_widgets.values():
            sg.set_expanded(False)

    def _filter_sample_groups(self, text: str) -> None:
        query = text.strip().lower()
        for sample_name, sg in self.sample_group_widgets.items():
            sg.setVisible(not query or query in sample_name.lower())

    def add_spatial_overlay_row(
        self,
        layer: Any,
        name: str,
        initial_color: Optional[str] = "#44AAFF",
        layer_type: str = "image",
    ) -> None:
        """Add a scalar/continuous overlay entry to the Spatial Overlays section."""
        eff_name = _resolve_seg_global_name(layer, name)
        resolved_color = initial_color or "#44AAFF"
        self._add_layer_row(
            layer,
            eff_name,
            resolved_color,
            self.spatial_overlay_group,
            self.spatial_overlay_layout,
            self.spatial_overlay_rows,
            layer_type=layer_type,
        )

    def add_segmentation_row(
        self,
        layer: Any,
        name: str,
        initial_color: Optional[str] = "#888888",
        layer_type: str = "labels",
    ) -> None:
        """Add a single-cell segmentation mask or ROI entry to the segmentation section."""
        if _is_spatial_overlay_layer(layer):
            self.add_spatial_overlay_row(
                layer,
                name,
                initial_color=initial_color or "#44AAFF",
                layer_type=layer_type,
            )
            return
        resolved_color = initial_color or "#888888"
        global_name = _resolve_seg_global_name(layer, name)
        self._upsert_tier1_seg_row(
            layer, global_name, resolved_color, layer_type=layer_type
        )
        sample_name, display_name = _resolve_seg_sample_info(layer, name)
        if sample_name:
            self.register_sample_mask_layer(
                sample_name,
                layer,
                display_name,
                resolved_color,
                layer_type=layer_type,
            )

    def add_ref_row(
        self,
        layer: Any,
        name: str,
        initial_color: Optional[str] = "#888888",
        layer_type: str = "labels",
    ) -> None:
        """Add a segmentation/reference/bounds/boundary row to the segmentation section."""
        if _is_spatial_overlay_layer(layer):
            self.add_spatial_overlay_row(
                layer,
                name,
                initial_color=initial_color or "#44AAFF",
                layer_type=layer_type,
            )
            return
        self.add_segmentation_row(
            layer,
            name,
            initial_color or "#888888",
            layer_type=layer_type,
        )

    # Generic Group Rows (Disagreement & QC, Phenotypes, Neighborhoods)

    def _merge_bound_layers(
        self,
        existing_layers: Sequence[Any],
        layer: Any,
        layers: Optional[Sequence[Any]],
    ) -> List[Any]:
        """Merge active bound layers while pruning removed viewer layers."""
        viewer = getattr(self, "viewer", None)
        active_ids: Optional[set[int]] = None
        if viewer is not None and hasattr(viewer, "layers"):
            active_ids = {id(lyr) for lyr in viewer.layers}

        merged: List[Any] = []
        seen_ids: set[int] = set()
        for prev in existing_layers or ():
            if prev is None or id(prev) in seen_ids:
                continue
            if active_ids is not None and id(prev) not in active_ids:
                continue
            seen_ids.add(id(prev))
            merged.append(prev)
        for cand in [layer, *(layers or ())]:
            if cand is None or id(cand) in seen_ids:
                continue
            seen_ids.add(id(cand))
            merged.append(cand)
        return merged

    def _resolve_row_target_layers(self, row: ViewerLegendRow) -> List[Any]:
        """Resolve all live Napari layers bound to a legend *row*."""
        viewer = getattr(self, "viewer", None) or getattr(self, "_viewer", None)
        active_ids: Optional[set[int]] = None
        if viewer is not None and hasattr(viewer, "layers"):
            active_ids = {id(lyr) for lyr in viewer.layers}

        candidates: List[Any] = []
        primary = getattr(row, "_bound_layer", None)
        if primary is not None:
            candidates.append(primary)
        candidates.extend(getattr(row, "_bound_layers", ()) or ())

        row_name = getattr(row, "name", "")
        if row_name and row_name in self._channel_registry and (
            row in self.channel_rows
            or row in self._channel_row_mirrors.get(row_name, ())
            or getattr(row, "_channel_group_name", None) is not None
        ):
            candidates.extend(self._channel_registry[row_name].get("layers", ()))
        if row in self.seg_rows:
            candidates.extend(self._global_seg_layers.get(row_name, ()))
        for sg in self.sample_group_widgets.values():
            if dict.__contains__(sg.child_rows, row_name) and (
                dict.__getitem__(sg.child_rows, row_name) is row
            ):
                candidates.extend(sg.child_layers.get(row_name, ()))

        resolved: List[Any] = []
        seen: set[int] = set()
        for lyr in candidates:
            if lyr is None or id(lyr) in seen:
                continue
            if active_ids is not None and id(lyr) not in active_ids:
                continue
            seen.add(id(lyr))
            resolved.append(lyr)

        if not resolved and viewer is not None and hasattr(viewer, "layers") and row_name:
            row_sample = getattr(row, "_sample_name", None)
            for lyr in viewer.layers:
                if id(lyr) in seen:
                    continue
                if row_sample is not None:
                    lyr_sn, lyr_disp = _resolve_seg_sample_info(
                        lyr, getattr(lyr, "name", "")
                    )
                    if lyr_sn != row_sample:
                        continue
                    if lyr_disp == row_name or getattr(lyr, "name", "") == row_name:
                        seen.add(id(lyr))
                        resolved.append(lyr)
                elif (
                    get_layer_base_name(lyr) == row_name
                    or getattr(lyr, "name", "") == row_name
                ):
                    seen.add(id(lyr))
                    resolved.append(lyr)
        return resolved

    def _emit_row_layer_controls(self, row: ViewerLegendRow) -> None:
        """Emit both ``layerSelected`` and structured ``layerControlsRequested``."""
        target_layers = self._resolve_row_target_layers(row)
        primary_layer = getattr(row, "_bound_layer", None)
        if primary_layer is not None and primary_layer not in target_layers:
            primary_layer = target_layers[0] if target_layers else primary_layer
        elif primary_layer is None and target_layers:
            primary_layer = target_layers[0]
        self.layerSelected.emit(row.name)
        self.layerControlsRequested.emit(
            {
                "row": row,
                "name": row.name,
                "layer": primary_layer,
                "layers": target_layers,
                "cn_id": getattr(row, "_cn_id", None),
            }
        )

    def _add_layer_row(
        self,
        layer: Any,
        name: str,
        initial_color: str,
        target_group: QGroupBox,
        target_layout: QVBoxLayout,
        target_list: list,
        layer_type: str = "image",
        layers: Optional[Sequence[Any]] = None,
        cn_id: Optional[int] = None,
    ) -> None:
        """Create and wire an interactive legend row for one or more napari layers."""
        target_group.show()

        if cn_id is None and target_list is self.cn_rows:
            cn_match = re.match(r"^CN\s+(\d+)\b", str(name).strip())
            if cn_match:
                ref_meta = getattr(layer, "metadata", None)
                if isinstance(ref_meta, dict) and (
                    isinstance(ref_meta.get("niche_colors"), dict)
                    or ref_meta.get("overlay_mode")
                    == "Discrete CNs (Moving Window / Leiden)"
                ):
                    cn_id = int(cn_match.group(1))

        for existing in target_list:
            if existing.name == name:
                existing._layer_type = layer_type
                merged_layers = self._merge_bound_layers(
                    getattr(existing, "_bound_layers", ()),
                    layer,
                    layers,
                )
                existing._bound_layers = merged_layers
                existing._explicit_layers = bool(
                    getattr(existing, "_explicit_layers", False) or (layers is not None)
                )
                primary_layer = (
                    layer
                    if layer is not None
                    else (merged_layers[0] if merged_layers else None)
                )
                existing._bound_layer = primary_layer
                if cn_id is not None:
                    existing._cn_id = int(cn_id)
                if initial_color:
                    existing.update_swatch_display(initial_color)
                vis_vals = []
                for lyr in merged_layers:
                    if not hasattr(lyr, "visible"):
                        continue
                    v = bool(lyr.visible)
                    if is_phenotype_labels_layer(lyr) or is_consolidated_centroid_layer(lyr):
                        v = v and bool(
                            ((getattr(lyr, "metadata", None) or {}).get("phenotype_visible") or {}).get(
                                name, True
                            )
                        )
                    vis_vals.append(v)
                if vis_vals and getattr(existing, "_cn_id", None) is None:
                    existing.set_checked_silent(any(vis_vals))
                elif (
                    primary_layer is not None
                    and hasattr(primary_layer, "visible")
                    and getattr(existing, "_cn_id", None) is None
                ):
                    existing.set_checked_silent(bool(primary_layer.visible))
                self._bind_layer_visibility(
                    existing, primary_layer, layers=merged_layers or None
                )
                if layer_type == "shapes":
                    self._wire_shapes_click(existing)
                return

        bound_layers = self._merge_bound_layers((), layer, layers)
        primary_layer = (
            layer if layer is not None else (bound_layers[0] if bound_layers else None)
        )
        vis_vals = []
        for lyr in bound_layers:
            if not hasattr(lyr, "visible"):
                continue
            v = bool(lyr.visible)
            if is_phenotype_labels_layer(lyr):
                v = v and bool(
                    ((getattr(lyr, "metadata", None) or {}).get("phenotype_visible") or {}).get(
                        name, True
                    )
                )
            vis_vals.append(v)
        initial_vis = (
            any(vis_vals)
            if vis_vals
            else (
                bool(primary_layer.visible)
                if (primary_layer is not None and hasattr(primary_layer, "visible"))
                else True
            )
        )
        eff_cn_id = int(cn_id) if cn_id is not None else None
        row_removable = not _is_protected_legend_target(
            primary_layer, name, layer_type
        )
        row = ViewerLegendRow(
            name,
            initial_color,
            initial_visible=initial_vis,
            removable=row_removable,
        )
        row._layer_type = layer_type
        row._cn_id = eff_cn_id
        row._bound_layer = primary_layer
        row._bound_layers = bound_layers
        row._explicit_layers = layers is not None
        self._wire_row_interactions(row)
        row.layerDoubleClicked.connect(
            lambda _n, r=row: self._emit_row_layer_controls(r)
        )
        if layer_type == "shapes":
            self._wire_shapes_click(row)

        def _apply_phenotype_vis_change(p_lyr: Any, pheno_name: str, vis_flag: bool) -> None:
            meta = getattr(p_lyr, "metadata", None)
            if not isinstance(meta, dict):
                return
            meta.setdefault("phenotype_visible", {})[pheno_name] = vis_flag
            if getattr(self, "_suspend_refresh_depth", 0) > 0:
                self._dirty_phenotype_layers.append(p_lyr)
            else:
                update_phenotype_labels_colormap(p_lyr, sync_visibility=True)

        def on_ui_vis_change(n: str, is_vis: bool) -> None:
            if getattr(row, "_cn_id", None) is not None:
                return
            vis = bool(is_vis)
            if target_list is self.ref_ct_rows:
                ctx_obj = getattr(self, "ctx", None)
                st_obj = getattr(ctx_obj, "state", None) if ctx_obj is not None else None
                if st_obj is not None and isinstance(getattr(st_obj, "phenotype_visible", None), dict):
                    st_obj.phenotype_visible[n] = vis
            cur_bound = list(getattr(row, "_bound_layers", ()) or ())
            use_explicit = bool(getattr(row, "_explicit_layers", False))
            toggled_ids: set[int] = set()
            row._syncing_multi_vis = True
            try:
                for lyr in cur_bound:
                    if lyr is None or not hasattr(lyr, "visible"):
                        continue
                    if is_phenotype_labels_layer(lyr):
                        _apply_phenotype_vis_change(lyr, n, vis)
                        toggled_ids.add(id(lyr))
                        continue
                    if is_consolidated_centroid_layer(lyr) and target_list is self.ref_ct_rows:
                        c_meta = getattr(lyr, "metadata", None)
                        if isinstance(c_meta, dict):
                            c_meta.setdefault("phenotype_visible", {})[n] = vis
                            refresh_consolidated_centroid_layer(lyr, sync_visibility=True)
                        toggled_ids.add(id(lyr))
                        continue
                    meta = getattr(lyr, "metadata", None)
                    is_shared_discrete_cn = (
                        isinstance(meta, dict)
                        and (
                            isinstance(meta.get("niche_colors"), dict)
                            or meta.get("overlay_mode")
                            == "Discrete CNs (Moving Window / Leiden)"
                        )
                        and get_layer_base_name(lyr) != n
                        and getattr(lyr, "name", "") != n
                    )
                    if is_shared_discrete_cn:
                        continue
                    if (
                        use_explicit
                        or get_layer_base_name(lyr) == n
                        or getattr(lyr, "name", "") == n
                    ):
                        lyr.visible = vis
                        toggled_ids.add(id(lyr))
                if self.viewer:
                    layer_idx = get_viewer_layer_index(self.viewer)
                    extra_candidates: List[Any] = []
                    if layer_idx is not None:
                        extra_candidates.extend(layer_idx.get_by_base_name(n))
                        if target_list is self.ref_ct_rows:
                            extra_candidates.extend(layer_idx.get_by_base_name("Phenotypes"))
                            extra_candidates.extend(layer_idx.get_by_base_name("Centroids"))
                    else:
                        extra_candidates = list(self.viewer.layers)
                    for lyr in extra_candidates:
                        if id(lyr) in toggled_ids:
                            continue
                        if is_phenotype_labels_layer(lyr) and target_list is self.ref_ct_rows:
                            p_meta = getattr(lyr, "metadata", None) or {}
                            if n in (p_meta.get("type_to_rgba") or {}) or n in (
                                p_meta.get("phenotype_visible") or {}
                            ):
                                _apply_phenotype_vis_change(lyr, n, vis)
                                toggled_ids.add(id(lyr))
                            continue
                        if is_consolidated_centroid_layer(lyr) and target_list is self.ref_ct_rows:
                            c_meta = getattr(lyr, "metadata", None)
                            if isinstance(c_meta, dict) and n in (
                                c_meta.get("_iris_phenotype_legend") or {}
                            ):
                                c_meta.setdefault("phenotype_visible", {})[n] = vis
                                refresh_consolidated_centroid_layer(
                                    lyr, sync_visibility=True
                                )
                                toggled_ids.add(id(lyr))
                            continue
                        meta = getattr(lyr, "metadata", None)
                        is_shared_discrete_cn = (
                            isinstance(meta, dict)
                            and (
                                isinstance(meta.get("niche_colors"), dict)
                                or meta.get("overlay_mode")
                                == "Discrete CNs (Moving Window / Leiden)"
                            )
                            and get_layer_base_name(lyr) != n
                            and getattr(lyr, "name", "") != n
                        )
                        if is_shared_discrete_cn:
                            continue
                        if (
                            get_layer_base_name(lyr) == n
                            or getattr(lyr, "name", "") == n
                        ):
                            lyr.visible = vis
                            toggled_ids.add(id(lyr))
                    if layer_idx is None:
                        pass
                self._refresh_canvas_legend_if_present()
            finally:
                row._syncing_multi_vis = False

        def on_ui_col_change(n: str, hex_c: str) -> None:
            if getattr(row, "_cn_id", None) is not None:
                return
            cur_type = getattr(row, "_layer_type", layer_type)
            cur_bound = list(getattr(row, "_bound_layers", ()) or ())
            use_explicit = bool(getattr(row, "_explicit_layers", False))
            seen_targets: set[int] = set()

            def _apply_to_target(target_layer: Any) -> None:
                if is_phenotype_labels_layer(target_layer) and target_list is self.ref_ct_rows:
                    p_meta = getattr(target_layer, "metadata", None)
                    if isinstance(p_meta, dict):
                        p_meta.setdefault("type_to_rgba", {})[n] = hex_to_rgba_tuple(hex_c)
                        update_phenotype_labels_colormap(
                            target_layer, sync_visibility=True
                        )
                    return
                if is_consolidated_centroid_layer(target_layer) and target_list is self.ref_ct_rows:
                    c_meta = getattr(target_layer, "metadata", None)
                    if isinstance(c_meta, dict):
                        leg = c_meta.setdefault("_iris_phenotype_legend", {})
                        if isinstance(leg, dict):
                            leg[n] = hex_c
                        refresh_consolidated_centroid_layer(
                            target_layer, sync_visibility=True
                        )
                    return
                eff_type = (
                    "points"
                    if _is_points_layer(target_layer)
                    else (
                        "shapes"
                        if hasattr(target_layer, "shape_type")
                        else cur_type
                    )
                )
                if target_list is self.ref_ct_rows and eff_type == "points":
                    self._apply_seg_layer_color(target_layer, hex_c, "points")
                elif target_list is self.ref_ct_rows and hasattr(
                    target_layer, "colormap"
                ):
                    self._apply_seg_layer_color(target_layer, hex_c, "image")
                else:
                    self._apply_seg_layer_color(target_layer, hex_c, eff_type)

            for target_layer in cur_bound:
                if target_layer is None:
                    continue
                if is_phenotype_labels_layer(target_layer) and target_list is self.ref_ct_rows:
                    seen_targets.add(id(target_layer))
                    _apply_to_target(target_layer)
                    continue
                meta = getattr(target_layer, "metadata", None)
                is_shared_discrete_cn = (
                    isinstance(meta, dict)
                    and (
                        isinstance(meta.get("niche_colors"), dict)
                        or meta.get("overlay_mode")
                        == "Discrete CNs (Moving Window / Leiden)"
                    )
                    and get_layer_base_name(target_layer) != n
                    and getattr(target_layer, "name", "") != n
                )
                if is_shared_discrete_cn:
                    continue
                if (
                    use_explicit
                    or get_layer_base_name(target_layer) == n
                    or getattr(target_layer, "name", "") == n
                ):
                    seen_targets.add(id(target_layer))
                    _apply_to_target(target_layer)

            if self.viewer:
                layer_idx = get_viewer_layer_index(self.viewer)
                extra_col_targets: List[Any] = []
                if layer_idx is not None:
                    extra_col_targets.extend(layer_idx.get_by_base_name(n))
                    if target_list is self.ref_ct_rows:
                        extra_col_targets.extend(layer_idx.get_by_base_name("Phenotypes"))
                        extra_col_targets.extend(layer_idx.get_by_base_name("Centroids"))
                else:
                    extra_col_targets = list(self.viewer.layers)
                for target_layer in extra_col_targets:
                    if id(target_layer) in seen_targets:
                        continue
                    if is_phenotype_labels_layer(target_layer) and target_list is self.ref_ct_rows:
                        p_meta = getattr(target_layer, "metadata", None) or {}
                        if n in (p_meta.get("type_to_rgba") or {}) or n in (
                            p_meta.get("phenotype_visible") or {}
                        ):
                            seen_targets.add(id(target_layer))
                            _apply_to_target(target_layer)
                        continue
                    if is_consolidated_centroid_layer(target_layer) and target_list is self.ref_ct_rows:
                        c_meta = getattr(target_layer, "metadata", None) or {}
                        if n in (c_meta.get("_iris_phenotype_legend") or {}):
                            seen_targets.add(id(target_layer))
                            _apply_to_target(target_layer)
                        continue
                    meta = getattr(target_layer, "metadata", None)
                    is_shared_discrete_cn = (
                        isinstance(meta, dict)
                        and (
                            isinstance(meta.get("niche_colors"), dict)
                            or meta.get("overlay_mode")
                            == "Discrete CNs (Moving Window / Leiden)"
                        )
                        and get_layer_base_name(target_layer) != n
                        and getattr(target_layer, "name", "") != n
                    )
                    if is_shared_discrete_cn:
                        continue
                    if (
                        get_layer_base_name(target_layer) == n
                        or getattr(target_layer, "name", "") == n
                    ):
                        seen_targets.add(id(target_layer))
                        _apply_to_target(target_layer)
            persist_type = "phenotype" if target_list is self.ref_ct_rows else cur_type
            self._persist_color_to_ctx(n, hex_c, persist_type)
            if target_list is self.ref_ct_rows:
                self.celltypeColorChanged.emit(n, hex_c)
            self._refresh_canvas_legend_if_present()

        row.visibilityChanged.connect(on_ui_vis_change)
        row.colorChanged.connect(on_ui_col_change)
        self._bind_layer_visibility(row, primary_layer, layers=bound_layers or None)
        target_layout.addWidget(row)
        target_list.append(row)

    def add_disagreement_row(
        self, layer: Any, name: str, initial_color: str, layer_type: str = "image"
    ) -> None:
        """Add a disagreement heatmap, contour, or isolation entry to Disagreement & QC."""
        self._add_layer_row(
            layer,
            name,
            initial_color,
            self.disagreement_group,
            self.disagreement_layout,
            self.disagreement_rows,
            layer_type=layer_type,
        )

    def sync_disagreement_method_rows(
        self,
        layer: Optional[object],
        method_colors: Dict[str, str],
        *,
        checked_methods: Optional[Sequence[str]] = None,
        on_color_changed: Optional[Callable[[str, str], None]] = None,
        on_visibility_changed: Optional[Callable[[str, bool], None]] = None,
    ) -> None:
        """Synchronize per-method QC color rows in the Disagreement & QC group."""
        checked_set = (
            set(checked_methods) if checked_methods is not None else set(method_colors.keys())
        )

        existing_qc: Dict[str, ViewerLegendRow] = {}
        for row in list(self.disagreement_method_rows):
            if row.name not in method_colors:
                self.disagreement_method_rows.remove(row)
                self.disagreement_layout.removeWidget(row)
                row.deleteLater()
            else:
                existing_qc[row.name] = row

        if not method_colors:
            if not self.disagreement_rows and not self.disagreement_method_rows:
                self.disagreement_group.hide()
            return

        self.disagreement_group.show()
        for method_name, hex_color in method_colors.items():
            is_checked = method_name in checked_set
            if method_name in existing_qc:
                row = existing_qc[method_name]
                row.update_swatch_display(hex_color)
                row.set_checked_silent(is_checked)
                continue

            row = ViewerLegendRow(
                method_name,
                hex_color,
                initial_visible=is_checked,
                is_clickable=True,
                removable=True,
            )
            row._is_qc_method_row = True
            row._bound_layer = layer
            self._wire_row_interactions(row)
            row.layerDoubleClicked.connect(
                lambda _n, r=row: self._emit_row_layer_controls(r)
            )

            if on_color_changed is not None:
                row.colorChanged.connect(on_color_changed)
            if on_visibility_changed is not None:
                row.visibilityChanged.connect(on_visibility_changed)
            elif layer is not None and hasattr(layer, "visible"):
                row.visibilityChanged.connect(
                    lambda _n, vis, lyr=layer: setattr(lyr, "visible", bool(vis))
                )

            self.disagreement_layout.addWidget(row)
            self.disagreement_method_rows.append(row)

    def add_cn_row(
        self,
        layer: Any,
        name: str,
        initial_color: str,
        layer_type: str = "image",
        layers: Optional[Sequence[Any]] = None,
        cn_id: Optional[int] = None,
    ) -> None:
        """Add a cellular neighborhood cluster or Spatial-LDA entry to Neighborhoods."""
        self._add_layer_row(
            layer,
            name,
            initial_color,
            self.cn_group,
            self.cn_layout,
            self.cn_rows,
            layer_type=layer_type,
            layers=layers,
            cn_id=cn_id,
        )

    def add_ref_ct_row(
        self,
        layer: Any,
        name: str,
        initial_color: str,
        layers: Optional[Sequence[Any]] = None,
    ) -> None:
        """Add or update a phenotype/cell-type row in the Phenotypes section."""
        resolved_layers = list(layers or ())
        if layer is None and not resolved_layers and self.viewer:
            layer_idx = get_viewer_layer_index(self.viewer)
            candidates: List[Any] = []
            if layer_idx is not None:
                candidates.extend(layer_idx.get_by_base_name(name))
                candidates.extend(layer_idx.get_by_base_name("Phenotypes"))
            else:
                candidates = list(self.viewer.layers)
            for lyr in candidates:
                if is_phenotype_labels_layer(lyr):
                    p_meta = getattr(lyr, "metadata", None) or {}
                    if name in (p_meta.get("type_to_rgba") or {}) or name in (
                        p_meta.get("phenotype_visible") or {}
                    ):
                        resolved_layers.append(lyr)
                        if layer is None:
                            layer = lyr
                    continue
                l_base = get_layer_base_name(lyr)
                if l_base == name or getattr(lyr, "name", "") == name:
                    layer = lyr
                    break
        if layer is None and resolved_layers:
            layer = resolved_layers[0]
        if is_phenotype_labels_layer(layer):
            layer_type = "phenotype_labels"
        elif _is_points_layer(layer):
            layer_type = "points"
        else:
            layer_type = "image"
        self._add_layer_row(
            layer,
            name,
            initial_color,
            self.ref_ct_group,
            self.ref_ct_layout,
            self.ref_ct_rows,
            layer_type=layer_type,
            layers=resolved_layers or None,
        )

    def populate_celltypes(
        self,
        celltypes: Any,
        layers: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Compatibility helper to populate phenotype/cell-type legend rows."""
        for row in list(self.ref_ct_rows):
            self._unbind_layer_visibility(row)
        self.ref_ct_rows.clear()
        _clear_layout(self.ref_ct_layout)

        if not celltypes:
            self.ref_ct_group.hide()
            return

        if isinstance(celltypes, dict):
            items = list(celltypes.items())
        else:
            items = []
            for idx, entry in enumerate(celltypes):
                if isinstance(entry, (tuple, list)) and len(entry) >= 2:
                    items.append((str(entry[0]), str(entry[1])))
                else:
                    palette_c = DEFAULT_CELLTYPE_PALETTE[idx % len(DEFAULT_CELLTYPE_PALETTE)]
                    items.append((str(entry), palette_c))

        layer_map = layers or {}
        for ct_name, ct_color in items:
            self.add_ref_ct_row(layer_map.get(ct_name), ct_name, ct_color)

    def set_active_celltypes(self, active_names: Sequence[str]) -> None:
        """Compatibility helper to check only phenotype rows in *active_names*."""
        active_set = set(active_names)
        for row in self.ref_ct_rows:
            row.checkbox.setChecked(row.name in active_set)

    def update_row_color(self, name: str, hex_color: str) -> None:
        """Update swatch and layer color for matching channel, phenotype, or seg rows."""
        if name in self._channel_registry:
            self._apply_channel_color(name, hex_color)
            return
        for row in self.ref_ct_rows:
            if row.name == name:
                row.update_swatch_display(hex_color)
                if self.viewer:
                    layer_idx = get_viewer_layer_index(self.viewer)
                    candidates = []
                    if layer_idx is not None:
                        candidates.extend(layer_idx.get_by_base_name(name))
                        candidates.extend(layer_idx.get_by_base_name("Phenotypes"))
                        candidates.extend(layer_idx.get_by_base_name("Centroids"))
                    else:
                        candidates = list(self.viewer.layers)
                    seen_u: set[int] = set()
                    for lyr in candidates:
                        if id(lyr) in seen_u:
                            continue
                        seen_u.add(id(lyr))
                        if is_phenotype_labels_layer(lyr):
                            p_meta = getattr(lyr, "metadata", None)
                            if isinstance(p_meta, dict) and (
                                name in (p_meta.get("type_to_rgba") or {})
                                or name in (p_meta.get("phenotype_visible") or {})
                            ):
                                p_meta.setdefault("type_to_rgba", {})[name] = (
                                    hex_to_rgba_tuple(hex_color)
                                )
                                update_phenotype_labels_colormap(
                                    lyr, sync_visibility=True
                                )
                        elif is_consolidated_centroid_layer(lyr):
                            c_meta = getattr(lyr, "metadata", None)
                            if isinstance(c_meta, dict) and name in (
                                c_meta.get("_iris_phenotype_legend") or {}
                            ):
                                leg = c_meta.get("_iris_phenotype_legend")
                                if isinstance(leg, dict):
                                    leg[name] = hex_color
                                refresh_consolidated_centroid_layer(
                                    lyr, sync_visibility=True
                                )
                        elif get_layer_base_name(lyr) == name:
                            if _is_points_layer(lyr):
                                self._apply_seg_layer_color(lyr, hex_color, "points")
                            else:
                                self._apply_image_colormap(lyr, hex_color)
                self._persist_color_to_ctx(
                    name,
                    hex_color,
                    "points" if getattr(row, "_layer_type", "") == "points" else "phenotype",
                )
                self.celltypeColorChanged.emit(name, hex_color)
                self._refresh_canvas_legend_if_present()
                return
        for row in self.seg_rows:
            if row.name == name:
                self._on_seg_color_changed(name, hex_color, row._layer_type)
                return
        for row_list in (
            self.disagreement_rows,
            self.disagreement_method_rows,
            self.cn_rows,
            self.spatial_overlay_rows,
        ):
            for row in row_list:
                if row.name == name:
                    row.update_swatch_display(hex_color)
                    if row_list in (self.disagreement_rows, self.spatial_overlay_rows):
                        targets = list(getattr(row, "_bound_layers", ()) or ())
                        if row._bound_layer is not None and all(
                            lyr is not row._bound_layer for lyr in targets
                        ):
                            targets.insert(0, row._bound_layer)
                        for target_lyr in targets:
                            self._apply_seg_layer_color(
                                target_lyr,
                                hex_color,
                                getattr(row, "_layer_type", "image"),
                            )
                    self._refresh_canvas_legend_if_present()
                    return

    def rename_row(
        self, old_base: str, new_base: str, layer: Any = None
    ) -> bool:
        """Rename matching legend entries across channel, mask, QC, and overlay cards."""
        old_name = str(old_base or "").strip()
        new_name = str(new_base or "").strip()
        if not new_name:
            return False

        if not old_name and layer is not None:
            for m_key, entry in self._channel_registry.items():
                if entry.get("layer") is layer or any(
                    lyr is layer for lyr in entry.get("layers", ())
                ):
                    old_name = m_key
                    break
            if not old_name:
                for row_list in (
                    self.seg_rows,
                    self.disagreement_rows,
                    self.ref_ct_rows,
                    self.cn_rows,
                    self.spatial_overlay_rows,
                ):
                    for row in row_list:
                        if row._bound_layer is layer or any(
                            lyr is layer
                            for lyr in (getattr(row, "_bound_layers", ()) or ())
                        ):
                            old_name = row.name
                            break
                    if old_name:
                        break

        if not old_name or old_name == new_name:
            return False

        renamed = False
        if old_name in self._channel_registry:
            rebuilt_reg: Dict[str, Dict[str, Any]] = {}
            old_entry = self._channel_registry[old_name]
            for m_key, entry in self._channel_registry.items():
                if m_key == old_name:
                    if new_name in rebuilt_reg:
                        merged = list(rebuilt_reg[new_name].get("layers", []))
                        for lyr in entry.get("layers", []):
                            if all(x is not lyr for x in merged):
                                merged.append(lyr)
                        rebuilt_reg[new_name]["layers"] = merged
                    else:
                        rebuilt_reg[new_name] = dict(old_entry)
                elif m_key == new_name and new_name in rebuilt_reg:
                    merged = list(rebuilt_reg[new_name].get("layers", []))
                    for lyr in entry.get("layers", []):
                        if all(x is not lyr for x in merged):
                            merged.append(lyr)
                    rebuilt_reg[new_name]["layers"] = merged
                else:
                    rebuilt_reg[m_key] = entry
            self._channel_registry = rebuilt_reg

            for g_name, members in list(self.channel_groups.items()):
                if old_name in members:
                    self.channel_groups[g_name] = _unique_ordered(
                        [new_name if m == old_name else m for m in members]
                    )

            renamed_layers = list(self._channel_registry[new_name].get("layers", []))
            for lyr in renamed_layers:
                for idx in range(len(self._bound_channel_layers) - 1, -1, -1):
                    b_lyr, b_cb = self._bound_channel_layers[idx]
                    if b_lyr is lyr:
                        self._disconnect_layer_callback(b_lyr, b_cb)
                        self._bound_channel_layers.pop(idx)
                self._bind_channel_layer_visibility(new_name, lyr)

            self._rebuild_channel_panel()
            renamed = True

        if old_name in self._global_seg_layers:
            moved_layers = self._global_seg_layers.pop(old_name)
            dest_layers = self._global_seg_layers.setdefault(new_name, [])
            for lyr in moved_layers:
                if all(x is not lyr for x in dest_layers):
                    dest_layers.append(lyr)

        existing_new_seg = next(
            (r for r in self.seg_rows if r.name == new_name), None
        )
        for row in list(self.seg_rows):
            if row.name == old_name:
                if existing_new_seg is not None and existing_new_seg is not row:
                    self._unbind_layer_visibility(row)
                    self.seg_rows.remove(row)
                    self.seg_layout.removeWidget(row)
                    row.hide()
                    row.setParent(None)
                    row.deleteLater()
                else:
                    row.name = new_name
                    row.label.setText(new_name)
                renamed = True

        for sg in self.sample_group_widgets.values():
            if old_name in sg.child_layers:
                s_moved = sg.child_layers.pop(old_name)
                s_dest = sg.child_layers.setdefault(new_name, [])
                for lyr in s_moved:
                    if all(x is not lyr for x in s_dest):
                        s_dest.append(lyr)
            if dict.__contains__(sg.child_rows, old_name):
                c_row = dict.pop(sg.child_rows, old_name)
                if dict.__contains__(sg.child_rows, new_name):
                    self._discard_selected_row(c_row)
                    sg.body_layout.removeWidget(c_row)
                    c_row.hide()
                    c_row.setParent(None)
                    c_row.deleteLater()
                else:
                    c_row.name = new_name
                    c_row.label.setText(new_name)
                    dict.__setitem__(sg.child_rows, new_name, c_row)
                renamed = True
            elif old_name in sg._pending_specs:
                spec = sg._pending_specs.pop(old_name)
                sg._pending_specs.setdefault(new_name, spec)
                renamed = True

        for row_list in (
            self.disagreement_rows,
            self.disagreement_method_rows,
            self.ref_ct_rows,
            self.cn_rows,
            self.spatial_overlay_rows,
        ):
            for row in list(row_list):
                if row.name == old_name:
                    row.name = new_name
                    row.label.setText(new_name)
                    renamed = True

        if renamed and self._active_layer is not None:
            self.set_active_layer(self._active_layer)
        return renamed

    def on_viewer_layer_removed(self, layer: Any) -> None:
        """Prune *layer* from all legend registries and remove orphaned rows cleanly."""
        if layer is None:
            return

        for idx in range(len(self._bound_channel_layers) - 1, -1, -1):
            b_lyr, b_cb = self._bound_channel_layers[idx]
            if b_lyr is layer:
                self._disconnect_layer_callback(b_lyr, b_cb)
                self._bound_channel_layers.pop(idx)

        for idx in range(len(self._bound_seg_layers) - 1, -1, -1):
            b_lyr, b_cb = self._bound_seg_layers[idx]
            if b_lyr is layer:
                self._disconnect_layer_callback(b_lyr, b_cb)
                self._bound_seg_layers.pop(idx)

        has_viewer_layers = self.viewer is not None and hasattr(self.viewer, "layers")
        live_layers = (
            [lyr for lyr in list(self.viewer.layers) if lyr is not layer]
            if has_viewer_layers
            else []
        )
        live_ids = {id(lyr) for lyr in live_layers}

        def _is_live(cand: Any) -> bool:
            if cand is None or cand is layer:
                return False
            if has_viewer_layers:
                return id(cand) in live_ids
            return True

        channels_removed = False
        for m_key, entry in list(self._channel_registry.items()):
            had_layer = entry.get("layer") is layer or any(
                lyr is layer for lyr in entry.get("layers", ())
            )
            rem_layers = [lyr for lyr in entry.get("layers", ()) if _is_live(lyr)]
            for lyr in live_layers:
                if (
                    get_layer_type(lyr) == "channel"
                    and get_layer_base_name(lyr) == m_key
                    and all(x is not lyr for x in rem_layers)
                ):
                    rem_layers.append(lyr)
            if rem_layers:
                if had_layer or not _is_live(entry.get("layer")):
                    entry["layers"] = rem_layers
                    entry["layer"] = rem_layers[0]
                    entry["visible"] = any(
                        bool(getattr(lyr, "visible", True)) for lyr in rem_layers
                    )
                    for row in self._channel_row_mirrors.get(m_key, []):
                        row._bound_layer = entry["layer"]
                        row._bound_layers = list(rem_layers)
                        row.set_checked_silent(bool(entry["visible"]))
            elif had_layer or has_viewer_layers:
                self._channel_registry.pop(m_key, None)
                channels_removed = True

        if channels_removed:
            self._rebuild_channel_panel()
        else:
            self._refresh_channel_group_headers()

        live_samples_on_canvas = {
            str(get_layer_metadata(lyr, "sample_name") or "").strip()
            for lyr in live_layers
        }
        live_samples_on_canvas.discard("")

        for sn, sg in list(self.sample_group_widgets.items()):
            for disp_name in list(sg.child_layers.keys()):
                rem_s = [
                    lyr for lyr in sg.child_layers.get(disp_name, ()) if _is_live(lyr)
                ]
                if rem_s:
                    sg.child_layers[disp_name] = rem_s
                    if dict.__contains__(sg.child_rows, disp_name):
                        cr = dict.__getitem__(sg.child_rows, disp_name)
                        cr._bound_layers = list(rem_s)
                        if not _is_live(cr._bound_layer):
                            cr._bound_layer = rem_s[0]
                    elif disp_name in sg._pending_specs:
                        sg._pending_specs[disp_name]["layer"] = rem_s[0]
                else:
                    sg.child_layers.pop(disp_name, None)
                    c_row = sg.remove_child_entry(disp_name)
                    if c_row is not None:
                        self._discard_selected_row(c_row)
                        sg.body_layout.removeWidget(c_row)
                        c_row.hide()
                        c_row.setParent(None)
                        c_row.deleteLater()

            if not sg.child_rows:
                self.sample_group_widgets.pop(sn, None)
                self.sample_accordion_layout.removeWidget(sg)
                sg.hide()
                sg.setParent(None)
                sg.deleteLater()
            else:
                sg.refresh_master_state()

        self.lbl_samples_header.setText(f"Samples ({len(self.sample_group_widgets)})")
        if not self.sample_group_widgets:
            self.sample_masks_section.hide()

        if self._mosaic_sample_names and has_viewer_layers:
            has_live_mosaic = any(
                bool((getattr(lyr, "metadata", None) or {}).get("mosaic"))
                for lyr in live_layers
            )
            if not has_live_mosaic:
                self.set_mosaic_samples(())

        for g_name in list(self._global_seg_layers.keys()):
            self._global_seg_layers[g_name] = [
                lyr for lyr in self._global_seg_layers[g_name] if _is_live(lyr)
            ]

        for row in list(self.seg_rows):
            rem_g = [
                lyr for lyr in self._find_matching_global_layers(row.name) if _is_live(lyr)
            ]
            if rem_g:
                row._bound_layers = rem_g
                if not _is_live(row._bound_layer):
                    row._bound_layer = rem_g[0]
            else:
                self._discard_selected_row(row)
                self._unbind_layer_visibility(row)
                self.seg_rows.remove(row)
                self.seg_layout.removeWidget(row)
                row.hide()
                row.setParent(None)
                row.deleteLater()
                self._global_seg_layers.pop(row.name, None)
                ctx = getattr(self, "ctx", None)
                if (
                    ctx is not None
                    and row.name not in self._channel_registry
                    and isinstance(getattr(ctx, "added_legend_entries", None), set)
                ):
                    ctx.added_legend_entries.discard(row.name)

        self._refresh_tier1_seg_checkboxes()
        if not self.seg_rows and not self.sample_group_widgets:
            self.seg_group.hide()

        for group, layout, row_list in [
            (self.disagreement_group, self.disagreement_layout, self.disagreement_rows),
            (self.ref_ct_group, self.ref_ct_layout, self.ref_ct_rows),
            (self.cn_group, self.cn_layout, self.cn_rows),
            (
                self.spatial_overlay_group,
                self.spatial_overlay_layout,
                self.spatial_overlay_rows,
            ),
        ]:
            for row in list(row_list):
                old_bound = list(getattr(row, "_bound_layers", ()) or ())
                was_bound = row._bound_layer is layer or any(
                    lyr is layer for lyr in old_bound
                )
                rem_b = [lyr for lyr in old_bound if _is_live(lyr)]
                if _is_live(row._bound_layer) and all(
                    lyr is not row._bound_layer for lyr in rem_b
                ):
                    rem_b.insert(0, row._bound_layer)
                if not rem_b and has_viewer_layers:
                    for lyr in live_layers:
                        if row_list is self.ref_ct_rows and is_phenotype_labels_layer(lyr):
                            p_meta = getattr(lyr, "metadata", None) or {}
                            if row.name in (p_meta.get("type_to_rgba") or {}):
                                rem_b.append(lyr)
                        elif row_list is self.ref_ct_rows and is_consolidated_centroid_layer(lyr):
                            c_meta = getattr(lyr, "metadata", None) or {}
                            if row.name in (c_meta.get("_iris_phenotype_legend") or {}):
                                rem_b.append(lyr)
                        elif get_layer_base_name(lyr) == row.name:
                            rem_b.append(lyr)
                if rem_b:
                    if was_bound:
                        row._bound_layers = rem_b
                        row._bound_layer = rem_b[0]
                        self._bind_layer_visibility(row, rem_b[0], layers=rem_b)
                elif was_bound or (has_viewer_layers and not live_layers):
                    self._discard_selected_row(row)
                    self._unbind_layer_visibility(row)
                    row_list.remove(row)
                    layout.removeWidget(row)
                    row.hide()
                    row.setParent(None)
                    row.deleteLater()
                    ctx = getattr(self, "ctx", None)
                    if ctx is not None:
                        if (
                            row.name not in self._channel_registry
                            and isinstance(getattr(ctx, "added_legend_entries", None), set)
                        ):
                            ctx.added_legend_entries.discard(row.name)
                        if (
                            row_list is self.ref_ct_rows
                            and hasattr(ctx, "multi_sample_svc")
                            and hasattr(ctx.multi_sample_svc, "_added_master_legends")
                        ):
                            ctx.multi_sample_svc._added_master_legends.discard(row.name)

            if group is self.disagreement_group:
                for row in list(self.disagreement_method_rows):
                    if row._bound_layer is layer or (has_viewer_layers and not live_layers):
                        self._discard_selected_row(row)
                        self._unbind_layer_visibility(row)
                        self.disagreement_method_rows.remove(row)
                        layout.removeWidget(row)
                        row.hide()
                        row.setParent(None)
                        row.deleteLater()
                if not self.disagreement_rows and not self.disagreement_method_rows:
                    group.hide()
            elif not row_list:
                group.hide()

        if self._active_layer is layer:
            self.set_active_layer(None)

    def remove_row(self, layer_name: str) -> None:
        """Remove a specific row by its layer name."""
        if layer_name in self._channel_registry:
            entry = self._channel_registry.pop(layer_name)
            for lyr in entry.get("layers", []):
                for idx in range(len(self._bound_channel_layers) - 1, -1, -1):
                    b_lyr, b_cb = self._bound_channel_layers[idx]
                    if b_lyr is lyr:
                        self._disconnect_layer_callback(b_lyr, b_cb)
                        self._bound_channel_layers.pop(idx)
            self._rebuild_channel_panel()

        sample_sn, sample_disp = _resolve_seg_sample_info(None, layer_name)
        global_seg_name = _resolve_seg_global_name(None, layer_name)
        if sample_sn and sample_sn in self.sample_group_widgets:
            sg = self.sample_group_widgets[sample_sn]
            child_row = sg.remove_child_entry(sample_disp)
            if child_row is not None:
                self._discard_selected_row(child_row)
                sg.body_layout.removeWidget(child_row)
                child_row.hide()
                child_row.setParent(None)
                child_row.deleteLater()
            sg.child_layers.pop(sample_disp, None)
            if global_seg_name in self._global_seg_layers:
                self._global_seg_layers[global_seg_name] = [
                    lyr
                    for lyr in self._global_seg_layers[global_seg_name]
                    if getattr(lyr, "name", "") != layer_name
                ]
            if not sg.child_rows:
                self.sample_group_widgets.pop(sample_sn, None)
                self.sample_accordion_layout.removeWidget(sg)
                sg.hide()
                sg.setParent(None)
                sg.deleteLater()
                self.lbl_samples_header.setText(f"Samples ({len(self.sample_group_widgets)})")
                if not self.sample_group_widgets:
                    self.sample_masks_section.hide()
            else:
                sg.refresh_master_state()

        remove_tier1 = not sample_sn or not self._find_matching_global_layers(global_seg_name)
        for row in list(self.seg_rows):
            if row.name == layer_name or (row.name == global_seg_name and remove_tier1):
                self._discard_selected_row(row)
                self._unbind_layer_visibility(row)
                self.seg_rows.remove(row)
                self.seg_layout.removeWidget(row)
                row.hide()
                row.setParent(None)
                row.deleteLater()
                self._global_seg_layers.pop(row.name, None)
                ctx = getattr(self, "ctx", None)
                if (
                    ctx is not None
                    and row.name not in self._channel_registry
                    and isinstance(getattr(ctx, "added_legend_entries", None), set)
                ):
                    ctx.added_legend_entries.discard(row.name)
        if not remove_tier1:
            self._refresh_tier1_seg_checkboxes(only_name=global_seg_name)
        if not self.seg_rows and not self.sample_group_widgets:
            self.seg_group.hide()

        for group, layout, row_list in [
            (self.disagreement_group, self.disagreement_layout, self.disagreement_rows),
            (self.ref_ct_group, self.ref_ct_layout, self.ref_ct_rows),
            (self.cn_group, self.cn_layout, self.cn_rows),
            (
                self.spatial_overlay_group,
                self.spatial_overlay_layout,
                self.spatial_overlay_rows,
            ),
        ]:
            for row in list(row_list):
                if row.name == layer_name:
                    self._discard_selected_row(row)
                    self._unbind_layer_visibility(row)
                    row_list.remove(row)
                    layout.removeWidget(row)
                    row.hide()
                    row.setParent(None)
                    row.deleteLater()
            if group is self.disagreement_group:
                for row in list(self.disagreement_method_rows):
                    if row.name == layer_name:
                        self._discard_selected_row(row)
                        self._unbind_layer_visibility(row)
                        self.disagreement_method_rows.remove(row)
                        layout.removeWidget(row)
                        row.hide()
                        row.setParent(None)
                        row.deleteLater()
                if not self.disagreement_rows and not self.disagreement_method_rows:
                    group.hide()
            elif not row_list:
                group.hide()

        ctx = getattr(self, "ctx", None)
        if ctx:
            if hasattr(ctx, "added_legend_entries") and isinstance(ctx.added_legend_entries, set):
                ctx.added_legend_entries.discard(layer_name)
            if (
                hasattr(ctx, "multi_sample_svc")
                and hasattr(ctx.multi_sample_svc, "_added_master_legends")
            ):
                ctx.multi_sample_svc._added_master_legends.discard(layer_name)

    def clear(self) -> None:
        """Remove all dynamic rows/widgets while preserving user-defined channel_groups."""
        self._selected_removable_rows.clear()
        self._last_selected_removable_row = None
        for b_lyr, b_cb in self._bound_channel_layers:
            self._disconnect_layer_callback(b_lyr, b_cb)
        self._bound_channel_layers.clear()
        self._channel_registry.clear()
        self._clear_channel_ui()
        self.channel_group.hide()

        for b_lyr, b_cb in self._bound_seg_layers:
            self._disconnect_layer_callback(b_lyr, b_cb)
        self._bound_seg_layers.clear()
        for row in self.seg_rows:
            self._unbind_layer_visibility(row)
        self.seg_rows.clear()
        self._global_seg_layers.clear()
        _clear_layout(self.seg_layout)
        self.set_mosaic_samples(())
        self.sample_group_widgets.clear()
        _clear_layout(self.sample_accordion_layout)
        self.txt_sample_search.clear()
        self.lbl_samples_header.setText("Samples (0)")
        self.sample_masks_section.hide()
        self.seg_group.hide()

        for group, layout, row_list in [
            (self.disagreement_group, self.disagreement_layout, self.disagreement_rows),
            (self.ref_ct_group, self.ref_ct_layout, self.ref_ct_rows),
            (self.cn_group, self.cn_layout, self.cn_rows),
            (
                self.spatial_overlay_group,
                self.spatial_overlay_layout,
                self.spatial_overlay_rows,
            ),
        ]:
            for row in row_list:
                self._unbind_layer_visibility(row)
            row_list.clear()
            if group is self.disagreement_group:
                for row in self.disagreement_method_rows:
                    self._unbind_layer_visibility(row)
                self.disagreement_method_rows.clear()
            _clear_layout(layout)
            group.hide()

        ctx = getattr(self, "ctx", None)
        if ctx:
            if hasattr(ctx, "added_legend_entries") and isinstance(ctx.added_legend_entries, set):
                ctx.added_legend_entries.clear()
            if (
                hasattr(ctx, "multi_sample_svc")
                and hasattr(ctx.multi_sample_svc, "_added_master_legends")
            ):
                ctx.multi_sample_svc._added_master_legends.clear()
        self.set_centroid_mode_active(False)

    def export_ui_state(self) -> Dict[str, Any]:
        """Export Legend render mode, group expansion, active filter, and phenotype visibility."""
        return {
            "mask_render_mode": str(self._mask_render_mode),
            "group_expanded": {str(k): bool(v) for k, v in self._group_expanded.items()},
            "filter_active_channels": bool(self.btn_filter_active_channels.isChecked()),
            "phenotype_visible": {
                str(r.name): bool(r.checkbox.isChecked())
                for r in self.ref_ct_rows
                if str(getattr(r, "name", "") or "").strip()
            },
        }

    def apply_ui_state(self, cfg: Dict[str, Any]) -> None:
        """Restore Legend render mode, group expansion, active filter, and phenotype visibility."""
        if not isinstance(cfg, dict):
            return
        raw_exp = cfg.get("group_expanded")
        if isinstance(raw_exp, dict):
            for g_k, g_v in raw_exp.items():
                self._group_expanded[str(g_k)] = bool(g_v)
            for g_name, sec in self._channel_group_widgets.items():
                if g_name in self._group_expanded and hasattr(sec, "set_expanded"):
                    sec.set_expanded(self._group_expanded[g_name])
        if "filter_active_channels" in cfg:
            self.btn_filter_active_channels.setChecked(bool(cfg["filter_active_channels"]))
            self._apply_channel_filters()
        if "mask_render_mode" in cfg and cfg["mask_render_mode"]:
            self.set_mask_render_mode(str(cfg["mask_render_mode"]))
        raw_pvis = cfg.get("phenotype_visible")
        if isinstance(raw_pvis, dict) and raw_pvis:
            ctx_obj = getattr(self, "ctx", None)
            st_obj = getattr(ctx_obj, "state", None) if ctx_obj is not None else None
            if st_obj is not None and isinstance(getattr(st_obj, "phenotype_visible", None), dict):
                for pk, pv in raw_pvis.items():
                    st_obj.phenotype_visible[str(pk)] = bool(pv)
            for row in self.ref_ct_rows:
                if row.name in raw_pvis:
                    want = bool(raw_pvis[row.name])
                    if bool(row.checkbox.isChecked()) != want:
                        row.checkbox.setChecked(want)
