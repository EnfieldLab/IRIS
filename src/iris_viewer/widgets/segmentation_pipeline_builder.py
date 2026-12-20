"""Sequence and pipeline builder widgets for segmentation methods.

- ``MultiSelectButton``: channel multi-selection dropdown with group filters
- ``StepWidget``: per-step method, channel, and native parameter editor
- ``PipelineGroupWidget`` / ``PipelineBuilderWidget``: tabbed pipeline manager with ROI preview
"""
from __future__ import annotations

import copy
import importlib.util
import inspect
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from qtpy.QtCore import QTimer, Signal
from qtpy.QtWidgets import (
    QAction,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)

from iris_common.widgets.sample_scope import (
    SCOPE_ACTIVE,
    SCOPE_ALL,
    SCOPE_SELECTED,
    SampleScopeBar,
)
from iris_common.widgets.theme import DataComboBox, configure_dark_comboboxes
from iris_viewer.engine.pipeline import (
    _DILATION_RULES,
    METHOD_DEFAULT_NORM_PERCENTILES,
    SegmentationSequence,
    SegmentationStep,
)
from iris_viewer.widgets.styles import (
    BUTTON_CTA,
    BUTTON_DANGER,
    BUTTON_PRIMARY,
    BUTTON_SECONDARY,
    BUTTON_STUDIO,
    COLOR_CARD_BG,
    COLOR_CARD_BORDER,
    COLOR_DANGER,
    COLOR_INFO,
    COLOR_INPUT_BG,
    COLOR_INPUT_BORDER,
    COLOR_MUTED,
    COLOR_PRIMARY,
    COLOR_TEXT_HEADER,
    COLOR_WELL_BG,
    CONFIDENCE_HIGH_COLOR,
    SECTION_SUBTITLE_STYLE,
    SECTION_TITLE_STYLE,
    SHARED_DARK_THEME,
    configure_tab_widget,
    create_section_card,
)

_GENERIC_MARKER_RE = re.compile(r"^(?:ch|channel)[_\s-]*\d+$", re.IGNORECASE)
_NUCLEAR_ONLY_METHODS = frozenset({"StarDist"})
_ALL_INSTANSEG_PRESETS = (
    "fluorescence_nuclei_and_cells",
    "fluorescence_nuclei",
    "fluorescence_cells",
)
_KNOWN_DEFAULT_NORM_PAIRS = frozenset(METHOD_DEFAULT_NORM_PERCENTILES.values())


def _is_nuclear_marker(name: str) -> bool:
    """Return True if *name* matches common nuclear stain conventions."""
    try:
        from iris_viewer.io.loaders import is_nuclear_marker_name

        return bool(is_nuclear_marker_name(name))
    except ImportError:
        norm = re.sub(r"[^a-z0-9]+", "", str(name or "").lower())
        if norm in ("dna", "h3"):
            return True
        return norm.startswith(
            (
                "dapi",
                "hoechst",
                "dsdna",
                "dna1",
                "dna2",
                "histone",
                "histoneh3",
                "sytox",
                "draq5",
                "191ir",
                "193ir",
            )
        )


def _is_generic_marker_fallback(name: str) -> bool:
    """Return True for placeholder channel labels such as ``Ch_1`` or ``Channel 1``."""
    cleaned = str(name or "").strip()
    return (not cleaned) or bool(_GENERIC_MARKER_RE.match(cleaned))


def get_supported_cellpose_models() -> List[str]:
    """Return built-in Cellpose model names compatible with the installed version.

    - Returns ``['cpsam_v2', 'cpsam']`` on Cellpose v4 (adding ``cpdino*`` only if ``dinov3`` imports)
    - Returns ``['cyto3', 'nuclei']`` on legacy Cellpose v3
    """
    is_v4 = True
    try:
        from cellpose import models

        eval_sig = inspect.signature(models.CellposeModel.eval)
        is_v4 = "channel_axis" in eval_sig.parameters
    except Exception:
        is_v4 = True

    if is_v4:
        out = ["cpsam_v2", "cpsam"]
        dinov3_ok = False
        if "dinov3" in sys.modules:
            dinov3_ok = sys.modules["dinov3"] is not None
        else:
            try:
                dinov3_ok = importlib.util.find_spec("dinov3") is not None
            except Exception:
                dinov3_ok = False
        if dinov3_ok:
            out.extend(["cpdino", "cpdino-vitb"])
        return out

    return ["cyto3", "nuclei"]


def _set_combo_value(combo: QComboBox, value: str) -> None:
    """Select *value* in *combo*, falling back to ``userData`` or edit text."""
    idx = combo.findText(value)
    if idx < 0:
        idx = combo.findData(value)
    if idx < 0:
        low = str(value or "").strip().lower()
        for i in range(combo.count()):
            if (
                combo.itemText(i).strip().lower() == low
                or str(combo.itemData(i) or "").strip().lower() == low
            ):
                idx = i
                break
    if idx >= 0:
        combo.setCurrentIndex(idx)
    elif combo.isEditable():
        combo.setEditText(value)


def _resolve_channel_names(
    names: Sequence[Any],
    indices: Sequence[Any],
    available_markers: List[str],
) -> List[str]:
    """Resolve channel selections by marker name first, falling back to channel indices."""
    marker_set = set(available_markers)
    matched = [str(name) for name in names if str(name) in marker_set]
    if matched or not available_markers:
        return matched
    resolved: List[str] = []
    for raw_idx in indices:
        try:
            idx = int(raw_idx)
        except (TypeError, ValueError):
            continue
        if 0 <= idx < len(available_markers) and available_markers[idx] not in resolved:
            resolved.append(available_markers[idx])
    return resolved


def _rescale_unit_spinbox(
    spin: QDoubleSpinBox,
    prev_eff: float,
    new_eff: float,
    calibrated: bool,
    *,
    base_min_px: float,
    base_max_px: float,
    is_area: bool = False,
) -> None:
    """Rescale a length or area QDoubleSpinBox between px and µm units."""
    scale_ratio = (new_eff / prev_eff) if prev_eff > 0.0 else 1.0
    factor = (scale_ratio ** 2) if is_area else scale_ratio
    eff_bounds = (new_eff ** 2) if is_area else new_eff

    cur_val = float(spin.value())
    if cur_val > 0.0 and abs(factor - 1.0) > 1e-12:
        new_val = cur_val * factor
    else:
        new_val = cur_val
    if not calibrated:
        new_val = float(round(new_val))

    min_val = (
        round(base_min_px * eff_bounds, 2) if calibrated else float(base_min_px)
    )
    max_val = (
        max(float(base_max_px), round(base_max_px * eff_bounds, 2))
        if calibrated
        else float(base_max_px)
    )
    if base_min_px > 0.0 and min_val <= 0.0:
        min_val = 0.01

    step = (1.0 if is_area else 0.5) if calibrated else 1.0
    spin.blockSignals(True)
    try:
        spin.setRange(min_val, max_val)
        spin.setDecimals(2 if calibrated else 0)
        spin.setSingleStep(step)
        spin.setValue(max(min_val, min(max_val, new_val)))
    finally:
        spin.blockSignals(False)


class _StayOpenCheckBox(QCheckBox):
    """QCheckBox whose full horizontal row area toggles cleanly inside menus."""

    def hitButton(self, pos) -> bool:
        return self.rect().contains(pos)


class _StayOpenChecklistMenu(QMenu):
    """QMenu hosting a stay-open QWidgetAction while exposing synced item actions."""

    def __init__(self, owner: "MultiSelectButton") -> None:
        super().__init__(owner)
        self._owner = owner

    def actions(self) -> List[QAction]:
        return list(self._owner._compat_actions)

    def mouseReleaseEvent(self, event) -> None:
        if event is not None and self.rect().contains(event.pos()):
            event.accept()
            return
        super().mouseReleaseEvent(event)


class MultiSelectButton(QPushButton):
    """Pushbutton with compact stay-open searchable checklist popup."""

    selectionChanged = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setObjectName("MultiSelectBtn")
        self.setText("None")
        self.setToolTip("No channels selected")
        self.setStyleSheet(
            "QPushButton#MultiSelectBtn { text-align: left; padding: 4px 8px; }"
        )

        self._channel_groups_provider: Optional[Callable[[], Dict[str, List[str]]]] = None
        self._active_items_provider: Optional[Callable[[], Sequence[str]]] = None
        self._items: List[str] = []
        self._checkboxes: List[QCheckBox] = []
        self._checkbox_by_name: Dict[str, QCheckBox] = {}
        self._compat_actions: List[QAction] = []
        self._group_pill_buttons: List[tuple[QPushButton, List[str]]] = []
        self._suppress_signal: bool = False

        self.menu = _StayOpenChecklistMenu(self)
        self.setMenu(self.menu)
        self.menu.aboutToShow.connect(self._on_menu_about_to_show)
        self.menu.aboutToHide.connect(self._update_text)

        self._build_popup_widget()

    def _build_popup_widget(self) -> None:
        self._popup_widget = QWidget()
        self._popup_widget.setObjectName("MultiSelectPopup")
        self._popup_widget.setMinimumWidth(240)
        self._popup_widget.setMaximumWidth(340)
        self._popup_widget.setStyleSheet(
            f"QWidget#MultiSelectPopup {{ background-color: {COLOR_CARD_BG}; "
            f"border: 1px solid {COLOR_CARD_BORDER}; }} "
            f"QLineEdit {{ background-color: {COLOR_WELL_BG}; color: #F0F2F5; "
            f"border: 1px solid {COLOR_CARD_BORDER}; border-radius: 4px; "
            "padding: 3px 6px; font-size: 11px; } "
            "QScrollArea { background-color: transparent; border: none; }"
        )

        root = QVBoxLayout(self._popup_widget)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("Search channels...")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.textChanged.connect(self._apply_search_filter)
        root.addWidget(self.search_edit)

        quick_row = QHBoxLayout()
        quick_row.setContentsMargins(0, 0, 0, 0)
        quick_row.setSpacing(4)
        quick_btn_style = (
            f"QPushButton {{ background-color: {COLOR_INPUT_BG}; color: {COLOR_TEXT_HEADER}; "
            f"border: 1px solid {COLOR_INPUT_BORDER}; border-radius: 3px; padding: 3px 8px; "
            "font-size: 11px; font-weight: bold; } "
            "QPushButton:hover { background-color: #343A48; color: #FFFFFF; }"
        )
        self.btn_select_all = QPushButton("All")
        self.btn_select_all.setStyleSheet(quick_btn_style)
        self.btn_select_all.clicked.connect(lambda: self._set_all_checked(True))

        self.btn_select_none = QPushButton("None")
        self.btn_select_none.setStyleSheet(quick_btn_style)
        self.btn_select_none.clicked.connect(lambda: self._set_all_checked(False))

        self.btn_select_active = QPushButton("Active")
        self.btn_select_active.setStyleSheet(quick_btn_style)
        self.btn_select_active.clicked.connect(self._select_active_items)
        self.btn_select_active.setVisible(False)

        quick_row.addWidget(self.btn_select_all)
        quick_row.addWidget(self.btn_select_none)
        quick_row.addWidget(self.btn_select_active)
        quick_row.addStretch(1)
        root.addLayout(quick_row)

        self._groups_widget = QWidget()
        self._groups_widget.setObjectName("irisGroupsWidget")
        self._groups_widget.setStyleSheet(
            "QWidget#irisGroupsWidget { background-color: transparent; }"
        )
        self._groups_layout = QGridLayout(self._groups_widget)
        self._groups_layout.setContentsMargins(0, 0, 0, 0)
        self._groups_layout.setSpacing(4)
        self._groups_widget.setVisible(False)
        root.addWidget(self._groups_widget)

        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setMaximumHeight(220)
        self.scroll_area.setFrameShape(QFrame.NoFrame)

        self._items_container = QWidget()
        self._items_container.setObjectName("irisItemsContainer")
        self._items_container.setStyleSheet(
            "QWidget#irisItemsContainer { background-color: transparent; }"
        )
        self._items_layout = QVBoxLayout(self._items_container)
        self._items_layout.setContentsMargins(2, 2, 2, 2)
        self._items_layout.setSpacing(2)
        self._items_layout.addStretch(1)
        self.scroll_area.setWidget(self._items_container)
        root.addWidget(self.scroll_area)

        self._widget_action = QWidgetAction(self.menu)
        self._widget_action.setDefaultWidget(self._popup_widget)
        QMenu.addAction(self.menu, self._widget_action)

    def set_channel_groups_provider(
        self, provider: Optional[Callable[[], Dict[str, List[str]]]]
    ) -> None:
        self._channel_groups_provider = provider
        self._refresh_group_pills()

    def set_active_items_provider(
        self, provider: Optional[Callable[[], Sequence[str]]]
    ) -> None:
        self._active_items_provider = provider
        self.btn_select_active.setVisible(provider is not None)

    def _on_menu_about_to_show(self) -> None:
        self.btn_select_active.setVisible(self._active_items_provider is not None)
        self._refresh_group_pills()
        self._apply_search_filter(self.search_edit.text())

    def _apply_search_filter(self, text: str) -> None:
        query = str(text or "").strip().lower()
        for cb in self._checkboxes:
            cb.setVisible((not query) or (query in cb.text().lower()))

    def _pill_style(self, active: bool) -> str:
        if active:
            return (
                f"QPushButton {{ background-color: {COLOR_PRIMARY}; color: #FFFFFF; "
                "border: 1px solid #4B82B5; border-radius: 9px; padding: 2px 8px; "
                "font-size: 10px; font-weight: bold; } "
                "QPushButton:hover { background-color: #4A7FBA; }"
            )
        return (
            f"QPushButton {{ background-color: {COLOR_INPUT_BG}; color: {COLOR_MUTED}; "
            f"border: 1px solid {COLOR_CARD_BORDER}; border-radius: 9px; padding: 2px 8px; "
            "font-size: 10px; font-weight: bold; } "
            "QPushButton:hover { background-color: #343A48; color: #FFFFFF; }"
        )

    def _update_group_pill_styles(self) -> None:
        for btn, members in self._group_pill_buttons:
            valid = [self._checkbox_by_name[m] for m in members if m in self._checkbox_by_name]
            all_checked = bool(valid) and all(cb.isChecked() for cb in valid)
            btn.setStyleSheet(self._pill_style(all_checked))

    def _refresh_group_pills(self) -> None:
        while self._groups_layout.count():
            child = self._groups_layout.takeAt(0)
            w = child.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()
        self._group_pill_buttons.clear()

        if self._channel_groups_provider is None:
            self._groups_widget.setVisible(False)
            return

        try:
            raw_groups = self._channel_groups_provider() or {}
        except Exception:
            raw_groups = {}
        if not isinstance(raw_groups, dict):
            self._groups_widget.setVisible(False)
            return

        col_idx = 0
        row_idx = 0
        max_cols = 2
        for g_name, raw_members in raw_groups.items():
            if not isinstance(raw_members, (list, tuple, set)):
                continue
            members = [str(m) for m in raw_members if str(m) in self._checkbox_by_name]
            if not members:
                continue
            pill = QPushButton(str(g_name))
            pill.setMinimumWidth(0)
            pill.setToolTip(", ".join(members))
            pill.clicked.connect(
                lambda _chk=False, ms=list(members): self._on_group_pill_clicked(ms)
            )
            self._groups_layout.addWidget(pill, row_idx, col_idx)
            self._group_pill_buttons.append((pill, members))
            col_idx += 1
            if col_idx >= max_cols:
                col_idx = 0
                row_idx += 1

        self._groups_widget.setVisible(bool(self._group_pill_buttons))
        self._update_group_pill_styles()

    def _on_group_pill_clicked(self, members: List[str]) -> None:
        targets = [self._checkbox_by_name[m] for m in members if m in self._checkbox_by_name]
        if not targets:
            return
        target_checked = not all(cb.isChecked() for cb in targets)
        changed = False
        self._suppress_signal = True
        try:
            for cb in targets:
                if cb.isChecked() != target_checked:
                    cb.setChecked(target_checked)
                    changed = True
        finally:
            self._suppress_signal = False
        self._sync_compat_actions()
        self._update_group_pill_styles()
        self._update_text()
        if changed and not self.signalsBlocked():
            self.selectionChanged.emit()

    def _set_all_checked(self, checked: bool) -> None:
        changed = False
        self._suppress_signal = True
        try:
            for cb in self._checkboxes:
                if cb.isChecked() != checked:
                    cb.setChecked(checked)
                    changed = True
        finally:
            self._suppress_signal = False
        self._sync_compat_actions()
        self._update_group_pill_styles()
        self._update_text()
        if changed and not self.signalsBlocked():
            self.selectionChanged.emit()

    def _select_active_items(self) -> None:
        if self._active_items_provider is None:
            return
        try:
            active_items = {str(x) for x in (self._active_items_provider() or [])}
        except Exception:
            active_items = set()
        changed = False
        self._suppress_signal = True
        try:
            for cb in self._checkboxes:
                target = cb.text() in active_items
                if cb.isChecked() != target:
                    cb.setChecked(target)
                    changed = True
        finally:
            self._suppress_signal = False
        self._sync_compat_actions()
        self._update_group_pill_styles()
        self._update_text()
        if changed and not self.signalsBlocked():
            self.selectionChanged.emit()

    def _sync_compat_actions(self) -> None:
        for cb, act in zip(self._checkboxes, self._compat_actions):
            act.blockSignals(True)
            act.setChecked(cb.isChecked())
            act.blockSignals(False)

    def _on_checkbox_toggled(self, idx: int, checked: bool) -> None:
        if 0 <= idx < len(self._compat_actions):
            act = self._compat_actions[idx]
            act.blockSignals(True)
            act.setChecked(bool(checked))
            act.blockSignals(False)
        if self._suppress_signal:
            return
        self._update_group_pill_styles()
        self._update_text()
        if not self.signalsBlocked():
            self.selectionChanged.emit()

    def _on_compat_action_triggered(self, idx: int, checked: bool) -> None:
        if 0 <= idx < len(self._checkboxes):
            self._checkboxes[idx].setChecked(bool(checked))

    def addItems(self, items: List[str]) -> None:
        self.clear()
        for idx, raw_text in enumerate(items):
            text = str(raw_text)
            self._items.append(text)
            cb = _StayOpenCheckBox(text)
            cb.setStyleSheet("color: #E6E9F0; font-size: 11px; padding: 2px;")
            cb.toggled.connect(
                lambda chk, i=idx: self._on_checkbox_toggled(i, chk)
            )
            self._items_layout.insertWidget(self._items_layout.count() - 1, cb)
            self._checkboxes.append(cb)
            if text not in self._checkbox_by_name:
                self._checkbox_by_name[text] = cb

            act = QAction(text, self.menu)
            act.setCheckable(True)
            act.triggered.connect(
                lambda chk, i=idx: self._on_compat_action_triggered(i, chk)
            )
            self._compat_actions.append(act)

        self._refresh_group_pills()
        self._apply_search_filter(self.search_edit.text())
        self._update_text()

    def clear(self) -> None:
        for cb in self._checkboxes:
            self._items_layout.removeWidget(cb)
            cb.setParent(None)
            cb.deleteLater()
        for act in self._compat_actions:
            act.setParent(None)
            act.deleteLater()
        self._items.clear()
        self._checkboxes.clear()
        self._checkbox_by_name.clear()
        self._compat_actions.clear()
        self._refresh_group_pills()
        self._update_text()

    def get_checked_items(self) -> List[str]:
        return [cb.text() for cb in self._checkboxes if cb.isChecked()]

    def set_checked_items(self, items: List[str]) -> None:
        item_set = {str(x) for x in items}
        self._suppress_signal = True
        try:
            for cb in self._checkboxes:
                cb.setChecked(cb.text() in item_set)
        finally:
            self._suppress_signal = False
        self._sync_compat_actions()
        self._update_group_pill_styles()
        self._update_text()

    def _update_text(self) -> None:
        total = len(self._checkboxes)
        checked = self.get_checked_items()
        if not checked:
            self.setText("None")
            self.setToolTip("No channels selected")
            return
        joined = ", ".join(checked)
        self.setToolTip(joined)
        if len(checked) == total and total > 2:
            self.setText(f"All Channels ({total})")
        elif len(checked) <= 2 and len(joined) <= 24:
            self.setText(joined)
        else:
            self.setText(f"{len(checked)} / {total} Channels")


class StepWidget(QFrame):
    """Parameter configuration card for a single segmentation step."""

    removed = Signal(object)
    movedUp = Signal(object)
    movedDown = Signal(object)
    paramsChanged = Signal()

    STEP_TYPES = [
        "Nuclear (Base)",
        "Cytoplasm (Sequential)",
        "Independent (Whole-Cell / Dual)",
    ]

    def __init__(self, available_methods: List[str], markers: List[str], parent=None):
        super().__init__(parent)
        self.setObjectName("StepCard")
        self.setFrameShape(QFrame.StyledPanel)
        self.setStyleSheet(
            f"QFrame#StepCard {{ background-color: {COLOR_CARD_BG}; border-radius: 8px; "
            f"border: 1px solid {COLOR_CARD_BORDER}; margin-bottom: 2px; padding: 6px; }}"
        )
        self.available_methods = list(available_methods)
        self._preferred_method: str = ""
        self.markers = list(markers)
        self._scale_factor: float = 1.0
        self._scale_calibrated: bool = False
        self._groups_provider = None
        self._active_provider = None
        self._is_target_locked: bool = False

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(4, 4, 4, 4)
        main_layout.setSpacing(6)

        # Step Type Row
        row0 = QHBoxLayout()
        self.combo_type = QComboBox()
        self.combo_type.addItems(self.STEP_TYPES)
        self.combo_type.currentTextChanged.connect(self._on_type_changed)
        row0.addWidget(QLabel("Step Type:"))
        row0.addWidget(self.combo_type, stretch=1)

        self.lbl_status = QLabel("Idle")
        self.lbl_status.setStyleSheet(f"color: {COLOR_MUTED}; font-size: 10px; font-weight: bold;")
        row0.addWidget(self.lbl_status)

        move_btn_style = (
            f"QPushButton {{ background-color: {COLOR_INPUT_BG}; color: {COLOR_TEXT_HEADER}; "
            f"border: 1px solid {COLOR_INPUT_BORDER}; border-radius: 3px; "
            "padding: 1px 5px; font-size: 10px; font-weight: bold; } "
            "QPushButton:hover { background-color: #343A48; color: #FFFFFF; } "
            f"QPushButton:disabled {{ color: {COLOR_MUTED}; }}"
        )
        self.btn_move_up = QPushButton("Up")
        self.btn_move_up.setObjectName("btnStepMoveUp")
        self.btn_move_up.setFixedHeight(20)
        self.btn_move_up.setToolTip("Move step up")
        self.btn_move_up.setStyleSheet(move_btn_style)
        self.btn_move_up.clicked.connect(lambda _checked=False: self.movedUp.emit(self))
        row0.addWidget(self.btn_move_up)

        self.btn_move_down = QPushButton("Down")
        self.btn_move_down.setObjectName("btnStepMoveDown")
        self.btn_move_down.setFixedHeight(20)
        self.btn_move_down.setToolTip("Move step down")
        self.btn_move_down.setStyleSheet(move_btn_style)
        self.btn_move_down.clicked.connect(lambda _checked=False: self.movedDown.emit(self))
        row0.addWidget(self.btn_move_down)

        self.btn_remove = QPushButton("X")
        self.btn_remove.setObjectName("btnStepRemove")
        self.btn_remove.setFixedSize(20, 20)
        self.btn_remove.setStyleSheet(
            f"QPushButton#btnStepRemove {{ background-color: {COLOR_DANGER}; color: white; "
            "font-weight: bold; border-radius: 3px; }"
        )
        self.btn_remove.clicked.connect(lambda _checked=False: self.removed.emit(self))
        row0.addWidget(self.btn_remove)
        main_layout.addLayout(row0)

        # Method Row
        self.row_method = QHBoxLayout()
        self.lbl_algorithm = QLabel("Algorithm:")
        self.combo_method = QComboBox()
        self.combo_method.addItems(self.available_methods)
        self.combo_method.currentTextChanged.connect(self._on_method_changed)
        self.row_method.addWidget(self.lbl_algorithm)
        self.row_method.addWidget(self.combo_method, stretch=1)

        main_layout.addLayout(self.row_method)

        # Channels Row
        self.row_channels = QHBoxLayout()
        self.combo_nuc = QComboBox()
        self.combo_mem = MultiSelectButton()
        self._update_dropdowns()

        self.lbl_nuc = QLabel("Nuc:")
        self.row_channels.addWidget(self.lbl_nuc)
        self.row_channels.addWidget(self.combo_nuc, stretch=1)
        self.lbl_mem = QLabel("Mem:")
        self.row_channels.addWidget(self.lbl_mem)
        self.row_channels.addWidget(self.combo_mem, stretch=1)
        main_layout.addLayout(self.row_channels)

        # Advanced Model Settings Stack
        self.stack = QStackedWidget()
        self._build_cellpose_page()
        self._build_stardist_page()
        self._build_instanseg_page()
        self._build_cellsam_page()
        self.page_empty = QWidget()
        self.stack.addWidget(self.page_empty)
        main_layout.addWidget(self.stack)

        # Compact inline Min Area row for model steps
        self.row_min_area_widget = QWidget()
        row_area = QHBoxLayout(self.row_min_area_widget)
        row_area.setContentsMargins(0, 0, 0, 0)
        row_area.setSpacing(6)
        self.lbl_min_cell_area = QLabel("Min Area (px²):")
        row_area.addWidget(self.lbl_min_cell_area)
        self.spin_min_cell_area = QDoubleSpinBox()
        self.spin_min_cell_area.setDecimals(0)
        self.spin_min_cell_area.setRange(0.0, 100000.0)
        self.spin_min_cell_area.setSingleStep(1.0)
        self.spin_min_cell_area.setValue(0.0)
        self.spin_min_cell_area.setSpecialValueText("Off")
        row_area.addWidget(self.spin_min_cell_area)
        row_area.addStretch()
        main_layout.addWidget(self.row_min_area_widget)

        # Collapsible Advanced Native Parameters section
        self.btn_toggle_advanced = QPushButton("More Native Parameters")
        self.btn_toggle_advanced.setCheckable(True)
        self.btn_toggle_advanced.setChecked(False)
        self.btn_toggle_advanced.setStyleSheet(BUTTON_SECONDARY)
        self.btn_toggle_advanced.toggled.connect(self._on_advanced_toggled)
        main_layout.addWidget(self.btn_toggle_advanced)

        self.advanced_container = QFrame()
        self.advanced_container.setObjectName("AdvancedParamsFrame")
        self.advanced_container.setStyleSheet(
            "QFrame#AdvancedParamsFrame { background-color: #1b1f27; "
            "border: 1px solid #3c4352; border-radius: 6px; padding: 4px; }"
        )
        adv_layout = QVBoxLayout(self.advanced_container)
        adv_layout.setContentsMargins(6, 6, 6, 6)
        adv_layout.setSpacing(6)

        self._build_shared_advanced_section(adv_layout)

        self.adv_stack = QStackedWidget()
        self._build_cellpose_advanced_page()
        self._build_stardist_advanced_page()
        self._build_instanseg_advanced_page()
        self._build_cellsam_advanced_page()
        self.adv_page_empty = QWidget()
        self.adv_stack.addWidget(self.adv_page_empty)
        adv_layout.addWidget(self.adv_stack)

        self.advanced_container.setVisible(False)
        main_layout.addWidget(self.advanced_container)

        # Wire paramsChanged across all controls
        self._wire_param_signals()

        self._sync_method_combo_for_step_type()
        self._on_method_changed(self.combo_method.currentText())
        self._on_type_changed(self.combo_type.currentText())
        configure_dark_comboboxes(self)

    def _on_advanced_toggled(self, checked: bool) -> None:
        self.advanced_container.setVisible(bool(checked))

    def _build_shared_advanced_section(self, parent_layout: QVBoxLayout) -> None:
        shared_form = QFormLayout()
        shared_form.setContentsMargins(0, 0, 0, 0)
        shared_form.setSpacing(4)

        row_area_sigma = QHBoxLayout()
        self.lbl_max_cell_area = QLabel("Max Area (px²):")
        self.spin_max_cell_area = QDoubleSpinBox()
        self.spin_max_cell_area.setDecimals(0)
        self.spin_max_cell_area.setRange(0.0, 1000000.0)
        self.spin_max_cell_area.setSingleStep(1.0)
        self.spin_max_cell_area.setValue(0.0)
        self.spin_max_cell_area.setSpecialValueText("Unlimited")
        self.spin_gaussian_sigma = QDoubleSpinBox()
        self.spin_gaussian_sigma.setRange(0.0, 10.0)
        self.spin_gaussian_sigma.setSingleStep(0.1)
        self.spin_gaussian_sigma.setDecimals(2)
        self.spin_gaussian_sigma.setValue(0.0)
        self.spin_gaussian_sigma.setSuffix(" px")
        self.spin_gaussian_sigma.setToolTip(
            "Pre-segmentation Gaussian smoothing kernel standard deviation in pixels (0 = disabled)"
        )
        row_area_sigma.addWidget(self.spin_max_cell_area, 1)
        lbl_sigma = QLabel("Sigma:")
        lbl_sigma.setToolTip(
            "Pre-segmentation Gaussian smoothing kernel standard deviation in pixels (0 = disabled)"
        )
        row_area_sigma.addWidget(lbl_sigma)
        row_area_sigma.addWidget(self.spin_gaussian_sigma)
        shared_form.addRow(self.lbl_max_cell_area, row_area_sigma)

        row_norm = QHBoxLayout()
        self.spin_norm_pmin = QDoubleSpinBox()
        self.spin_norm_pmin.setRange(0.0, 50.0)
        self.spin_norm_pmin.setSingleStep(0.5)
        self.spin_norm_pmin.setDecimals(1)
        self.spin_norm_pmin.setValue(1.0)
        self.spin_norm_pmax = QDoubleSpinBox()
        self.spin_norm_pmax.setRange(50.0, 100.0)
        self.spin_norm_pmax.setSingleStep(0.1)
        self.spin_norm_pmax.setDecimals(1)
        self.spin_norm_pmax.setValue(99.8)
        row_norm.addWidget(self.spin_norm_pmin, 1)
        row_norm.addWidget(QLabel("Max %:"))
        row_norm.addWidget(self.spin_norm_pmax, 1)
        shared_form.addRow("Norm Min %:", row_norm)

        self.chk_pre_normalize_clip = QCheckBox("Pre-clip Percentiles")
        self.chk_pre_normalize_clip.setChecked(False)
        self.chk_pre_normalize_clip.setToolTip(
            "Clip intensities to [Norm Min %, Max %] before model normalization "
            "(unchecked matches native upstream preprocessing)"
        )
        shared_form.addRow("", self.chk_pre_normalize_clip)

        row_expand = QHBoxLayout()
        self.lbl_expand_radius = QLabel("Expand (px):")
        self.spin_expand_radius = QDoubleSpinBox()
        self.spin_expand_radius.setDecimals(0)
        self.spin_expand_radius.setRange(0.0, 200.0)
        self.spin_expand_radius.setSingleStep(1.0)
        self.spin_expand_radius.setValue(0.0)
        self.combo_expansion_mode = DataComboBox()
        self.combo_expansion_mode.addItem("Distance", "distance")
        self.combo_expansion_mode.addItem("Watershed", "watershed")
        row_expand.addWidget(self.spin_expand_radius)
        row_expand.addWidget(QLabel("Mode:"))
        row_expand.addWidget(self.combo_expansion_mode, 1)
        shared_form.addRow(self.lbl_expand_radius, row_expand)

        self.txt_extra_kwargs = QLineEdit()
        self.txt_extra_kwargs.setPlaceholderText('{"key": value} optional native kwargs')
        self.txt_extra_kwargs.setToolTip(
            'Optional JSON dictionary of native backend keyword arguments (for example {"diameter": 30})'
        )
        self.txt_extra_kwargs.textChanged.connect(self._validate_extra_kwargs_style)
        shared_form.addRow("Advanced Model Options (JSON):", self.txt_extra_kwargs)

        parent_layout.addLayout(shared_form)

    def _validate_extra_kwargs_style(self, text: str) -> None:
        raw = text.strip()
        if not raw:
            self.txt_extra_kwargs.setStyleSheet("")
            return
        try:
            parsed = json.loads(raw)
            valid = isinstance(parsed, dict)
        except (ValueError, TypeError):
            valid = False
        if valid:
            self.txt_extra_kwargs.setStyleSheet("")
        else:
            self.txt_extra_kwargs.setStyleSheet(f"QLineEdit {{ border: 1px solid {COLOR_DANGER}; }}")

    def _parse_extra_kwargs(self) -> dict:
        raw = self.txt_extra_kwargs.text().strip()
        if not raw:
            return {}
        try:
            parsed = json.loads(raw)
        except (ValueError, TypeError):
            return {}
        return parsed if isinstance(parsed, dict) else {}

    def _build_cellpose_page(self) -> None:
        self.page_cp = QWidget()
        form = QFormLayout(self.page_cp)
        form.setContentsMargins(0, 2, 0, 2)
        form.setSpacing(4)

        row_top = QHBoxLayout()
        self.combo_cp_model = QComboBox()
        self.combo_cp_model.setEditable(True)
        cp_models = get_supported_cellpose_models()
        self.combo_cp_model.addItems(cp_models)
        if "cpsam_v2" in cp_models:
            self.combo_cp_model.setCurrentText("cpsam_v2")
        self.combo_cp_model.setToolTip(
            "Select built-in Cellpose model or enter custom weights path"
        )
        self.lbl_cp_diam = QLabel("Diam (px):")
        self.spin_cp_diam = QDoubleSpinBox()
        self.spin_cp_diam.setDecimals(0)
        self.spin_cp_diam.setRange(0.0, 500.0)
        self.spin_cp_diam.setSingleStep(1.0)
        self.spin_cp_diam.setValue(0.0)
        self.spin_cp_diam.setSpecialValueText("Auto")
        row_top.addWidget(self.combo_cp_model, 1)
        row_top.addWidget(self.lbl_cp_diam)
        row_top.addWidget(self.spin_cp_diam)
        form.addRow("Model:", row_top)

        row_thresh = QHBoxLayout()
        self.spin_cp_flow = QDoubleSpinBox()
        self.spin_cp_flow.setRange(0.0, 3.0)
        self.spin_cp_flow.setSingleStep(0.05)
        self.spin_cp_flow.setDecimals(2)
        self.spin_cp_flow.setValue(0.4)

        self.spin_cp_cellprob = QDoubleSpinBox()
        self.spin_cp_cellprob.setRange(-6.0, 6.0)
        self.spin_cp_cellprob.setSingleStep(0.2)
        self.spin_cp_cellprob.setDecimals(2)
        self.spin_cp_cellprob.setValue(0.0)

        row_thresh.addWidget(self.spin_cp_flow)
        row_thresh.addWidget(QLabel("Cellprob:"))
        row_thresh.addWidget(self.spin_cp_cellprob)
        form.addRow("Flow Thresh:", row_thresh)

        self.spin_cp_tile_overlap = QDoubleSpinBox()
        self.spin_cp_tile_overlap.setRange(0.05, 0.50)
        self.spin_cp_tile_overlap.setSingleStep(0.05)
        self.spin_cp_tile_overlap.setDecimals(2)
        self.spin_cp_tile_overlap.setValue(0.10)
        self.spin_cp_tile_overlap.setToolTip(
            "Fraction of tile overlap (0.05 to 0.50 required by Cellpose tiling)"
        )
        form.addRow("Tile Overlap:", self.spin_cp_tile_overlap)

        self.stack.addWidget(self.page_cp)

    def _build_cellpose_advanced_page(self) -> None:
        self.adv_page_cp = QWidget()
        form = QFormLayout(self.adv_page_cp)
        form.setContentsMargins(0, 2, 0, 2)
        form.setSpacing(4)

        row_flags = QHBoxLayout()
        self.chk_cp_resample = QCheckBox("Resample")
        self.chk_cp_resample.setChecked(True)
        self.chk_cp_augment = QCheckBox("Augment")
        self.chk_cp_augment.setChecked(False)
        self.chk_cp_normalize = QCheckBox("Normalize")
        self.chk_cp_normalize.setChecked(True)
        row_flags.addWidget(self.chk_cp_resample)
        row_flags.addWidget(self.chk_cp_augment)
        row_flags.addWidget(self.chk_cp_normalize)
        form.addRow("Options:", row_flags)

        row_niter = QHBoxLayout()
        self.spin_cp_niter = QSpinBox()
        self.spin_cp_niter.setRange(0, 2000)
        self.spin_cp_niter.setValue(0)
        self.spin_cp_niter.setSpecialValueText("Auto")
        self.spin_cp_niter.setToolTip(
            "Number of Euler flow-integration iterations in Cellpose (0 = Auto based on diameter)"
        )
        self.spin_cp_max_size_frac = QDoubleSpinBox()
        self.spin_cp_max_size_frac.setRange(0.05, 1.00)
        self.spin_cp_max_size_frac.setSingleStep(0.05)
        self.spin_cp_max_size_frac.setDecimals(2)
        self.spin_cp_max_size_frac.setValue(0.40)
        row_niter.addWidget(self.spin_cp_niter, 1)
        row_niter.addWidget(QLabel("Max Size Frac:"))
        row_niter.addWidget(self.spin_cp_max_size_frac)
        form.addRow("Dynamics Iterations:", row_niter)

        row_batch = QHBoxLayout()
        self.spin_cp_batch_size = QSpinBox()
        self.spin_cp_batch_size.setRange(1, 64)
        self.spin_cp_batch_size.setValue(8)
        self.spin_cp_bsize = QSpinBox()
        self.spin_cp_bsize.setRange(0, 1024)
        self.spin_cp_bsize.setValue(0)
        self.spin_cp_bsize.setSpecialValueText("Auto")
        row_batch.addWidget(self.spin_cp_batch_size, 1)
        lbl_tile_bsize = QLabel("Tile Block Size (px):")
        lbl_tile_bsize.setToolTip("Tile block size in pixels used during Cellpose inference (0 = Auto)")
        row_batch.addWidget(lbl_tile_bsize)
        row_batch.addWidget(self.spin_cp_bsize, 1)
        form.addRow("Batch Size:", row_batch)

        self.spin_cp_stitch = QDoubleSpinBox()
        self.spin_cp_stitch.setRange(0.0, 1.0)
        self.spin_cp_stitch.setSingleStep(0.05)
        self.spin_cp_stitch.setDecimals(2)
        self.spin_cp_stitch.setValue(0.0)
        self.lbl_cp_min_size = QLabel("Min Size (px²):")
        self.spin_cp_min_size = QDoubleSpinBox()
        self.spin_cp_min_size.setDecimals(0)
        self.spin_cp_min_size.setRange(0.0, 1000000.0)
        self.spin_cp_min_size.setSingleStep(1.0)
        self.spin_cp_min_size.setValue(15.0)
        self.spin_cp_min_size.setToolTip(
            "Native Cellpose min_size area threshold (converted to integer px² on run)"
        )
        row_stitch = QHBoxLayout()
        row_stitch.addWidget(self.spin_cp_stitch, 1)
        row_stitch.addWidget(self.lbl_cp_min_size)
        row_stitch.addWidget(self.spin_cp_min_size, 1)
        form.addRow("Stitch Thresh:", row_stitch)

        self.adv_stack.addWidget(self.adv_page_cp)
        self.combo_cp_model.currentTextChanged.connect(self._on_cp_model_changed)
        self._on_cp_model_changed(self.combo_cp_model.currentText())

    def _on_cp_model_changed(self, model_text: str) -> None:
        mt = str(model_text or "").strip().lower()
        if mt.startswith("cpsam"):
            self.spin_cp_bsize.blockSignals(True)
            try:
                self.spin_cp_bsize.setValue(256)
            finally:
                self.spin_cp_bsize.blockSignals(False)
            self.spin_cp_bsize.setEnabled(False)
            self.spin_cp_bsize.setToolTip(
                "Tile block size is fixed at 256 px by Cellpose-SAM models"
            )
        else:
            self.spin_cp_bsize.setEnabled(True)
            self.spin_cp_bsize.setToolTip(
                "Tile block size in pixels (0 = Auto)"
            )

    def _build_stardist_page(self) -> None:
        self.page_sd = QWidget()
        form = QFormLayout(self.page_sd)
        form.setContentsMargins(0, 2, 0, 2)
        form.setSpacing(4)

        self.combo_sd_model = QComboBox()
        self.combo_sd_model.setEditable(True)
        self.combo_sd_model.addItems(
            ["2D_versatile_fluo", "2D_paper_dsb2018"]
        )
        form.addRow("Model:", self.combo_sd_model)

        self.chk_sd_model_defaults = QCheckBox("Use Model Default Thresholds")
        self.chk_sd_model_defaults.setChecked(True)
        form.addRow("", self.chk_sd_model_defaults)

        row_thresh = QHBoxLayout()
        self.spin_sd_prob = QDoubleSpinBox()
        self.spin_sd_prob.setRange(0.0, 1.0)
        self.spin_sd_prob.setSingleStep(0.05)
        self.spin_sd_prob.setDecimals(2)
        self.spin_sd_prob.setValue(0.5)

        self.spin_sd_nms = QDoubleSpinBox()
        self.spin_sd_nms.setRange(0.0, 1.0)
        self.spin_sd_nms.setSingleStep(0.05)
        self.spin_sd_nms.setDecimals(2)
        self.spin_sd_nms.setValue(0.4)

        row_thresh.addWidget(self.spin_sd_prob)
        row_thresh.addWidget(QLabel("NMS:"))
        row_thresh.addWidget(self.spin_sd_nms)
        form.addRow("Prob Thresh:", row_thresh)

        self.chk_sd_model_defaults.toggled.connect(self._on_sd_defaults_toggled)
        self._on_sd_defaults_toggled(True)

        self.chk_sd_norm = QCheckBox("Normalize Input")
        self.chk_sd_norm.setChecked(True)
        form.addRow("", self.chk_sd_norm)

        self.stack.addWidget(self.page_sd)

    def _build_stardist_advanced_page(self) -> None:
        self.adv_page_sd = QWidget()
        form = QFormLayout(self.adv_page_sd)
        form.setContentsMargins(0, 2, 0, 2)
        form.setSpacing(4)

        row_scale = QHBoxLayout()
        self.spin_sd_scale = QDoubleSpinBox()
        self.spin_sd_scale.setRange(0.10, 5.00)
        self.spin_sd_scale.setSingleStep(0.10)
        self.spin_sd_scale.setDecimals(2)
        self.spin_sd_scale.setValue(1.00)
        self.chk_sd_sparse = QCheckBox("Sparse")
        self.chk_sd_sparse.setChecked(True)
        row_scale.addWidget(self.spin_sd_scale, 1)
        row_scale.addWidget(self.chk_sd_sparse)
        form.addRow("Scale:", row_scale)

        self.spin_sd_n_tiles = QSpinBox()
        self.spin_sd_n_tiles.setRange(0, 32)
        self.spin_sd_n_tiles.setValue(0)
        self.spin_sd_n_tiles.setSpecialValueText("Auto")
        form.addRow("Tiles Grid (n):", self.spin_sd_n_tiles)

        self.adv_stack.addWidget(self.adv_page_sd)

    def _on_sd_defaults_toggled(self, checked: bool) -> None:
        self.spin_sd_prob.setEnabled(not checked)
        self.spin_sd_nms.setEnabled(not checked)

    def _build_instanseg_page(self) -> None:
        self.page_is = QWidget()
        form = QFormLayout(self.page_is)
        form.setContentsMargins(0, 2, 0, 2)
        form.setSpacing(4)

        self.combo_is_model = QComboBox()
        self.combo_is_model.setEditable(True)
        self.combo_is_model.addItems(
            [
                "fluorescence_nuclei_and_cells",
                "fluorescence_nuclei",
                "fluorescence_cells",
            ]
        )
        self.combo_is_model.setToolTip(
            "InstanSeg model/head preset ('fluorescence_nuclei' and 'fluorescence_cells' "
            "run the nuclear or whole-cell head of fluorescence_nuclei_and_cells)"
        )
        form.addRow("Model:", self.combo_is_model)

        row_opts = QHBoxLayout()
        self.spin_is_pixel_size = QDoubleSpinBox()
        self.spin_is_pixel_size.setRange(0.0, 10.0)
        self.spin_is_pixel_size.setSingleStep(0.05)
        self.spin_is_pixel_size.setDecimals(3)
        self.spin_is_pixel_size.setSpecialValueText("Auto")
        self.spin_is_pixel_size.setValue(0.0)
        self.spin_is_pixel_size.setToolTip(
            "Pixel size (µm/px) for InstanSeg rescaling. "
            "When set to Auto (0.0), uses the calibrated workspace Resolution when set."
        )
        self.chk_is_cleanup = QCheckBox("Cleanup Fragments")
        self.chk_is_cleanup.setChecked(True)
        row_opts.addWidget(self.spin_is_pixel_size)
        row_opts.addWidget(self.chk_is_cleanup)
        form.addRow("Pixel Size (µm):", row_opts)

        self.stack.addWidget(self.page_is)

    def _build_instanseg_advanced_page(self) -> None:
        self.adv_page_is = QWidget()
        form = QFormLayout(self.adv_page_is)
        form.setContentsMargins(0, 2, 0, 2)
        form.setSpacing(4)

        self.combo_is_target = DataComboBox()
        for disp_t, raw_t in (
            ("Auto", "auto"),
            ("All Outputs (Nuclei + Cells)", "all_outputs"),
            ("Nuclei", "nuclei"),
            ("Cells", "cells"),
        ):
            self.combo_is_target.addItem(disp_t, raw_t)
        form.addRow("Target Head:", self.combo_is_target)

        self.chk_is_resolve = QCheckBox("Resolve Cell & Nucleus")
        self.chk_is_resolve.setChecked(True)
        form.addRow("", self.chk_is_resolve)

        row_norm = QHBoxLayout()
        self.chk_is_normalise = QCheckBox("Normalise")
        self.chk_is_normalise.setChecked(True)
        self.chk_is_rescale_output = QCheckBox("Rescale Output")
        self.chk_is_rescale_output.setChecked(True)
        row_norm.addWidget(self.chk_is_normalise)
        row_norm.addWidget(self.chk_is_rescale_output)
        form.addRow("Pipeline:", row_norm)

        row_tile = QHBoxLayout()
        self.spin_is_tile_size = QSpinBox()
        self.spin_is_tile_size.setRange(128, 2048)
        self.spin_is_tile_size.setSingleStep(64)
        self.spin_is_tile_size.setValue(512)
        self.spin_is_batch_size = QSpinBox()
        self.spin_is_batch_size.setRange(1, 32)
        self.spin_is_batch_size.setValue(1)
        row_tile.addWidget(self.spin_is_tile_size, 1)
        row_tile.addWidget(QLabel("Batch:"))
        row_tile.addWidget(self.spin_is_batch_size)
        form.addRow("Tile Size:", row_tile)

        row_seed = QHBoxLayout()
        self.spin_is_seed_thresh = QDoubleSpinBox()
        self.spin_is_seed_thresh.setRange(0.0, 1.0)
        self.spin_is_seed_thresh.setSingleStep(0.05)
        self.spin_is_seed_thresh.setDecimals(2)
        self.spin_is_seed_thresh.setValue(0.0)
        self.spin_is_seed_thresh.setSpecialValueText("Auto")
        self.spin_is_mask_thresh = QDoubleSpinBox()
        self.spin_is_mask_thresh.setRange(0.0, 1.0)
        self.spin_is_mask_thresh.setSingleStep(0.05)
        self.spin_is_mask_thresh.setDecimals(2)
        self.spin_is_mask_thresh.setValue(0.0)
        self.spin_is_mask_thresh.setSpecialValueText("Auto")
        row_seed.addWidget(self.spin_is_seed_thresh, 1)
        row_seed.addWidget(QLabel("Mask:"))
        row_seed.addWidget(self.spin_is_mask_thresh, 1)
        form.addRow("Seed Thresh:", row_seed)

        row_peak = QHBoxLayout()
        self.spin_is_peak_dist = QSpinBox()
        self.spin_is_peak_dist.setRange(0, 50)
        self.spin_is_peak_dist.setValue(0)
        self.spin_is_peak_dist.setSpecialValueText("Auto")
        self.spin_is_overlap_thresh = QDoubleSpinBox()
        self.spin_is_overlap_thresh.setRange(0.0, 1.0)
        self.spin_is_overlap_thresh.setSingleStep(0.05)
        self.spin_is_overlap_thresh.setDecimals(2)
        self.spin_is_overlap_thresh.setValue(0.0)
        self.spin_is_overlap_thresh.setSpecialValueText("Auto")
        row_peak.addWidget(self.spin_is_peak_dist, 1)
        row_peak.addWidget(QLabel("Overlap:"))
        row_peak.addWidget(self.spin_is_overlap_thresh, 1)
        form.addRow("Peak Dist:", row_peak)

        self.spin_is_window_size = QSpinBox()
        self.spin_is_window_size.setRange(0, 512)
        self.spin_is_window_size.setValue(0)
        self.spin_is_window_size.setSpecialValueText("Auto")
        form.addRow("Window Size:", self.spin_is_window_size)

        self.adv_stack.addWidget(self.adv_page_is)

    def _build_cellsam_page(self) -> None:
        self.page_cs = QWidget()
        form = QFormLayout(self.page_cs)
        form.setContentsMargins(0, 2, 0, 2)
        form.setSpacing(4)

        self.combo_cs_model = QComboBox()
        self.combo_cs_model.setEditable(True)
        self.combo_cs_model.addItems(["cellsam_general", "cellsam_extra"])
        self.combo_cs_model.setToolTip(
            "Select built-in CellSAM checkpoint ('cellsam_general' or 'cellsam_extra')"
        )
        form.addRow("Model:", self.combo_cs_model)

        self.txt_cs_token = QLineEdit()
        self.txt_cs_token.setPlaceholderText("DeepCell Token")
        self.txt_cs_token.setEchoMode(QLineEdit.Password)
        form.addRow("Token:", self.txt_cs_token)

        self.spin_cs_bbox = QDoubleSpinBox()
        self.spin_cs_bbox.setRange(0.0, 1.0)
        self.spin_cs_bbox.setSingleStep(0.05)
        self.spin_cs_bbox.setDecimals(2)
        self.spin_cs_bbox.setValue(0.4)
        form.addRow("BBox Thresh:", self.spin_cs_bbox)

        self.lbl_cs_status = QLabel()
        self.lbl_cs_status.setWordWrap(True)
        form.addRow("Status:", self.lbl_cs_status)

        self.stack.addWidget(self.page_cs)

    def _update_cs_status(self, *_args: Any) -> None:
        """Refresh CellSAM DeepCell token and local checkpoint readiness indicator."""
        raw_path = (
            self.txt_cs_model_path.text().strip()
            if hasattr(self, "txt_cs_model_path")
            else ""
        )
        model_path = os.path.expanduser(raw_path) if raw_path else ""
        token = self.txt_cs_token.text().strip() or os.environ.get(
            "DEEPCELL_ACCESS_TOKEN", ""
        ).strip()
        model_name = self.combo_cs_model.currentText().strip() or "cellsam_general"

        has_cached = False
        cache_dir = Path.home() / ".deepcell" / "models"
        if cache_dir.is_dir():
            has_cached = any(cache_dir.glob(f"cellsam_v*/{model_name}.pt")) or (
                cache_dir / f"{model_name}.pt"
            ).is_file()

        if model_path:
            if Path(model_path).is_file():
                msg = f"Local checkpoint ready: {Path(model_path).name}"
                color = CONFIDENCE_HIGH_COLOR
            else:
                msg = f"Local checkpoint not found: {model_path}"
                color = COLOR_DANGER
        elif has_cached:
            msg = f"Cached checkpoint ready ({model_name})"
            color = CONFIDENCE_HIGH_COLOR
        elif token:
            msg = "DeepCell token configured (auto-downloads on run)"
            color = COLOR_INFO
        else:
            msg = "Set DeepCell Token or local Model Path"
            color = COLOR_MUTED

        self.lbl_cs_status.setText(msg)
        self.lbl_cs_status.setStyleSheet(f"color: {color}; font-size: 10px;")

    def _build_cellsam_advanced_page(self) -> None:
        self.adv_page_cs = QWidget()
        form = QFormLayout(self.adv_page_cs)
        form.setContentsMargins(0, 2, 0, 2)
        form.setSpacing(4)

        self.txt_cs_model_path = QLineEdit()
        self.txt_cs_model_path.setPlaceholderText("Optional local checkpoint path")
        form.addRow("Model Path:", self.txt_cs_model_path)

        row_wsi = QHBoxLayout()
        self.combo_cs_use_wsi = DataComboBox()
        for disp_w, raw_w in (
            ("Auto", "auto"),
            ("Enabled", "true"),
            ("Disabled", "false"),
        ):
            self.combo_cs_use_wsi.addItem(disp_w, raw_w)
        self.chk_cs_low_contrast = QCheckBox("Low Contrast")
        self.chk_cs_low_contrast.setChecked(False)
        row_wsi.addWidget(self.combo_cs_use_wsi, 1)
        row_wsi.addWidget(self.chk_cs_low_contrast)
        form.addRow("WSI Mode:", row_wsi)

        row_block = QHBoxLayout()
        self.spin_cs_block_size = QSpinBox()
        self.spin_cs_block_size.setRange(128, 2048)
        self.spin_cs_block_size.setSingleStep(32)
        self.spin_cs_block_size.setValue(400)
        self.spin_cs_overlap = QSpinBox()
        self.spin_cs_overlap.setRange(16, 512)
        self.spin_cs_overlap.setSingleStep(8)
        self.spin_cs_overlap.setValue(56)
        row_block.addWidget(self.spin_cs_block_size, 1)
        row_block.addWidget(QLabel("Overlap:"))
        row_block.addWidget(self.spin_cs_overlap, 1)
        form.addRow("Block Size:", row_block)

        row_iou = QHBoxLayout()
        self.spin_cs_iou_depth = QSpinBox()
        self.spin_cs_iou_depth.setRange(16, 512)
        self.spin_cs_iou_depth.setSingleStep(8)
        self.spin_cs_iou_depth.setValue(56)
        self.spin_cs_iou_thresh = QDoubleSpinBox()
        self.spin_cs_iou_thresh.setRange(0.05, 0.95)
        self.spin_cs_iou_thresh.setSingleStep(0.05)
        self.spin_cs_iou_thresh.setDecimals(2)
        self.spin_cs_iou_thresh.setValue(0.50)
        row_iou.addWidget(self.spin_cs_iou_depth, 1)
        row_iou.addWidget(QLabel("IoU Thresh:"))
        row_iou.addWidget(self.spin_cs_iou_thresh, 1)
        form.addRow("IoU Depth:", row_iou)

        row_flags_a = QHBoxLayout()
        self.chk_cs_gauge_size = QCheckBox("Gauge Size")
        self.chk_cs_gauge_size.setChecked(False)
        self.chk_cs_postprocess = QCheckBox("Postprocess")
        self.chk_cs_postprocess.setChecked(False)
        self.chk_cs_remove_bounds = QCheckBox("Remove Bounds")
        self.chk_cs_remove_bounds.setChecked(False)
        row_flags_a.addWidget(self.chk_cs_gauge_size)
        row_flags_a.addWidget(self.chk_cs_postprocess)
        row_flags_a.addWidget(self.chk_cs_remove_bounds)
        form.addRow("WSI / Clean:", row_flags_a)

        self.chk_cs_all_channels = QCheckBox("Use All Channels")
        self.chk_cs_all_channels.setChecked(False)
        form.addRow("Channels:", self.chk_cs_all_channels)

        self.adv_stack.addWidget(self.adv_page_cs)

    def _wire_param_signals(self) -> None:
        emit_fn = lambda *_args: self.paramsChanged.emit()  # noqa: E731
        for combo in (
            self.combo_type,
            self.combo_method,
            self.combo_nuc,
            self.combo_cp_model,
            self.combo_sd_model,
            self.combo_is_model,
            self.combo_expansion_mode,
            self.combo_is_target,
            self.combo_cs_model,
            self.combo_cs_use_wsi,
        ):
            combo.currentTextChanged.connect(emit_fn)

        self.combo_mem.selectionChanged.connect(emit_fn)

        for spin in (
            self.spin_cp_diam,
            self.spin_cp_flow,
            self.spin_cp_cellprob,
            self.spin_cp_tile_overlap,
            self.spin_cp_niter,
            self.spin_cp_max_size_frac,
            self.spin_cp_batch_size,
            self.spin_cp_bsize,
            self.spin_cp_stitch,
            self.spin_cp_min_size,
            self.spin_sd_prob,
            self.spin_sd_nms,
            self.spin_sd_scale,
            self.spin_sd_n_tiles,
            self.spin_is_pixel_size,
            self.spin_is_tile_size,
            self.spin_is_batch_size,
            self.spin_is_seed_thresh,
            self.spin_is_mask_thresh,
            self.spin_is_peak_dist,
            self.spin_is_overlap_thresh,
            self.spin_is_window_size,
            self.spin_cs_bbox,
            self.spin_cs_block_size,
            self.spin_cs_overlap,
            self.spin_cs_iou_depth,
            self.spin_cs_iou_thresh,
            self.spin_min_cell_area,
            self.spin_max_cell_area,
            self.spin_gaussian_sigma,
            self.spin_norm_pmin,
            self.spin_norm_pmax,
            self.spin_expand_radius,
        ):
            spin.valueChanged.connect(emit_fn)

        for chk in (
            self.chk_sd_norm,
            self.chk_sd_model_defaults,
            self.chk_sd_sparse,
            self.chk_is_cleanup,
            self.chk_is_resolve,
            self.chk_is_normalise,
            self.chk_is_rescale_output,
            self.chk_cp_resample,
            self.chk_cp_augment,
            self.chk_cp_normalize,
            self.chk_cs_low_contrast,
            self.chk_cs_gauge_size,
            self.chk_cs_postprocess,
            self.chk_cs_remove_bounds,
            self.chk_cs_all_channels,
            self.chk_pre_normalize_clip,
        ):
            chk.toggled.connect(emit_fn)

        self.txt_cs_token.textChanged.connect(emit_fn)
        self.txt_cs_model_path.textChanged.connect(emit_fn)
        self.combo_cs_model.currentTextChanged.connect(self._update_cs_status)
        self.txt_cs_token.textChanged.connect(self._update_cs_status)
        self.txt_cs_model_path.textChanged.connect(self._update_cs_status)
        self.txt_extra_kwargs.textChanged.connect(emit_fn)
        self._update_cs_status()

    def _update_dropdowns(self) -> None:
        curr_nuc = self.combo_nuc.currentText()
        checked_mems = self.combo_mem.get_checked_items()

        self.combo_nuc.blockSignals(True)
        self.combo_mem.blockSignals(True)
        self.combo_nuc.clear()
        self.combo_mem.clear()

        for m in self.markers:
            self.combo_nuc.addItem(m)
        self.combo_mem.addItems(self.markers)

        nuclear_match = next(
            (m for m in self.markers if _is_nuclear_marker(m)),
            None,
        )
        keep_current = curr_nuc in self.markers and not (
            nuclear_match is not None and _is_generic_marker_fallback(curr_nuc)
        )
        if keep_current:
            self.combo_nuc.setCurrentText(curr_nuc)
        elif nuclear_match is not None:
            self.combo_nuc.setCurrentText(nuclear_match)
        elif self.markers:
            self.combo_nuc.setCurrentIndex(0)

        self.combo_mem.set_checked_items(checked_mems)
        self.combo_mem.blockSignals(False)
        self.combo_nuc.blockSignals(False)

    def _sync_method_combo_for_step_type(self) -> None:
        step_type = self.combo_type.currentText()
        if step_type in ("Cytoplasm (Sequential)", "Independent (Whole-Cell / Dual)"):
            effective = [
                m for m in self.available_methods if m not in _NUCLEAR_ONLY_METHODS
            ]
        else:
            effective = list(self.available_methods)

        curr = self.combo_method.currentText()
        self.combo_method.blockSignals(True)
        try:
            self.combo_method.clear()
            if effective:
                self.combo_method.addItems(effective)
                if curr in effective:
                    target = curr
                elif self._preferred_method in effective:
                    target = self._preferred_method
                else:
                    target = effective[0]
                self.combo_method.setCurrentText(target)
                self.combo_method.setToolTip("")
            else:
                self.combo_method.setToolTip(
                    "No compatible segmentation backend installed (run 'iris setup-segmentation')"
                )
        finally:
            self.combo_method.blockSignals(False)

    def _sync_model_options_for_step_type(self) -> None:
        step_type = self.combo_type.currentText()

        if step_type == "Nuclear (Base)":
            is_allowed = ["fluorescence_nuclei_and_cells", "fluorescence_nuclei"]
            locked_target: Optional[str] = "nuclei"
        elif step_type == "Cytoplasm (Sequential)":
            is_allowed = ["fluorescence_nuclei_and_cells", "fluorescence_cells"]
            locked_target = "cells"
        else:
            is_allowed = list(_ALL_INSTANSEG_PRESETS)
            locked_target = None

        curr_is_model = self.combo_is_model.currentText().strip()
        self.combo_is_model.blockSignals(True)
        try:
            self.combo_is_model.clear()
            self.combo_is_model.addItems(is_allowed)
            if curr_is_model in is_allowed:
                self.combo_is_model.setCurrentText(curr_is_model)
            elif curr_is_model and curr_is_model not in _ALL_INSTANSEG_PRESETS:
                self.combo_is_model.setEditText(curr_is_model)
            else:
                self.combo_is_model.setCurrentText("fluorescence_nuclei_and_cells")
        finally:
            self.combo_is_model.blockSignals(False)

        self.combo_is_target.blockSignals(True)
        try:
            if locked_target is not None:
                _set_combo_value(self.combo_is_target, locked_target)
                self.combo_is_target.setEnabled(False)
                self._is_target_locked = True
            else:
                self.combo_is_target.setEnabled(True)
                if self._is_target_locked:
                    _set_combo_value(self.combo_is_target, "auto")
                    self._is_target_locked = False
        finally:
            self.combo_is_target.blockSignals(False)

        cp_models = get_supported_cellpose_models()
        if step_type == "Cytoplasm (Sequential)":
            cp_allowed = [m for m in cp_models if m != "nuclei"] or ["cpsam_v2"]
        else:
            cp_allowed = list(cp_models)
        curr_cp = self.combo_cp_model.currentText().strip()
        self.combo_cp_model.blockSignals(True)
        try:
            self.combo_cp_model.clear()
            self.combo_cp_model.addItems(cp_allowed)
            if step_type == "Cytoplasm (Sequential)" and curr_cp == "nuclei":
                next_cp = "cpsam_v2" if "cpsam_v2" in cp_allowed else cp_allowed[0]
                self.combo_cp_model.setCurrentText(next_cp)
            elif curr_cp in cp_allowed:
                self.combo_cp_model.setCurrentText(curr_cp)
            elif curr_cp:
                self.combo_cp_model.setEditText(curr_cp)
            else:
                next_cp = "cpsam_v2" if "cpsam_v2" in cp_allowed else cp_allowed[0]
                self.combo_cp_model.setCurrentText(next_cp)
        finally:
            self.combo_cp_model.blockSignals(False)
        self._on_cp_model_changed(self.combo_cp_model.currentText())

    def _sync_default_norm_percentiles(self, method_name: str) -> None:
        if self.chk_pre_normalize_clip.isChecked():
            return
        target_pair = METHOD_DEFAULT_NORM_PERCENTILES.get(method_name)
        if target_pair is None:
            return
        curr_pair = (
            round(float(self.spin_norm_pmin.value()), 1),
            round(float(self.spin_norm_pmax.value()), 1),
        )
        if curr_pair not in _KNOWN_DEFAULT_NORM_PAIRS:
            return
        self.spin_norm_pmin.blockSignals(True)
        self.spin_norm_pmax.blockSignals(True)
        try:
            self.spin_norm_pmin.setValue(float(target_pair[0]))
            self.spin_norm_pmax.setValue(float(target_pair[1]))
        finally:
            self.spin_norm_pmin.blockSignals(False)
            self.spin_norm_pmax.blockSignals(False)

    def update_available_methods(self, methods: List[str]) -> None:
        self.available_methods = list(methods)
        self._sync_method_combo_for_step_type()
        self._sync_model_options_for_step_type()
        self._on_method_changed(self.combo_method.currentText())

    def _on_method_changed(self, method_name: str, *, sync_norm: bool = True) -> None:
        if method_name:
            self._preferred_method = method_name
        if method_name == "Cellpose":
            self.stack.setCurrentWidget(self.page_cp)
            self.adv_stack.setCurrentWidget(self.adv_page_cp)
        elif method_name == "StarDist":
            self.stack.setCurrentWidget(self.page_sd)
            self.adv_stack.setCurrentWidget(self.adv_page_sd)
        elif method_name == "InstanSeg":
            self.stack.setCurrentWidget(self.page_is)
            self.adv_stack.setCurrentWidget(self.adv_page_is)
        elif method_name == "CellSAM":
            self.stack.setCurrentWidget(self.page_cs)
            self.adv_stack.setCurrentWidget(self.adv_page_cs)
        else:
            self.stack.setCurrentWidget(self.page_empty)
            self.adv_stack.setCurrentWidget(self.adv_page_empty)

        if sync_norm:
            self._sync_default_norm_percentiles(method_name)

        step_type = self.combo_type.currentText()
        if step_type == "Nuclear (Base)":
            self.lbl_mem.hide()
            self.combo_mem.hide()
        elif method_name == "StarDist":
            self.lbl_mem.hide()
            self.combo_mem.hide()
        else:
            self.lbl_mem.show()
            self.combo_mem.show()

    def _on_type_changed(self, _step_type: str) -> None:
        self.advanced_container.setVisible(self.btn_toggle_advanced.isChecked())
        self._sync_method_combo_for_step_type()
        self._sync_model_options_for_step_type()
        self._on_method_changed(self.combo_method.currentText())

    def update_markers(self, markers: List[str]) -> None:
        self.markers = list(markers)
        self._update_dropdowns()

    def set_status(self, status: str) -> None:
        self.lbl_status.setText(status)
        color = COLOR_MUTED
        if status == "Running":
            color = COLOR_INFO
        elif status == "Done":
            color = CONFIDENCE_HIGH_COLOR
        elif status in ("Failed", "Error"):
            color = COLOR_DANGER
        self.lbl_status.setStyleSheet(f"color: {color}; font-size: 10px; font-weight: bold;")

    def set_channel_providers(self, groups_provider, active_provider) -> None:
        """Store and forward channel-group and active-channel providers."""
        self._groups_provider = groups_provider
        self._active_provider = active_provider
        self.combo_mem.set_channel_groups_provider(groups_provider)
        self.combo_mem.set_active_items_provider(active_provider)

    def set_scale_calibration(self, scale_factor: float, calibrated: bool) -> None:
        """Rescale length/area step controls between px and µm units."""
        safe_scale = (
            float(scale_factor) if (scale_factor and float(scale_factor) > 0.0) else 1.0
        )
        prev_eff = (
            self._scale_factor
            if (self._scale_calibrated and self._scale_factor > 0.0)
            else 1.0
        )
        new_cal = bool(calibrated)
        new_eff = safe_scale if new_cal else 1.0
        self._scale_factor = safe_scale
        self._scale_calibrated = new_cal

        self.lbl_cp_diam.setText("Diam (µm):" if new_cal else "Diam (px):")
        self.lbl_cp_min_size.setText(
            "Min Size (µm²):" if new_cal else "Min Size (px²):"
        )
        self.lbl_expand_radius.setText("Expand (µm):" if new_cal else "Expand (px):")
        self.lbl_min_cell_area.setText(
            "Min Area (µm²):" if new_cal else "Min Area (px²):"
        )
        self.lbl_max_cell_area.setText(
            "Max Area (µm²):" if new_cal else "Max Area (px²):"
        )

        for spin, bmin, bmax, is_area in (
            (self.spin_cp_diam, 0.0, 500.0, False),
            (self.spin_cp_min_size, 0.0, 1000000.0, True),
            (self.spin_expand_radius, 0.0, 200.0, False),
            (self.spin_min_cell_area, 0.0, 100000.0, True),
            (self.spin_max_cell_area, 0.0, 1000000.0, True),
        ):
            _rescale_unit_spinbox(
                spin,
                prev_eff,
                new_eff,
                new_cal,
                base_min_px=bmin,
                base_max_px=bmax,
                is_area=is_area,
            )

        if new_cal and scale_factor > 0.0:
            self.spin_is_pixel_size.blockSignals(True)
            try:
                self.spin_is_pixel_size.setValue(float(scale_factor))
            finally:
                self.spin_is_pixel_size.blockSignals(False)

    def _effective_scale(self) -> float:
        return (
            self._scale_factor
            if (self._scale_calibrated and self._scale_factor > 0.0)
            else 1.0
        )

    def get_step_config(self, markers_list: List[str]) -> SegmentationStep:
        step_type = self.combo_type.currentText()
        method = self.combo_method.currentText() or self._preferred_method
        rule = "Independent" if step_type == "Independent (Whole-Cell / Dual)" else step_type
        eff = self._effective_scale()

        nuc = self.combo_nuc.currentText()
        nuc_idx = markers_list.index(nuc) if nuc in markers_list else 0

        checked_mems = self.combo_mem.get_checked_items()
        mem_indices = [markers_list.index(m) for m in checked_mems if m in markers_list]

        params: Dict[str, object] = {
            "nuclear_channel": nuc_idx,
            "membrane_channels": mem_indices,
            "dilation_radius": 0,
            "gaussian_sigma": float(self.spin_gaussian_sigma.value()),
            "norm_pmin": float(self.spin_norm_pmin.value()),
            "norm_pmax": float(self.spin_norm_pmax.value()),
            "pre_normalize_clip": bool(self.chk_pre_normalize_clip.isChecked()),
            "min_cell_area": max(
                0, int(round(float(self.spin_min_cell_area.value()) / (eff ** 2)))
            ),
            "max_cell_area": max(
                0, int(round(float(self.spin_max_cell_area.value()) / (eff ** 2)))
            ),
            "expand_radius": max(
                0, int(round(float(self.spin_expand_radius.value()) / eff))
            ),
            "expansion_mode": str(
                self.combo_expansion_mode.currentData() or self.combo_expansion_mode.currentText()
            ).strip().lower(),
            "extra_kwargs": self._parse_extra_kwargs(),
        }

        if method == "Cellpose":
            diam_ui = float(self.spin_cp_diam.value())
            diam = int(round(diam_ui / eff)) if diam_ui > 0.0 else 0
            niter_val = self.spin_cp_niter.value()
            bsize_val = self.spin_cp_bsize.value()
            params["model_type"] = self.combo_cp_model.currentText().strip()
            params["diameter"] = diam if diam > 0 else None
            params["flow_threshold"] = float(self.spin_cp_flow.value())
            params["cellprob_threshold"] = float(self.spin_cp_cellprob.value())
            params["tile_overlap"] = float(self.spin_cp_tile_overlap.value())
            params["resample"] = bool(self.chk_cp_resample.isChecked())
            params["augment"] = bool(self.chk_cp_augment.isChecked())
            params["niter"] = int(niter_val) if niter_val > 0 else None
            params["max_size_fraction"] = float(self.spin_cp_max_size_frac.value())
            params["batch_size"] = int(self.spin_cp_batch_size.value())
            params["bsize"] = int(bsize_val) if bsize_val > 0 else None
            params["stitch_threshold"] = float(self.spin_cp_stitch.value())
            params["min_size"] = max(
                0, int(round(float(self.spin_cp_min_size.value()) / (eff ** 2)))
            )
            params["cellpose_normalize"] = bool(self.chk_cp_normalize.isChecked())
        elif method == "StarDist":
            use_defaults = bool(self.chk_sd_model_defaults.isChecked())
            params["model_name"] = self.combo_sd_model.currentText().strip()
            params["use_model_default_thresholds"] = use_defaults
            params["prob_thresh"] = None if use_defaults else float(self.spin_sd_prob.value())
            params["nms_thresh"] = None if use_defaults else float(self.spin_sd_nms.value())
            params["normalize_input"] = bool(self.chk_sd_norm.isChecked())
            params["scale"] = float(self.spin_sd_scale.value())
            params["sparse"] = bool(self.chk_sd_sparse.isChecked())
            params["n_tiles_grid"] = int(self.spin_sd_n_tiles.value())
        elif method == "InstanSeg":
            seed_t = float(self.spin_is_seed_thresh.value())
            mask_t = float(self.spin_is_mask_thresh.value())
            peak_d = int(self.spin_is_peak_dist.value())
            ov_t = float(self.spin_is_overlap_thresh.value())
            win_sz = int(self.spin_is_window_size.value())
            params["model_name"] = self.combo_is_model.currentText().strip()
            raw_is_ps = float(self.spin_is_pixel_size.value())
            if raw_is_ps > 0.0:
                params["pixel_size"] = raw_is_ps
            elif self._scale_calibrated and self._scale_factor > 0.0:
                params["pixel_size"] = float(self._scale_factor)
            else:
                params["pixel_size"] = None
            params["cleanup_fragments"] = bool(self.chk_is_cleanup.isChecked())
            params["target"] = str(
                self.combo_is_target.currentData() or self.combo_is_target.currentText()
            ).strip().lower()
            params["resolve_cell_and_nucleus"] = bool(self.chk_is_resolve.isChecked())
            params["normalise"] = bool(self.chk_is_normalise.isChecked())
            params["rescale_output"] = bool(self.chk_is_rescale_output.isChecked())
            params["tile_size"] = int(self.spin_is_tile_size.value())
            params["batch_size"] = int(self.spin_is_batch_size.value())
            params["seed_threshold"] = seed_t if seed_t > 0.0 else None
            params["mask_threshold"] = mask_t if mask_t > 0.0 else None
            params["peak_distance"] = peak_d if peak_d > 0 else None
            params["overlap_threshold"] = ov_t if ov_t > 0.0 else None
            params["window_size"] = win_sz if win_sz > 0 else None
        elif method == "CellSAM":
            params["model_name"] = self.combo_cs_model.currentText().strip() or "cellsam_general"
            params["token"] = self.txt_cs_token.text().strip()
            params["bbox_threshold"] = float(self.spin_cs_bbox.value())
            params["model_path"] = self.txt_cs_model_path.text().strip()
            params["low_contrast_enhancement"] = bool(self.chk_cs_low_contrast.isChecked())
            params["use_wsi"] = str(
                self.combo_cs_use_wsi.currentData() or self.combo_cs_use_wsi.currentText()
            ).strip().lower()
            params["gauge_cell_size"] = bool(self.chk_cs_gauge_size.isChecked())
            params["block_size"] = int(self.spin_cs_block_size.value())
            params["overlap"] = int(self.spin_cs_overlap.value())
            params["iou_depth"] = int(self.spin_cs_iou_depth.value())
            params["iou_threshold"] = float(self.spin_cs_iou_thresh.value())
            params["postprocess"] = bool(self.chk_cs_postprocess.isChecked())
            params["remove_boundaries"] = bool(self.chk_cs_remove_bounds.isChecked())
            params["use_all_channels"] = bool(self.chk_cs_all_channels.isChecked())

        return SegmentationStep(method_name=method, params=params, rule=rule)

    def to_config_dict(self, markers: List[str]) -> Dict[str, Any]:
        """Serialize this step's UI state, channel names/indices, and params to a JSON dict."""
        step = self.get_step_config(markers)
        nuc_name = self.combo_nuc.currentText()
        nuc_idx = (
            markers.index(nuc_name)
            if nuc_name in markers
            else max(0, int(self.combo_nuc.currentIndex()))
        )
        mem_names = list(self.combo_mem.get_checked_items())
        mem_indices = [markers.index(m) for m in mem_names if m in markers]
        serialized_params = copy.deepcopy(step.params)
        if (
            "pixel_size" in serialized_params
            and float(self.spin_is_pixel_size.value()) <= 0.0
        ):
            serialized_params["pixel_size"] = None
        return {
            "step_type": self.combo_type.currentText(),
            "rule": step.rule,
            "method_name": step.method_name,
            "nuclear_channel_name": nuc_name,
            "nuclear_channel_index": nuc_idx,
            "membrane_channel_names": mem_names,
            "membrane_channel_indices": mem_indices,
            "params": serialized_params,
            "advanced_expanded": bool(self.btn_toggle_advanced.isChecked()),
        }

    def apply_config_dict(self, cfg: Dict[str, Any], markers: List[str]) -> None:
        """Restore this step's UI state from a serialized config dict."""
        if not isinstance(cfg, dict):
            return
        params = cfg.get("params") if isinstance(cfg.get("params"), dict) else cfg
        if markers:
            self.update_markers(list(markers))

        prev_blocked = self.blockSignals(True)
        try:
            method = str(cfg.get("method_name") or "").strip()
            raw_type = str(cfg.get("step_type") or cfg.get("rule") or "Nuclear (Base)")
            if raw_type == "Independent" and self.combo_type.findText(
                "Independent (Whole-Cell / Dual)"
            ) >= 0:
                raw_type = "Independent (Whole-Cell / Dual)"
            if method in _NUCLEAR_ONLY_METHODS and raw_type in (
                "Independent",
                "Independent (Whole-Cell / Dual)",
            ):
                raw_type = "Nuclear (Base)"
            if self.combo_type.findText(raw_type) >= 0:
                self.combo_type.setCurrentText(raw_type)
            elif raw_type == "Cytoplasm (Sequential)":
                self.combo_type.setCurrentText("Cytoplasm (Sequential)")
            else:
                self.combo_type.setCurrentText("Nuclear (Base)")

            self._sync_method_combo_for_step_type()
            self._sync_model_options_for_step_type()

            if method:
                self._preferred_method = method
            if method and self.combo_method.findText(method) >= 0:
                self.combo_method.setCurrentText(method)
            elif not method:
                method = self.combo_method.currentText()
            else:
                method = self.combo_method.currentText()

            self._on_method_changed(method, sync_norm=True)

            nuc_name = cfg.get("nuclear_channel_name")
            nuc_idx = cfg.get("nuclear_channel_index", params.get("nuclear_channel", 0))
            if nuc_name is not None and self.combo_nuc.findText(str(nuc_name)) >= 0:
                self.combo_nuc.setCurrentText(str(nuc_name))
            elif isinstance(nuc_idx, int) and 0 <= nuc_idx < self.combo_nuc.count():
                self.combo_nuc.setCurrentIndex(nuc_idx)
            elif self.combo_nuc.count() > 0:
                self.combo_nuc.setCurrentIndex(0)

            mem_names = cfg.get("membrane_channel_names") or []
            mem_indices = (
                cfg["membrane_channel_indices"]
                if cfg.get("membrane_channel_indices") is not None
                else (params.get("membrane_channels") or [])
            )
            resolved_mems = _resolve_channel_names(mem_names, mem_indices, self.markers)
            self.combo_mem.set_checked_items(resolved_mems)

            self._apply_shared_params(params)
            self._apply_method_params(method, params)

            if "advanced_expanded" in cfg:
                self.btn_toggle_advanced.setChecked(bool(cfg["advanced_expanded"]))
                self.advanced_container.setVisible(bool(cfg["advanced_expanded"]))

            self._sync_model_options_for_step_type()
            self._on_method_changed(self.combo_method.currentText(), sync_norm=False)
        finally:
            self.blockSignals(prev_blocked)

    def _apply_shared_params(self, params: Dict[str, Any]) -> None:
        eff = self._effective_scale()
        if "min_cell_area" in params and params["min_cell_area"] is not None:
            px_val = max(0, int(round(float(params["min_cell_area"]))))
            self.spin_min_cell_area.setValue(
                px_val * (eff ** 2) if self._scale_calibrated else float(px_val)
            )
        if "max_cell_area" in params and params["max_cell_area"] is not None:
            px_val = max(0, int(round(float(params["max_cell_area"]))))
            self.spin_max_cell_area.setValue(
                px_val * (eff ** 2) if self._scale_calibrated else float(px_val)
            )
        if "gaussian_sigma" in params and params["gaussian_sigma"] is not None:
            self.spin_gaussian_sigma.setValue(float(params["gaussian_sigma"]))
        if "norm_pmin" in params and params["norm_pmin"] is not None:
            self.spin_norm_pmin.setValue(float(params["norm_pmin"]))
        if "norm_pmax" in params and params["norm_pmax"] is not None:
            self.spin_norm_pmax.setValue(float(params["norm_pmax"]))
        if "pre_normalize_clip" in params and params["pre_normalize_clip"] is not None:
            self.chk_pre_normalize_clip.setChecked(bool(params["pre_normalize_clip"]))
        if "expand_radius" in params and params["expand_radius"] is not None:
            px_val = max(0, int(round(float(params["expand_radius"]))))
            self.spin_expand_radius.setValue(
                px_val * eff if self._scale_calibrated else float(px_val)
            )
        if "expansion_mode" in params and params["expansion_mode"] is not None:
            _set_combo_value(self.combo_expansion_mode, str(params["expansion_mode"]))
        if "extra_kwargs" in params:
            extra = params["extra_kwargs"]
            if isinstance(extra, dict):
                self.txt_extra_kwargs.setText(json.dumps(extra) if extra else "")
            elif isinstance(extra, str):
                self.txt_extra_kwargs.setText(extra)
            else:
                self.txt_extra_kwargs.setText("")

    def _apply_method_params(self, method: str, params: Dict[str, Any]) -> None:
        eff = self._effective_scale()
        if method == "Cellpose":
            if "model_type" in params and params["model_type"] is not None:
                _set_combo_value(self.combo_cp_model, str(params["model_type"]))
            if "diameter" in params:
                px_val = max(0, int(round(float(params["diameter"] or 0))))
                self.spin_cp_diam.setValue(
                    px_val * eff if (self._scale_calibrated and px_val > 0) else float(px_val)
                )
            if "flow_threshold" in params and params["flow_threshold"] is not None:
                self.spin_cp_flow.setValue(float(params["flow_threshold"]))
            if "cellprob_threshold" in params and params["cellprob_threshold"] is not None:
                self.spin_cp_cellprob.setValue(float(params["cellprob_threshold"]))
            if "tile_overlap" in params and params["tile_overlap"] is not None:
                self.spin_cp_tile_overlap.setValue(float(params["tile_overlap"]))
            if "resample" in params:
                self.chk_cp_resample.setChecked(bool(params["resample"]))
            if "augment" in params:
                self.chk_cp_augment.setChecked(bool(params["augment"]))
            if "niter" in params:
                self.spin_cp_niter.setValue(int(params["niter"] or 0))
            if "max_size_fraction" in params and params["max_size_fraction"] is not None:
                self.spin_cp_max_size_frac.setValue(float(params["max_size_fraction"]))
            if "batch_size" in params and params["batch_size"] is not None:
                self.spin_cp_batch_size.setValue(int(params["batch_size"]))
            if "bsize" in params:
                self.spin_cp_bsize.setValue(int(params["bsize"] or 0))
            if "stitch_threshold" in params and params["stitch_threshold"] is not None:
                self.spin_cp_stitch.setValue(float(params["stitch_threshold"]))
            if "min_size" in params and params["min_size"] is not None:
                px_val = max(0, int(round(float(params["min_size"]))))
                self.spin_cp_min_size.setValue(
                    px_val * (eff ** 2) if self._scale_calibrated else float(px_val)
                )
            if "cellpose_normalize" in params:
                self.chk_cp_normalize.setChecked(bool(params["cellpose_normalize"]))
            self._on_cp_model_changed(self.combo_cp_model.currentText())
        elif method == "StarDist":
            if "model_name" in params and params["model_name"] is not None:
                _set_combo_value(self.combo_sd_model, str(params["model_name"]))
            if "use_model_default_thresholds" in params:
                use_def = bool(params["use_model_default_thresholds"])
                self.chk_sd_model_defaults.setChecked(use_def)
                self._on_sd_defaults_toggled(use_def)
            if params.get("prob_thresh") is not None:
                self.spin_sd_prob.setValue(float(params["prob_thresh"]))
            if params.get("nms_thresh") is not None:
                self.spin_sd_nms.setValue(float(params["nms_thresh"]))
            if "normalize_input" in params:
                self.chk_sd_norm.setChecked(bool(params["normalize_input"]))
            if "scale" in params and params["scale"] is not None:
                self.spin_sd_scale.setValue(float(params["scale"]))
            if "sparse" in params:
                self.chk_sd_sparse.setChecked(bool(params["sparse"]))
            if "n_tiles_grid" in params and params["n_tiles_grid"] is not None:
                self.spin_sd_n_tiles.setValue(int(params["n_tiles_grid"]))
        elif method == "InstanSeg":
            if "model_name" in params and params["model_name"] is not None:
                _set_combo_value(self.combo_is_model, str(params["model_name"]))
            if "pixel_size" in params:
                self.spin_is_pixel_size.setValue(
                    float(params["pixel_size"])
                    if params["pixel_size"] is not None
                    else 0.0
                )
            if "cleanup_fragments" in params:
                self.chk_is_cleanup.setChecked(bool(params["cleanup_fragments"]))
            if "target" in params and params["target"] is not None:
                _set_combo_value(self.combo_is_target, str(params["target"]))
            if "resolve_cell_and_nucleus" in params:
                self.chk_is_resolve.setChecked(bool(params["resolve_cell_and_nucleus"]))
            if "normalise" in params:
                self.chk_is_normalise.setChecked(bool(params["normalise"]))
            if "rescale_output" in params:
                self.chk_is_rescale_output.setChecked(bool(params["rescale_output"]))
            if "tile_size" in params and params["tile_size"] is not None:
                self.spin_is_tile_size.setValue(int(params["tile_size"]))
            if "batch_size" in params and params["batch_size"] is not None:
                self.spin_is_batch_size.setValue(int(params["batch_size"]))
            if "seed_threshold" in params:
                self.spin_is_seed_thresh.setValue(float(params["seed_threshold"] or 0.0))
            if "mask_threshold" in params:
                self.spin_is_mask_thresh.setValue(float(params["mask_threshold"] or 0.0))
            if "peak_distance" in params:
                self.spin_is_peak_dist.setValue(int(params["peak_distance"] or 0))
            if "overlap_threshold" in params:
                self.spin_is_overlap_thresh.setValue(
                    float(params["overlap_threshold"] or 0.0)
                )
            if "window_size" in params:
                self.spin_is_window_size.setValue(int(params["window_size"] or 0))
        elif method == "CellSAM":
            if "model_name" in params and params["model_name"] is not None:
                _set_combo_value(self.combo_cs_model, str(params["model_name"]))
            if "token" in params and params["token"] is not None:
                self.txt_cs_token.setText(str(params["token"]))
            if "bbox_threshold" in params and params["bbox_threshold"] is not None:
                self.spin_cs_bbox.setValue(float(params["bbox_threshold"]))
            if "model_path" in params and params["model_path"] is not None:
                self.txt_cs_model_path.setText(str(params["model_path"]))
            if "low_contrast_enhancement" in params:
                self.chk_cs_low_contrast.setChecked(bool(params["low_contrast_enhancement"]))
            if "use_wsi" in params and params["use_wsi"] is not None:
                _set_combo_value(self.combo_cs_use_wsi, str(params["use_wsi"]))
            if "gauge_cell_size" in params:
                self.chk_cs_gauge_size.setChecked(bool(params["gauge_cell_size"]))
            if "block_size" in params and params["block_size"] is not None:
                self.spin_cs_block_size.setValue(int(params["block_size"]))
            if "overlap" in params and params["overlap"] is not None:
                self.spin_cs_overlap.setValue(int(params["overlap"]))
            if "iou_depth" in params and params["iou_depth"] is not None:
                self.spin_cs_iou_depth.setValue(int(params["iou_depth"]))
            if "iou_threshold" in params and params["iou_threshold"] is not None:
                self.spin_cs_iou_thresh.setValue(float(params["iou_threshold"]))
            if "postprocess" in params:
                self.chk_cs_postprocess.setChecked(bool(params["postprocess"]))
            if "remove_boundaries" in params:
                self.chk_cs_remove_bounds.setChecked(bool(params["remove_boundaries"]))
            if "use_all_channels" in params:
                self.chk_cs_all_channels.setChecked(bool(params["use_all_channels"]))
            self._update_cs_status()


class PipelineGroupWidget(QWidget):
    """Group container holding an ordered sequence of SegmentationSteps."""

    groupParamsChanged = Signal()

    def __init__(self, available_methods: List[str], markers: List[str], parent=None):
        super().__init__(parent)
        self.available_methods = list(available_methods)
        self.markers = list(markers)
        self._scale_factor: float = 1.0
        self._scale_calibrated: bool = False
        self._groups_provider = None
        self._active_provider = None
        self._is_target_locked: bool = False
        self.step_widgets: List[StepWidget] = []

        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QFrame.NoFrame)

        self.content_widget = QWidget()
        self.main_layout = QVBoxLayout(self.content_widget)
        self.main_layout.setContentsMargins(5, 5, 5, 5)
        self.main_layout.setSpacing(6)
        self.scroll_area.setWidget(self.content_widget)

        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.addWidget(self.scroll_area)

        row_name = QHBoxLayout()
        row_name.addWidget(QLabel("Pipeline Name:"))
        self.txt_name = QLineEdit()
        row_name.addWidget(self.txt_name)
        self.main_layout.addLayout(row_name)

        info = QLabel(
            "Steps execute top-to-bottom. Build this pipeline to yield one "
            "final Nuclear & Cytoplasm mask."
        )
        info.setStyleSheet(SECTION_SUBTITLE_STYLE)
        info.setWordWrap(True)
        self.main_layout.addWidget(info)

        self.steps_layout = QVBoxLayout()
        self.main_layout.addLayout(self.steps_layout)

        self.btn_add = QPushButton("+ Add Step")
        self.btn_add.setMinimumHeight(28)
        self.btn_add.setStyleSheet(BUTTON_SECONDARY)
        self.btn_add.clicked.connect(self._add_step)
        self.main_layout.addWidget(self.btn_add)

        # Completion Dilation Bar
        self.completion_bar = QFrame()
        self.completion_bar.setObjectName("CompletionDilationBar")
        self.completion_bar.setStyleSheet(
            f"QFrame#CompletionDilationBar {{ background-color: {COLOR_CARD_BG}; "
            f"border: 1px solid {COLOR_CARD_BORDER}; border-radius: 6px; padding: 4px; }}"
        )
        comp_layout = QVBoxLayout(self.completion_bar)
        comp_layout.setContentsMargins(6, 6, 6, 6)
        comp_layout.setSpacing(4)

        self.chk_require_nuclear_match = QCheckBox("Require 1:1 nuclear match")
        self.chk_require_nuclear_match.setToolTip(
            "When checked, every cytoplasm mask must pair 1:1 with a nucleus.\n"
            "Uncheck on Independent steps to keep native single-pass whole-cell masks untouched."
        )
        self.chk_require_nuclear_match.setChecked(True)
        comp_layout.addWidget(self.chk_require_nuclear_match)

        self.chk_auto_complete_cyto = QCheckBox("Auto-dilate unmatched nuclei")
        self.chk_auto_complete_cyto.setToolTip(
            "Final step: grow a cytoplasm ring (radius below) around every nucleus\n"
            "that no earlier step assigned cytoplasm to. Runs after all steps."
        )
        self.chk_auto_complete_cyto.setChecked(True)
        self.chk_require_nuclear_match.toggled.connect(
            lambda _checked: self.groupParamsChanged.emit()
        )
        self.chk_auto_complete_cyto.toggled.connect(self._on_auto_complete_toggled)
        comp_layout.addWidget(self.chk_auto_complete_cyto)

        comp_opts = QHBoxLayout()
        comp_opts.setSpacing(6)
        self.lbl_fallback_dilate = QLabel("Radius (px):")
        comp_opts.addWidget(self.lbl_fallback_dilate)
        self.spin_fallback_dilate = QDoubleSpinBox()
        self.spin_fallback_dilate.setDecimals(0)
        self.spin_fallback_dilate.setRange(1.0, 200.0)
        self.spin_fallback_dilate.setSingleStep(1.0)
        self.spin_fallback_dilate.setValue(5.0)
        comp_opts.addWidget(self.spin_fallback_dilate)
        comp_opts.addWidget(QLabel("Mode:"))
        self.combo_fallback_mode = QComboBox()
        self.combo_fallback_mode.addItems(["distance", "watershed"])
        self.combo_fallback_mode.currentTextChanged.connect(self._on_fallback_mode_changed)
        comp_opts.addWidget(self.combo_fallback_mode, 1)
        comp_layout.addLayout(comp_opts)

        comp_mem_row = QHBoxLayout()
        comp_mem_row.setSpacing(6)
        self.lbl_fallback_mem = QLabel("Mem:")
        self.combo_fallback_mem = MultiSelectButton()
        self.combo_fallback_mem.addItems(self.markers)
        comp_mem_row.addWidget(self.lbl_fallback_mem)
        comp_mem_row.addWidget(self.combo_fallback_mem, 1)
        comp_layout.addLayout(comp_mem_row)

        self._on_auto_complete_toggled(self.chk_auto_complete_cyto.isChecked())
        self._on_fallback_mode_changed(self.combo_fallback_mode.currentText())

        self.chk_require_nuclear_match.toggled.connect(
            lambda _checked: self.groupParamsChanged.emit()
        )
        self.chk_auto_complete_cyto.toggled.connect(
            lambda _checked: self.groupParamsChanged.emit()
        )
        self.spin_fallback_dilate.valueChanged.connect(
            lambda _val: self.groupParamsChanged.emit()
        )
        self.combo_fallback_mode.currentTextChanged.connect(
            lambda _txt: self.groupParamsChanged.emit()
        )
        self.combo_fallback_mem.selectionChanged.connect(
            lambda: self.groupParamsChanged.emit()
        )

        self.main_layout.addWidget(self.completion_bar)
        self.main_layout.addStretch()

        self._add_step()

    def _on_auto_complete_toggled(self, checked: bool) -> None:
        enabled = bool(checked)
        self.spin_fallback_dilate.setEnabled(enabled)
        self.combo_fallback_mode.setEnabled(enabled)
        self.lbl_fallback_mem.setEnabled(enabled)
        self.combo_fallback_mem.setEnabled(enabled)

    def _on_fallback_mode_changed(self, mode: str) -> None:
        show_mem = str(mode) == "watershed"
        self.lbl_fallback_mem.setVisible(show_mem)
        self.combo_fallback_mem.setVisible(show_mem)

    def _add_step(self) -> StepWidget:
        step = StepWidget(self.available_methods, self.markers)
        step.removed.connect(self._remove_step)
        step.movedUp.connect(lambda sw: self.move_step(sw, -1))
        step.movedDown.connect(lambda sw: self.move_step(sw, 1))
        step.paramsChanged.connect(self.groupParamsChanged.emit)
        if len(self.step_widgets) == 0:
            step.combo_type.setCurrentText("Nuclear (Base)")
        else:
            step.combo_type.setCurrentText("Cytoplasm (Sequential)")
        if self._groups_provider is not None or self._active_provider is not None:
            step.set_channel_providers(self._groups_provider, self._active_provider)
        if self._scale_calibrated or self._scale_factor != 1.0:
            step.set_scale_calibration(self._scale_factor, self._scale_calibrated)

        self.step_widgets.append(step)
        self.steps_layout.addWidget(step)
        self._sync_step_order_buttons()
        return step

    def _sync_step_order_buttons(self) -> None:
        n = len(self.step_widgets)
        for idx, sw in enumerate(self.step_widgets):
            sw.btn_move_up.setEnabled(idx > 0)
            sw.btn_move_down.setEnabled(idx + 1 < n)

    def move_step(self, step_widget: StepWidget, delta: int) -> None:
        """Reorder *step_widget* by *delta* positions (-1 for Up, +1 for Down)."""
        if step_widget not in self.step_widgets:
            return
        idx = self.step_widgets.index(step_widget)
        new_idx = idx + int(delta)
        if new_idx < 0 or new_idx >= len(self.step_widgets):
            return
        self.step_widgets.pop(idx)
        self.step_widgets.insert(new_idx, step_widget)
        self.steps_layout.removeWidget(step_widget)
        self.steps_layout.insertWidget(new_idx, step_widget)
        self._sync_step_order_buttons()
        self.groupParamsChanged.emit()

    def set_channel_providers(self, groups_provider, active_provider) -> None:
        """Store and propagate channel providers to fallback selector and steps."""
        self._groups_provider = groups_provider
        self._active_provider = active_provider
        self.combo_fallback_mem.set_channel_groups_provider(groups_provider)
        self.combo_fallback_mem.set_active_items_provider(active_provider)
        for sw in self.step_widgets:
            sw.set_channel_providers(groups_provider, active_provider)

    def set_scale_calibration(self, scale_factor: float, calibrated: bool) -> None:
        """Update fallback dilation radius units and propagate to all steps."""
        safe_scale = (
            float(scale_factor) if (scale_factor and float(scale_factor) > 0.0) else 1.0
        )
        prev_eff = (
            self._scale_factor
            if (self._scale_calibrated and self._scale_factor > 0.0)
            else 1.0
        )
        new_cal = bool(calibrated)
        new_eff = safe_scale if new_cal else 1.0
        self._scale_factor = safe_scale
        self._scale_calibrated = new_cal

        self.lbl_fallback_dilate.setText(
            "Radius (µm):" if new_cal else "Radius (px):"
        )
        _rescale_unit_spinbox(
            self.spin_fallback_dilate,
            prev_eff,
            new_eff,
            new_cal,
            base_min_px=1.0,
            base_max_px=200.0,
            is_area=False,
        )
        for sw in self.step_widgets:
            sw.set_scale_calibration(safe_scale, new_cal)

    def _effective_scale(self) -> float:
        return (
            self._scale_factor
            if (self._scale_calibrated and self._scale_factor > 0.0)
            else 1.0
        )

    def _remove_step(self, step_widget: StepWidget) -> None:
        if step_widget in self.step_widgets:
            self.step_widgets.remove(step_widget)
        self.steps_layout.removeWidget(step_widget)
        step_widget.deleteLater()
        self._sync_step_order_buttons()
        self.groupParamsChanged.emit()

    def update_markers(self, markers: List[str]) -> None:
        self.markers = list(markers)
        checked_fb_mem = self.combo_fallback_mem.get_checked_items()
        self.combo_fallback_mem.blockSignals(True)
        self.combo_fallback_mem.clear()
        self.combo_fallback_mem.addItems(self.markers)
        self.combo_fallback_mem.set_checked_items(checked_fb_mem)
        self.combo_fallback_mem.blockSignals(False)
        for sw in self.step_widgets:
            sw.update_markers(self.markers)

    def update_available_methods(self, methods: List[str]) -> None:
        self.available_methods = list(methods)
        for sw in self.step_widgets:
            sw.update_available_methods(self.available_methods)

    def set_running_state(self, is_running: bool) -> None:
        self.btn_add.setEnabled(not is_running)
        self.completion_bar.setEnabled(not is_running)
        if not is_running:
            self._on_auto_complete_toggled(self.chk_auto_complete_cyto.isChecked())
        for sw in self.step_widgets:
            sw.setEnabled(not is_running)
        if not is_running:
            self._sync_step_order_buttons()

    def _get_fallback_membrane_indices(self) -> List[int]:
        checked = self.combo_fallback_mem.get_checked_items()
        return [self.markers.index(m) for m in checked if m in self.markers]

    def get_steps(self) -> List[SegmentationStep]:
        eff = self._effective_scale()
        require_nuclear_match = bool(self.chk_require_nuclear_match.isChecked())
        auto_complete = bool(self.chk_auto_complete_cyto.isChecked())
        fallback_radius = max(
            1, int(round(float(self.spin_fallback_dilate.value()) / eff))
        )
        fallback_mode = self.combo_fallback_mode.currentText()
        fallback_mem_channels = self._get_fallback_membrane_indices()
        steps: List[SegmentationStep] = []
        for sw in self.step_widgets:
            step = sw.get_step_config(self.markers)
            step.params["require_nuclear_match"] = require_nuclear_match
            step.params["auto_complete_cytoplasm"] = auto_complete
            step.params["fallback_dilation_radius"] = fallback_radius
            step.params["fallback_dilation_mode"] = fallback_mode
            step.params["fallback_membrane_channels"] = list(fallback_mem_channels)
            steps.append(step)
        return steps

    def get_sequence(self) -> SegmentationSequence:
        eff = self._effective_scale()
        steps = self.get_steps()
        require_nuclear_match = bool(self.chk_require_nuclear_match.isChecked())
        auto_complete = bool(self.chk_auto_complete_cyto.isChecked())
        fallback_radius = max(
            1, int(round(float(self.spin_fallback_dilate.value()) / eff))
        )
        fallback_mode = self.combo_fallback_mode.currentText()
        fallback_mem_channels = self._get_fallback_membrane_indices()
        try:
            return SegmentationSequence(
                steps=steps,
                auto_complete_cytoplasm=auto_complete,
                fallback_dilation_radius=fallback_radius,
                fallback_dilation_mode=fallback_mode,
                fallback_membrane_channels=fallback_mem_channels,
                require_nuclear_match=require_nuclear_match,
            )
        except TypeError:
            seq = SegmentationSequence(steps=steps)
            seq.auto_complete_cytoplasm = auto_complete
            seq.fallback_dilation_radius = fallback_radius
            seq.fallback_dilation_mode = fallback_mode
            seq.fallback_membrane_channels = fallback_mem_channels
            seq.require_nuclear_match = require_nuclear_match
            return seq

    def to_config_dict(self) -> Dict[str, Any]:
        """Serialize this pipeline group and all steps to a JSON-compatible dict."""
        eff = self._effective_scale()
        fallback_radius = max(
            1, int(round(float(self.spin_fallback_dilate.value()) / eff))
        )
        return {
            "name": self.txt_name.text().strip() or "Pipeline",
            "require_nuclear_match": bool(self.chk_require_nuclear_match.isChecked()),
            "auto_complete_cytoplasm": bool(self.chk_auto_complete_cyto.isChecked()),
            "fallback_dilation_radius": fallback_radius,
            "fallback_dilation_mode": self.combo_fallback_mode.currentText(),
            "fallback_membrane_names": list(self.combo_fallback_mem.get_checked_items()),
            "fallback_membrane_indices": self._get_fallback_membrane_indices(),
            "steps": [sw.to_config_dict(self.markers) for sw in self.step_widgets],
        }

    def apply_config_dict(self, cfg: Dict[str, Any]) -> None:
        """Restore this pipeline group and its steps from a config dict."""
        if not isinstance(cfg, dict):
            return
        eff = self._effective_scale()
        prev_blocked = self.blockSignals(True)
        try:
            if cfg.get("name") is not None:
                self.txt_name.setText(str(cfg["name"]))
            if "require_nuclear_match" in cfg and cfg["require_nuclear_match"] is not None:
                self.chk_require_nuclear_match.setChecked(bool(cfg["require_nuclear_match"]))
            if "auto_complete_cytoplasm" in cfg:
                self.chk_auto_complete_cyto.setChecked(bool(cfg["auto_complete_cytoplasm"]))
            if "fallback_dilation_radius" in cfg and cfg["fallback_dilation_radius"] is not None:
                px_val = max(1, int(round(float(cfg["fallback_dilation_radius"]))))
                self.spin_fallback_dilate.setValue(
                    px_val * eff if self._scale_calibrated else float(px_val)
                )
            if "fallback_dilation_mode" in cfg and cfg["fallback_dilation_mode"] is not None:
                _set_combo_value(self.combo_fallback_mode, str(cfg["fallback_dilation_mode"]))

            fb_names = cfg.get("fallback_membrane_names") or []
            fb_indices = cfg.get("fallback_membrane_indices") or []
            resolved_fb = _resolve_channel_names(fb_names, fb_indices, self.markers)
            self.combo_fallback_mem.set_checked_items(resolved_fb)

            if isinstance(cfg.get("steps"), list):
                for old_sw in self.step_widgets:
                    self.steps_layout.removeWidget(old_sw)
                    old_sw.deleteLater()
                self.step_widgets.clear()
                for step_cfg in cfg["steps"]:
                    if not isinstance(step_cfg, dict):
                        continue
                    step_type = step_cfg.get("step_type") or step_cfg.get("rule")
                    if step_type in _DILATION_RULES:
                        # Legacy explicit dilation step == the end-of-pipeline auto-dilate bar.
                        self._apply_legacy_dilation_step(step_cfg, eff)
                        continue
                    sw = self._add_step()
                    sw.apply_config_dict(step_cfg, self.markers)

            self._sync_step_order_buttons()
            self._on_auto_complete_toggled(self.chk_auto_complete_cyto.isChecked())
            self._on_fallback_mode_changed(self.combo_fallback_mode.currentText())
        finally:
            self.blockSignals(prev_blocked)

    def _apply_legacy_dilation_step(self, step_cfg: Dict[str, Any], eff: float) -> None:
        """Map an old 'Cytoplasm (Dilate Remaining)' step onto the auto-dilate bar."""
        params = step_cfg.get("params") if isinstance(step_cfg.get("params"), dict) else {}
        self.chk_auto_complete_cyto.setChecked(True)
        if params.get("dilation_radius") is not None:
            px_val = max(1, int(round(float(params["dilation_radius"]))))
            self.spin_fallback_dilate.setValue(
                px_val * eff if self._scale_calibrated else float(px_val)
            )
        if params.get("dilation_mode") is not None:
            _set_combo_value(self.combo_fallback_mode, str(params["dilation_mode"]).lower())
        mem = _resolve_channel_names(
            step_cfg.get("membrane_channel_names") or [],
            step_cfg.get("membrane_channel_indices") or params.get("membrane_channels") or [],
            self.markers,
        )
        if mem:
            self.combo_fallback_mem.set_checked_items(mem)


class PipelineBuilderWidget(QWidget):
    """Sequence builder widget for configuring segmentation method groups."""

    runSequence = Signal(dict)
    cancelSequence = Signal()
    previewRoiRequested = Signal(str, list)
    drawPreviewRoiRequested = Signal()
    clearPreviewRoiRequested = Signal()
    loadSavedMasksRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet(SHARED_DARK_THEME)

        self.available_methods = ["Cellpose", "StarDist", "InstanSeg", "CellSAM"]
        self.markers: List[str] = []
        self.groups = {}
        self._scale_factor: float = 1.0
        self._scale_calibrated: bool = False
        self._groups_provider = None
        self._active_provider = None
        self._is_target_locked: bool = False
        self._save_masks_user_overridden: bool = False
        self._syncing_save_masks_chk: bool = False

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 4, 0, 0)
        main_layout.setSpacing(8)

        # Header controls
        row_header = QHBoxLayout()
        row_header.setSpacing(4)
        title = QLabel("Methods / Pipelines")
        title.setStyleSheet(SECTION_TITLE_STYLE)
        row_header.addWidget(title)

        self.btn_save_preset = QPushButton("Save Preset")
        self.btn_save_preset.setMinimumHeight(26)
        self.btn_save_preset.setStyleSheet(BUTTON_SECONDARY)
        self.btn_save_preset.setToolTip("Save pipeline configurations to JSON preset")
        self.btn_save_preset.clicked.connect(self._on_save_preset)

        self.btn_load_preset = QPushButton("Load Preset")
        self.btn_load_preset.setMinimumHeight(26)
        self.btn_load_preset.setStyleSheet(BUTTON_SECONDARY)
        self.btn_load_preset.setToolTip("Load pipeline configurations from JSON preset")
        self.btn_load_preset.clicked.connect(self._on_load_preset)

        self.btn_add_group = QPushButton("+ New Pipeline")
        self.btn_add_group.setMinimumHeight(26)
        self.btn_add_group.setStyleSheet(BUTTON_SECONDARY)
        self.btn_add_group.clicked.connect(self._add_group)
        row_header.addStretch()
        row_header.addWidget(self.btn_save_preset)
        row_header.addWidget(self.btn_load_preset)
        row_header.addWidget(self.btn_add_group)
        main_layout.addLayout(row_header)

        self.tab_widget = QTabWidget()
        configure_tab_widget(self.tab_widget)
        self.tab_widget.setTabsClosable(True)
        self.tab_widget.tabCloseRequested.connect(self._close_tab)
        main_layout.addWidget(self.tab_widget)

        # Initial group
        self._add_group()

        # Live ROI Preview Controls
        roi_box, roi_lyt = create_section_card("Interactive ROI Preview")

        roi_btn_row = QHBoxLayout()
        roi_btn_row.setSpacing(8)
        self.btn_draw_roi = QPushButton("Draw ROI")
        self.btn_draw_roi.setMinimumHeight(28)
        self.btn_draw_roi.setStyleSheet(BUTTON_SECONDARY)
        self.btn_draw_roi.clicked.connect(
            lambda _checked=False: self.drawPreviewRoiRequested.emit()
        )

        self.btn_preview_roi = QPushButton("Preview Active on ROI")
        self.btn_preview_roi.setMinimumHeight(28)
        self.btn_preview_roi.setStyleSheet(BUTTON_STUDIO)
        self.btn_preview_roi.clicked.connect(self._emit_preview_roi)

        self.btn_clear_preview_roi = QPushButton("Clear Preview")
        self.btn_clear_preview_roi.setMinimumHeight(28)
        self.btn_clear_preview_roi.setStyleSheet(BUTTON_SECONDARY)
        self.btn_clear_preview_roi.setToolTip("Clear interactive ROI preview overlay and ROI box")
        self.btn_clear_preview_roi.clicked.connect(
            lambda _checked=False: self.clearPreviewRoiRequested.emit()
        )

        roi_btn_row.addWidget(self.btn_draw_roi)
        roi_btn_row.addWidget(self.btn_preview_roi, 1)
        roi_btn_row.addWidget(self.btn_clear_preview_roi)
        roi_lyt.addLayout(roi_btn_row)

        self.chk_auto_preview = QCheckBox("Auto-Preview on parameter change")
        self.chk_auto_preview.setChecked(False)
        roi_lyt.addWidget(self.chk_auto_preview)
        main_layout.addWidget(roi_box)

        # Debounce timer for Auto-Preview
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(400)
        self._preview_timer.timeout.connect(self._emit_preview_roi)

        # Sample Scope Selector
        self.sample_scope_bar = SampleScopeBar(
            default_mode=SCOPE_ACTIVE,
            label="Sample Scope:",
            compact=True,
        )
        self.sample_scope_bar.scopeChanged.connect(self._on_scope_changed)
        main_layout.addWidget(self.sample_scope_bar)

        # Disk-batch & saved-mask loading controls
        disk_row = QHBoxLayout()
        disk_row.setSpacing(6)
        self.chk_save_masks_to_disk = QCheckBox("Save masks to disk")
        self.chk_save_masks_to_disk.setToolTip(
            "Write each pipeline's nuclear + cytoplasm masks to disk (low-RAM batch).\n"
            "Default folder: iris_masks next to the images."
        )
        self.chk_save_masks_to_disk.setChecked(False)
        self.chk_save_masks_to_disk.toggled.connect(self._on_save_masks_toggled)

        self._mask_save_dir: Optional[Path] = None
        self.btn_mask_save_dir = QPushButton("Save Folder")
        self.btn_mask_save_dir.setMinimumHeight(26)
        self.btn_mask_save_dir.setStyleSheet(BUTTON_SECONDARY)
        self.btn_mask_save_dir.setToolTip(
            "Choose where masks are saved (default: iris_masks next to the images).\n"
            "Use a new folder per parameter set to keep earlier results."
        )
        self.btn_mask_save_dir.clicked.connect(self._choose_mask_save_dir)

        self.btn_load_saved_masks = QPushButton("Load Saved Masks")
        self.btn_load_saved_masks.setMinimumHeight(26)
        self.btn_load_saved_masks.setStyleSheet(BUTTON_SECONDARY)
        self.btn_load_saved_masks.clicked.connect(
            lambda: self.loadSavedMasksRequested.emit()
        )
        disk_row.addWidget(self.chk_save_masks_to_disk, 1)
        disk_row.addWidget(self.btn_mask_save_dir)
        disk_row.addWidget(self.btn_load_saved_masks)
        main_layout.addLayout(disk_row)

        # Execution Row
        exec_row = QHBoxLayout()
        exec_row.setSpacing(8)
        self.btn_run_active = QPushButton("Run Active Pipeline")
        self.btn_run_active.setMinimumHeight(30)
        self.btn_run_active.setStyleSheet(BUTTON_CTA)
        self.btn_run_active.clicked.connect(self._emit_run_active_signal)

        self.btn_run = QPushButton("Run All Pipelines")
        self.btn_run.setMinimumHeight(30)
        self.btn_run.setStyleSheet(BUTTON_PRIMARY)
        self.btn_run.clicked.connect(self._emit_run_signal)

        exec_row.addWidget(self.btn_run_active)
        exec_row.addWidget(self.btn_run)
        main_layout.addLayout(exec_row)

        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setMinimumHeight(28)
        self.btn_cancel.setStyleSheet(BUTTON_DANGER)
        self.btn_cancel.clicked.connect(lambda _checked=False: self.cancelSequence.emit())
        self.btn_cancel.hide()
        main_layout.addWidget(self.btn_cancel)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.hide()
        main_layout.addWidget(self.progress_bar)

        self.lbl_disagreement_status = QLabel("Disagreement QC: Ready")
        self.lbl_disagreement_status.setStyleSheet(SECTION_SUBTITLE_STYLE)
        main_layout.addWidget(self.lbl_disagreement_status)
        configure_dark_comboboxes(self)

    @property
    def lbl_consensus_status(self) -> QLabel:
        """Backward-compatible alias for lbl_disagreement_status."""
        return self.lbl_disagreement_status

    def _create_group_tab(self, name: str) -> PipelineGroupWidget:
        """Create a configured PipelineGroupWidget tab and attach its signals."""
        group_widget = PipelineGroupWidget(self.available_methods, self.markers)
        group_widget.txt_name.setText(name)
        group_widget.groupParamsChanged.connect(self._on_any_param_changed)
        if self._groups_provider is not None or self._active_provider is not None:
            group_widget.set_channel_providers(
                self._groups_provider, self._active_provider
            )
        if self._scale_calibrated or self._scale_factor != 1.0:
            group_widget.set_scale_calibration(
                self._scale_factor, self._scale_calibrated
            )

        def _on_name_changed(text: str) -> None:
            for i in range(self.tab_widget.count()):
                if self.tab_widget.widget(i) == group_widget:
                    self.tab_widget.setTabText(i, text)
                    break

        group_widget.txt_name.textChanged.connect(_on_name_changed)
        self.tab_widget.addTab(group_widget, name)
        return group_widget

    def set_channel_providers(self, groups_provider, active_provider) -> None:
        """Store and propagate channel providers across all pipeline tabs."""
        self._groups_provider = groups_provider
        self._active_provider = active_provider
        for i in range(self.tab_widget.count()):
            widget = self.tab_widget.widget(i)
            if widget is not None and hasattr(widget, "set_channel_providers"):
                widget.set_channel_providers(groups_provider, active_provider)

    def set_scale_calibration(self, scale_factor: float, calibrated: bool) -> None:
        """Store and propagate spatial calibration across all pipeline tabs."""
        self._scale_factor = (
            float(scale_factor) if (scale_factor and float(scale_factor) > 0.0) else 1.0
        )
        self._scale_calibrated = bool(calibrated)
        for i in range(self.tab_widget.count()):
            widget = self.tab_widget.widget(i)
            if widget is not None and hasattr(widget, "set_scale_calibration"):
                widget.set_scale_calibration(self._scale_factor, self._scale_calibrated)

    def _add_group(self) -> None:
        idx = self.tab_widget.count() + 1
        self._create_group_tab(f"Pipeline {idx}")

    def _on_save_masks_toggled(self, _checked: bool) -> None:
        if not self._syncing_save_masks_chk:
            self._save_masks_user_overridden = True

    def _on_scope_changed(self, mode: str, _samples: list) -> None:
        if self._save_masks_user_overridden:
            return
        should_check = mode in (SCOPE_SELECTED, SCOPE_ALL)
        self._syncing_save_masks_chk = True
        try:
            self.chk_save_masks_to_disk.setChecked(should_check)
        finally:
            self._syncing_save_masks_chk = False

    def should_save_masks_to_disk(self) -> bool:
        """Return whether completed masks should be saved to disk during runs."""
        return bool(self.chk_save_masks_to_disk.isChecked())

    def get_mask_save_dir(self) -> Optional[Path]:
        """Return the user-chosen mask save folder, or None for the default location."""
        return self._mask_save_dir

    def set_mask_save_dir(self, folder: Optional[Any]) -> None:
        """Set (or clear with None) the mask save folder and refresh the button label."""
        self._mask_save_dir = Path(folder) if folder else None
        if self._mask_save_dir is None:
            self.btn_mask_save_dir.setText("Save Folder")
            self.btn_mask_save_dir.setToolTip(
                "Choose where masks are saved (default: iris_masks next to the images).\n"
                "Use a new folder per parameter set to keep earlier results."
            )
            return
        name = self._mask_save_dir.name or str(self._mask_save_dir)
        self.btn_mask_save_dir.setText(name[:18])
        self.btn_mask_save_dir.setToolTip(f"Masks are saved to:\n{self._mask_save_dir}")

    def _choose_mask_save_dir(self) -> None:
        start = str(self._mask_save_dir) if self._mask_save_dir is not None else ""
        chosen = QFileDialog.getExistingDirectory(self, "Select Mask Save Folder", start)
        if not chosen:
            return
        self.set_mask_save_dir(chosen)
        self.chk_save_masks_to_disk.setChecked(True)

    def export_pipelines_config(self) -> List[Dict[str, Any]]:
        """Export all configured pipeline groups and steps as JSON-serializable dicts."""
        configs: List[Dict[str, Any]] = []
        for i in range(self.tab_widget.count()):
            widget = self.tab_widget.widget(i)
            if widget is None:
                continue
            cfg = widget.to_config_dict()
            tab_name = self.tab_widget.tabText(i).strip()
            if tab_name:
                cfg["name"] = tab_name
            configs.append(cfg)
        return configs

    def import_pipelines_config(self, configs: List[Dict[str, Any]]) -> None:
        """Replace current pipeline tabs from a list of pipeline config dicts."""
        if not configs:
            return
        valid_cfgs = [cfg for cfg in configs if isinstance(cfg, dict)]
        if not valid_cfgs:
            return
        while self.tab_widget.count() > 0:
            widget = self.tab_widget.widget(0)
            self.tab_widget.removeTab(0)
            if widget is not None:
                widget.deleteLater()

        for idx, cfg in enumerate(valid_cfgs):
            name = str(cfg.get("name") or f"Pipeline {idx + 1}")
            group_widget = self._create_group_tab(name)
            group_widget.apply_config_dict(cfg)
            final_name = group_widget.txt_name.text().strip() or name
            tab_idx = self.tab_widget.indexOf(group_widget)
            if tab_idx >= 0:
                self.tab_widget.setTabText(tab_idx, final_name)

    def export_ui_state(self) -> Dict[str, Any]:
        """Export non-pipeline UI controls for session persistence."""
        return {
            "save_masks_to_disk": self.should_save_masks_to_disk(),
            "save_masks_user_overridden": bool(self._save_masks_user_overridden),
            "mask_save_dir": str(self._mask_save_dir) if self._mask_save_dir else None,
            "auto_preview": bool(self.chk_auto_preview.isChecked()),
            "active_tab_index": int(self.tab_widget.currentIndex()),
            "sample_scope_mode": self.sample_scope_bar.get_scope_mode(),
            "selected_samples": list(self.sample_scope_bar.get_checked_samples()),
        }

    def apply_ui_state(self, cfg: Dict[str, Any]) -> None:
        """Restore non-pipeline UI controls safely from a partial session dict."""
        if not isinstance(cfg, dict):
            return
        if "mask_save_dir" in cfg:
            raw_dir = cfg.get("mask_save_dir")
            clean_dir = str(raw_dir).strip() if raw_dir else ""
            self.set_mask_save_dir(clean_dir if clean_dir else None)

        raw_selected = cfg.get("selected_samples")
        if isinstance(raw_selected, (list, tuple, set)):
            self.sample_scope_bar.set_checked_samples(
                [str(s) for s in raw_selected], emit=False
            )
        raw_mode = cfg.get("sample_scope_mode")
        if isinstance(raw_mode, str) and raw_mode.strip():
            self.sample_scope_bar.set_scope_mode(raw_mode.strip(), emit=False)

        if "save_masks_to_disk" in cfg and cfg["save_masks_to_disk"] is not None:
            self._syncing_save_masks_chk = True
            try:
                self.chk_save_masks_to_disk.setChecked(bool(cfg["save_masks_to_disk"]))
            finally:
                self._syncing_save_masks_chk = False
        if (
            "save_masks_user_overridden" in cfg
            and cfg["save_masks_user_overridden"] is not None
        ):
            self._save_masks_user_overridden = bool(cfg["save_masks_user_overridden"])

        if "auto_preview" in cfg and cfg["auto_preview"] is not None:
            self.chk_auto_preview.blockSignals(True)
            try:
                self.chk_auto_preview.setChecked(bool(cfg["auto_preview"]))
            finally:
                self.chk_auto_preview.blockSignals(False)

        if "active_tab_index" in cfg and cfg["active_tab_index"] is not None:
            try:
                idx = int(cfg["active_tab_index"])
            except (TypeError, ValueError):
                idx = -1
            if 0 <= idx < self.tab_widget.count():
                self.tab_widget.setCurrentIndex(idx)

    def _on_save_preset(self) -> None:
        filepath, _ = QFileDialog.getSaveFileName(
            self,
            "Save Pipeline Preset",
            "iris_pipelines_preset.json",
            "JSON (*.json)",
        )
        if not filepath:
            return
        try:
            target = Path(filepath)
            target.parent.mkdir(parents=True, exist_ok=True)
            with open(target, "w", encoding="utf-8") as fh:
                json.dump(self.export_pipelines_config(), fh, indent=2)
        except Exception as exc:
            QMessageBox.warning(
                self,
                "Save Preset Failed",
                f"Could not save pipeline preset:\n{exc}",
            )

    def _on_load_preset(self) -> None:
        filepath, _ = QFileDialog.getOpenFileName(
            self,
            "Load Pipeline Preset",
            "",
            "JSON (*.json)",
        )
        if not filepath:
            return
        try:
            with open(filepath, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
            if isinstance(payload, dict):
                configs = payload.get("pipeline_configs") or payload.get("pipelines")
            else:
                configs = payload
            if not isinstance(configs, list):
                raise ValueError("Preset JSON must be a list of pipeline configs.")
            self.import_pipelines_config(configs)
        except Exception as exc:
            QMessageBox.warning(
                self,
                "Load Preset Failed",
                f"Could not load pipeline preset:\n{exc}",
            )

    def _on_any_param_changed(self) -> None:
        if self.chk_auto_preview.isChecked():
            self._preview_timer.start()

    def _close_tab(self, index: int) -> None:
        if self.tab_widget.count() > 1:
            widget = self.tab_widget.widget(index)
            self.tab_widget.removeTab(index)
            if widget is not None:
                widget.deleteLater()

    def update_channel_dropdowns(self, markers: list) -> None:
        self.markers = list(markers)
        for i in range(self.tab_widget.count()):
            self.tab_widget.widget(i).update_markers(self.markers)

    def update_available_methods(self, methods: list) -> None:
        self.available_methods = list(methods)
        for i in range(self.tab_widget.count()):
            widget = self.tab_widget.widget(i)
            if widget is not None and hasattr(widget, "update_available_methods"):
                widget.update_available_methods(self.available_methods)

    def _resolved_unique_tab_names(self) -> List[str]:
        """Return one non-empty, collision-free pipeline group name per tab."""
        used: set[str] = set()
        names: List[str] = []
        for i in range(self.tab_widget.count()):
            base = self.tab_widget.tabText(i).strip() or f"Pipeline {i + 1}"
            candidate = base
            suffix = 2
            while candidate in used:
                candidate = f"{base} ({suffix})"
                suffix += 1
            used.add(candidate)
            names.append(candidate)
        return names

    def update_step_status(self, group_name: str, step_idx: int, status: str) -> None:
        unique_names = self._resolved_unique_tab_names()
        for i in range(self.tab_widget.count()):
            if unique_names[i] == group_name or self.tab_widget.tabText(i) == group_name:
                group_widget = self.tab_widget.widget(i)
                if 0 <= step_idx < len(group_widget.step_widgets):
                    group_widget.step_widgets[step_idx].set_status(status)
                    break

    def set_progress(self, current: int, total: int, text: Optional[str] = None) -> None:
        """Show determinate (total > 0) or indeterminate (total <= 0) progress bar."""
        if total <= 0:
            self.progress_bar.setRange(0, 0)
            self.progress_bar.setFormat(text or "Running...")
        else:
            self.progress_bar.setRange(0, total)
            self.progress_bar.setValue(max(0, min(current, total)))
            if text:
                self.progress_bar.setFormat(text)
            else:
                pct = int(round(100 * max(0, min(current, total)) / total))
                self.progress_bar.setFormat(f"%v / %m ({pct}%)")
        self.progress_bar.show()

    def stop_progress(self) -> None:
        """Reset and hide the execution progress bar."""
        self.progress_bar.hide()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)

    def set_samples(
        self,
        all_samples: Sequence[str],
        active_samples: Optional[Sequence[str]] = None,
    ) -> None:
        """Synchronize available and active samples on the Target Scope selector."""
        self.sample_scope_bar.set_samples(all_samples, active_samples)

    def get_target_samples(
        self,
        all_samples: Optional[Sequence[str]] = None,
        active_samples: Optional[Sequence[str]] = None,
    ) -> List[str]:
        """Sync optional sample lists and resolve target sample names for the current scope."""
        if all_samples is not None:
            self.sample_scope_bar.set_samples(all_samples, active_samples)
        elif active_samples is not None:
            self.sample_scope_bar.set_active_samples(active_samples)
        return self.sample_scope_bar.resolve_samples()

    def set_running_state(self, is_running: bool) -> None:
        self.btn_run.setVisible(not is_running)
        self.btn_run_active.setVisible(not is_running)
        self.btn_cancel.setVisible(is_running)
        self.btn_add_group.setEnabled(not is_running)
        self.btn_save_preset.setEnabled(not is_running)
        self.btn_load_preset.setEnabled(not is_running)
        self.btn_load_saved_masks.setEnabled(not is_running)
        self.chk_save_masks_to_disk.setEnabled(not is_running)
        self.btn_mask_save_dir.setEnabled(not is_running)
        self.btn_draw_roi.setEnabled(not is_running)
        self.btn_preview_roi.setEnabled(not is_running)
        self.btn_clear_preview_roi.setEnabled(not is_running)
        self.sample_scope_bar.setEnabled(not is_running)
        if is_running:
            self.progress_bar.setRange(0, 0)
            self.progress_bar.setFormat("Running...")
            self.progress_bar.show()
        else:
            self.stop_progress()
        for i in range(self.tab_widget.count()):
            self.tab_widget.widget(i).set_running_state(is_running)

    def get_all_groups(self) -> Dict[str, List[SegmentationStep]]:
        groups: Dict[str, List[SegmentationStep]] = {}
        unique_names = self._resolved_unique_tab_names()
        for i in range(self.tab_widget.count()):
            widget = self.tab_widget.widget(i)
            if widget is None:
                continue
            steps = widget.get_steps()
            if steps:
                groups[unique_names[i]] = steps
        return groups

    def get_all_sequences(self) -> Dict[str, SegmentationSequence]:
        sequences: Dict[str, SegmentationSequence] = {}
        unique_names = self._resolved_unique_tab_names()
        for i in range(self.tab_widget.count()):
            widget = self.tab_widget.widget(i)
            if widget is None:
                continue
            seq = widget.get_sequence()
            if seq.steps:
                sequences[unique_names[i]] = seq
        return sequences

    def get_active_sequence(self) -> Optional[SegmentationSequence]:
        idx = self.tab_widget.currentIndex()
        if idx < 0:
            return None
        group_widget = self.tab_widget.widget(idx)
        if group_widget is None:
            return None
        return group_widget.get_sequence()

    def _emit_preview_roi(self) -> None:
        idx = self.tab_widget.currentIndex()
        if idx < 0:
            return
        unique_names = self._resolved_unique_tab_names()
        name = unique_names[idx] if idx < len(unique_names) else self.tab_widget.tabText(idx)
        group_widget = self.tab_widget.widget(idx)
        if group_widget is None:
            return
        steps = group_widget.get_steps()
        if steps:
            self.previewRoiRequested.emit(name, steps)

    def _emit_run_active_signal(self) -> None:
        idx = self.tab_widget.currentIndex()
        if idx < 0:
            return
        unique_names = self._resolved_unique_tab_names()
        name = unique_names[idx] if idx < len(unique_names) else self.tab_widget.tabText(idx)
        group_widget = self.tab_widget.widget(idx)
        if group_widget is None:
            return
        steps = group_widget.get_steps()
        if steps:
            self.runSequence.emit({name: steps})

    def _emit_run_signal(self) -> None:
        groups = self.get_all_groups()
        if groups:
            self.runSequence.emit(groups)
