"""Multi-sample TMA and immunofluorescence comparison dock widget.

Signals:
    addSamplesTriggered(list[str]): Emitted when "Add Selected Samples to Canvas"
        is clicked.
    clearCanvasTriggered(): Emitted when "Clear Canvas" is clicked.
"""
from __future__ import annotations

import math
from typing import List, Optional

from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from iris_common.widgets.theme import configure_dark_combobox
from iris_viewer.widgets.styles import (
    BUTTON_DANGER,
    BUTTON_STUDIO,
    SECTION_SUBTITLE_STYLE,
    SHARED_DARK_THEME,
    create_section_card,
)


class MultiSampleComparisonWidget(QWidget):
    """Dock widget for multi-sample TMA and immunofluorescence comparison.

    Provides a scrollable sample checklist populated by ``update_sample_list``,
    Select All toggle, canvas add/clear controls, and grid gap configuration.
    """

    addSamplesTriggered  = Signal(list)
    clearCanvasTriggered = Signal()
    coordinateUnitsChanged = Signal(str)
    gridSpacingChanged = Signal(int)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._scale_factor: float = 1.0
        self._scale_calibrated: bool = False
        self._pending_editing_dedup_px: Optional[int] = None
        self.setStyleSheet(SHARED_DARK_THEME)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.scroll.viewport().setAutoFillBackground(False)

        self.content = QWidget()
        self.content.setAutoFillBackground(False)
        self._main_layout = QVBoxLayout(self.content)
        self._main_layout.setContentsMargins(10, 10, 10, 10)
        self._main_layout.setSpacing(12)

        self.scroll.setWidget(self.content)
        outer.addWidget(self.scroll)

        self._build_comparison_group()
        self._build_layout_group()
        self._main_layout.addStretch()

    # Groups

    def _build_comparison_group(self) -> None:
        box, layout = create_section_card(
            "Sample Selection & Canvas Layout",
            "Select specific cores or samples to arrange on the canvas.",
        )

        self.chk_select_all = QCheckBox("Select All")
        self.chk_select_all.toggled.connect(self._on_select_all_toggled)
        layout.addWidget(self.chk_select_all)

        self.list_samples = QListWidget()
        self.list_samples.setMinimumHeight(240)
        self.list_samples.itemChanged.connect(self._on_item_changed)
        layout.addWidget(self.list_samples)

        self.btn_add = QPushButton("Add Selected Samples to Canvas")
        self.btn_add.setMinimumHeight(28)
        self.btn_add.setStyleSheet(BUTTON_STUDIO)
        self.btn_add.clicked.connect(self._on_add_clicked)
        layout.addWidget(self.btn_add)

        self.btn_clear = QPushButton("Clear Canvas")
        self.btn_clear.setMinimumHeight(28)
        self.btn_clear.setStyleSheet(BUTTON_DANGER)
        self.btn_clear.clicked.connect(
            lambda _checked=False: self.clearCanvasTriggered.emit()
        )
        layout.addWidget(self.btn_clear)

        self._main_layout.addWidget(box)

    def _build_layout_group(self) -> None:
        box, layout = create_section_card("Canvas Layout & Spacing")

        row_gap = QHBoxLayout()
        row_gap.setSpacing(8)
        self.lbl_grid_gap = QLabel("Grid gap (px):")
        row_gap.addWidget(self.lbl_grid_gap)
        self.spin_gap = QDoubleSpinBox()
        self.spin_gap.setDecimals(0)
        self.spin_gap.setRange(0.0, 50000.0)
        self.spin_gap.setSingleStep(1.0)
        self.spin_gap.setKeyboardTracking(False)
        self.spin_gap.setValue(10.0)
        self.spin_gap.setToolTip(
            "Spacing in image pixels between samples on the canvas.\n"
            "TMA grids are laid out using the _rxcx_ pattern in sample names."
        )
        self.spin_gap.valueChanged.connect(self._on_spin_gap_value_changed)
        self.spin_gap.editingFinished.connect(self._on_spin_gap_editing_finished)
        row_gap.addWidget(self.spin_gap)
        layout.addLayout(row_gap)

        self._coord_units_row_widget = QWidget(self)
        row_units = QHBoxLayout(self._coord_units_row_widget)
        row_units.setContentsMargins(0, 0, 0, 0)
        row_units.setSpacing(8)
        self.lbl_coord_units = QLabel("Table X/Y Units:")
        row_units.addWidget(self.lbl_coord_units)
        self.combo_coord_units = QComboBox()
        self.combo_coord_unit = self.combo_coord_units
        configure_dark_combobox(self.combo_coord_units)
        self.combo_coord_units.addItem("Auto (px / µm)", "auto")
        self.combo_coord_units.addItem("Pixels (px)", "px")
        self.combo_coord_units.addItem("Micrometers (µm)", "um")
        self.combo_coord_units.setToolTip(
            "Coordinate units expected when overlaying annotations onto TMA samples."
        )
        self.combo_coord_units.currentIndexChanged.connect(
            lambda _idx: self.coordinateUnitsChanged.emit(
                str(self.combo_coord_units.currentData() or "auto")
            )
        )
        row_units.addWidget(self.combo_coord_units, 1)
        self._coord_units_row_widget.hide()

        info = QLabel(
            "TMA cores named with _r{row}c{col}_ (e.g. Core_r2c3_image.tiff)\n"
            "are arranged automatically in a proportional matrix."
        )
        info.setWordWrap(True)
        info.setStyleSheet(SECTION_SUBTITLE_STYLE)
        layout.addWidget(info)

        self._main_layout.addWidget(box)

    def _on_spin_gap_value_changed(self, _val: float) -> None:
        gap_px = self.get_grid_gap()
        self._pending_editing_dedup_px = gap_px
        self.gridSpacingChanged.emit(gap_px)

    def _on_spin_gap_editing_finished(self) -> None:
        gap_px = self.get_grid_gap()
        if self._pending_editing_dedup_px == gap_px:
            self._pending_editing_dedup_px = None
            return
        self._pending_editing_dedup_px = None
        self.gridSpacingChanged.emit(gap_px)

    def _on_select_all_toggled(self, checked: bool) -> None:
        self.list_samples.blockSignals(True)
        for i in range(self.list_samples.count()):
            self.list_samples.item(i).setCheckState(
                Qt.Checked if checked else Qt.Unchecked
            )
        self.list_samples.blockSignals(False)

    def _on_item_changed(self, item: QListWidgetItem) -> None:
        any_unchecked = any(
            self.list_samples.item(i).checkState() == Qt.Unchecked
            for i in range(self.list_samples.count())
        )
        self.chk_select_all.blockSignals(True)
        self.chk_select_all.setChecked(
            not any_unchecked if self.list_samples.count() > 0 else False
        )
        self.chk_select_all.blockSignals(False)

    def _on_add_clicked(self) -> None:
        selected = [
            self.list_samples.item(i).text()
            for i in range(self.list_samples.count())
            if self.list_samples.item(i).checkState() == Qt.Checked
        ]
        if not selected:
            QMessageBox.information(
                self, "Nothing Selected",
                "Check at least one sample before adding to canvas."
            )
            return
        self.btn_add.setEnabled(False)
        self.btn_add.setText("Loading...")
        self.addSamplesTriggered.emit(selected)

    # Public API

    def update_sample_list(self, samples: List[str]) -> None:
        """Rebuild the checklist from a list of sample names."""
        self.list_samples.blockSignals(True)
        self.list_samples.clear()
        for s in samples:
            item = QListWidgetItem(s)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Unchecked)
            self.list_samples.addItem(item)
        self.list_samples.blockSignals(False)
        self.chk_select_all.blockSignals(True)
        self.chk_select_all.setChecked(False)
        self.chk_select_all.blockSignals(False)

    def set_loading_done(self) -> None:
        """Restore button state after samples finish loading."""
        self.btn_add.setEnabled(True)
        self.btn_add.setText("Add Selected Samples to Canvas")

    def set_scale_calibration(self, scale_factor: float, calibrated: bool) -> None:
        """Switch grid gap units between px and µm while preserving pixel spacing."""
        try:
            sf = float(scale_factor)
        except (TypeError, ValueError):
            sf = 1.0
        if not math.isfinite(sf) or sf <= 0.0:
            sf = 1.0
        new_cal = bool(calibrated)
        prev_eff = (
            self._scale_factor
            if (self._scale_calibrated and self._scale_factor > 0.0)
            else 1.0
        )
        new_eff = sf if new_cal else 1.0
        ratio = (new_eff / prev_eff) if prev_eff > 0.0 else 1.0

        self._scale_factor = sf
        self._scale_calibrated = new_cal
        self.lbl_grid_gap.setText("Grid gap (µm):" if new_cal else "Grid gap (px):")
        self.spin_gap.setToolTip(
            "Spacing in micrometers (µm) between samples on the canvas.\n"
            "TMA grids are laid out using the _rxcx_ pattern in sample names."
            if new_cal
            else "Spacing in image pixels between samples on the canvas.\n"
            "TMA grids are laid out using the _rxcx_ pattern in sample names."
        )

        cur_val = float(self.spin_gap.value())
        new_val = (cur_val * ratio) if abs(ratio - 1.0) > 1e-12 else cur_val
        if not new_cal:
            new_val = float(round(new_val))
        max_val = max(50000.0, round(50000.0 * new_eff, 1)) if new_cal else 50000.0

        self.spin_gap.blockSignals(True)
        try:
            self.spin_gap.setRange(0.0, max_val)
            self.spin_gap.setDecimals(1 if new_cal else 0)
            self.spin_gap.setSingleStep(0.5 if new_cal else 1.0)
            self.spin_gap.setValue(max(0.0, min(max_val, new_val)))
        finally:
            self.spin_gap.blockSignals(False)

    def get_grid_gap(self) -> int:
        """Return the configured canvas grid gap in exact integer pixels."""
        eff = (
            self._scale_factor
            if (self._scale_calibrated and self._scale_factor > 0.0)
            else 1.0
        )
        return max(0, int(round(float(self.spin_gap.value()) / eff)))

    def get_gap(self) -> int:
        """Return the configured canvas grid gap in exact integer pixels."""
        return self.get_grid_gap()

    def selected_samples(self) -> List[str]:
        return [
            self.list_samples.item(i).text()
            for i in range(self.list_samples.count())
            if self.list_samples.item(i).checkState() == Qt.Checked
        ]

    def get_coordinate_units(self) -> str:
        """Return configured coordinate unit selector ('auto', 'px', or 'um')."""
        return str(self.combo_coord_units.currentData() or "auto")

    def set_coordinate_units(
        self, units: Optional[str], *, emit: bool = False
    ) -> str:
        """Synchronize the coordinate unit dropdown to 'auto', 'px', or 'um'."""
        from iris_viewer.core.state import normalize_coordinate_units

        norm = normalize_coordinate_units(units)
        idx = self.combo_coord_units.findData(norm)
        if idx < 0:
            idx = 0
            norm = "auto"
        self.combo_coord_units.blockSignals(True)
        try:
            self.combo_coord_units.setCurrentIndex(idx)
        finally:
            self.combo_coord_units.blockSignals(False)
        if emit:
            self.coordinateUnitsChanged.emit(norm)
        return norm


MultiSampleWidget = MultiSampleComparisonWidget
