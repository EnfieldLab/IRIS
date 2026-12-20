"""
IRIS-Viewer Feature Extraction Panel Widget
Controls for selecting mask source, sample scope, cellular compartments,
morphological and intensity features to compute, previewing extracted data,
and exporting results.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd
from qtpy.QtCore import Signal
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from iris_common.widgets.sample_scope import SCOPE_ACTIVE, SampleScopeBar
from iris_common.widgets.theme import configure_dark_comboboxes
from iris_viewer.engine.feature_extraction import INTENSITY_FEATURES, MORPHOLOGY_FEATURES
from iris_viewer.widgets.styles import (
    BUTTON_CTA,
    BUTTON_DANGER,
    BUTTON_PRIMARY,
    BUTTON_SECONDARY,
    COLOR_INFO,
    COLOR_WARNING,
    CONFIDENCE_HIGH_COLOR,
    SECTION_SUBTITLE_STYLE,
    SHARED_DARK_THEME,
    create_section_card,
)

COMPARTMENT_OPTIONS: Dict[str, str] = {
    "whole_cell": "Whole-Cell",
    "nuclear": "Nuclear",
    "cytoplasm": "Cytoplasmic Ring",
    "membrane": "Membrane Ring",
    "nc_ratio": "N:C Ratio",
}

_NO_CYTO_TOOLTIP: str = "Requires a segmented cytoplasm/whole-cell mask"
_RING_WIDTH_TOOLTIP: str = (
    "Thickness of the inner plasma-membrane sampling band measured inward from "
    "the cell boundary (excluding nuclear pixels)."
)

_COMPARTMENT_TOOLTIPS: Dict[str, str] = {
    "whole_cell": (
        "Measure marker intensities across the entire segmented cell mask "
        "(<Marker>_<stat>, stored in AnnData X)."
    ),
    "nuclear": (
        "Measure marker intensities strictly inside the nuclear mask "
        "(<Marker>_nuc_<stat>, stored in AnnData layers['nuclear'])."
    ),
    "cytoplasm": (
        "Measure marker intensities in the non-nuclear cytoplasmic ring "
        "(whole-cell minus nucleus, <Marker>_cyto_<stat>)."
    ),
    "membrane": (
        "Measure marker intensities within an inner boundary band of the cell "
        "membrane outside the nucleus (<Marker>_mem_<stat>)."
    ),
    "nc_ratio": (
        "Compute regularized nuclear-to-cytoplasmic mean ratio (<Marker>_nc_ratio) "
        "and integrated nuclear signal fraction (<Marker>_nuclear_fraction)."
    ),
}

_MORPHOLOGY_TOOLTIPS: Dict[str, str] = {
    "area": (
        "Total 2D cross-sectional area of the segmented cell mask "
        "(px² or µm² when calibrated)."
    ),
    "perimeter": (
        "Boundary contour length around the segmented cell mask "
        "(px or µm when calibrated)."
    ),
    "eccentricity": (
        "Inertia-ellipse eccentricity from 0 (circle) to 1 (line segment), "
        "computed from second central moments."
    ),
    "solidity": (
        "Ratio of cell area to its convex hull area (0 to 1); lower values "
        "indicate concave or irregular borders."
    ),
    "major_axis_length": (
        "Full length of the major axis of the inertia-equivalent ellipse "
        "(px or µm when calibrated)."
    ),
    "minor_axis_length": (
        "Full length of the minor axis of the inertia-equivalent ellipse "
        "(px or µm when calibrated)."
    ),
    "equivalent_diameter_area": (
        "Diameter of a circle with the same area as the segmented cell, "
        "2 * sqrt(Area / pi)."
    ),
    "circularity": (
        "Isoperimetric roundness 4 * pi * Area / Perimeter² clamped to [0, 1], "
        "where 1.0 represents a circle."
    ),
    "elongation": (
        "Aspect ratio Major Axis / Minor Axis (>= 1.0); 1.0 indicates an "
        "isotropic cell and larger values indicate elongated morphology."
    ),
}

_MORPHOLOGY_UNIT_LABELS: Dict[str, Tuple[str, str]] = {
    "area": ("Area (px²)", "Area (µm²)"),
    "perimeter": ("Perimeter (px)", "Perimeter (µm)"),
    "major_axis_length": ("Major Axis Length (px)", "Major Axis Length (µm)"),
    "minor_axis_length": ("Minor Axis Length (px)", "Minor Axis Length (µm)"),
    "equivalent_diameter_area": ("Equivalent Diameter (px)", "Equivalent Diameter (µm)"),
}


class FeaturePanelWidget(QWidget):
    """Dock widget for cell feature extraction configuration and data preview."""

    # Signals
    extractTriggered = Signal(list, list)   # selected_morphology, selected_intensity
    cancelTriggered = Signal()
    exportTriggered = Signal()
    dataExtracted = Signal(object)          # df
    maskSourceChanged = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._cancel_requested: bool = False
        self._completed_current_run: bool = False
        self.setStyleSheet(SHARED_DARK_THEME)
        self.cached_df = None
        self._scale_factor: float = 1.0
        self._scale_calibrated: bool = False
        self._has_cytoplasm_mask: bool = True
        self._ring_width_um: float = 1.5
        self._ring_width_px: int = 3

        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QFrame.NoFrame)

        self.content_widget = QWidget()
        self.main_layout = QVBoxLayout()
        self.main_layout.setContentsMargins(0, 4, 0, 0)
        self.main_layout.setSpacing(10)
        self.content_widget.setLayout(self.main_layout)

        self.scroll_area.setWidget(self.content_widget)

        outer_layout = QVBoxLayout()
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.addWidget(self.scroll_area)
        self.setLayout(outer_layout)

        self._build_mask_and_compartments_group()
        self._build_morphology_group()
        self._build_intensity_group()
        self._build_run_controls()
        self.main_layout.addStretch()

    def _build_mask_and_compartments_group(self) -> None:
        group, gl = create_section_card("Mask Source & Compartments")

        row_mask = QHBoxLayout()
        row_mask.setSpacing(8)
        row_mask.addWidget(QLabel("Mask Source:"))
        self.combo_active_mask = QComboBox()
        self.combo_active_mask.currentTextChanged.connect(
            lambda txt: self.maskSourceChanged.emit(txt) if txt else None
        )
        row_mask.addWidget(self.combo_active_mask, stretch=1)
        gl.addLayout(row_mask)

        self.sample_scope_bar = SampleScopeBar(
            default_mode=SCOPE_ACTIVE,
            label="Sample Scope:",
            compact=True,
        )
        gl.addWidget(self.sample_scope_bar)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        btn_all = QPushButton("All")
        btn_all.setFixedWidth(56)
        btn_all.setStyleSheet(BUTTON_SECONDARY)
        btn_all.clicked.connect(lambda: self._toggle_compartment_checks(True))
        btn_none = QPushButton("None")
        btn_none.setFixedWidth(56)
        btn_none.setStyleSheet(BUTTON_SECONDARY)
        btn_none.clicked.connect(lambda: self._toggle_compartment_checks(False))
        btn_row.addWidget(btn_all)
        btn_row.addWidget(btn_none)
        btn_row.addStretch()
        gl.addLayout(btn_row)

        self.compartment_checkboxes: Dict[str, QCheckBox] = {}
        self.lbl_ring_width = QLabel("Ring Width:")
        self.lbl_ring_width.setToolTip(_RING_WIDTH_TOOLTIP)
        self.spin_ring_width = QDoubleSpinBox()
        self.spin_ring_width.setDecimals(1)
        self.spin_ring_width.setRange(1.0, 50.0)
        self.spin_ring_width.setSingleStep(1.0)
        self.spin_ring_width.setSuffix(" px")
        self.spin_ring_width.setValue(float(self._ring_width_px))
        self.spin_ring_width.setFixedWidth(82)
        self.spin_ring_width.setToolTip(_RING_WIDTH_TOOLTIP)
        self.spin_ring_width.valueChanged.connect(self._on_ring_width_changed)

        for key, display_name in COMPARTMENT_OPTIONS.items():
            chk = QCheckBox(display_name)
            chk.setChecked(key == "whole_cell")
            chk.setProperty("compartment_key", key)
            chk.setToolTip(_COMPARTMENT_TOOLTIPS.get(key, ""))
            self.compartment_checkboxes[key] = chk
            if key == "membrane":
                mem_row = QHBoxLayout()
                mem_row.setContentsMargins(0, 0, 0, 0)
                mem_row.setSpacing(6)
                mem_row.addWidget(chk)
                mem_row.addStretch()
                mem_row.addWidget(self.lbl_ring_width)
                mem_row.addWidget(self.spin_ring_width)
                gl.addLayout(mem_row)
            else:
                gl.addWidget(chk)

        self.main_layout.addWidget(group)

    # Morphology Features
    def _build_morphology_group(self) -> None:
        group, gl = create_section_card("Morphological Features")

        self.lbl_scale_units = QLabel("Spatial Units: px / px² (uncalibrated)")
        self.lbl_scale_units.setStyleSheet(SECTION_SUBTITLE_STYLE)
        gl.addWidget(self.lbl_scale_units)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        btn_sel_all = QPushButton("All")
        btn_sel_all.setFixedWidth(56)
        btn_sel_all.setStyleSheet(BUTTON_SECONDARY)
        btn_sel_all.clicked.connect(lambda: self._toggle_morph_checks(True))
        btn_sel_none = QPushButton("None")
        btn_sel_none.setFixedWidth(56)
        btn_sel_none.setStyleSheet(BUTTON_SECONDARY)
        btn_sel_none.clicked.connect(lambda: self._toggle_morph_checks(False))
        btn_row.addWidget(btn_sel_all)
        btn_row.addWidget(btn_sel_none)
        btn_row.addStretch()
        gl.addLayout(btn_row)

        self.morph_checkboxes = {}
        for key, display_name in MORPHOLOGY_FEATURES.items():
            if key in _MORPHOLOGY_UNIT_LABELS:
                uncal_lbl, cal_lbl = _MORPHOLOGY_UNIT_LABELS[key]
                label = cal_lbl if self._scale_calibrated else uncal_lbl
            else:
                label = display_name
            chk = QCheckBox(label)
            chk.setChecked(True)
            chk.setProperty("feature_key", key)
            chk.setToolTip(_MORPHOLOGY_TOOLTIPS.get(key, ""))
            self.morph_checkboxes[key] = chk
            gl.addWidget(chk)

        self.main_layout.addWidget(group)

    # Intensity Features
    def _build_intensity_group(self) -> None:
        group, gl = create_section_card(
            "Marker Intensity Features",
            "Select which intensity statistics to compute per channel. "
            "Each selected stat generates one column per marker.",
        )

        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        btn_sel_all = QPushButton("All")
        btn_sel_all.setFixedWidth(56)
        btn_sel_all.setStyleSheet(BUTTON_SECONDARY)
        btn_sel_all.clicked.connect(lambda: self._toggle_intensity_checks(True))
        btn_sel_none = QPushButton("None")
        btn_sel_none.setFixedWidth(56)
        btn_sel_none.setStyleSheet(BUTTON_SECONDARY)
        btn_sel_none.clicked.connect(lambda: self._toggle_intensity_checks(False))
        btn_row.addWidget(btn_sel_all)
        btn_row.addWidget(btn_sel_none)
        btn_row.addStretch()
        gl.addLayout(btn_row)

        self.intensity_checkboxes = {}
        intensity_display = {
            "mean": "Mean Intensity",
            "median": "Median Intensity",
            "std": "Std Intensity",
            "min": "Min Intensity",
            "max": "Max Intensity",
            "sum": "Sum Intensity",
        }
        for key in INTENSITY_FEATURES:
            display = intensity_display.get(key, key.title())
            chk = QCheckBox(display)
            chk.setChecked(True)
            self.intensity_checkboxes[key] = chk
            gl.addWidget(chk)

        self.main_layout.addWidget(group)

    # Run Controls
    def _build_run_controls(self) -> None:
        row = QHBoxLayout()
        row.setSpacing(8)

        self.btn_extract = QPushButton("Extract Features")
        self.btn_extract.setMinimumHeight(30)
        self.btn_extract.setStyleSheet(BUTTON_CTA)
        self.btn_extract.clicked.connect(self._emit_extract_signal)
        row.addWidget(self.btn_extract)

        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setMinimumHeight(30)
        self.btn_cancel.setStyleSheet(BUTTON_DANGER)
        self.btn_cancel.clicked.connect(self._on_cancel_clicked)
        self.btn_cancel.hide()
        row.addWidget(self.btn_cancel)

        self.btn_export = QPushButton("Export CSV")
        self.btn_export.setMinimumHeight(30)
        self.btn_export.setStyleSheet(BUTTON_PRIMARY)
        self.btn_export.clicked.connect(lambda _checked=False: self.exportTriggered.emit())
        self.btn_export.setEnabled(False)
        row.addWidget(self.btn_export)

        self.main_layout.addLayout(row)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.hide()
        self.main_layout.addWidget(self.progress_bar)

        self.lbl_extract_status = QLabel("No features extracted yet")
        self.lbl_extract_status.setStyleSheet(SECTION_SUBTITLE_STYLE)
        self.main_layout.addWidget(self.lbl_extract_status)

        self.lbl_feature_preview = QLabel("")
        self.lbl_feature_preview.setStyleSheet(SECTION_SUBTITLE_STYLE)
        self.lbl_feature_preview.setWordWrap(True)
        self.lbl_feature_preview.hide()
        self.main_layout.addWidget(self.lbl_feature_preview)
        configure_dark_comboboxes(self)

    @property
    def cancel_requested(self) -> bool:
        return self._cancel_requested

    @cancel_requested.setter
    def cancel_requested(self, value: bool) -> None:
        self._cancel_requested = bool(value)

    def _on_cancel_clicked(self) -> None:
        self._cancel_requested = True
        self.btn_cancel.setEnabled(False)
        self.lbl_extract_status.setText("Cancelling feature extraction...")
        self.lbl_extract_status.setStyleSheet(
            f"color: {COLOR_WARNING}; font-weight: bold; font-size: 11px; "
            "background-color: transparent;"
        )
        self.cancelTriggered.emit()

    def _toggle_compartment_checks(self, state: bool) -> None:
        for chk in self.compartment_checkboxes.values():
            if state:
                if chk.isEnabled():
                    chk.setChecked(True)
            else:
                chk.setChecked(False)

    def _on_ring_width_changed(self, value: float) -> None:
        if self._scale_calibrated:
            self._ring_width_um = max(0.1, float(value))
            if self._scale_factor > 0.0:
                self._ring_width_px = max(1, int(round(self._ring_width_um / self._scale_factor)))
        else:
            self._ring_width_px = max(1, int(round(float(value))))

    def get_ring_width_um(self) -> float:
        """Return physical membrane ring width in micrometers."""
        if self._scale_calibrated:
            return max(0.1, float(self.spin_ring_width.value()))
        return float(self._ring_width_um)

    def get_ring_width_px(self) -> int:
        """Return uncalibrated membrane ring width in pixels."""
        if not self._scale_calibrated:
            return max(1, int(round(float(self.spin_ring_width.value()))))
        if self._scale_factor > 0.0:
            return max(1, int(round(float(self.spin_ring_width.value()) / self._scale_factor)))
        return int(self._ring_width_px)

    def set_has_cytoplasm_mask(self, has_cyto: bool) -> None:
        """Enable or disable cytoplasm-dependent compartments according to active mask availability."""
        self._has_cytoplasm_mask = bool(has_cyto)
        wc_chk = self.compartment_checkboxes.get("whole_cell")
        if wc_chk is not None:
            wc_chk.setText(
                "Whole-Cell" if self._has_cytoplasm_mask else "Whole-Cell (Nuclear mask only)"
            )
        for key in ("cytoplasm", "membrane", "nc_ratio"):
            chk = self.compartment_checkboxes.get(key)
            if chk is None:
                continue
            if not self._has_cytoplasm_mask:
                chk.setChecked(False)
                chk.setEnabled(False)
                chk.setToolTip(_NO_CYTO_TOOLTIP)
            else:
                chk.setEnabled(True)
                chk.setToolTip(_COMPARTMENT_TOOLTIPS.get(key, ""))
        self.spin_ring_width.setEnabled(self._has_cytoplasm_mask)
        self.lbl_ring_width.setEnabled(self._has_cytoplasm_mask)
        ring_tip = _RING_WIDTH_TOOLTIP if self._has_cytoplasm_mask else _NO_CYTO_TOOLTIP
        self.spin_ring_width.setToolTip(ring_tip)
        self.lbl_ring_width.setToolTip(ring_tip)

    def _toggle_morph_checks(self, state: bool):
        for chk in self.morph_checkboxes.values():
            chk.setChecked(state)

    def _toggle_intensity_checks(self, state: bool):
        for chk in self.intensity_checkboxes.values():
            chk.setChecked(state)

    def _emit_extract_signal(self):
        morph = [k for k, chk in self.morph_checkboxes.items() if chk.isChecked()]
        if not self.get_selected_compartments():
            intensity = []
        else:
            intensity = [k for k, chk in self.intensity_checkboxes.items() if chk.isChecked()]
        self.extractTriggered.emit(morph, intensity)

    def set_scale_calibration(
        self,
        scale_factor: float = 1.0,
        calibrated: bool = False,
        *,
        microns_per_pixel: Optional[float] = None,
    ) -> None:
        """Update morphology checkbox unit labels and the spatial unit status indicator."""
        raw_val = microns_per_pixel if microns_per_pixel is not None else scale_factor
        try:
            val = float(raw_val)
        except (TypeError, ValueError):
            val = 1.0
        if val <= 0.0:
            val = 1.0
        self._scale_factor = val
        self._scale_calibrated = bool(calibrated)

        for key, (uncal_lbl, cal_lbl) in _MORPHOLOGY_UNIT_LABELS.items():
            chk = self.morph_checkboxes.get(key)
            if chk is not None:
                chk.setText(cal_lbl if self._scale_calibrated else uncal_lbl)

        if self._scale_calibrated:
            self.lbl_scale_units.setText(
                f"Spatial Units: µm / µm² ({self._scale_factor:.4g} µm/px)"
            )
            self.lbl_scale_units.setStyleSheet(
                f"color: {COLOR_INFO}; font-size: 11px; font-weight: bold; "
                "background-color: transparent;"
            )
            self.spin_ring_width.blockSignals(True)
            self.spin_ring_width.setDecimals(2)
            self.spin_ring_width.setRange(0.1, 25.0)
            self.spin_ring_width.setSingleStep(0.25)
            self.spin_ring_width.setSuffix(" µm")
            self.spin_ring_width.setValue(float(self._ring_width_um))
            self.spin_ring_width.blockSignals(False)
        else:
            self.lbl_scale_units.setText("Spatial Units: px / px² (uncalibrated)")
            self.lbl_scale_units.setStyleSheet(SECTION_SUBTITLE_STYLE)
            self.spin_ring_width.blockSignals(True)
            self.spin_ring_width.setDecimals(1)
            self.spin_ring_width.setRange(1.0, 50.0)
            self.spin_ring_width.setSingleStep(1.0)
            self.spin_ring_width.setSuffix(" px")
            self.spin_ring_width.setValue(float(self._ring_width_px))
            self.spin_ring_width.blockSignals(False)

    def set_samples(
        self,
        all_samples: Sequence[str],
        active_samples: Optional[Sequence[str]] = None,
    ) -> None:
        """Synchronize available and active samples on the Feature Scope selector."""
        self.sample_scope_bar.set_samples(all_samples, active_samples)

    def get_target_samples(
        self,
        all_samples: Optional[Sequence[str]] = None,
        active_samples: Optional[Sequence[str]] = None,
    ) -> List[str]:
        """Sync optional sample lists and resolve target sample names for feature extraction."""
        if all_samples is not None:
            self.sample_scope_bar.set_samples(all_samples, active_samples)
        elif active_samples is not None:
            self.sample_scope_bar.set_active_samples(active_samples)
        return self.sample_scope_bar.resolve_samples()

    def get_selected_compartments(self) -> List[str]:
        """Return list of checked compartment identifiers."""
        return [k for k, chk in self.compartment_checkboxes.items() if chk.isChecked()]

    def get_selected_mask_source(self) -> str:
        """Return currently selected mask source name."""
        return self.combo_active_mask.currentText().strip()

    def update_mask_sources(
        self, methods: List[str], active: Optional[str] = None
    ) -> None:
        """Synchronize Mask Source dropdown options with available segmentation methods."""
        clean = [str(m) for m in methods if str(m).strip()]
        prev = active or self.combo_active_mask.currentText()
        self.combo_active_mask.blockSignals(True)
        self.combo_active_mask.clear()
        self.combo_active_mask.addItems(clean)
        if prev in clean:
            self.combo_active_mask.setCurrentText(prev)
        elif clean:
            self.combo_active_mask.setCurrentIndex(0)
        self.combo_active_mask.blockSignals(False)

    def populate_preview(self, df: pd.DataFrame, max_rows: int = 50) -> None:
        """Update extraction status and cache extracted single-cell features.

        Args:
            df: Single-cell morphological and intensity feature DataFrame.
            max_rows: Maximum rows for preview table display.
        """
        self._completed_current_run = True
        self._cancel_requested = False
        self.cached_df = df
        self.btn_extract.setEnabled(True)
        self.sample_scope_bar.setEnabled(True)
        self.btn_cancel.hide()
        self.btn_cancel.setEnabled(True)
        self.progress_bar.hide()
        if df is None or df.empty:
            self.lbl_extract_status.setText("No data extracted")
            self.lbl_feature_preview.setText("")
            self.lbl_feature_preview.hide()
            return

        visible_cols = [str(c) for c in df.columns if not str(c).startswith("_")]
        n_cols = len(visible_cols)
        n_samples = int(df["Image"].nunique()) if "Image" in df.columns else 1
        sample_txt = f" across {n_samples} sample(s)" if n_samples > 1 else ""
        summary_txt = f"Extracted {len(df):,} cells{sample_txt} x {n_cols} features"
        self.lbl_extract_status.setText(summary_txt)
        self.lbl_extract_status.setStyleSheet(
            f"color: {CONFIDENCE_HIGH_COLOR}; font-weight: bold; font-size: 11px; "
            "background-color: transparent;"
        )
        preview_cols = visible_cols[:6]
        more_txt = f" (+{n_cols - 6} more)" if n_cols > 6 else ""
        self.lbl_feature_preview.setText(
            f"Table Summary: {len(df):,} cells x {n_cols} features | Columns: "
            + ", ".join(preview_cols)
            + more_txt
        )
        self.lbl_feature_preview.show()
        self.btn_export.setEnabled(True)
        self.dataExtracted.emit(df)

    def set_progress(
        self, current: int, total: int = 100, text: Optional[str] = None
    ) -> None:
        """Update extraction progress bar and status text."""
        if total <= 0:
            self.progress_bar.setRange(0, 0)
        else:
            self.progress_bar.setRange(0, int(total))
            self.progress_bar.setValue(max(0, min(int(current), int(total))))
            self.progress_bar.setFormat("%p%")
        self.progress_bar.show()
        if text:
            self.lbl_extract_status.setText(text)
            self.lbl_extract_status.setStyleSheet(
                f"color: {COLOR_INFO}; font-weight: bold; font-size: 11px; "
                "background-color: transparent;"
            )

    def set_extracting_state(
        self,
        is_extracting: bool,
        was_cancelled: Optional[bool] = None,
        *,
        cancelled: Optional[bool] = None,
    ) -> None:
        """Toggle UI between active computation and idle states.

        Args:
            is_extracting: True while feature extraction worker thread is running.
            was_cancelled: Optional explicit flag indicating abort prior to completion.
            cancelled: Keyword alias for *was_cancelled*.
        """
        self.btn_extract.setEnabled(not is_extracting)
        self.sample_scope_bar.setEnabled(not is_extracting)
        self.btn_cancel.setVisible(is_extracting)
        if is_extracting:
            self._cancel_requested = False
            self._completed_current_run = False
            self.btn_cancel.setEnabled(True)
            self.progress_bar.setRange(0, 0)
            self.progress_bar.setFormat("Extracting...")
            self.progress_bar.show()
            self.lbl_extract_status.setText("Extracting features...")
            self.lbl_extract_status.setStyleSheet(
                f"color: {COLOR_INFO}; font-weight: bold; font-size: 11px; "
                "background-color: transparent;"
            )
        else:
            if cancelled is not None:
                aborted = bool(cancelled)
            elif was_cancelled is not None:
                aborted = bool(was_cancelled)
            else:
                aborted = bool(self._cancel_requested) and not self._completed_current_run
            self._cancel_requested = False
            self.progress_bar.hide()
            self.btn_cancel.setEnabled(True)
            if aborted:
                self.lbl_extract_status.setText("Feature extraction cancelled")
                self.lbl_extract_status.setStyleSheet(
                    f"color: {COLOR_WARNING}; font-weight: bold; font-size: 11px; "
                    "background-color: transparent;"
                )

    def set_computing_state(
        self,
        is_computing: bool,
        was_cancelled: Optional[bool] = None,
        *,
        cancelled: Optional[bool] = None,
    ) -> None:
        """Alias for ``set_extracting_state`` matching sibling panel APIs."""
        self.set_extracting_state(
            is_computing,
            was_cancelled=was_cancelled,
            cancelled=cancelled,
        )

    def clear_sample_state(self) -> None:
        """Reset cached feature table, export button, and extraction status on sample switch."""
        self._cancel_requested = False
        self._completed_current_run = False
        self.cached_df = None
        self.progress_bar.hide()
        self.btn_cancel.hide()
        self.btn_cancel.setEnabled(True)
        self.btn_extract.setEnabled(True)
        self.sample_scope_bar.setEnabled(True)
        self.btn_export.setEnabled(False)
        self.lbl_extract_status.setText("No features extracted yet")
        self.lbl_extract_status.setStyleSheet(SECTION_SUBTITLE_STYLE)
        self.lbl_feature_preview.setText("")
        self.lbl_feature_preview.hide()

    def export_ui_state(self) -> Dict[str, object]:
        """Export Step 4 Feature Extraction compartment, ring, morphology, and intensity settings."""
        return {
            "active_mask": self.get_selected_mask_source(),
            "scope_mode": str(self.sample_scope_bar.get_scope_mode()),
            "checked_samples": list(self.sample_scope_bar.get_checked_samples()),
            "compartments": {
                k: bool(chk.isChecked()) for k, chk in self.compartment_checkboxes.items()
            },
            "ring_width_px": int(self.get_ring_width_px()),
            "ring_width_um": float(self.get_ring_width_um()),
            "morphology": {
                k: bool(chk.isChecked()) for k, chk in self.morph_checkboxes.items()
            },
            "intensity": {
                k: bool(chk.isChecked()) for k, chk in self.intensity_checkboxes.items()
            },
        }

    def apply_ui_state(self, cfg: Dict[str, object]) -> None:
        """Restore Step 4 Feature Extraction settings from *cfg*."""
        if not isinstance(cfg, dict):
            return
        active_m = str(cfg.get("active_mask") or "").strip()
        if active_m and self.combo_active_mask.findText(active_m) >= 0:
            self.combo_active_mask.blockSignals(True)
            self.combo_active_mask.setCurrentText(active_m)
            self.combo_active_mask.blockSignals(False)
        checked_s = cfg.get("checked_samples")
        if isinstance(checked_s, (list, tuple)):
            self.sample_scope_bar.set_checked_samples([str(s) for s in checked_s], emit=False)
        s_mode = str(cfg.get("scope_mode") or "").strip()
        if s_mode:
            self.sample_scope_bar.set_scope_mode(s_mode, emit=False)
        if "ring_width_px" in cfg and cfg["ring_width_px"] is not None:
            self._ring_width_px = max(1, int(round(float(cfg["ring_width_px"]))))  # type: ignore[arg-type]
        if "ring_width_um" in cfg and cfg["ring_width_um"] is not None:
            self._ring_width_um = max(0.1, float(cfg["ring_width_um"]))  # type: ignore[arg-type]
        self.spin_ring_width.blockSignals(True)
        self.spin_ring_width.setValue(
            float(self._ring_width_um) if self._scale_calibrated else float(self._ring_width_px)
        )
        self.spin_ring_width.blockSignals(False)

        comp_map = cfg.get("compartments")
        if isinstance(comp_map, dict):
            if any(bool(comp_map.get(k)) for k in ("cytoplasm", "membrane", "nc_ratio")):
                if not self._has_cytoplasm_mask:
                    self.set_has_cytoplasm_mask(True)
            for k, chk in self.compartment_checkboxes.items():
                if k in comp_map:
                    chk.setChecked(bool(comp_map[k]) and chk.isEnabled())
        morph_map = cfg.get("morphology")
        if isinstance(morph_map, dict):
            for k, chk in self.morph_checkboxes.items():
                if k in morph_map:
                    chk.setChecked(bool(morph_map[k]))
        int_map = cfg.get("intensity")
        if isinstance(int_map, dict):
            for k, chk in self.intensity_checkboxes.items():
                if k in int_map:
                    chk.setChecked(bool(int_map[k]))
