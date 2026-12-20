"""
IRIS-Viewer Main Control Widget
Clean, natural, and user-friendly control panel for image loading, phenotyping,
canvas overlays, multi-format export, and system diagnostics.
"""
from __future__ import annotations

import ctypes
import math
import os
import platform
import sys
from typing import List, Optional, Tuple

from qtpy.QtCore import QEvent, QObject, Qt, QTimer, Signal
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from iris_common.widgets.theme import configure_dark_combobox
from iris_viewer.widgets.canvas_legend import CanvasLegendOverlay
from iris_viewer.widgets.canvas_scalebar import CanvasScaleBarOverlay
from iris_viewer.widgets.multi_sample import MultiSampleComparisonWidget
from iris_viewer.widgets.styles import (
    BUTTON_CTA,
    BUTTON_PRIMARY,
    BUTTON_SECONDARY,
    COLOR_CARD_BORDER,
    COLOR_INFO,
    COLOR_MUTED,
    COLOR_TEXT_HEADER,
    SECTION_SUBTITLE_STYLE,
    SHARED_DARK_THEME,
    create_section_card,
)


def _normalize_sb_pos_key(value: object) -> str:
    norm = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    return norm if norm in {"bottom_left", "bottom_right", "top_left", "top_right"} else ""


class _ScaleBarPosComboBox(QComboBox):
    """QComboBox displaying Title-Case scale bar corners backed by snake_case keys."""

    def setCurrentText(self, text: str) -> None:
        raw = str(text or "").strip()
        idx = self.findText(raw)
        if idx < 0:
            norm = _normalize_sb_pos_key(raw)
            if norm:
                idx = self.findData(norm)
        if idx >= 0:
            self.setCurrentIndex(idx)
        else:
            super().setCurrentText(text)


def _detect_total_ram_gb() -> Optional[float]:
    """Return total physical system RAM in GiB, or ``None`` if unavailable."""
    try:
        import psutil  # type: ignore[import-untyped]

        total = float(psutil.virtual_memory().total)
        if total > 0:
            return total / float(1024**3)
    except Exception:
        pass
    try:
        if sys.platform == "win32":
            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
                return float(stat.ullTotalPhys) / float(1024**3)
        elif hasattr(os, "sysconf"):
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                return float(pages * page_size) / float(1024**3)
    except Exception:
        pass
    return None


def _format_system_platform() -> str:
    """Format OS, architecture, and total RAM summary for the System & Compute card."""
    sys_name = {
        "darwin": "macOS",
        "win32": "Windows",
        "linux": "Linux",
    }.get(sys.platform, platform.system() or sys.platform)
    arch = platform.machine() or "unknown"
    ram_gb = _detect_total_ram_gb()
    if ram_gb is not None:
        ram_str = f"{ram_gb:.0f} GB RAM" if ram_gb >= 1.0 else f"{ram_gb:.1f} GB RAM"
        return f"System: {sys_name} ({arch}) | {ram_str}"
    return f"System: {sys_name} ({arch})"


def resolve_accelerator_badge_spec(
    sys_platform: str,
    has_mps: bool,
    has_cuda: bool,
    cuda_name: str = "",
) -> Tuple[str, str]:
    """Return ``(badge_text, qss)`` for the System & Compute accelerator status pill."""
    if has_cuda:
        text = f"CUDA ({cuda_name})" if cuda_name else "CUDA GPU"
        qss = (
            "QLabel { "
            "border: 1px solid #2D6A4F; "
            "background-color: rgba(45, 106, 79, 0.32); "
            "color: #74C69D; "
            "border-radius: 10px; "
            "padding: 2px 8px; "
            "font-size: 11px; "
            "font-weight: bold; "
            "}"
        )
        return text, qss
    if has_mps:
        qss = (
            "QLabel { "
            "border: 1px solid #3A6A9A; "
            "background-color: rgba(58, 106, 154, 0.28); "
            "color: #8AC4FF; "
            "border-radius: 10px; "
            "padding: 2px 8px; "
            "font-size: 11px; "
            "font-weight: bold; "
            "}"
        )
        return "Apple Silicon (MPS)", qss
    if str(sys_platform or "").lower().startswith("win"):
        qss = (
            "QLabel { "
            "border: 1px solid #2D6A4F; "
            "background-color: rgba(45, 106, 79, 0.32); "
            "color: #74C69D; "
            "border-radius: 10px; "
            "padding: 2px 8px; "
            "font-size: 11px; "
            "font-weight: bold; "
            "}"
        )
        return "Windows (CPU)", qss
    qss = (
        "QLabel { "
        "border: 1px solid #444C5C; "
        "background-color: rgba(45, 51, 63, 0.55); "
        "color: #9AA4B2; "
        "border-radius: 10px; "
        "padding: 2px 8px; "
        "font-size: 11px; "
        "font-weight: bold; "
        "}"
    )
    return "CPU Only", qss


class ImageControlWidget(QWidget):
    """Dock widget for Viewer settings, image I/O, annotations, and multi-format export."""

    # Signals
    loadDirectoryTriggered = Signal(str)
    fileSelected = Signal(str)
    sampleSelected = Signal(str)
    scaleFactorChanged = Signal(float)
    scaleCalibrationChanged = Signal(float, bool)
    scaleChanged = Signal(float)
    batchProcessTriggered = Signal()
    exportMaskTriggered = Signal([str], [])
    exportFeaturesTriggered = Signal([str], [])
    exportConfidenceTriggered = Signal([str], [])
    loadExistingMaskTriggered = Signal(str)
    loadMaskDirectoryTriggered = Signal(str)
    loadChannelColorTriggered = Signal(str)
    loadCellTypeColorTriggered = Signal(str)
    loadAnnotationDataTriggered = Signal(str)
    exportUpdatedPhenotypesTriggered = Signal([str], [])
    autoSegmentTriggered = Signal()
    saveBoundsTriggered = Signal()
    viewLockToggled = Signal(bool)
    lockCameraChanged = Signal(bool)
    colChanged = Signal()
    saveSessionTriggered = Signal()
    loadSessionTriggered = Signal()
    computeDeviceChanged = Signal(str)
    coordinateUnitsChanged = Signal(str)

    def __init__(self, viewer=None, parent=None):
        super().__init__(parent)
        self.viewer = viewer
        self.custom_scale_bar = None
        self.canvas_legend = None
        self._scale_calibrated: bool = False
        self._user_scale_action: bool = False
        self._suppress_scale_editing_finished: bool = False
        self._scale_user_edited_text: bool = False
        self._scale_return_pressed: bool = False
        self._suppress_untouched_focus_out: bool = False
        self.setStyleSheet(SHARED_DARK_THEME)

        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QFrame.NoFrame)
        self.scroll_area.viewport().setAutoFillBackground(False)

        self.content_widget = QWidget()
        self.content_widget.setAutoFillBackground(False)
        self.main_layout = QVBoxLayout(self.content_widget)
        # Generous, breathable margins and spacing so nothing feels squished
        self.main_layout.setContentsMargins(10, 10, 10, 10)
        self.main_layout.setSpacing(12)

        self.scroll_area.setWidget(self.content_widget)

        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.addWidget(self.scroll_area)

        # MultiSampleComparisonWidget is kept as an attribute for controller docking (TMA tab)
        self.comparison_widget = MultiSampleComparisonWidget()

        # Build clean, natural sections in logical order
        self._build_input_group()
        self._build_annotation_group()
        self._build_display_group()
        self._build_output_group()
        self._build_compute_group()

        if self.viewer:
            self._init_overlays_and_hooks()

        self.main_layout.addStretch(1)

    # Image & Sample Input
    def _build_input_group(self):
        box, layout = create_section_card("Image Input")

        # Directory and single-file selection buttons
        self.btn_load_dir = QPushButton("Select Image Directory")
        self.btn_load_dir.setStyleSheet(BUTTON_PRIMARY)
        self.btn_load_dir.setMinimumHeight(28)
        self.btn_load_dir.clicked.connect(self._on_load_dir_clicked)
        layout.addWidget(self.btn_load_dir)

        self.btn_load_file = QPushButton("Load Single Image")
        self.btn_load_file.setStyleSheet(BUTTON_SECONDARY)
        self.btn_load_file.setMinimumHeight(26)
        self.btn_load_file.setToolTip(
            "Load a single multiplexed TIFF / OME-TIFF image without scanning a folder"
        )
        self.btn_load_file.clicked.connect(self._on_load_file_clicked)
        layout.addWidget(self.btn_load_file)

        self.lbl_dir_path = QLabel("No directory selected")
        self.lbl_dir_path.setStyleSheet(SECTION_SUBTITLE_STYLE)
        self.lbl_dir_path.setWordWrap(True)
        layout.addWidget(self.lbl_dir_path)

        # Sample selector
        row_sample = QHBoxLayout()
        row_sample.setSpacing(8)
        lbl_sample = QLabel("Sample:")
        lbl_sample.setFixedWidth(55)
        row_sample.addWidget(lbl_sample)

        self.combo_sample = QComboBox()
        configure_dark_combobox(self.combo_sample)
        self.combo_sample.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.combo_sample.currentTextChanged.connect(
            lambda s: self.sampleSelected.emit(s) if s else None
        )
        row_sample.addWidget(self.combo_sample)
        layout.addLayout(row_sample)

        # Color Configuration Buttons
        row_colors = QHBoxLayout()
        row_colors.setSpacing(8)
        self.btn_load_marker_color = QPushButton("Load Marker Colors")
        self.btn_load_marker_color.setStyleSheet(BUTTON_SECONDARY)
        self.btn_load_marker_color.setToolTip("Load custom CSV/XLSX for channel color mappings")
        self.btn_load_marker_color.clicked.connect(self._on_load_marker_color_clicked)
        row_colors.addWidget(self.btn_load_marker_color)

        self.btn_load_celltype_color = QPushButton("Load Cell Type Colors")
        self.btn_load_celltype_color.setStyleSheet(BUTTON_SECONDARY)
        self.btn_load_celltype_color.setToolTip("Load custom CSV/XLSX for cell phenotype colors")
        self.btn_load_celltype_color.clicked.connect(self._on_load_celltype_color_clicked)
        row_colors.addWidget(self.btn_load_celltype_color)
        layout.addLayout(row_colors)

        # Load existing mask & session controls
        row_masks = QHBoxLayout()
        row_masks.setSpacing(8)
        self.btn_load_mask = QPushButton("Load Mask File")
        self.btn_load_mask.setStyleSheet(BUTTON_SECONDARY)
        self.btn_load_mask.setToolTip("Load an existing segmentation mask TIFF file")
        self.btn_load_mask.clicked.connect(self._on_load_mask_clicked)
        row_masks.addWidget(self.btn_load_mask)

        self.btn_load_mask_dir = QPushButton("Load Mask Directory")
        self.btn_load_mask_dir.setStyleSheet(BUTTON_SECONDARY)
        self.btn_load_mask_dir.setToolTip(
            "Load saved or external segmentation masks from a directory"
        )
        self.btn_load_mask_dir.clicked.connect(self._on_load_mask_dir_clicked)
        row_masks.addWidget(self.btn_load_mask_dir)
        layout.addLayout(row_masks)

        row_session = QHBoxLayout()
        row_session.setSpacing(8)
        self.btn_save_session = QPushButton("Save Session")
        self.btn_save_session.setStyleSheet(BUTTON_SECONDARY)
        self.btn_save_session.setToolTip("Save current workspace session metadata to JSON")
        self.btn_save_session.clicked.connect(
            lambda _checked=False: self.saveSessionTriggered.emit()
        )
        row_session.addWidget(self.btn_save_session)

        self.btn_load_session = QPushButton("Load Session")
        self.btn_load_session.setStyleSheet(BUTTON_SECONDARY)
        self.btn_load_session.setToolTip("Load saved workspace session metadata from JSON")
        self.btn_load_session.clicked.connect(
            lambda _checked=False: self.loadSessionTriggered.emit()
        )
        row_session.addWidget(self.btn_load_session)
        layout.addLayout(row_session)

        self.main_layout.addWidget(box)

    # Annotations & Phenotyping
    def _build_annotation_group(self):
        box, layout = create_section_card("Annotations & Phenotyping")

        # Load annotation file
        self.btn_load_anno = QPushButton("Load Annotation File")
        self.btn_load_anno.setStyleSheet(BUTTON_PRIMARY)
        self.btn_load_anno.setMinimumHeight(28)
        self.btn_load_anno.clicked.connect(self._on_load_anno_clicked)
        layout.addWidget(self.btn_load_anno)

        self.lbl_annotation = QLabel("No file loaded")
        self.lbl_annotation.setStyleSheet(SECTION_SUBTITLE_STYLE)
        self.lbl_annotation.setWordWrap(True)
        layout.addWidget(self.lbl_annotation)

        # Input coordinate units selector
        row_units = QHBoxLayout()
        row_units.setSpacing(8)
        lbl_units = QLabel("Table X/Y Units:")
        lbl_units.setToolTip(
            "Coordinate units expected for imported CSV, Excel, or Parquet cell tables."
        )
        row_units.addWidget(lbl_units)

        self.combo_coord_units = QComboBox()
        self.combo_coord_unit = self.combo_coord_units
        configure_dark_combobox(self.combo_coord_units)
        self.combo_coord_units.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.combo_coord_units.addItem("Auto (px / µm)", "auto")
        self.combo_coord_units.addItem("Pixels (px)", "px")
        self.combo_coord_units.addItem("Micrometers (µm)", "um")
        self.combo_coord_units.setToolTip(
            "Coordinate units expected for imported CSV, Excel, or Parquet cell tables.\n"
            "Auto detects µm headers (e.g. Centroid X µm) versus pixel coordinates."
        )
        self.combo_coord_units.currentIndexChanged.connect(self._on_coord_units_changed)
        row_units.addWidget(self.combo_coord_units)
        layout.addLayout(row_units)

        # Phenotype column selector
        row_col = QHBoxLayout()
        row_col.setSpacing(8)
        lbl_pheno = QLabel("Phenotype:")
        lbl_pheno.setFixedWidth(70)
        row_col.addWidget(lbl_pheno)

        self.combo_ref = QComboBox()
        configure_dark_combobox(self.combo_ref)
        self.combo_ref.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.combo_ref.currentIndexChanged.connect(self.on_col_change)
        row_col.addWidget(self.combo_ref)
        layout.addLayout(row_col)

        # Quick Curation Row (Clean, natural layout)
        row_curate = QHBoxLayout()
        row_curate.setSpacing(8)
        self.chk_quick_curate = QCheckBox("Quick Curation:")
        self.chk_quick_curate.setToolTip("Hold Alt and click cells on canvas to reclassify into chosen type")
        row_curate.addWidget(self.chk_quick_curate)

        self.combo_quick_type = QComboBox()
        configure_dark_combobox(self.combo_quick_type)
        self.combo_quick_type.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        row_curate.addWidget(self.combo_quick_type)
        layout.addLayout(row_curate)

        # Tissue boundary tools
        row_boundary = QHBoxLayout()
        row_boundary.setSpacing(8)
        self.btn_auto_segment = QPushButton("Auto Boundary")
        self.btn_auto_segment.setStyleSheet(BUTTON_SECONDARY)
        self.btn_auto_segment.setToolTip("Automatically detect tissue envelope")
        self.btn_auto_segment.clicked.connect(lambda: self.autoSegmentTriggered.emit())
        row_boundary.addWidget(self.btn_auto_segment)

        self.btn_save_bounds = QPushButton("Save Boundary")
        self.btn_save_bounds.setStyleSheet(BUTTON_SECONDARY)
        self.btn_save_bounds.setToolTip("Save tissue boundary shapes")
        self.btn_save_bounds.clicked.connect(lambda: self.saveBoundsTriggered.emit())
        row_boundary.addWidget(self.btn_save_bounds)
        layout.addLayout(row_boundary)

        self.main_layout.addWidget(box)

    # Canvas Display & Overlays
    def _build_display_group(self):
        box, layout = create_section_card("Canvas Display & Overlays")

        # Resolution & Physical Scale
        lbl_res_title = QLabel("Resolution")
        lbl_res_title.setStyleSheet(f"color: {COLOR_TEXT_HEADER}; font-size: 12px; font-weight: bold;")
        layout.addWidget(lbl_res_title)

        row_scale = QHBoxLayout()
        row_scale.setSpacing(8)
        lbl_scale = QLabel("Scale (µm/px):")
        lbl_scale.setFixedWidth(90)
        row_scale.addWidget(lbl_scale)

        self.spin_scale = QDoubleSpinBox()
        self.spin_scale.setRange(0.001, 1000.0)
        self.spin_scale.setValue(1.0)
        self.spin_scale.setDecimals(4)
        self.spin_scale.setSingleStep(0.1)
        self.spin_scale.valueChanged.connect(self._on_scale_changed)
        self.spin_scale.editingFinished.connect(self._on_scale_editing_finished)
        self.spin_scale.installEventFilter(self)
        scale_le = self.spin_scale.lineEdit()
        if scale_le is not None:
            scale_le.installEventFilter(self)
            scale_le.textEdited.connect(lambda _t: setattr(self, "_scale_user_edited_text", True))
        row_scale.addWidget(self.spin_scale)

        self.btn_reset_scale_px = QPushButton("Reset to px")
        self.btn_reset_scale_px.setStyleSheet(BUTTON_SECONDARY)
        self.btn_reset_scale_px.setToolTip(
            "Reset spatial calibration to uncalibrated pixel units (px)"
        )
        self.btn_reset_scale_px.setEnabled(False)
        self.btn_reset_scale_px.clicked.connect(self.reset_scale_to_px)
        row_scale.addWidget(self.btn_reset_scale_px)
        layout.addLayout(row_scale)
        self._update_scale_unit_indicators()

        layout.addSpacing(4)

        # Scale Bar Controls
        lbl_sb_title = QLabel("Scale Bar")
        lbl_sb_title.setStyleSheet(f"color: {COLOR_TEXT_HEADER}; font-size: 12px; font-weight: bold;")
        layout.addWidget(lbl_sb_title)

        compact_chk_qss = "QCheckBox { font-size: 11px; spacing: 3px; }"

        row_sb_toggles = QHBoxLayout()
        row_sb_toggles.setContentsMargins(0, 0, 0, 0)
        row_sb_toggles.setSpacing(4)
        self.chk_show_scalebar = QCheckBox("Show Scale Bar on Canvas")
        self.chk_show_scalebar.setChecked(True)
        self.chk_show_scalebar.setStyleSheet(compact_chk_qss)
        row_sb_toggles.addWidget(self.chk_show_scalebar)

        self.chk_scalebar_in_export = QCheckBox("Include Scale Bar in Screenshot")
        self.chk_scalebar_in_export.setChecked(True)
        self.chk_scalebar_in_export.setStyleSheet(compact_chk_qss)
        self.chk_scalebar_in_export.setToolTip(
            "When checked, saving screenshots or copying canvas to clipboard includes the scale bar"
        )
        row_sb_toggles.addWidget(self.chk_scalebar_in_export)
        row_sb_toggles.addStretch(1)
        layout.addLayout(row_sb_toggles)

        row_sb_number = QHBoxLayout()
        row_sb_number.setContentsMargins(0, 0, 0, 0)
        row_sb_number.setSpacing(4)
        self.chk_show_scalebar_text = QCheckBox("Show Scale Number")
        self.chk_show_scalebar_text.setChecked(True)
        self.chk_show_scalebar_text.setStyleSheet(compact_chk_qss)
        self.chk_show_scalebar_text.setToolTip(
            "Show or hide the numeric length label above the scale bar"
        )
        row_sb_number.addWidget(self.chk_show_scalebar_text)
        row_sb_number.addStretch(1)
        layout.addLayout(row_sb_number)

        row_sb_row1 = QHBoxLayout()
        row_sb_row1.setSpacing(8)
        lbl_pos = QLabel("Pos:")
        lbl_pos.setFixedWidth(30)
        row_sb_row1.addWidget(lbl_pos)

        self.combo_sb_pos = _ScaleBarPosComboBox()
        configure_dark_combobox(self.combo_sb_pos)
        for disp_pos, key_pos in (
            ("Bottom-Left", "bottom_left"),
            ("Bottom-Right", "bottom_right"),
            ("Top-Left", "top_left"),
            ("Top-Right", "top_right"),
        ):
            self.combo_sb_pos.addItem(disp_pos, key_pos)
        self.combo_sb_pos.setCurrentIndex(0)
        row_sb_row1.addWidget(self.combo_sb_pos)

        box_opacity_tip = (
            "Opacity of the background box behind the overlay (0 = transparent background)"
        )
        lbl_sb_op = QLabel("Box Opacity:")
        lbl_sb_op.setToolTip(box_opacity_tip)
        row_sb_row1.addWidget(lbl_sb_op)

        self.spin_sb_opacity = QDoubleSpinBox()
        self.spin_sb_opacity.setRange(0.0, 1.0)
        self.spin_sb_opacity.setValue(0.0)
        self.spin_sb_opacity.setSingleStep(0.1)
        self.spin_sb_opacity.setDecimals(1)
        self.spin_sb_opacity.setToolTip(box_opacity_tip)
        row_sb_row1.addWidget(self.spin_sb_opacity)
        layout.addLayout(row_sb_row1)

        row_sb_row2 = QHBoxLayout()
        row_sb_row2.setSpacing(8)
        lbl_fs = QLabel("Font Size:")
        lbl_fs.setFixedWidth(65)
        row_sb_row2.addWidget(lbl_fs)

        self.spin_sb_size = QSpinBox()
        self.spin_sb_size.setRange(8, 48)
        self.spin_sb_size.setValue(26)
        row_sb_row2.addWidget(self.spin_sb_size)

        lbl_th = QLabel("Thickness:")
        lbl_th.setFixedWidth(65)
        row_sb_row2.addWidget(lbl_th)

        self.spin_sb_thick = QSpinBox()
        self.spin_sb_thick.setRange(1, 40)
        self.spin_sb_thick.setValue(10)
        row_sb_row2.addWidget(self.spin_sb_thick)
        layout.addLayout(row_sb_row2)

        layout.addSpacing(4)

        # Canvas Legend
        lbl_leg_title = QLabel("On-Canvas Legend")
        lbl_leg_title.setStyleSheet(f"color: {COLOR_TEXT_HEADER}; font-size: 12px; font-weight: bold;")
        layout.addWidget(lbl_leg_title)

        row_leg_toggles = QHBoxLayout()
        row_leg_toggles.setContentsMargins(0, 0, 0, 0)
        row_leg_toggles.setSpacing(4)
        self.chk_canvas_legend = QCheckBox("Show Legend on Canvas")
        self.chk_canvas_legend.setChecked(True)
        self.chk_canvas_legend.setStyleSheet(compact_chk_qss)
        row_leg_toggles.addWidget(self.chk_canvas_legend)

        self.chk_legend_in_export = QCheckBox("Include Legend in Screenshot")
        self.chk_legend_in_export.setChecked(True)
        self.chk_legend_in_export.setStyleSheet(compact_chk_qss)
        self.chk_legend_in_export.setToolTip(
            "When checked, saving screenshots or copying canvas includes the active on-canvas legend"
        )
        row_leg_toggles.addWidget(self.chk_legend_in_export)
        row_leg_toggles.addStretch(1)
        layout.addLayout(row_leg_toggles)

        row_leg_details = QHBoxLayout()
        row_leg_details.setSpacing(8)
        lbl_leg_op = QLabel("Box Opacity:")
        lbl_leg_op.setToolTip(box_opacity_tip)
        row_leg_details.addWidget(lbl_leg_op)
        self.spin_legend_opacity = QDoubleSpinBox()
        self.spin_legend_opacity.setRange(0.0, 1.0)
        self.spin_legend_opacity.setValue(0.0)
        self.spin_legend_opacity.setSingleStep(0.1)
        self.spin_legend_opacity.setDecimals(1)
        self.spin_legend_opacity.setToolTip(box_opacity_tip)
        row_leg_details.addWidget(self.spin_legend_opacity)

        row_leg_details.addWidget(QLabel("Font Size:"))
        self.spin_legend_font = QSpinBox()
        self.spin_legend_font.setRange(8, 36)
        self.spin_legend_font.setValue(16)
        row_leg_details.addWidget(self.spin_legend_font)
        layout.addLayout(row_leg_details)

        layout.addSpacing(4)

        # Viewing Window Size Controls
        lbl_view_title = QLabel("Viewing Window Size")
        lbl_view_title.setStyleSheet(f"color: {COLOR_TEXT_HEADER}; font-size: 12px; font-weight: bold;")
        layout.addWidget(lbl_view_title)

        row_size_preset = QHBoxLayout()
        row_size_preset.setSpacing(8)
        lbl_preset = QLabel("Preset:")
        lbl_preset.setFixedWidth(50)
        row_size_preset.addWidget(lbl_preset)

        self.combo_canvas_size = QComboBox()
        configure_dark_combobox(self.combo_canvas_size)
        self.combo_canvas_size.addItems([
            "Auto (Fit Window)",
            "800 × 800 px (Square)",
            "1000 × 1000 px (Square)",
            "1200 × 1200 px (Square)",
            "1600 × 1600 px (Square)",
            "1200 × 900 px (4:3)",
            "1600 × 900 px (16:9)",
            "Custom Size",
        ])
        self.combo_canvas_size.currentTextChanged.connect(self._on_canvas_preset_changed)
        row_size_preset.addWidget(self.combo_canvas_size)
        layout.addLayout(row_size_preset)

        row_size_custom = QHBoxLayout()
        row_size_custom.setSpacing(6)
        row_size_custom.addWidget(QLabel("W:"))
        self.spin_canvas_w = QSpinBox()
        self.spin_canvas_w.setRange(200, 8000)
        self.spin_canvas_w.setSingleStep(50)
        self.spin_canvas_w.setValue(1000)
        row_size_custom.addWidget(self.spin_canvas_w)

        row_size_custom.addWidget(QLabel("H:"))
        self.spin_canvas_h = QSpinBox()
        self.spin_canvas_h.setRange(200, 8000)
        self.spin_canvas_h.setSingleStep(50)
        self.spin_canvas_h.setValue(1000)
        row_size_custom.addWidget(self.spin_canvas_h)
        layout.addLayout(row_size_custom)

        row_size_btns = QHBoxLayout()
        row_size_btns.setSpacing(8)
        self.btn_apply_canvas_size = QPushButton("Apply Size")
        self.btn_apply_canvas_size.setStyleSheet(BUTTON_SECONDARY)
        self.btn_apply_canvas_size.setToolTip("Lock canvas display to specified dimensions for screenshot capture")
        self.btn_apply_canvas_size.clicked.connect(self._apply_canvas_size)
        row_size_btns.addWidget(self.btn_apply_canvas_size)

        self.btn_reset_canvas_size = QPushButton("Reset Auto Fit")
        self.btn_reset_canvas_size.setStyleSheet(BUTTON_SECONDARY)
        self.btn_reset_canvas_size.setToolTip("Unlock canvas to dynamically fit the IRIS window")
        self.btn_reset_canvas_size.clicked.connect(self._reset_canvas_size)
        row_size_btns.addWidget(self.btn_reset_canvas_size)
        layout.addLayout(row_size_btns)

        self.chk_lock_camera = QCheckBox("Lock Camera View")
        self.chk_lock_camera.toggled.connect(self._on_lock_camera_toggled)

        self.lbl_canvas_size_status = QLabel("Canvas: Auto (Fit Window)")
        self.lbl_canvas_size_status.setStyleSheet(SECTION_SUBTITLE_STYLE)
        layout.addWidget(self.lbl_canvas_size_status)

        self.main_layout.addWidget(box)

    # Export & Output
    def _build_output_group(self):
        self.output_group, layout = create_section_card("Export")

        # In-built Napari Copy & Save buttons
        self.btn_copy_canvas = QPushButton("Copy Canvas to Clipboard (Alt+C)")
        self.btn_copy_canvas.setStyleSheet(BUTTON_SECONDARY)
        self.btn_copy_canvas.setMinimumHeight(28)
        self.btn_copy_canvas.setToolTip(
            "Copy canvas viewing area to clipboard with scale bar and active overlays"
        )
        self.btn_copy_canvas.clicked.connect(self._on_copy_canvas_clicked)
        layout.addWidget(self.btn_copy_canvas)

        row_save_btns = QHBoxLayout()
        row_save_btns.setSpacing(8)
        self.btn_save_canvas = QPushButton("Save Canvas (Alt+S)")
        self.btn_save_canvas.setStyleSheet(BUTTON_SECONDARY)
        self.btn_save_canvas.setMinimumHeight(28)
        self.btn_save_canvas.setToolTip("Save canvas display with scale bar to image file")
        self.btn_save_canvas.clicked.connect(self._on_save_canvas_clicked)
        row_save_btns.addWidget(self.btn_save_canvas)

        self.btn_save_viewer = QPushButton("Save Full Viewer")
        self.btn_save_viewer.setStyleSheet(BUTTON_SECONDARY)
        self.btn_save_viewer.setMinimumHeight(28)
        self.btn_save_viewer.setToolTip("Save entire viewer window including dock widgets")
        self.btn_save_viewer.clicked.connect(self._on_save_viewer_clicked)
        row_save_btns.addWidget(self.btn_save_viewer)
        layout.addLayout(row_save_btns)

        layout.addSpacing(2)

        # Format selector row: simple, intuitive, natural
        row_fmt = QHBoxLayout()
        row_fmt.setSpacing(8)
        lbl_fmt = QLabel("Preferred Format:")
        lbl_fmt.setFixedWidth(110)
        row_fmt.addWidget(lbl_fmt)

        self.combo_export_format = QComboBox()
        configure_dark_combobox(self.combo_export_format)
        self.combo_export_format.addItem("Default (TIFF / CSV)", "")
        self.combo_export_format.addItem("OME-TIFF (*.ome.tif)", ".ome.tif")
        self.combo_export_format.addItem("PNG Image (*.png)", ".png")
        self.combo_export_format.addItem("NumPy Array (*.npy)", ".npy")
        self.combo_export_format.addItem("Excel Workbook (*.xlsx)", ".xlsx")
        self.combo_export_format.addItem("Apache Parquet (*.parquet)", ".parquet")
        self.combo_export_format.addItem("Tab-Separated (*.tsv)", ".tsv")
        row_fmt.addWidget(self.combo_export_format)
        layout.addLayout(row_fmt)

        # 4 Direct, clear action buttons in a 2x2 grid
        grid = QGridLayout()
        grid.setSpacing(8)

        self.btn_export_mask = QPushButton("Export Mask")
        self.btn_export_mask.setStyleSheet(BUTTON_SECONDARY)
        self.btn_export_mask.setMinimumHeight(28)
        self.btn_export_mask.clicked.connect(self._on_export_mask_clicked)
        grid.addWidget(self.btn_export_mask, 0, 0)

        self.btn_export_features = QPushButton("Export Features")
        self.btn_export_features.setStyleSheet(BUTTON_SECONDARY)
        self.btn_export_features.setMinimumHeight(28)
        self.btn_export_features.clicked.connect(self._on_export_features_clicked)
        grid.addWidget(self.btn_export_features, 0, 1)

        self.btn_export_confidence = QPushButton("Export Disagreement")
        self.btn_export_confidence.setStyleSheet(BUTTON_SECONDARY)
        self.btn_export_confidence.setMinimumHeight(28)
        self.btn_export_confidence.setToolTip(
            "Export multi-model segmentation disagreement heatmap"
        )
        self.btn_export_confidence.clicked.connect(self._on_export_confidence_clicked)
        grid.addWidget(self.btn_export_confidence, 1, 0)

        self.btn_export_anno = QPushButton("Export Phenotypes")
        self.btn_export_anno.setStyleSheet(BUTTON_SECONDARY)
        self.btn_export_anno.setMinimumHeight(28)
        self.btn_export_anno.clicked.connect(self._on_export_phenotypes_clicked)
        grid.addWidget(self.btn_export_anno, 1, 1)

        layout.addLayout(grid)

        layout.addSpacing(2)

        # Batch Processing
        self.btn_batch = QPushButton("Batch Process All Samples")
        self.btn_batch.setMinimumHeight(32)
        self.btn_batch.setStyleSheet(BUTTON_CTA)
        self.btn_batch.clicked.connect(lambda: self.batchProcessTriggered.emit())
        self.btn_batch_export = self.btn_batch
        layout.addWidget(self.btn_batch)

        self.main_layout.addWidget(self.output_group)

    def _get_current_fmt(self) -> str:
        return self.combo_export_format.currentData() or ""

    def _on_export_mask_clicked(self):
        fmt = self._get_current_fmt()
        if fmt in ('.xlsx', '.parquet', '.tsv', '.csv'):
            fmt = '.tiff'
        self.exportMaskTriggered[str].emit(fmt)

    def _on_export_features_clicked(self):
        fmt = self._get_current_fmt()
        if fmt in ('.tiff', '.ome.tif', '.png'):
            fmt = '.csv'
        self.exportFeaturesTriggered[str].emit(fmt)

    def _on_export_confidence_clicked(self):
        fmt = self._get_current_fmt()
        if fmt in ('.xlsx', '.parquet', '.tsv', '.csv'):
            fmt = '.tiff'
        self.exportConfidenceTriggered[str].emit(fmt)

    def _on_export_phenotypes_clicked(self):
        fmt = self._get_current_fmt()
        if fmt in ('.tiff', '.ome.tif', '.png'):
            fmt = '.csv'
        self.exportUpdatedPhenotypesTriggered[str].emit(fmt)

    def _init_overlays_and_hooks(self) -> None:
        """Initialize canvas overlays and hook napari screenshot methods."""
        if not self.viewer:
            return
        try:
            if hasattr(self.viewer, 'canvas') and hasattr(self.viewer.canvas, 'overlays') and hasattr(self.viewer.canvas.overlays, 'scale_bar'):
                self.viewer.canvas.overlays.scale_bar.visible = False
            elif hasattr(self.viewer, 'scale_bar'):
                self.viewer.scale_bar.visible = False
        except Exception:
            pass

        if not hasattr(self, 'custom_scale_bar') or self.custom_scale_bar is None:
            self.custom_scale_bar = CanvasScaleBarOverlay(
                self.viewer,
                calibrated=self._scale_calibrated,
            )
            self.custom_scale_bar.set_position(self.get_scale_bar_position())
            self.custom_scale_bar.set_font_size(self.spin_sb_size.value())
            self.custom_scale_bar.set_thickness(self.spin_sb_thick.value())
            self.custom_scale_bar.set_opacity(self.spin_sb_opacity.value())
            self.custom_scale_bar.set_physical_scale(
                self.spin_scale.value(),
                calibrated=self._scale_calibrated,
            )
            self.custom_scale_bar.set_show_text(self.chk_show_scalebar_text.isChecked())
            self.custom_scale_bar.setVisible(self.chk_show_scalebar.isChecked())
            self.combo_sb_pos.currentIndexChanged.connect(
                lambda _idx: self.custom_scale_bar.set_position(self.get_scale_bar_position())
            )
            self.spin_sb_size.valueChanged.connect(self.custom_scale_bar.set_font_size)
            self.spin_sb_thick.valueChanged.connect(self.custom_scale_bar.set_thickness)
            self.spin_sb_opacity.valueChanged.connect(self.custom_scale_bar.set_opacity)
            self.chk_show_scalebar_text.toggled.connect(self.custom_scale_bar.set_show_text)
            self.chk_show_scalebar.toggled.connect(self.custom_scale_bar.setVisible)

        if not hasattr(self, 'canvas_legend') or self.canvas_legend is None:
            self.canvas_legend = CanvasLegendOverlay(self.viewer)
            self.chk_canvas_legend.toggled.connect(self.canvas_legend.set_visible)
            self.spin_legend_opacity.valueChanged.connect(self.canvas_legend.set_opacity)
            self.spin_legend_font.valueChanged.connect(self.canvas_legend.set_font_size)
            self.canvas_legend.set_visible(self.chk_canvas_legend.isChecked())

        self._install_screenshot_overlay_hook()

    def set_viewer(self, viewer) -> None:
        """Assign or update the napari Viewer instance and bind overlays."""
        self.viewer = viewer
        self._init_overlays_and_hooks()

    def _install_screenshot_overlay_hook(self) -> None:
        """Hook napari's QtViewer._screenshot to composite QuPath-style overlays."""
        if not self.viewer:
            return
        qt_viewer = getattr(self.viewer.window, '_qt_viewer', None)
        if qt_viewer is None or getattr(qt_viewer, '_iris_screenshot_hooked', False):
            return

        orig_screenshot = qt_viewer._screenshot

        def _screenshot_with_overlays(
            flash: bool = True,
            size: tuple[int, int] | None = None,
            scale: float = 1.0,
            fit_to_data_extent: bool = False,
        ):
            raw_qimg = orig_screenshot(
                flash=flash,
                size=size,
                scale=scale,
                fit_to_data_extent=fit_to_data_extent,
            )
            include_sb = getattr(self, 'chk_scalebar_in_export', None) is None or self.chk_scalebar_in_export.isChecked()
            sb_enabled = getattr(self, 'chk_show_scalebar', None) is None or self.chk_show_scalebar.isChecked()
            has_sb = include_sb and sb_enabled and hasattr(self, 'custom_scale_bar') and self.custom_scale_bar and (not self.custom_scale_bar.isHidden())

            include_leg = getattr(self, 'chk_legend_in_export', None) is None or self.chk_legend_in_export.isChecked()
            leg_enabled = getattr(self, 'chk_canvas_legend', None) is None or self.chk_canvas_legend.isChecked()
            has_leg = include_leg and leg_enabled and hasattr(self, 'canvas_legend') and self.canvas_legend and (not self.canvas_legend.isHidden())

            if not has_sb and not has_leg:
                return raw_qimg

            try:
                import numpy as np
                import PIL.Image
                from napari._qt.qt_viewer import QImg2array
                from qtpy.QtGui import QImage

                raw_arr = QImg2array(raw_qimg).copy()
                canvas_pil = PIL.Image.fromarray(raw_arr)
                canvas_native = qt_viewer.canvas.native

                sx = raw_qimg.width() / max(1, canvas_native.width())
                sy = raw_qimg.height() / max(1, canvas_native.height())

                overlay_layer = PIL.Image.new("RGBA", canvas_pil.size, (0, 0, 0, 0))

                def _grab_scaled_overlay(overlay_widget):
                    qimg = overlay_widget.grab().toImage()
                    dpr_fn = getattr(qimg, "devicePixelRatioF", None) or getattr(
                        qimg, "devicePixelRatio", None
                    )
                    overlay_dpr = float(dpr_fn()) if callable(dpr_fn) else 1.0
                    if not (overlay_dpr > 0.0):
                        overlay_dpr = 1.0
                    arr = QImg2array(qimg).copy()
                    pil_img = PIL.Image.fromarray(arr)
                    rx = sx / overlay_dpr
                    ry = sy / overlay_dpr
                    if abs(rx - 1.0) > 1e-3 or abs(ry - 1.0) > 1e-3:
                        pil_img = pil_img.resize(
                            (
                                max(1, int(round(pil_img.width * rx))),
                                max(1, int(round(pil_img.height * ry))),
                            ),
                            PIL.Image.Resampling.LANCZOS,
                        )
                    return pil_img

                if has_leg:
                    flush_leg = getattr(self.canvas_legend, "flush_pending_refresh", None)
                    if callable(flush_leg):
                        flush_leg()
                    leg_pil = _grab_scaled_overlay(self.canvas_legend)
                    l_pos = self.canvas_legend.pos()
                    overlay_layer.paste(
                        leg_pil, (int(round(l_pos.x() * sx)), int(round(l_pos.y() * sy)))
                    )

                if has_sb:
                    flush_sb = getattr(self.custom_scale_bar, "flush_pending_update", None)
                    if callable(flush_sb):
                        flush_sb()
                    sb_pil = _grab_scaled_overlay(self.custom_scale_bar)
                    s_pos = self.custom_scale_bar.pos()
                    overlay_layer.paste(
                        sb_pil, (int(round(s_pos.x() * sx)), int(round(s_pos.y() * sy)))
                    )

                canvas_pil = PIL.Image.alpha_composite(canvas_pil, overlay_layer)
                final_arr = np.ascontiguousarray(np.array(canvas_pil))
                h, w, _ = final_arr.shape
                return QImage(final_arr.data, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()
            except Exception:
                return raw_qimg

        qt_viewer._screenshot = _screenshot_with_overlays
        qt_viewer._iris_screenshot_hooked = True

    def _on_canvas_preset_changed(self, text: str) -> None:
        """Handle canvas size preset selection."""
        preset_dims = {
            "800 × 800 px (Square)": (800, 800),
            "1000 × 1000 px (Square)": (1000, 1000),
            "1200 × 1200 px (Square)": (1200, 1200),
            "1600 × 1600 px (Square)": (1600, 1600),
            "1200 × 900 px (4:3)": (1200, 900),
            "1600 × 900 px (16:9)": (1600, 900),
        }
        if text == "Auto (Fit Window)":
            self._reset_canvas_size()
        elif text in preset_dims:
            w, h = preset_dims[text]
            self.spin_canvas_w.blockSignals(True)
            self.spin_canvas_h.blockSignals(True)
            self.spin_canvas_w.setValue(w)
            self.spin_canvas_h.setValue(h)
            self.spin_canvas_w.blockSignals(False)
            self.spin_canvas_h.blockSignals(False)
            self._set_canvas_fixed_size(w, h, label_suffix="")

    def _apply_canvas_size(self) -> None:
        """Apply custom width and height to canvas viewing window."""
        w = self.spin_canvas_w.value()
        h = self.spin_canvas_h.value()
        matched_idx = -1
        for i in range(self.combo_canvas_size.count()):
            t = self.combo_canvas_size.itemText(i)
            if f"{w} × {h}" in t:
                matched_idx = i
                break
        self.combo_canvas_size.blockSignals(True)
        if matched_idx != -1:
            self.combo_canvas_size.setCurrentIndex(matched_idx)
        else:
            self.combo_canvas_size.setCurrentText("Custom Size")
        self.combo_canvas_size.blockSignals(False)
        self._set_canvas_fixed_size(w, h, label_suffix=" (Custom)")

    def _set_canvas_fixed_size(self, w: int, h: int, label_suffix: str = "") -> None:
        """Lock the canvas native widget to exact pixel dimensions."""
        if not self.viewer:
            return
        qt_viewer = getattr(self.viewer.window, '_qt_viewer', None)
        if not qt_viewer or not hasattr(qt_viewer, 'canvas'):
            return
        canvas_native = qt_viewer.canvas.native
        canvas_native.setFixedSize(w, h)
        if hasattr(self, 'custom_scale_bar') and self.custom_scale_bar:
            self.custom_scale_bar._reposition()
        if hasattr(self, 'canvas_legend') and self.canvas_legend:
            self.canvas_legend._reposition()
        self.lbl_canvas_size_status.setText(f"Canvas: {w} × {h} px{label_suffix}")
        self.lbl_canvas_size_status.setStyleSheet(
            f"color: {COLOR_INFO}; font-size: 11px; font-weight: bold;"
        )

    def _reset_canvas_size(self) -> None:
        """Unlock canvas dimensions and allow it to fit the viewer window automatically."""
        self.combo_canvas_size.blockSignals(True)
        self.combo_canvas_size.setCurrentText("Auto (Fit Window)")
        self.combo_canvas_size.blockSignals(False)
        if not self.viewer:
            return
        qt_viewer = getattr(self.viewer.window, '_qt_viewer', None)
        if not qt_viewer or not hasattr(qt_viewer, 'canvas'):
            return
        canvas_native = qt_viewer.canvas.native
        canvas_native.setMinimumSize(0, 0)
        canvas_native.setMaximumSize(16777215, 16777215)
        canvas_native.setSizePolicy(qt_viewer.sizePolicy())
        parent_widget = canvas_native.parentWidget()
        if parent_widget and parent_widget.layout():
            parent_widget.layout().invalidate()
            parent_widget.layout().activate()
        if hasattr(self, 'custom_scale_bar') and self.custom_scale_bar:
            self.custom_scale_bar._reposition()
        if hasattr(self, 'canvas_legend') and self.canvas_legend:
            self.canvas_legend._reposition()
        self.lbl_canvas_size_status.setText("Canvas: Auto (Fit Window)")
        self.lbl_canvas_size_status.setStyleSheet(SECTION_SUBTITLE_STYLE)

    def _on_copy_canvas_clicked(self) -> None:
        """Copy currently visible canvas with scale bar to system clipboard."""
        if self.viewer:
            self.viewer.window.clipboard(canvas_only=True)

    def _on_save_canvas_clicked(self) -> None:
        """Open screenshot dialog to save canvas view with scale bar to file."""
        if not self.viewer:
            return
        qt_viewer = getattr(self.viewer.window, '_qt_viewer', None)
        if qt_viewer and hasattr(qt_viewer, '_screenshot_dialog'):
            qt_viewer._screenshot_dialog()
        else:
            self.viewer.window._screenshot_dialog()

    def _on_save_viewer_clicked(self) -> None:
        """Open screenshot dialog to save entire viewer window."""
        if self.viewer:
            self.viewer.window._screenshot_dialog()

    # System & Compute
    def _build_compute_group(self):
        box, layout = create_section_card("System & Compute", spacing=6)

        has_mps = False
        has_cuda = False
        cuda_name = ""
        try:
            import torch

            has_cuda = bool(torch.cuda.is_available())
            if has_cuda:
                cuda_name = str(torch.cuda.get_device_name(0) or "")
            mps_mod = getattr(getattr(torch, "backends", None), "mps", None)
            has_mps = bool(mps_mod is not None and mps_mod.is_available())
        except ImportError:
            pass

        self._has_cuda = has_cuda
        self._has_mps = has_mps

        self.lbl_sys_platform = QLabel(_format_system_platform())
        self.lbl_sys_platform.setStyleSheet(f"color: {COLOR_MUTED}; font-size: 11px;")
        self.lbl_sys_platform.setWordWrap(True)
        layout.addWidget(self.lbl_sys_platform)

        cpu_cores = os.cpu_count() or "Unknown"
        self.lbl_cpu = QLabel(f"CPU: {cpu_cores} Cores Available")
        self.lbl_cpu.setStyleSheet(f"color: {COLOR_MUTED}; font-size: 11px;")
        layout.addWidget(self.lbl_cpu)

        accel_text, accel_qss = resolve_accelerator_badge_spec(
            sys.platform, has_mps=has_mps, has_cuda=has_cuda, cuda_name=cuda_name
        )
        row_gpu = QHBoxLayout()
        row_gpu.setSpacing(6)
        lbl_gpu_prefix = QLabel("Accelerator:")
        lbl_gpu_prefix.setStyleSheet(f"color: {COLOR_MUTED}; font-size: 11px;")
        row_gpu.addWidget(lbl_gpu_prefix)

        self.lbl_gpu = QLabel(accel_text)
        self.lbl_gpu.setStyleSheet(accel_qss)
        row_gpu.addWidget(self.lbl_gpu)
        row_gpu.addStretch(1)
        layout.addLayout(row_gpu)

        row_dev = QHBoxLayout()
        row_dev.setSpacing(8)
        lbl_dev = QLabel("Compute Device:")
        lbl_dev.setStyleSheet(f"color: {COLOR_TEXT_HEADER}; font-size: 11px;")
        row_dev.addWidget(lbl_dev)

        self.combo_compute_device = QComboBox()
        configure_dark_combobox(self.combo_compute_device)
        self.combo_compute_device.addItem("Auto (Best Available)", "auto")
        if has_cuda:
            self.combo_compute_device.addItem("CUDA (GPU)", "cuda")
        if has_mps:
            self.combo_compute_device.addItem("MPS (Apple Silicon)", "mps")
        self.combo_compute_device.addItem("CPU", "cpu")
        self.combo_compute_device.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.combo_compute_device.currentIndexChanged.connect(self._on_compute_device_changed)
        row_dev.addWidget(self.combo_compute_device, 1)
        layout.addLayout(row_dev)

        self.main_layout.addWidget(box)

    def _on_lock_camera_toggled(self, locked: bool) -> None:
        state = bool(locked)
        self.viewLockToggled.emit(state)
        self.lockCameraChanged.emit(state)

    def _on_compute_device_changed(self, _index: int = -1) -> None:
        device = str(self.combo_compute_device.currentData() or "auto")
        os.environ["IRIS_COMPUTE_DEVICE"] = device
        self.computeDeviceChanged.emit(device)

    def set_compute_device(self, device: str, *, emit: bool = False) -> str:
        """Select the preferred compute device (``auto``, ``mps``, ``cuda``, or ``cpu``)."""
        raw = str(device or "auto").strip().lower()
        if raw.startswith("cuda"):
            norm = "cuda"
        elif raw.startswith("mps"):
            norm = "mps"
        elif raw == "cpu":
            norm = "cpu"
        else:
            norm = "auto"

        target_idx = 0
        for idx in range(self.combo_compute_device.count()):
            if str(self.combo_compute_device.itemData(idx) or "").lower() == norm:
                target_idx = idx
                break

        self.combo_compute_device.blockSignals(True)
        self.combo_compute_device.setCurrentIndex(target_idx)
        self.combo_compute_device.blockSignals(False)

        resolved = str(self.combo_compute_device.currentData() or "auto")
        os.environ["IRIS_COMPUTE_DEVICE"] = resolved
        if emit:
            self.computeDeviceChanged.emit(resolved)
        return resolved

    # Utilities
    def _add_divider(self, layout):
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setStyleSheet(
            f"color: {COLOR_CARD_BORDER}; background-color: {COLOR_CARD_BORDER}; "
            "max-height: 1px; margin: 4px 0;"
        )
        layout.addWidget(line)

    def on_col_change(self):
        """Signal handler for when the cell phenotype reference column changes."""
        self.colChanged.emit()

    def _on_load_dir_clicked(self):
        dir_path = QFileDialog.getExistingDirectory(self, "Select Image Directory")
        if dir_path:
            self.lbl_dir_path.setText(dir_path)
            self.lbl_dir_path.setStyleSheet(f"color: {COLOR_MUTED}; font-size: 11px;")
            self.loadDirectoryTriggered.emit(dir_path)

    def _on_load_file_clicked(self) -> None:
        fname, _ = QFileDialog.getOpenFileName(
            self,
            "Load Single Image",
            "",
            "TIFF Images (*.ome.tiff *.ome.tif *.qptiff *.tiff *.tif);;All Files (*)",
        )
        if fname:
            self.lbl_dir_path.setText(fname)
            self.lbl_dir_path.setStyleSheet(f"color: {COLOR_MUTED}; font-size: 11px;")
            self.fileSelected.emit(fname)

    def _on_load_marker_color_clicked(self):
        fname, _ = QFileDialog.getOpenFileName(self, "Load Marker Color", "", "Data Tables (*.csv *.xlsx)")
        if fname:
            self.loadChannelColorTriggered.emit(fname)

    def _on_load_celltype_color_clicked(self):
        fname, _ = QFileDialog.getOpenFileName(self, "Load Cell Type Color", "", "Data Tables (*.csv *.xlsx)")
        if fname:
            self.loadCellTypeColorTriggered.emit(fname)

    def _on_load_anno_clicked(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Annotation File", "", "Table files (*.csv *.xlsx *.h5ad);;All files (*)"
        )
        if path:
            self.lbl_annotation.setText(os.path.basename(path))
            self.loadAnnotationDataTriggered.emit(path)

    def _on_load_mask_clicked(self) -> None:
        fname, _ = QFileDialog.getOpenFileName(
            self,
            "Load Segmentation Mask",
            "",
            "Mask Files (*.tiff *.tif *.ome.tif *.ome.tiff);;All Files (*)",
        )
        if fname:
            self.loadExistingMaskTriggered.emit(fname)

    def _on_load_mask_dir_clicked(self) -> None:
        dir_path = QFileDialog.getExistingDirectory(self, "Select Mask Directory")
        if dir_path:
            self.loadMaskDirectoryTriggered.emit(dir_path)

    # Public API
    def is_scale_calibrated(self) -> bool:
        """Return whether physical micrometer scale calibration is currently active."""
        return bool(self._scale_calibrated)

    def _update_scale_unit_indicators(self) -> None:
        self.btn_reset_scale_px.setEnabled(self._scale_calibrated)

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        scale_edit = self.spin_scale.lineEdit() if hasattr(self, "spin_scale") else None
        if obj in (getattr(self, "spin_scale", None), scale_edit):
            etype = event.type()
            if etype == QEvent.FocusIn:
                self._scale_user_edited_text = False
                self._scale_return_pressed = False
                self._suppress_untouched_focus_out = False
            elif etype == QEvent.KeyPress:
                key = getattr(event, "key", lambda: None)()
                if key in (Qt.Key_Return, Qt.Key_Enter):
                    self._scale_return_pressed = True
            elif etype == QEvent.FocusOut:
                if (
                    not self._scale_calibrated
                    and not self._scale_user_edited_text
                    and not self._scale_return_pressed
                    and abs(float(self.spin_scale.value()) - 1.0) <= 1e-6
                ):
                    self._suppress_untouched_focus_out = True
                    try:
                        QTimer.singleShot(
                            0,
                            lambda: setattr(self, "_suppress_untouched_focus_out", False),
                        )
                    except RuntimeError:
                        pass
        return super().eventFilter(obj, event)

    def _commit_um_calibration(self, scale_val: float) -> None:
        """Activate calibrated µm mode for *scale_val* and broadcast scale signals."""
        resolved = float(scale_val)
        self._scale_calibrated = True
        self._update_scale_unit_indicators()
        if getattr(self, "custom_scale_bar", None) is not None:
            self.custom_scale_bar.set_physical_scale(resolved, calibrated=True)
        prev_act = self._user_scale_action
        self._user_scale_action = True
        try:
            self.scaleFactorChanged.emit(resolved)
            self.scaleCalibrationChanged.emit(resolved, True)
        finally:
            self._user_scale_action = prev_act

    def activate_um_calibration(self) -> None:
        """Activate calibrated micrometer mode at the current spin_scale factor."""
        if self._scale_calibrated:
            return
        self._commit_um_calibration(float(self.spin_scale.value()))

    def _on_scale_changed(self, val: float) -> None:
        """Handle manual scale spinbox edits by activating calibrated µm mode."""
        self._commit_um_calibration(float(val))

    def _on_scale_editing_finished(self) -> None:
        """Activate calibrated µm mode when user confirms a scale entry (including 1.0)."""
        if getattr(self, "_suppress_scale_editing_finished", False):
            return
        if getattr(self, "_suppress_untouched_focus_out", False):
            self._suppress_untouched_focus_out = False
            return
        self._scale_user_edited_text = False
        self._scale_return_pressed = False
        if not self._scale_calibrated:
            self.activate_um_calibration()

    def get_scale_bar_position(self) -> str:
        """Return normalized snake_case scale bar position key."""
        norm = _normalize_sb_pos_key(
            self.combo_sb_pos.currentData() or self.combo_sb_pos.currentText()
        )
        return norm or "bottom_left"

    def _on_coord_units_changed(self, _index: int = 0) -> None:
        unit_val = str(self.combo_coord_units.currentData() or "auto")
        self.coordinateUnitsChanged.emit(unit_val)

    def get_coordinate_units(self) -> str:
        """Return active annotation coordinate unit preference ('auto', 'px', or 'um')."""
        return str(self.combo_coord_units.currentData() or "auto")

    def set_coordinate_units(
        self, units: Optional[str], *, emit: bool = False
    ) -> str:
        """Programmatically set the coordinate unit selector ('auto', 'px', or 'um')."""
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
        comp = getattr(self, "comparison_widget", None)
        if comp is not None and hasattr(comp, "set_coordinate_units"):
            comp.set_coordinate_units(norm, emit=False)
        if emit:
            self.coordinateUnitsChanged.emit(norm)
        return norm

    def set_scale_calibration(
        self,
        scale_factor: float,
        calibrated: bool,
        *,
        emit: bool = False,
    ) -> None:
        """Programmatically set scale factor and calibration mode."""
        is_cal = bool(calibrated)
        if not is_cal:
            val = 1.0
        else:
            try:
                val = float(scale_factor)
            except (TypeError, ValueError):
                val = 1.0
            if not math.isfinite(val) or val <= 0.0:
                val = 1.0

        self._suppress_scale_editing_finished = True
        try:
            self._scale_calibrated = is_cal
            self.spin_scale.blockSignals(True)
            try:
                self.spin_scale.setValue(val)
                if self.spin_scale.hasFocus():
                    self.spin_scale.clearFocus()
            finally:
                self.spin_scale.blockSignals(False)
        finally:
            self._suppress_scale_editing_finished = False

        resolved_val = float(self.spin_scale.value())
        self._update_scale_unit_indicators()
        if getattr(self, "custom_scale_bar", None) is not None:
            self.custom_scale_bar.set_physical_scale(
                resolved_val,
                calibrated=self._scale_calibrated,
            )
        if emit:
            self.scaleFactorChanged.emit(resolved_val)
            self.scaleCalibrationChanged.emit(resolved_val, self._scale_calibrated)

    def reset_scale_to_px(self) -> None:
        """Reset spatial calibration back to uncalibrated pixel units (px)."""
        prev_act = self._user_scale_action
        self._user_scale_action = True
        try:
            self.set_scale_calibration(1.0, False, emit=True)
        finally:
            self._user_scale_action = prev_act

    def export_ui_state(self) -> dict:
        """Export scale bar, on-canvas legend, canvas size, quick curation, and export settings."""
        leg_state = (
            self.canvas_legend.export_ui_state()
            if self.canvas_legend is not None and hasattr(self.canvas_legend, "export_ui_state")
            else {}
        )
        return {
            "show_scalebar": bool(self.chk_show_scalebar.isChecked()),
            "scalebar_in_export": bool(self.chk_scalebar_in_export.isChecked()),
            "show_scalebar_text": bool(self.chk_show_scalebar_text.isChecked()),
            "sb_position": self.get_scale_bar_position(),
            "sb_opacity": float(self.spin_sb_opacity.value()),
            "sb_size": int(self.spin_sb_size.value()),
            "sb_thickness": int(self.spin_sb_thick.value()),
            "show_canvas_legend": bool(self.chk_canvas_legend.isChecked()),
            "legend_in_export": bool(self.chk_legend_in_export.isChecked()),
            "legend_opacity": float(self.spin_legend_opacity.value()),
            "legend_font_size": int(self.spin_legend_font.value()),
            "legend_custom_pos": leg_state.get("custom_pos"),
            "canvas_size_preset": str(self.combo_canvas_size.currentText()),
            "canvas_w": int(self.spin_canvas_w.value()),
            "canvas_h": int(self.spin_canvas_h.value()),
            "quick_curate_enabled": bool(self.chk_quick_curate.isChecked()),
            "quick_curate_type": str(self.combo_quick_type.currentText()),
            "export_format": str(self.combo_export_format.currentData() or ""),
        }

    def apply_ui_state(self, cfg: dict) -> None:
        """Restore scale bar, on-canvas legend, canvas size, quick curation, and export settings."""
        if not isinstance(cfg, dict):
            return
        if "show_scalebar" in cfg:
            self.chk_show_scalebar.setChecked(bool(cfg["show_scalebar"]))
        if "scalebar_in_export" in cfg:
            self.chk_scalebar_in_export.setChecked(bool(cfg["scalebar_in_export"]))
        if "show_scalebar_text" in cfg:
            self.chk_show_scalebar_text.setChecked(bool(cfg["show_scalebar_text"]))
        if "sb_position" in cfg and cfg["sb_position"]:
            sb_pos = str(cfg["sb_position"])
            idx_sb = self.combo_sb_pos.findData(_normalize_sb_pos_key(sb_pos))
            if idx_sb < 0:
                idx_sb = self.combo_sb_pos.findText(sb_pos)
            if idx_sb >= 0:
                self.combo_sb_pos.setCurrentIndex(idx_sb)
        if "sb_opacity" in cfg and cfg["sb_opacity"] is not None:
            self.spin_sb_opacity.setValue(float(cfg["sb_opacity"]))
        if "sb_size" in cfg and cfg["sb_size"] is not None:
            self.spin_sb_size.setValue(int(cfg["sb_size"]))
        if "sb_thickness" in cfg and cfg["sb_thickness"] is not None:
            self.spin_sb_thick.setValue(int(cfg["sb_thickness"]))

        if "show_canvas_legend" in cfg:
            self.chk_canvas_legend.setChecked(bool(cfg["show_canvas_legend"]))
        if "legend_in_export" in cfg:
            self.chk_legend_in_export.setChecked(bool(cfg["legend_in_export"]))
        if "legend_opacity" in cfg and cfg["legend_opacity"] is not None:
            self.spin_legend_opacity.setValue(float(cfg["legend_opacity"]))
        if "legend_font_size" in cfg and cfg["legend_font_size"] is not None:
            self.spin_legend_font.setValue(int(cfg["legend_font_size"]))
        if self.canvas_legend is not None and hasattr(self.canvas_legend, "apply_ui_state"):
            self.canvas_legend.apply_ui_state(
                {
                    "opacity": float(self.spin_legend_opacity.value()),
                    "font_size": int(self.spin_legend_font.value()),
                    "custom_pos": cfg.get("legend_custom_pos"),
                }
            )

        if "canvas_w" in cfg and cfg["canvas_w"] is not None:
            self.spin_canvas_w.setValue(int(cfg["canvas_w"]))
        if "canvas_h" in cfg and cfg["canvas_h"] is not None:
            self.spin_canvas_h.setValue(int(cfg["canvas_h"]))
        preset = str(cfg.get("canvas_size_preset") or "").strip()
        if preset == "Custom Size":
            self._apply_canvas_size()
        elif preset and self.combo_canvas_size.findText(preset) >= 0:
            self.combo_canvas_size.setCurrentText(preset)

        if "quick_curate_enabled" in cfg:
            self.chk_quick_curate.setChecked(bool(cfg["quick_curate_enabled"]))
        q_type = str(cfg.get("quick_curate_type") or "").strip()
        if q_type:
            q_idx = self.combo_quick_type.findText(q_type)
            if q_idx >= 0:
                self.combo_quick_type.setCurrentIndex(q_idx)

        if "export_format" in cfg:
            fmt_val = str(cfg.get("export_format") or "")
            f_idx = self.combo_export_format.findData(fmt_val)
            if f_idx >= 0:
                self.combo_export_format.setCurrentIndex(f_idx)

    def update_sample_list(self, sample_names: List[str]):
        """Populate the sample selector dropdown."""
        self.combo_sample.blockSignals(True)
        self.combo_sample.clear()
        self.combo_sample.addItems(sample_names)
        self.combo_sample.blockSignals(False)
