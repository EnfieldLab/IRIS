"""
IRIS-Viewer Artifact QC & Region Exclusion Panel Widget
Provides interactive tissue/artifact region annotation tools, multi-scale
pixel classifier training/persistence, and downstream exclusion controls.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from qtpy.QtCore import Qt, Signal
from qtpy.QtGui import QColor, QIcon, QPixmap
from qtpy.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from iris_common.widgets.sample_scope import SCOPE_ACTIVE, SampleScopeBar
from iris_common.widgets.theme import COLOR_WARNING, configure_dark_comboboxes
from iris_viewer.engine.artifact_qc import (
    CUSTOM_COMPARTMENT_PALETTE,
    LEGACY_QC_CLASS_ALIASES,
    QC_CLASS_COLORS,
    QC_CLASS_VALID,
    RegionClassSpec,
    coerce_region_classes,
    default_region_classes,
    normalize_qc_class_name,
)
from iris_viewer.widgets.segmentation_pipeline_builder import MultiSelectButton
from iris_viewer.widgets.styles import (
    BUTTON_CTA,
    BUTTON_DANGER,
    BUTTON_PRIMARY,
    BUTTON_SECONDARY,
    COLOR_CARD_BG,
    COLOR_CARD_BORDER,
    COLOR_DANGER,
    COLOR_INFO,
    COLOR_INPUT_BG,
    COLOR_INPUT_BORDER,
    COLOR_PRIMARY,
    COLOR_TEXT_HEADER,
    CONFIDENCE_HIGH_COLOR,
    SECTION_SUBTITLE_STYLE,
    SHARED_DARK_THEME,
    create_section_card,
)

_DOWNSAMPLE_OPTIONS: Dict[str, int] = {
    "2x (Fine)": 2,
    "4x (Balanced)": 4,
    "8x (Fast WSI)": 8,
}


def _make_swatch_icon(hex_color: str, size: int = 12) -> QIcon:
    """Create a solid colored square icon for class buttons."""
    pix = QPixmap(size, size)
    pix.fill(QColor(hex_color))
    return QIcon(pix)


def _class_btn_style(hex_color: str, active: bool) -> str:
    """Return spaced QSS styling for a QC annotation class toggle button."""
    if active:
        return (
            f"QPushButton {{ background-color: #2A3342; color: #FFFFFF; font-weight: bold; "
            f"border: 2px solid {hex_color}; border-radius: 4px; padding: 4px 8px; "
            f"text-align: left; font-size: 11px; }} "
            f"QPushButton:hover {{ background-color: #323D4F; }}"
        )
    return (
        f"QPushButton {{ background-color: {COLOR_CARD_BG}; color: {COLOR_TEXT_HEADER}; font-weight: bold; "
        f"border: 1px solid {COLOR_CARD_BORDER}; border-radius: 4px; padding: 4px 8px; "
        f"text-align: left; font-size: 11px; }} "
        f"QPushButton:hover {{ border: 1px solid {hex_color}; color: #FFFFFF; }}"
    )


def _tool_btn_style(active: bool) -> str:
    """Return spaced QSS styling for Napari Shapes tool mode buttons."""
    if active:
        return (
            f"QPushButton {{ background-color: {COLOR_PRIMARY}; color: #FFFFFF; font-weight: bold; "
            "border: 1px solid #5B9BD5; border-radius: 4px; padding: 4px 8px; font-size: 11px; } "
            "QPushButton:hover { background-color: #457BB2; }"
        )
    return (
        f"QPushButton {{ background-color: {COLOR_INPUT_BG}; color: {COLOR_TEXT_HEADER}; font-weight: bold; "
        f"border: 1px solid {COLOR_INPUT_BORDER}; border-radius: 4px; padding: 4px 8px; font-size: 11px; }} "
        "QPushButton:hover { background-color: #343A48; color: #FFFFFF; }"
    )


def _swatch_btn_style(hex_color: str) -> str:
    """Return spaced QSS styling for a compact 20x20 class color swatch button."""
    return (
        f"QPushButton {{ background-color: {hex_color}; border: 1px solid #C8D0DC; "
        f"border-radius: 3px; padding: 0px; }} "
        f"QPushButton:hover {{ border: 1px solid #FFFFFF; }}"
    )


def _delete_cls_btn_style() -> str:
    """Return spaced QSS styling for a compact 20x20 custom-class delete button."""
    return (
        "QPushButton { background-color: #3B2326; color: #FF8A80; "
        "border: 1px solid #6E3B40; border-radius: 3px; padding: 0px; "
        "font-weight: bold; font-size: 10px; } "
        "QPushButton:hover { background-color: #5C2B30; color: #FFFFFF; }"
    )


class ArtifactQCPanelWidget(QWidget):
    """Dock sub-panel for Artifact QC annotation, classifier training, and exclusion."""

    annotationToolRequested = Signal(str, str)  # tool_mode, qc_class
    deleteSelectedAnnotationsRequested = Signal()
    clearAnnotationsRequested = Signal()
    applyManualExclusionsRequested = Signal()
    trainClassifierRequested = Signal(dict)
    saveClassifierRequested = Signal()
    loadClassifierRequested = Signal()
    predictExclusionsRequested = Signal(dict)
    clearExclusionMaskRequested = Signal()
    applyExclusionToggled = Signal(bool)
    regionClassesChanged = Signal(list)
    saveAnnotationsRequested = Signal()
    loadAnnotationsRequested = Signal()
    cancelRequested = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._cancel_requested: bool = False
        self.setStyleSheet(SHARED_DARK_THEME)
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._markers: List[str] = []
        self._scale_factor: float = 1.0
        self._scale_calibrated: bool = False
        self._region_classes: List[RegionClassSpec] = default_region_classes()
        self._active_qc_class: str = (
            "Artifact/Fold/Bubble"
            if any(s.name == "Artifact/Fold/Bubble" for s in self._region_classes)
            else (self._region_classes[0].name if self._region_classes else QC_CLASS_VALID)
        )
        self._active_tool_mode: str = "add_polygon"
        self._syncing_prob: bool = False

        self.class_buttons: Dict[str, QPushButton] = {}
        self.class_color_buttons: Dict[str, QPushButton] = {}
        self.class_excl_checkboxes: Dict[str, QCheckBox] = {}
        self.class_delete_buttons: Dict[str, QPushButton] = {}
        self._class_row_widgets: List[QWidget] = []
        self.tool_buttons: Dict[str, QPushButton] = {}

        self._build_ui()

    def _build_ui(self) -> None:
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QFrame.NoFrame)
        self.scroll_area.setMinimumWidth(0)

        self.content_widget = QWidget()
        self.content_widget.setMinimumWidth(0)
        self.main_layout = QVBoxLayout(self.content_widget)
        self.main_layout.setContentsMargins(0, 4, 0, 0)
        self.main_layout.setSpacing(10)

        self.scroll_area.setWidget(self.content_widget)

        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.addWidget(self.scroll_area)

        self._build_annotation_card()
        self._build_training_card()
        self._build_prediction_card()
        self.main_layout.addStretch()
        configure_dark_comboboxes(self)

    @property
    def cancel_requested(self) -> bool:
        return self._cancel_requested

    @cancel_requested.setter
    def cancel_requested(self, value: bool) -> None:
        self._cancel_requested = bool(value)

    def _build_annotation_card(self) -> None:
        card, gl = create_section_card(
            "Region Annotation",
            "Annotate tissue compartments and artifact regions for manual application or training.",
        )

        self.classes_list_container = QWidget()
        self.classes_list_container.setMinimumWidth(0)
        self.classes_list_container.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Preferred
        )
        self.classes_list_layout = QVBoxLayout(self.classes_list_container)
        self.classes_list_layout.setContentsMargins(0, 0, 0, 0)
        self.classes_list_layout.setSpacing(4)
        gl.addWidget(self.classes_list_container)
        self._rebuild_class_buttons()

        add_cls_row = QHBoxLayout()
        add_cls_row.setSpacing(4)
        self.txt_new_class_name = QLineEdit()
        self.txt_new_class_name.setPlaceholderText("New class (e.g. Tumor, Stroma)")
        self.txt_new_class_name.setMinimumWidth(0)
        self.txt_new_class_name.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.txt_new_class_name.returnPressed.connect(self._on_add_custom_class_clicked)
        add_cls_row.addWidget(self.txt_new_class_name, stretch=1)

        self.chk_new_class_excluded = QCheckBox("Exclude")
        self.chk_new_class_excluded.setMinimumWidth(0)
        self.chk_new_class_excluded.setToolTip(
            "Exclude regions of this custom class from segmentation and viable tissue area"
        )
        add_cls_row.addWidget(self.chk_new_class_excluded)

        self.btn_add_class = QPushButton("+ Add")
        self.btn_add_class.setMinimumHeight(24)
        self.btn_add_class.setMinimumWidth(0)
        self.btn_add_class.setStyleSheet(BUTTON_SECONDARY)
        self.btn_add_class.clicked.connect(self._on_add_custom_class_clicked)
        add_cls_row.addWidget(self.btn_add_class)
        gl.addLayout(add_cls_row)

        tool_grid = QGridLayout()
        tool_grid.setSpacing(6)

        self.btn_tool_polygon = QPushButton("Draw Polygon")
        self.btn_tool_lasso = QPushButton("Freehand Lasso")
        self.btn_tool_rect = QPushButton("Draw Rectangle")
        self.btn_tool_select = QPushButton("Select / Edit")
        self.btn_delete_selected = QPushButton("Delete Selected")
        self.btn_clear_annotations = QPushButton("Clear Annotations")

        mode_specs = [
            ("add_polygon", self.btn_tool_polygon, 0, 0),
            ("add_polygon_lasso", self.btn_tool_lasso, 0, 1),
            ("add_rectangle", self.btn_tool_rect, 1, 0),
            ("select", self.btn_tool_select, 1, 1),
        ]
        for mode, btn, r, c in mode_specs:
            btn.setCheckable(True)
            btn.setMinimumHeight(26)
            btn.setMinimumWidth(0)
            btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            is_active = mode == self._active_tool_mode
            btn.setChecked(is_active)
            btn.setStyleSheet(_tool_btn_style(is_active))
            btn.clicked.connect(lambda _chk, m=mode: self._on_tool_clicked(m))
            self.tool_buttons[mode] = btn
            tool_grid.addWidget(btn, r, c)

        self.btn_delete_selected.setMinimumHeight(26)
        self.btn_delete_selected.setMinimumWidth(0)
        self.btn_delete_selected.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.btn_delete_selected.setStyleSheet(BUTTON_SECONDARY)
        self.btn_delete_selected.clicked.connect(
            lambda: self.deleteSelectedAnnotationsRequested.emit()
        )
        tool_grid.addWidget(self.btn_delete_selected, 2, 0)

        self.btn_clear_annotations.setMinimumHeight(26)
        self.btn_clear_annotations.setMinimumWidth(0)
        self.btn_clear_annotations.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.btn_clear_annotations.setStyleSheet(BUTTON_DANGER)
        self.btn_clear_annotations.clicked.connect(
            lambda: self.clearAnnotationsRequested.emit()
        )
        tool_grid.addWidget(self.btn_clear_annotations, 2, 1)
        gl.addLayout(tool_grid)

        ann_io_row = QHBoxLayout()
        ann_io_row.setSpacing(6)
        self.btn_save_annotations = QPushButton("Save Annotations")
        self.btn_save_annotations.setMinimumHeight(26)
        self.btn_save_annotations.setMinimumWidth(0)
        self.btn_save_annotations.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.btn_save_annotations.setStyleSheet(BUTTON_SECONDARY)
        self.btn_save_annotations.clicked.connect(
            lambda: self.saveAnnotationsRequested.emit()
        )

        self.btn_load_annotations = QPushButton("Load Annotations")
        self.btn_load_annotations.setMinimumHeight(26)
        self.btn_load_annotations.setMinimumWidth(0)
        self.btn_load_annotations.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.btn_load_annotations.setStyleSheet(BUTTON_SECONDARY)
        self.btn_load_annotations.clicked.connect(
            lambda: self.loadAnnotationsRequested.emit()
        )
        ann_io_row.addWidget(self.btn_save_annotations)
        ann_io_row.addWidget(self.btn_load_annotations)
        gl.addLayout(ann_io_row)

        self.lbl_annotation_summary = QLabel("Annotations: 0 regions (0 samples)")
        self.lbl_annotation_summary.setStyleSheet(SECTION_SUBTITLE_STYLE)
        self.lbl_annotation_summary.setWordWrap(True)
        self.lbl_annotation_summary.setMinimumWidth(0)
        gl.addWidget(self.lbl_annotation_summary)

        self.btn_apply_manual_only = QPushButton("Apply Drawn Regions & Exclusions")
        self.btn_apply_manual_only.setMinimumHeight(28)
        self.btn_apply_manual_only.setMinimumWidth(0)
        self.btn_apply_manual_only.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.btn_apply_manual_only.setStyleSheet(BUTTON_SECONDARY)
        self.btn_apply_manual_only.clicked.connect(
            lambda: self.applyManualExclusionsRequested.emit()
        )
        gl.addWidget(self.btn_apply_manual_only)

        self.main_layout.addWidget(card)

    def _build_training_card(self) -> None:
        card, gl = create_section_card(
            "Classifier Training",
            "Train a multi-scale pixel classifier across drawn sample annotations.",
        )

        row_clf = QHBoxLayout()
        row_clf.setSpacing(8)
        row_clf.addWidget(QLabel("Classifier:"))
        self.lbl_classifier_model = QLabel("Random Forest (Multi-Scale OOB)")
        self.lbl_classifier_model.setToolTip(
            "Multi-scale Random Forest pixel classifier evaluated using Out-Of-Bag (OOB) "
            "internal bootstrap validation accuracy."
        )
        self.lbl_classifier_model.setStyleSheet(
            f"color: {COLOR_TEXT_HEADER}; font-weight: bold; font-size: 11px; "
            "background-color: transparent;"
        )
        self.lbl_classifier_model.setWordWrap(True)
        self.lbl_classifier_model.setMinimumWidth(0)
        row_clf.addWidget(self.lbl_classifier_model, stretch=1)
        self.combo_classifier = QComboBox()
        self.combo_classifier.addItems(["Random Forest"])
        self.combo_classifier.setVisible(False)
        row_clf.addWidget(self.combo_classifier)
        gl.addLayout(row_clf)

        row_ch = QHBoxLayout()
        row_ch.setSpacing(8)
        row_ch.addWidget(QLabel("Channels:"))
        self.combo_channels = MultiSelectButton()
        row_ch.addWidget(self.combo_channels, stretch=1)
        gl.addLayout(row_ch)

        row_ds = QHBoxLayout()
        row_ds.setSpacing(8)
        row_ds.addWidget(QLabel("Downsample:"))
        self.combo_downsample = QComboBox()
        self.combo_downsample.setMinimumWidth(0)
        self.combo_downsample.addItems(list(_DOWNSAMPLE_OPTIONS.keys()))
        self.combo_downsample.setCurrentText("4x (Balanced)")
        row_ds.addWidget(self.combo_downsample, stretch=1)
        gl.addLayout(row_ds)

        self.btn_train_classifier = QPushButton("Train Classifier")
        self.btn_train_classifier.setMinimumHeight(28)
        self.btn_train_classifier.setMinimumWidth(0)
        self.btn_train_classifier.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.btn_train_classifier.setStyleSheet(BUTTON_CTA)
        self.btn_train_classifier.clicked.connect(
            lambda: self.trainClassifierRequested.emit(self.get_training_config())
        )
        gl.addWidget(self.btn_train_classifier)

        io_row = QHBoxLayout()
        io_row.setSpacing(6)
        self.btn_save_classifier = QPushButton("Save Model")
        self.btn_save_classifier.setMinimumHeight(26)
        self.btn_save_classifier.setMinimumWidth(0)
        self.btn_save_classifier.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.btn_save_classifier.setStyleSheet(BUTTON_SECONDARY)
        self.btn_save_classifier.clicked.connect(
            lambda: self.saveClassifierRequested.emit()
        )

        self.btn_load_classifier = QPushButton("Load Model")
        self.btn_load_classifier.setMinimumHeight(26)
        self.btn_load_classifier.setMinimumWidth(0)
        self.btn_load_classifier.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.btn_load_classifier.setStyleSheet(BUTTON_SECONDARY)
        self.btn_load_classifier.clicked.connect(
            lambda: self.loadClassifierRequested.emit()
        )
        io_row.addWidget(self.btn_save_classifier)
        io_row.addWidget(self.btn_load_classifier)
        gl.addLayout(io_row)

        self.lbl_classifier_status = QLabel("Model: Not trained")
        self.lbl_classifier_status.setStyleSheet(SECTION_SUBTITLE_STYLE)
        self.lbl_classifier_status.setWordWrap(True)
        self.lbl_classifier_status.setMinimumWidth(0)
        gl.addWidget(self.lbl_classifier_status)

        self.main_layout.addWidget(card)

    def _build_prediction_card(self) -> None:
        card, gl = create_section_card(
            "Prediction & Downstream Exclusion",
            "Predict tissue compartments and artifact exclusion masks for segmentation and area QC.",
        )

        row_prob = QHBoxLayout()
        row_prob.setSpacing(6)
        row_prob.addWidget(QLabel("Prob Threshold:"))
        self.slider_prob_threshold = QSlider(Qt.Horizontal)
        self.slider_prob_threshold.setMinimumWidth(40)
        self.slider_prob_threshold.setRange(5, 95)
        self.slider_prob_threshold.setValue(55)
        self.slider_prob_threshold.valueChanged.connect(self._on_prob_slider_changed)
        row_prob.addWidget(self.slider_prob_threshold, stretch=1)

        self.spin_prob_threshold = QDoubleSpinBox()
        self.spin_prob_threshold.setRange(0.05, 0.95)
        self.spin_prob_threshold.setDecimals(2)
        self.spin_prob_threshold.setSingleStep(0.05)
        self.spin_prob_threshold.setValue(0.55)
        self.spin_prob_threshold.setKeyboardTracking(False)
        self.spin_prob_threshold.setFixedWidth(70)
        self.spin_prob_threshold.valueChanged.connect(self._on_prob_spin_changed)
        row_prob.addWidget(self.spin_prob_threshold)
        gl.addLayout(row_prob)

        row_area = QHBoxLayout()
        row_area.setSpacing(6)
        self.lbl_min_area = QLabel("Min Area (px²):")
        row_area.addWidget(self.lbl_min_area)
        self.spin_min_area = QDoubleSpinBox()
        self.spin_min_area.setDecimals(0)
        self.spin_min_area.setRange(0.0, 1e8)
        self.spin_min_area.setSingleStep(50.0)
        self.spin_min_area.setValue(200.0)
        self.spin_min_area.setFixedWidth(104)
        row_area.addWidget(self.spin_min_area)
        row_area.addStretch()
        gl.addLayout(row_area)

        self.sample_scope_bar = SampleScopeBar(
            default_mode=SCOPE_ACTIVE,
            label="Sample Scope:",
            compact=True,
        )
        self.sample_scope_bar.setMinimumWidth(0)
        gl.addWidget(self.sample_scope_bar)

        act_row = QHBoxLayout()
        act_row.setSpacing(6)
        self.btn_predict_exclusions = QPushButton("Predict Regions & Exclusions")
        self.btn_predict_exclusions.setMinimumHeight(28)
        self.btn_predict_exclusions.setMinimumWidth(0)
        self.btn_predict_exclusions.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.btn_predict_exclusions.setStyleSheet(BUTTON_PRIMARY)
        self.btn_predict_exclusions.clicked.connect(
            lambda: self.predictExclusionsRequested.emit(self.get_prediction_config())
        )

        self.btn_clear_exclusion = QPushButton("Clear Exclusion")
        self.btn_clear_exclusion.setMinimumHeight(28)
        self.btn_clear_exclusion.setMinimumWidth(0)
        self.btn_clear_exclusion.setStyleSheet(BUTTON_DANGER)
        self.btn_clear_exclusion.clicked.connect(
            lambda: self.clearExclusionMaskRequested.emit()
        )
        act_row.addWidget(self.btn_predict_exclusions, stretch=1)
        act_row.addWidget(self.btn_clear_exclusion)
        gl.addLayout(act_row)

        prog_row = QHBoxLayout()
        prog_row.setSpacing(6)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.hide()
        prog_row.addWidget(self.progress_bar, stretch=1)

        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setMinimumHeight(26)
        self.btn_cancel.setStyleSheet(BUTTON_DANGER)
        self.btn_cancel.clicked.connect(self._on_cancel_clicked)
        self.btn_cancel.hide()
        prog_row.addWidget(self.btn_cancel)
        gl.addLayout(prog_row)

        self.chk_apply_exclusion = QCheckBox(
            "Exclude Regions in Segmentation & Tissue Area"
        )
        self.chk_apply_exclusion.setMinimumWidth(0)
        self.chk_apply_exclusion.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.chk_apply_exclusion.setChecked(True)
        self.chk_apply_exclusion.toggled.connect(
            lambda checked: self.applyExclusionToggled.emit(bool(checked))
        )
        gl.addWidget(self.chk_apply_exclusion)

        self.lbl_regions_summary = QLabel("Annotated Regions: None")
        self.lbl_regions_summary.setStyleSheet(SECTION_SUBTITLE_STYLE)
        self.lbl_regions_summary.setWordWrap(True)
        self.lbl_regions_summary.setMinimumWidth(0)
        gl.addWidget(self.lbl_regions_summary)

        self.lbl_exclusion_summary = QLabel("Exclusion: None active")
        self.lbl_exclusion_summary.setStyleSheet(SECTION_SUBTITLE_STYLE)
        self.lbl_exclusion_summary.setWordWrap(True)
        self.lbl_exclusion_summary.setMinimumWidth(0)
        gl.addWidget(self.lbl_exclusion_summary)

        self.main_layout.addWidget(card)

    # Region class list construction & management

    def _clear_class_rows(self) -> None:
        while self.classes_list_layout.count():
            item = self.classes_list_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        self.class_buttons.clear()
        self.class_color_buttons.clear()
        self.class_excl_checkboxes.clear()
        self.class_delete_buttons.clear()
        self._class_row_widgets.clear()

    def _rebuild_class_buttons(self) -> None:
        """Rebuild the dynamic region class rows from ``self._region_classes``."""
        self._clear_class_rows()
        valid_names = [spec.name for spec in self._region_classes]
        if self._active_qc_class not in valid_names:
            if "Artifact/Fold/Bubble" in valid_names:
                self._active_qc_class = "Artifact/Fold/Bubble"
            elif valid_names:
                self._active_qc_class = valid_names[0]

        for spec in self._region_classes:
            row_w = QWidget()
            row_w.setMinimumWidth(0)
            row_w.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            row_l = QHBoxLayout(row_w)
            row_l.setContentsMargins(0, 0, 0, 0)
            row_l.setSpacing(4)

            is_active = spec.name == self._active_qc_class
            btn = QPushButton(spec.name)
            btn.setCheckable(True)
            btn.setMinimumHeight(26)
            btn.setMinimumWidth(0)
            btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            btn.setIcon(_make_swatch_icon(spec.color))
            btn.setChecked(is_active)
            btn.setStyleSheet(_class_btn_style(spec.color, is_active))
            btn.setToolTip(
                f"{spec.name} ({'Excluded' if spec.is_excluded else 'Tissue Compartment'})"
            )
            btn.clicked.connect(
                lambda _checked=False, name=spec.name: self._on_class_clicked(name)
            )
            row_l.addWidget(btn, stretch=1)
            self.class_buttons[spec.name] = btn

            color_btn = QPushButton()
            color_btn.setFixedSize(20, 20)
            color_btn.setCursor(Qt.PointingHandCursor)
            color_btn.setToolTip(f"Change color for '{spec.name}'")
            color_btn.setStyleSheet(_swatch_btn_style(spec.color))
            color_btn.clicked.connect(
                lambda _checked=False, name=spec.name: self._on_pick_class_color(name)
            )
            row_l.addWidget(color_btn)
            self.class_color_buttons[spec.name] = color_btn

            if spec.builtin:
                badge_txt = "[Excl]" if spec.is_excluded else "[Incl]"
                badge_color = COLOR_DANGER if spec.is_excluded else CONFIDENCE_HIGH_COLOR
                lbl_badge = QLabel(badge_txt)
                lbl_badge.setStyleSheet(
                    f"color: {badge_color}; font-size: 10px; font-weight: bold; "
                    "padding: 1px 4px; background-color: transparent;"
                )
                lbl_badge.setToolTip(
                    f"Built-in class '{spec.name}' is excluded from segmentation and viable tissue area."
                    if spec.is_excluded
                    else f"Built-in class '{spec.name}' is included as viable tissue."
                )
                row_l.addWidget(lbl_badge)
            else:
                chk_excl = QCheckBox("Excl")
                chk_excl.setMinimumWidth(0)
                chk_excl.setChecked(bool(spec.is_excluded))
                chk_excl.setStyleSheet(
                    f"QCheckBox {{ font-size: 11px; color: {COLOR_TEXT_HEADER}; }}"
                )
                chk_excl.setToolTip(
                    f"Exclude '{spec.name}' regions from segmentation and viable tissue area"
                )
                chk_excl.toggled.connect(
                    lambda checked, name=spec.name: self.set_class_excluded(
                        name, bool(checked), emit=True
                    )
                )
                row_l.addWidget(chk_excl)
                self.class_excl_checkboxes[spec.name] = chk_excl

                btn_del = QPushButton("X")
                btn_del.setFixedSize(20, 20)
                btn_del.setCursor(Qt.PointingHandCursor)
                btn_del.setToolTip(f"Remove custom class '{spec.name}'")
                btn_del.setStyleSheet(_delete_cls_btn_style())
                btn_del.clicked.connect(
                    lambda _checked=False, name=spec.name: self.remove_custom_class(
                        name, emit=True
                    )
                )
                row_l.addWidget(btn_del)
                self.class_delete_buttons[spec.name] = btn_del

            self.classes_list_layout.addWidget(row_w)
            self._class_row_widgets.append(row_w)

    def _find_class_spec(self, name: str) -> Optional[RegionClassSpec]:
        for spec in self._region_classes:
            if spec.name == name:
                return spec
        return None

    def _on_pick_class_color(self, name: str) -> None:
        spec = self._find_class_spec(name)
        cur_color = QColor(spec.color) if spec is not None else QColor("#FFFFFF")
        chosen = QColorDialog.getColor(
            cur_color, self, f"Select Class Color: {name}"
        )
        if chosen.isValid():
            self.set_class_color(name, chosen.name(), emit=True)

    def _on_add_custom_class_clicked(self) -> None:
        raw_name = self.txt_new_class_name.text().strip()
        if not raw_name:
            return
        is_excl = bool(self.chk_new_class_excluded.isChecked())
        spec = self.add_custom_class(raw_name, is_excluded=is_excl, emit=True)
        if spec is not None:
            self.txt_new_class_name.clear()
            self.chk_new_class_excluded.setChecked(False)

    def get_region_classes(self) -> List[Dict[str, Any]]:
        """Return serialized specifications for all active region classes."""
        return [spec.to_dict() for spec in self._region_classes]

    def set_region_classes(self, classes: Any, *, emit: bool = False) -> None:
        """Replace active region class list using ``coerce_region_classes``."""
        self._region_classes = coerce_region_classes(classes)
        valid_names = {s.name for s in self._region_classes}
        if self._active_qc_class not in valid_names:
            mapped = LEGACY_QC_CLASS_ALIASES.get(
                self._active_qc_class, self._active_qc_class
            )
            if mapped in valid_names:
                self._active_qc_class = mapped
            elif "Artifact/Fold/Bubble" in valid_names:
                self._active_qc_class = "Artifact/Fold/Bubble"
            elif self._region_classes:
                self._active_qc_class = self._region_classes[0].name
        self._rebuild_class_buttons()
        if emit:
            self.regionClassesChanged.emit(self.get_region_classes())

    def add_custom_class(
        self,
        name: str,
        color: Optional[str] = None,
        is_excluded: bool = False,
        *,
        emit: bool = True,
    ) -> Optional[RegionClassSpec]:
        """Add a custom tissue compartment or excluded class if not already present."""
        clean_name = str(name or "").strip()
        if not clean_name:
            return None
        canon_name = normalize_qc_class_name(clean_name, self._region_classes)
        for existing in self._region_classes:
            if existing.name.lower() == canon_name.lower():
                return existing

        next_id = max((int(s.class_id) for s in self._region_classes), default=3) + 1
        next_id = max(4, next_id)

        resolved_color: Optional[str] = None
        if color:
            qc = QColor(str(color).strip())
            if qc.isValid():
                resolved_color = qc.name().upper()
        if not resolved_color:
            used_colors = {s.color.upper() for s in self._region_classes}
            for cand in CUSTOM_COMPARTMENT_PALETTE:
                if cand.upper() not in used_colors:
                    resolved_color = cand.upper()
                    break
            if not resolved_color:
                idx = max(0, len(self._region_classes) - 3)
                resolved_color = CUSTOM_COMPARTMENT_PALETTE[
                    idx % len(CUSTOM_COMPARTMENT_PALETTE)
                ].upper()

        spec = RegionClassSpec(
            class_id=next_id,
            name=clean_name,
            color=resolved_color,
            is_excluded=bool(is_excluded),
            builtin=False,
        )
        self._region_classes.append(spec)
        self._rebuild_class_buttons()
        if emit:
            self.regionClassesChanged.emit(self.get_region_classes())
        return spec

    def remove_custom_class(self, name: str, *, emit: bool = True) -> bool:
        """Remove a non-builtin custom region class by name."""
        spec = self._find_class_spec(name)
        if spec is None or spec.builtin:
            return False
        self._region_classes = [s for s in self._region_classes if s.name != name]
        if self._active_qc_class == name:
            self._active_qc_class = (
                "Artifact/Fold/Bubble"
                if any(s.name == "Artifact/Fold/Bubble" for s in self._region_classes)
                else (self._region_classes[0].name if self._region_classes else QC_CLASS_VALID)
            )
        self._rebuild_class_buttons()
        if emit:
            self.regionClassesChanged.emit(self.get_region_classes())
        return True

    def set_class_color(
        self, name: str, hex_color: str, *, emit: bool = True
    ) -> bool:
        """Update the display color of an existing region class."""
        spec = self._find_class_spec(name)
        if spec is None:
            return False
        qc = QColor(str(hex_color or "").strip())
        if not qc.isValid():
            return False
        norm_hex = qc.name().upper()
        spec.color = norm_hex

        btn = self.class_buttons.get(name)
        if btn is not None:
            btn.setIcon(_make_swatch_icon(norm_hex))
            btn.setStyleSheet(_class_btn_style(norm_hex, name == self._active_qc_class))
        color_btn = self.class_color_buttons.get(name)
        if color_btn is not None:
            color_btn.setStyleSheet(_swatch_btn_style(norm_hex))

        if emit:
            self.regionClassesChanged.emit(self.get_region_classes())
        return True

    def set_class_excluded(
        self, name: str, is_excluded: bool, *, emit: bool = True
    ) -> bool:
        """Toggle whether a custom region class contributes to exclusion masks."""
        spec = self._find_class_spec(name)
        if spec is None or spec.builtin:
            return False
        spec.is_excluded = bool(is_excluded)

        chk = self.class_excl_checkboxes.get(name)
        if chk is not None and chk.isChecked() != spec.is_excluded:
            chk.blockSignals(True)
            chk.setChecked(spec.is_excluded)
            chk.blockSignals(False)
        btn = self.class_buttons.get(name)
        if btn is not None:
            btn.setToolTip(
                f"{spec.name} ({'Excluded' if spec.is_excluded else 'Tissue Compartment'})"
            )

        if emit:
            self.regionClassesChanged.emit(self.get_region_classes())
        return True

    # Internal UI handlers

    def _on_class_clicked(self, cls_name: str) -> None:
        self._active_qc_class = cls_name
        color_map = {s.name: s.color for s in self._region_classes}
        for name, btn in self.class_buttons.items():
            is_active = name == cls_name
            btn.blockSignals(True)
            btn.setChecked(is_active)
            btn.blockSignals(False)
            btn.setStyleSheet(
                _class_btn_style(
                    color_map.get(name, QC_CLASS_COLORS.get(name, "#FFFFFF")),
                    is_active,
                )
            )
        self.annotationToolRequested.emit(self._active_tool_mode, self._active_qc_class)

    def _on_tool_clicked(self, mode: str) -> None:
        self._active_tool_mode = mode
        for m, btn in self.tool_buttons.items():
            is_active = m == mode
            btn.blockSignals(True)
            btn.setChecked(is_active)
            btn.blockSignals(False)
            btn.setStyleSheet(_tool_btn_style(is_active))
        self.annotationToolRequested.emit(self._active_tool_mode, self._active_qc_class)

    def _on_prob_slider_changed(self, int_val: int) -> None:
        if self._syncing_prob:
            return
        self._syncing_prob = True
        try:
            self.spin_prob_threshold.blockSignals(True)
            self.spin_prob_threshold.setValue(round(float(int_val) / 100.0, 2))
            self.spin_prob_threshold.blockSignals(False)
        finally:
            self._syncing_prob = False

    def _on_prob_spin_changed(self, float_val: float) -> None:
        if self._syncing_prob:
            return
        self._syncing_prob = True
        try:
            self.slider_prob_threshold.blockSignals(True)
            self.slider_prob_threshold.setValue(int(round(float(float_val) * 100.0)))
            self.slider_prob_threshold.blockSignals(False)
        finally:
            self._syncing_prob = False

    # Public API

    def get_active_qc_class(self) -> str:
        return self._active_qc_class

    def get_active_tool_mode(self) -> str:
        return self._active_tool_mode

    def get_downsample(self) -> int:
        return int(_DOWNSAMPLE_OPTIONS.get(self.combo_downsample.currentText(), 4))

    def get_selected_channel_names(self) -> List[str]:
        return self.combo_channels.get_checked_items()

    def get_selected_channel_indices(self) -> Optional[List[int]]:
        checked = self.combo_channels.get_checked_items()
        if not self._markers or not checked:
            return None
        marker_to_idx = {m: idx for idx, m in enumerate(self._markers)}
        indices = [marker_to_idx[m] for m in checked if m in marker_to_idx]
        return indices or None

    def get_training_config(self) -> Dict[str, Any]:
        return {
            "classifier_type": self.combo_classifier.currentText(),
            "channel_indices": self.get_selected_channel_indices(),
            "channel_names": self.get_selected_channel_names(),
            "downsample": self.get_downsample(),
            "region_classes": self.get_region_classes(),
        }

    def get_prediction_config(self) -> Dict[str, Any]:
        eff = (
            self._scale_factor
            if (self._scale_calibrated and self._scale_factor > 0.0)
            else 1.0
        )
        min_area_px = max(0, int(round(float(self.spin_min_area.value()) / (eff ** 2))))
        return {
            "prob_threshold": round(float(self.spin_prob_threshold.value()), 2),
            "min_area_px": min_area_px,
            "scope_mode": self.sample_scope_bar.get_scope_mode(),
            "target_samples": self.sample_scope_bar.resolve_samples(),
            "region_classes": self.get_region_classes(),
        }

    def set_channel_providers(self, groups_provider, active_provider) -> None:
        """Forward dynamic channel-group and active-channel providers to channel selector."""
        self.combo_channels.set_channel_groups_provider(groups_provider)
        self.combo_channels.set_active_items_provider(active_provider)

    def set_scale_calibration(self, scale_factor: float, calibrated: bool) -> None:
        """Switch min-area units between px² and µm² while preserving underlying pixel area."""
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
        area_ratio = (new_eff / prev_eff) ** 2
        changed = abs(area_ratio - 1.0) > 1e-12 or new_cal != self._scale_calibrated

        self._scale_factor = safe_scale
        self._scale_calibrated = new_cal
        self.lbl_min_area.setText(
            "Min Area (µm²):" if new_cal else "Min Area (px²):"
        )

        cur_val = float(self.spin_min_area.value())
        new_val = (cur_val * area_ratio) if (cur_val > 0.0 and changed) else cur_val
        if not new_cal:
            new_val = float(round(new_val))
        max_val = max(1e8, 1e8 * (new_eff ** 2))

        self.spin_min_area.blockSignals(True)
        try:
            self.spin_min_area.setRange(0.0, max_val)
            self.spin_min_area.setDecimals(2 if new_cal else 0)
            self.spin_min_area.setSingleStep(10.0 if new_cal else 50.0)
            self.spin_min_area.setValue(max(0.0, min(max_val, new_val)))
        finally:
            self.spin_min_area.blockSignals(False)

    def _on_cancel_clicked(self) -> None:
        self._cancel_requested = True
        self.btn_cancel.setEnabled(False)
        self.lbl_classifier_status.setText("Cancelling Artifact QC task...")
        self.lbl_classifier_status.setStyleSheet(
            f"color: {COLOR_WARNING}; font-weight: bold; font-size: 11px; "
            "background-color: transparent;"
        )
        self.cancelRequested.emit()

    def set_progress(
        self,
        value: int,
        status_text: Optional[str] = None,
        *,
        maximum: int = 100,
    ) -> None:
        """Show and update progress bar for long-running Artifact QC operations."""
        if maximum <= 0:
            self.progress_bar.setRange(0, 0)
        else:
            self.progress_bar.setRange(0, int(maximum))
            self.progress_bar.setValue(max(0, min(int(value), int(maximum))))
            self.progress_bar.setFormat("%p%")
        self.progress_bar.show()
        self.btn_cancel.show()
        if status_text is not None:
            self.lbl_classifier_status.setText(status_text)

    def set_busy(
        self,
        busy: bool,
        status_text: Optional[str] = None,
        was_cancelled: Optional[bool] = None,
        *,
        cancelled: Optional[bool] = None,
    ) -> None:
        enabled = not bool(busy)
        aborted = False
        if busy:
            self._cancel_requested = False
            self.btn_cancel.setEnabled(True)
            self.btn_cancel.show()
            self.progress_bar.setRange(0, 0)
            self.progress_bar.setFormat("Running...")
            self.progress_bar.show()
        else:
            if cancelled is not None:
                aborted = bool(cancelled)
            elif was_cancelled is not None:
                aborted = bool(was_cancelled)
            else:
                aborted = bool(self._cancel_requested)
            self._cancel_requested = False
            self.progress_bar.hide()
            self.btn_cancel.hide()
            self.btn_cancel.setEnabled(True)
        for btn in self.class_buttons.values():
            btn.setEnabled(enabled)
        for btn in self.class_color_buttons.values():
            btn.setEnabled(enabled)
        for chk in self.class_excl_checkboxes.values():
            chk.setEnabled(enabled)
        for btn in self.class_delete_buttons.values():
            btn.setEnabled(enabled)
        for btn in self.tool_buttons.values():
            btn.setEnabled(enabled)
        for widget in (
            self.txt_new_class_name,
            self.chk_new_class_excluded,
            self.btn_add_class,
            self.btn_delete_selected,
            self.btn_clear_annotations,
            self.btn_save_annotations,
            self.btn_load_annotations,
            self.btn_apply_manual_only,
            self.combo_classifier,
            self.combo_channels,
            self.combo_downsample,
            self.btn_train_classifier,
            self.btn_save_classifier,
            self.btn_load_classifier,
            self.slider_prob_threshold,
            self.spin_prob_threshold,
            self.spin_min_area,
            self.sample_scope_bar,
            self.btn_predict_exclusions,
            self.btn_clear_exclusion,
            self.chk_apply_exclusion,
        ):
            widget.setEnabled(enabled)
        if status_text is not None:
            self.lbl_classifier_status.setText(status_text)
        elif not busy and aborted:
            self.lbl_classifier_status.setText("Artifact QC Cancelled")
            self.lbl_classifier_status.setStyleSheet(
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
        """Alias for ``set_busy`` matching sibling panel APIs."""
        self.set_busy(
            is_computing,
            was_cancelled=was_cancelled,
            cancelled=cancelled,
        )

    def update_channel_dropdowns(self, markers: Sequence[str]) -> None:
        clean_markers = [str(m) for m in markers if str(m).strip()]
        prev_checked = set(self.combo_channels.get_checked_items())
        same_markers = clean_markers == self._markers
        self._markers = clean_markers

        self.combo_channels.addItems(clean_markers)
        if same_markers and prev_checked:
            kept = [m for m in clean_markers if m in prev_checked]
            default_sel = kept if kept else clean_markers[:16]
        else:
            valid_prev = [m for m in clean_markers if m in prev_checked]
            default_sel = valid_prev if valid_prev else clean_markers[:16]
        self.combo_channels.set_checked_items(default_sel)

    def set_samples(
        self,
        all_samples: Sequence[str],
        active_samples: Optional[Sequence[str]] = None,
    ) -> None:
        self.sample_scope_bar.set_samples(all_samples, active_samples)

    def get_target_samples(
        self,
        all_samples: Optional[Sequence[str]] = None,
        active_samples: Optional[Sequence[str]] = None,
    ) -> List[str]:
        if all_samples is not None:
            self.sample_scope_bar.set_samples(all_samples, active_samples)
        elif active_samples is not None:
            self.sample_scope_bar.set_active_samples(active_samples)
        return self.sample_scope_bar.resolve_samples()

    def update_annotation_summary(
        self,
        counts_by_class: Optional[Dict[str, int]] = None,
        n_samples: int = 0,
    ) -> None:
        counts = counts_by_class or {}
        total = sum(int(v) for v in counts.values())
        if total == 0:
            self.lbl_annotation_summary.setText("Annotations: 0 regions (0 samples)")
            return
        ordered_names = [s.name for s in self._region_classes]
        for k in counts:
            if k not in ordered_names:
                ordered_names.append(k)
        parts = [
            f"{cls}: {int(counts[cls])}"
            for cls in ordered_names
            if int(counts.get(cls, 0)) > 0
        ]
        detail = ", ".join(parts) if parts else str(total)
        self.lbl_annotation_summary.setText(
            f"Annotations: {total} region(s) across {n_samples} sample(s) ({detail})"
        )

    def update_classifier_status(self, text: str, trained: bool = False) -> None:
        self._cancel_requested = False
        self.lbl_classifier_status.setText(text)
        if trained:
            self.lbl_classifier_status.setStyleSheet(
                f"color: {CONFIDENCE_HIGH_COLOR}; font-weight: bold; font-size: 11px; "
                "background-color: transparent;"
            )
        else:
            self.lbl_classifier_status.setStyleSheet(SECTION_SUBTITLE_STYLE)

    def update_regions_summary(self, text: str, active: bool = False) -> None:
        """Update the annotated tissue compartment summary label."""
        self.lbl_regions_summary.setText(text)
        if active:
            self.lbl_regions_summary.setStyleSheet(
                f"color: {CONFIDENCE_HIGH_COLOR}; font-weight: bold; font-size: 11px; "
                "background-color: transparent;"
            )
        else:
            self.lbl_regions_summary.setStyleSheet(SECTION_SUBTITLE_STYLE)

    def update_exclusion_summary(self, text: str, active: bool = False) -> None:
        self.lbl_exclusion_summary.setText(text)
        if active:
            self.lbl_exclusion_summary.setStyleSheet(
                f"color: {COLOR_INFO}; font-weight: bold; font-size: 11px; "
                "background-color: transparent;"
            )
        else:
            self.lbl_exclusion_summary.setStyleSheet(SECTION_SUBTITLE_STYLE)

    def export_ui_state(self) -> Dict[str, Any]:
        """Export Step 1 Tissue QC UI settings to a JSON-safe dictionary."""
        return {
            "classifier": str(self.combo_classifier.currentText()),
            "checked_channels": list(self.combo_channels.get_checked_items()),
            "downsample": str(self.combo_downsample.currentText()),
            "prob_threshold": float(self.spin_prob_threshold.value()),
            "min_area": float(self.spin_min_area.value()),
            "active_qc_class": str(self._active_qc_class),
            "active_tool_mode": str(self._active_tool_mode),
            "scope_mode": str(self.sample_scope_bar.get_scope_mode()),
            "checked_samples": list(self.sample_scope_bar.get_checked_samples()),
        }

    def apply_ui_state(self, cfg: Dict[str, Any]) -> None:
        """Restore Step 1 Tissue QC UI settings from *cfg*."""
        if not isinstance(cfg, dict):
            return
        clf = str(cfg.get("classifier") or "").strip()
        if clf and self.combo_classifier.findText(clf) >= 0:
            self.combo_classifier.setCurrentText(clf)
        ch_list = cfg.get("checked_channels")
        if isinstance(ch_list, (list, tuple)) and ch_list:
            valid = [str(m) for m in ch_list if not self._markers or str(m) in self._markers]
            if valid:
                self.combo_channels.set_checked_items(valid)
        ds = str(cfg.get("downsample") or "").strip()
        if ds and self.combo_downsample.findText(ds) >= 0:
            self.combo_downsample.setCurrentText(ds)
        if "prob_threshold" in cfg and cfg["prob_threshold"] is not None:
            self.spin_prob_threshold.setValue(float(cfg["prob_threshold"]))
        if "min_area" in cfg and cfg["min_area"] is not None:
            self.spin_min_area.setValue(float(cfg["min_area"]))
        cls_name = str(cfg.get("active_qc_class") or "").strip()
        if cls_name and cls_name in self.class_buttons:
            self._active_qc_class = cls_name
            self._rebuild_class_buttons()
        t_mode = str(cfg.get("active_tool_mode") or "").strip()
        if t_mode and t_mode in self.tool_buttons:
            self._active_tool_mode = t_mode
            for m, btn in self.tool_buttons.items():
                is_act = m == t_mode
                btn.blockSignals(True)
                btn.setChecked(is_act)
                btn.blockSignals(False)
                btn.setStyleSheet(_tool_btn_style(is_act))
        checked_s = cfg.get("checked_samples")
        if isinstance(checked_s, (list, tuple)):
            self.sample_scope_bar.set_checked_samples([str(s) for s in checked_s], emit=False)
        s_mode = str(cfg.get("scope_mode") or "").strip()
        if s_mode:
            self.sample_scope_bar.set_scope_mode(s_mode, emit=False)


__all__ = ["ArtifactQCPanelWidget"]
