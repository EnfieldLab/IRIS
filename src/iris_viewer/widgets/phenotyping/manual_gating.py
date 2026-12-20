"""Manual Gating dock subpanel widget for single-cell multiplex spatial phenotyping.

Provides:
  - Ergonomic 2D / 3D / 1D biaxial gating controls
  - Automated Otsu & bimodal valley threshold discovery
  - Real-time gating quality & cohort sample impact indicators
  - Direct integration with GatingStudioDialog and SampleImpactDialog
"""

from typing import List, Optional, Sequence, Union

import numpy as np
import pandas as pd
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from qtpy.QtCore import Signal
from qtpy.QtGui import QColor
from qtpy.QtWidgets import (
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from iris_common.logging import iris_log
from iris_common.widgets.sample_scope import (
    SCOPE_ACTIVE,
    SCOPE_ALL,
    SCOPE_SELECTED,
    SampleScopeBar,
    _normalize_sample_name,
    _normalize_scope_mode,
)
from iris_common.widgets.theme import (
    BUTTON_CTA,
    BUTTON_SECONDARY,
    COLOR_CARD_BORDER,
    COLOR_DANGER,
    COLOR_INFO,
    COLOR_MUTED,
    COLOR_PRIMARY,
    COLOR_TEXT_HEADER,
    COLOR_WELL_BG,
    CONFIDENCE_HIGH_COLOR,
    POPOUT_BUTTON_STYLE,
    SHARED_DARK_THEME,
    configure_dark_comboboxes,
    create_section_card,
)
from iris_phenotyper.gating import GateDefinition
from iris_viewer.widgets.phenotyping.gating_studio_dialog import (
    AUTO_THRESHOLD_METHODS,
    GATING_MODES,
    GatingStudioDialog,
    _fast_hist2d_log1p,
)
from iris_viewer.widgets.phenotyping.hierarchy import GatingHierarchyNode
from iris_viewer.widgets.phenotyping.sample_impact_dialog import (
    SampleImpactDialog,
    _ScopeComboBox,
)
from iris_viewer.widgets.phenotyping.thresholding import (
    assess_gating_quality,
    compute_optimal_threshold,
    find_sample_column,
    resolve_marker_col,
    transform_values,
)

_PROTECTED_GT_COLS = frozenset({"group", "pathologist_gt"})


class ManualGatingWidget(QWidget):
    """Dock subpanel for Manual Gating inside the Phenotyper tab.

    - Supports 2D biaxial/density, 1D histogram, and 3D gating preview
    - Discovers automated Otsu, valley, MAD, and percentile thresholds
    - Tracks hierarchical gating quality and cross-sample cohort impact
    """

    scopeChanged = Signal(str)
    phenotypesUpdated = Signal()

    def __init__(self, parent=None, ctx=None):
        """Initialize the Manual Gating dock panel.

        Args:
            parent: Optional parent Qt widget.
            ctx: Optional IRIS viewer context providing shared state and widgets.
        """
        super().__init__(parent)
        self.ctx = ctx
        self.setStyleSheet(SHARED_DARK_THEME)
        self.available_markers: List[str] = []
        self._df: Optional[pd.DataFrame] = None
        self._scoped_samples: List[str] = []
        self._active_samples_override: List[str] = []
        self._syncing_scope: bool = False
        self.popup_dialog: Optional[GatingStudioDialog] = None
        self.impact_dialog: Optional[SampleImpactDialog] = None
        self._user_selected_mode: bool = False
        self._updating_canvas: bool = False
        self._last_df_id: Optional[int] = None
        self._full_vec_cache: Optional[tuple] = None
        self._preview_vec_cache: Optional[tuple] = None
        self._sample_code_cache: Optional[tuple] = None
        self._preview_ax = None
        self._preview_line_x = None
        self._preview_line_y = None
        self._preview_render_key: Optional[tuple] = None
        self._user_edited_output_col: bool = False
        self._syncing_output_col: bool = False

        self.hierarchy_root = GatingHierarchyNode("Root (All Cells)")

        self._build_ui()

    def _build_ui(self):
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        content = QWidget()
        content.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(12)

        # Gating Data & Projection Box
        box_proj, bl_proj = create_section_card(
            "Gating Data & Projection",
            margins=(10, 6, 10, 10),
            spacing=8,
        )

        row_parent = QHBoxLayout()
        row_parent.addWidget(QLabel("Parent Gate:"))
        self.combo_parent_pop = QComboBox()
        self.combo_parent_pop.addItem("Root (All Cells)", "Root (All Cells)")
        self.combo_parent_pop.currentIndexChanged.connect(self._on_params_changed)
        row_parent.addWidget(self.combo_parent_pop)
        bl_proj.addLayout(row_parent)

        # Sample Scope & Selection Row
        self.scope_bar = SampleScopeBar(
            self,
            default_mode=SCOPE_ALL,
            label="Sample Scope:",
            compact=True,
        )
        self.scope_bar.scopeChanged.connect(self._on_scope_bar_changed)
        self.scope_bar.combo_scope.currentTextChanged.connect(
            self._on_scope_bar_combo_changed
        )
        bl_proj.addWidget(self.scope_bar)

        self._legacy_scope_container = QWidget(self)
        legacy_scope_lyt = QVBoxLayout(self._legacy_scope_container)
        legacy_scope_lyt.setContentsMargins(0, 0, 0, 0)

        row_scope = QHBoxLayout()
        row_scope.addWidget(QLabel("Sample Scope:"))
        self.combo_scope = _ScopeComboBox()
        self.combo_scope.addItems([SCOPE_ALL, SCOPE_SELECTED, SCOPE_ACTIVE])
        self.combo_scope.currentIndexChanged.connect(self._on_scope_changed)
        row_scope.addWidget(self.combo_scope)
        legacy_scope_lyt.addLayout(row_scope)

        self.row_sample_select = QHBoxLayout()
        self.row_sample_select.addWidget(QLabel("Sample:"))
        self.combo_sample = QComboBox()
        self.combo_sample.setToolTip("Select specific sample / core for manual gating")
        self.combo_sample.currentIndexChanged.connect(self._on_sample_selection_changed)
        self.row_sample_select.addWidget(self.combo_sample)
        legacy_scope_lyt.addLayout(self.row_sample_select)
        self._legacy_scope_container.hide()

        row_mode = QHBoxLayout()
        row_mode.addWidget(QLabel("Mode:"))
        self.combo_mode = QComboBox()
        self.combo_mode.addItems(list(GATING_MODES))
        self.combo_mode.setCurrentText("2D Biaxial Scatter")
        self.combo_mode.currentIndexChanged.connect(self._on_mode_changed)
        row_mode.addWidget(self.combo_mode)
        bl_proj.addLayout(row_mode)

        row_x = QHBoxLayout()
        row_x.addWidget(QLabel("Marker X:"))
        self.combo_x = QComboBox()
        self.combo_x.currentIndexChanged.connect(self._on_params_changed)
        row_x.addWidget(self.combo_x)
        bl_proj.addLayout(row_x)

        row_y = QHBoxLayout()
        row_y.addWidget(QLabel("Marker Y:"))
        self.combo_y = QComboBox()
        self.combo_y.currentIndexChanged.connect(self._on_params_changed)
        row_y.addWidget(self.combo_y)
        bl_proj.addLayout(row_y)

        # Container for Marker Z (hidden in 2D/1D mode)
        self.container_dock_z = QWidget()
        row_z = QHBoxLayout(self.container_dock_z)
        row_z.setContentsMargins(0, 0, 0, 0)
        row_z.addWidget(QLabel("Marker Z:"))
        self.combo_z = QComboBox()
        self.combo_z.currentIndexChanged.connect(self._on_params_changed)
        row_z.addWidget(self.combo_z)
        bl_proj.addWidget(self.container_dock_z)
        self.container_dock_z.hide()

        row_scale = QHBoxLayout()
        row_scale.addWidget(QLabel("Scale Transformation:"))
        self.combo_scale = QComboBox()
        self.combo_scale.addItems(
            ["Arcsinh", "Log10(1 + x)", "Linear (Raw)", "Min-Max Normalized"]
        )
        self.combo_scale.currentIndexChanged.connect(self._on_scale_changed)
        row_scale.addWidget(self.combo_scale)
        bl_proj.addLayout(row_scale)

        row_cofactor = QHBoxLayout()
        row_cofactor.addWidget(QLabel("Cofactor:"))
        self.spin_cofactor = QDoubleSpinBox()
        self.spin_cofactor.setRange(0.1, 5000.0)
        self.spin_cofactor.setDecimals(2)
        self.spin_cofactor.setSingleStep(5.0)
        self.spin_cofactor.setValue(5.0)
        self.spin_cofactor.setToolTip("5.0 IMC/CyTOF; 150-500 16-bit IF")
        self.spin_cofactor.valueChanged.connect(self._on_cofactor_changed)
        row_cofactor.addWidget(self.spin_cofactor, 1)
        bl_proj.addLayout(row_cofactor)

        row_auto = QHBoxLayout()
        row_auto.addWidget(QLabel("Auto Method:"))
        self.combo_auto_method = QComboBox()
        self.combo_auto_method.addItems(list(AUTO_THRESHOLD_METHODS.keys()))
        self.combo_auto_method.setToolTip("Algorithm used by Auto X and Auto Y cutoff buttons")
        row_auto.addWidget(self.combo_auto_method, 1)
        bl_proj.addLayout(row_auto)

        # Cutoff Spinners with compact Auto buttons
        row_tx = QHBoxLayout()
        row_tx.addWidget(QLabel("X Cutoff:"))
        self.spin_tx = QDoubleSpinBox()
        self.spin_tx.setRange(-10000.0, 100000.0)
        self.spin_tx.setDecimals(2)
        self.spin_tx.setSingleStep(0.2)
        self.spin_tx.valueChanged.connect(self._on_threshold_changed)
        row_tx.addWidget(self.spin_tx, 1)

        self.btn_auto_x = QPushButton("Auto X")
        self.btn_auto_x.setStyleSheet(BUTTON_SECONDARY)
        self.btn_auto_x.setToolTip("Compute Marker X cutoff using the selected Auto Method")
        self.btn_auto_x.clicked.connect(lambda: self._auto_threshold("x"))
        row_tx.addWidget(self.btn_auto_x)
        bl_proj.addLayout(row_tx)

        self.row_dock_ty = QHBoxLayout()
        self.row_dock_ty.addWidget(QLabel("Y Cutoff:"))
        self.spin_ty = QDoubleSpinBox()
        self.spin_ty.setRange(-10000.0, 100000.0)
        self.spin_ty.setDecimals(2)
        self.spin_ty.setSingleStep(0.2)
        self.spin_ty.valueChanged.connect(self._on_threshold_changed)
        self.row_dock_ty.addWidget(self.spin_ty, 1)

        self.btn_auto_y = QPushButton("Auto Y")
        self.btn_auto_y.setStyleSheet(BUTTON_SECONDARY)
        self.btn_auto_y.setToolTip("Compute Marker Y cutoff using the selected Auto Method")
        self.btn_auto_y.clicked.connect(lambda: self._auto_threshold("y"))
        self.row_dock_ty.addWidget(self.btn_auto_y)
        bl_proj.addLayout(self.row_dock_ty)

        layout.addWidget(box_proj)

        # Gating Scatter Preview Box
        box_plot, bl_plot = create_section_card(margins=(10, 6, 10, 10), spacing=8)

        plot_header = QHBoxLayout()
        title_plot = QLabel("Gating Scatter Preview")
        title_plot.setStyleSheet(
            f"color: {COLOR_TEXT_HEADER}; font-size: 14px; font-weight: bold; "
            "margin: 0px; padding: 0px;"
        )
        plot_header.addWidget(title_plot)
        plot_header.addStretch(1)

        self.btn_popout = QPushButton("\u2922 Pop-up Window")
        self.btn_popout.setToolTip(
            "Open full-size interactive Gating Studio with shape drawing & 3D visualization"
        )
        self.btn_popout.setStyleSheet(POPOUT_BUTTON_STYLE)
        self.btn_popout.setMinimumHeight(28)
        self.btn_popout.clicked.connect(lambda _checked=False: self.open_popup_window(0))
        plot_header.addWidget(self.btn_popout)
        bl_plot.addLayout(plot_header)

        # Streamlined preview figure
        self.figure = Figure(figsize=(4.0, 2.5), dpi=80)
        self.figure.patch.set_facecolor(COLOR_WELL_BG)
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.canvas.setFixedHeight(180)
        self.canvas.setMinimumHeight(150)
        self.canvas.mouseDoubleClickEvent = lambda event: self.open_popup_window(0)
        bl_plot.addWidget(self.canvas)

        self.lbl_quad_info = QLabel("Q2: 0 cells (0.0% Parent) | Q1: 0 (0% Parent)")
        self.lbl_quad_info.setStyleSheet(
            f"color: {COLOR_MUTED}; font-size: 11px; font-style: italic;"
        )
        bl_plot.addWidget(self.lbl_quad_info)

        layout.addWidget(box_plot)

        # Gating Quality & Sample Assessment
        box_quality, bl_quality = create_section_card(margins=(10, 6, 10, 10), spacing=8)

        qual_header = QHBoxLayout()
        title_qual = QLabel("Gating Quality & Sample Assessment")
        title_qual.setStyleSheet(
            f"color: {COLOR_TEXT_HEADER}; font-size: 14px; font-weight: bold; "
            "margin: 0px; padding: 0px;"
        )
        qual_header.addWidget(title_qual)
        qual_header.addStretch(1)

        self.btn_impact_popout = QPushButton("\u2922 Pop-up Window")
        self.btn_impact_popout.setToolTip("Open dedicated Cohort Gating Assessment Studio")
        self.btn_impact_popout.setStyleSheet(POPOUT_BUTTON_STYLE)
        self.btn_impact_popout.setMinimumHeight(28)
        self.btn_impact_popout.clicked.connect(self.open_impact_window)
        qual_header.addWidget(self.btn_impact_popout)
        bl_quality.addLayout(qual_header)

        # Quality metrics informative readout
        row_sep = QHBoxLayout()
        row_sep.addWidget(QLabel("Cutoff Separation:"))
        self.lbl_sep_quality = QLabel("Pending")
        self.lbl_sep_quality.setStyleSheet(
            f"color: {CONFIDENCE_HIGH_COLOR}; font-weight: bold; font-size: 11px;"
        )
        row_sep.addWidget(self.lbl_sep_quality)
        row_sep.addStretch(1)
        bl_quality.addLayout(row_sep)

        self.lbl_cohort_summary = QLabel("Cohort Impact: Pending")
        self.lbl_cohort_summary.setStyleSheet(
            f"color: {COLOR_INFO}; font-size: 11px; font-weight: bold;"
        )
        bl_quality.addWidget(self.lbl_cohort_summary)

        self.lbl_core_hetero = QLabel("Core Heterogeneity: Pending")
        self.lbl_core_hetero.setStyleSheet(f"color: {COLOR_TEXT_HEADER}; font-size: 11px;")
        bl_quality.addWidget(self.lbl_core_hetero)

        layout.addWidget(box_quality)

        # Categorize & Classify Box
        box_class, bl_class = create_section_card(
            "Categorize & Classify",
            margins=(10, 6, 10, 10),
            spacing=8,
        )

        row_target = QHBoxLayout()
        row_target.addWidget(QLabel("Target Gate:"))
        self.combo_target_pop = QComboBox()
        self.combo_target_pop.currentIndexChanged.connect(self._on_target_pop_changed)
        row_target.addWidget(self.combo_target_pop)
        bl_class.addLayout(row_target)

        row_name = QHBoxLayout()
        row_name.addWidget(QLabel("Label Designation:"))
        self.txt_phenotype_name = QLineEdit()
        self.txt_phenotype_name.setPlaceholderText("e.g. CD45+ CD3+ T Cells")
        row_name.addWidget(self.txt_phenotype_name)

        self.btn_color = QPushButton("")
        self.btn_color.setFixedWidth(32)
        self.btn_color.setFixedHeight(24)
        self.selected_color = "#00E5FF"
        self._update_color_btn()
        self.btn_color.clicked.connect(self._pick_color)
        row_name.addWidget(self.btn_color)
        bl_class.addLayout(row_name)

        row_out_col = QHBoxLayout()
        row_out_col.addWidget(QLabel("Output Phenotype Column:"))
        self.combo_col = QComboBox()
        self.combo_col.setEditable(True)
        self.combo_col.addItems(["Manual_Gate", "CellType", "Verified_CellType", "Gated_Phenotype"])
        self.combo_col.setToolTip(
            "Destination cell-type column written when applying gates (protected ground-truth GROUP redirects to Manual_Gate)"
        )
        self.combo_col.currentTextChanged.connect(self._on_output_col_edited)
        row_out_col.addWidget(self.combo_col, 1)
        bl_class.addLayout(row_out_col)

        btn_row_apply = QHBoxLayout()
        self.btn_apply = QPushButton("Apply Gate to Cells")
        self.btn_apply.setAutoDefault(False)
        self.btn_apply.setDefault(False)
        self.btn_apply.setStyleSheet(BUTTON_CTA)
        self.btn_apply.setMinimumHeight(28)
        self.btn_apply.clicked.connect(self._apply_gate)
        btn_row_apply.addWidget(self.btn_apply)

        self.btn_view_tree = QPushButton("\u2922 Gating Hierarchy")
        self.btn_view_tree.setToolTip("Open Gating Hierarchy tab in Gating Studio")
        self.btn_view_tree.setStyleSheet(POPOUT_BUTTON_STYLE)
        self.btn_view_tree.setMinimumHeight(28)
        self.btn_view_tree.clicked.connect(lambda _checked=False: self.open_popup_window(1))
        btn_row_apply.addWidget(self.btn_view_tree)
        bl_class.addLayout(btn_row_apply)

        self.lbl_apply_dock_feedback = QLabel("")
        self.lbl_apply_dock_feedback.setStyleSheet(
            f"color: {CONFIDENCE_HIGH_COLOR}; font-weight: bold; font-size: 11px;"
        )
        bl_class.addWidget(self.lbl_apply_dock_feedback)

        layout.addWidget(box_class)
        layout.addStretch(1)

        scroll.setWidget(content)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)
        configure_dark_comboboxes(self)

    def _on_output_col_edited(self, text: str) -> None:
        if self._syncing_output_col:
            return
        cleaned = str(text or "").strip()
        if cleaned:
            self._user_edited_output_col = True

    def _resolve_default_target_col(self, raw_df: Optional[pd.DataFrame]) -> str:
        ref = ""
        if (
            self.ctx
            and hasattr(self.ctx, "control_widget")
            and hasattr(self.ctx.control_widget, "combo_ref")
        ):
            ref = self.ctx.control_widget.combo_ref.currentText().strip()
        if ref and ref.lower() not in _PROTECTED_GT_COLS and not ref.startswith("("):
            return ref
        if raw_df is not None and "Manual_Gate" in raw_df.columns:
            return "Manual_Gate"
        if raw_df is not None and "Verified_CellType" in raw_df.columns:
            return "Verified_CellType"
        return "Manual_Gate"

    def _set_output_col_text(self, col_name: str) -> None:
        if not hasattr(self, "combo_col") or not col_name:
            return
        self._syncing_output_col = True
        try:
            self.combo_col.blockSignals(True)
            if self.combo_col.findText(col_name) == -1:
                self.combo_col.addItem(col_name)
            self.combo_col.setCurrentText(col_name)
            self.combo_col.blockSignals(False)
        finally:
            self._syncing_output_col = False

    def _current_cofactor(self) -> float:
        if hasattr(self, "spin_cofactor"):
            return max(float(self.spin_cofactor.value()), 0.1)
        return 5.0

    def _on_scale_changed(self) -> None:
        if hasattr(self, "spin_cofactor") and hasattr(self, "combo_scale"):
            is_asinh = "arcsinh" in self.combo_scale.currentText().lower()
            self.spin_cofactor.setEnabled(is_asinh)
        self._on_params_changed()

    def _on_cofactor_changed(self) -> None:
        self._invalidate_caches()
        if hasattr(self, "combo_scale") and "arcsinh" in self.combo_scale.currentText().lower():
            self._on_params_changed()

    def _invalidate_caches(self, *, clear_samples: bool = False) -> None:
        self._full_vec_cache = None
        self._preview_vec_cache = None
        self._preview_render_key = None
        if clear_samples:
            self._sample_code_cache = None

    def _selected_auto_method(self) -> str:
        if hasattr(self, "combo_auto_method"):
            return AUTO_THRESHOLD_METHODS.get(self.combo_auto_method.currentText(), "otsu")
        return "otsu"

    def _ensure_auto_mode_for_df(self, df: Optional[pd.DataFrame]) -> None:
        if df is None:
            return
        df_id = id(df)
        if df_id != self._last_df_id:
            self._last_df_id = df_id
            self._invalidate_caches(clear_samples=True)
            if not self._user_selected_mode:
                target_mode = (
                    "2D Density (High-Throughput)"
                    if len(df) > 10_000
                    else "2D Biaxial Scatter"
                )
                self.combo_mode.blockSignals(True)
                self.combo_mode.setCurrentText(target_mode)
                self.combo_mode.blockSignals(False)

    def _on_mode_changed(self):
        self._user_selected_mode = True
        self._preview_render_key = None
        self._on_params_changed()

    @staticmethod
    def _coerce_scope_mode(mode: str) -> str:
        """Normalize canonical, alias, or legacy scope mode strings."""
        try:
            return _normalize_scope_mode(mode)
        except ValueError:
            mapped = _ScopeComboBox._normalize_label(mode)
            if mapped != mode:
                return _normalize_scope_mode(mapped)
            raise

    def _sync_combo_sample_selection(self, sample_name: Optional[str]) -> None:
        if not sample_name or not hasattr(self, "combo_sample"):
            return
        idx = self.combo_sample.findText(sample_name)
        if idx >= 0:
            self.combo_sample.blockSignals(True)
            self.combo_sample.setCurrentIndex(idx)
            self.combo_sample.blockSignals(False)

    def _on_scope_bar_combo_changed(self, canonical_mode: str) -> None:
        if self._syncing_scope or not hasattr(self, "combo_scope"):
            return
        self._syncing_scope = True
        try:
            self.combo_scope.blockSignals(True)
            self.combo_scope.setCurrentText(canonical_mode)
            self.combo_scope.blockSignals(False)
            if hasattr(self, "combo_sample"):
                self.combo_sample.setEnabled(canonical_mode.startswith("Selected"))
        finally:
            self._syncing_scope = False
        self._on_params_changed()

    def _on_scope_bar_changed(self, mode: str, resolved_samples: List[str]) -> None:
        if self._syncing_scope:
            return
        self._syncing_scope = True
        try:
            cleaned = [str(s).strip() for s in resolved_samples if str(s).strip()]
            if mode == SCOPE_SELECTED:
                self._scoped_samples = cleaned
                if cleaned:
                    self._sync_combo_sample_selection(cleaned[0])
            elif mode == SCOPE_ACTIVE:
                if self.ctx is not None:
                    self._active_samples_override = cleaned
                if cleaned:
                    self._sync_combo_sample_selection(cleaned[0])
            if hasattr(self, "combo_scope"):
                self.combo_scope.blockSignals(True)
                self.combo_scope.setCurrentText(mode)
                self.combo_scope.blockSignals(False)
            if hasattr(self, "combo_sample"):
                self.combo_sample.setEnabled(mode.startswith("Selected"))
        finally:
            self._syncing_scope = False
        self.scopeChanged.emit(mode)
        self._on_params_changed()

    def _on_scope_changed(self):
        scope = self.combo_scope.currentText()
        if hasattr(self, "combo_sample"):
            if scope.startswith("Selected"):
                self.combo_sample.setEnabled(True)
            elif scope.startswith("Active"):
                self.combo_sample.setEnabled(False)
                act = self._get_active_sample()
                if act:
                    self._sync_combo_sample_selection(act)
            else:
                self.combo_sample.setEnabled(False)
        if not self._syncing_scope and hasattr(self, "scope_bar"):
            self._syncing_scope = True
            try:
                self.scope_bar.set_scope_mode(scope, emit=False)
            finally:
                self._syncing_scope = False
        self.scopeChanged.emit(scope)
        self._on_params_changed()

    def _on_sample_selection_changed(self):
        scope = self.combo_scope.currentText()
        sel = self.combo_sample.currentText().strip()
        if sel:
            self._scoped_samples = [sel]
        mode_changed = not scope.startswith("Selected")
        if mode_changed:
            self.combo_scope.blockSignals(True)
            self.combo_scope.setCurrentText(SCOPE_SELECTED)
            self.combo_scope.blockSignals(False)
            if hasattr(self, "combo_sample"):
                self.combo_sample.setEnabled(True)
        if not self._syncing_scope and hasattr(self, "scope_bar"):
            self._syncing_scope = True
            try:
                if sel:
                    known = list(self.scope_bar._all_samples)
                    if sel not in known:
                        known.append(sel)
                        self.scope_bar.set_samples(known, emit=False)
                    self.scope_bar.set_checked_samples([sel], emit=False)
                self.scope_bar.set_scope_mode(SCOPE_SELECTED, emit=False)
            finally:
                self._syncing_scope = False
        if mode_changed:
            self.scopeChanged.emit(SCOPE_SELECTED)
        self._on_params_changed()

    def set_scope_samples(
        self,
        mode: Union[str, Sequence[str], set[str]],
        samples: Optional[Sequence[str]] = None,
        emit: bool = True,
    ) -> None:
        """Synchronize scope mode and multi-sample selection.

        Accepts either ``(mode, samples, emit=...)`` or a collection of sample
        names as the first argument (``set_scope_samples(["S1", "S2"])``).
        """
        if isinstance(mode, (list, tuple, set)):
            resolved_samples = [str(s).strip() for s in mode if str(s).strip()]
            target_mode = (
                SCOPE_SELECTED if resolved_samples else self.combo_scope.currentText()
            )
            samples_provided = True
        else:
            target_mode = self._coerce_scope_mode(mode)
            samples_provided = samples is not None
            resolved_samples = (
                [str(s).strip() for s in samples if str(s).strip()]
                if samples is not None
                else []
            )

        prev_mode = self.combo_scope.currentText() if hasattr(self, "combo_scope") else ""
        prev_selected = tuple(self._get_selected_samples())
        self._syncing_scope = True
        try:
            if samples_provided:
                self._scoped_samples = list(resolved_samples)
                if target_mode == SCOPE_ACTIVE and resolved_samples and self.ctx is None:
                    self._active_samples_override = list(resolved_samples)
                elif target_mode != SCOPE_ACTIVE or self.ctx is not None:
                    self._active_samples_override = []
                if self._scoped_samples:
                    self._sync_combo_sample_selection(self._scoped_samples[0])
            elif target_mode != SCOPE_ACTIVE or self.ctx is not None:
                self._active_samples_override = []

            self.combo_scope.blockSignals(True)
            self.combo_scope.setCurrentText(target_mode)
            self.combo_scope.blockSignals(False)
            if hasattr(self, "combo_sample"):
                self.combo_sample.setEnabled(
                    self.combo_scope.currentText().startswith("Selected")
                )

            if hasattr(self, "scope_bar"):
                known = list(self.scope_bar._all_samples)
                missing = [s for s in resolved_samples if s not in known]
                if missing:
                    self.scope_bar.set_samples(known + missing, emit=False)
                if samples_provided:
                    if target_mode == SCOPE_ACTIVE and resolved_samples:
                        self.scope_bar.set_active_samples(resolved_samples, emit=False)
                    else:
                        self.scope_bar.set_checked_samples(resolved_samples, emit=False)
                self.scope_bar.set_scope_mode(target_mode, emit=False)
        finally:
            self._syncing_scope = False

        if emit:
            self.scopeChanged.emit(self.combo_scope.currentText())
        if (
            self.combo_scope.currentText() != prev_mode
            or tuple(self._get_selected_samples()) != prev_selected
        ):
            self._on_params_changed()

    def _collect_known_samples(self, df: Optional[pd.DataFrame] = None) -> List[str]:
        samples: List[str] = []
        raw_df = df if df is not None else self.get_active_dataframe()
        if raw_df is not None and not raw_df.empty:
            scol = find_sample_column(raw_df)
            if scol:
                samples = [
                    str(s).strip()
                    for s in raw_df[scol].dropna().unique()
                    if str(s).strip()
                ]
        if not samples and self.ctx and hasattr(self.ctx, "state") and self.ctx.state:
            samples = [
                str(s).strip()
                for s in self.ctx.state.sample_layers_map.keys()
                if str(s).strip()
            ]
        return samples

    def _refresh_sample_list(self):
        if not hasattr(self, "combo_sample"):
            return
        curr = self.combo_sample.currentText()
        self.combo_sample.blockSignals(True)
        self.combo_sample.clear()
        samples = self._collect_known_samples()
        if not samples:
            samples = ["Sample_1"]
        self.combo_sample.addItems(samples)
        if curr in samples:
            self.combo_sample.setCurrentText(curr)
        self.combo_sample.blockSignals(False)

    def _pick_color(self):
        color = QColorDialog.getColor(QColor(self.selected_color), self, "Select Phenotype Color")
        if color.isValid():
            self.selected_color = color.name()
            self._update_color_btn()

    def _update_color_btn(self):
        self.btn_color.setStyleSheet(
            f"background-color: {self.selected_color}; border: 1px solid {COLOR_MUTED}; "
            "border-radius: 3px;"
        )

    def _get_selected_samples(self) -> List[str]:
        if hasattr(self, "combo_scope") and hasattr(self, "combo_sample"):
            scope = self.combo_scope.currentText()
            if scope.startswith("Selected"):
                if getattr(self, "_scoped_samples", None):
                    return list(self._scoped_samples)
                s = self.combo_sample.currentText().strip()
                if s and s not in ["(All Cohort Samples)", "None"]:
                    return [s]
            elif scope.startswith("Active"):
                return self._get_active_samples()
        if self.ctx and hasattr(self.ctx, "state") and self.ctx.state:
            return list(self.ctx.state.sample_layers_map.keys())
        return []

    def _get_active_samples(self) -> List[str]:
        if getattr(self, "_active_samples_override", None):
            return list(self._active_samples_override)
        if self.ctx and hasattr(self.ctx, "state") and self.ctx.state:
            smap = getattr(self.ctx.state, "sample_layers_map", None) or {}
            if smap:
                return list(smap.keys())
            cur = getattr(self.ctx.state, "current_sample_name", None)
            if cur:
                return [str(cur)]
        if getattr(self, "scope_bar", None) is not None:
            if self.scope_bar._active_samples:
                return list(self.scope_bar._active_samples)
            if self.scope_bar._all_samples:
                return [self.scope_bar._all_samples[0]]
        return []

    def _get_active_sample(self) -> Optional[str]:
        active = self._get_active_samples()
        return active[0] if active else None

    def _hierarchy_compatible_with_df(self, df: pd.DataFrame) -> bool:
        """Return True when existing child gates can be re-evaluated on *df*."""
        if self.hierarchy_root is None or not self.hierarchy_root.children:
            return False
        for node in self.hierarchy_root.get_all_nodes():
            if node.parent is None:
                continue
            req_markers: List[str] = [str(m) for m in (node.markers or ()) if str(m).strip()]
            gdef = node.gate_definition
            if gdef is not None:
                for gm in (gdef.marker, gdef.marker_y, getattr(gdef, "marker_z", None)):
                    if gm and str(gm) not in req_markers:
                        req_markers.append(str(gm))
            for m_name in req_markers:
                if resolve_marker_col(df, m_name) is None:
                    return False
            if gdef is None and (node.cell_mask is None or len(node.cell_mask) != len(df)):
                return False
        return True

    def set_data(self, df: Optional[pd.DataFrame] = None, markers: Optional[List[str]] = None):
        """Populate available markers, preserve compatible gate hierarchy, and redraw.

        Args:
            df: Optional single-cell feature DataFrame.
            markers: Optional ordered list of marker channel names.
        """
        if getattr(self, "_updating_canvas", False):
            return
        preserve_axes = bool(
            (self.hierarchy_root is not None and self.hierarchy_root.children)
            or getattr(self, "_restored_from_session", False)
        )
        had_prior_df = self._df is not None and not self._df.empty
        prev_x = self.combo_x.currentText() if preserve_axes else ""
        prev_y = self.combo_y.currentText() if preserve_axes else ""
        prev_z = self.combo_z.currentText() if preserve_axes else ""
        prev_tx = float(self.spin_tx.value()) if (preserve_axes and had_prior_df) else None
        prev_ty = float(self.spin_ty.value()) if (preserve_axes and had_prior_df) else None
        if markers is not None:
            self.available_markers = list(markers)
            for combo in (self.combo_x, self.combo_y, self.combo_z):
                combo.blockSignals(True)
                combo.clear()
                combo.addItems(self.available_markers)
                combo.blockSignals(False)
            if prev_x and prev_x in self.available_markers:
                self.combo_x.blockSignals(True)
                self.combo_x.setCurrentText(prev_x)
                self.combo_x.blockSignals(False)
            elif len(self.available_markers) > 0:
                self.combo_x.setCurrentIndex(0)
            if prev_y and prev_y in self.available_markers:
                self.combo_y.blockSignals(True)
                self.combo_y.setCurrentText(prev_y)
                self.combo_y.blockSignals(False)
            elif len(self.available_markers) > 1:
                self.combo_y.setCurrentIndex(1)
            if prev_z and prev_z in self.available_markers:
                self.combo_z.blockSignals(True)
                self.combo_z.setCurrentText(prev_z)
                self.combo_z.blockSignals(False)
            elif len(self.available_markers) > 2:
                self.combo_z.setCurrentIndex(2)

        if df is not None:
            self._df = df
            self._active_samples_override = []
            if self._hierarchy_compatible_with_df(df):
                self.hierarchy_root.total_cells_count = len(df)
                self.hierarchy_root.cell_mask = np.ones(len(df), dtype=bool)
                for node in self.hierarchy_root.get_all_nodes():
                    if node.scope_mask is not None and len(node.scope_mask) != len(df):
                        node.scope_mask = None
                self.hierarchy_root.recompute_masks(df)
            else:
                self.hierarchy_root = GatingHierarchyNode(
                    "Root (All Cells)",
                    total_cells_count=len(df),
                    cell_mask=np.ones(len(df), dtype=bool),
                )
            self._invalidate_caches(clear_samples=True)
            self._ensure_auto_mode_for_df(df)
            self._refresh_parent_combo()
            self._refresh_sample_list()
            if hasattr(self, "scope_bar"):
                known_samples = self._collect_known_samples(df)
                self._syncing_scope = True
                try:
                    self.scope_bar.set_samples(
                        known_samples,
                        self._get_active_samples() or None,
                        emit=False,
                    )
                finally:
                    self._syncing_scope = False
        else:
            self._ensure_auto_mode_for_df(self.get_active_dataframe())

        if not self._user_edited_output_col:
            self._set_output_col_text(
                self._resolve_default_target_col(
                    df if df is not None else self.get_active_dataframe()
                )
            )

        self._update_marker_quadrant_labels()
        self._on_params_changed()
        if (
            prev_tx is not None
            and prev_ty is not None
            and prev_x
            and prev_x == self.combo_x.currentText()
            and prev_y == self.combo_y.currentText()
        ):
            self.spin_tx.blockSignals(True)
            self.spin_tx.setValue(prev_tx)
            self.spin_tx.blockSignals(False)
            self.spin_ty.blockSignals(True)
            self.spin_ty.setValue(prev_ty)
            self.spin_ty.blockSignals(False)
            self._on_threshold_changed()

    def _resolve_parent_node(self) -> Optional[GatingHierarchyNode]:
        key = self.combo_parent_pop.currentData()
        if not key:
            key = self.combo_parent_pop.currentText().strip()
        return self.hierarchy_root.find_node(str(key))

    def _parent_row_mask(
        self, raw_df: pd.DataFrame
    ) -> tuple[np.ndarray, Optional[GatingHierarchyNode]]:
        p_node = self._resolve_parent_node()
        if (
            p_node is not None
            and p_node.cell_mask is not None
            and len(p_node.cell_mask) == len(raw_df)
        ):
            return np.asarray(p_node.cell_mask, dtype=bool), p_node
        return np.ones(len(raw_df), dtype=bool), p_node

    def _refresh_parent_combo(self):
        curr_key = self.combo_parent_pop.currentData() or self.combo_parent_pop.currentText()
        self.combo_parent_pop.blockSignals(True)
        self.combo_parent_pop.clear()
        for node in self.hierarchy_root.get_all_nodes():
            path_str = node.get_path_string()
            self.combo_parent_pop.addItem(path_str, path_str)
        idx = self.combo_parent_pop.findData(curr_key)
        if idx < 0:
            idx = self.combo_parent_pop.findText(str(curr_key))
        self.combo_parent_pop.setCurrentIndex(idx if idx >= 0 else 0)
        self.combo_parent_pop.blockSignals(False)

    def _refresh_dock_hierarchy_tree(self):
        self._preview_vec_cache = None
        self._preview_render_key = None
        self._refresh_parent_combo()

    def get_active_dataframe(self) -> Optional[pd.DataFrame]:
        """Return the highest-priority non-empty cell DataFrame from state or local cache.

        Returns:
            Active pandas DataFrame, or ``None`` if no dataset is loaded.
        """
        state = getattr(self.ctx, "state", None) if self.ctx is not None else None
        if state is not None:
            getter = getattr(state, "get_active_df", None)
            if callable(getter):
                cand = getter()
                if cand is not None and not cand.empty:
                    return cand
            for attr in ("master_df", "features_df", "current_mapped_df"):
                cand = getattr(state, attr, None)
                if cand is not None and not cand.empty:
                    return cand
        if getattr(self, "_df", None) is not None and not self._df.empty:
            return self._df
        return None

    def get_scoped_dataframe(self) -> Optional[pd.DataFrame]:
        """Return a copy of the active DataFrame filtered to the current sample scope."""
        df = self.get_active_dataframe()
        if df is None or df.empty:
            return df
        return df.loc[self._scope_row_mask(df)].copy()

    def _build_scope_key(self) -> tuple:
        if not hasattr(self, "combo_scope"):
            return ("All",)
        scope = self.combo_scope.currentText()
        if scope.startswith("Selected"):
            if getattr(self, "_scoped_samples", None):
                return ("Selected", tuple(self._scoped_samples))
            sel = self.combo_sample.currentText().strip() if hasattr(self, "combo_sample") else ""
            return ("Selected", (sel,) if sel else ())
        if scope.startswith("Active"):
            return ("Active", tuple(self._get_active_samples()))
        return ("All",)

    def _scope_row_mask(self, df: pd.DataFrame) -> np.ndarray:
        if not hasattr(self, "combo_scope"):
            return np.ones(len(df), dtype=bool)
        scope = self.combo_scope.currentText()
        scol = find_sample_column(df)
        if not scol:
            return np.ones(len(df), dtype=bool)

        targets: List[str] = []
        if scope.startswith("Selected"):
            if getattr(self, "_scoped_samples", None):
                targets = list(self._scoped_samples)
            elif hasattr(self, "combo_sample"):
                sel = self.combo_sample.currentText().strip()
                if sel:
                    targets = [sel]
        elif scope.startswith("Active"):
            targets = self._get_active_samples()
        else:
            return np.ones(len(df), dtype=bool)

        if not targets:
            return (
                np.zeros(len(df), dtype=bool)
                if scope.startswith("Selected")
                else np.ones(len(df), dtype=bool)
            )

        exact = {str(t).strip() for t in targets}
        norms = {_normalize_sample_name(t) for t in targets if _normalize_sample_name(t)}
        vals = df[scol].where(df[scol].notna(), "").astype(str).str.strip()
        return (vals.isin(exact) | vals.map(_normalize_sample_name).isin(norms)).to_numpy()

    def _get_filtered_parent_data(self) -> Optional[pd.DataFrame]:
        df = self.get_active_dataframe()
        if df is None or df.empty:
            return None

        row_mask = self._scope_row_mask(df)
        parent_mask, _node = self._parent_row_mask(df)
        return df[row_mask & parent_mask]

    @staticmethod
    def _compute_col_norm_bounds(raw_df: pd.DataFrame, col: str) -> tuple[float, float]:
        """Compute finite ``(norm_min, norm_max)`` reference bounds on ``raw_df[col]``."""
        arr = pd.to_numeric(raw_df[col], errors="coerce").to_numpy(dtype=np.float64)
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            return (0.0, 0.0)
        return (float(np.min(finite)), float(np.max(finite)))

    @classmethod
    def _transform_col_with_ref_bounds(
        cls,
        raw_df: pd.DataFrame,
        col: str,
        scale_mode: str,
        cofactor: float,
        row_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Transform ``raw_df[col]`` (or ``row_mask`` slice) using consistent cohort bounds."""
        mode_low = str(scale_mode or "").lower()
        arr_full = pd.to_numeric(raw_df[col], errors="coerce").to_numpy(dtype=np.float64)
        arr = arr_full[row_mask] if row_mask is not None else arr_full
        if "min-max" in mode_low or "minmax" in mode_low:
            finite = arr_full[np.isfinite(arr_full)]
            if finite.size == 0:
                return arr.copy()
            mn = float(np.min(finite))
            mx = float(np.max(finite))
            denom = mx - mn
            if denom <= 0.0:
                out = np.zeros_like(arr, dtype=np.float64)
                out[~np.isfinite(arr)] = np.nan
                return out
            return (arr - mn) / denom
        return np.asarray(transform_values(arr, scale_mode, cofactor=cofactor), dtype=np.float64)

    def _get_cached_full_vectors(
        self, raw_df: pd.DataFrame, col_x: str, col_y: Optional[str]
    ) -> tuple[np.ndarray, np.ndarray]:
        scale_mode = (
            self.combo_scale.currentText()
            if hasattr(self, "combo_scale")
            else "Arcsinh"
        )
        cofactor = self._current_cofactor()
        key = (id(raw_df), len(raw_df), col_x, col_y, scale_mode, cofactor)
        if (
            self._full_vec_cache is not None
            and self._full_vec_cache[0] == key
            and self._full_vec_cache[1]["raw_df"] is raw_df
        ):
            cached = self._full_vec_cache[1]
            return cached["vx"], cached["vy"]

        vx = np.ascontiguousarray(
            self._transform_col_with_ref_bounds(raw_df, col_x, scale_mode, cofactor),
            dtype=np.float64,
        )
        if col_y is not None:
            vy = np.ascontiguousarray(
                self._transform_col_with_ref_bounds(raw_df, col_y, scale_mode, cofactor),
                dtype=np.float64,
            )
        else:
            vy = np.zeros_like(vx)
        self._full_vec_cache = (key, {"vx": vx, "vy": vy, "raw_df": raw_df})
        return vx, vy

    def _get_cached_sample_codes(
        self, raw_df: pd.DataFrame, sample_col: str
    ) -> Optional[tuple]:
        key = (id(raw_df), len(raw_df), sample_col)
        if (
            self._sample_code_cache is not None
            and self._sample_code_cache[0] == key
            and self._sample_code_cache[1]["raw_df"] is raw_df
        ):
            return self._sample_code_cache[1]["payload"]

        codes, uniques = pd.factorize(raw_df[sample_col], sort=False)
        n_samples = len(uniques)
        if n_samples == 0:
            payload = None
        else:
            valid_mask = codes >= 0
            if np.all(valid_mask):
                valid_codes = np.ascontiguousarray(codes, dtype=np.intp)
                totals = np.bincount(valid_codes, minlength=n_samples)
                payload = (valid_codes, n_samples, totals, None)
            else:
                valid_codes = np.ascontiguousarray(codes[valid_mask], dtype=np.intp)
                totals = np.bincount(valid_codes, minlength=n_samples)
                payload = (valid_codes, n_samples, totals, valid_mask)
        self._sample_code_cache = (key, {"payload": payload, "raw_df": raw_df})
        return payload

    def _get_cached_preview_vectors(self, raw_df: Optional[pd.DataFrame]) -> Optional[dict]:
        if raw_df is None or raw_df.empty:
            return None
        mx = self.combo_x.currentText()
        my = self.combo_y.currentText()
        col_x = resolve_marker_col(raw_df, mx)
        col_y = resolve_marker_col(raw_df, my)
        if col_x is None:
            return None

        node = self._resolve_parent_node()
        p_key = node.get_path_string() if node is not None else self.combo_parent_pop.currentText().strip()
        scope_key = self._build_scope_key()
        scale_mode = (
            self.combo_scale.currentText()
            if hasattr(self, "combo_scale")
            else "Arcsinh"
        )
        cofactor = self._current_cofactor()
        key = (id(raw_df), len(raw_df), p_key, scope_key, col_x, col_y, scale_mode, cofactor)
        if (
            self._preview_vec_cache is not None
            and self._preview_vec_cache[0] == key
            and self._preview_vec_cache[1]["raw_df"] is raw_df
        ):
            return self._preview_vec_cache[1]

        row_mask = self._scope_row_mask(raw_df)
        if node and node.cell_mask is not None and len(node.cell_mask) == len(raw_df):
            row_mask = row_mask & node.cell_mask

        x_raw = self._transform_col_with_ref_bounds(
            raw_df, col_x, scale_mode, cofactor, row_mask=row_mask
        )
        vx_1d = np.ascontiguousarray(x_raw[np.isfinite(x_raw)], dtype=np.float64)
        if col_y is not None:
            y_raw = self._transform_col_with_ref_bounds(
                raw_df, col_y, scale_mode, cofactor, row_mask=row_mask
            )
            vy_1d = np.ascontiguousarray(y_raw[np.isfinite(y_raw)], dtype=np.float64)
            valid_mask = np.isfinite(x_raw) & np.isfinite(y_raw)
            vx = np.ascontiguousarray(x_raw[valid_mask], dtype=np.float64)
            vy = np.ascontiguousarray(y_raw[valid_mask], dtype=np.float64)
        else:
            valid_mask = np.isfinite(x_raw)
            vx = vx_1d
            vy = np.zeros_like(vx)
            vy_1d = np.zeros((0,), dtype=np.float64)

        entry = {
            "key": key,
            "vx": vx,
            "vy": vy,
            "valid_mask": valid_mask,
            "vx_1d": vx_1d,
            "vy_1d": vy_1d,
            "row_mask": row_mask,
            "col_x": col_x,
            "col_y": col_y,
            "raw_df": raw_df,
        }
        self._preview_vec_cache = (key, entry)
        return entry

    def _on_target_pop_changed(self):
        txt = self.combo_target_pop.currentText()
        mx = self.combo_x.currentText()
        my = self.combo_y.currentText()
        if "Double Positive" in txt or "Q2" in txt:
            self.txt_phenotype_name.setText(f"{mx}+ {my}+")
        elif "Q1" in txt:
            self.txt_phenotype_name.setText(f"{mx}- {my}+")
        elif "Q4" in txt:
            self.txt_phenotype_name.setText(f"{mx}+ {my}-")
        elif "Q3" in txt:
            self.txt_phenotype_name.setText(f"{mx}- {my}-")
        elif "(Positive)" in txt:
            self.txt_phenotype_name.setText(f"{mx}+")
        elif "(Negative)" in txt:
            self.txt_phenotype_name.setText(f"{mx}-")
        self._update_quality_readout()

    def _transform_vector(self, arr: np.ndarray) -> np.ndarray:
        scale_mode = (
            self.combo_scale.currentText()
            if hasattr(self, "combo_scale")
            else "Arcsinh"
        )
        return transform_values(arr, scale_mode, cofactor=self._current_cofactor())

    def _auto_threshold(self, axis: str, method: Optional[str] = None):
        raw_df = self.get_active_dataframe()
        cache = self._get_cached_preview_vectors(raw_df)
        if cache is None:
            return
        method_key = (
            AUTO_THRESHOLD_METHODS.get(method, method)
            if method is not None
            else self._selected_auto_method()
        )
        vals = cache["vx_1d"] if axis == "x" else cache["vy_1d"]
        if len(vals) == 0:
            return
        val = compute_optimal_threshold(vals, method_key)
        if axis == "x":
            self.spin_tx.setValue(float(val))
        else:
            self.spin_ty.setValue(float(val))

    def _update_marker_quadrant_labels(self):
        mx = self.combo_x.currentText() or "X"
        my = self.combo_y.currentText() or "Y"
        mode = self.combo_mode.currentText()

        is_3d = mode.startswith("3D")
        is_1d = mode.startswith("1D")
        self.container_dock_z.setVisible(is_3d)
        self.combo_y.setEnabled(not is_1d)
        self.spin_ty.setEnabled(not is_1d)
        if hasattr(self, "btn_auto_y"):
            self.btn_auto_y.setEnabled(not is_1d)

        if is_1d:
            pop_items = [f"{mx}+ (Positive)", f"{mx}- (Negative)"]
        else:
            pop_items = [
                f"Q2 ({mx}+ {my}+) Double Positive",
                f"Q1 ({mx}- {my}+)",
                f"Q4 ({mx}+ {my}-)",
                f"Q3 ({mx}- {my}-) Double Negative",
            ]

        self.combo_target_pop.blockSignals(True)
        self.combo_target_pop.clear()
        self.combo_target_pop.addItems(pop_items)
        self.combo_target_pop.setCurrentIndex(0)
        self.combo_target_pop.blockSignals(False)

        if is_1d:
            self.txt_phenotype_name.setPlaceholderText(f"e.g. {mx}+ Cells")
            self.txt_phenotype_name.setText(f"{mx}+")
        else:
            self.txt_phenotype_name.setPlaceholderText(f"e.g. {mx}+ {my}+ Cells")
            self.txt_phenotype_name.setText(f"{mx}+ {my}+")

    def _on_params_changed(self):
        self._preview_vec_cache = None
        self._preview_render_key = None
        self._update_marker_quadrant_labels()
        raw_df = self.get_active_dataframe()
        self._ensure_auto_mode_for_df(raw_df)
        cache = self._get_cached_preview_vectors(raw_df)
        if cache is not None:
            method_key = self._selected_auto_method()
            if len(cache["vx_1d"]) > 0:
                tx = compute_optimal_threshold(cache["vx_1d"], method_key)
                self.spin_tx.blockSignals(True)
                self.spin_tx.setValue(float(tx))
                self.spin_tx.blockSignals(False)
            if len(cache["vy_1d"]) > 0:
                ty = compute_optimal_threshold(cache["vy_1d"], method_key)
                self.spin_ty.blockSignals(True)
                self.spin_ty.setValue(float(ty))
                self.spin_ty.blockSignals(False)

        self._render_preview()

    def _on_threshold_changed(self):
        raw_df = self.get_active_dataframe()
        cache = self._get_cached_preview_vectors(raw_df)
        mode = self.combo_mode.currentText()
        if (
            cache is not None
            and self._preview_line_x is not None
            and self._preview_render_key == (*cache["key"], mode)
        ):
            tx = self.spin_tx.value()
            ty = self.spin_ty.value()
            self._preview_line_x.set_xdata([tx, tx])
            if self._preview_line_y is not None:
                self._preview_line_y.set_ydata([ty, ty])
            self._update_preview_quad_label(cache, tx, ty, mode)
            self.canvas.draw_idle()
            self._update_quality_readout()
        else:
            self._render_preview()

    def _update_preview_quad_label(self, cache: dict, tx: float, ty: float, mode: str) -> None:
        mx = self.combo_x.currentText()
        my = self.combo_y.currentText()
        if mode.startswith("1D"):
            vx = cache["vx_1d"]
            total = len(vx)
            pos_cnt = int(np.count_nonzero(vx >= tx)) if total > 0 else 0
            neg_cnt = total - pos_cnt
            p_pos = (pos_cnt / total) * 100.0 if total > 0 else 0.0
            p_neg = (neg_cnt / total) * 100.0 if total > 0 else 0.0
            self.lbl_quad_info.setText(
                f"{mx}+: {pos_cnt:,} ({p_pos:.1f}%) | {mx}-: {neg_cnt:,} ({p_neg:.1f}%)"
            )
            return

        vx = cache["vx"]
        vy = cache["vy"]
        total = len(vx)
        if total == 0:
            self.lbl_quad_info.setText(f"Q2 ({mx}+ {my}+): 0 (0.0%) | Q1: 0 (0.0%)")
            return
        y_pos = vy >= ty
        q2_cnt = int(np.count_nonzero((vx >= tx) & y_pos))
        q1_cnt = int(np.count_nonzero(y_pos)) - q2_cnt
        p2 = (q2_cnt / total) * 100.0
        p1 = (q1_cnt / total) * 100.0
        self.lbl_quad_info.setText(
            f"Q2 ({mx}+ {my}+): {q2_cnt:,} ({p2:.1f}%) | Q1: {q1_cnt:,} ({p1:.1f}%)"
        )

    def _render_preview(self):
        self.figure.clear()
        self._preview_ax = None
        self._preview_line_x = None
        self._preview_line_y = None
        self._preview_render_key = None

        raw_df = self.get_active_dataframe()
        self._ensure_auto_mode_for_df(raw_df)
        cache = self._get_cached_preview_vectors(raw_df)
        if cache is None or not np.any(cache["row_mask"]):
            ax = self.figure.add_subplot(111)
            ax.set_facecolor(COLOR_WELL_BG)
            ax.text(
                0.5,
                0.5,
                "No data available",
                color=COLOR_MUTED,
                ha="center",
                va="center",
                fontsize=10,
            )
            self._preview_ax = ax
            self.canvas.draw_idle()
            self._update_quality_readout()
            return

        mx = self.combo_x.currentText()
        my = self.combo_y.currentText()
        mode = self.combo_mode.currentText()
        tx = self.spin_tx.value()
        ty = self.spin_ty.value()

        ax = self.figure.add_subplot(111)
        ax.set_facecolor(COLOR_WELL_BG)

        if mode.startswith("1D"):
            vx_1d = cache["vx_1d"]
            if len(vx_1d) > 0:
                ax.hist(
                    vx_1d, bins=50, color=COLOR_PRIMARY, edgecolor=COLOR_WELL_BG, alpha=0.85
                )
            ax.set_xlabel(mx, color=COLOR_TEXT_HEADER, fontsize=9)
            ax.set_ylabel("Count", color=COLOR_TEXT_HEADER, fontsize=9)
            ax.tick_params(colors=COLOR_MUTED, labelsize=8)
            for sp in ax.spines.values():
                sp.set_color(COLOR_CARD_BORDER)
            ax.grid(True, color=COLOR_CARD_BORDER, linestyle="--", linewidth=0.5, alpha=0.5)
            self._preview_line_x = ax.axvline(
                tx, color=COLOR_DANGER, linestyle="--", linewidth=1.5
            )
        else:
            vx = cache["vx"]
            vy = cache["vy"]
            if len(vx) > 0:
                if "Density" in mode or "High-Throughput" in mode:
                    density, x0, x1, y0, y1 = _fast_hist2d_log1p(vx, vy, bins=160)
                    ax.imshow(
                        density,
                        origin="lower",
                        aspect="auto",
                        cmap="inferno",
                        extent=[x0, x1, y0, y1],
                        interpolation="nearest",
                    )
                else:
                    if len(vx) > 6000:
                        step = max(2, (len(vx) + 5999) // 6000)
                        vx_p, vy_p = vx[::step], vy[::step]
                    else:
                        vx_p, vy_p = vx, vy
                    ax.scatter(
                        vx_p,
                        vy_p,
                        c=COLOR_PRIMARY,
                        s=4,
                        alpha=0.45,
                        edgecolors="none",
                        rasterized=True,
                    )
            ax.set_xlabel(mx, color=COLOR_TEXT_HEADER, fontsize=9)
            ax.set_ylabel(my, color=COLOR_TEXT_HEADER, fontsize=9)
            ax.tick_params(colors=COLOR_MUTED, labelsize=8)
            for sp in ax.spines.values():
                sp.set_color(COLOR_CARD_BORDER)
            ax.grid(True, color=COLOR_CARD_BORDER, linestyle="--", linewidth=0.5, alpha=0.5)
            self._preview_line_x = ax.axvline(
                tx, color=COLOR_DANGER, linestyle="--", linewidth=1.5
            )
            self._preview_line_y = ax.axhline(
                ty, color=COLOR_INFO, linestyle="--", linewidth=1.5
            )

        self._preview_ax = ax
        self._preview_render_key = (*cache["key"], mode)
        self._update_preview_quad_label(cache, tx, ty, mode)

        self.figure.subplots_adjust(left=0.17, right=0.96, top=0.95, bottom=0.20)
        self.canvas.draw_idle()

        # Update Gating Quality Readouts
        self._update_quality_readout()

    @staticmethod
    def _compute_dock_gate_mask(
        vx: np.ndarray, vy: np.ndarray, tx: float, ty: float, target_pop: str
    ) -> np.ndarray:
        if "Inside Shape" in target_pop or "Inside Polygon" in target_pop:
            return np.zeros(len(vx), dtype=bool)
        if "Q2" in target_pop:
            return (vx >= tx) & (vy >= ty)
        if "Q1" in target_pop:
            return (vx < tx) & (vy >= ty)
        if "Q4" in target_pop:
            return (vx >= tx) & (vy < ty)
        if "Q3" in target_pop:
            return (vx < tx) & (vy < ty)
        if "(Negative)" in target_pop:
            return vx < tx
        return vx >= tx

    @staticmethod
    def _format_dock_criteria(
        mx: str, my: str, tx: float, ty: float, target_pop: str
    ) -> str:
        if "Inside Shape" in target_pop or "Inside Polygon" in target_pop:
            return "Shape gate (Studio only)"
        if "Q2" in target_pop:
            return f"{mx} >= {tx:.2f} & {my} >= {ty:.2f}"
        if "Q1" in target_pop:
            return f"{mx} < {tx:.2f} & {my} >= {ty:.2f}"
        if "Q4" in target_pop:
            return f"{mx} >= {tx:.2f} & {my} < {ty:.2f}"
        if "Q3" in target_pop:
            return f"{mx} < {tx:.2f} & {my} < {ty:.2f}"
        if "(Negative)" in target_pop:
            return f"{mx} < {tx:.2f}"
        return f"{mx} >= {tx:.2f}"

    def _update_quality_readout(self):
        raw_df = self.get_active_dataframe()
        if raw_df is None or raw_df.empty:
            self.lbl_sep_quality.setText("No data")
            self.lbl_cohort_summary.setText("Cohort Impact: No data")
            self.lbl_core_hetero.setText("Core Heterogeneity: No data")
            return

        mx = self.combo_x.currentText()
        my = self.combo_y.currentText()
        col_x = resolve_marker_col(raw_df, mx)
        col_y = resolve_marker_col(raw_df, my)
        if col_x is None:
            return

        vx, vy = self._get_cached_full_vectors(raw_df, col_x, col_y)
        scope_mask = self._scope_row_mask(raw_df)
        parent_mask, p_node = self._parent_row_mask(raw_df)
        has_child_parent = (
            p_node is not None
            and p_node.parent is not None
            and len(parent_mask) == len(raw_df)
        )
        eff_parent_mask = (parent_mask & scope_mask) if has_child_parent else scope_mask
        tx = self.spin_tx.value()
        vx_eval = vx[eff_parent_mask] if np.any(eff_parent_mask) else vx[scope_mask]
        lbl_q, color_hex, score = assess_gating_quality(vx_eval, tx)
        self.lbl_sep_quality.setText(f"{lbl_q} (Score: {score:.1f})")
        self.lbl_sep_quality.setStyleSheet(
            f"color: {color_hex}; font-weight: bold; font-size: 11px;"
        )

        ty = self.spin_ty.value()
        target_pop = self.combo_target_pop.currentText()
        raw_mask = self._compute_dock_gate_mask(vx, vy, tx, ty, target_pop)
        mask = raw_mask & eff_parent_mask

        pos_cnt = int(np.count_nonzero(mask))
        tot_cnt = int(np.count_nonzero(eff_parent_mask))
        pct = (pos_cnt / tot_cnt) * 100.0 if tot_cnt > 0 else 0.0
        self.lbl_cohort_summary.setText(
            f"Cohort Impact: {pos_cnt:,} / {tot_cnt:,} cells ({pct:.1f}%)"
        )

        sample_col = find_sample_column(raw_df)
        if sample_col:
            sample_info = self._get_cached_sample_codes(raw_df, sample_col)
            if sample_info is not None:
                codes, n_samples, _sample_totals, valid_sample_mask = sample_info
                w_parent = (
                    eff_parent_mask[valid_sample_mask]
                    if valid_sample_mask is not None
                    else eff_parent_mask
                )
                eff_totals = np.bincount(codes, weights=w_parent, minlength=n_samples)
                w_mask = mask[valid_sample_mask] if valid_sample_mask is not None else mask
                pos_counts = np.bincount(codes, weights=w_mask, minlength=n_samples)
                nonzero = eff_totals > 0
                if np.any(nonzero):
                    core_pcts = (pos_counts[nonzero] / eff_totals[nonzero]) * 100.0
                    mn_p = float(np.min(core_pcts))
                    mx_p = float(np.max(core_pcts))
                    mean_p = float(np.mean(core_pcts))
                    std_p = float(np.std(core_pcts, ddof=1)) if core_pcts.size > 1 else 0.0
                    outliers = int(
                        np.count_nonzero(np.abs(core_pcts - mean_p) > 2.0 * max(std_p, 1e-4))
                    )
                    outlier_text = f" | Outlier Cores: {outliers}" if outliers > 0 else ""
                    self.lbl_core_hetero.setText(
                        f"Range: {mn_p:.1f}% - {mx_p:.1f}% | "
                        f"Mean: {mean_p:.1f}% \u00b1 {std_p:.1f}%{outlier_text}"
                    )
        else:
            self.lbl_core_hetero.setText("Single-sample dataset loaded.")

    def _apply_gate(self):
        label_name = self.txt_phenotype_name.text().strip()
        mx = self.combo_x.currentText()
        my = self.combo_y.currentText()
        if not label_name:
            label_name = f"{mx}+ {my}+"

        raw_df = self.get_active_dataframe()
        if raw_df is None or raw_df.empty:
            QMessageBox.warning(self, "No Data", "No active cell dataframe found.")
            return

        col_x = resolve_marker_col(raw_df, mx)
        col_y = resolve_marker_col(raw_df, my)
        if col_x is None:
            QMessageBox.warning(
                self, "Missing Marker", f"Marker '{mx}' was not found in active data."
            )
            return

        tx = self.spin_tx.value()
        ty = self.spin_ty.value()
        target_pop = self.combo_target_pop.currentText()
        if "Inside Shape" in target_pop or "Inside Polygon" in target_pop:
            QMessageBox.information(
                self,
                "Shape Gate Notice",
                "Draw and apply shape gates inside the Manual Gating Studio window.",
            )
            return

        vx, vy = self._get_cached_full_vectors(raw_df, col_x, col_y)
        mask = self._compute_dock_gate_mask(vx, vy, tx, ty, target_pop)

        parent_mask, p_node = self._parent_row_mask(raw_df)
        p_name = p_node.get_path_string() if p_node else self.combo_parent_pop.currentText().strip()
        scope_mask = self._scope_row_mask(raw_df)
        final_mask = parent_mask & mask & scope_mask

        match_cnt = int(np.count_nonzero(final_mask))
        if match_cnt == 0:
            if hasattr(self, "lbl_apply_dock_feedback"):
                self.lbl_apply_dock_feedback.setText("No cells matched this cutoff.")
                self.lbl_apply_dock_feedback.setStyleSheet(
                    f"color: {COLOR_DANGER}; font-weight: bold; font-size: 11px;"
                )
            return

        scale_mode = (
            self.combo_scale.currentText()
            if hasattr(self, "combo_scale")
            else "Arcsinh"
        )
        cofactor = self._current_cofactor()
        is_1d = self.combo_mode.currentText().startswith("1D")
        dir_x = (
            "<"
            if ("Negative" in target_pop or "Q1" in target_pop or "Q3" in target_pop)
            else "above"
        )
        dir_y = "<" if ("Q3" in target_pop or "Q4" in target_pop) else "above"
        resolved_parent_name = (
            p_node.get_path_string()
            if (p_node is not None and p_node.parent is not None)
            else None
        )
        gate_meta: dict = {
            "gate_type": "1d" if is_1d else "quadrant",
            "scale_mode": scale_mode,
            "cofactor": cofactor,
        }
        scale_low = str(scale_mode or "").lower()
        if "min-max" in scale_low or "minmax" in scale_low:
            mn_x, mx_x = self._compute_col_norm_bounds(raw_df, col_x)
            norm_bounds_map = {mx: [mn_x, mx_x]}
            gate_meta["norm_min"] = mn_x
            gate_meta["norm_max"] = mx_x
            gate_meta["norm_min_x"] = mn_x
            gate_meta["norm_max_x"] = mx_x
            if not is_1d and col_y is not None:
                mn_y, mx_y = self._compute_col_norm_bounds(raw_df, col_y)
                norm_bounds_map[my] = [mn_y, mx_y]
                gate_meta["norm_min_y"] = mn_y
                gate_meta["norm_max_y"] = mx_y
            gate_meta["norm_bounds"] = norm_bounds_map
        gate_def = GateDefinition(
            name=label_name,
            marker=mx,
            threshold=float(tx),
            direction=dir_x,
            marker_y=None if is_1d else my,
            threshold_y=None if is_1d else float(ty),
            direction_y=dir_y,
            parent_name=resolved_parent_name,
            color=self.selected_color,
            metadata=gate_meta,
        )
        GatingHierarchyNode(
            name=label_name,
            parent=p_node or self.hierarchy_root,
            cell_mask=final_mask,
            color=self.selected_color,
            markers=(mx,) if is_1d else (mx, my),
            criteria_desc=self._format_dock_criteria(mx, my, tx, ty, target_pop),
            total_cells_count=match_cnt,
            gate_definition=gate_def,
            scope_mask=scope_mask,
        )
        self._refresh_dock_hierarchy_tree()

        if self._user_edited_output_col and hasattr(self, "combo_col"):
            raw_target = self.combo_col.currentText().strip()
            if (
                raw_target
                and raw_target.lower() not in _PROTECTED_GT_COLS
                and not raw_target.startswith("(")
            ):
                target_col = raw_target
            else:
                target_col = self._resolve_default_target_col(raw_df)
        else:
            target_col = self._resolve_default_target_col(raw_df)
        self._set_output_col_text(target_col)

        if target_col not in raw_df.columns:
            raw_df[target_col] = "Unassigned"
        if raw_df[target_col].dtype.name == "category":
            if label_name not in raw_df[target_col].cat.categories:
                raw_df[target_col] = raw_df[target_col].cat.add_categories([label_name])
        raw_df.loc[final_mask, target_col] = label_name
        self.hierarchy_root.record_governed_scope(target_col, scope_mask)
        sync_fn = getattr(getattr(self.ctx, "state", None), "sync_phenotype_column", None)
        if callable(sync_fn):
            sync_fn(target_col, raw_df)

        self.on_gate_applied(
            {
                "label": label_name,
                "color": self.selected_color,
                "target_col": target_col,
                "count": match_cnt,
                "pct": (match_cnt / len(raw_df)) * 100.0,
                "markers": (mx, my),
                "mask": final_mask,
            }
        )

        scope_txt = self.combo_scope.currentText() if hasattr(self, "combo_scope") else SCOPE_ALL
        iris_log(
            "IRIS-Phenotyper",
            "Manual Gating",
            f"Applied gate '{label_name}' ({mx}/{my}) to {match_cnt:,} "
            f"cells -> '{target_col}' (scope={scope_txt}).",
        )

        if hasattr(self, "lbl_apply_dock_feedback"):
            self.lbl_apply_dock_feedback.setText(
                f"Applied '{label_name}' to {match_cnt:,} cells (Parent: {p_name})."
            )
            self.lbl_apply_dock_feedback.setStyleSheet(
                f"color: {CONFIDENCE_HIGH_COLOR}; font-weight: bold; font-size: 11px;"
            )

    def on_gate_applied(self, gate_info: dict):
        """Sync newly applied gate metadata to state colors, legend, canvas, and marker explorer.

        Args:
            gate_info: Dictionary containing ``label``, ``color``, and ``target_col``.
        """
        label_name = str(gate_info.get("label") or "").strip()
        color = gate_info.get("color", "#00E5FF")
        target_col = gate_info.get("target_col", "CellType")
        defer_refresh = bool(gate_info.get("defer_refresh", False))

        self._set_output_col_text(target_col)
        if (
            self.popup_dialog is not None
            and hasattr(self.popup_dialog, "combo_col")
            and self.popup_dialog.combo_col.currentText().strip() != target_col
        ):
            self.popup_dialog.combo_col.blockSignals(True)
            if self.popup_dialog.combo_col.findText(target_col) == -1:
                self.popup_dialog.combo_col.addItem(target_col)
            self.popup_dialog.combo_col.setCurrentText(target_col)
            self.popup_dialog.combo_col.blockSignals(False)

        if self.ctx is None:
            if not defer_refresh:
                self.phenotypesUpdated.emit()
            return

        state = getattr(self.ctx, "state", None)
        if label_name:
            if state is not None and hasattr(state, "celltype_colors") and isinstance(
                state.celltype_colors, dict
            ):
                state.celltype_colors[label_name] = color
                state.celltype_colors[label_name.lower()] = color
            color_svc = getattr(self.ctx, "color_svc", None)
            if color_svc is not None and hasattr(color_svc, "celltype_colors") and isinstance(
                color_svc.celltype_colors, dict
            ):
                color_svc.celltype_colors[label_name] = color
                color_svc.celltype_colors[label_name.lower()] = color

        for ref_widget in (
            getattr(self.ctx, "control_widget", None),
            getattr(self.ctx, "comparison_widget", None),
        ):
            cb = getattr(ref_widget, "combo_ref", None) if ref_widget is not None else None
            if cb is not None:
                cb.blockSignals(True)
                p_idx = cb.findText("(No Phenotype Column)")
                if isinstance(p_idx, int) and p_idx >= 0 and hasattr(cb, "removeItem"):
                    cb.removeItem(p_idx)
                if cb.findText(target_col) == -1:
                    cb.addItem(target_col)
                cb.setCurrentText(target_col)
                if hasattr(cb, "setEnabled"):
                    cb.setEnabled(True)
                cb.blockSignals(False)

        if defer_refresh:
            return

        multi_svc = getattr(self.ctx, "multi_sample_svc", None)
        if multi_svc is not None:
            self._updating_canvas = True
            try:
                multi_svc.update_phenotypes_on_canvas()
            except Exception:
                pass
            finally:
                self._updating_canvas = False
        elif hasattr(self.ctx, "legend_widget") and self.ctx.legend_widget and label_name:
            self.ctx.legend_widget.add_ref_ct_row(None, label_name, color)

        df = self.get_active_dataframe()
        markers_list = (
            getattr(state, "markers", None) if state is not None else None
        ) or self.available_markers
        if hasattr(self.ctx, "marker_widget") and self.ctx.marker_widget:
            try:
                self.ctx.marker_widget.set_data(
                    df=df,
                    markers=markers_list,
                    celltype_col=target_col,
                )
            except Exception:
                pass

        analyzer_panel = getattr(self.ctx, "analyzer_panel", None)
        if analyzer_panel is not None:
            try:
                analyzer_panel.set_data(
                    df=df,
                    markers=markers_list,
                    celltype_col=target_col,
                    ctx=self.ctx,
                )
            except Exception:
                pass

        self.phenotypesUpdated.emit()

    def _on_impact_sample_selected(self, sample_name: str) -> None:
        if self.ctx and hasattr(self.ctx, "control_widget") and self.ctx.control_widget:
            combo = getattr(self.ctx.control_widget, "combo_sample", None)
            if combo is not None:
                idx = combo.findText(sample_name)
                if idx >= 0:
                    combo.setCurrentIndex(idx)

    def open_popup_window(self, tab_index: Optional[int] = None) -> None:
        """Open the interactive Manual Gating Studio dialog and focus a tab.

        Args:
            tab_index: Optional zero-based tab index to select after syncing.
        """
        if self.popup_dialog is None:
            self.popup_dialog = GatingStudioDialog(parent=self.window(), host_widget=self)
            self.popup_dialog.gateApplied.connect(self.on_gate_applied)
        self.popup_dialog._sync_from_host()
        if isinstance(tab_index, int) and not isinstance(tab_index, bool):
            n_tabs = self.popup_dialog.tabs.count()
            if n_tabs > 0:
                clamped = max(0, min(int(tab_index), n_tabs - 1))
                self.popup_dialog.tabs.setCurrentIndex(clamped)
        self.popup_dialog.show()
        self.popup_dialog.raise_()
        self.popup_dialog.activateWindow()

    def open_impact_window(self):
        """Open the Cohort Gating Assessment dialog with the current gate mask."""
        if self.impact_dialog is None:
            self.impact_dialog = SampleImpactDialog(parent=self.window())
            self.impact_dialog.sampleSelected.connect(self._on_impact_sample_selected)

        raw_df = self.get_active_dataframe()
        if raw_df is not None and not raw_df.empty:
            mx = self.combo_x.currentText()
            my = self.combo_y.currentText()
            col_x = resolve_marker_col(raw_df, mx)
            col_y = resolve_marker_col(raw_df, my)
            if col_x is not None:
                vx, vy = self._get_cached_full_vectors(raw_df, col_x, col_y)
            else:
                vx = np.zeros(len(raw_df), dtype=np.float64)
                vy = np.zeros_like(vx)
            tx = self.spin_tx.value()
            ty = self.spin_ty.value()
            target_pop = self.combo_target_pop.currentText()
            mask = self._compute_dock_gate_mask(vx, vy, tx, ty, target_pop)

            parent_mask, p_node = self._parent_row_mask(raw_df)
            has_child_parent = (
                p_node is not None
                and p_node.parent is not None
                and len(parent_mask) == len(raw_df)
            )
            mask_impact = mask & parent_mask if has_child_parent else mask
            parent_lbl = p_node.get_path_string() if has_child_parent else None

            lbl = self.txt_phenotype_name.text().strip() or target_pop
            self.impact_dialog.update_distribution(
                df=raw_df,
                positive_mask=mask_impact,
                gate_label=lbl,
                mx=mx,
                my=my,
                selected_samples=self._get_selected_samples(),
                active_sample=self._get_active_sample(),
                parent_mask=parent_mask if has_child_parent else None,
                parent_label=parent_lbl,
            )

        self.impact_dialog.show()
        self.impact_dialog.raise_()
        self.impact_dialog.activateWindow()

    def export_ui_state(self) -> dict:
        """Export Manual Gating hierarchy tree, scale/cofactor, axes, and cutoffs."""
        nodes_out: List[dict] = []
        root_name = "Root (All Cells)"
        if self.hierarchy_root is not None:
            root_name = str(self.hierarchy_root.name or "Root (All Cells)")
            for node in self.hierarchy_root.get_all_nodes():
                if node.parent is None:
                    continue
                parent_path = (
                    None
                    if node.parent is self.hierarchy_root
                    else node.parent.get_path_string()
                )
                gdef_dict = (
                    node.gate_definition.to_dict()
                    if node.gate_definition is not None
                    else None
                )
                pos_idx = (
                    np.flatnonzero(node.cell_mask).astype(int).tolist()
                    if (gdef_dict is None and node.cell_mask is not None)
                    else None
                )
                scope_idx = (
                    np.flatnonzero(node.scope_mask).astype(int).tolist()
                    if (
                        node.scope_mask is not None
                        and not bool(np.all(node.scope_mask))
                    )
                    else None
                )
                mask_len = (
                    int(len(node.cell_mask))
                    if node.cell_mask is not None
                    else int(node.total_cells_count or 0)
                )
                nodes_out.append(
                    {
                        "name": str(node.name),
                        "parent_path": parent_path,
                        "color": str(node.color),
                        "markers": [str(m) for m in (node.markers or ())],
                        "criteria_desc": str(node.criteria_desc or ""),
                        "gate_definition": gdef_dict,
                        "positive_indices": pos_idx,
                        "scope_indices": scope_idx,
                        "mask_len": mask_len,
                    }
                )

        scope_mode = (
            self.scope_bar.get_scope_mode()
            if hasattr(self, "scope_bar")
            else self.combo_scope.currentText()
        )
        scoped_samples = (
            self.scope_bar.get_checked_samples()
            if hasattr(self, "scope_bar")
            else list(self._scoped_samples)
        )
        return {
            "hierarchy": {
                "root_name": root_name,
                "nodes": nodes_out,
            },
            "mode": self.combo_mode.currentText(),
            "user_selected_mode": bool(self._user_selected_mode),
            "marker_x": self.combo_x.currentText(),
            "marker_y": self.combo_y.currentText(),
            "marker_z": self.combo_z.currentText(),
            "scale": self.combo_scale.currentText(),
            "cofactor": float(self.spin_cofactor.value()),
            "auto_method": self.combo_auto_method.currentText(),
            "tx": float(self.spin_tx.value()),
            "ty": float(self.spin_ty.value()),
            "parent_pop": str(
                self.combo_parent_pop.currentData()
                or self.combo_parent_pop.currentText()
                or ""
            ),
            "target_pop": self.combo_target_pop.currentText(),
            "phenotype_name": self.txt_phenotype_name.text(),
            "selected_color": str(self.selected_color),
            "output_col": self.combo_col.currentText(),
            "user_edited_output_col": bool(self._user_edited_output_col),
            "scope_mode": scope_mode,
            "scoped_samples": list(scoped_samples),
        }

    def apply_ui_state(self, cfg: dict) -> None:
        """Restore Manual Gating hierarchy tree, scale/cofactor, axes, and cutoffs."""
        if not isinstance(cfg, dict):
            return
        self._restored_from_session = True
        raw_df = self.get_active_dataframe()
        n_rows = len(raw_df) if raw_df is not None else 0

        h_cfg = cfg.get("hierarchy")
        if isinstance(h_cfg, dict):
            h_nodes = h_cfg.get("nodes") or []
            if h_nodes or not (self.hierarchy_root and self.hierarchy_root.children):
                root = GatingHierarchyNode(
                    str(h_cfg.get("root_name") or "Root (All Cells)"),
                    total_cells_count=n_rows,
                    cell_mask=np.ones(n_rows, dtype=bool) if n_rows > 0 else None,
                )
                for item in h_nodes:
                    if not isinstance(item, dict):
                        continue
                    p_path = item.get("parent_path")
                    p_node = root.find_by_path(str(p_path)) if p_path else root
                    if p_node is None:
                        p_node = root
                    gdef_raw = item.get("gate_definition")
                    gdef = (
                        GateDefinition.from_dict(gdef_raw)
                        if isinstance(gdef_raw, dict)
                        else None
                    )
                    item_len = int(item.get("mask_len", n_rows) or 0)
                    scope_mask: Optional[np.ndarray] = None
                    if (
                        isinstance(item.get("scope_indices"), list)
                        and n_rows > 0
                        and item_len == n_rows
                    ):
                        scope_mask = np.zeros(n_rows, dtype=bool)
                        valid_s = [int(i) for i in item["scope_indices"] if 0 <= int(i) < n_rows]
                        if valid_s:
                            scope_mask[valid_s] = True
                    cell_mask: Optional[np.ndarray] = None
                    if (
                        gdef is None
                        and isinstance(item.get("positive_indices"), list)
                        and n_rows > 0
                        and item_len == n_rows
                    ):
                        cell_mask = np.zeros(n_rows, dtype=bool)
                        valid_p = [
                            int(i) for i in item["positive_indices"] if 0 <= int(i) < n_rows
                        ]
                        if valid_p:
                            cell_mask[valid_p] = True
                    markers_tup = tuple(str(m) for m in (item.get("markers") or ()) if str(m))
                    GatingHierarchyNode(
                        name=str(item.get("name") or "Gate"),
                        parent=p_node,
                        cell_mask=cell_mask,
                        color=str(item.get("color") or "#00E5FF"),
                        markers=markers_tup,
                        criteria_desc=str(item.get("criteria_desc") or ""),
                        total_cells_count=n_rows,
                        gate_definition=gdef,
                        scope_mask=scope_mask,
                    )
                if raw_df is not None and not raw_df.empty:
                    root.recompute_masks(raw_df)
                self.hierarchy_root = root
                self._refresh_dock_hierarchy_tree()

        if "scale" in cfg and self.combo_scale.findText(str(cfg["scale"])) >= 0:
            self.combo_scale.blockSignals(True)
            self.combo_scale.setCurrentText(str(cfg["scale"]))
            self.combo_scale.blockSignals(False)
            self.spin_cofactor.setEnabled("arcsinh" in str(cfg["scale"]).lower())
        if "cofactor" in cfg and cfg["cofactor"] is not None:
            self.spin_cofactor.blockSignals(True)
            self.spin_cofactor.setValue(float(cfg["cofactor"]))
            self.spin_cofactor.blockSignals(False)

        if "user_selected_mode" in cfg:
            self._user_selected_mode = bool(cfg["user_selected_mode"])
        if "mode" in cfg and self.combo_mode.findText(str(cfg["mode"])) >= 0:
            self.combo_mode.blockSignals(True)
            self.combo_mode.setCurrentText(str(cfg["mode"]))
            self.combo_mode.blockSignals(False)

        for key, combo in (
            ("marker_x", self.combo_x),
            ("marker_y", self.combo_y),
            ("marker_z", self.combo_z),
        ):
            val = str(cfg.get(key) or "")
            if val and combo.findText(val) >= 0:
                combo.blockSignals(True)
                combo.setCurrentText(val)
                combo.blockSignals(False)

        if "auto_method" in cfg and self.combo_auto_method.findText(str(cfg["auto_method"])) >= 0:
            self.combo_auto_method.blockSignals(True)
            self.combo_auto_method.setCurrentText(str(cfg["auto_method"]))
            self.combo_auto_method.blockSignals(False)

        p_pop = str(cfg.get("parent_pop") or "")
        if p_pop:
            idx_p = self.combo_parent_pop.findData(p_pop)
            if idx_p < 0:
                idx_p = self.combo_parent_pop.findText(p_pop)
            if idx_p >= 0:
                self.combo_parent_pop.blockSignals(True)
                self.combo_parent_pop.setCurrentIndex(idx_p)
                self.combo_parent_pop.blockSignals(False)

        if "scope_mode" in cfg:
            try:
                self.set_scope_samples(
                    str(cfg["scope_mode"]),
                    cfg.get("scoped_samples"),
                    emit=False,
                )
            except Exception:
                pass

        self._invalidate_caches(clear_samples=False)
        self._on_params_changed()

        t_pop = str(cfg.get("target_pop") or "")
        if t_pop and self.combo_target_pop.findText(t_pop) >= 0:
            self.combo_target_pop.blockSignals(True)
            self.combo_target_pop.setCurrentText(t_pop)
            self.combo_target_pop.blockSignals(False)

        if "phenotype_name" in cfg and cfg["phenotype_name"] is not None:
            self.txt_phenotype_name.setText(str(cfg["phenotype_name"]))
        if "selected_color" in cfg and cfg["selected_color"]:
            self.selected_color = str(cfg["selected_color"])
            self._update_color_btn()

        if "user_edited_output_col" in cfg:
            self._user_edited_output_col = bool(cfg["user_edited_output_col"])
        if "output_col" in cfg and cfg["output_col"]:
            self._set_output_col_text(str(cfg["output_col"]))

        if "tx" in cfg and cfg["tx"] is not None:
            self.spin_tx.blockSignals(True)
            self.spin_tx.setValue(float(cfg["tx"]))
            self.spin_tx.blockSignals(False)
        if "ty" in cfg and cfg["ty"] is not None:
            self.spin_ty.blockSignals(True)
            self.spin_ty.setValue(float(cfg["ty"]))
            self.spin_ty.blockSignals(False)
        self._on_threshold_changed()

        if self.popup_dialog is not None and hasattr(self.popup_dialog, "_sync_from_host"):
            try:
                self.popup_dialog._sync_from_host()
            except Exception:
                pass
