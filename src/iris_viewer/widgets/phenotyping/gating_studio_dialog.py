"""Interactive Gating Studio Dialog.

Full-size interactive pop-up window for flow-cytometry-style gating:
- 2D biaxial scatter/density gating with draggable cutoff lines and polygon/rectangle shapes.
- 1D histogram thresholding and 3D trivariate mutually exclusive quadrant/octant gating.
- Hierarchical gating tree navigation, Otsu/valley cutoff discovery, and cohort impact preview.
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.path import Path as MplPath
from matplotlib.widgets import PolygonSelector, RectangleSelector
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from qtpy.QtCore import Qt, Signal
from qtpy.QtGui import QColor, QIcon, QPixmap
from qtpy.QtWidgets import (
    QColorDialog,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from iris_common.logging import iris_log
from iris_common.widgets.publication_studio import create_safe_navigation_toolbar
from iris_common.widgets.sample_scope import (
    SCOPE_ACTIVE,
    SCOPE_ALL,
    SCOPE_SELECTED,
    SampleScopeBar,
    _normalize_sample_name,
)
from iris_common.widgets.theme import (
    BUTTON_CTA,
    BUTTON_DANGER,
    BUTTON_SECONDARY,
    BUTTON_STUDIO,
    COLOR_CARD_BG,
    COLOR_CARD_BORDER,
    COLOR_DANGER,
    COLOR_INFO,
    COLOR_MUTED,
    COLOR_PRIMARY,
    COLOR_PRIMARY_HOVER,
    COLOR_STUDIO_BORDER,
    COLOR_TEXT_HEADER,
    COLOR_WARNING,
    COLOR_WELL_BG,
    CONFIDENCE_HIGH_COLOR,
    DIALOG_DARK_THEME,
    configure_dark_comboboxes,
    configure_independent_window,
    configure_tab_widget,
    create_section_card,
    style_section_header,
)
from iris_phenotyper.gating import GateDefinition
from iris_viewer.widgets.phenotyping.hierarchy import GatingHierarchyNode
from iris_viewer.widgets.phenotyping.sample_impact_dialog import (
    SampleImpactDialog,
    _ScopeComboBox,
)
from iris_viewer.widgets.phenotyping.thresholding import (
    compute_optimal_threshold,
    find_sample_column,
    resolve_marker_col,
    transform_values,
)

if TYPE_CHECKING:
    from iris_viewer.widgets.phenotyping.manual_gating import ManualGatingWidget


GATING_MODES: tuple[str, ...] = (
    "2D Density (High-Throughput)",
    "2D Biaxial Scatter",
    "1D Histogram",
    "3D Trivariate Scatter",
)

AUTO_THRESHOLD_METHODS: dict[str, str] = {
    "Otsu": "otsu",
    "Bimodal Valley": "valley",
    "Robust MAD": "mad",
    "98th Percentile": "percentile98",
}


_PROTECTED_GT_COLS = frozenset({"group", "pathologist_gt"})


class _StudioNDGateDefinition(GateDefinition):
    """Compatibility alias for N-dimensional (>=3D) boolean GateDefinition instances."""


def _make_swatch_icon(hex_color: str, size: int = 12) -> QIcon:
    """Create a solid colored square swatch icon for tree population rows.

    Args:
        hex_color: CSS hex color string for the swatch fill.
        size: Edge length in pixels.

    Returns:
        Square ``QIcon`` filled with ``hex_color``.
    """
    pix = QPixmap(size, size)
    pix.fill(QColor(hex_color or "#00E5FF"))
    return QIcon(pix)


def _fast_hist2d_log1p(
    vx: np.ndarray, vy: np.ndarray, bins: int = 160
) -> tuple[np.ndarray, float, float, float, float]:
    """Compute an O(N) 2D log1p density matrix equivalent to ``np.histogram2d``.

    Args:
        vx: Transformed marker X values.
        vy: Transformed marker Y values.
        bins: Number of histogram bins along each axis.

    Returns:
        Tuple of ``(log1p_density, x_min, x_max, y_min, y_max)``.
    """
    x_min, x_max = float(np.min(vx)), float(np.max(vx))
    y_min, y_max = float(np.min(vy)), float(np.max(vy))
    if x_max <= x_min:
        x_min -= 0.5
        x_max += 0.5
    if y_max <= y_min:
        y_min -= 0.5
        y_max += 0.5
    ix = np.clip(((vx - x_min) * (bins / (x_max - x_min))).astype(np.intp), 0, bins - 1)
    iy = np.clip(((vy - y_min) * (bins / (y_max - y_min))).astype(np.intp), 0, bins - 1)
    hist = np.bincount(ix * bins + iy, minlength=bins * bins).reshape(bins, bins)
    return np.log1p(hist.T), x_min, x_max, y_min, y_max


class GatingStudioDialog(QDialog):
    """Interactive pop-up window for multi-dimensional flow-style gating.

    - Supports 1D histogram, 2D biaxial/shape, and 3D trivariate gating.
    - Tracks hierarchical sub-gating trees, automated cutoffs, and cohort impact previews.
    """
    gateApplied = Signal(dict)
    phenotypesUpdated = Signal()

    def __init__(self, parent=None, host_widget: Optional["ManualGatingWidget"] = None):
        """Initialize the Manual Gating Studio dialog.

        Args:
            parent: Optional parent Qt widget.
            host_widget: Optional dock ``ManualGatingWidget`` kept synchronized with the studio.
        """
        super().__init__(parent)
        self.host_widget = host_widget
        self.setWindowTitle("Manual Gating Studio")
        self.resize(1320, 840)
        self.setMinimumSize(980, 680)
        configure_independent_window(self)
        self.setStyleSheet(DIALOG_DARK_THEME)

        self.poly_selector: Optional[PolygonSelector] = None
        self.rect_selector: Optional[RectangleSelector] = None
        self.polygon_vertices: Optional[np.ndarray] = None
        self._shape_kind: Optional[str] = None
        self.dragging_line: Optional[str] = None
        self.impact_dialog: Optional[SampleImpactDialog] = None
        self._user_selected_mode: bool = False
        self._last_synced_host_mode: Optional[str] = None
        self._last_synced_df_id: Optional[int] = None
        self._vector_cache: Optional[tuple[tuple, dict]] = None
        self._poly_cache: Optional[tuple[tuple, int]] = None
        self._cached_3d: Optional[tuple[np.ndarray, np.ndarray, np.ndarray]] = None

        self._build_ui()
        configure_dark_comboboxes(self)
        self._sync_from_host()

    def _build_ui(self):
        root = QHBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        # Left Area: Interactive Canvas & Toolbar
        left_box = QWidget()
        left_layout = QVBoxLayout(left_box)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(6)

        top_bar = QHBoxLayout()
        self.lbl_status = QLabel(
            "Ready. Adjust cutoff lines or draw a shape gate over positive populations."
        )
        self.lbl_status.setStyleSheet(
            f"color: {CONFIDENCE_HIGH_COLOR}; font-size: 12px; font-style: italic; padding: 2px 4px;"
        )
        top_bar.addWidget(self.lbl_status)
        top_bar.addStretch(1)

        self.btn_open_impact = QPushButton("Cohort Assessment")
        self.btn_open_impact.setToolTip("Open multi-sample cohort distribution impact window")
        self.btn_open_impact.setStyleSheet(BUTTON_STUDIO)
        self.btn_open_impact.setMinimumHeight(28)
        self.btn_open_impact.clicked.connect(self._open_impact_window)
        top_bar.addWidget(self.btn_open_impact)
        left_layout.addLayout(top_bar)

        self.figure = Figure(figsize=(8.5, 7.0), dpi=100)
        self.figure.patch.set_facecolor(COLOR_WELL_BG)
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        self.toolbar = create_safe_navigation_toolbar(self.canvas, self)
        if self.toolbar is not None:
            self.toolbar.setStyleSheet(
                f"QToolBar {{ background-color: {COLOR_CARD_BG}; border: 1px solid {COLOR_CARD_BORDER}; "
                "spacing: 4px; padding: 2px; } "
                "QToolButton { background-color: transparent; border: 1px solid transparent; "
                "border-radius: 3px; padding: 3px; } "
                f"QToolButton:hover {{ background-color: {COLOR_PRIMARY}; border: 1px solid {COLOR_STUDIO_BORDER}; }}"
            )
            left_layout.addWidget(self.toolbar)

        left_layout.addWidget(self.canvas, 1)

        self.canvas.mpl_connect("button_press_event", self._on_canvas_press)
        self.canvas.mpl_connect("motion_notify_event", self._on_canvas_motion)
        self.canvas.mpl_connect("button_release_event", self._on_canvas_release)

        root.addWidget(left_box, 3)

        # Right Area: Tabbed Gating Controls & Hierarchical Tree
        right_container = QWidget()
        right_layout = QVBoxLayout(right_container)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(6)

        self.tabs = QTabWidget()
        configure_tab_widget(self.tabs)
        self.tabs.setMinimumWidth(380)
        self.tabs.setMaximumWidth(520)

        # Tab 0: Gate & Cutoffs
        tab_gating = QWidget()
        tab_gating_layout = QVBoxLayout(tab_gating)
        tab_gating_layout.setContentsMargins(4, 4, 4, 4)
        tab_gating_layout.setSpacing(8)

        scroll_gating = QScrollArea()
        scroll_gating.setWidgetResizable(True)
        scroll_gating.setFrameShape(QFrame.NoFrame)
        scroll_gating.viewport().setAutoFillBackground(False)
        scroll_content = QWidget()
        scroll_content.setAutoFillBackground(False)
        self.scroll_layout = QVBoxLayout(scroll_content)
        self.scroll_layout.setContentsMargins(2, 2, 2, 2)
        self.scroll_layout.setSpacing(10)

        self._build_projection_group()
        self._build_cutoffs_group()
        self._build_assignment_group()
        self.scroll_layout.addStretch(1)

        scroll_gating.setWidget(scroll_content)
        tab_gating_layout.addWidget(scroll_gating)
        self.tabs.addTab(tab_gating, "Gate & Cutoffs")

        # Tab 1: Unified Gating Hierarchy (Hierarchy Tree + Criteria History)
        tab_tree = QWidget()
        tab_tree_layout = QVBoxLayout(tab_tree)
        tab_tree_layout.setContentsMargins(6, 6, 6, 6)
        tab_tree_layout.setSpacing(8)
        self._build_hierarchy_tree_tab(tab_tree_layout)
        self.tabs.addTab(tab_tree, "Gating Hierarchy")

        # Hidden legacy history table for backwards compatibility
        self.table_history = QTableWidget(0, 4, self)
        self.table_history.setHorizontalHeaderLabels(
            ["Gate / Label", "Cells", "% Total", "Markers"]
        )
        self.table_history.verticalHeader().setVisible(False)
        self.table_history.hide()

        right_layout.addWidget(self.tabs)
        root.addWidget(right_container, 1)

    # Projection & Scope Group
    def _build_projection_group(self):
        box, layout = create_section_card("Gating Projection & Scope")

        row_parent = QHBoxLayout()
        row_parent.addWidget(QLabel("Parent Gate:"))
        self.combo_parent_pop = QComboBox()
        self.combo_parent_pop.addItem("Root (All Cells)", "Root (All Cells)")
        self.combo_parent_pop.currentIndexChanged.connect(self._on_parent_changed)
        row_parent.addWidget(self.combo_parent_pop)
        layout.addLayout(row_parent)

        self.sample_scope_bar = SampleScopeBar(
            self,
            default_mode=SCOPE_ALL,
            label="Sample Scope:",
            compact=True,
        )
        self.sample_scope_bar.scopeChanged.connect(self._on_scope_bar_changed)
        layout.addWidget(self.sample_scope_bar)
        self._scoped_samples: list[str] = []
        self._syncing_scope: bool = False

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
        self.combo_sample.currentIndexChanged.connect(self._on_sample_changed)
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
        layout.addLayout(row_mode)

        row_x = QHBoxLayout()
        row_x.addWidget(QLabel("Marker X:"))
        self.combo_x = QComboBox()
        self.combo_x.currentIndexChanged.connect(self._on_marker_changed)
        row_x.addWidget(self.combo_x)
        layout.addLayout(row_x)

        row_y = QHBoxLayout()
        row_y.addWidget(QLabel("Marker Y:"))
        self.combo_y = QComboBox()
        self.combo_y.currentIndexChanged.connect(self._on_marker_changed)
        row_y.addWidget(self.combo_y)
        layout.addLayout(row_y)

        # Dedicated container for Marker Z (strictly hidden in 2D/1D mode)
        self.container_z = QWidget()
        self.container_z.setObjectName("irisCardRow")
        self.container_z.setStyleSheet("QWidget#irisCardRow { background-color: transparent; }")
        row_z = QHBoxLayout(self.container_z)
        row_z.setContentsMargins(0, 0, 0, 0)
        row_z.addWidget(QLabel("Marker Z:"))
        self.combo_z = QComboBox()
        self.combo_z.currentIndexChanged.connect(self._on_marker_changed)
        row_z.addWidget(self.combo_z)
        layout.addWidget(self.container_z)
        self.container_z.hide()

        # Scale Transformation
        row_scale = QHBoxLayout()
        row_scale.addWidget(QLabel("Scale Transformation:"))
        self.combo_scale = QComboBox()
        self.combo_scale.addItems(
            ["Arcsinh", "Log10(1 + x)", "Linear (Raw)", "Min-Max Normalized"]
        )
        self.combo_scale.currentIndexChanged.connect(self._on_scale_changed)
        row_scale.addWidget(self.combo_scale)
        layout.addLayout(row_scale)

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
        layout.addLayout(row_cofactor)

        self.scroll_layout.addWidget(box)

    # Threshold Lines Group
    def _build_cutoffs_group(self):
        box, layout = create_section_card("Thresholds & Gating Cutoffs")

        # Consolidated automated threshold method selector
        row_auto = QHBoxLayout()
        row_auto.addWidget(QLabel("Auto Method:"))
        self.combo_auto_method = QComboBox()
        self.combo_auto_method.addItems(list(AUTO_THRESHOLD_METHODS.keys()))
        self.combo_auto_method.setToolTip("Algorithm used by Auto X and Auto Y threshold buttons")
        row_auto.addWidget(self.combo_auto_method, 1)
        layout.addLayout(row_auto)

        # Threshold X with Auto button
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
        layout.addLayout(row_tx)

        # Threshold Y with Auto button
        self.row_ty = QHBoxLayout()
        self.row_ty.addWidget(QLabel("Y Cutoff:"))
        self.spin_ty = QDoubleSpinBox()
        self.spin_ty.setRange(-10000.0, 100000.0)
        self.spin_ty.setDecimals(2)
        self.spin_ty.setSingleStep(0.2)
        self.spin_ty.valueChanged.connect(self._on_threshold_changed)
        self.row_ty.addWidget(self.spin_ty, 1)

        self.btn_auto_y = QPushButton("Auto Y")
        self.btn_auto_y.setStyleSheet(BUTTON_SECONDARY)
        self.btn_auto_y.setToolTip("Compute Marker Y cutoff using the selected Auto Method")
        self.btn_auto_y.clicked.connect(lambda: self._auto_threshold("y"))
        self.row_ty.addWidget(self.btn_auto_y)
        layout.addLayout(self.row_ty)

        # Threshold Z (3D container)
        self.container_tz = QWidget()
        self.container_tz.setObjectName("irisCardRow")
        self.container_tz.setStyleSheet("QWidget#irisCardRow { background-color: transparent; }")
        row_tz = QHBoxLayout(self.container_tz)
        row_tz.setContentsMargins(0, 0, 0, 0)
        row_tz.addWidget(QLabel("Z Cutoff:"))
        self.spin_tz = QDoubleSpinBox()
        self.spin_tz.setRange(-10000.0, 100000.0)
        self.spin_tz.setDecimals(2)
        self.spin_tz.setSingleStep(0.2)
        self.spin_tz.valueChanged.connect(self._on_threshold_changed)
        row_tz.addWidget(self.spin_tz, 1)
        layout.addWidget(self.container_tz)
        self.container_tz.hide()

        # Quadrant summary table (interactive click -> selects target gate & label)
        self.lbl_quad_stats = QLabel("Quadrant Breakdown (Click row to select gate):")
        self.lbl_quad_stats.setStyleSheet(
            f"font-weight: bold; color: {COLOR_MUTED}; font-size: 11px;"
        )
        layout.addWidget(self.lbl_quad_stats)

        self.table_quads = QTableWidget(4, 2)
        self.table_quads.setAlternatingRowColors(True)
        self.table_quads.setHorizontalHeaderLabels(["Population", "Cells (% Parent)"])
        self.table_quads.verticalHeader().setVisible(False)
        self.table_quads.verticalHeader().setDefaultSectionSize(26)
        self.table_quads.horizontalHeader().setFixedHeight(26)
        self.table_quads.horizontalHeader().setStretchLastSection(True)
        self.table_quads.setSelectionBehavior(QTableWidget.SelectRows)
        self.table_quads.setSelectionMode(QTableWidget.SingleSelection)
        self.table_quads.setFixedHeight(145)
        self.table_quads.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.table_quads.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.table_quads.cellClicked.connect(self._on_quad_table_clicked)
        layout.addWidget(self.table_quads)

        # Shape Gating Action Buttons (Polygon & Box)
        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        self.btn_draw_poly = QPushButton("Draw Polygon")
        self.btn_draw_poly.setStyleSheet(BUTTON_SECONDARY)
        self.btn_draw_poly.setToolTip(
            "Click on canvas to place polygon vertices; double-click or press Enter to close."
        )
        self.btn_draw_poly.clicked.connect(self._toggle_polygon_tool)
        btn_row.addWidget(self.btn_draw_poly)

        self.btn_draw_rect = QPushButton("Draw Box")
        self.btn_draw_rect.setStyleSheet(BUTTON_SECONDARY)
        self.btn_draw_rect.setToolTip("Click and drag on canvas to draw a rectangular box gate.")
        self.btn_draw_rect.clicked.connect(self._toggle_rect_tool)
        btn_row.addWidget(self.btn_draw_rect)

        self.btn_clear_poly = QPushButton("Clear Shape")
        self.btn_clear_poly.setStyleSheet(BUTTON_SECONDARY)
        self.btn_clear_poly.clicked.connect(self._clear_polygon)
        btn_row.addWidget(self.btn_clear_poly)
        layout.addLayout(btn_row)

        self.lbl_poly_status = QLabel("Shape Gate: None defined")
        style_section_header(self.lbl_poly_status, subtitle=True)
        layout.addWidget(self.lbl_poly_status)

        self.scroll_layout.addWidget(box)

    # Phenotype Assignment Group
    def _build_assignment_group(self):
        box, layout = create_section_card("Phenotype Classification & Gating")

        row_pop = QHBoxLayout()
        row_pop.addWidget(QLabel("Target Gate:"))
        self.combo_target_pop = QComboBox()
        self.combo_target_pop.currentIndexChanged.connect(self._on_target_pop_changed)
        row_pop.addWidget(self.combo_target_pop)
        layout.addLayout(row_pop)

        row_label = QHBoxLayout()
        row_label.addWidget(QLabel("Label Designation:"))
        self.txt_phenotype_name = QLineEdit()
        self.txt_phenotype_name.setPlaceholderText("e.g. CD45+ CD3+ T Cells")
        row_label.addWidget(self.txt_phenotype_name)
        layout.addLayout(row_label)

        row_color = QHBoxLayout()
        row_color.addWidget(QLabel("Gate Color:"))
        self.btn_color = QPushButton("")
        self.btn_color.setFixedWidth(50)
        self.btn_color.setFixedHeight(22)
        self.selected_color = "#00E5FF"
        self._update_color_btn()
        self.btn_color.clicked.connect(self._pick_color)
        row_color.addWidget(self.btn_color)
        row_color.addStretch(1)
        layout.addLayout(row_color)

        row_col = QHBoxLayout()
        row_col.addWidget(QLabel("Output Phenotype Column:"))
        self.combo_col = QComboBox()
        self.combo_col.setEditable(True)
        self.combo_col.addItems(["CellType", "Verified_CellType", "Gated_Phenotype", "Manual_Gate"])
        row_col.addWidget(self.combo_col)
        layout.addLayout(row_col)

        self.btn_apply = QPushButton("Apply Gate to Cells")
        self.btn_apply.setAutoDefault(False)
        self.btn_apply.setDefault(False)
        self.btn_apply.setStyleSheet(BUTTON_CTA)
        self.btn_apply.setMinimumHeight(28)
        self.btn_apply.clicked.connect(self._apply_gate)
        layout.addWidget(self.btn_apply)

        self.lbl_apply_feedback = QLabel("")
        self.lbl_apply_feedback.setStyleSheet(
            f"color: {CONFIDENCE_HIGH_COLOR}; font-weight: bold; font-size: 11px;"
        )
        layout.addWidget(self.lbl_apply_feedback)

        self.scroll_layout.addWidget(box)

    # Sequential Gating Hierarchy Tab (merged Hierarchy + History)
    def _build_hierarchy_tree_tab(self, layout: QVBoxLayout):
        desc = QLabel(
            "Sequential gating hierarchy and gate history. "
            "Double-click any population to sub-gate within it."
        )
        desc.setWordWrap(True)
        style_section_header(desc, subtitle=True)
        layout.addWidget(desc)

        self.tree_hierarchy = QTreeWidget()
        self.tree_hierarchy.setHeaderLabels(
            ["Population", "Cells", "% Parent", "% Total", "Markers", "Criteria"]
        )
        self.tree_hierarchy.header().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.tree_hierarchy.header().setStretchLastSection(True)
        self.tree_hierarchy.itemDoubleClicked.connect(self._on_tree_item_double_clicked)
        layout.addWidget(self.tree_hierarchy, 1)

        btn_row = QHBoxLayout()
        self.btn_gate_on_selected = QPushButton("Sub-gate Selected")
        self.btn_gate_on_selected.setStyleSheet(BUTTON_SECONDARY)
        self.btn_gate_on_selected.setToolTip(
            "Set selected population as the active parent for subsequent sub-gating"
        )
        self.btn_gate_on_selected.clicked.connect(self._gate_on_tree_selection)
        btn_row.addWidget(self.btn_gate_on_selected)

        self.btn_delete_gate = QPushButton("Delete Gate")
        self.btn_delete_gate.setStyleSheet(BUTTON_DANGER)
        self.btn_delete_gate.clicked.connect(self._delete_selected_tree_gate)
        btn_row.addWidget(self.btn_delete_gate)
        layout.addLayout(btn_row)

        btn_row2 = QHBoxLayout()
        self.btn_clear_gates = QPushButton("Reset Tree")
        self.btn_clear_gates.setStyleSheet(BUTTON_SECONDARY)
        self.btn_clear_gates.setToolTip("Clear all child gates and return hierarchy to Root")
        self.btn_clear_gates.clicked.connect(self._clear_applied_gates)
        btn_row2.addWidget(self.btn_clear_gates)

        self.btn_export_tree = QPushButton("Export CSV")
        self.btn_export_tree.setStyleSheet(BUTTON_CTA)
        self.btn_export_tree.clicked.connect(self._export_hierarchy_csv)
        btn_row2.addWidget(self.btn_export_tree)
        layout.addLayout(btn_row2)

        # Secondary hidden compatibility action for legacy callers
        self.btn_apply_hierarchy = QPushButton("Sync All Leaf Gates", self)
        self.btn_apply_hierarchy.setToolTip(
            "Re-apply all gated populations to dataset and Napari canvas"
        )
        self.btn_apply_hierarchy.clicked.connect(self._apply_entire_hierarchy)
        self.btn_apply_hierarchy.hide()

    # Synchronization & Data Handling
    def _invalidate_caches(self) -> None:
        self._vector_cache = None
        self._poly_cache = None
        self._cached_3d = None

    def _selected_auto_method(self) -> str:
        if hasattr(self, "combo_auto_method"):
            return AUTO_THRESHOLD_METHODS.get(self.combo_auto_method.currentText(), "otsu")
        return "otsu"

    def _apply_scope_ui(self) -> None:
        scope = self.combo_scope.currentText()
        if not hasattr(self, "combo_sample"):
            return
        if scope.startswith("Selected"):
            self.combo_sample.setEnabled(True)
        elif scope.startswith("Active"):
            self.combo_sample.setEnabled(False)
            act = self.host_widget._get_active_sample() if self.host_widget else None
            if act:
                idx = self.combo_sample.findText(act)
                if idx != -1:
                    self.combo_sample.blockSignals(True)
                    self.combo_sample.setCurrentIndex(idx)
                    self.combo_sample.blockSignals(False)
        else:
            self.combo_sample.setEnabled(False)

    def _apply_mode_ui(self) -> None:
        mode = self.combo_mode.currentText()
        is_3d = mode.startswith("3D")
        is_1d = mode.startswith("1D")
        is_2d = mode.startswith("2D")
        self.container_z.setVisible(is_3d)
        self.container_tz.setVisible(is_3d)
        self.combo_y.setEnabled(not is_1d)
        self.spin_ty.setEnabled(not is_1d)
        if hasattr(self, "btn_auto_y"):
            self.btn_auto_y.setEnabled(not is_1d)
        for btn_name in ("btn_draw_poly", "btn_draw_rect", "btn_clear_poly"):
            btn = getattr(self, btn_name, None)
            if btn is not None:
                btn.setEnabled(is_2d)

    def _sync_from_host(self):
        if self.host_widget is None:
            return
        self._invalidate_caches()
        markers = self.host_widget.available_markers or []
        host_combos = (
            getattr(self.host_widget, "combo_x", None),
            getattr(self.host_widget, "combo_y", None),
            getattr(self.host_widget, "combo_z", None),
        )
        for idx_pos, (combo, host_cb) in enumerate(
            zip((self.combo_x, self.combo_y, self.combo_z), host_combos)
        ):
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(markers)
            host_txt = host_cb.currentText() if host_cb is not None else ""
            m_idx = combo.findText(host_txt) if host_txt else -1
            if m_idx >= 0:
                combo.setCurrentIndex(m_idx)
            elif idx_pos < len(markers):
                combo.setCurrentIndex(idx_pos)
            combo.blockSignals(False)

        if hasattr(self.host_widget, "combo_scale") and hasattr(self, "combo_scale"):
            self.combo_scale.blockSignals(True)
            self.combo_scale.setCurrentText(self.host_widget.combo_scale.currentText())
            self.combo_scale.blockSignals(False)

        if hasattr(self.host_widget, "spin_cofactor") and hasattr(self, "spin_cofactor"):
            self.spin_cofactor.blockSignals(True)
            self.spin_cofactor.setValue(float(self.host_widget.spin_cofactor.value()))
            self.spin_cofactor.setEnabled(
                "arcsinh" in self.combo_scale.currentText().lower()
            )
            self.spin_cofactor.blockSignals(False)

        if hasattr(self.host_widget, "combo_auto_method") and hasattr(self, "combo_auto_method"):
            self.combo_auto_method.blockSignals(True)
            self.combo_auto_method.setCurrentText(self.host_widget.combo_auto_method.currentText())
            self.combo_auto_method.blockSignals(False)

        self.spin_tx.blockSignals(True)
        self.spin_tx.setValue(self.host_widget.spin_tx.value())
        self.spin_tx.blockSignals(False)
        self.spin_ty.blockSignals(True)
        self.spin_ty.setValue(self.host_widget.spin_ty.value())
        self.spin_ty.blockSignals(False)

        raw_df = self._get_raw_data()
        if hasattr(self, "combo_sample"):
            self.combo_sample.blockSignals(True)
            self.combo_sample.clear()
            samples = []
            if raw_df is not None and not raw_df.empty:
                scol = find_sample_column(raw_df)
                if scol:
                    samples = [str(s) for s in raw_df[scol].unique()]
            if not samples and hasattr(self.host_widget, "_get_selected_samples"):
                samples = self.host_widget._get_selected_samples()
            if not samples:
                samples = ["Sample_1"]
            self.combo_sample.addItems(samples)
            if hasattr(self.host_widget, "combo_sample"):
                target_s = self.host_widget.combo_sample.currentText()
                if target_s in samples:
                    self.combo_sample.setCurrentText(target_s)
            self.combo_sample.blockSignals(False)

        if hasattr(self.host_widget, "combo_scope") and hasattr(self, "combo_scope"):
            host_scope = self.host_widget.combo_scope.currentText()
            self.combo_scope.blockSignals(True)
            self.combo_scope.setCurrentText(host_scope)
            self.combo_scope.blockSignals(False)
            self._apply_scope_ui()
            if hasattr(self, "sample_scope_bar"):
                known = (
                    [self.combo_sample.itemText(i) for i in range(self.combo_sample.count())]
                    if hasattr(self, "combo_sample")
                    else []
                )
                active_s = (
                    self.host_widget._get_active_samples()
                    if hasattr(self.host_widget, "_get_active_samples")
                    else []
                )
                scoped_s = list(getattr(self.host_widget, "_scoped_samples", None) or [])
                self._scoped_samples = list(scoped_s)
                self._syncing_scope = True
                try:
                    self.sample_scope_bar.set_samples(known, active_s or None, emit=False)
                    if scoped_s:
                        self.sample_scope_bar.set_checked_samples(scoped_s, emit=False)
                    self.sample_scope_bar.set_scope_mode(host_scope, emit=False)
                finally:
                    self._syncing_scope = False

        if hasattr(self.host_widget, "combo_col") and hasattr(self, "combo_col"):
            host_col = self.host_widget.combo_col.currentText().strip()
            if host_col and host_col.lower() not in _PROTECTED_GT_COLS:
                self.combo_col.blockSignals(True)
                if self.combo_col.findText(host_col) == -1:
                    self.combo_col.addItem(host_col)
                self.combo_col.setCurrentText(host_col)
                self.combo_col.blockSignals(False)

        df_id = id(raw_df) if raw_df is not None else None
        if df_id != self._last_synced_df_id:
            self._last_synced_df_id = df_id
            self._user_selected_mode = False

        host_mode = (
            self.host_widget.combo_mode.currentText()
            if hasattr(self.host_widget, "combo_mode")
            else None
        )
        if not self._user_selected_mode:
            target_mode = host_mode or "2D Biaxial Scatter"
            if (
                raw_df is not None
                and len(raw_df) > 10_000
                and not getattr(self.host_widget, "_user_selected_mode", False)
            ):
                target_mode = "2D Density (High-Throughput)"
            self.combo_mode.blockSignals(True)
            self.combo_mode.setCurrentText(target_mode)
            self.combo_mode.blockSignals(False)
            self._last_synced_host_mode = host_mode
        elif host_mode and host_mode != self._last_synced_host_mode:
            self.combo_mode.blockSignals(True)
            self.combo_mode.setCurrentText(host_mode)
            self.combo_mode.blockSignals(False)
            self._last_synced_host_mode = host_mode

        self._refresh_parent_combo()
        self._refresh_hierarchy_tree_view()
        self._sync_history_table_from_tree()
        self._update_marker_quadrant_labels()
        self._apply_mode_ui()
        self._render_plot()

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

    def _on_mode_changed(self):
        self._user_selected_mode = True
        self._apply_mode_ui()
        self._update_marker_quadrant_labels()
        self._render_plot()

    def _on_scope_bar_changed(self, mode: str, resolved_samples: list[str]) -> None:
        if getattr(self, "_syncing_scope", False):
            return
        self._syncing_scope = True
        try:
            cleaned = [str(s).strip() for s in resolved_samples if str(s).strip()]
            if mode == SCOPE_SELECTED:
                self._scoped_samples = cleaned
                if cleaned and hasattr(self, "combo_sample"):
                    idx = self.combo_sample.findText(cleaned[0])
                    if idx >= 0:
                        self.combo_sample.blockSignals(True)
                        self.combo_sample.setCurrentIndex(idx)
                        self.combo_sample.blockSignals(False)
            if hasattr(self, "combo_scope"):
                self.combo_scope.blockSignals(True)
                self.combo_scope.setCurrentText(mode)
                self.combo_scope.blockSignals(False)
            self._apply_scope_ui()
            if self.host_widget is not None and hasattr(self.host_widget, "set_scope_samples"):
                self.host_widget.set_scope_samples(mode, cleaned, emit=True)
        finally:
            self._syncing_scope = False
        self._invalidate_caches()
        self._render_plot()

    def _on_scope_changed(self):
        self._apply_scope_ui()
        if not getattr(self, "_syncing_scope", False) and hasattr(self, "sample_scope_bar"):
            self._syncing_scope = True
            try:
                self.sample_scope_bar.set_scope_mode(self.combo_scope.currentText(), emit=False)
            finally:
                self._syncing_scope = False
        self._invalidate_caches()
        self._render_plot()

    def _on_sample_changed(self):
        sel = self.combo_sample.currentText().strip() if hasattr(self, "combo_sample") else ""
        if sel:
            self._scoped_samples = [sel]
        if hasattr(self, "combo_scope") and not self.combo_scope.currentText().startswith(
            "Selected"
        ):
            self.combo_scope.blockSignals(True)
            self.combo_scope.setCurrentText(SCOPE_SELECTED)
            self.combo_scope.blockSignals(False)
            if hasattr(self, "combo_sample"):
                self.combo_sample.setEnabled(True)
        if not getattr(self, "_syncing_scope", False) and hasattr(self, "sample_scope_bar"):
            self._syncing_scope = True
            try:
                if sel:
                    self.sample_scope_bar.set_checked_samples([sel], emit=False)
                self.sample_scope_bar.set_scope_mode(SCOPE_SELECTED, emit=False)
            finally:
                self._syncing_scope = False
        self._invalidate_caches()
        self._render_plot()

    def _current_cofactor(self) -> float:
        if hasattr(self, "spin_cofactor"):
            return max(float(self.spin_cofactor.value()), 0.1)
        return 5.0

    def _on_scale_changed(self) -> None:
        if hasattr(self, "spin_cofactor") and hasattr(self, "combo_scale"):
            self.spin_cofactor.setEnabled(
                "arcsinh" in self.combo_scale.currentText().lower()
            )
        self._on_marker_changed()

    def _on_cofactor_changed(self) -> None:
        self._invalidate_caches()
        if hasattr(self, "combo_scale") and "arcsinh" in self.combo_scale.currentText().lower():
            self._on_marker_changed()

    def _on_parent_changed(self):
        self._invalidate_caches()
        self._render_plot()

    def _on_marker_changed(self):
        self._invalidate_caches()
        self._update_marker_quadrant_labels()
        cache = self._get_cached_vectors()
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
        self._render_plot()

    def _auto_threshold(self, axis: str, method: Optional[str] = None):
        cache = self._get_cached_vectors()
        if cache is None:
            return
        method_key = (
            AUTO_THRESHOLD_METHODS.get(method, method)
            if method is not None
            else self._selected_auto_method()
        )
        m_name = self.combo_x.currentText() if axis == "x" else self.combo_y.currentText()
        vals = cache["vx_1d"] if axis == "x" else cache["vy_1d"]
        if len(vals) == 0:
            return
        val = compute_optimal_threshold(vals, method_key)
        if axis == "x":
            self.spin_tx.setValue(float(val))
        else:
            self.spin_ty.setValue(float(val))
        self.lbl_status.setText(
            f"Computed {method_key.upper()} threshold for {m_name}: {val:.2f}"
        )

    def _on_quad_table_clicked(self, row: int, _col: int = 0) -> None:
        mode = self.combo_mode.currentText()
        mx = self.combo_x.currentText() or "X"
        my = self.combo_y.currentText() or "Y"
        mz = self.combo_z.currentText() or "Z"

        if mode.startswith("1D"):
            mapping = {0: ("Positive", f"{mx}+"), 1: ("Negative", f"{mx}-")}
        elif mode.startswith("3D"):
            mapping = {
                0: ("Triple Positive", f"{mx}+ {my}+ {mz}+"),
                1: ("Double Positive", f"{mx}+ {my}+ {mz}-"),
                2: ("Single Positive", f"{mx}+ {my}- {mz}-"),
                3: ("Triple Negative", f"{mx}- {my}- {mz}-"),
            }
        else:
            mapping = {
                0: ("Q1", f"{mx}- {my}+"),
                1: ("Q2", f"{mx}+ {my}+"),
                2: ("Q3", f"{mx}- {my}-"),
                3: ("Q4", f"{mx}+ {my}-"),
            }

        target = mapping.get(row)
        if not target:
            return
        token, label = target
        for idx in range(self.combo_target_pop.count()):
            if token in self.combo_target_pop.itemText(idx):
                self.combo_target_pop.blockSignals(True)
                self.combo_target_pop.setCurrentIndex(idx)
                self.combo_target_pop.blockSignals(False)
                break
        self.txt_phenotype_name.setText(label)
        self._update_impact_window_live()

    def _on_target_pop_changed(self) -> None:
        txt = self.combo_target_pop.currentText()
        mx = self.combo_x.currentText() or "X"
        my = self.combo_y.currentText() or "Y"
        mz = self.combo_z.currentText() or "Z"
        if "Q2" in txt:
            self.txt_phenotype_name.setText(f"{mx}+ {my}+")
        elif "Q1" in txt:
            self.txt_phenotype_name.setText(f"{mx}- {my}+")
        elif "Q4" in txt:
            self.txt_phenotype_name.setText(f"{mx}+ {my}-")
        elif "Q3" in txt:
            self.txt_phenotype_name.setText(f"{mx}- {my}-")
        elif "Triple Positive" in txt:
            self.txt_phenotype_name.setText(f"{mx}+ {my}+ {mz}+")
        elif "Double Positive" in txt:
            self.txt_phenotype_name.setText(f"{mx}+ {my}+ {mz}-")
        elif "Single Positive" in txt:
            self.txt_phenotype_name.setText(f"{mx}+ {my}- {mz}-")
        elif "Triple Negative" in txt:
            self.txt_phenotype_name.setText(f"{mx}- {my}- {mz}-")
        elif "(Positive)" in txt:
            self.txt_phenotype_name.setText(f"{mx}+")
        elif "(Negative)" in txt:
            self.txt_phenotype_name.setText(f"{mx}-")
        self._update_impact_window_live()

    def _update_marker_quadrant_labels(self):
        mx = self.combo_x.currentText() or "X"
        my = self.combo_y.currentText() or "Y"
        mode = self.combo_mode.currentText()

        if mode.startswith("1D"):
            q_names = [f"{mx}+ (Positive)", f"{mx}- (Negative)"]
            pop_items = [f"{mx}+ (Positive)", f"{mx}- (Negative)"]
        elif mode.startswith("3D"):
            mz = self.combo_z.currentText() or "Z"
            q_names = [
                f"Triple+ ({mx}+ {my}+ {mz}+)",
                f"Double+ ({mx}+ {my}+ {mz}-)",
                f"Single+ ({mx}+ {my}- {mz}-)",
                f"Triple- ({mx}- {my}- {mz}-)",
            ]
            pop_items = [
                f"Triple Positive ({mx}+ {my}+ {mz}+)",
                f"Double Positive ({mx}+ {my}+ {mz}-)",
                f"Single Positive ({mx}+ {my}- {mz}-)",
                f"Triple Negative ({mx}- {my}- {mz}-)",
                f"All 8 Subsets (Auto-classify {mx}/{my}/{mz})",
            ]
        else:
            q_names = [
                f"Q1 ({mx}- {my}+)",
                f"Q2 ({mx}+ {my}+) Double+",
                f"Q3 ({mx}- {my}-) Double-",
                f"Q4 ({mx}+ {my}-)",
            ]
            pop_items = [
                f"Q2 ({mx}+ {my}+) Double Positive",
                f"Q1 ({mx}- {my}+)",
                f"Q4 ({mx}+ {my}-)",
                f"Q3 ({mx}- {my}-) Double Negative",
                "Inside Shape Gate",
                f"All 4 Subsets (Auto-classify {mx}/{my})",
            ]

        self.table_quads.setRowCount(len(q_names))
        for r, name in enumerate(q_names):
            item0 = self.table_quads.item(r, 0)
            if not item0:
                item0 = QTableWidgetItem(name)
                item0.setFlags(item0.flags() & ~Qt.ItemIsEditable)
                item0.setForeground(QColor("#E0E0E0"))
                self.table_quads.setItem(r, 0, item0)
            else:
                item0.setText(name)

            item1 = self.table_quads.item(r, 1)
            if not item1:
                item1 = QTableWidgetItem("-")
                item1.setTextAlignment(Qt.AlignCenter)
                item1.setFlags(item1.flags() & ~Qt.ItemIsEditable)
                item1.setForeground(QColor("#E0E0E0"))
                self.table_quads.setItem(r, 1, item1)

        cur_idx = max(0, self.combo_target_pop.currentIndex())
        self.combo_target_pop.blockSignals(True)
        self.combo_target_pop.clear()
        self.combo_target_pop.addItems(pop_items)
        if cur_idx < len(pop_items):
            self.combo_target_pop.setCurrentIndex(cur_idx)
        self.combo_target_pop.blockSignals(False)

        if mode.startswith("2D"):
            self.txt_phenotype_name.setPlaceholderText(f"e.g. {mx}+ {my}+ Population")
        elif mode.startswith("1D"):
            self.txt_phenotype_name.setPlaceholderText(f"e.g. {mx}+ Cells")

    def _on_threshold_changed(self):
        self._update_quadrant_stats_and_lines()

    def _get_raw_data(self) -> Optional[pd.DataFrame]:
        if self.host_widget is not None:
            return self.host_widget.get_active_dataframe()
        return None

    def _build_scope_key(self) -> tuple:
        scope = self.combo_scope.currentText()
        if scope.startswith("Selected"):
            if getattr(self, "_scoped_samples", None):
                return ("Selected", tuple(self._scoped_samples))
            if self.host_widget and getattr(self.host_widget, "_scoped_samples", None):
                return ("Selected", tuple(self.host_widget._scoped_samples))
            sel = self.combo_sample.currentText().strip() if hasattr(self, "combo_sample") else ""
            return ("Selected", (sel,) if sel else ())
        if scope.startswith("Active"):
            if self.host_widget and hasattr(self.host_widget, "_get_active_samples"):
                return ("Active", tuple(self.host_widget._get_active_samples()))
            act = self._get_active_sample()
            return ("Active", (str(act),) if act else ())
        return ("All",)

    def _scope_row_mask(self, df: pd.DataFrame) -> np.ndarray:
        scope = self.combo_scope.currentText()
        sample_col = find_sample_column(df)
        if not sample_col:
            return np.ones(len(df), dtype=bool)
        targets: list[str] = []
        if scope.startswith("Selected"):
            if getattr(self, "_scoped_samples", None):
                targets = list(self._scoped_samples)
            elif self.host_widget and getattr(self.host_widget, "_scoped_samples", None):
                targets = list(self.host_widget._scoped_samples)
            elif hasattr(self, "combo_sample"):
                sel = self.combo_sample.currentText().strip()
                if sel:
                    targets = [sel]
        elif scope.startswith("Active"):
            if self.host_widget and hasattr(self.host_widget, "_get_active_samples"):
                targets = self.host_widget._get_active_samples()
            else:
                act = self._get_active_sample()
                if act:
                    targets = [str(act)]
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
        vals = df[sample_col].astype(str).str.strip()
        return (vals.isin(exact) | vals.map(_normalize_sample_name).isin(norms)).to_numpy()

    def _resolve_parent_node(self) -> Optional[GatingHierarchyNode]:
        key = self.combo_parent_pop.currentData()
        if not key:
            key = self.combo_parent_pop.currentText().strip()
        if self.host_widget and hasattr(self.host_widget, "hierarchy_root"):
            return self.host_widget.hierarchy_root.find_node(str(key))
        return None

    def _get_filtered_parent_data(self) -> Optional[pd.DataFrame]:
        df = self._get_raw_data()
        if df is None or df.empty:
            return None

        row_mask = self._scope_row_mask(df)
        node = self._resolve_parent_node()
        if node and node.cell_mask is not None and len(node.cell_mask) == len(df):
            row_mask = row_mask & node.cell_mask
        return df[row_mask]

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

    def _transform_vector(self, arr: np.ndarray) -> np.ndarray:
        return transform_values(
            arr, self.combo_scale.currentText(), cofactor=self._current_cofactor()
        )

    def _get_cached_vectors(self) -> Optional[dict]:
        """Return cached transformed vectors keyed by dataframe, scope, markers, and scale."""
        raw_df = self._get_raw_data()
        if raw_df is None or raw_df.empty:
            return None

        mx = self.combo_x.currentText()
        my = self.combo_y.currentText()
        col_x = resolve_marker_col(raw_df, mx)
        col_y = resolve_marker_col(raw_df, my)
        if col_x is None:
            return None

        node = self._resolve_parent_node()
        parent_key = node.get_path_string() if node is not None else self.combo_parent_pop.currentText().strip()
        scope_key = self._build_scope_key()
        scale_mode = self.combo_scale.currentText()
        cofactor = self._current_cofactor()
        cache_key = (
            id(raw_df),
            len(raw_df),
            parent_key,
            scope_key,
            col_x,
            col_y,
            scale_mode,
            cofactor,
        )

        if (
            self._vector_cache is not None
            and self._vector_cache[0] == cache_key
            and self._vector_cache[1]["raw_df"] is raw_df
        ):
            return self._vector_cache[1]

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
        self._vector_cache = (cache_key, entry)
        self._poly_cache = None
        self._cached_3d = None
        return entry

    def _deactivate_shape_selectors(self) -> None:
        if self.poly_selector is not None:
            try:
                self.poly_selector.set_active(False)
            except Exception:
                pass
            self.poly_selector = None
        if self.rect_selector is not None:
            try:
                self.rect_selector.set_active(False)
            except Exception:
                pass
            self.rect_selector = None
        if hasattr(self, "btn_draw_poly"):
            self.btn_draw_poly.setText("Draw Polygon")
            self.btn_draw_poly.setStyleSheet(BUTTON_SECONDARY)
        if hasattr(self, "btn_draw_rect"):
            self.btn_draw_rect.setText("Draw Box")
            self.btn_draw_rect.setStyleSheet(BUTTON_SECONDARY)

    # Interactive Plotting & Quadrant Rendering
    def _render_plot(self):
        self._deactivate_shape_selectors()
        self.figure.clear()
        self.line_x = None
        self.line_y = None
        self.ax = None

        cache = self._get_cached_vectors()
        if cache is None or not np.any(cache["row_mask"]):
            ax = self.figure.add_subplot(111)
            ax.set_facecolor(COLOR_WELL_BG)
            ax.text(
                0.5,
                0.5,
                "No cells in selected population / sample scope.\n"
                "Load an annotation table or adjust gating hierarchy.",
                color=COLOR_MUTED,
                ha="center",
                va="center",
                fontsize=12,
            )
            self.ax = ax
            self.canvas.draw_idle()
            return

        mx = self.combo_x.currentText()
        my = self.combo_y.currentText()
        mz = self.combo_z.currentText()
        mode = self.combo_mode.currentText()
        scale_short = self.combo_scale.currentText().split()[0]

        if mode.startswith("3D"):
            raw_df = cache["raw_df"]
            col_z = resolve_marker_col(raw_df, mz)
            if cache["col_y"] is None or col_z is None:
                self.canvas.draw_idle()
                return
            row_mask = cache["row_mask"]
            scale_mode = self.combo_scale.currentText()
            cofactor = self._current_cofactor()
            x_raw = self._transform_col_with_ref_bounds(
                raw_df, cache["col_x"], scale_mode, cofactor, row_mask=row_mask
            )
            y_raw = self._transform_col_with_ref_bounds(
                raw_df, cache["col_y"], scale_mode, cofactor, row_mask=row_mask
            )
            z_raw = self._transform_col_with_ref_bounds(
                raw_df, col_z, scale_mode, cofactor, row_mask=row_mask
            )
            valid_3d = np.isfinite(x_raw) & np.isfinite(y_raw) & np.isfinite(z_raw)
            vx3 = x_raw[valid_3d]
            vy3 = y_raw[valid_3d]
            vz3 = z_raw[valid_3d]
            self._cached_3d = (vx3, vy3, vz3)

            if len(vx3) > 25_000:
                step = max(2, (len(vx3) + 24_999) // 25_000)
                vx_p, vy_p, vz_p = vx3[::step], vy3[::step], vz3[::step]
            else:
                vx_p, vy_p, vz_p = vx3, vy3, vz3

            ax = self.figure.add_subplot(111, projection="3d")
            ax.set_facecolor(COLOR_WELL_BG)
            ax.scatter(vx_p, vy_p, vz_p, c=vy_p, cmap="viridis", s=6, alpha=0.6, edgecolors="none")
            ax.set_xlabel(mx, color=COLOR_TEXT_HEADER, fontsize=10)
            ax.set_ylabel(my, color=COLOR_TEXT_HEADER, fontsize=10)
            ax.set_zlabel(mz, color=COLOR_TEXT_HEADER, fontsize=10)
            ax.tick_params(colors=COLOR_MUTED, labelsize=8)
            ax.xaxis.pane.fill = False
            ax.yaxis.pane.fill = False
            ax.zaxis.pane.fill = False
            self.ax = ax

        elif mode.startswith("1D"):
            vx_1d = cache["vx_1d"]
            ax = self.figure.add_subplot(111)
            ax.set_facecolor(COLOR_WELL_BG)
            ax.hist(vx_1d, bins=60, color=COLOR_PRIMARY, edgecolor=COLOR_WELL_BG, alpha=0.85)
            ax.set_xlabel(f"{mx} ({scale_short})", color=COLOR_TEXT_HEADER, fontsize=11)
            ax.set_ylabel("Cell Count", color=COLOR_TEXT_HEADER, fontsize=11)
            ax.tick_params(colors=COLOR_MUTED, labelsize=9)
            for sp in ax.spines.values():
                sp.set_color(COLOR_CARD_BORDER)
            ax.grid(True, color=COLOR_CARD_BORDER, linestyle="--", linewidth=0.5, alpha=0.5)
            self.ax = ax
            self.line_x = ax.axvline(
                self.spin_tx.value(), color=COLOR_DANGER, linestyle="--", linewidth=2.0
            )

        else:
            if cache["col_y"] is None:
                self.canvas.draw_idle()
                return
            vx = cache["vx"]
            vy = cache["vy"]
            if len(vx) == 0:
                self.canvas.draw_idle()
                return

            ax = self.figure.add_subplot(111)
            ax.set_facecolor(COLOR_WELL_BG)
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
                if len(vx) > 25_000:
                    step = max(2, (len(vx) + 24_999) // 25_000)
                    vx_p, vy_p = vx[::step], vy[::step]
                else:
                    vx_p, vy_p = vx, vy
                ax.scatter(
                    vx_p,
                    vy_p,
                    c=COLOR_PRIMARY_HOVER,
                    s=5,
                    alpha=0.45,
                    edgecolors="none",
                    rasterized=True,
                )

            ax.set_xlabel(f"{mx} ({scale_short})", color=COLOR_TEXT_HEADER, fontsize=11)
            ax.set_ylabel(f"{my} ({scale_short})", color=COLOR_TEXT_HEADER, fontsize=11)
            ax.tick_params(colors=COLOR_MUTED, labelsize=9)
            for sp in ax.spines.values():
                sp.set_color(COLOR_CARD_BORDER)
            ax.grid(True, color=COLOR_CARD_BORDER, linestyle="--", linewidth=0.5, alpha=0.5)

            tx = self.spin_tx.value()
            ty = self.spin_ty.value()
            self.line_x = ax.axvline(
                tx, color=COLOR_DANGER, linestyle="--", linewidth=1.8, label=f"{mx} Cutoff"
            )
            self.line_y = ax.axhline(
                ty, color=COLOR_INFO, linestyle="--", linewidth=1.8, label=f"{my} Cutoff"
            )

            if self.polygon_vertices is not None and len(self.polygon_vertices) > 2:
                patch = plt.Polygon(
                    self.polygon_vertices,
                    closed=True,
                    fill=True,
                    facecolor=CONFIDENCE_HIGH_COLOR,
                    alpha=0.25,
                    edgecolor=CONFIDENCE_HIGH_COLOR,
                    linewidth=2.0,
                )
                ax.add_patch(patch)

            self.ax = ax

        self._update_quadrant_stats_and_lines()
        if mode.startswith("3D"):
            self.figure.subplots_adjust(left=0.05, right=0.95, top=0.95, bottom=0.05)
        else:
            self.figure.subplots_adjust(left=0.11, right=0.97, top=0.96, bottom=0.11)
        self.canvas.draw_idle()

    def _compute_shape_mask(self, vx: np.ndarray, vy: np.ndarray) -> np.ndarray:
        if self.polygon_vertices is None or len(self.polygon_vertices) <= 2:
            return np.zeros(len(vx), dtype=bool)
        if self._shape_kind == "box" and len(self.polygon_vertices) == 4:
            xs = self.polygon_vertices[:, 0]
            ys = self.polygon_vertices[:, 1]
            return (
                (vx >= float(xs.min()))
                & (vx <= float(xs.max()))
                & (vy >= float(ys.min()))
                & (vy <= float(ys.max()))
            )
        path = MplPath(self.polygon_vertices)
        return path.contains_points(np.column_stack((vx, vy)))

    def _update_quadrant_stats_and_lines(self):
        cache = self._get_cached_vectors()
        if cache is None:
            return

        tx = self.spin_tx.value()
        ty = self.spin_ty.value()
        tz = self.spin_tz.value() if hasattr(self, "spin_tz") else 0.0

        if hasattr(self, "line_x") and self.line_x:
            self.line_x.set_xdata([tx, tx])
        if hasattr(self, "line_y") and self.line_y:
            self.line_y.set_ydata([ty, ty])

        def _set_quad_cell(r: int, text: str) -> None:
            item = self.table_quads.item(r, 1)
            if not item:
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignCenter)
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                item.setForeground(QColor("#E0E0E0"))
                self.table_quads.setItem(r, 1, item)
            elif item.text() != text:
                item.setText(text)

        mode = self.combo_mode.currentText()
        if mode.startswith("1D"):
            vx = cache["vx_1d"]
            total = len(vx)
            if total == 0:
                return
            pos_cnt = int(np.count_nonzero(vx >= tx))
            neg_cnt = total - pos_cnt
            p_pos = (pos_cnt / total) * 100.0
            p_neg = (neg_cnt / total) * 100.0
            _set_quad_cell(0, f"{pos_cnt:,} ({p_pos:.1f}%)")
            _set_quad_cell(1, f"{neg_cnt:,} ({p_neg:.1f}%)")
        elif mode.startswith("3D") and self._cached_3d is not None:
            vx3, vy3, vz3 = self._cached_3d
            total = len(vx3)
            if total == 0:
                return
            xp = vx3 >= tx
            yp = vy3 >= ty
            zp = vz3 >= tz
            cnts = (
                int(np.count_nonzero(xp & yp & zp)),
                int(np.count_nonzero(xp & yp & (~zp))),
                int(np.count_nonzero(xp & (~yp) & (~zp))),
                int(np.count_nonzero((~xp) & (~yp) & (~zp))),
            )
            for r, cnt in enumerate(cnts):
                _set_quad_cell(r, f"{cnt:,} ({(cnt / total) * 100.0:.1f}%)")
        elif mode.startswith("2D") and cache["col_y"] is not None:
            vx = cache["vx"]
            vy = cache["vy"]
            total = len(vx)
            if total == 0:
                return

            x_pos = vx >= tx
            y_pos = vy >= ty
            n_x_pos = int(np.count_nonzero(x_pos))
            n_y_pos = int(np.count_nonzero(y_pos))
            q2_cnt = int(np.count_nonzero(x_pos & y_pos))
            q1_cnt = n_y_pos - q2_cnt
            q4_cnt = n_x_pos - q2_cnt
            q3_cnt = total - q1_cnt - q2_cnt - q4_cnt

            for r, cnt in enumerate((q1_cnt, q2_cnt, q3_cnt, q4_cnt)):
                pct = (cnt / total) * 100.0
                _set_quad_cell(r, f"{cnt:,} ({pct:.1f}%)")

            if self.polygon_vertices is not None and len(self.polygon_vertices) > 2:
                poly_key = (id(vx), total, self._shape_kind, self.polygon_vertices.tobytes())
                if self._poly_cache is not None and self._poly_cache[0] == poly_key:
                    p_cnt = self._poly_cache[1]
                else:
                    p_cnt = int(np.count_nonzero(self._compute_shape_mask(vx, vy)))
                    self._poly_cache = (poly_key, p_cnt)
                p_pct = (p_cnt / total) * 100.0
                self.lbl_poly_status.setText(
                    f"Shape Gate: {p_cnt:,} cells ({p_pct:.1f}% of {total:,})"
                )
                self.lbl_poly_status.setStyleSheet(
                    f"color: {CONFIDENCE_HIGH_COLOR}; font-size: 11px; font-weight: bold;"
                )

        self.canvas.draw_idle()
        self._update_impact_window_live()

    # Interactive Canvas Dragging for Cutoff Lines
    def _on_canvas_press(self, event):
        if event.inaxes != getattr(self, "ax", None) or event.button != 1:
            return
        if self.poly_selector is not None and self.poly_selector.active:
            return
        if self.rect_selector is not None and self.rect_selector.active:
            return

        tx = self.spin_tx.value()
        ty = self.spin_ty.value()
        tol_x = (self.ax.get_xlim()[1] - self.ax.get_xlim()[0]) * 0.04
        tol_y = (self.ax.get_ylim()[1] - self.ax.get_ylim()[0]) * 0.04

        if event.xdata is not None and abs(event.xdata - tx) < tol_x:
            self.dragging_line = "x"
            self.lbl_status.setText(f"Dragging {self.combo_x.currentText()} cutoff line")
        elif (
            self.line_y is not None
            and event.ydata is not None
            and abs(event.ydata - ty) < tol_y
        ):
            self.dragging_line = "y"
            self.lbl_status.setText(f"Dragging {self.combo_y.currentText()} cutoff line")

    def _on_canvas_motion(self, event):
        if not self.dragging_line or event.inaxes != getattr(self, "ax", None):
            return
        if self.dragging_line == "x" and event.xdata is not None:
            self.spin_tx.blockSignals(True)
            self.spin_tx.setValue(float(event.xdata))
            self.spin_tx.blockSignals(False)
            self._update_quadrant_stats_and_lines()
        elif self.dragging_line == "y" and event.ydata is not None:
            self.spin_ty.blockSignals(True)
            self.spin_ty.setValue(float(event.ydata))
            self.spin_ty.blockSignals(False)
            self._update_quadrant_stats_and_lines()

    def _on_canvas_release(self, event):
        if self.dragging_line:
            self.lbl_status.setText(
                "Threshold updated. Select target gate and click 'Apply Gate to Cells'."
            )
            self.dragging_line = None
            if self.host_widget is not None:
                self.host_widget.spin_tx.setValue(self.spin_tx.value())
                self.host_widget.spin_ty.setValue(self.spin_ty.value())

    # Interactive Polygon & Rectangle Gating
    def _select_shape_target_option(self) -> None:
        for idx in range(self.combo_target_pop.count()):
            txt = self.combo_target_pop.itemText(idx)
            if "Inside Shape" in txt or "Inside Polygon" in txt:
                self.combo_target_pop.blockSignals(True)
                self.combo_target_pop.setCurrentIndex(idx)
                self.combo_target_pop.blockSignals(False)
                break

    def _toggle_polygon_tool(self):
        if not self.combo_mode.currentText().startswith("2D"):
            QMessageBox.information(
                self, "Mode Notice", "Switch to a 2D mode to draw polygon shape gates."
            )
            return
        if getattr(self, "ax", None) is None:
            return

        if self.poly_selector is not None and self.poly_selector.active:
            self._deactivate_shape_selectors()
            return

        self._deactivate_shape_selectors()
        self.btn_draw_poly.setText("Cancel Polygon")
        self.btn_draw_poly.setStyleSheet(BUTTON_CTA)
        self.lbl_status.setText(
            "Click to add polygon vertices. Double-click or press Enter to close."
        )

        def on_select(vertices):
            self.polygon_vertices = np.array(vertices, dtype=float)
            self._shape_kind = "polygon"
            self._poly_cache = None
            self._select_shape_target_option()
            self.lbl_status.setText(
                "Polygon gate closed. Click 'Apply Gate to Cells' to assign phenotype."
            )
            self._render_plot()

        self.poly_selector = PolygonSelector(
            self.ax,
            on_select,
            props=dict(color=CONFIDENCE_HIGH_COLOR, linestyle="-", linewidth=2, alpha=0.9),
            draw_bounding_box=False,
        )

    def _toggle_rect_tool(self):
        if not self.combo_mode.currentText().startswith("2D"):
            QMessageBox.information(
                self, "Mode Notice", "Switch to a 2D mode to draw rectangular box gates."
            )
            return
        if getattr(self, "ax", None) is None:
            return

        if self.rect_selector is not None and self.rect_selector.active:
            self._deactivate_shape_selectors()
            return

        self._deactivate_shape_selectors()
        self.btn_draw_rect.setText("Cancel Box")
        self.btn_draw_rect.setStyleSheet(BUTTON_CTA)
        self.lbl_status.setText("Click and drag on the plot to draw a rectangular box gate.")

        def on_rect_select(eclick, erelease):
            if (
                eclick.xdata is None
                or erelease.xdata is None
                or eclick.ydata is None
                or erelease.ydata is None
            ):
                return
            x_lo, x_hi = sorted((float(eclick.xdata), float(erelease.xdata)))
            y_lo, y_hi = sorted((float(eclick.ydata), float(erelease.ydata)))
            if x_hi <= x_lo or y_hi <= y_lo:
                return
            self.polygon_vertices = np.array(
                [[x_lo, y_lo], [x_hi, y_lo], [x_hi, y_hi], [x_lo, y_hi]],
                dtype=float,
            )
            self._shape_kind = "box"
            self._poly_cache = None
            self._select_shape_target_option()
            self.lbl_status.setText(
                "Box gate drawn. Click 'Apply Gate to Cells' to assign phenotype."
            )
            self._render_plot()

        self.rect_selector = RectangleSelector(
            self.ax,
            on_rect_select,
            useblit=False,
            button=[1],
            minspanx=1e-6,
            minspany=1e-6,
            spancoords="data",
            interactive=False,
            props=dict(
                facecolor=CONFIDENCE_HIGH_COLOR,
                edgecolor=CONFIDENCE_HIGH_COLOR,
                alpha=0.25,
                fill=True,
                linewidth=2.0,
            ),
        )

    def _clear_polygon(self):
        self.polygon_vertices = None
        self._shape_kind = None
        self._poly_cache = None
        self._deactivate_shape_selectors()
        self.lbl_poly_status.setText("Shape Gate: None defined")
        self.lbl_poly_status.setStyleSheet(
            f"color: {COLOR_MUTED}; font-size: 11px; font-style: italic;"
        )
        self._render_plot()

    # Gating Application & Hierarchy Update
    def _compute_gate_mask_and_criteria(
        self,
        vx: np.ndarray,
        vy: np.ndarray,
        vz: Optional[np.ndarray],
        mx: str,
        my: str,
        mz: str,
        tx: float,
        ty: float,
        tz: float,
        target_pop: str,
    ) -> tuple[np.ndarray, str]:
        if "Inside Shape" in target_pop or "Inside Polygon" in target_pop:
            if self.polygon_vertices is not None and len(self.polygon_vertices) > 2:
                kind = "Box Gate" if self._shape_kind == "box" else "Polygon Gate"
                return self._compute_shape_mask(vx, vy), kind
            return np.zeros(len(vx), dtype=bool), "No shape gate defined"
        if "Triple Positive" in target_pop and vz is not None:
            return (
                (vx >= tx) & (vy >= ty) & (vz >= tz),
                f"{mx} >= {tx:.2f} & {my} >= {ty:.2f} & {mz} >= {tz:.2f}",
            )
        if "Triple Negative" in target_pop and vz is not None:
            return (
                (vx < tx) & (vy < ty) & (vz < tz),
                f"{mx} < {tx:.2f} & {my} < {ty:.2f} & {mz} < {tz:.2f}",
            )
        if "Double Positive" in target_pop and "Q2" not in target_pop:
            if vz is not None:
                return (
                    (vx >= tx) & (vy >= ty) & (vz < tz),
                    f"{mx} >= {tx:.2f} & {my} >= {ty:.2f} & {mz} < {tz:.2f}",
                )
            return (vx >= tx) & (vy >= ty), f"{mx} >= {tx:.2f} & {my} >= {ty:.2f}"
        if "Single Positive" in target_pop:
            if vz is not None:
                return (
                    (vx >= tx) & (vy < ty) & (vz < tz),
                    f"{mx} >= {tx:.2f} & {my} < {ty:.2f} & {mz} < {tz:.2f}",
                )
            return (vx >= tx) & (vy < ty), f"{mx} >= {tx:.2f} & {my} < {ty:.2f}"
        if "Q2" in target_pop:
            return (vx >= tx) & (vy >= ty), f"{mx} >= {tx:.2f} & {my} >= {ty:.2f}"
        if "Q1" in target_pop:
            return (vx < tx) & (vy >= ty), f"{mx} < {tx:.2f} & {my} >= {ty:.2f}"
        if "Q4" in target_pop:
            return (vx >= tx) & (vy < ty), f"{mx} >= {tx:.2f} & {my} < {ty:.2f}"
        if "Q3" in target_pop:
            return (vx < tx) & (vy < ty), f"{mx} < {tx:.2f} & {my} < {ty:.2f}"
        if "(Negative)" in target_pop:
            return (vx < tx), f"{mx} < {tx:.2f}"
        return (vx >= tx), f"{mx} >= {tx:.2f}"

    def _assign_df_label(
        self, raw_df: pd.DataFrame, mask: np.ndarray, col: str, label: str
    ) -> None:
        if col not in raw_df.columns:
            raw_df[col] = "Unassigned"
        if raw_df[col].dtype.name == "category":
            if label not in raw_df[col].cat.categories:
                raw_df[col] = raw_df[col].cat.add_categories([label])
        raw_df.loc[mask, col] = label

    def _append_history_row(
        self, label_name: str, match_count: int, pct: float, mx: str, my: str
    ) -> None:
        r_idx = self.table_history.rowCount()
        self.table_history.insertRow(r_idx)
        self.table_history.setItem(r_idx, 0, QTableWidgetItem(label_name))
        self.table_history.setItem(r_idx, 1, QTableWidgetItem(f"{match_count:,}"))
        self.table_history.setItem(r_idx, 2, QTableWidgetItem(f"{pct:.1f}%"))
        self.table_history.setItem(r_idx, 3, QTableWidgetItem(f"{mx} / {my}"))

    def _current_scale_mode(self) -> str:
        if hasattr(self, "combo_scale"):
            return self.combo_scale.currentText() or "Arcsinh"
        return "Arcsinh"

    def _build_gate_definition(
        self,
        *,
        label_name: str,
        color: str,
        parent_node: Optional[GatingHierarchyNode],
        gate_type: str,
        mx: str,
        tx: Optional[float] = None,
        dir_x: str = "above",
        my: Optional[str] = None,
        ty: Optional[float] = None,
        dir_y: str = "above",
        mz: Optional[str] = None,
        tz: Optional[float] = None,
        dir_z: str = "above",
        vertices: Optional[np.ndarray] = None,
        raw_df: Optional[pd.DataFrame] = None,
    ) -> GateDefinition:
        parent_path = (
            parent_node.get_path_string()
            if (parent_node is not None and parent_node.parent is not None)
            else None
        )
        scale_mode = self._current_scale_mode()
        cofactor = self._current_cofactor()
        base_meta: dict[str, Any] = {
            "gate_type": gate_type,
            "scale_mode": scale_mode,
            "cofactor": cofactor,
        }
        eff_df = raw_df if raw_df is not None else self._get_raw_data()
        scale_low = str(scale_mode or "").lower()
        is_minmax = "min-max" in scale_low or "minmax" in scale_low
        z_bounds: Optional[tuple[float, float]] = None
        if is_minmax and eff_df is not None and not eff_df.empty:
            norm_bounds_map: dict[str, list[float]] = {}
            col_x = resolve_marker_col(eff_df, mx) if mx else None
            if col_x is not None:
                mn_x, mx_x = self._compute_col_norm_bounds(eff_df, col_x)
                norm_bounds_map[mx] = [mn_x, mx_x]
                base_meta["norm_min"] = mn_x
                base_meta["norm_max"] = mx_x
                base_meta["norm_min_x"] = mn_x
                base_meta["norm_max_x"] = mx_x
            if my and gate_type != "1d":
                col_y = resolve_marker_col(eff_df, my)
                if col_y is not None:
                    mn_y, mx_y = self._compute_col_norm_bounds(eff_df, col_y)
                    norm_bounds_map[my] = [mn_y, mx_y]
                    base_meta["norm_min_y"] = mn_y
                    base_meta["norm_max_y"] = mx_y
            if mz and gate_type == "nd":
                col_z = resolve_marker_col(eff_df, mz)
                if col_z is not None:
                    mn_z, mx_z = self._compute_col_norm_bounds(eff_df, col_z)
                    norm_bounds_map[mz] = [mn_z, mx_z]
                    base_meta["norm_min_z"] = mn_z
                    base_meta["norm_max_z"] = mx_z
                    z_bounds = (mn_z, mx_z)
            if norm_bounds_map:
                base_meta["norm_bounds"] = norm_bounds_map

        if gate_type == "box" and vertices is not None and len(vertices) == 4:
            xs = vertices[:, 0]
            ys = vertices[:, 1]
            return GateDefinition(
                name=label_name,
                marker=mx,
                threshold=float(xs.min()),
                direction="range",
                upper_threshold=float(xs.max()),
                marker_y=my,
                threshold_y=float(ys.min()),
                direction_y="range",
                upper_threshold_y=float(ys.max()),
                parent_name=parent_path,
                color=color,
                metadata=base_meta,
            )

        if gate_type == "polygon" and vertices is not None and len(vertices) >= 3:
            return GateDefinition(
                name=label_name,
                marker=mx,
                marker_y=my,
                polygon=[(float(pt[0]), float(pt[1])) for pt in vertices],
                parent_name=parent_path,
                color=color,
                metadata=base_meta,
            )

        if gate_type == "1d" or not my or ty is None:
            base_meta["gate_type"] = "1d"
            return GateDefinition(
                name=label_name,
                marker=mx,
                threshold=float(tx if tx is not None else 0.0),
                direction=dir_x,
                parent_name=parent_path,
                color=color,
                metadata=base_meta,
            )

        if gate_type == "nd" and mz and tz is not None:
            rule_z: dict[str, Any] = {
                "marker": mz,
                "threshold": float(tz),
                "direction": dir_z,
            }
            if z_bounds is not None:
                rule_z["norm_min"] = z_bounds[0]
                rule_z["norm_max"] = z_bounds[1]
            nd_rules = [
                {"marker": mx, "threshold": float(tx if tx is not None else 0.0), "direction": dir_x},
                {"marker": my, "threshold": float(ty), "direction": dir_y},
                rule_z,
            ]
            base_meta["nd_rules"] = nd_rules
            base_meta["extra_rules"] = [rule_z]
            base_meta["marker_z"] = mz
            base_meta["threshold_z"] = float(tz)
            base_meta["direction_z"] = dir_z
            return GateDefinition(
                name=label_name,
                marker=mx,
                threshold=float(tx if tx is not None else 0.0),
                direction=dir_x,
                marker_y=my,
                threshold_y=float(ty),
                direction_y=dir_y,
                parent_name=parent_path,
                color=color,
                metadata=base_meta,
            )

        base_meta["gate_type"] = "quadrant"
        return GateDefinition(
            name=label_name,
            marker=mx,
            threshold=float(tx if tx is not None else 0.0),
            direction=dir_x,
            marker_y=my,
            threshold_y=float(ty),
            direction_y=dir_y,
            parent_name=parent_path,
            color=color,
            metadata=base_meta,
        )

    def _resolve_single_gate_definition(
        self,
        *,
        label_name: str,
        color: str,
        parent_node: Optional[GatingHierarchyNode],
        mode: str,
        target_pop: str,
        mx: str,
        my: Optional[str],
        mz: Optional[str],
        tx: float,
        ty: float,
        tz: float,
        has_y: bool,
        has_z: bool,
    ) -> GateDefinition:
        if "Inside Shape" in target_pop or "Inside Polygon" in target_pop:
            shape_type = (
                "box"
                if (
                    self._shape_kind == "box"
                    and self.polygon_vertices is not None
                    and len(self.polygon_vertices) == 4
                )
                else "polygon"
            )
            return self._build_gate_definition(
                label_name=label_name,
                color=color,
                parent_node=parent_node,
                gate_type=shape_type,
                mx=mx,
                my=my,
                vertices=self.polygon_vertices,
            )

        if mode.startswith("1D") or not has_y or not my:
            dir_x = "<" if "(Negative)" in target_pop else "above"
            return self._build_gate_definition(
                label_name=label_name,
                color=color,
                parent_node=parent_node,
                gate_type="1d",
                mx=mx,
                tx=tx,
                dir_x=dir_x,
            )

        if mode.startswith("3D") and has_z and mz:
            if "Triple Positive" in target_pop:
                dirs = ("above", "above", "above")
            elif "Triple Negative" in target_pop:
                dirs = ("<", "<", "<")
            elif "Double Positive" in target_pop and "Q2" not in target_pop:
                dirs = ("above", "above", "<")
            elif "Single Positive" in target_pop:
                dirs = ("above", "<", "<")
            elif "Q2" in target_pop:
                return self._build_gate_definition(
                    label_name=label_name,
                    color=color,
                    parent_node=parent_node,
                    gate_type="quadrant",
                    mx=mx,
                    tx=tx,
                    dir_x="above",
                    my=my,
                    ty=ty,
                    dir_y="above",
                )
            elif "Q1" in target_pop:
                return self._build_gate_definition(
                    label_name=label_name,
                    color=color,
                    parent_node=parent_node,
                    gate_type="quadrant",
                    mx=mx,
                    tx=tx,
                    dir_x="<",
                    my=my,
                    ty=ty,
                    dir_y="above",
                )
            elif "Q4" in target_pop:
                return self._build_gate_definition(
                    label_name=label_name,
                    color=color,
                    parent_node=parent_node,
                    gate_type="quadrant",
                    mx=mx,
                    tx=tx,
                    dir_x="above",
                    my=my,
                    ty=ty,
                    dir_y="<",
                )
            elif "Q3" in target_pop:
                return self._build_gate_definition(
                    label_name=label_name,
                    color=color,
                    parent_node=parent_node,
                    gate_type="quadrant",
                    mx=mx,
                    tx=tx,
                    dir_x="<",
                    my=my,
                    ty=ty,
                    dir_y="<",
                )
            else:
                dir_x = "<" if "(Negative)" in target_pop else "above"
                return self._build_gate_definition(
                    label_name=label_name,
                    color=color,
                    parent_node=parent_node,
                    gate_type="1d",
                    mx=mx,
                    tx=tx,
                    dir_x=dir_x,
                )
            return self._build_gate_definition(
                label_name=label_name,
                color=color,
                parent_node=parent_node,
                gate_type="nd",
                mx=mx,
                tx=tx,
                dir_x=dirs[0],
                my=my,
                ty=ty,
                dir_y=dirs[1],
                mz=mz,
                tz=tz,
                dir_z=dirs[2],
            )

        if "Double Positive" in target_pop or "Q2" in target_pop:
            dir_x, dir_y = "above", "above"
        elif "Single Positive" in target_pop or "Q4" in target_pop:
            dir_x, dir_y = "above", "<"
        elif "Q1" in target_pop:
            dir_x, dir_y = "<", "above"
        elif "Q3" in target_pop:
            dir_x, dir_y = "<", "<"
        else:
            dir_x = "<" if "(Negative)" in target_pop else "above"
            return self._build_gate_definition(
                label_name=label_name,
                color=color,
                parent_node=parent_node,
                gate_type="1d",
                mx=mx,
                tx=tx,
                dir_x=dir_x,
            )
        return self._build_gate_definition(
            label_name=label_name,
            color=color,
            parent_node=parent_node,
            gate_type="quadrant",
            mx=mx,
            tx=tx,
            dir_x=dir_x,
            my=my,
            ty=ty,
            dir_y=dir_y,
        )

    def _record_root_gate_metadata(
        self,
        raw_df: pd.DataFrame,
        target_col: str,
        gate_names: tuple[str, ...] | list[str],
        scope_mask: Optional[np.ndarray] = None,
    ) -> None:
        if not self.host_widget or not hasattr(self.host_widget, "hierarchy_root"):
            return
        root = self.host_widget.hierarchy_root
        eff_scope = (
            np.asarray(scope_mask, dtype=bool)
            if (scope_mask is not None and len(scope_mask) == len(raw_df))
            else np.ones(len(raw_df), dtype=bool)
        )
        root.record_governed_scope(target_col, eff_scope)
        known = getattr(root, "_governed_gate_names", None)
        if not isinstance(known, set):
            known = set()
            root._governed_gate_names = known
        for name in gate_names:
            if name:
                known.add(str(name))

    def _commit_single_gate(
        self,
        raw_df: pd.DataFrame,
        mask: np.ndarray,
        target_col: str,
        label_name: str,
        color: str,
        markers_tuple: tuple[str, ...],
        criteria: str,
        parent_node: Optional[GatingHierarchyNode],
        *,
        gate_definition: Optional[GateDefinition] = None,
        scope_mask: Optional[np.ndarray] = None,
        defer_refresh: bool = False,
    ) -> int:
        cnt = int(np.count_nonzero(mask))
        if cnt == 0:
            return 0
        self._assign_df_label(raw_df, mask, target_col, label_name)
        if self.host_widget and hasattr(self.host_widget, "hierarchy_root"):
            p_node = parent_node or self.host_widget.hierarchy_root
            GatingHierarchyNode(
                name=label_name,
                parent=p_node,
                cell_mask=mask,
                color=color,
                markers=markers_tuple,
                criteria_desc=criteria,
                total_cells_count=cnt,
                gate_definition=gate_definition,
                scope_mask=scope_mask,
            )
            self._record_root_gate_metadata(
                raw_df, target_col, (label_name,), scope_mask=scope_mask
            )
        pct = (cnt / len(raw_df)) * 100.0
        mx = markers_tuple[0] if len(markers_tuple) > 0 else "X"
        my = markers_tuple[1] if len(markers_tuple) > 1 else ""
        self._append_history_row(label_name, cnt, pct, mx, my)
        self.gateApplied.emit(
            {
                "label": label_name,
                "color": color,
                "target_col": target_col,
                "count": cnt,
                "pct": pct,
                "markers": markers_tuple,
                "mask": mask,
                "defer_refresh": defer_refresh,
            }
        )
        if not defer_refresh:
            self.phenotypesUpdated.emit()
        return cnt

    def _apply_subset_batch(
        self,
        raw_df: pd.DataFrame,
        base_mask: np.ndarray,
        subsets: list[tuple[Any, ...]],
        target_col: str,
        markers_tuple: tuple[str, ...],
        parent_node: Optional[GatingHierarchyNode],
        *,
        scope_mask: Optional[np.ndarray] = None,
    ) -> int:
        non_empty: list[tuple[str, np.ndarray, str, str, int, Optional[GateDefinition]]] = []
        for entry in subsets:
            lbl, s_mask, crit, col_hex = entry[0], entry[1], entry[2], entry[3]
            gate_def = entry[4] if len(entry) > 4 else None
            eff_mask = base_mask & s_mask
            cnt = int(np.count_nonzero(eff_mask))
            if cnt > 0:
                non_empty.append((lbl, eff_mask, crit, col_hex, cnt, gate_def))
        if not non_empty:
            return 0

        # Persist all labels and hierarchy nodes before triggering the final canvas refresh.
        total_applied = 0
        payloads: list[dict] = []
        applied_names: list[str] = []
        for lbl, eff_mask, crit, col_hex, cnt, gate_def in non_empty:
            self._assign_df_label(raw_df, eff_mask, target_col, lbl)
            applied_names.append(lbl)
            if self.host_widget and hasattr(self.host_widget, "hierarchy_root"):
                p_node = parent_node or self.host_widget.hierarchy_root
                GatingHierarchyNode(
                    name=lbl,
                    parent=p_node,
                    cell_mask=eff_mask,
                    color=col_hex,
                    markers=markers_tuple,
                    criteria_desc=crit,
                    total_cells_count=cnt,
                    gate_definition=gate_def,
                    scope_mask=scope_mask,
                )
            pct = (cnt / len(raw_df)) * 100.0
            mx = markers_tuple[0] if len(markers_tuple) > 0 else "X"
            my = markers_tuple[1] if len(markers_tuple) > 1 else ""
            self._append_history_row(lbl, cnt, pct, mx, my)
            payloads.append(
                {
                    "label": lbl,
                    "color": col_hex,
                    "target_col": target_col,
                    "count": cnt,
                    "pct": pct,
                    "markers": markers_tuple,
                    "mask": eff_mask,
                }
            )
            total_applied += cnt

        self._record_root_gate_metadata(
            raw_df, target_col, applied_names, scope_mask=scope_mask
        )
        last_idx = len(payloads) - 1
        for idx, payload in enumerate(payloads):
            payload["defer_refresh"] = idx < last_idx
            self.gateApplied.emit(payload)
        self.phenotypesUpdated.emit()
        return total_applied

    def _sync_history_table_from_tree(self) -> None:
        self.table_history.setRowCount(0)
        if not self.host_widget or not hasattr(self.host_widget, "hierarchy_root"):
            return
        raw_df = self._get_raw_data()
        total_n = len(raw_df) if raw_df is not None and not raw_df.empty else 0
        for node in self.host_widget.hierarchy_root.get_all_nodes():
            if node.parent is None:
                continue
            cnt = node.cell_count
            pct = (cnt / total_n) * 100.0 if total_n > 0 else node.total_percentage
            m_str = " / ".join(node.markers) if node.markers else "All"
            r_idx = self.table_history.rowCount()
            self.table_history.insertRow(r_idx)
            self.table_history.setItem(r_idx, 0, QTableWidgetItem(node.name))
            self.table_history.setItem(r_idx, 1, QTableWidgetItem(f"{cnt:,}"))
            self.table_history.setItem(r_idx, 2, QTableWidgetItem(f"{pct:.1f}%"))
            self.table_history.setItem(r_idx, 3, QTableWidgetItem(m_str))

    def _apply_gate(self):
        label_name = self.txt_phenotype_name.text().strip()
        mx = self.combo_x.currentText()
        my = self.combo_y.currentText()
        mz = self.combo_z.currentText()
        if not label_name:
            mode_txt = self.combo_mode.currentText()
            t_pop = self.combo_target_pop.currentText()
            if mode_txt.startswith("1D"):
                label_name = f"{mx}-" if "(Negative)" in t_pop else f"{mx}+"
            elif mode_txt.startswith("3D"):
                label_name = f"{mx}+ {my}+ {mz}+"
            else:
                label_name = f"{mx}+ {my}+"

        raw_df = self._get_raw_data()
        if raw_df is None or raw_df.empty:
            QMessageBox.warning(self, "No Data", "No active cell dataframe available.")
            return

        col_x = resolve_marker_col(raw_df, mx)
        col_y = resolve_marker_col(raw_df, my)
        col_z = resolve_marker_col(raw_df, mz)
        if col_x is None:
            QMessageBox.warning(
                self, "Missing Marker", f"Marker '{mx}' was not found in active data."
            )
            return

        scale_mode = self._current_scale_mode()
        cofactor = self._current_cofactor()
        vx = self._transform_col_with_ref_bounds(raw_df, col_x, scale_mode, cofactor)
        vy = (
            self._transform_col_with_ref_bounds(raw_df, col_y, scale_mode, cofactor)
            if col_y is not None
            else np.zeros_like(vx)
        )
        vz = (
            self._transform_col_with_ref_bounds(raw_df, col_z, scale_mode, cofactor)
            if col_z is not None
            else None
        )

        tx = self.spin_tx.value()
        ty = self.spin_ty.value()
        tz = self.spin_tz.value() if hasattr(self, "spin_tz") else 0.0
        target_pop = self.combo_target_pop.currentText()

        parent_node = self._resolve_parent_node()

        scope_row_mask = self._scope_row_mask(raw_df)
        base_mask = scope_row_mask.copy()
        if (
            parent_node is not None
            and parent_node.cell_mask is not None
            and len(parent_node.cell_mask) == len(raw_df)
        ):
            base_mask = base_mask & parent_node.cell_mask

        if not np.any(base_mask):
            QMessageBox.warning(self, "No Cells", "No cells in active parent population.")
            return

        raw_target_col = self.combo_col.currentText().strip()
        if raw_target_col and raw_target_col.lower() not in _PROTECTED_GT_COLS:
            target_col = raw_target_col
        elif "Manual_Gate" in raw_df.columns:
            target_col = "Manual_Gate"
        elif "Verified_CellType" in raw_df.columns:
            target_col = "Verified_CellType"
        else:
            target_col = "Manual_Gate"
        if target_col != raw_target_col:
            self.combo_col.blockSignals(True)
            if self.combo_col.findText(target_col) == -1:
                self.combo_col.addItem(target_col)
            self.combo_col.setCurrentText(target_col)
            self.combo_col.blockSignals(False)

        if "All 4 Subsets" in target_pop and col_y is not None:
            quad_specs = [
                (
                    f"{mx}+ {my}+",
                    (vx >= tx) & (vy >= ty),
                    f"{mx} >= {tx:.2f} & {my} >= {ty:.2f}",
                    CONFIDENCE_HIGH_COLOR,
                    "above",
                    "above",
                ),
                (
                    f"{mx}- {my}+",
                    (vx < tx) & (vy >= ty),
                    f"{mx} < {tx:.2f} & {my} >= {ty:.2f}",
                    COLOR_INFO,
                    "<",
                    "above",
                ),
                (
                    f"{mx}- {my}-",
                    (vx < tx) & (vy < ty),
                    f"{mx} < {tx:.2f} & {my} < {ty:.2f}",
                    COLOR_MUTED,
                    "<",
                    "<",
                ),
                (
                    f"{mx}+ {my}-",
                    (vx >= tx) & (vy < ty),
                    f"{mx} >= {tx:.2f} & {my} < {ty:.2f}",
                    COLOR_WARNING,
                    "above",
                    "<",
                ),
            ]
            quads = [
                (
                    lbl,
                    s_mask,
                    crit,
                    col_hex,
                    self._build_gate_definition(
                        label_name=lbl,
                        color=col_hex,
                        parent_node=parent_node,
                        gate_type="quadrant",
                        mx=mx,
                        tx=tx,
                        dir_x=d_x,
                        my=my,
                        ty=ty,
                        dir_y=d_y,
                    ),
                )
                for lbl, s_mask, crit, col_hex, d_x, d_y in quad_specs
            ]
            total_applied = self._apply_subset_batch(
                raw_df,
                base_mask,
                quads,
                target_col,
                (mx, my),
                parent_node,
                scope_mask=scope_row_mask,
            )
            if total_applied == 0:
                if hasattr(self, "lbl_apply_feedback"):
                    self.lbl_apply_feedback.setText("No cells matched this gating cutoff.")
                    self.lbl_apply_feedback.setStyleSheet(
                        f"color: {COLOR_DANGER}; font-weight: bold; font-size: 11px;"
                    )
                return
            self._invalidate_caches()
            self._refresh_parent_combo()
            self._refresh_hierarchy_tree_view()
            if self.host_widget and hasattr(self.host_widget, "_refresh_dock_hierarchy_tree"):
                self.host_widget._refresh_dock_hierarchy_tree()
            if hasattr(self, "lbl_apply_feedback"):
                self.lbl_apply_feedback.setText(
                    f"Applied all 4 subsets ({total_applied:,} cells) -> '{target_col}'"
                )
                self.lbl_apply_feedback.setStyleSheet(
                    f"color: {CONFIDENCE_HIGH_COLOR}; font-weight: bold; font-size: 11px;"
                )
            self._render_plot()
            return

        if "All 8 Subsets" in target_pop and col_y is not None and vz is not None:
            octant_specs = [
                (
                    f"{mx}+ {my}+ {mz}+",
                    (vx >= tx) & (vy >= ty) & (vz >= tz),
                    f"{mx} >= {tx:.2f} & {my} >= {ty:.2f} & {mz} >= {tz:.2f}",
                    CONFIDENCE_HIGH_COLOR,
                    ("above", "above", "above"),
                ),
                (
                    f"{mx}+ {my}+ {mz}-",
                    (vx >= tx) & (vy >= ty) & (vz < tz),
                    f"{mx} >= {tx:.2f} & {my} >= {ty:.2f} & {mz} < {tz:.2f}",
                    COLOR_INFO,
                    ("above", "above", "<"),
                ),
                (
                    f"{mx}+ {my}- {mz}+",
                    (vx >= tx) & (vy < ty) & (vz >= tz),
                    f"{mx} >= {tx:.2f} & {my} < {ty:.2f} & {mz} >= {tz:.2f}",
                    COLOR_WARNING,
                    ("above", "<", "above"),
                ),
                (
                    f"{mx}+ {my}- {mz}-",
                    (vx >= tx) & (vy < ty) & (vz < tz),
                    f"{mx} >= {tx:.2f} & {my} < {ty:.2f} & {mz} < {tz:.2f}",
                    "#FF6D00",
                    ("above", "<", "<"),
                ),
                (
                    f"{mx}- {my}+ {mz}+",
                    (vx < tx) & (vy >= ty) & (vz >= tz),
                    f"{mx} < {tx:.2f} & {my} >= {ty:.2f} & {mz} >= {tz:.2f}",
                    "#D500F9",
                    ("<", "above", "above"),
                ),
                (
                    f"{mx}- {my}+ {mz}-",
                    (vx < tx) & (vy >= ty) & (vz < tz),
                    f"{mx} < {tx:.2f} & {my} >= {ty:.2f} & {mz} < {tz:.2f}",
                    "#66BB6A",
                    ("<", "above", "<"),
                ),
                (
                    f"{mx}- {my}- {mz}+",
                    (vx < tx) & (vy < ty) & (vz >= tz),
                    f"{mx} < {tx:.2f} & {my} < {ty:.2f} & {mz} >= {tz:.2f}",
                    "#FF0055",
                    ("<", "<", "above"),
                ),
                (
                    f"{mx}- {my}- {mz}-",
                    (vx < tx) & (vy < ty) & (vz < tz),
                    f"{mx} < {tx:.2f} & {my} < {ty:.2f} & {mz} < {tz:.2f}",
                    COLOR_MUTED,
                    ("<", "<", "<"),
                ),
            ]
            octants = [
                (
                    lbl,
                    s_mask,
                    crit,
                    col_hex,
                    self._build_gate_definition(
                        label_name=lbl,
                        color=col_hex,
                        parent_node=parent_node,
                        gate_type="nd",
                        mx=mx,
                        tx=tx,
                        dir_x=dirs[0],
                        my=my,
                        ty=ty,
                        dir_y=dirs[1],
                        mz=mz,
                        tz=tz,
                        dir_z=dirs[2],
                    ),
                )
                for lbl, s_mask, crit, col_hex, dirs in octant_specs
            ]
            total_applied = self._apply_subset_batch(
                raw_df,
                base_mask,
                octants,
                target_col,
                (mx, my, mz),
                parent_node,
                scope_mask=scope_row_mask,
            )
            if total_applied == 0:
                if hasattr(self, "lbl_apply_feedback"):
                    self.lbl_apply_feedback.setText("No cells matched this gating cutoff.")
                    self.lbl_apply_feedback.setStyleSheet(
                        f"color: {COLOR_DANGER}; font-weight: bold; font-size: 11px;"
                    )
                return
            self._invalidate_caches()
            self._refresh_parent_combo()
            self._refresh_hierarchy_tree_view()
            if self.host_widget and hasattr(self.host_widget, "_refresh_dock_hierarchy_tree"):
                self.host_widget._refresh_dock_hierarchy_tree()
            if hasattr(self, "lbl_apply_feedback"):
                self.lbl_apply_feedback.setText(
                    f"Applied all 8 subsets ({total_applied:,} cells) -> '{target_col}'"
                )
                self.lbl_apply_feedback.setStyleSheet(
                    f"color: {CONFIDENCE_HIGH_COLOR}; font-weight: bold; font-size: 11px;"
                )
            self._render_plot()
            return

        if ("Inside Shape" in target_pop or "Inside Polygon" in target_pop) and (
            self.polygon_vertices is None or len(self.polygon_vertices) <= 2
        ):
            if hasattr(self, "lbl_apply_feedback"):
                self.lbl_apply_feedback.setText("Draw a polygon or box shape gate first.")
                self.lbl_apply_feedback.setStyleSheet(
                    f"color: {COLOR_DANGER}; font-weight: bold; font-size: 11px;"
                )
            return

        gate_mask, criteria = self._compute_gate_mask_and_criteria(
            vx, vy, vz, mx, my, mz, tx, ty, tz, target_pop
        )
        final_mask = base_mask & gate_mask
        mode = self.combo_mode.currentText()
        if mode.startswith("1D"):
            markers_tuple: tuple[str, ...] = (mx,)
        elif mode.startswith("3D"):
            markers_tuple = (mx, my, mz)
        else:
            markers_tuple = (mx, my)
        gate_def = self._resolve_single_gate_definition(
            label_name=label_name,
            color=self.selected_color,
            parent_node=parent_node,
            mode=mode,
            target_pop=target_pop,
            mx=mx,
            my=my if col_y is not None else None,
            mz=mz if vz is not None else None,
            tx=float(tx),
            ty=float(ty),
            tz=float(tz),
            has_y=(col_y is not None),
            has_z=(vz is not None),
        )
        match_count = self._commit_single_gate(
            raw_df,
            final_mask,
            target_col,
            label_name,
            self.selected_color,
            markers_tuple,
            criteria,
            parent_node,
            gate_definition=gate_def,
            scope_mask=scope_row_mask,
        )
        if match_count == 0:
            if hasattr(self, "lbl_apply_feedback"):
                self.lbl_apply_feedback.setText("No cells matched this gating cutoff.")
                self.lbl_apply_feedback.setStyleSheet(
                    f"color: {COLOR_DANGER}; font-weight: bold; font-size: 11px;"
                )
            return

        self._invalidate_caches()
        self._refresh_parent_combo()
        self._refresh_hierarchy_tree_view()
        if self.host_widget and hasattr(self.host_widget, "_refresh_dock_hierarchy_tree"):
            self.host_widget._refresh_dock_hierarchy_tree()

        pct = (match_count / len(raw_df)) * 100.0
        iris_log(
            "IRIS-Phenotyper",
            "Manual Gating",
            f"Applied studio gate '{label_name}' ({mx}/{my}) to "
            f"{match_count:,} cells -> '{target_col}'.",
        )

        if hasattr(self, "lbl_apply_feedback"):
            self.lbl_apply_feedback.setText(
                f"Gate applied: {match_count:,} cells ({pct:.1f}% of cohort) -> '{label_name}'"
            )
            self.lbl_apply_feedback.setStyleSheet(
                f"color: {CONFIDENCE_HIGH_COLOR}; font-weight: bold; font-size: 11px;"
            )
        self.lbl_status.setText(
            f"Gate '{label_name}' applied. Continue gating child subsets or adjust cutoffs."
        )
        self.lbl_status.setStyleSheet(
            f"color: {CONFIDENCE_HIGH_COLOR}; font-weight: bold; font-size: 11px;"
        )
        self._render_plot()

    def _get_active_sample(self) -> Optional[str]:
        if self.host_widget and hasattr(self.host_widget, "_get_active_sample"):
            return self.host_widget._get_active_sample()
        return None

    def _refresh_parent_combo(self):
        if not self.host_widget or not hasattr(self.host_widget, "hierarchy_root"):
            return
        curr_key = self.combo_parent_pop.currentData() or self.combo_parent_pop.currentText()
        self.combo_parent_pop.blockSignals(True)
        self.combo_parent_pop.clear()

        all_nodes = self.host_widget.hierarchy_root.get_all_nodes()
        for node in all_nodes:
            path_str = node.get_path_string()
            self.combo_parent_pop.addItem(path_str, path_str)

        idx = self.combo_parent_pop.findData(curr_key)
        if idx < 0:
            idx = self.combo_parent_pop.findText(str(curr_key))
        self.combo_parent_pop.setCurrentIndex(idx if idx >= 0 else 0)
        self.combo_parent_pop.blockSignals(False)

    def _refresh_hierarchy_tree_view(self):
        self.tree_hierarchy.clear()
        if not self.host_widget or not hasattr(self.host_widget, "hierarchy_root"):
            return

        def add_tree_item(parent_item, node: GatingHierarchyNode):
            item = (
                QTreeWidgetItem(parent_item)
                if parent_item
                else QTreeWidgetItem(self.tree_hierarchy)
            )
            swatch = COLOR_MUTED if node.parent is None else (node.color or "#00E5FF")
            item.setIcon(0, _make_swatch_icon(swatch))
            item.setText(0, node.name)
            item.setText(1, f"{node.cell_count:,}")
            item.setText(2, f"{node.parent_percentage:.1f}%")
            item.setText(3, f"{node.total_percentage:.1f}%")
            item.setText(4, ", ".join(node.markers) if node.markers else "All")
            item.setText(5, node.criteria_desc or ("All Cells" if node.parent is None else "-"))
            item.setData(0, Qt.UserRole, node.get_path_string())
            item.setData(0, Qt.UserRole + 1, node)
            item.setExpanded(True)
            for child in node.children:
                add_tree_item(item, child)

        add_tree_item(None, self.host_widget.hierarchy_root)

    def _on_tree_item_double_clicked(self, item: QTreeWidgetItem, col: int):
        node_key = item.data(0, Qt.UserRole)
        idx = self.combo_parent_pop.findData(node_key)
        if idx < 0:
            idx = self.combo_parent_pop.findText(str(node_key or item.text(0)))
        if idx >= 0:
            self.combo_parent_pop.setCurrentIndex(idx)
            self.tabs.setCurrentIndex(0)
            self._invalidate_caches()
            self._render_plot()

    def _gate_on_tree_selection(self):
        selected = self.tree_hierarchy.selectedItems()
        if not selected:
            QMessageBox.information(
                self, "Selection Required", "Please select a population from the hierarchy tree."
            )
            return
        self._on_tree_item_double_clicked(selected[0], 0)

    def _resolve_target_column_name(self, raw_df: pd.DataFrame) -> str:
        raw_target_col = self.combo_col.currentText().strip()
        if raw_target_col and raw_target_col.lower() not in _PROTECTED_GT_COLS:
            return raw_target_col
        if "Manual_Gate" in raw_df.columns:
            return "Manual_Gate"
        if "Verified_CellType" in raw_df.columns:
            return "Verified_CellType"
        return "Manual_Gate"

    def _capture_nodes_governance_before_removal(
        self, nodes_to_remove: list[GatingHierarchyNode]
    ) -> None:
        if not self.host_widget or not hasattr(self.host_widget, "hierarchy_root"):
            return
        raw_df = self._get_raw_data()
        if raw_df is None or raw_df.empty:
            return
        target_col = self._resolve_target_column_name(raw_df)
        root = self.host_widget.hierarchy_root
        known = getattr(root, "_governed_gate_names", None)
        if not isinstance(known, set):
            known = set()
            root._governed_gate_names = known
        for n in nodes_to_remove:
            if n.parent is None:
                continue
            if n.name:
                known.add(str(n.name))
            if n.scope_mask is not None and len(n.scope_mask) == len(raw_df):
                root.record_governed_scope(target_col, n.scope_mask)
            elif n.cell_mask is not None and len(n.cell_mask) == len(raw_df):
                root.record_governed_scope(target_col, n.cell_mask)

    def _sync_hierarchy_to_dataframe(self, *, show_message: bool = False) -> None:
        """Apply all non-root gating hierarchy nodes to the DataFrame and propagate downstream."""
        if not self.host_widget or not hasattr(self.host_widget, "hierarchy_root"):
            return
        raw_df = self._get_raw_data()
        if raw_df is None or raw_df.empty:
            return

        target_col = self._resolve_target_column_name(raw_df)
        if target_col not in raw_df.columns:
            raw_df[target_col] = "Unassigned"

        root = self.host_widget.hierarchy_root
        if hasattr(root, "recompute_masks"):
            root.recompute_masks(raw_df)

        nodes = root.get_all_nodes()
        non_root_nodes = [n for n in nodes if n.parent is not None]

        known_names = getattr(root, "_governed_gate_names", None)
        if not isinstance(known_names, set):
            known_names = set()
            root._governed_gate_names = known_names
        for n in non_root_nodes:
            if n.name:
                known_names.add(str(n.name))

        governed_map = getattr(root, "_governed_masks_by_col", {})
        gov = governed_map.get(target_col)
        if gov is not None and len(gov) == len(raw_df):
            governed_mask = np.asarray(gov, dtype=bool).copy()
        else:
            governed_mask = None

        for node in non_root_nodes:
            if node.scope_mask is not None and len(node.scope_mask) == len(raw_df):
                root.record_governed_scope(target_col, node.scope_mask)
                governed_mask = (
                    (governed_mask | node.scope_mask)
                    if governed_mask is not None
                    else node.scope_mask.copy()
                )
            else:
                full_mask = np.ones(len(raw_df), dtype=bool)
                root.record_governed_scope(target_col, full_mask)
                governed_mask = full_mask

        if governed_mask is None:
            governed_mask = np.ones(len(raw_df), dtype=bool)

        # Reset governed rows to "Unassigned" before re-applying active hierarchy nodes.
        if bool(np.all(governed_mask)):
            if raw_df[target_col].dtype.name == "category":
                if "Unassigned" not in raw_df[target_col].cat.categories:
                    raw_df[target_col] = raw_df[target_col].cat.add_categories(["Unassigned"])
                raw_df.loc[:, target_col] = "Unassigned"
            else:
                raw_df[target_col] = "Unassigned"
        else:
            self._assign_df_label(raw_df, governed_mask, target_col, "Unassigned")

        ctx = getattr(self.host_widget, "ctx", None)
        state = getattr(ctx, "state", None) if ctx is not None else None
        color_svc = getattr(ctx, "color_svc", None) if ctx is not None else None
        multi_svc = getattr(ctx, "multi_sample_svc", None) if ctx is not None else None

        node_color_by_name: dict[str, str] = {}
        for node in non_root_nodes:
            if node.cell_mask is not None and len(node.cell_mask) == len(raw_df):
                self._assign_df_label(raw_df, node.cell_mask, target_col, node.name)
                node_color_by_name[node.name] = node.color
                if (
                    state is not None
                    and hasattr(state, "celltype_colors")
                    and isinstance(state.celltype_colors, dict)
                ):
                    state.celltype_colors[node.name] = node.color
                    state.celltype_colors[node.name.lower()] = node.color
                if (
                    color_svc is not None
                    and hasattr(color_svc, "celltype_colors")
                    and isinstance(color_svc.celltype_colors, dict)
                ):
                    color_svc.celltype_colors[node.name] = node.color
                    color_svc.celltype_colors[node.name.lower()] = node.color

        if raw_df[target_col].dtype.name == "category":
            raw_df[target_col] = raw_df[target_col].cat.remove_unused_categories()

        present_labels = [
            str(v).strip()
            for v in pd.unique(raw_df[target_col].dropna())
            if str(v).strip() and str(v).strip() not in ("Unassigned", "nan", "None")
        ]
        present_set = set(present_labels)
        stale_names = {nm for nm in known_names if nm not in present_set}
        if stale_names:
            for color_dict in (
                getattr(state, "celltype_colors", None) if state is not None else None,
                getattr(color_svc, "celltype_colors", None) if color_svc is not None else None,
            ):
                if isinstance(color_dict, dict):
                    for nm in stale_names:
                        color_dict.pop(nm, None)
                        color_dict.pop(nm.lower(), None)

        if state is not None:
            col_vals = raw_df[target_col].to_numpy()
            for attr in ("master_df", "features_df", "current_mapped_df"):
                t_df = getattr(state, attr, None)
                if t_df is not None and t_df is not raw_df and len(t_df) == len(raw_df):
                    t_df[target_col] = col_vals
            if getattr(state, "resolved_dfs", None):
                scol_name = find_sample_column(raw_df)
                for sname, rdf in list(state.resolved_dfs.items()):
                    if rdf is raw_df:
                        continue
                    if scol_name is not None:
                        m_s = raw_df[scol_name].astype(str).str.strip() == str(sname).strip()
                        if m_s.any() and len(rdf) == int(m_s.sum()):
                            rdf[target_col] = raw_df.loc[m_s, target_col].to_numpy()
                    elif len(state.resolved_dfs) == 1 and len(rdf) == len(raw_df):
                        rdf[target_col] = col_vals

        if ctx is not None:
            for ref_widget in (
                getattr(ctx, "control_widget", None),
                getattr(ctx, "comparison_widget", None),
            ):
                cb = getattr(ref_widget, "combo_ref", None) if ref_widget is not None else None
                if cb is not None:
                    cb.blockSignals(True)
                    p_idx = cb.findText("(No Phenotype Column)")
                    if isinstance(p_idx, int) and p_idx >= 0 and hasattr(cb, "removeItem"):
                        cb.removeItem(p_idx)
                    if cb.findText(target_col) == -1:
                        cb.addItem(target_col)
                    if hasattr(cb, "setEnabled"):
                        cb.setEnabled(True)
                    cb.blockSignals(False)

        if multi_svc is not None:
            self.host_widget._updating_canvas = True
            try:
                multi_svc.update_phenotypes_on_canvas()
            except Exception:
                pass
            finally:
                self.host_widget._updating_canvas = False
        elif ctx is not None and getattr(ctx, "legend_widget", None) is not None:
            legend_w = ctx.legend_widget
            state_colors = (
                state.celltype_colors
                if state is not None and isinstance(getattr(state, "celltype_colors", None), dict)
                else {}
            )
            svc_colors = (
                color_svc.celltype_colors
                if color_svc is not None
                and isinstance(getattr(color_svc, "celltype_colors", None), dict)
                else {}
            )
            ordered_labels: list[str] = []
            seen_lbls: set[str] = set()
            for node in non_root_nodes:
                if node.name in present_set and node.name not in seen_lbls:
                    ordered_labels.append(node.name)
                    seen_lbls.add(node.name)
            for lbl in present_labels:
                if lbl not in seen_lbls:
                    ordered_labels.append(lbl)
                    seen_lbls.add(lbl)
            active_legend_colors = {
                lbl: (
                    node_color_by_name.get(lbl)
                    or state_colors.get(lbl)
                    or state_colors.get(lbl.lower())
                    or svc_colors.get(lbl)
                    or svc_colors.get(lbl.lower())
                    or "#00E5FF"
                )
                for lbl in ordered_labels
            }
            if hasattr(legend_w, "populate_celltypes"):
                legend_w.populate_celltypes(active_legend_colors)
            else:
                for lbl, col_hex in active_legend_colors.items():
                    legend_w.add_ref_ct_row(None, lbl, col_hex)

        markers_list = (
            getattr(state, "markers", None) if state is not None else None
        ) or getattr(self.host_widget, "available_markers", [])
        marker_widget = getattr(ctx, "marker_widget", None) if ctx is not None else None
        if marker_widget is not None:
            try:
                marker_widget.set_data(
                    df=raw_df,
                    markers=markers_list,
                    celltype_col=target_col,
                )
            except Exception:
                pass

        analyzer_panel = getattr(ctx, "analyzer_panel", None) if ctx is not None else None
        if analyzer_panel is not None:
            try:
                analyzer_panel.set_data(
                    df=raw_df,
                    markers=markers_list,
                    celltype_col=target_col,
                    ctx=ctx,
                )
            except Exception:
                pass

        self.phenotypesUpdated.emit()
        if hasattr(self.host_widget, "phenotypesUpdated"):
            self.host_widget.phenotypesUpdated.emit()

        if show_message:
            QMessageBox.information(
                self,
                "Hierarchy Synced",
                f"Successfully synced {len(nodes) - 1} hierarchical gates to column '{target_col}'.",
            )

    def _apply_entire_hierarchy(self):
        self._sync_hierarchy_to_dataframe(show_message=True)

    def _delete_selected_tree_gate(self):
        selected = self.tree_hierarchy.selectedItems()
        if not selected:
            return
        item = selected[0]
        path_or_name = item.data(0, Qt.UserRole)
        node_ref = item.data(0, Qt.UserRole + 1)
        if path_or_name == "Root (All Cells)" or (
            isinstance(node_ref, GatingHierarchyNode) and node_ref.parent is None
        ):
            QMessageBox.warning(self, "Cannot Delete", "The Root population cannot be deleted.")
            return
        if self.host_widget and hasattr(self.host_widget, "hierarchy_root"):
            node = (
                node_ref
                if isinstance(node_ref, GatingHierarchyNode) and node_ref.parent is not None
                else self.host_widget.hierarchy_root.find_node(str(path_or_name or item.text(0)))
            )
            if node and node.parent and node in node.parent.children:
                self._capture_nodes_governance_before_removal(node.get_all_nodes())
                node.parent.children.remove(node)
                node.parent = None
                self._invalidate_caches()
                self._refresh_parent_combo()
                self._refresh_hierarchy_tree_view()
                self._sync_history_table_from_tree()
                if hasattr(self.host_widget, "_refresh_dock_hierarchy_tree"):
                    self.host_widget._refresh_dock_hierarchy_tree()
                self._render_plot()
                self._sync_hierarchy_to_dataframe()

    def _export_hierarchy_csv(self):
        if not self.host_widget or not hasattr(self.host_widget, "hierarchy_root"):
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Gating Hierarchy", "gating_hierarchy.csv", "CSV (*.csv)"
        )
        if not path:
            return
        nodes = self.host_widget.hierarchy_root.get_all_nodes()
        rows = []
        for n in nodes:
            rows.append(
                {
                    "Population": n.name,
                    "Parent": n.parent.name if n.parent else "None",
                    "Path": n.get_path_string(),
                    "Cells": n.cell_count,
                    "Pct_Parent": f"{n.parent_percentage:.2f}%",
                    "Pct_Total": f"{n.total_percentage:.2f}%",
                    "Markers": ", ".join(n.markers),
                    "Criteria": n.criteria_desc,
                }
            )
        pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8")
        QMessageBox.information(self, "Export Complete", f"Exported hierarchy to {Path(path).name}")

    def _clear_applied_gates(self):
        self.table_history.setRowCount(0)
        if self.host_widget and hasattr(self.host_widget, "hierarchy_root"):
            self._capture_nodes_governance_before_removal(
                self.host_widget.hierarchy_root.get_all_nodes()
            )
            for child in list(self.host_widget.hierarchy_root.children):
                child.parent = None
            self.host_widget.hierarchy_root.children.clear()
            self._invalidate_caches()
            self._refresh_parent_combo()
            self.combo_parent_pop.setCurrentIndex(0)
            self._refresh_hierarchy_tree_view()
            if hasattr(self.host_widget, "_refresh_dock_hierarchy_tree"):
                self.host_widget._refresh_dock_hierarchy_tree()
            self._render_plot()
            self._sync_hierarchy_to_dataframe()
        self.lbl_status.setText("Gating hierarchy reset to Root.")

    def _export_gates_csv(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Applied Gates", "gated_populations.csv", "CSV (*.csv)"
        )
        if not path:
            return
        rows = []
        for r in range(self.table_history.rowCount()):
            rows.append(
                {
                    "Gate_Name": self.table_history.item(r, 0).text(),
                    "Cells": self.table_history.item(r, 1).text(),
                    "Percentage": self.table_history.item(r, 2).text(),
                    "Markers": self.table_history.item(r, 3).text(),
                }
            )
        if rows:
            pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8")
            QMessageBox.information(
                self, "Export Complete", f"Exported {len(rows)} gates to {Path(path).name}"
            )

    def _on_impact_sample_selected(self, sample_name: str) -> None:
        ctx = getattr(self.host_widget, "ctx", None) if self.host_widget else None
        if ctx and hasattr(ctx, "control_widget") and ctx.control_widget:
            combo = getattr(ctx.control_widget, "combo_sample", None)
            if combo is not None:
                idx = combo.findText(sample_name)
                if idx >= 0:
                    combo.setCurrentIndex(idx)

    # Multi-Sample Impact Window Integration
    def _open_impact_window(self):
        if self.impact_dialog is None:
            self.impact_dialog = SampleImpactDialog(parent=self)
            self.impact_dialog.sampleSelected.connect(self._on_impact_sample_selected)
        self._update_impact_window_live()
        self.impact_dialog.show()
        self.impact_dialog.raise_()
        self.impact_dialog.activateWindow()

    def _update_impact_window_live(self):
        if self.impact_dialog is None or not self.impact_dialog.isVisible():
            return
        raw_df = self._get_raw_data()
        if raw_df is None or raw_df.empty:
            return

        mx = self.combo_x.currentText()
        my = self.combo_y.currentText()
        mz = self.combo_z.currentText()
        col_x = resolve_marker_col(raw_df, mx)
        col_y = resolve_marker_col(raw_df, my)
        col_z = resolve_marker_col(raw_df, mz)
        if col_x is None:
            return

        scale_mode = self._current_scale_mode()
        cofactor = self._current_cofactor()
        vx = self._transform_col_with_ref_bounds(raw_df, col_x, scale_mode, cofactor)
        vy = (
            self._transform_col_with_ref_bounds(raw_df, col_y, scale_mode, cofactor)
            if col_y is not None
            else np.zeros_like(vx)
        )
        vz = (
            self._transform_col_with_ref_bounds(raw_df, col_z, scale_mode, cofactor)
            if col_z is not None
            else None
        )
        tx = self.spin_tx.value()
        ty = self.spin_ty.value()
        tz = self.spin_tz.value() if hasattr(self, "spin_tz") else 0.0
        target_pop = self.combo_target_pop.currentText()

        mask, _ = self._compute_gate_mask_and_criteria(
            vx, vy, vz, mx, my, mz, tx, ty, tz, target_pop
        )

        parent_node = self._resolve_parent_node()
        has_child_parent = (
            parent_node is not None
            and parent_node.parent is not None
            and parent_node.cell_mask is not None
            and len(parent_node.cell_mask) == len(raw_df)
        )
        if has_child_parent:
            p_mask = np.asarray(parent_node.cell_mask, dtype=bool)
            df_impact = raw_df.loc[p_mask]
            mask_impact = (mask & p_mask)[p_mask]
            parent_lbl = parent_node.get_path_string()
        else:
            df_impact = raw_df
            mask_impact = mask
            parent_lbl = None

        gate_lbl = self.txt_phenotype_name.text().strip() or target_pop
        sel_samples = self.host_widget._get_selected_samples() if self.host_widget else []
        act_sample = self.host_widget._get_active_sample() if self.host_widget else None

        self.impact_dialog.update_distribution(
            df=df_impact,
            positive_mask=mask_impact,
            gate_label=gate_lbl,
            mx=mx,
            my=my,
            selected_samples=sel_samples,
            active_sample=act_sample,
            parent_label=parent_lbl,
        )
