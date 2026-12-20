"""Human-in-the-Loop Active Learning Ensemble Phenotyping Studio Dialog.

Interactive 5-tab workbench orchestrating the 4-stage HITL phenotyping workflow:
- High Confidence Cell Selection (Stage 1 calibration, EB core alignment, prior matrix).
- Model Optimization (XGBoost, CatBoost, LightGBM, Random Forest + HPO / CV + Patch Gallery).
- Ensemble & Triage (diversity-weighted linear pooling + consolidated triage categories).
- HITL Review & Retrain (cluster batches, spatial gallery, quantitative profile, active learning).
- Convergence & Export (round convergence curves, AnnData/CSV/bundle exports).
"""
from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from qtpy.QtCore import QPoint, Qt, QTimer, Signal
from qtpy.QtGui import QColor, QKeySequence
from qtpy.QtWidgets import (
    QAbstractItemView,
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

try:
    from qtpy.QtWidgets import QShortcut
except ImportError:  # pragma: no cover
    from qtpy.QtGui import QShortcut
from sklearn.metrics import confusion_matrix

from iris_common.logging import iris_log
from iris_common.widgets.publication_studio import (
    THEME_PRESETS,
    PlotStyleConfig,
    PublicationPlotStudioDialog,
    create_safe_navigation_toolbar,
)
from iris_common.widgets.theme import (
    BUTTON_CTA,
    BUTTON_DANGER,
    BUTTON_PRIMARY,
    BUTTON_SECONDARY,
    BUTTON_STUDIO,
    COLOR_CARD_BG,
    COLOR_CARD_BORDER,
    COLOR_CTA,
    COLOR_DANGER,
    COLOR_INFO,
    COLOR_INPUT_BG,
    COLOR_MUTED,
    COLOR_PRIMARY,
    COLOR_STUDIO,
    COLOR_STUDIO_BORDER,
    COLOR_STUDIO_HOVER,
    COLOR_TEXT_HEADER,
    COLOR_WARNING,
    COLOR_WELL_BG,
    CONFIDENCE_HIGH_COLOR,
    DEFAULT_CELLTYPE_PALETTE,
    DIALOG_DARK_THEME,
    POPOUT_BUTTON_STYLE,
    SECTION_TITLE_STYLE,
    DataComboBox,
    configure_independent_window,
    configure_tab_widget,
    create_section_card,
    style_section_header,
)
from iris_phenotyper.hitl_ensemble import (
    ARCSINH_COFACTOR,
    CONFLICT_VIOLATION_THRESHOLD,
    COSINE_SIM_TOP_PERCENTILE,
    ENSEMBLE_AGREEMENT_THRESHOLD,
    GROUP_COL,
    MAX_EPISTEMIC_JSD,
    MIN_CELLS_PER_TYPE,
    MIN_PREDICTION_PROBABILITY,
    MIN_SIMILARITY_MARGIN,
    MIN_TOP2_PROB_MARGIN,
    MODEL_NAMES,
    OPTUNA_N_TRIALS,
    PAN_NEGATIVE_RATIO_THRESHOLD,
    RANDOM_SEARCH_N_ITER,
    SPILLOVER_QUANTILE,
    TRIAGE_CATEGORIES,
    ActiveLearningRoundResult,
    HITLEnsembleConfig,
    HITLMicroCluster,
    Stage1Result,
    Stage2Result,
    Stage3Result,
    apply_pan_negative_auto_unassign,
    apply_prior_calibrator,
    build_hitl_micro_clusters,
    build_initial_cohort_adata,
    build_prior_from_rules,
    classify_default_channel_roles,
    compute_al_graduation_support,
    detect_available_markers,
    encode_labels,
    ensure_derived_features,
    evaluate_against_manual_gating,
    export_condensed_hitl_table,
    fit_prior_calibrator,
    initialize_review_table,
    load_external_cohort_table,
    load_model_bundle,
    load_multiblock_cohort_tables,
    load_prior_marker_info,
    map_triage_reason_to_category,
    prepare_cohort_dataframe,
    prepare_features,
    run_active_learning_round,
    run_stage1_seed_selection,
    run_stage3_ensemble,
    save_cohort_adata,
    save_model_bundle,
    split_subtrain_calibration,
    train_stage2_models,
)
from iris_phenotyper.hitl_ensemble.schema_bridge import _infer_block_id_from_path
from iris_phenotyper.hitl_ensemble.stage1_seeds import _is_already_arcsinh
from iris_phenotyper.hitl_ensemble.stage2_models import resolve_stage2_cal_thresh_df
from iris_phenotyper.hitl_ensemble.stage4_active_learning import (
    apply_adjudication_log,
    export_adjudication_log,
    format_cell_top2_badge,
    is_nuclear_counterstain_marker,
    load_adjudication_log,
    select_cluster_focus_markers,
)
from iris_viewer.widgets.phenotyping.canvas_patch_grid import (
    CANVAS_GRID_MODES,
    GRID_MODE_ALL_CLUSTERS,
    GRID_MODE_MARKER_SPLIT,
    GRID_MODE_SELECTED_CLUSTER,
    CanvasPatchGridController,
)

try:
    from iris_viewer.widgets.phenotyping.canvas_patch_grid import CONTOUR_LINE_STYLES
except ImportError:  # pragma: no cover
    CONTOUR_LINE_STYLES = ("Solid", "Dashed", "Dotted", "Hidden")
from iris_viewer.widgets.phenotyping.diagnostics_dialog import PhenotyperDiagnosticDialog
from iris_viewer.widgets.phenotyping.ensemble_inspector_widgets import (
    PriorMarkerMatrixWidget,
    QuantitativeProfileWidget,
    _extract_cal_is_arcsinh,
    _extract_first_finite,
    draw_quantitative_profile_figure,
    extract_positive_cell_id,
)
from iris_viewer.widgets.phenotyping.patch_gallery_widget import (
    ChannelRolesDialog,
    DiskBackedFOVPatchProvider,
    PriorMarkerMatrixDialog,
    QuantitativeProfileDialog,
    _FlowLayout,
    _rescale_radius_spinbox,
    _resolve_radius_px,
    _solid_swatch_qss,
)

_MODE_LABEL_TO_KEY: Dict[str, str] = {
    "Optuna Bayesian HPO": "optuna",
    "Fast Calibrated Preset": "fast_preset",
    "Random Search": "random_search",
    "Grid Search": "grid_search",
    "Load Saved Model Bundle": "loaded",
}
_KEY_TO_MODE_LABEL: Dict[str, str] = {v: k for k, v in _MODE_LABEL_TO_KEY.items()}
_DEFAULT_MODEL_NAMES: Tuple[str, ...] = ("xgboost", "catboost")

_MODEL_DISPLAY_NAMES: Dict[str, str] = {
    "xgboost": "XGBoost",
    "catboost": "CatBoost",
    "lightgbm": "LightGBM",
    "random_forest": "Random Forest",
}
_DISPLAY_TO_MODEL_NAME: Dict[str, str] = {v: k for k, v in _MODEL_DISPLAY_NAMES.items()}

_ROLE_DISPLAY_TO_KEY: Dict[str, str] = {
    "Phenotyping": "phenotyping",
    "Exclude": "exclude",
    "Technical": "technical",
}
_ROLE_KEY_TO_DISPLAY: Dict[str, str] = {
    "phenotyping": "Phenotyping",
    "exclude": "Exclude",
    "functional_state": "Exclude",
    "technical": "Technical",
}

_TOP2_PARSE_RE = re.compile(r"^(.+?)\s*\(\s*[\d.]+%\s*\)\s*,\s*(.+?)\s*\(\s*[\d.]+%\s*\)$")

_CONF_COLORS: Dict[str, str] = {
    "HIGH": CONFIDENCE_HIGH_COLOR,
    "LOW": COLOR_DANGER,
    "HUMAN_VERIFIED": COLOR_INFO,
    "VERIFIED_UNASSIGNED": COLOR_MUTED,
}

_CATEGORY_COLORS: Dict[str, str] = {
    "High-Confidence Consensus": CONFIDENCE_HIGH_COLOR,
    "Ensemble Disagreement": COLOR_DANGER,
    "Borderline / Subtype Tie": COLOR_WARNING,
    "Co-Expression Conflict": "#BA68C8",
    "Pan-Negative Unstained": "#78909C",
    "Human Verified": COLOR_INFO,
    "Verified Unassigned": COLOR_MUTED,
}

_STEP_TITLES: Tuple[str, ...] = (
    "1. Select Cells",
    "2. Train Models",
    "3. Consensus",
    "4. Review",
    "5. Export",
)

_STEPPER_ACTIVE_QSS = (
    f"QPushButton {{ background-color: {COLOR_STUDIO}; color: #FFFFFF; font-weight: bold; "
    f"border: 1px solid {COLOR_STUDIO_BORDER}; border-bottom: 2px solid {COLOR_INFO}; "
    "border-radius: 4px; padding: 5px 8px; font-size: 11px; } "
    f"QPushButton:hover {{ background-color: {COLOR_STUDIO_HOVER}; }}"
)
_STEPPER_COMPLETED_QSS = (
    f"QPushButton {{ background-color: {COLOR_CTA}; color: #FFFFFF; font-weight: bold; "
    f"border: 1px solid {CONFIDENCE_HIGH_COLOR}; border-radius: 4px; padding: 5px 8px; "
    "font-size: 11px; } "
    "QPushButton:hover { background-color: #357A5B; color: #FFFFFF; }"
)
_STEPPER_PENDING_QSS = (
    f"QPushButton {{ background-color: {COLOR_CARD_BG}; color: {COLOR_MUTED}; font-weight: bold; "
    f"border: 1px solid {COLOR_CARD_BORDER}; border-radius: 4px; padding: 5px 8px; "
    "font-size: 11px; } "
    f"QPushButton:hover {{ background-color: {COLOR_INPUT_BG}; color: {COLOR_TEXT_HEADER}; }}"
)
_COMPACT_TOGGLE_QSS = (
    f"QPushButton {{ background-color: {COLOR_INPUT_BG}; color: {COLOR_TEXT_HEADER}; "
    f"font-weight: bold; border: 1px solid {COLOR_CARD_BORDER}; border-radius: 4px; "
    "padding: 4px 10px; font-size: 11px; } "
    "QPushButton:hover { background-color: #343A48; } "
    f"QPushButton:checked {{ background-color: {COLOR_STUDIO}; color: #FFFFFF; "
    f"border: 1px solid {COLOR_INFO}; }}"
)
_PAINT_TOGGLE_QSS = (
    f"QPushButton {{ background-color: {COLOR_INPUT_BG}; color: {COLOR_TEXT_HEADER}; "
    f"font-weight: bold; border: 1px solid {COLOR_CARD_BORDER}; border-radius: 4px; "
    "padding: 4px 10px; font-size: 11px; } "
    "QPushButton:hover { background-color: #343A48; } "
    f"QPushButton:checked {{ background-color: {COLOR_CTA}; color: #FFFFFF; "
    f"border: 1px solid {CONFIDENCE_HIGH_COLOR}; }}"
)
_ACTIVE_CANVAS_MODES: Tuple[str, ...] = tuple(
    m for m in CANVAS_GRID_MODES if m != GRID_MODE_ALL_CLUSTERS
) or (GRID_MODE_SELECTED_CLUSTER, GRID_MODE_MARKER_SPLIT)


def _truncate_button_label(text: str, max_len: int = 18) -> str:
    """Truncate long button text cleanly without trailing ellipsis characters."""
    clean = str(text or "").strip()
    if len(clean) <= max_len:
        return clean
    return clean[:max_len].rstrip()


_GUIDE_BANNER_QSS = (
    f"color: {COLOR_TEXT_HEADER}; background-color: {COLOR_WELL_BG}; "
    f"border: 1px solid {COLOR_CARD_BORDER}; border-radius: 4px; padding: 5px 8px; font-size: 11px;"
)
_SAMPLE_COL_CANDIDATES: Tuple[str, ...] = (
    GROUP_COL,
    "file",
    "sample_id",
    "Image",
    "image",
    "Sample",
    "sample",
)
_CLUSTER_GRANULARITY_RESOLUTIONS: Dict[str, float] = {
    "Coarse (0.6)": 0.6,
    "Balanced (1.0)": 1.0,
    "Fine (1.6)": 1.6,
}
_BLENDING_OPTIONS: Tuple[str, ...] = (
    "additive",
    "translucent",
    "translucent_no_depth",
    "minimum",
    "opaque",
)
_INTERP_OPTIONS: Tuple[str, ...] = ("nearest", "linear", "cubic")
_CV_GROUP_NONE_LABEL: str = "None (per-file)"
_CV_GROUP_AUTO_CANDIDATES: Tuple[str, ...] = (
    "study_id",
    "patient_id",
    "donor_id",
    "subject_id",
    "core_id",
)


class _QueueModeComboBox(QComboBox):
    """QComboBox preserving programmatic 'Micro-Cluster Batches' compatibility."""

    def setCurrentText(self, text: str) -> None:
        """Select a queue mode label, mapping legacy cluster labels transparently.

        Args:
            text: Target queue mode display text.
        """
        mapped = "Expression Clusters" if str(text) == "Micro-Cluster Batches" else str(text)
        super().setCurrentText(mapped)


def _make_step_guide_banner(text: str) -> QLabel:
    """Create a concise 1-line plain-English guide banner for a studio step."""
    lbl = QLabel(text)
    lbl.setWordWrap(True)
    lbl.setStyleSheet(_GUIDE_BANNER_QSS)
    return lbl


def _normalize_role_key(role: Any) -> str:
    """Normalize role string to ``phenotyping``, ``exclude``, or ``technical``."""
    low = str(role or "").strip().lower()
    if low in ("exclude", "functional_state", "functional / exclude", "functional"):
        return "exclude"
    if low in ("technical", "technical / ignore", "ignore"):
        return "technical"
    return "phenotyping"


def _make_collapsible_form_section(
    title: str,
) -> Tuple[QPushButton, QWidget, QFormLayout]:
    """Create a collapsed-by-default toggle button paired with a form container."""
    toggle_btn = QPushButton(f"{title} \u25b8")
    toggle_btn.setCheckable(True)
    toggle_btn.setChecked(False)
    toggle_btn.setStyleSheet(
        f"QPushButton {{ background-color: {COLOR_CARD_BG}; color: {COLOR_TEXT_HEADER}; "
        f"font-weight: bold; border: 1px solid {COLOR_CARD_BORDER}; border-radius: 4px; "
        "padding: 4px 8px; text-align: left; } "
        f"QPushButton:hover {{ background-color: {COLOR_INPUT_BG}; color: #FFFFFF; }}"
    )
    container = QWidget()
    container.setVisible(False)
    form_lyt = QFormLayout(container)
    form_lyt.setContentsMargins(6, 4, 2, 2)
    form_lyt.setSpacing(5)

    def _on_toggled(checked: bool) -> None:
        container.setVisible(bool(checked))
        arrow = "\u25be" if checked else "\u25b8"
        toggle_btn.setText(f"{title} {arrow}")

    toggle_btn.toggled.connect(_on_toggled)
    return toggle_btn, container, form_lyt


def _populate_table_from_df(
    table: QTableWidget,
    df: Optional[pd.DataFrame],
    *,
    max_rows: int = 500,
) -> None:
    """Render *df* cleanly into a read-only ``QTableWidget``."""
    table.blockSignals(True)
    try:
        if df is None or df.empty:
            table.setRowCount(0)
            table.setColumnCount(0)
            return
        sub = df.head(max_rows)
        cols = [str(c) for c in sub.columns]
        table.setRowCount(len(sub))
        table.setColumnCount(len(cols))
        table.setHorizontalHeaderLabels(cols)
        for r_idx, row_vals in enumerate(sub.itertuples(index=False, name=None)):
            for c_idx, val in enumerate(row_vals):
                if val is None or (isinstance(val, float) and np.isnan(val)):
                    txt = ""
                elif isinstance(val, (float, np.floating)):
                    txt = f"{float(val):.4g}"
                else:
                    txt = str(val)
                item = QTableWidgetItem(txt)
                item.setFlags(Qt.ItemIsSelectable | Qt.ItemIsEnabled)
                table.setItem(r_idx, c_idx, item)
        hdr = table.horizontalHeader()
        hdr.setSectionResizeMode(
            QHeaderView.Stretch if len(cols) <= 6 else QHeaderView.ResizeToContents
        )
    finally:
        table.blockSignals(False)


def _draw_empty_fig(fig: Figure, canvas: FigureCanvas, msg: str) -> None:
    """Render a clean dark-themed empty-state message onto *fig*."""
    fig.clear()
    ax = fig.add_subplot(111)
    ax.set_facecolor(COLOR_WELL_BG)
    ax.text(0.5, 0.5, msg, color=COLOR_MUTED, ha="center", va="center", fontsize=11, wrap=True)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(COLOR_CARD_BORDER)
    canvas.draw_idle()


class HITLEnsembleStudioDialog(QDialog):
    """5-tab interactive studio dialog for 4-stage HITL ensemble cell phenotyping."""

    predictionsApplied = Signal(dict)
    stage2Progress = Signal(str, str, float)
    stage4Progress = Signal(str, str, float)
    reviewStateChanged = Signal(dict)

    def __init__(
        self,
        df: Optional[pd.DataFrame] = None,
        *,
        ctx: Any = None,
        host_panel: Optional[Any] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        """Initialize the HITL Active Learning Ensemble Phenotyping Studio dialog.

        Args:
            df: Optional single-cell feature DataFrame to load immediately.
            ctx: Optional IRIS viewer context providing live state and canvas access.
            host_panel: Optional ``PhenotyperPanelWidget`` coordinating panel sync.
            parent: Optional parent Qt widget.
        """
        super().__init__(parent)
        self.setWindowTitle(
            "Human-in-the-Loop Active Learning Ensemble Phenotyping Studio"
        )
        self.resize(1320, 840)
        self.setMinimumSize(620, 560)
        configure_independent_window(self)
        self.setStyleSheet(DIALOG_DARK_THEME)

        self._ctx: Any = ctx
        self._host_panel: Optional[Any] = host_panel
        self.raw_df: Optional[pd.DataFrame] = None
        self._raw_cohort_df: Optional[pd.DataFrame] = None
        self.adata: Optional[Any] = None
        self.prior_df: Optional[pd.DataFrame] = None
        self.channel_roles: Dict[str, str] = {}
        self._available_markers: List[str] = []

        self.stage1_res: Optional[Stage1Result] = None
        self.stage2_res: Optional[Stage2Result] = None
        self.stage3_res: Optional[Stage3Result] = None
        self.last_al_res: Optional[ActiveLearningRoundResult] = None
        self.df_working: Optional[pd.DataFrame] = None
        self.convergence_df: pd.DataFrame = pd.DataFrame()
        self.review_round: int = 0

        self._patch_provider = DiskBackedFOVPatchProvider(host_panel=host_panel)
        self.canvas_grid_ctrl = CanvasPatchGridController(
            ctx=ctx,
            provider=self._patch_provider,
            parent=self,
        )
        self.canvas_grid_ctrl.tileSelected.connect(self._on_canvas_tile_selected)
        self.canvas_grid_ctrl.gridStateChanged.connect(self._on_canvas_grid_state_changed)
        self.canvas_grid_ctrl.on_multi_tiles_selected = self._on_canvas_multi_tiles_selected
        self.canvas_grid_ctrl.on_channel_params_changed = self._on_canvas_channel_params_changed
        self.canvas_grid_ctrl.on_canvas_review_action = self._on_canvas_review_action

        self._target_contour_hex: str = "#00E5FF"
        self._neighbor_contour_hex: str = "#CFD8DC"
        self._nuclear_contour_style: str = "Solid"
        self._cyto_contour_style: str = "Dashed"
        self._grid_rows: int = 4
        self._grid_cols: int = 4
        if hasattr(self.canvas_grid_ctrl, "set_grid_dimensions"):
            self.canvas_grid_ctrl.set_grid_dimensions(self._grid_rows, self._grid_cols)
        self._active_canvas_source: str = "stage4"
        self._handling_canvas_tile_select: bool = False
        self._predictions_applied_once: bool = False
        self._normal_size: Tuple[int, int] = (1320, 840)
        self._normal_pos: Optional[QPoint] = None

        self._displayed_queue_indices: List[int] = []
        self._all_filtered_queue_indices: List[int] = []
        self._all_clusters: List[HITLMicroCluster] = []
        self._displayed_clusters: List[HITLMicroCluster] = []
        self._cluster_cache: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
        self._cluster_pos_by_id: Dict[str, np.ndarray] = {}
        self._working_cache_df_id: Optional[int] = None
        self._working_cache_len: int = -1
        self._conf_code_arr: Optional[np.ndarray] = None
        self._rev_code_arr: Optional[np.ndarray] = None
        self._cid_to_pos: Optional[Dict[Any, int]] = None
        self._eb_cid_to_pos: Optional[Tuple[int, Dict[Any, int]]] = None
        self._adjudication_version: int = 0
        self._graduation_cache: Optional[Tuple[Tuple[Any, ...], Dict[str, Any]]] = None
        self._syncing_sim_margin: bool = False
        self._queue_page_idx: int = 0
        self._queue_page_size_clusters: int = 50
        self._queue_page_size_cells: int = 200
        self._stage2_gallery_pool_df: pd.DataFrame = pd.DataFrame()
        self._stage2_batch_idx: int = 0
        self._stage2_cell_idx: int = 0
        self._stage2_batch_size: int = self._grid_rows * self._grid_cols
        self._cluster_member_page_idx: int = 0
        self._cluster_member_cell_idx: int = 0
        self._cluster_member_page_size: int = self._grid_rows * self._grid_cols
        self._last_inspected_cluster_id: Optional[str] = None
        self._painted_df_indices_in_grid: set[Any] = set()
        self._painted_cluster_id: Optional[str] = None
        self._syncing_grid_dims: bool = False
        self._syncing_contour_widths: bool = False
        self._syncing_contour_styles: bool = False
        self._syncing_channel_tuning: bool = False
        self._syncing_hud_mirrors: bool = False
        self._connected_hud_ids: set[int] = set()
        self._channel_tuning_bars: List[Dict[str, Any]] = []
        self._shortcuts: List[QShortcut] = []
        self._role_combos: Dict[str, QComboBox] = {}
        self._syncing_prior_dialog: bool = False
        self._verified_total_count: int = 0
        self._closing: bool = False
        self._active_studio_workers: List[Tuple[Any, Callable[..., Any]]] = []
        self._user_selected_cv_group: bool = False
        self._user_toggled_input_transformed: bool = False
        self._stage2_start_time: float = 0.0
        self._stage2_timer = QTimer(self)
        self._stage2_timer.setInterval(500)
        self._stage2_timer.timeout.connect(self._on_stage2_timer_tick)

        self.studio_dialog: Optional[PublicationPlotStudioDialog] = None
        self.diag_dialog: Optional[PhenotyperDiagnosticDialog] = None
        self.channel_roles_dialog: Optional[ChannelRolesDialog] = None
        self.prior_matrix_dialog: Optional[PriorMarkerMatrixDialog] = None
        self.quant_profile_dialog: Optional[QuantitativeProfileDialog] = None
        self._scale_factor: float = 1.0
        self._scale_calibrated: bool = False

        self.stage2Progress.connect(self._on_stage2_progress_update)
        self.stage4Progress.connect(self._on_stage4_progress_update)

        self._build_ui()
        for btn in self.findChildren(QPushButton):
            btn.setAutoDefault(False)
            btn.setDefault(False)
        self._sync_scale_calibration_from_context()
        self._bind_review_shortcuts()
        self.show_stage_tab(0)
        self.refresh_from_iris(df)

    def _sync_scale_calibration_from_context(self) -> None:
        if self._host_panel is not None and hasattr(self._host_panel, "_scale_calibrated"):
            self.set_scale_calibration(
                getattr(self._host_panel, "_scale_factor", 1.0),
                bool(getattr(self._host_panel, "_scale_calibrated", False)),
            )
            return
        state = getattr(self._ctx, "state", None) if self._ctx is not None else None
        if state is not None and hasattr(state, "scale_calibrated"):
            self.set_scale_calibration(
                getattr(state, "scale_factor", 1.0),
                bool(getattr(state, "scale_calibrated", False)),
            )

    @property
    def ctx(self) -> Any:
        """IRIS viewer context attached to this studio."""
        return self._ctx

    @ctx.setter
    def ctx(self, value: Any) -> None:
        self._ctx = value
        ctrl = getattr(self, "canvas_grid_ctrl", None)
        if ctrl is not None:
            ctrl.set_ctx(value)
        if hasattr(self, "spin_patch_radius"):
            self._sync_scale_calibration_from_context()

    @property
    def host_panel(self) -> Optional[Any]:
        """Host ``PhenotyperPanelWidget`` instance, if embedded inside IRIS Viewer."""
        return self._host_panel

    @host_panel.setter
    def host_panel(self, value: Optional[Any]) -> None:
        prev = getattr(self, "_host_panel", None)
        self._host_panel = value
        prov = getattr(self, "_patch_provider", None)
        if prov is not None and value is not prev:
            prov.set_host_panel(value)
        if hasattr(self, "spin_patch_radius"):
            self._sync_scale_calibration_from_context()

    # UI setup

    def _make_canvas_block(
        self,
        parent_layout: QVBoxLayout,
        figsize: Tuple[float, float] = (7.2, 4.6),
    ) -> Tuple[Figure, FigureCanvas]:
        fig = Figure(figsize=figsize, dpi=100)
        fig.patch.set_facecolor(COLOR_WELL_BG)
        canvas = FigureCanvas(fig)
        canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        toolbar = create_safe_navigation_toolbar(canvas, self)
        if toolbar is not None:
            toolbar.setStyleSheet(
                f"QToolBar {{ background-color: {COLOR_CARD_BG}; border: 1px solid {COLOR_CARD_BORDER}; "
                "spacing: 4px; padding: 2px; } "
                "QToolButton { background-color: transparent; border: none; padding: 3px; } "
                f"QToolButton:hover {{ background-color: {COLOR_PRIMARY}; border: 1px solid {COLOR_STUDIO_BORDER}; }}"
            )
            parent_layout.addWidget(toolbar)
        parent_layout.addWidget(canvas, 1)
        return fig, canvas

    def _create_channel_tuning_bar(self) -> Tuple[QPushButton, QWidget, Dict[str, Any]]:
        """Create a checkable Channel Tuning toggle paired with a synced parameter bar."""
        toggle_btn = QPushButton("Channel Tuning \u25b8")
        toggle_btn.setCheckable(True)
        toggle_btn.setChecked(False)
        toggle_btn.setStyleSheet(_COMPACT_TOGGLE_QSS)

        container = QWidget()
        container.setVisible(False)
        flow = _FlowLayout(container, margin=0, h_spacing=5, v_spacing=3)

        flow.addWidget(QLabel("Channel:"))
        combo_channel = QComboBox()
        combo_channel.setMinimumWidth(85)
        combo_channel.setMinimumHeight(26)
        flow.addWidget(combo_channel)

        flow.addWidget(QLabel("Min:"))
        spin_lo = QDoubleSpinBox()
        spin_lo.setRange(-1e9, 1e9)
        spin_lo.setDecimals(2)
        spin_lo.setSingleStep(1.0)
        spin_lo.setMinimumWidth(68)
        spin_lo.setMinimumHeight(26)
        flow.addWidget(spin_lo)

        flow.addWidget(QLabel("Max:"))
        spin_hi = QDoubleSpinBox()
        spin_hi.setRange(-1e9, 1e9)
        spin_hi.setDecimals(2)
        spin_hi.setSingleStep(1.0)
        spin_hi.setMinimumWidth(68)
        spin_hi.setMinimumHeight(26)
        flow.addWidget(spin_hi)

        flow.addWidget(QLabel("Opacity:"))
        spin_opacity = QDoubleSpinBox()
        spin_opacity.setRange(0.0, 1.0)
        spin_opacity.setDecimals(2)
        spin_opacity.setSingleStep(0.05)
        spin_opacity.setValue(1.0)
        spin_opacity.setMinimumHeight(26)
        flow.addWidget(spin_opacity)

        flow.addWidget(QLabel("Gamma:"))
        spin_gamma = QDoubleSpinBox()
        spin_gamma.setRange(0.1, 5.0)
        spin_gamma.setDecimals(2)
        spin_gamma.setSingleStep(0.1)
        spin_gamma.setValue(1.0)
        spin_gamma.setMinimumHeight(26)
        flow.addWidget(spin_gamma)

        flow.addWidget(QLabel("Blending:"))
        combo_blending = QComboBox()
        combo_blending.addItems(list(_BLENDING_OPTIONS))
        combo_blending.setMinimumHeight(26)
        flow.addWidget(combo_blending)

        flow.addWidget(QLabel("Interp:"))
        combo_interp = QComboBox()
        combo_interp.addItems(list(_INTERP_OPTIONS))
        combo_interp.setMinimumHeight(26)
        flow.addWidget(combo_interp)

        btn_reset = QPushButton("Reset")
        btn_reset.setStyleSheet(BUTTON_SECONDARY)
        btn_reset.setMinimumHeight(26)
        flow.addWidget(btn_reset)

        bar: Dict[str, Any] = {
            "toggle": toggle_btn,
            "container": container,
            "channel": combo_channel,
            "clim_lo": spin_lo,
            "clim_hi": spin_hi,
            "opacity": spin_opacity,
            "gamma": spin_gamma,
            "blending": combo_blending,
            "interp": combo_interp,
            "reset": btn_reset,
        }
        self._channel_tuning_bars.append(bar)

        def _on_toggled(checked: bool) -> None:
            container.setVisible(bool(checked))
            arrow = "\u25be" if checked else "\u25b8"
            toggle_btn.setText(f"Channel Tuning {arrow}")
            if checked:
                self._refresh_channel_tuning_options()

        toggle_btn.toggled.connect(_on_toggled)
        combo_channel.currentTextChanged.connect(
            lambda m: self._on_tuning_channel_selected(bar, m)
        )
        spin_lo.valueChanged.connect(lambda _v: self._on_tuning_clim_changed(bar))
        spin_hi.valueChanged.connect(lambda _v: self._on_tuning_clim_changed(bar))
        spin_opacity.valueChanged.connect(lambda v: self._on_tuning_opacity_changed(bar, v))
        spin_gamma.valueChanged.connect(lambda v: self._on_tuning_gamma_changed(bar, v))
        combo_blending.currentTextChanged.connect(
            lambda txt: self._on_tuning_blending_changed(bar, txt)
        )
        combo_interp.currentTextChanged.connect(
            lambda txt: self._on_tuning_interp_changed(bar, txt)
        )
        btn_reset.clicked.connect(lambda: self._on_tuning_reset_clicked(bar))
        return toggle_btn, container, bar

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(6)

        # Slim Top Header Bar
        hdr_widget = QWidget()
        hdr_outer = QVBoxLayout(hdr_widget)
        hdr_outer.setContentsMargins(0, 0, 0, 0)
        hdr_outer.setSpacing(4)

        top_row = QHBoxLayout()
        top_row.setSpacing(6)

        self.lbl_studio_title = QLabel("HITL Ensemble Studio")
        self.lbl_studio_title.setStyleSheet(SECTION_TITLE_STYLE)
        top_row.addWidget(self.lbl_studio_title)

        self.lbl_header_status = QLabel("0 cells | 0 types | Rd 0 | Ready")
        self.lbl_header_status.setStyleSheet(
            f"color: {COLOR_TEXT_HEADER}; font-size: 11px; font-weight: bold; "
            "background-color: transparent;"
        )
        self.lbl_header_status.setWordWrap(True)
        top_row.addWidget(self.lbl_header_status, 1)
        hdr_outer.addLayout(top_row)

        btn_bar = QWidget()
        btn_flow = _FlowLayout(btn_bar, margin=0, h_spacing=5, v_spacing=4)

        self.btn_sync_iris = QPushButton("Sync IRIS")
        self.btn_sync_iris.setStyleSheet(BUTTON_SECONDARY)
        self.btn_sync_iris.setMinimumHeight(26)
        self.btn_sync_iris.clicked.connect(lambda: self.refresh_from_iris(None))
        btn_flow.addWidget(self.btn_sync_iris)

        self.btn_load_cohort = QPushButton("Load")
        self.btn_load_cohort.setStyleSheet(BUTTON_SECONDARY)
        self.btn_load_cohort.setMinimumHeight(26)
        self.btn_load_cohort.clicked.connect(self._on_browse_cohort_clicked)
        btn_flow.addWidget(self.btn_load_cohort)

        self.btn_compact_view = QPushButton("Compact View")
        self.btn_compact_view.setCheckable(True)
        self.btn_compact_view.setChecked(False)
        self.btn_compact_view.setStyleSheet(_COMPACT_TOGGLE_QSS)
        self.btn_compact_view.setMinimumHeight(26)
        self.btn_compact_view.setToolTip(
            "Toggle compact 680x780 side-by-side layout beside the IRIS canvas"
        )
        self.btn_compact_view.toggled.connect(self._on_compact_view_toggled)
        btn_flow.addWidget(self.btn_compact_view)

        self.btn_header_apply = QPushButton("Apply to IRIS")
        self.btn_header_apply.setStyleSheet(BUTTON_CTA)
        self.btn_header_apply.setMinimumHeight(26)
        self.btn_header_apply.clicked.connect(lambda: self.apply_predictions_to_iris())
        btn_flow.addWidget(self.btn_header_apply)

        self.btn_open_diagnostics = QPushButton("Diagnostics")
        self.btn_open_diagnostics.setStyleSheet(BUTTON_SECONDARY)
        self.btn_open_diagnostics.setMinimumHeight(26)
        self.btn_open_diagnostics.clicked.connect(self._on_open_diagnostics_clicked)
        btn_flow.addWidget(self.btn_open_diagnostics)

        self.btn_figure_studio = QPushButton("Figure Studio")
        self.btn_figure_studio.setStyleSheet(BUTTON_STUDIO)
        self.btn_figure_studio.setMinimumHeight(26)
        self.btn_figure_studio.clicked.connect(self.open_publication_studio)
        btn_flow.addWidget(self.btn_figure_studio)

        hdr_outer.addWidget(btn_bar)
        root.addWidget(hdr_widget)

        # Procedural 5-Step Guided Stepper Strip
        stepper_row = QHBoxLayout()
        stepper_row.setSpacing(5)
        self.step_buttons: List[QPushButton] = []
        for idx, step_title in enumerate(_STEP_TITLES):
            step_btn = QPushButton(step_title)
            step_btn.setCheckable(True)
            step_btn.setCursor(Qt.PointingHandCursor)
            step_btn.setMinimumHeight(28)
            step_btn.setStyleSheet(_STEPPER_PENDING_QSS)
            step_btn.clicked.connect(lambda _checked=False, s_idx=idx: self.show_stage_tab(s_idx))
            stepper_row.addWidget(step_btn, 1)
            self.step_buttons.append(step_btn)
        root.addLayout(stepper_row)

        # Main 5-Stage Tabs (native tab bar hidden; driven by step_buttons)
        self.tabs = QTabWidget()
        configure_tab_widget(self.tabs)
        self.tabs.addTab(
            self._build_tab1_prior_seeds(), "1. High Confidence Cell Selection"
        )
        self.tabs.addTab(self._build_tab2_models(), "2. Model Optimization")
        self.tabs.addTab(self._build_tab3_ensemble(), "3. Ensemble & Triage")
        self.tabs.addTab(self._build_tab4_review(), "4. HITL Review & Retrain")
        self.tabs.addTab(self._build_tab5_convergence(), "5. Convergence & Export")
        if self.tabs.tabBar() is not None:
            self.tabs.tabBar().setVisible(False)
        self.tabs.currentChanged.connect(self._sync_stepper_buttons)
        root.addWidget(self.tabs, 1)
        for btn in self.findChildren(QPushButton):
            btn.setAutoDefault(False)
            btn.setDefault(False)

    def _build_tab1_prior_seeds(self) -> QWidget:
        tab = QWidget()
        tab_outer = QVBoxLayout(tab)
        tab_outer.setContentsMargins(6, 6, 6, 6)
        tab_outer.setSpacing(6)

        tab_outer.addWidget(
            _make_step_guide_banner(
                "Step 1: Verify marker roles and define expected positive (1) or "
                "excluded (0) markers per cell type, then click Select Cells."
            )
        )

        splitter = QSplitter(Qt.Horizontal)

        # Left Pane: Channel Roles + Prior Matrix + Collapsed Advanced + Actions
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setFrameShape(QFrame.NoFrame)
        left_content = QWidget()
        left_lyt = QVBoxLayout(left_content)
        left_lyt.setContentsMargins(2, 2, 4, 2)
        left_lyt.setSpacing(8)

        # Channel Roles Card
        card_roles, r_lyt = create_section_card(margins=(8, 6, 8, 8), spacing=5)
        roles_hdr = QHBoxLayout()
        roles_hdr.setSpacing(6)
        lbl_roles_title = QLabel("Channel Roles")
        style_section_header(lbl_roles_title, subtitle=False)
        roles_hdr.addWidget(lbl_roles_title, 1)
        self.btn_popout_roles = QPushButton("\u2922 Expand")
        self.btn_popout_roles.setStyleSheet(POPOUT_BUTTON_STYLE)
        self.btn_popout_roles.setMinimumHeight(24)
        self.btn_popout_roles.setToolTip(
            "Open Channel Roles Manager in a pop-up window"
        )
        self.btn_popout_roles.clicked.connect(self._on_open_channel_roles_dialog)
        roles_hdr.addWidget(self.btn_popout_roles)
        r_lyt.addLayout(roles_hdr)

        self.table_channel_roles = QTableWidget(0, 2)
        self.table_channel_roles.setHorizontalHeaderLabels(["Marker", "Role"])
        self.table_channel_roles.verticalHeader().setVisible(False)
        self.table_channel_roles.verticalHeader().setDefaultSectionSize(25)
        self.table_channel_roles.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table_channel_roles.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.table_channel_roles.setMinimumHeight(115)
        self.table_channel_roles.setMaximumHeight(175)
        r_lyt.addWidget(self.table_channel_roles)
        left_lyt.addWidget(card_roles)

        # Prior Matrix Card
        card_prior, pr_lyt = create_section_card(
            "Prior Marker Knowledge Matrix",
            margins=(8, 6, 8, 8),
            spacing=5,
        )
        self.prior_widget = PriorMarkerMatrixWidget()
        self.prior_matrix_widget = self.prior_widget
        self.prior_widget.setMinimumHeight(230)
        self.prior_widget.seedFromGatingRequested.connect(self.seed_prior_from_gating)
        self.prior_widget.priorChanged.connect(self._on_prior_changed)
        self.prior_widget.popoutRequested.connect(self._on_open_prior_matrix_dialog)
        pr_lyt.addWidget(self.prior_widget)
        left_lyt.addWidget(card_prior, 1)

        # Collapsed Advanced Drawer housing all 7 Step 1 hyperparameters
        card_adv, adv_card_lyt = create_section_card(margins=(8, 5, 8, 6), spacing=4)
        self.btn_adv_cal_toggle, self.adv_cal_container, adv_cal_form = (
            _make_collapsible_form_section("Advanced")
        )
        self.spin_cofactor = QDoubleSpinBox()
        self.spin_cofactor.setRange(0.01, 1000.0)
        self.spin_cofactor.setDecimals(2)
        self.spin_cofactor.setSingleStep(0.5)
        self.spin_cofactor.setValue(ARCSINH_COFACTOR)
        adv_cal_form.addRow("Arcsinh Cofactor:", self.spin_cofactor)

        self.spin_top_pct = QSpinBox()
        self.spin_top_pct.setRange(1, 100)
        self.spin_top_pct.setValue(COSINE_SIM_TOP_PERCENTILE)
        self.spin_top_pct.setSuffix(" %")
        adv_cal_form.addRow("Top Percentile:", self.spin_top_pct)

        self.spin_min_margin = QDoubleSpinBox()
        self.spin_min_margin.setRange(0.0, 1.0)
        self.spin_min_margin.setDecimals(3)
        self.spin_min_margin.setSingleStep(0.01)
        self.spin_min_margin.setValue(MIN_SIMILARITY_MARGIN)
        adv_cal_form.addRow("Min Margin:", self.spin_min_margin)

        self.spin_min_seeds = QSpinBox()
        self.spin_min_seeds.setRange(1, 10000)
        self.spin_min_seeds.setSingleStep(25)
        self.spin_min_seeds.setValue(MIN_CELLS_PER_TYPE)
        adv_cal_form.addRow("Min High-Confidence Cells/Type:", self.spin_min_seeds)

        self.spin_spillover_q = QDoubleSpinBox()
        self.spin_spillover_q.setRange(0.50, 0.99)
        self.spin_spillover_q.setDecimals(2)
        self.spin_spillover_q.setSingleStep(0.02)
        self.spin_spillover_q.setValue(SPILLOVER_QUANTILE)
        adv_cal_form.addRow("Spillover Quantile:", self.spin_spillover_q)

        self.chk_eb_align = QCheckBox("Empirical-Bayes Core Alignment")
        self.chk_eb_align.setChecked(True)
        adv_cal_form.addRow(self.chk_eb_align)

        self.chk_stage1_morph = QCheckBox("Include Morphology")
        self.chk_stage1_morph.setChecked(True)
        adv_cal_form.addRow(self.chk_stage1_morph)

        adv_card_lyt.addWidget(self.btn_adv_cal_toggle)
        adv_card_lyt.addWidget(self.adv_cal_container)
        left_lyt.addWidget(card_adv)

        action_row = QHBoxLayout()
        action_row.setSpacing(6)
        self.btn_run_stage1 = QPushButton("Select Cells")
        self.btn_run_stage1.setStyleSheet(BUTTON_CTA)
        self.btn_run_stage1.setMinimumHeight(32)
        self.btn_run_stage1.clicked.connect(self._on_run_stage1_clicked)
        action_row.addWidget(self.btn_run_stage1, 1)

        self.btn_next_to_stage2 = QPushButton("Next: Train Models \u25b8")
        self.btn_next_to_stage2.setStyleSheet(BUTTON_PRIMARY)
        self.btn_next_to_stage2.setMinimumHeight(32)
        self.btn_next_to_stage2.clicked.connect(lambda: self.show_stage_tab(1))
        action_row.addWidget(self.btn_next_to_stage2)
        left_lyt.addLayout(action_row)

        left_scroll.setWidget(left_content)
        splitter.addWidget(left_scroll)

        # Right Pane: Diagnostic Switcher + Plot + Backing Table
        right_panel = QWidget()
        right_lyt = QVBoxLayout(right_panel)
        right_lyt.setContentsMargins(0, 0, 0, 0)
        right_lyt.setSpacing(6)

        sw_row = QHBoxLayout()
        sw_row.setSpacing(6)
        sw_row.addWidget(QLabel("Diagnostic View:"))
        self.combo_stage1_view = QComboBox()
        self.combo_stage1_view.setMinimumHeight(26)
        self.combo_stage1_view.addItems([
            "High-Confidence Class Distribution",
            "Empirical-Bayes Aligned Marker Heatmap",
            "Calibration Thresholds",
            "Empirical-Bayes Core Alignment",
            "Reference Concordance",
        ])
        self.combo_stage1_view.currentIndexChanged.connect(self._render_stage1_diagnostics)
        sw_row.addWidget(self.combo_stage1_view, 1)
        right_lyt.addLayout(sw_row)

        self.lbl_stage1_summary = QLabel(
            "Click Select Cells to inspect high-confidence training cells and thresholds."
        )
        style_section_header(self.lbl_stage1_summary, subtitle=True)
        self.lbl_stage1_summary.setWordWrap(True)
        right_lyt.addWidget(self.lbl_stage1_summary)

        vsplit = QSplitter(Qt.Vertical)
        plot_wrap = QWidget()
        plot_lyt = QVBoxLayout(plot_wrap)
        plot_lyt.setContentsMargins(0, 0, 0, 0)
        self.fig_stage1, self.canvas_stage1 = self._make_canvas_block(plot_lyt)
        vsplit.addWidget(plot_wrap)

        self.table_stage1_diag = QTableWidget(0, 0)
        self.table_stage1_diag.setAlternatingRowColors(True)
        self.table_stage1_diag.setEditTriggers(QAbstractItemView.NoEditTriggers)
        vsplit.addWidget(self.table_stage1_diag)
        vsplit.setStretchFactor(0, 3)
        vsplit.setStretchFactor(1, 2)

        right_lyt.addWidget(vsplit, 1)
        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        tab_outer.addWidget(splitter, 1)
        return tab

    def _build_tab2_models(self) -> QWidget:
        tab = QWidget()
        tab_outer = QVBoxLayout(tab)
        tab_outer.setContentsMargins(6, 6, 6, 6)
        tab_outer.setSpacing(6)

        tab_outer.addWidget(
            _make_step_guide_banner(
                "Step 2: Choose base model families and training mode, click Train Models, "
                "then inspect metrics or preview cell grids on the IRIS canvas."
            )
        )

        splitter = QSplitter(Qt.Horizontal)

        # Left Pane: Model Families, Training Mode, Collapsed Advanced, Progress
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setFrameShape(QFrame.NoFrame)
        left_content = QWidget()
        left_lyt = QVBoxLayout(left_content)
        left_lyt.setContentsMargins(2, 2, 4, 2)
        left_lyt.setSpacing(8)

        card_fam, fam_lyt = create_section_card(
            "Base Learners",
            margins=(8, 6, 8, 8),
            spacing=5,
        )
        self.chk_models: Dict[str, QCheckBox] = {}
        for mname in MODEL_NAMES:
            chk = QCheckBox(_MODEL_DISPLAY_NAMES.get(mname, mname))
            chk.setChecked(mname in ("xgboost", "catboost"))
            fam_lyt.addWidget(chk)
            self.chk_models[mname] = chk
        left_lyt.addWidget(card_fam)

        card_opt, opt_lyt = create_section_card(margins=(8, 6, 8, 8), spacing=6)
        form = QFormLayout()
        form.setSpacing(5)
        self.combo_stage2_mode = QComboBox()
        self.combo_stage2_mode.setMinimumHeight(26)
        self.combo_stage2_mode.addItems(list(_MODE_LABEL_TO_KEY.keys()))
        self.combo_stage2_mode.setCurrentText(_KEY_TO_MODE_LABEL["optuna"])
        self.combo_stage2_mode.currentIndexChanged.connect(self._on_stage2_mode_changed)
        form.addRow("Training Mode:", self.combo_stage2_mode)
        opt_lyt.addLayout(form)

        # Collapsed Advanced Drawer
        self.btn_adv_stage2_toggle, self.adv_stage2_container, adv_stage2_form = (
            _make_collapsible_form_section("Advanced")
        )
        self.spin_optuna_trials = QSpinBox()
        self.spin_optuna_trials.setRange(2, 200)
        self.spin_optuna_trials.setValue(OPTUNA_N_TRIALS)
        self.spin_optuna_trials.setMinimumHeight(26)
        adv_stage2_form.addRow("Optuna Trials:", self.spin_optuna_trials)

        self.spin_random_iter = QSpinBox()
        self.spin_random_iter.setRange(2, 100)
        self.spin_random_iter.setValue(RANDOM_SEARCH_N_ITER)
        self.spin_random_iter.setMinimumHeight(26)
        adv_stage2_form.addRow("Random Iter:", self.spin_random_iter)

        self.combo_imbalance = DataComboBox()
        self.combo_imbalance.setMinimumHeight(26)
        for disp_lbl, raw_key in (
            ("Class Weights", "class_weight"),
            ("None", "none"),
            ("SMOTE", "smote"),
            ("Class Weights + SMOTE", "combined"),
        ):
            self.combo_imbalance.addItem(disp_lbl, raw_key)
        adv_stage2_form.addRow("Imbalance Strategy:", self.combo_imbalance)

        self.chk_stage2_morph = QCheckBox("Include Morphology")
        self.chk_stage2_morph.setChecked(True)
        self.chk_stage2_morph.toggled.connect(self.chk_stage1_morph.setChecked)
        self.chk_stage1_morph.toggled.connect(self.chk_stage2_morph.setChecked)
        adv_stage2_form.addRow(self.chk_stage2_morph)

        self.chk_outer_cv = QCheckBox("Run 5-Fold Leak-Free Outer CV")
        self.chk_outer_cv.setChecked(True)
        adv_stage2_form.addRow(self.chk_outer_cv)

        self.combo_cv_group_col = QComboBox()
        self.combo_cv_group = self.combo_cv_group_col
        self.combo_cv_group_col.setMinimumHeight(26)
        self.combo_cv_group_col.addItem(_CV_GROUP_NONE_LABEL, None)
        self.combo_cv_group_col.setToolTip(
            "Donor, patient, study, or core column used for leak-free grouped CV splits"
        )
        self.combo_cv_group_col.currentIndexChanged.connect(self._on_cv_group_user_changed)
        adv_stage2_form.addRow("CV Group Column:", self.combo_cv_group_col)

        self.chk_input_transformed = QCheckBox("Input already transformed")
        self.chk_input_already_transformed = self.chk_input_transformed
        self.chk_input_transformed.setChecked(False)
        self.chk_input_transformed.setToolTip(
            "Enable when marker intensities are already arcsinh-, log-, or z-score-transformed"
        )
        self.chk_input_transformed.toggled.connect(self._on_input_transformed_user_toggled)
        adv_stage2_form.addRow(self.chk_input_transformed)

        bundle_row = QHBoxLayout()
        bundle_row.setSpacing(6)
        self.btn_save_bundle = QPushButton("Save Models")
        self.btn_save_bundle.setStyleSheet(BUTTON_SECONDARY)
        self.btn_save_bundle.setMinimumHeight(26)
        self.btn_save_bundle.clicked.connect(self._on_save_bundle_clicked)
        bundle_row.addWidget(self.btn_save_bundle)

        self.btn_load_bundle = QPushButton("Load Models")
        self.btn_load_bundle.setStyleSheet(BUTTON_SECONDARY)
        self.btn_load_bundle.setMinimumHeight(26)
        self.btn_load_bundle.clicked.connect(self._on_load_bundle_clicked)
        bundle_row.addWidget(self.btn_load_bundle)
        adv_stage2_form.addRow(bundle_row)

        opt_lyt.addWidget(self.btn_adv_stage2_toggle)
        opt_lyt.addWidget(self.adv_stage2_container)
        left_lyt.addWidget(card_opt)

        action_row = QHBoxLayout()
        action_row.setSpacing(6)
        self.btn_run_stage2 = QPushButton("Train Models")
        self.btn_run_stage2.setStyleSheet(BUTTON_CTA)
        self.btn_run_stage2.setMinimumHeight(32)
        self.btn_run_stage2.clicked.connect(self._on_run_stage2_clicked)
        action_row.addWidget(self.btn_run_stage2, 1)

        self.btn_next_to_stage3 = QPushButton("Next: Consensus \u25b8")
        self.btn_next_to_stage3.setStyleSheet(BUTTON_PRIMARY)
        self.btn_next_to_stage3.setMinimumHeight(32)
        self.btn_next_to_stage3.clicked.connect(lambda: self.show_stage_tab(2))
        action_row.addWidget(self.btn_next_to_stage3)
        left_lyt.addLayout(action_row)

        # Live Base-Learner Training Progress Card
        card_prog, prog_lyt = create_section_card(
            "Training Progress",
            margins=(8, 6, 8, 8),
            spacing=5,
        )
        prog_hdr = QHBoxLayout()
        self.progress_stage2 = QProgressBar()
        self.progress_stage2.setRange(0, 100)
        self.progress_stage2.setValue(0)
        prog_hdr.addWidget(self.progress_stage2, 1)

        self.lbl_stage2_timer = QLabel("")
        style_section_header(self.lbl_stage2_timer, subtitle=True)
        prog_hdr.addWidget(self.lbl_stage2_timer)
        prog_lyt.addLayout(prog_hdr)

        pills_grid = QGridLayout()
        pills_grid.setSpacing(4)
        self.stage2_learner_pills: Dict[str, QLabel] = {}
        for idx, mname in enumerate(MODEL_NAMES):
            pill = QLabel(f"{_MODEL_DISPLAY_NAMES[mname]}: Idle")
            pill.setAlignment(Qt.AlignCenter)
            pill.setWordWrap(False)
            self._style_learner_pill(pill, "Idle")
            pills_grid.addWidget(pill, idx // 2, idx % 2)
            self.stage2_learner_pills[mname] = pill
        prog_lyt.addLayout(pills_grid)

        self.lbl_stage2_status = QLabel("Run Step 1 first or load saved models.")
        style_section_header(self.lbl_stage2_status, subtitle=True)
        self.lbl_stage2_status.setWordWrap(True)
        prog_lyt.addWidget(self.lbl_stage2_status)
        left_lyt.addWidget(card_prog)
        left_lyt.addStretch(1)

        left_scroll.setWidget(left_content)
        splitter.addWidget(left_scroll)

        # Right Pane: Compact Inspect on IRIS Canvas bar + Validation Metrics + Diagnostic Plots
        right_panel = QWidget()
        right_lyt = QVBoxLayout(right_panel)
        right_lyt.setContentsMargins(0, 0, 0, 0)
        right_lyt.setSpacing(6)

        inspect_card, inspect_lyt = create_section_card(margins=(8, 5, 8, 6), spacing=4)
        row_sel = QWidget()
        flow_sel = _FlowLayout(row_sel, margin=0, h_spacing=6, v_spacing=4)

        lbl_ins = QLabel("Inspect on IRIS Canvas:")
        lbl_ins.setStyleSheet("color: #F0F2F5; font-weight: bold; font-size: 11px;")
        flow_sel.addWidget(lbl_ins)

        self.combo_stage2_gallery_type = QComboBox()
        self.combo_stage2_gallery_type.addItems(["All Phenotypes"])
        self.combo_stage2_gallery_type.setMinimumHeight(26)
        self.combo_stage2_gallery_type.currentIndexChanged.connect(
            self._on_stage2_gallery_filter_changed
        )
        flow_sel.addWidget(self.combo_stage2_gallery_type)

        self.combo_stage2_gallery_source = QComboBox()
        self.combo_stage2_gallery_source.addItems(["Stage 1 High-Confidence"])
        self.combo_stage2_gallery_source.setMinimumHeight(26)
        self.combo_stage2_gallery_source.currentIndexChanged.connect(
            self._on_stage2_gallery_filter_changed
        )
        flow_sel.addWidget(self.combo_stage2_gallery_source)

        self.combo_stage2_gallery_sampling = QComboBox()
        self.combo_stage2_gallery_sampling.addItems([
            "Top Expressing",
            "Highest Confidence",
            "Validation Disagreements",
            "Random Stratified",
        ])
        self.combo_stage2_gallery_sampling.setMinimumHeight(26)
        self.combo_stage2_gallery_sampling.currentIndexChanged.connect(
            self._on_stage2_gallery_filter_changed
        )
        flow_sel.addWidget(self.combo_stage2_gallery_sampling)
        inspect_lyt.addWidget(row_sel)

        row_act = QWidget()
        flow_act = _FlowLayout(row_act, margin=0, h_spacing=5, v_spacing=4)

        flow_act.addWidget(QLabel("Canvas:"))
        self.combo_stage2_canvas_mode = QComboBox()
        self.combo_stage2_canvas_mode.addItems(["Selected Type Grid", "Marker Split"])
        self.combo_stage2_canvas_mode.setMinimumHeight(26)
        self.combo_stage2_canvas_mode.currentIndexChanged.connect(
            self._on_stage2_canvas_mode_changed
        )
        flow_act.addWidget(self.combo_stage2_canvas_mode)

        flow_act.addWidget(QLabel("Grid:"))
        self.spin_stage2_grid_rows = QSpinBox()
        self.spin_stage2_grid_rows.setRange(1, 8)
        self.spin_stage2_grid_rows.setValue(self._grid_rows)
        self.spin_stage2_grid_rows.setMinimumHeight(26)
        self.spin_stage2_grid_rows.setToolTip("Number of grid rows on the IRIS canvas")
        self.spin_stage2_grid_rows.valueChanged.connect(self._on_stage2_grid_dims_changed)
        flow_act.addWidget(self.spin_stage2_grid_rows)

        flow_act.addWidget(QLabel("x"))
        self.spin_stage2_grid_cols = QSpinBox()
        self.spin_stage2_grid_cols.setRange(1, 10)
        self.spin_stage2_grid_cols.setValue(self._grid_cols)
        self.spin_stage2_grid_cols.setMinimumHeight(26)
        self.spin_stage2_grid_cols.setToolTip("Number of grid columns on the IRIS canvas")
        self.spin_stage2_grid_cols.valueChanged.connect(self._on_stage2_grid_dims_changed)
        flow_act.addWidget(self.spin_stage2_grid_cols)

        self.btn_stage2_show_canvas = QPushButton("Show on Canvas")
        self.btn_stage2_show_canvas.setStyleSheet(BUTTON_PRIMARY)
        self.btn_stage2_show_canvas.setMinimumHeight(26)
        self.btn_stage2_show_canvas.clicked.connect(self._on_stage2_show_canvas_clicked)
        flow_act.addWidget(self.btn_stage2_show_canvas)

        self.btn_stage2_prev = QPushButton("< Prev")
        self.btn_stage2_prev.setStyleSheet(BUTTON_SECONDARY)
        self.btn_stage2_prev.setMinimumHeight(26)
        self.btn_stage2_prev.setEnabled(False)
        self.btn_stage2_prev.clicked.connect(self._on_stage2_prev_clicked)
        flow_act.addWidget(self.btn_stage2_prev)

        self.lbl_stage2_canvas_nav = QLabel("Batch 0 / 0 (0 cells)")
        style_section_header(self.lbl_stage2_canvas_nav, subtitle=True)
        flow_act.addWidget(self.lbl_stage2_canvas_nav)

        self.btn_stage2_next = QPushButton("Next >")
        self.btn_stage2_next.setStyleSheet(BUTTON_SECONDARY)
        self.btn_stage2_next.setMinimumHeight(26)
        self.btn_stage2_next.setEnabled(False)
        self.btn_stage2_next.clicked.connect(self._on_stage2_next_clicked)
        flow_act.addWidget(self.btn_stage2_next)

        self.btn_stage2_fit_grid = QPushButton("Fit Grid")
        self.btn_stage2_fit_grid.setStyleSheet(BUTTON_SECONDARY)
        self.btn_stage2_fit_grid.setMinimumHeight(26)
        self.btn_stage2_fit_grid.clicked.connect(self.fit_canvas_grid)
        flow_act.addWidget(self.btn_stage2_fit_grid)

        self.btn_stage2_exit_canvas = QPushButton("Exit Grid")
        self.btn_stage2_exit_canvas.setStyleSheet(BUTTON_SECONDARY)
        self.btn_stage2_exit_canvas.setMinimumHeight(26)
        self.btn_stage2_exit_canvas.setEnabled(False)
        self.btn_stage2_exit_canvas.clicked.connect(self._on_stage2_exit_canvas_clicked)
        flow_act.addWidget(self.btn_stage2_exit_canvas)

        self.lbl_stage2_canvas_status = QLabel("")
        style_section_header(self.lbl_stage2_canvas_status, subtitle=True)
        self.lbl_stage2_canvas_status.setVisible(False)
        flow_act.addWidget(self.lbl_stage2_canvas_status)

        inspect_lyt.addWidget(row_act)

        row_style = QWidget()
        flow_style = _FlowLayout(row_style, margin=0, h_spacing=5, v_spacing=4)

        flow_style.addWidget(QLabel("Nuc:"))
        self.combo_stage2_nuclear_style = QComboBox()
        self.combo_stage2_nuclear_style.addItems(list(CONTOUR_LINE_STYLES))
        self.combo_stage2_nuclear_style.setCurrentText(self._nuclear_contour_style)
        self.combo_stage2_nuclear_style.setMinimumHeight(26)
        self.combo_stage2_nuclear_style.setToolTip("Nuclear compartment contour style")
        self.combo_stage2_nuclear_style.currentTextChanged.connect(
            self._on_stage2_compartment_contour_style_changed
        )
        flow_style.addWidget(self.combo_stage2_nuclear_style)

        flow_style.addWidget(QLabel("Cyto:"))
        self.combo_stage2_cyto_style = QComboBox()
        self.combo_stage2_cyto_style.addItems(list(CONTOUR_LINE_STYLES))
        self.combo_stage2_cyto_style.setCurrentText(self._cyto_contour_style)
        self.combo_stage2_cyto_style.setMinimumHeight(26)
        self.combo_stage2_cyto_style.setToolTip("Cytoplasm compartment contour style")
        self.combo_stage2_cyto_style.currentTextChanged.connect(
            self._on_stage2_compartment_contour_style_changed
        )
        flow_style.addWidget(self.combo_stage2_cyto_style)

        flow_style.addWidget(QLabel("Target W:"))
        self.spin_stage2_target_width = QDoubleSpinBox()
        self.spin_stage2_target_width.setRange(0.0, 8.0)
        self.spin_stage2_target_width.setSingleStep(0.5)
        self.spin_stage2_target_width.setDecimals(1)
        self.spin_stage2_target_width.setValue(2.0)
        self.spin_stage2_target_width.setMinimumHeight(26)
        self.spin_stage2_target_width.valueChanged.connect(
            self._on_stage2_contour_width_changed
        )
        flow_style.addWidget(self.spin_stage2_target_width)

        flow_style.addWidget(QLabel("Neighbor W:"))
        self.spin_stage2_neighbor_width = QDoubleSpinBox()
        self.spin_stage2_neighbor_width.setRange(0.0, 6.0)
        self.spin_stage2_neighbor_width.setSingleStep(0.5)
        self.spin_stage2_neighbor_width.setDecimals(1)
        self.spin_stage2_neighbor_width.setValue(1.2)
        self.spin_stage2_neighbor_width.setMinimumHeight(26)
        self.spin_stage2_neighbor_width.valueChanged.connect(
            self._on_stage2_contour_width_changed
        )
        flow_style.addWidget(self.spin_stage2_neighbor_width)

        self.btn_stage2_target_swatch = QPushButton("Target")
        self.btn_stage2_target_swatch.setStyleSheet(_solid_swatch_qss(self._target_contour_hex))
        self.btn_stage2_target_swatch.setMinimumHeight(26)
        self.btn_stage2_target_swatch.setToolTip("Choose target cell contour color")
        self.btn_stage2_target_swatch.clicked.connect(self._on_pick_target_swatch)
        flow_style.addWidget(self.btn_stage2_target_swatch)

        self.btn_stage2_neighbor_swatch = QPushButton("Neighbor")
        self.btn_stage2_neighbor_swatch.setStyleSheet(
            _solid_swatch_qss(self._neighbor_contour_hex)
        )
        self.btn_stage2_neighbor_swatch.setMinimumHeight(26)
        self.btn_stage2_neighbor_swatch.setToolTip("Choose neighboring cell contour color")
        self.btn_stage2_neighbor_swatch.clicked.connect(self._on_pick_neighbor_swatch)
        flow_style.addWidget(self.btn_stage2_neighbor_swatch)

        (
            self.btn_stage2_channel_tuning,
            self.stage2_channel_tuning_bar,
            s2_tune_widgets,
        ) = self._create_channel_tuning_bar()
        self.btn_stage2_channel_tuning.setMinimumHeight(26)
        self.combo_s2_tune_channel = s2_tune_widgets["channel"]
        self.spin_s2_clim_lo = s2_tune_widgets["clim_lo"]
        self.spin_s2_clim_hi = s2_tune_widgets["clim_hi"]
        self.spin_s2_opacity = s2_tune_widgets["opacity"]
        self.spin_s2_gamma = s2_tune_widgets["gamma"]
        self.combo_s2_blending = s2_tune_widgets["blending"]
        self.combo_s2_interp = s2_tune_widgets["interp"]
        self.btn_s2_reset_channel = s2_tune_widgets["reset"]
        flow_style.addWidget(self.btn_stage2_channel_tuning)

        inspect_lyt.addWidget(row_style)
        inspect_lyt.addWidget(self.stage2_channel_tuning_bar)
        right_lyt.addWidget(inspect_card)

        vsplit = QSplitter(Qt.Vertical)
        self.table_stage2_metrics = QTableWidget(0, 0)
        self.table_stage2_metrics.setAlternatingRowColors(True)
        self.table_stage2_metrics.setEditTriggers(QAbstractItemView.NoEditTriggers)
        vsplit.addWidget(self.table_stage2_metrics)

        plot_wrap = QWidget()
        plot_lyt = QVBoxLayout(plot_wrap)
        plot_lyt.setContentsMargins(0, 0, 0, 0)
        plot_lyt.setSpacing(6)

        ctrl = QHBoxLayout()
        ctrl.setSpacing(6)
        ctrl.addWidget(QLabel("Plot:"))
        self.combo_stage2_plot = QComboBox()
        self.combo_stage2_plot.setMinimumHeight(26)
        self.combo_stage2_plot.addItems([
            "Validation / OOF Confusion Matrix",
            "Feature Importance",
            "CV Fold Scores",
        ])
        self.combo_stage2_plot.currentIndexChanged.connect(self._on_stage2_plot_kind_changed)
        ctrl.addWidget(self.combo_stage2_plot, 1)

        ctrl.addWidget(QLabel("Model:"))
        self.combo_stage2_model = DataComboBox()
        self.combo_stage2_model.setMinimumHeight(26)
        self.combo_stage2_model.addItem("All Models", "All Models")
        for mname in MODEL_NAMES:
            self.combo_stage2_model.addItem(_MODEL_DISPLAY_NAMES.get(mname, mname), mname)
        self.combo_stage2_model.currentIndexChanged.connect(self._render_stage2_plot)
        ctrl.addWidget(self.combo_stage2_model)

        self.lbl_cm_display = QLabel("Display:")
        ctrl.addWidget(self.lbl_cm_display)
        self.combo_cm_display = QComboBox()
        self.combo_cm_display.setMinimumHeight(26)
        self.combo_cm_display.addItems([
            "Counts + (Percentage)",
            "Normalized Percentage Only",
            "Raw Counts Only",
        ])
        self.combo_cm_display.currentIndexChanged.connect(self._render_stage2_plot)
        ctrl.addWidget(self.combo_cm_display)
        plot_lyt.addLayout(ctrl)

        self.fig_stage2, self.canvas_stage2 = self._make_canvas_block(plot_lyt)
        vsplit.addWidget(plot_wrap)
        vsplit.setStretchFactor(0, 2)
        vsplit.setStretchFactor(1, 3)
        right_lyt.addWidget(vsplit, 1)

        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 2)
        tab_outer.addWidget(splitter, 1)
        self._on_stage2_mode_changed()
        self._on_stage2_plot_kind_changed()
        return tab

    def _build_tab3_ensemble(self) -> QWidget:
        tab = QWidget()
        tab_outer = QVBoxLayout(tab)
        tab_outer.setContentsMargins(6, 6, 6, 6)
        tab_outer.setSpacing(6)

        tab_outer.addWidget(
            _make_step_guide_banner(
                "Step 3: Run consensus voting across trained models to assign confident "
                "labels and queue uncertain cells for Step 4 Review."
            )
        )

        splitter = QSplitter(Qt.Horizontal)

        # Left Pane: Target Column + Pan-Neg Toggle + Collapsed Advanced + Actions
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setFrameShape(QFrame.NoFrame)
        left_content = QWidget()
        left_lyt = QVBoxLayout(left_content)
        left_lyt.setContentsMargins(2, 2, 4, 2)
        left_lyt.setSpacing(8)

        card_gate, g_lyt = create_section_card(margins=(8, 6, 8, 8), spacing=6)
        form = QFormLayout()
        form.setSpacing(5)
        self.txt_target_col = QLineEdit("HITL_Ensemble_CellType")
        self.txt_target_col.setMinimumHeight(26)
        form.addRow("Output Phenotype Column:", self.txt_target_col)
        g_lyt.addLayout(form)

        self.chk_auto_pan_neg = QCheckBox("Auto-Unassign Pan-Negative Cells")
        self.chk_auto_pan_neg.setChecked(True)
        self.chk_auto_pan_neg.toggled.connect(self._on_auto_pan_neg_toggled)
        g_lyt.addWidget(self.chk_auto_pan_neg)

        # Collapsed Advanced Drawer (all consensus hyperparameters & linear-pool weights)
        self.btn_adv_gate_toggle, self.adv_gate_container, adv_gate_form = (
            _make_collapsible_form_section("Advanced")
        )
        self.spin_agree_thresh = QDoubleSpinBox()
        self.spin_agree_thresh.setRange(0.0, 1.0)
        self.spin_agree_thresh.setDecimals(2)
        self.spin_agree_thresh.setSingleStep(0.05)
        self.spin_agree_thresh.setValue(ENSEMBLE_AGREEMENT_THRESHOLD)
        self.spin_agree_thresh.setMinimumHeight(26)
        self.spin_agree_thresh.setToolTip(
            "Minimum vote agreement fraction across models (paired with epistemic JSD / min(H(w), ln K))"
        )
        adv_gate_form.addRow("Agreement Threshold:", self.spin_agree_thresh)

        self.spin_max_jsd = QDoubleSpinBox()
        self.spin_max_jsd.setRange(0.0, 1.0)
        self.spin_max_jsd.setDecimals(2)
        self.spin_max_jsd.setSingleStep(0.02)
        self.spin_max_jsd.setValue(MAX_EPISTEMIC_JSD)
        self.spin_max_jsd.setMinimumHeight(26)
        self.spin_max_jsd.setToolTip(
            "Maximum epistemic JSD normalized by tight upper bound min(H(w), ln K) (Lin 1991)"
        )
        adv_gate_form.addRow("Max Epistemic JSD:", self.spin_max_jsd)

        self.spin_min_prob = QDoubleSpinBox()
        self.spin_min_prob.setRange(0.0, 1.0)
        self.spin_min_prob.setDecimals(2)
        self.spin_min_prob.setSingleStep(0.05)
        self.spin_min_prob.setValue(MIN_PREDICTION_PROBABILITY)
        self.spin_min_prob.setMinimumHeight(26)
        adv_gate_form.addRow("Min Probability:", self.spin_min_prob)

        self.spin_top2_margin = QDoubleSpinBox()
        self.spin_top2_margin.setRange(0.0, 1.0)
        self.spin_top2_margin.setDecimals(2)
        self.spin_top2_margin.setSingleStep(0.02)
        self.spin_top2_margin.setValue(MIN_TOP2_PROB_MARGIN)
        self.spin_top2_margin.setMinimumHeight(26)
        adv_gate_form.addRow("Top-2 Prob Margin:", self.spin_top2_margin)

        self.spin_pan_neg_ratio = QDoubleSpinBox()
        self.spin_pan_neg_ratio.setRange(0.0, 2.0)
        self.spin_pan_neg_ratio.setDecimals(2)
        self.spin_pan_neg_ratio.setSingleStep(0.05)
        self.spin_pan_neg_ratio.setValue(PAN_NEGATIVE_RATIO_THRESHOLD)
        self.spin_pan_neg_ratio.setMinimumHeight(26)
        adv_gate_form.addRow("Pan-Negative Ratio:", self.spin_pan_neg_ratio)

        self.spin_conflict_thresh = QDoubleSpinBox()
        self.spin_conflict_thresh.setRange(0.0, 5.0)
        self.spin_conflict_thresh.setDecimals(2)
        self.spin_conflict_thresh.setSingleStep(0.10)
        self.spin_conflict_thresh.setValue(CONFLICT_VIOLATION_THRESHOLD)
        self.spin_conflict_thresh.setMinimumHeight(26)
        adv_gate_form.addRow("Conflict Threshold:", self.spin_conflict_thresh)

        self.spin_prior_sim_margin = QDoubleSpinBox()
        self.spin_prior_sim_margin.setRange(0.0, 1.0)
        self.spin_prior_sim_margin.setDecimals(3)
        self.spin_prior_sim_margin.setSingleStep(0.01)
        self.spin_prior_sim_margin.setValue(MIN_SIMILARITY_MARGIN)
        self.spin_prior_sim_margin.setMinimumHeight(26)
        self.spin_prior_sim_margin.valueChanged.connect(self._on_prior_sim_margin_changed)
        self.spin_min_margin.valueChanged.connect(self._on_stage1_min_margin_changed)
        adv_gate_form.addRow("Prior Sim Margin:", self.spin_prior_sim_margin)

        self.chk_unanimous_relief = QCheckBox("Unanimous 4/4 Consensus Relief")
        self.chk_unanimous_relief.setChecked(True)
        adv_gate_form.addRow(self.chk_unanimous_relief)

        lbl_weights = QLabel("Linear-Pool Model Weights")
        style_section_header(lbl_weights, subtitle=True)
        adv_gate_form.addRow(lbl_weights)

        self.table_ensemble_weights = QTableWidget(0, 3)
        self.table_ensemble_weights.setHorizontalHeaderLabels(["Model", "Weight (%)", "Quality"])
        self.table_ensemble_weights.verticalHeader().setVisible(False)
        self.table_ensemble_weights.verticalHeader().setDefaultSectionSize(24)
        self.table_ensemble_weights.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table_ensemble_weights.setMinimumHeight(110)
        self.table_ensemble_weights.setMaximumHeight(150)
        adv_gate_form.addRow(self.table_ensemble_weights)

        g_lyt.addWidget(self.btn_adv_gate_toggle)
        g_lyt.addWidget(self.adv_gate_container)
        left_lyt.addWidget(card_gate)

        self.btn_run_stage3 = QPushButton("Run Consensus")
        self.btn_run_stage3.setStyleSheet(BUTTON_CTA)
        self.btn_run_stage3.setMinimumHeight(32)
        self.btn_run_stage3.clicked.connect(self._on_run_stage3_clicked)
        left_lyt.addWidget(self.btn_run_stage3)

        row_apply_next = QHBoxLayout()
        row_apply_next.setSpacing(6)
        self.btn_tab3_apply = QPushButton("Apply to IRIS")
        self.btn_tab3_apply.setStyleSheet(BUTTON_STUDIO)
        self.btn_tab3_apply.setMinimumHeight(30)
        self.btn_tab3_apply.clicked.connect(lambda: self.apply_predictions_to_iris())
        row_apply_next.addWidget(self.btn_tab3_apply, 1)

        self.btn_next_to_stage4 = QPushButton("Next: Review \u25b8")
        self.btn_next_to_stage4.setStyleSheet(BUTTON_PRIMARY)
        self.btn_next_to_stage4.setMinimumHeight(30)
        self.btn_next_to_stage4.clicked.connect(lambda: self.show_stage_tab(3))
        row_apply_next.addWidget(self.btn_next_to_stage4)
        left_lyt.addLayout(row_apply_next)

        self.lbl_stage3_status = QLabel("Train or load Step 2 models, then click Run Consensus.")
        style_section_header(self.lbl_stage3_status, subtitle=True)
        self.lbl_stage3_status.setWordWrap(True)
        left_lyt.addWidget(self.lbl_stage3_status)
        left_lyt.addStretch(1)

        left_scroll.setWidget(left_content)
        splitter.addWidget(left_scroll)

        # Right Pane: Diagnostic Switcher + Plot + Table
        right_panel = QWidget()
        right_lyt = QVBoxLayout(right_panel)
        right_lyt.setContentsMargins(0, 0, 0, 0)
        right_lyt.setSpacing(6)

        sw = QHBoxLayout()
        sw.setSpacing(6)
        sw.addWidget(QLabel("Diagnostic View:"))
        self.combo_stage3_view = QComboBox()
        self.combo_stage3_view.setMinimumHeight(26)
        self.combo_stage3_view.addItems([
            "Confidence Composition",
            "Pairwise Model Agreement",
            "Triage Breakdown",
            "5-Tier Generalizability",
            "Per-Core Concordance",
        ])
        self.combo_stage3_view.currentIndexChanged.connect(self._render_stage3_diagnostics)
        sw.addWidget(self.combo_stage3_view, 1)
        right_lyt.addLayout(sw)

        vsplit = QSplitter(Qt.Vertical)
        plot_wrap = QWidget()
        plot_lyt = QVBoxLayout(plot_wrap)
        plot_lyt.setContentsMargins(0, 0, 0, 0)
        self.fig_stage3, self.canvas_stage3 = self._make_canvas_block(plot_lyt)
        vsplit.addWidget(plot_wrap)

        self.table_stage3_diag = QTableWidget(0, 0)
        self.table_stage3_diag.setAlternatingRowColors(True)
        self.table_stage3_diag.setEditTriggers(QAbstractItemView.NoEditTriggers)
        vsplit.addWidget(self.table_stage3_diag)
        vsplit.setStretchFactor(0, 3)
        vsplit.setStretchFactor(1, 2)

        right_lyt.addWidget(vsplit, 1)
        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 2)
        tab_outer.addWidget(splitter, 1)
        return tab

    def _build_tab4_review(self) -> QWidget:
        tab = QWidget()
        root = QVBoxLayout(tab)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        root.addWidget(
            _make_step_guide_banner(
                "Step 4: Select a cluster or cell on the left, inspect patches on the "
                "IRIS canvas or HUD, assign labels, and retrain."
            )
        )

        # Horizontal Splitter: Left Queue vs Right Canvas + Profile + Adjudication
        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)

        # Left Pane: Filter Bar + 5-Col Queue Table + Prev/Next
        left_pane = QWidget()
        left_lyt = QVBoxLayout(left_pane)
        left_lyt.setContentsMargins(0, 0, 0, 0)
        left_lyt.setSpacing(6)

        flt_card, flt_lyt = create_section_card(margins=(8, 5, 8, 5), spacing=4)

        def _prep_filter_combo(combo: QComboBox) -> QComboBox:
            combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(6)
            combo.setMinimumWidth(65)
            combo.setMinimumHeight(26)
            return combo

        flt_row1 = QHBoxLayout()
        flt_row1.setSpacing(5)
        flt_row1.addWidget(QLabel("Queue:"))
        self.combo_queue_mode = _prep_filter_combo(_QueueModeComboBox())
        self.combo_queue_mode.addItems(["Expression Clusters", "Individual Cells"])
        self.combo_queue_mode.currentIndexChanged.connect(self._on_queue_filter_changed)
        flt_row1.addWidget(self.combo_queue_mode, 1)

        flt_row1.addWidget(QLabel("Granularity:"))
        self.combo_cluster_granularity = _prep_filter_combo(QComboBox())
        self.combo_cluster_granularity.addItems(list(_CLUSTER_GRANULARITY_RESOLUTIONS.keys()))
        self.combo_cluster_granularity.setCurrentText("Balanced (1.0)")
        self.combo_cluster_granularity.setToolTip(
            "Expression cluster granularity (Coarse 0.6, Balanced 1.0, Fine 1.6)"
        )
        self.combo_cluster_granularity.currentIndexChanged.connect(self._on_queue_filter_changed)
        flt_row1.addWidget(self.combo_cluster_granularity, 1)

        flt_row1.addWidget(QLabel("Status:"))
        self.combo_review_status = _prep_filter_combo(QComboBox())
        self.combo_review_status.addItems([
            "Pending LOW",
            "Reviewed",
            "Auto-Unassigned",
            "All",
        ])
        self.combo_review_status.currentIndexChanged.connect(self._on_queue_filter_changed)
        flt_row1.addWidget(self.combo_review_status, 1)

        flt_row1.addWidget(QLabel("Sort:"))
        self.combo_review_sort = _prep_filter_combo(QComboBox())
        self.combo_review_sort.addItems([
            "Uncertainty Priority",
            "Conflict Score",
            "Low Agreement",
            "Narrow Margin",
        ])
        self.combo_review_sort.currentIndexChanged.connect(self._on_queue_filter_changed)
        flt_row1.addWidget(self.combo_review_sort, 1)
        flt_lyt.addLayout(flt_row1)

        flt_row2 = QHBoxLayout()
        flt_row2.setSpacing(5)
        lbl_cat = QLabel("Category:")
        lbl_cat.setToolTip("Filter review queue by active-learning triage category")
        flt_row2.addWidget(lbl_cat)
        self.combo_triage_category = _prep_filter_combo(QComboBox())
        self.combo_triage_category.addItems(["All Categories", *TRIAGE_CATEGORIES])
        self.combo_triage_category.setToolTip(
            "Filter review queue by active-learning triage category"
        )
        self.combo_triage_category.currentIndexChanged.connect(self._on_queue_filter_changed)
        flt_row2.addWidget(self.combo_triage_category, 1)

        flt_row2.addWidget(QLabel("Type:"))
        self.combo_review_pheno = _prep_filter_combo(QComboBox())
        self.combo_review_pheno.addItems(["All Phenotypes"])
        self.combo_review_pheno.currentIndexChanged.connect(self._on_queue_filter_changed)
        flt_row2.addWidget(self.combo_review_pheno, 1)

        flt_row2.addWidget(QLabel("Sample:"))
        self.combo_review_sample = _prep_filter_combo(QComboBox())
        self.combo_review_sample.addItems(["All Samples"])
        self.combo_review_sample.currentIndexChanged.connect(self._on_queue_filter_changed)
        flt_row2.addWidget(self.combo_review_sample, 1)

        self.chk_queue_all_cols = QCheckBox("All Columns")
        self.chk_queue_all_cols.setChecked(False)
        self.chk_queue_all_cols.setToolTip(
            "Show all diagnostic metrics columns in the review queue table"
        )
        self.chk_queue_all_cols.toggled.connect(self._render_current_queue_page)
        flt_row2.addWidget(self.chk_queue_all_cols)
        flt_lyt.addLayout(flt_row2)
        left_lyt.addWidget(flt_card)

        self.lbl_queue_counts = QLabel(
            "Queue: 0 items (run Consensus to populate triage queue)"
        )
        style_section_header(self.lbl_queue_counts, subtitle=True)
        self.lbl_queue_counts.setWordWrap(True)
        left_lyt.addWidget(self.lbl_queue_counts)

        self.table_review_queue = QTableWidget(0, 4)
        self.table_review_queue.setHorizontalHeaderLabels([
            "Cluster",
            "Marker Signature",
            "Top-2 Candidates",
            "Cells",
        ])
        self.table_review_queue.setAlternatingRowColors(True)
        self.table_review_queue.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table_review_queue.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table_review_queue.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table_review_queue.verticalHeader().setVisible(False)
        self.table_review_queue.verticalHeader().setDefaultSectionSize(25)
        q_hdr = self.table_review_queue.horizontalHeader()
        for c_i in range(4):
            q_hdr.setSectionResizeMode(
                c_i, QHeaderView.Stretch if c_i in (1, 2) else QHeaderView.ResizeToContents
            )
        self.table_review_queue.currentCellChanged.connect(self._on_queue_current_cell_changed)
        self.table_review_queue.itemSelectionChanged.connect(self._on_queue_selection_changed)
        left_lyt.addWidget(self.table_review_queue, 1)

        pag_row = QHBoxLayout()
        pag_row.setSpacing(6)
        self.btn_queue_prev = QPushButton("Prev")
        self.btn_queue_prev.setStyleSheet(BUTTON_SECONDARY)
        self.btn_queue_prev.setMinimumHeight(26)
        self.btn_queue_prev.setEnabled(False)
        self.btn_queue_prev.clicked.connect(self._on_queue_prev_page)
        pag_row.addWidget(self.btn_queue_prev)

        self.lbl_queue_page = QLabel("Page 1 / 1")
        style_section_header(self.lbl_queue_page, subtitle=True)
        self.lbl_queue_page.setAlignment(Qt.AlignCenter)
        pag_row.addWidget(self.lbl_queue_page, 1)

        self.btn_queue_next = QPushButton("Next")
        self.btn_queue_next.setStyleSheet(BUTTON_SECONDARY)
        self.btn_queue_next.setMinimumHeight(26)
        self.btn_queue_next.setEnabled(False)
        self.btn_queue_next.clicked.connect(self._on_queue_next_page)
        pag_row.addWidget(self.btn_queue_next)
        left_lyt.addLayout(pag_row)

        splitter.addWidget(left_pane)

        # Right Pane: 1) Canvas View Bar, 2) Quantitative Profile, 3) Adjudication
        right_pane = QWidget()
        right_lyt = QVBoxLayout(right_pane)
        right_lyt.setContentsMargins(0, 0, 0, 0)
        right_lyt.setSpacing(6)

        # 1) IRIS Canvas View Bar (compact 2 rows)
        canvas_card, canvas_lyt = create_section_card(margins=(8, 5, 8, 5), spacing=4)

        cv_row1_w = QWidget()
        cv_row1 = _FlowLayout(cv_row1_w, margin=0, h_spacing=5, v_spacing=4)
        cv_row1.addWidget(QLabel("Canvas:"))
        self.combo_canvas_grid_mode = QComboBox()
        self.combo_canvas_grid_mode.addItems(list(_ACTIVE_CANVAS_MODES))
        self.combo_canvas_grid_mode.setMinimumHeight(26)
        self.combo_canvas_grid_mode.currentIndexChanged.connect(self._on_canvas_grid_mode_changed)
        cv_row1.addWidget(self.combo_canvas_grid_mode)

        cv_row1.addWidget(QLabel("Grid:"))
        self.spin_grid_rows = QSpinBox()
        self.spin_grid_rows.setRange(1, 8)
        self.spin_grid_rows.setValue(self._grid_rows)
        self.spin_grid_rows.setMinimumHeight(26)
        self.spin_grid_rows.setToolTip("Number of grid rows on the IRIS canvas")
        self.spin_grid_rows.valueChanged.connect(self._on_grid_dims_changed)
        cv_row1.addWidget(self.spin_grid_rows)

        cv_row1.addWidget(QLabel("x"))
        self.spin_grid_cols = QSpinBox()
        self.spin_grid_cols.setRange(1, 10)
        self.spin_grid_cols.setValue(self._grid_cols)
        self.spin_grid_cols.setMinimumHeight(26)
        self.spin_grid_cols.setToolTip("Number of grid columns on the IRIS canvas")
        self.spin_grid_cols.valueChanged.connect(self._on_grid_dims_changed)
        cv_row1.addWidget(self.spin_grid_cols)

        self.lbl_patch_radius = QLabel("Radius:")
        cv_row1.addWidget(self.lbl_patch_radius)
        self.spin_patch_radius = QDoubleSpinBox()
        self.spin_patch_radius.setDecimals(0)
        self.spin_patch_radius.setRange(20.0, 120.0)
        self.spin_patch_radius.setSingleStep(5.0)
        self.spin_patch_radius.setValue(45.0)
        self.spin_patch_radius.setSuffix(" px")
        self.spin_patch_radius.setMinimumHeight(26)
        self.spin_patch_radius.valueChanged.connect(self._on_patch_radius_changed)
        cv_row1.addWidget(self.spin_patch_radius)

        self.btn_show_on_canvas = QPushButton("Show on Canvas")
        self.btn_show_on_canvas.setStyleSheet(BUTTON_CTA)
        self.btn_show_on_canvas.setMinimumHeight(26)
        self.btn_show_on_canvas.clicked.connect(lambda: self.show_on_iris_canvas())
        cv_row1.addWidget(self.btn_show_on_canvas)

        self.btn_focus_canvas_hud = QPushButton("Canvas HUD View")
        self.btn_focus_canvas_hud.setStyleSheet(BUTTON_PRIMARY)
        self.btn_focus_canvas_hud.setMinimumHeight(26)
        self.btn_focus_canvas_hud.setToolTip(
            "Project patches on the IRIS canvas HUD and move Studio out of the way"
        )
        self.btn_focus_canvas_hud.clicked.connect(self.focus_canvas_hud_view)
        cv_row1.addWidget(self.btn_focus_canvas_hud)

        self.btn_locate_on_slide = QPushButton("Locate on Slide")
        self.btn_locate_on_slide.setStyleSheet(BUTTON_SECONDARY)
        self.btn_locate_on_slide.setMinimumHeight(26)
        self.btn_locate_on_slide.clicked.connect(self._on_locate_on_slide_clicked)
        cv_row1.addWidget(self.btn_locate_on_slide)

        self.btn_stage4_fit_grid = QPushButton("Fit Grid")
        self.btn_stage4_fit_grid.setStyleSheet(BUTTON_SECONDARY)
        self.btn_stage4_fit_grid.setMinimumHeight(26)
        self.btn_stage4_fit_grid.clicked.connect(self.fit_canvas_grid)
        cv_row1.addWidget(self.btn_stage4_fit_grid)

        self.btn_exit_canvas_grid = QPushButton("Exit Grid")
        self.btn_exit_canvas_grid.setStyleSheet(BUTTON_SECONDARY)
        self.btn_exit_canvas_grid.setMinimumHeight(26)
        self.btn_exit_canvas_grid.setEnabled(False)
        self.btn_exit_canvas_grid.clicked.connect(self.exit_iris_canvas_grid)
        cv_row1.addWidget(self.btn_exit_canvas_grid)
        canvas_lyt.addWidget(cv_row1_w)

        cv_row2_w = QWidget()
        cv_row2 = _FlowLayout(cv_row2_w, margin=0, h_spacing=5, v_spacing=4)

        self.btn_stage4_canvas_prev = QPushButton("< Prev")
        self.btn_stage4_canvas_prev.setStyleSheet(BUTTON_SECONDARY)
        self.btn_stage4_canvas_prev.setMinimumHeight(26)
        self.btn_stage4_canvas_prev.clicked.connect(self.step_canvas_prev)
        cv_row2.addWidget(self.btn_stage4_canvas_prev)

        self.lbl_stage4_canvas_nav = QLabel("No active target")
        style_section_header(self.lbl_stage4_canvas_nav, subtitle=True)
        cv_row2.addWidget(self.lbl_stage4_canvas_nav)

        self.btn_stage4_canvas_next = QPushButton("Next >")
        self.btn_stage4_canvas_next.setStyleSheet(BUTTON_SECONDARY)
        self.btn_stage4_canvas_next.setMinimumHeight(26)
        self.btn_stage4_canvas_next.clicked.connect(self.step_canvas_next)
        cv_row2.addWidget(self.btn_stage4_canvas_next)

        cv_row2.addWidget(QLabel("Nuc:"))
        self.combo_nuclear_style = QComboBox()
        self.combo_nuclear_style.addItems(list(CONTOUR_LINE_STYLES))
        self.combo_nuclear_style.setCurrentText(self._nuclear_contour_style)
        self.combo_nuclear_style.setMinimumHeight(26)
        self.combo_nuclear_style.setToolTip("Nuclear compartment contour style")
        self.combo_nuclear_style.currentTextChanged.connect(
            self._on_compartment_contour_style_changed
        )
        cv_row2.addWidget(self.combo_nuclear_style)

        cv_row2.addWidget(QLabel("Cyto:"))
        self.combo_cyto_style = QComboBox()
        self.combo_cyto_style.addItems(list(CONTOUR_LINE_STYLES))
        self.combo_cyto_style.setCurrentText(self._cyto_contour_style)
        self.combo_cyto_style.setMinimumHeight(26)
        self.combo_cyto_style.setToolTip("Cytoplasm compartment contour style")
        self.combo_cyto_style.currentTextChanged.connect(
            self._on_compartment_contour_style_changed
        )
        cv_row2.addWidget(self.combo_cyto_style)

        cv_row2.addWidget(QLabel("Target W:"))
        self.spin_target_contour_width = QDoubleSpinBox()
        self.spin_target_contour_width.setRange(0.0, 8.0)
        self.spin_target_contour_width.setSingleStep(0.5)
        self.spin_target_contour_width.setDecimals(1)
        self.spin_target_contour_width.setValue(2.0)
        self.spin_target_contour_width.setMinimumHeight(26)
        self.spin_target_contour_width.valueChanged.connect(self._on_contour_style_changed)
        self.spin_contour_width = self.spin_target_contour_width
        cv_row2.addWidget(self.spin_target_contour_width)

        cv_row2.addWidget(QLabel("Neighbor W:"))
        self.spin_neighbor_contour_width = QDoubleSpinBox()
        self.spin_neighbor_contour_width.setRange(0.0, 6.0)
        self.spin_neighbor_contour_width.setSingleStep(0.5)
        self.spin_neighbor_contour_width.setDecimals(1)
        self.spin_neighbor_contour_width.setValue(1.2)
        self.spin_neighbor_contour_width.setMinimumHeight(26)
        self.spin_neighbor_contour_width.valueChanged.connect(self._on_contour_style_changed)
        cv_row2.addWidget(self.spin_neighbor_contour_width)

        self.btn_target_swatch = QPushButton("Target")
        self.btn_target_swatch.setStyleSheet(_solid_swatch_qss(self._target_contour_hex))
        self.btn_target_swatch.setMinimumHeight(26)
        self.btn_target_swatch.setToolTip("Choose target cell contour color")
        self.btn_target_swatch.clicked.connect(self._on_pick_target_swatch)
        cv_row2.addWidget(self.btn_target_swatch)

        self.btn_neighbor_swatch = QPushButton("Neighbor")
        self.btn_neighbor_swatch.setStyleSheet(_solid_swatch_qss(self._neighbor_contour_hex))
        self.btn_neighbor_swatch.setMinimumHeight(26)
        self.btn_neighbor_swatch.setToolTip("Choose neighboring cell contour color")
        self.btn_neighbor_swatch.clicked.connect(self._on_pick_neighbor_swatch)
        cv_row2.addWidget(self.btn_neighbor_swatch)

        self.chk_auto_focus_channels = QCheckBox("Auto-Channels")
        self.chk_auto_focus_channels.setChecked(False)
        self.chk_auto_focus_channels.setToolTip(
            "Automatically focus defining lineage and nuclear channels on inspect or project"
        )
        self.chk_auto_focus_channels.toggled.connect(self._on_auto_focus_channels_toggled)
        cv_row2.addWidget(self.chk_auto_focus_channels)

        self.btn_focus_defining_channels = QPushButton("Focus Channels")
        self.btn_focus_defining_channels.setStyleSheet(BUTTON_SECONDARY)
        self.btn_focus_defining_channels.setMinimumHeight(26)
        self.btn_focus_defining_channels.setToolTip(
            "Show only the defining lineage and nuclear channels for the active target"
        )
        self.btn_focus_defining_channels.clicked.connect(self.focus_defining_channels)
        cv_row2.addWidget(self.btn_focus_defining_channels)

        self.chk_auto_sync_canvas = QCheckBox("Auto-Update Canvas")
        self.chk_auto_sync_canvas.setChecked(True)
        cv_row2.addWidget(self.chk_auto_sync_canvas)

        self.btn_link_images = QPushButton("Link Images")
        self.btn_link_images.setStyleSheet(BUTTON_SECONDARY)
        self.btn_link_images.setMinimumHeight(26)
        self.btn_link_images.setToolTip("Link folder containing multi-channel TIFFs and masks")
        self.btn_link_images.clicked.connect(self._on_link_images_clicked)
        cv_row2.addWidget(self.btn_link_images)

        (
            self.btn_stage4_channel_tuning,
            self.stage4_channel_tuning_bar,
            s4_tune_widgets,
        ) = self._create_channel_tuning_bar()
        self.btn_stage4_channel_tuning.setMinimumHeight(26)
        self.combo_s4_tune_channel = s4_tune_widgets["channel"]
        self.spin_s4_clim_lo = s4_tune_widgets["clim_lo"]
        self.spin_s4_clim_hi = s4_tune_widgets["clim_hi"]
        self.spin_s4_opacity = s4_tune_widgets["opacity"]
        self.spin_s4_gamma = s4_tune_widgets["gamma"]
        self.combo_s4_blending = s4_tune_widgets["blending"]
        self.combo_s4_interp = s4_tune_widgets["interp"]
        self.btn_s4_reset_channel = s4_tune_widgets["reset"]
        cv_row2.addWidget(self.btn_stage4_channel_tuning)

        self.lbl_canvas_grid_status = QLabel("Slide view active")
        style_section_header(self.lbl_canvas_grid_status, subtitle=True)
        cv_row2.addWidget(self.lbl_canvas_grid_status)
        canvas_lyt.addWidget(cv_row2_w)
        canvas_lyt.addWidget(self.stage4_channel_tuning_bar)

        right_lyt.addWidget(canvas_card)

        # 2) Spacious QuantitativeProfileWidget + Expand button
        quant_card, quant_lyt = create_section_card(margins=(8, 5, 8, 6), spacing=4)
        quant_hdr = QHBoxLayout()
        quant_hdr.setSpacing(6)
        self.lbl_stage4_profile_banner = QLabel(
            "Select a cluster or cell to inspect marker Z-scores and base-learner votes."
        )
        style_section_header(self.lbl_stage4_profile_banner, subtitle=True)
        self.lbl_stage4_profile_banner.setWordWrap(True)
        quant_hdr.addWidget(self.lbl_stage4_profile_banner, 1)

        self.btn_popout_quant_profile = QPushButton("\u2922 Expand")
        self.btn_popout_quant_profile.setStyleSheet(POPOUT_BUTTON_STYLE)
        self.btn_popout_quant_profile.setMinimumHeight(24)
        self.btn_popout_quant_profile.setToolTip(
            "Open Quantitative Marker & Vote Profile in a resizable pop-up window"
        )
        self.btn_popout_quant_profile.clicked.connect(self._on_open_quant_profile_dialog)
        quant_hdr.addWidget(self.btn_popout_quant_profile)
        quant_lyt.addLayout(quant_hdr)

        self.stage4_quant_profile = QuantitativeProfileWidget(parent=self)
        self.stage4_quant_profile.lbl_profile_title.setVisible(False)
        quant_lyt.addWidget(self.stage4_quant_profile, 1)

        # 3) Concise 2-Row Adjudication Bar + Collapsible Retrain Drawer
        adj_card, adj_lyt = create_section_card(margins=(8, 5, 8, 6), spacing=4)

        quick_row = QHBoxLayout()
        quick_row.setSpacing(5)
        self.lbl_adjudication_target = QLabel("Target: None")
        self.lbl_adjudication_target.setStyleSheet(
            "color: #E0E0E0; font-weight: bold; font-size: 11px; background-color: transparent;"
        )
        self.lbl_adjudication_target.setMinimumWidth(90)
        quick_row.addWidget(self.lbl_adjudication_target, 1)

        self.btn_accept_candidate = QPushButton("Accept")
        self.btn_accept_candidate.setStyleSheet(BUTTON_CTA)
        self.btn_accept_candidate.setMinimumHeight(26)
        self.btn_accept_candidate.clicked.connect(self._on_accept_candidate_clicked)
        quick_row.addWidget(self.btn_accept_candidate)

        self.btn_assign_runner_up = QPushButton("Runner-Up")
        self.btn_assign_runner_up.setStyleSheet(BUTTON_PRIMARY)
        self.btn_assign_runner_up.setMinimumHeight(26)
        self.btn_assign_runner_up.clicked.connect(self._on_assign_runner_up_clicked)
        quick_row.addWidget(self.btn_assign_runner_up)

        self.btn_mark_unassigned = QPushButton("Unassigned")
        self.btn_mark_unassigned.setStyleSheet(BUTTON_DANGER)
        self.btn_mark_unassigned.setMinimumHeight(26)
        self.btn_mark_unassigned.clicked.connect(self._on_mark_unassigned_clicked)
        quick_row.addWidget(self.btn_mark_unassigned)
        adj_lyt.addLayout(quick_row)

        adj_opts_w = QWidget()
        adj_opts_row = _FlowLayout(adj_opts_w, margin=0, h_spacing=8, v_spacing=4)
        self.chk_apply_selected_tiles_only = QCheckBox("Selected Tiles Only")
        self.chk_apply_selected_tiles_only.setChecked(False)
        self.chk_apply_selected_tiles_only.setToolTip(
            "Adjudicate only the multi-selected canvas tiles (outlier split) "
            "instead of the whole cluster"
        )
        self.chk_apply_selected_tiles_only.toggled.connect(
            self._on_selected_tiles_only_toggled
        )
        adj_opts_row.addWidget(self.chk_apply_selected_tiles_only)

        self.chk_auto_advance_review = QCheckBox("Auto-Next")
        self.chk_auto_advance_review.setChecked(True)
        self.chk_auto_advance_review.setToolTip(
            "Automatically advance to the next pending item after adjudicating"
        )
        adj_opts_row.addWidget(self.chk_auto_advance_review)

        self.btn_paint_tiles_mode = QPushButton("Paint Tile")
        self.btn_paint_tiles_mode.setCheckable(True)
        self.btn_paint_tiles_mode.setChecked(False)
        self.btn_paint_tiles_mode.setMinimumHeight(26)
        self.btn_paint_tiles_mode.setStyleSheet(_PAINT_TOGGLE_QSS)
        self.btn_paint_tiles_mode.setToolTip(
            "Click any cell tile on the IRIS canvas to paint it with the selected phenotype"
        )
        self.btn_paint_tiles_mode.toggled.connect(self._on_paint_tiles_mode_toggled)
        adj_opts_row.addWidget(self.btn_paint_tiles_mode)

        self.btn_import_review_log = QPushButton("Import Review Log")
        self.btn_import_review_log.setStyleSheet(BUTTON_SECONDARY)
        self.btn_import_review_log.setMinimumHeight(26)
        self.btn_import_review_log.setToolTip(
            "Import a human adjudication review log CSV and apply reviewed phenotypes"
        )
        self.btn_import_review_log.clicked.connect(self._on_import_review_log_clicked)
        adj_opts_row.addWidget(self.btn_import_review_log)

        self.btn_export_review_log = QPushButton("Export Review Log")
        self.btn_export_review_log.setStyleSheet(BUTTON_SECONDARY)
        self.btn_export_review_log.setMinimumHeight(26)
        self.btn_export_review_log.setToolTip(
            "Export human adjudications to a deterministic review log CSV"
        )
        self.btn_export_review_log.clicked.connect(self._on_export_review_log_clicked)
        adj_opts_row.addWidget(self.btn_export_review_log)
        adj_lyt.addWidget(adj_opts_w)

        assign_row = QHBoxLayout()
        assign_row.setSpacing(5)
        assign_row.addWidget(QLabel("Phenotype:"))
        self.combo_adjudicate_label = QComboBox()
        self.combo_adjudicate_label.setEditable(True)
        self.combo_adjudicate_label.setInsertPolicy(QComboBox.NoInsert)
        self.combo_adjudicate_label.setMinimumWidth(110)
        self.combo_adjudicate_label.setMinimumHeight(26)
        if self.combo_adjudicate_label.lineEdit() is not None:
            self.combo_adjudicate_label.lineEdit().setPlaceholderText(
                "Select or enter phenotype"
            )
        self.combo_adjudicate_label.currentTextChanged.connect(self._on_adjudicate_label_changed)
        assign_row.addWidget(self.combo_adjudicate_label, 1)

        self.btn_apply_review_label = QPushButton("Assign")
        self.btn_apply_review_label.setStyleSheet(BUTTON_PRIMARY)
        self.btn_apply_review_label.setMinimumHeight(26)
        self.btn_apply_review_label.clicked.connect(self._on_apply_review_label_clicked)
        assign_row.addWidget(self.btn_apply_review_label)

        self.btn_retrain_drawer_toggle = QPushButton("Retrain (0) \u25b8")
        self.btn_retrain_drawer_toggle.setCheckable(True)
        self.btn_retrain_drawer_toggle.setChecked(False)
        self.btn_retrain_drawer_toggle.setMinimumHeight(26)
        self.btn_retrain_drawer_toggle.setStyleSheet(
            f"QPushButton {{ background-color: {COLOR_CARD_BG}; color: {COLOR_TEXT_HEADER}; "
            f"font-weight: bold; border: 1px solid {COLOR_CARD_BORDER}; border-radius: 4px; "
            "padding: 4px 8px; } "
            f"QPushButton:hover {{ background-color: {COLOR_INPUT_BG}; color: #FFFFFF; }} "
            f"QPushButton:checked {{ background-color: {COLOR_STUDIO}; color: #FFFFFF; "
            f"border-color: {COLOR_STUDIO_BORDER}; }}"
        )
        self.btn_retrain_drawer_toggle.toggled.connect(self._on_retrain_drawer_toggled)
        assign_row.addWidget(self.btn_retrain_drawer_toggle)

        self.btn_next_to_stage5 = QPushButton("Next: Export \u25b8")
        self.btn_next_to_stage5.setStyleSheet(BUTTON_SECONDARY)
        self.btn_next_to_stage5.setMinimumHeight(26)
        self.btn_next_to_stage5.clicked.connect(lambda: self.show_stage_tab(4))
        assign_row.addWidget(self.btn_next_to_stage5)
        adj_lyt.addLayout(assign_row)

        self.retrain_drawer_container = QWidget()
        self.retrain_drawer_container.setVisible(False)
        drawer_lyt = QVBoxLayout(self.retrain_drawer_container)
        drawer_lyt.setContentsMargins(0, 4, 0, 0)
        drawer_lyt.setSpacing(4)

        self.edit_review_notes = QLineEdit()
        self.edit_review_notes.setMinimumHeight(26)
        self.edit_review_notes.setPlaceholderText(
            "Optional review notes for selected cluster(s) or cell(s)"
        )
        drawer_lyt.addWidget(self.edit_review_notes)

        self.lbl_graduation_telemetry = QLabel(
            "Verified: 0 biological, 0 Unassigned | Graduated pairs: 0 | Dim-class support: 0"
        )
        style_section_header(self.lbl_graduation_telemetry, subtitle=True)
        self.lbl_graduation_telemetry.setWordWrap(True)
        drawer_lyt.addWidget(self.lbl_graduation_telemetry)

        al_btn_row = QHBoxLayout()
        al_btn_row.setSpacing(6)
        self.chk_al_dry_run = QCheckBox("Dry-Run")
        self.chk_al_dry_run.setChecked(False)
        al_btn_row.addWidget(self.chk_al_dry_run)

        self.btn_run_al_retrain = QPushButton("Retrain")
        self.btn_run_al_retrain.setStyleSheet(BUTTON_CTA)
        self.btn_run_al_retrain.setMinimumHeight(28)
        self.btn_run_al_retrain.clicked.connect(self._on_run_al_retrain_clicked)
        al_btn_row.addWidget(self.btn_run_al_retrain, 1)
        drawer_lyt.addLayout(al_btn_row)

        al_prog_row = QHBoxLayout()
        al_prog_row.setSpacing(6)
        self.progress_stage4 = QProgressBar()
        self.progress_stage4.setRange(0, 100)
        self.progress_stage4.setValue(0)
        self.progress_stage4.setVisible(False)
        al_prog_row.addWidget(self.progress_stage4, 1)

        self.lbl_stage4_progress = QLabel("")
        style_section_header(self.lbl_stage4_progress, subtitle=True)
        self.lbl_stage4_progress.setVisible(False)
        al_prog_row.addWidget(self.lbl_stage4_progress)
        drawer_lyt.addLayout(al_prog_row)

        adj_lyt.addWidget(self.retrain_drawer_container)

        self.stage4_right_vsplit = QSplitter(Qt.Vertical)
        self.stage4_right_vsplit.setChildrenCollapsible(False)
        self.stage4_right_vsplit.addWidget(quant_card)
        self.stage4_right_vsplit.addWidget(adj_card)
        self.stage4_right_vsplit.setStretchFactor(0, 6)
        self.stage4_right_vsplit.setStretchFactor(1, 1)
        right_lyt.addWidget(self.stage4_right_vsplit, 1)

        splitter.addWidget(right_pane)
        splitter.setStretchFactor(0, 9)
        splitter.setStretchFactor(1, 16)

        root.addWidget(splitter, 1)
        return tab

    def _build_tab5_convergence(self) -> QWidget:
        tab = QWidget()
        root = QVBoxLayout(tab)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        root.addWidget(
            _make_step_guide_banner(
                "Step 5: Review active-learning convergence across rounds, apply final "
                "phenotypes to IRIS, or export cohort and model files."
            )
        )

        vsplit = QSplitter(Qt.Vertical)

        chart_wrap = QWidget()
        chart_lyt = QVBoxLayout(chart_wrap)
        chart_lyt.setContentsMargins(0, 0, 0, 0)
        self.fig_conv, self.canvas_conv = self._make_canvas_block(chart_lyt)
        vsplit.addWidget(chart_wrap)

        self.table_conv_history = QTableWidget(0, 0)
        self.table_conv_history.setAlternatingRowColors(True)
        self.table_conv_history.setEditTriggers(QAbstractItemView.NoEditTriggers)
        vsplit.addWidget(self.table_conv_history)
        vsplit.setStretchFactor(0, 3)
        vsplit.setStretchFactor(1, 2)
        root.addWidget(vsplit, 1)

        btn_bar = QWidget()
        btn_flow = _FlowLayout(btn_bar, margin=0, h_spacing=6, v_spacing=4)

        self.btn_apply_final = QPushButton("Apply to IRIS")
        self.btn_apply_final.setStyleSheet(BUTTON_CTA)
        self.btn_apply_final.setMinimumHeight(28)
        self.btn_apply_final.clicked.connect(lambda: self.apply_predictions_to_iris())
        btn_flow.addWidget(self.btn_apply_final)

        self.btn_export_csv = QPushButton("Export CSV")
        self.btn_export_csv.setStyleSheet(BUTTON_SECONDARY)
        self.btn_export_csv.setMinimumHeight(28)
        self.btn_export_csv.clicked.connect(self._on_export_csv_clicked)
        btn_flow.addWidget(self.btn_export_csv)

        self.btn_export_h5ad = QPushButton("Save Cohort")
        self.btn_export_h5ad.setStyleSheet(BUTTON_SECONDARY)
        self.btn_export_h5ad.setMinimumHeight(28)
        self.btn_export_h5ad.clicked.connect(self._on_save_cohort_clicked)
        btn_flow.addWidget(self.btn_export_h5ad)

        self.btn_export_bundle = QPushButton("Save Models")
        self.btn_export_bundle.setStyleSheet(BUTTON_SECONDARY)
        self.btn_export_bundle.setMinimumHeight(28)
        self.btn_export_bundle.clicked.connect(self._on_save_bundle_clicked)
        btn_flow.addWidget(self.btn_export_bundle)

        self.btn_tab5_export_review_log = QPushButton("Export Review Log")
        self.btn_tab5_export_review_log.setStyleSheet(BUTTON_SECONDARY)
        self.btn_tab5_export_review_log.setMinimumHeight(28)
        self.btn_tab5_export_review_log.clicked.connect(self._on_export_review_log_clicked)
        btn_flow.addWidget(self.btn_tab5_export_review_log)

        self.btn_tab5_import_review_log = QPushButton("Import Review Log")
        self.btn_tab5_import_review_log.setStyleSheet(BUTTON_SECONDARY)
        self.btn_tab5_import_review_log.setMinimumHeight(28)
        self.btn_tab5_import_review_log.clicked.connect(self._on_import_review_log_clicked)
        btn_flow.addWidget(self.btn_tab5_import_review_log)

        self.btn_conv_figure_studio = QPushButton("Figure Studio")
        self.btn_conv_figure_studio.setStyleSheet(BUTTON_STUDIO)
        self.btn_conv_figure_studio.setMinimumHeight(28)
        self.btn_conv_figure_studio.clicked.connect(self.open_publication_studio)
        btn_flow.addWidget(self.btn_conv_figure_studio)

        root.addWidget(btn_bar)
        return tab

    # Helpers

    def _resolve_df_from_context(self) -> Optional[pd.DataFrame]:
        raw_df: Optional[pd.DataFrame] = None
        if self.host_panel is not None:
            mg = getattr(self.host_panel, "manual_gating", None)
            if mg is not None and hasattr(mg, "get_active_dataframe"):
                cand = mg.get_active_dataframe()
                if cand is not None and not cand.empty:
                    raw_df = cand
        if raw_df is None:
            state = getattr(self.ctx, "state", None) if self.ctx is not None else None
            if state is not None:
                getter = getattr(state, "get_active_df", None)
                if callable(getter):
                    cand = getter()
                    if cand is not None and not cand.empty:
                        raw_df = cand
                if raw_df is None:
                    for attr in ("master_df", "features_df", "current_mapped_df"):
                        cand = getattr(state, attr, None)
                        if cand is not None and not cand.empty:
                            raw_df = cand
                            break
        if (
            raw_df is not None
            and not raw_df.empty
            and self.host_panel is not None
            and hasattr(self.host_panel, "_resolve_scoped_rows_and_df")
        ):
            row_mask, scoped_df, _desc, _resolved = self.host_panel._resolve_scoped_rows_and_df(
                raw_df
            )
            if hasattr(self.host_panel, "_hitl_scoped_row_mask"):
                self.host_panel._hitl_scoped_row_mask = np.asarray(row_mask, dtype=bool)
            return scoped_df
        return raw_df

    def _active_phenotyping_markers(self) -> List[str]:
        markers = [
            m
            for m in self._available_markers
            if _normalize_role_key(self.channel_roles.get(m)) == "phenotyping"
        ]
        if not markers and self.prior_df is not None and not self.prior_df.empty:
            markers = [str(c) for c in self.prior_df.columns]
        if not markers and self._available_markers:
            markers = list(self._available_markers)
        return markers

    def _active_functional_markers(self) -> List[str]:
        return [
            m
            for m in self._available_markers
            if _normalize_role_key(self.channel_roles.get(m)) == "exclude"
        ]

    def _selected_model_names(self) -> List[str]:
        return [m for m in MODEL_NAMES if m in self.chk_models and self.chk_models[m].isChecked()]

    def _on_stage1_min_margin_changed(self, val: float) -> None:
        if self._syncing_sim_margin or not hasattr(self, "spin_prior_sim_margin"):
            return
        self._syncing_sim_margin = True
        try:
            self.spin_prior_sim_margin.blockSignals(True)
            self.spin_prior_sim_margin.setValue(float(val))
            self.spin_prior_sim_margin.blockSignals(False)
        finally:
            self._syncing_sim_margin = False

    def _on_prior_sim_margin_changed(self, val: float) -> None:
        if self._syncing_sim_margin or not hasattr(self, "spin_min_margin"):
            return
        self._syncing_sim_margin = True
        try:
            self.spin_min_margin.blockSignals(True)
            self.spin_min_margin.setValue(float(val))
            self.spin_min_margin.blockSignals(False)
        finally:
            self._syncing_sim_margin = False

    def _on_cv_group_user_changed(self, _idx: int = 0) -> None:
        self._user_selected_cv_group = True

    def _on_input_transformed_user_toggled(self, _checked: bool = False) -> None:
        self._user_toggled_input_transformed = True

    def _refresh_cv_group_and_scale_controls(
        self,
        df: Optional[pd.DataFrame],
        *,
        is_new_cohort: bool = False,
    ) -> None:
        """Populate CV group column options and sync input scale flag from *df*."""
        if is_new_cohort:
            self._user_selected_cv_group = False
            self._user_toggled_input_transformed = False

        if hasattr(self, "combo_cv_group_col"):
            prev_txt = (
                self.combo_cv_group_col.currentText().strip()
                if self._user_selected_cv_group
                else ""
            )
            self.combo_cv_group_col.blockSignals(True)
            try:
                self.combo_cv_group_col.clear()
                self.combo_cv_group_col.addItem(_CV_GROUP_NONE_LABEL, None)
                auto_match: Optional[str] = None
                if df is not None and not df.empty:
                    for cand in _CV_GROUP_AUTO_CANDIDATES:
                        if cand in df.columns:
                            self.combo_cv_group_col.addItem(cand, cand)
                            if auto_match is None:
                                non_empty = (
                                    df[cand]
                                    .dropna()
                                    .astype(str)
                                    .str.strip()
                                    .str.lower()
                                )
                                if bool(
                                    (~non_empty.isin(("", "nan", "none", "<na>", "null"))).any()
                                ):
                                    auto_match = cand
                    rep_cols = (getattr(df, "attrs", None) or {}).get(
                        "replicate_metadata_cols", ()
                    )
                    for rc in rep_cols or ():
                        rc_s = str(rc).strip()
                        if (
                            rc_s
                            and rc_s != GROUP_COL
                            and rc_s in df.columns
                            and self.combo_cv_group_col.findText(rc_s) == -1
                        ):
                            self.combo_cv_group_col.addItem(rc_s, rc_s)

                    if prev_txt == _CV_GROUP_NONE_LABEL:
                        self.combo_cv_group_col.setCurrentText(_CV_GROUP_NONE_LABEL)
                    elif prev_txt and prev_txt in df.columns:
                        if self.combo_cv_group_col.findText(prev_txt) == -1:
                            self.combo_cv_group_col.addItem(prev_txt, prev_txt)
                        self.combo_cv_group_col.setCurrentText(prev_txt)
                    elif auto_match is not None:
                        self.combo_cv_group_col.setCurrentText(auto_match)
                    else:
                        self.combo_cv_group_col.setCurrentText(_CV_GROUP_NONE_LABEL)
                else:
                    self.combo_cv_group_col.setCurrentText(_CV_GROUP_NONE_LABEL)
            finally:
                self.combo_cv_group_col.blockSignals(False)

        if (
            hasattr(self, "chk_input_transformed")
            and not self._user_toggled_input_transformed
            and df is not None
        ):
            attrs = getattr(df, "attrs", None) or {}
            scale_attr = str(attrs.get("intensity_scale") or "").strip().lower()
            is_pre = bool(attrs.get("input_already_transformed", False)) or scale_attr in (
                "arcsinh",
                "asinh",
                "log1p",
                "log10",
                "log",
                "zscore",
                "z-score",
                "z_score",
                "standardized",
                "transformed",
            )
            is_raw = scale_attr in ("raw_linear", "raw", "linear")
            if is_pre or is_raw:
                self.chk_input_transformed.blockSignals(True)
                self.chk_input_transformed.setChecked(bool(is_pre))
                self.chk_input_transformed.blockSignals(False)

    def _build_config(self, *, use_stage3_margin: bool = False) -> HITLEnsembleConfig:
        sel_models = tuple(self._selected_model_names() or list(_DEFAULT_MODEL_NAMES))
        sim_margin = (
            float(self.spin_prior_sim_margin.value())
            if (use_stage3_margin and hasattr(self, "spin_prior_sim_margin"))
            else float(self.spin_min_margin.value())
        )
        cv_txt = (
            self.combo_cv_group_col.currentText().strip()
            if hasattr(self, "combo_cv_group_col")
            else ""
        )
        cv_group_col = (
            None if (not cv_txt or cv_txt == _CV_GROUP_NONE_LABEL) else cv_txt
        )
        input_transformed = (
            bool(self.chk_input_transformed.isChecked())
            if hasattr(self, "chk_input_transformed")
            else False
        )
        max_jsd = (
            float(self.spin_max_jsd.value())
            if hasattr(self, "spin_max_jsd")
            else MAX_EPISTEMIC_JSD
        )
        return HITLEnsembleConfig(
            include_morphology=bool(self.chk_stage1_morph.isChecked()),
            enable_eb_alignment=bool(self.chk_eb_align.isChecked()),
            model_names=sel_models,
            arcsinh_cofactor=float(self.spin_cofactor.value()),
            input_already_transformed=input_transformed,
            spillover_quantile=float(self.spin_spillover_q.value()),
            min_similarity_margin=sim_margin,
            cosine_sim_top_percentile=int(self.spin_top_pct.value()),
            min_cells_per_type=int(self.spin_min_seeds.value()),
            cv_group_col=cv_group_col,
            imbalance_strategy=str(
                self.combo_imbalance.currentData() or self.combo_imbalance.currentText()
            ),
            random_search_n_iter=int(self.spin_random_iter.value()),
            optuna_n_trials=int(self.spin_optuna_trials.value()),
            ensemble_agreement_threshold=float(self.spin_agree_thresh.value()),
            min_prediction_probability=float(self.spin_min_prob.value()),
            min_top2_prob_margin=float(self.spin_top2_margin.value()),
            max_epistemic_jsd=max_jsd,
            pan_negative_ratio_threshold=float(self.spin_pan_neg_ratio.value()),
            conflict_violation_threshold=float(self.spin_conflict_thresh.value()),
            unanimous_prior_tie_relief=bool(self.chk_unanimous_relief.isChecked()),
            auto_assign_pan_negative=bool(self.chk_auto_pan_neg.isChecked()),
        )

    def _update_header_status(self, note: Optional[str] = None, *, is_error: bool = False) -> None:
        summary = self.get_session_summary()
        txt = (
            f"{summary['n_cells']:,} cells | "
            f"{summary['n_phenotypes']} types x {summary['n_phenotyping_markers']} markers | "
            f"Seeds: {summary['n_seeds']:,} | Rd {summary['round']} | "
            f"HIGH: {summary['n_high']:,} | Pending: {summary['n_pending_low']:,}"
        )
        if note:
            txt = f"{txt} | {note}"
        self.lbl_header_status.setText(txt)
        color = COLOR_DANGER if is_error else COLOR_TEXT_HEADER
        self.lbl_header_status.setStyleSheet(
            f"color: {color}; font-size: 11px; font-weight: bold; background-color: transparent;"
        )

    def _sync_patch_provider_counts(self) -> None:
        """Pass expected per-sample cell counts to DiskBackedFOVPatchProvider."""
        df = (
            self.df_working
            if self.df_working is not None and not self.df_working.empty
            else self.raw_df
        )
        if df is None or df.empty:
            self._patch_provider.set_expected_sample_cell_counts({})
            return
        counts: Dict[str, int] = {}
        for col in _SAMPLE_COL_CANDIDATES:
            if col in df.columns:
                vc = df[col].dropna().astype(str).value_counts()
                counts = {str(k).strip(): int(v) for k, v in vc.items() if str(k).strip()}
                if counts:
                    break
        if not counts:
            state = getattr(self.ctx, "state", None) if self.ctx is not None else None
            cur_sample = getattr(state, "current_sample_name", None) if state is not None else None
            if cur_sample:
                counts = {str(cur_sample).strip(): int(len(df))}
        self._patch_provider.set_expected_sample_cell_counts(counts)

    def _is_stage_completed(self, stage_idx: int) -> bool:
        if stage_idx == 0:
            return self.stage1_res is not None
        if stage_idx == 1:
            return self.stage2_res is not None
        if stage_idx == 2:
            return self.stage3_res is not None or (
                self.df_working is not None and not self.df_working.empty
            )
        if stage_idx == 3:
            return self.review_round > 0 or self._verified_total_count > 0
        if stage_idx == 4:
            return bool(self._predictions_applied_once)
        return False

    def _sync_stepper_buttons(self, active_idx: Optional[int] = None) -> None:
        if not hasattr(self, "step_buttons") or not self.step_buttons:
            return
        cur = self.tabs.currentIndex() if active_idx is None else int(active_idx)
        for idx, btn in enumerate(self.step_buttons):
            is_active = idx == cur
            is_done = self._is_stage_completed(idx)
            btn.blockSignals(True)
            btn.setChecked(is_active)
            btn.blockSignals(False)
            if is_active:
                btn.setStyleSheet(_STEPPER_ACTIVE_QSS)
                btn.setProperty("stepState", "active")
            elif is_done:
                btn.setStyleSheet(_STEPPER_COMPLETED_QSS)
                btn.setProperty("stepState", "completed")
            else:
                btn.setStyleSheet(_STEPPER_PENDING_QSS)
                btn.setProperty("stepState", "pending")

    def _on_compact_view_toggled(self, checked: bool) -> None:
        """Toggle compact ~680x780 side-by-side layout vs full 1320x840 studio layout."""
        screen = self.screen() or QApplication.primaryScreen()
        avail = screen.availableGeometry() if screen is not None else None
        if checked:
            if self.width() >= 900:
                self._normal_size = (int(self.width()), int(self.height()))
            self._normal_pos = self.pos()
            target_w, target_h = 680, 780
            if avail is not None:
                target_h = min(target_h, max(560, int(avail.height()) - 36))
            self.resize(target_w, target_h)
            if avail is not None:
                ref_win = self.parentWidget()
                if ref_win is not None and ref_win.isVisible():
                    ref_geo = ref_win.frameGeometry()
                    x = min(ref_geo.right() + 8, avail.right() - target_w)
                    if x < avail.left():
                        x = avail.right() - target_w
                    y = max(avail.top() + 20, min(ref_geo.top(), avail.bottom() - target_h))
                else:
                    x = avail.right() - target_w - 16
                    y = avail.top() + 28
                self.move(max(avail.left(), int(x)), max(avail.top(), int(y)))
        else:
            restore_w, restore_h = (1320, 840)
            self.resize(restore_w, restore_h)
            if self._normal_pos is not None:
                nx, ny = int(self._normal_pos.x()), int(self._normal_pos.y())
                if avail is not None:
                    nx = max(avail.left(), min(nx, max(avail.left(), avail.right() - restore_w)))
                    ny = max(avail.top(), min(ny, max(avail.top(), avail.bottom() - restore_h)))
                self.move(nx, ny)

    def _prune_finished_worker(self, target_worker: Any) -> None:
        if target_worker is None:
            return
        self._active_studio_workers = [
            (w, cb) for w, cb in self._active_studio_workers if w is not target_worker
        ]

    def _run_background_or_sync(
        self,
        fn: Callable[[], Any],
        on_done: Callable[[Any], None],
        on_error: Callable[[Exception], None],
        *,
        error_title: str,
        error_prefix: str,
    ) -> None:
        if (
            self.host_panel is not None
            and getattr(self.host_panel, "_should_run_async", None) is not None
            and self.host_panel._should_run_async()
            and hasattr(self.host_panel, "_dispatch_heavy_task")
        ):
            worker_ref: List[Any] = [None]

            def _safe_done(res: Any) -> None:
                self._prune_finished_worker(worker_ref[0])
                if getattr(self, "_closing", False):
                    return
                on_done(res)

            def _safe_error(exc: Exception) -> None:
                self._prune_finished_worker(worker_ref[0])
                if getattr(self, "_closing", False):
                    return
                on_error(exc)

            prev_worker = getattr(self.host_panel, "_active_worker", None)
            self.host_panel._dispatch_heavy_task(
                fn,
                on_done=_safe_done,
                on_error=_safe_error,
                error_title=error_title,
                error_prefix=error_prefix,
            )
            new_worker = getattr(self.host_panel, "_active_worker", None)
            if new_worker is not None and new_worker is not prev_worker:
                worker_ref[0] = new_worker
                self._active_studio_workers.append((new_worker, _safe_done))
            return
        try:
            res = fn()
        except Exception as exc:
            if not getattr(self, "_closing", False):
                on_error(exc)
            return
        if not getattr(self, "_closing", False):
            on_done(res)

    def _populate_channel_roles_table(self) -> None:
        self.table_channel_roles.blockSignals(True)
        self._role_combos.clear()
        try:
            self.table_channel_roles.setRowCount(len(self._available_markers))
            for row_idx, marker in enumerate(self._available_markers):
                item_m = QTableWidgetItem(marker)
                item_m.setFlags(Qt.ItemIsSelectable | Qt.ItemIsEnabled)
                self.table_channel_roles.setItem(row_idx, 0, item_m)

                combo = QComboBox()
                combo.addItems(list(_ROLE_DISPLAY_TO_KEY.keys()))
                role_key = _normalize_role_key(self.channel_roles.get(marker, "phenotyping"))
                combo.setCurrentText(_ROLE_KEY_TO_DISPLAY.get(role_key, "Phenotyping"))
                combo.currentTextChanged.connect(
                    lambda text, m=marker: self._on_channel_role_changed(m, text)
                )
                self.table_channel_roles.setCellWidget(row_idx, 1, combo)
                self._role_combos[marker] = combo
        finally:
            self.table_channel_roles.blockSignals(False)

    def _on_channel_role_changed(self, marker: str, display_role: str) -> None:
        role_key = _normalize_role_key(_ROLE_DISPLAY_TO_KEY.get(display_role, display_role))
        self.channel_roles[marker] = role_key
        pheno = self._active_phenotyping_markers()
        cur_prior = self.prior_widget.get_prior()
        self.prior_widget.set_prior(cur_prior, all_markers=pheno)
        self.prior_df = self.prior_widget.get_prior()
        if self.channel_roles_dialog is not None and self.channel_roles_dialog.isVisible():
            dlg_combo = self.channel_roles_dialog._row_combos.get(marker)
            self.channel_roles_dialog._roles[marker] = role_key
            if dlg_combo is not None:
                dlg_combo.blockSignals(True)
                dlg_combo.setCurrentText(_ROLE_KEY_TO_DISPLAY.get(role_key, "Phenotyping"))
                dlg_combo.blockSignals(False)
            self.channel_roles_dialog._update_counts_label()
            self.channel_roles_dialog._apply_filters()
        self._refresh_stage2_gallery_selectors()
        self._update_header_status()

    def _on_open_channel_roles_dialog(self) -> ChannelRolesDialog:
        """Open the pop-up Channel Roles Manager synchronized two-way with Stage 1."""
        if self.channel_roles_dialog is not None:
            try:
                self.channel_roles_dialog.close()
            except Exception:
                pass
        roles_snapshot = {
            m: _normalize_role_key(self.channel_roles.get(m, "phenotyping"))
            for m in self._available_markers
        }
        for k, v in self.channel_roles.items():
            roles_snapshot.setdefault(k, _normalize_role_key(v))

        def _auto_detect(ms: Sequence[str]) -> Dict[str, str]:
            return {
                k: _normalize_role_key(v)
                for k, v in classify_default_channel_roles(ms).items()
            }

        dlg = ChannelRolesDialog(roles_snapshot, auto_detect_fn=_auto_detect, parent=self)
        dlg.rolesChanged.connect(self._on_roles_dialog_applied)
        self.channel_roles_dialog = dlg
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()
        return dlg

    def _on_roles_dialog_applied(self, edited_roles: Mapping[str, str]) -> None:
        if not isinstance(edited_roles, Mapping):
            return
        for marker, role_val in edited_roles.items():
            self.channel_roles[str(marker)] = _normalize_role_key(role_val)
        self._populate_channel_roles_table()
        pheno = self._active_phenotyping_markers()
        cur_prior = self.prior_widget.get_prior()
        self.prior_widget.set_prior(cur_prior, all_markers=pheno)
        self.prior_df = self.prior_widget.get_prior()
        if self.prior_matrix_dialog is not None and self.prior_matrix_dialog.isVisible():
            self._syncing_prior_dialog = True
            try:
                self.prior_matrix_dialog._available_markers = list(pheno)
                self.prior_matrix_dialog.matrix_widget.set_prior(
                    self.prior_df, all_markers=pheno
                )
            finally:
                self._syncing_prior_dialog = False
        self._refresh_stage2_gallery_selectors()
        self._update_header_status("Updated channel roles")

    def _on_open_prior_matrix_dialog(self) -> PriorMarkerMatrixDialog:
        """Open the pop-up Prior Marker Knowledge Matrix editor synced two-way."""
        if self.prior_matrix_dialog is not None:
            try:
                self.prior_matrix_dialog.close()
            except Exception:
                pass
        pheno = self._active_phenotyping_markers()
        dlg = PriorMarkerMatrixDialog(
            self.prior_widget.get_prior(),
            pheno,
            auto_populate_fn=lambda: build_prior_from_rules([], self._active_phenotyping_markers()),
            seed_gating_fn=self._build_prior_df_from_rules,
            parent=self,
        )
        dlg.matrixChanged.connect(self._sync_prior_from_dialog)
        dlg.matrixApplied.connect(self._sync_prior_from_dialog)
        self.prior_matrix_dialog = dlg
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()
        return dlg

    def _sync_prior_from_dialog(self, updated_df: pd.DataFrame) -> None:
        if self._syncing_prior_dialog or not isinstance(updated_df, pd.DataFrame):
            return
        self._syncing_prior_dialog = True
        try:
            pheno = self._active_phenotyping_markers()
            self.prior_widget.set_prior(updated_df, all_markers=pheno or list(updated_df.columns))
            self.prior_df = self.prior_widget.get_prior()
            self._refresh_adjudicate_label_combo()
            self._refresh_stage2_gallery_selectors()
            self._update_header_status("Updated prior matrix")
        finally:
            self._syncing_prior_dialog = False

    def _on_prior_changed(self) -> None:
        self.prior_df = self.prior_widget.get_prior()
        self._refresh_adjudicate_label_combo()
        self._refresh_stage2_gallery_selectors()
        self._update_header_status()
        if (
            not self._syncing_prior_dialog
            and self.prior_matrix_dialog is not None
            and self.prior_matrix_dialog.isVisible()
        ):
            self._syncing_prior_dialog = True
            try:
                pheno = self._active_phenotyping_markers()
                self.prior_matrix_dialog.matrix_widget.blockSignals(True)
                self.prior_matrix_dialog.matrix_widget.set_prior(
                    self.prior_df, all_markers=pheno
                )
            finally:
                self.prior_matrix_dialog.matrix_widget.blockSignals(False)
                self._syncing_prior_dialog = False

    # Public API

    def show_stage_tab(self, stage_index: int) -> None:
        """Switch to the requested 0-based stage tab and sync stepper visual states."""
        idx = max(0, min(int(stage_index), self.tabs.count() - 1))
        self.tabs.setCurrentIndex(idx)
        self._sync_stepper_buttons(idx)

    def refresh_from_iris(self, df: Optional[pd.DataFrame] = None) -> None:
        """Sync cohort table, markers, and gating prior from IRIS or *df*."""
        self._patch_provider.set_host_panel(self.host_panel)
        self.canvas_grid_ctrl.set_ctx(self.ctx)

        resolved = df if df is not None else self._resolve_df_from_context()
        if resolved is None or resolved.empty:
            self.raw_df = None
            self._raw_cohort_df = None
            self._available_markers = []
            self.channel_roles = {}
            self._populate_channel_roles_table()
            self.prior_widget.set_prior(self.prior_df)
            self._refresh_cv_group_and_scale_controls(None)
            self._sync_patch_provider_counts()
            self._refresh_stage2_gallery_selectors()
            self._update_header_status("No cell table loaded")
            self._emit_review_state()
            return

        self.raw_df = resolved.copy()
        self.raw_df.attrs = dict(getattr(resolved, "attrs", {}) or {})
        self._raw_cohort_df = resolved.copy()
        self._raw_cohort_df.attrs = dict(getattr(resolved, "attrs", {}) or {})
        self._refresh_cv_group_and_scale_controls(self.raw_df)
        self._available_markers = detect_available_markers(self.raw_df)
        self._patch_provider.set_default_channel_names(self._available_markers)
        self._sync_patch_provider_counts()
        defaults = classify_default_channel_roles(self._available_markers)
        # Preserve existing user role overrides where markers still exist
        new_roles = {
            m: _normalize_role_key(self.channel_roles.get(m, defaults[m]))
            for m in self._available_markers
        }
        if self.prior_df is not None and not self.prior_df.empty:
            for m in self.prior_df.columns:
                if str(m) in new_roles:
                    new_roles[str(m)] = "phenotyping"
        self.channel_roles = new_roles
        self._populate_channel_roles_table()

        pheno = self._active_phenotyping_markers()
        if self.prior_df is None or self.prior_df.empty:
            self.seed_prior_from_gating()
        else:
            self.prior_widget.set_prior(self.prior_df, all_markers=pheno)
            self.prior_df = self.prior_widget.get_prior()

        self._refresh_adjudicate_label_combo()
        self._refresh_stage2_gallery_selectors()
        if (
            self.df_working is not None
            and not self.df_working.empty
            and not self._all_clusters
            and not self._all_filtered_queue_indices
        ):
            self._refresh_review_filters_and_queue()
        self._sync_stepper_buttons()
        self._update_header_status("Synced cohort")
        self._emit_review_state()

    def set_cohort_dataframe(self, df: Optional[pd.DataFrame]) -> None:
        """Load an in-memory single-cell cohort DataFrame and retain an unmodified raw copy."""
        if df is None or df.empty:
            self.adata = None
            self.stage1_res = None
            self.stage2_res = None
            self.stage3_res = None
            self.df_working = None
            self._invalidate_stage4_caches()
            self.convergence_df = pd.DataFrame()
            self.review_round = 0
            self.refresh_from_iris(None)
            return
        self._apply_loaded_cohort_data(
            df,
            None,
            status_label="Loaded cohort table",
            log_source="DataFrame",
            raw_cohort_df=df,
        )

    def _apply_loaded_cohort_data(
        self,
        df_loaded: pd.DataFrame,
        adata_loaded: Optional[Any],
        *,
        status_label: str,
        log_source: str,
        raw_cohort_df: Optional[pd.DataFrame] = None,
    ) -> None:
        self.adata = adata_loaded
        self.raw_df = df_loaded.copy()
        self.raw_df.attrs = dict(getattr(df_loaded, "attrs", {}) or {})
        if raw_cohort_df is not None:
            self._raw_cohort_df = raw_cohort_df.copy()
            self._raw_cohort_df.attrs = dict(getattr(raw_cohort_df, "attrs", {}) or {})
        elif adata_loaded is None:
            self._raw_cohort_df = df_loaded.copy()
            self._raw_cohort_df.attrs = dict(getattr(df_loaded, "attrs", {}) or {})
        else:
            self._raw_cohort_df = None
        self._refresh_cv_group_and_scale_controls(self.raw_df, is_new_cohort=True)
        self.stage1_res = None
        self.stage2_res = None
        self.stage3_res = None
        self.df_working = None
        self._invalidate_stage4_caches()
        self.convergence_df = pd.DataFrame()
        self.review_round = 0
        self._predictions_applied_once = False

        self._available_markers = detect_available_markers(self.raw_df)
        self._patch_provider.set_default_channel_names(self._available_markers)
        self._sync_patch_provider_counts()
        self.channel_roles = {
            m: _normalize_role_key(r)
            for m, r in classify_default_channel_roles(self._available_markers).items()
        }

        if adata_loaded is not None:
            if "used_for_phenotyping" in adata_loaded.var.columns:
                for m in adata_loaded.var_names:
                    ms = str(m)
                    if ms in self.channel_roles:
                        used = bool(adata_loaded.var.loc[m, "used_for_phenotyping"])
                        self.channel_roles[ms] = "phenotyping" if used else "exclude"
            pm = adata_loaded.uns.get("prior_matrix")
            if isinstance(pm, dict) and "values" in pm:
                p_df = pd.DataFrame(
                    np.asarray(pm["values"], dtype=np.float64),
                    index=pd.Index([str(c) for c in pm["cell_types"]], name="CellTypes"),
                    columns=[str(m) for m in pm["markers"]],
                )
                self.prior_df = p_df

        self._populate_channel_roles_table()
        pheno = self._active_phenotyping_markers()
        if self.prior_df is not None and not self.prior_df.empty:
            self.prior_widget.set_prior(self.prior_df, all_markers=pheno)
            self.prior_df = self.prior_widget.get_prior()
        else:
            self.seed_prior_from_gating()

        if "ensemble_label" in self.raw_df.columns and "confidence_level" in self.raw_df.columns:
            self.df_working = initialize_review_table(
                self.raw_df,
                self.raw_df if "review_status" in self.raw_df.columns else None,
                auto_assign_pan_negative=bool(self.chk_auto_pan_neg.isChecked()),
                config=self._build_config(),
            )
            if "review_status" in self.raw_df.columns:
                self.df_working["review_status"] = self.raw_df["review_status"].to_numpy()
            self._invalidate_stage4_caches()
            if adata_loaded is not None and "active_learning" in adata_loaded.uns:
                self.review_round = int(adata_loaded.uns["active_learning"].get("round", 0))
            self._sync_patch_provider_counts()
            self._record_convergence_snapshot(self.df_working, round_num=self.review_round)
            self._refresh_review_filters_and_queue()
            self._render_tab5_convergence()

        self._refresh_adjudicate_label_combo()
        self._refresh_stage2_gallery_selectors()
        self._sync_stepper_buttons()
        self._update_header_status(status_label)
        self._emit_review_state()
        iris_log(
            "IRIS-Phenotyper",
            "HITL Ensemble",
            f"Loaded cohort {log_source} ({len(self.raw_df):,} cells).",
        )

    def load_cohort_file(
        self, path: Union[str, Path, Sequence[Union[str, Path]]]
    ) -> None:
        """Load one or multiple external cohort tables (.h5ad, .xlsx, .csv, .tsv, .parquet)."""
        if not isinstance(path, (str, Path)):
            paths = [p for p in path if str(p).strip()]
            if len(paths) > 1:
                self.load_cohort_files(paths)
                return
            if not paths:
                return
            path = paths[0]
        df_loaded, adata_loaded = load_external_cohort_table(path)
        self._apply_loaded_cohort_data(
            df_loaded,
            adata_loaded,
            status_label=f"Loaded {Path(path).name}",
            log_source=str(path),
            raw_cohort_df=df_loaded if adata_loaded is None else None,
        )

    def load_cohort_files(self, paths: Sequence[Union[str, Path]]) -> None:
        """Load one or multiple TMA block cohort tables into a unified single-cell cohort."""
        clean_paths = [Path(p) for p in paths if str(p).strip()]
        if not clean_paths:
            return
        if len(clean_paths) == 1:
            self.load_cohort_file(clean_paths[0])
            return
        if all(p.suffix.lower() != ".h5ad" for p in clean_paths):
            raw_frames: List[pd.DataFrame] = []
            block_map: Dict[str, pd.DataFrame] = {}
            seen_bids: set[str] = set()
            for idx, p_obj in enumerate(clean_paths):
                rdf, _ = load_external_cohort_table(p_obj)
                bid = _infer_block_id_from_path(p_obj, idx)
                if bid in seen_bids:
                    bid = f"Block_{idx + 1}"
                seen_bids.add(bid)
                raw_frames.append(rdf)
                block_map[bid] = rdf
            raw_concat: Optional[pd.DataFrame] = pd.concat(raw_frames, ignore_index=True)
            df_loaded = load_multiblock_cohort_tables(block_map)
        else:
            raw_concat = None
            df_loaded = load_multiblock_cohort_tables(clean_paths)
        names_txt = ", ".join(p.name for p in clean_paths[:3])
        if len(clean_paths) > 3:
            names_txt += f" (+{len(clean_paths) - 3} more)"
        self._apply_loaded_cohort_data(
            df_loaded,
            None,
            status_label=f"Loaded {len(clean_paths)} workbooks ({names_txt})",
            log_source=f"[{names_txt}]",
            raw_cohort_df=raw_concat,
        )

    def load_results_from_panel(
        self,
        *,
        stage1_res: Optional[Stage1Result] = None,
        stage2_res: Optional[Stage2Result] = None,
        stage3_res: Optional[Stage3Result] = None,
        df_working: Optional[pd.DataFrame] = None,
        review_round: Optional[int] = None,
    ) -> None:
        """Synchronize stage results computed externally (e.g., quick dock pipeline)."""
        if stage1_res is not None:
            self._on_stage1_done(stage1_res)
        if stage2_res is not None:
            self._on_stage2_done(stage2_res)
        if stage3_res is not None:
            self._on_stage3_done(stage3_res)
        if df_working is not None and not df_working.empty:
            self.df_working = df_working.copy()
            self._invalidate_stage4_caches()
            self._sync_patch_provider_counts()
            self._refresh_review_filters_and_queue()
            self._refresh_adjudicate_label_combo()
        if review_round is not None and int(review_round) != int(self.review_round):
            self.review_round = int(review_round)
            self._invalidate_stage4_caches()
        self._sync_stepper_buttons()
        self._emit_review_state()

    def load_prior_file(self, path: Union[str, Path]) -> None:
        """Load a prior marker matrix (.xlsx or .csv) and align to cohort markers."""
        loaded = load_prior_marker_info(path)
        if self.raw_df is not None and not self.raw_df.empty:
            avail = set(self._available_markers)
            matched = [str(m) for m in loaded.columns if str(m) in avail]
            if matched:
                matched_set = set(matched)
                for m in self._available_markers:
                    if m in matched_set:
                        self.channel_roles[m] = "phenotyping"
                    elif _normalize_role_key(self.channel_roles.get(m)) == "phenotyping":
                        self.channel_roles[m] = "functional_state"
                self._populate_channel_roles_table()
            pheno = self._active_phenotyping_markers()
            self.prior_widget.set_prior(loaded, all_markers=pheno or list(loaded.columns))
        else:
            self.prior_widget.set_prior(loaded)
        self.prior_df = self.prior_widget.get_prior()
        self._refresh_adjudicate_label_combo()
        self._refresh_stage2_gallery_selectors()
        self._update_header_status(f"Loaded prior {Path(path).name}")
        iris_log("IRIS-Phenotyper", "HITL Ensemble", f"Loaded prior matrix from {path}.")

    def _build_prior_df_from_rules(self) -> Optional[pd.DataFrame]:
        rules_src: Any = []
        if self.host_panel is not None:
            mg = getattr(self.host_panel, "manual_gating", None)
            if mg is not None and hasattr(mg, "hierarchy_root"):
                nodes = [
                    n
                    for n in mg.hierarchy_root.get_all_nodes()
                    if n.parent is not None and getattr(n, "markers", ())
                ]
                if nodes:
                    rules_src = mg.hierarchy_root
            if not rules_src and getattr(self.host_panel, "_astir_yaml_panel", None) is not None:
                rules_src = self.host_panel._astir_yaml_panel

        pheno = self._active_phenotyping_markers()
        if not pheno:
            return pd.DataFrame()
        return build_prior_from_rules(rules_src, pheno)

    def seed_prior_from_gating(self) -> Optional[pd.DataFrame]:
        """Build or refresh the prior matrix from IRIS gating hierarchy rules or prototypes."""
        prior = self._build_prior_df_from_rules()
        if prior is None or prior.empty:
            self.prior_df = pd.DataFrame()
            self.prior_widget.set_prior(self.prior_df)
            return self.prior_df

        pheno = self._active_phenotyping_markers()
        self.prior_df = prior
        self.prior_widget.set_prior(prior, all_markers=pheno)
        self._refresh_adjudicate_label_combo()
        self._refresh_stage2_gallery_selectors()
        self._update_header_status("Populated prior from gating/prototypes")
        iris_log(
            "IRIS-Phenotyper",
            "HITL Ensemble",
            f"Populated prior matrix ({len(prior)} phenotypes x {len(prior.columns)} markers).",
        )
        return self.prior_df

    def load_models_from_dir(self, path: Union[str, Path]) -> None:
        """Load a saved Stage 2 model bundle from *path*."""
        stage2_res = load_model_bundle(path)
        self.stage2_res = stage2_res

        self.combo_stage2_mode.blockSignals(True)
        self.combo_stage2_mode.setCurrentText(_KEY_TO_MODE_LABEL["loaded"])
        self.combo_stage2_mode.blockSignals(False)
        self._on_stage2_mode_changed()

        loaded_names = set(stage2_res.models.keys())
        for mname, chk in self.chk_models.items():
            chk.setChecked(mname in loaded_names)
        self.chk_stage2_morph.setChecked(bool(stage2_res.include_morphology))

        self._on_stage2_done(stage2_res)
        self._update_header_status(f"Loaded bundle from {Path(path).name}")
        iris_log("IRIS-Phenotyper", "HITL Ensemble", f"Loaded model bundle from {path}.")

    def run_quick_pipeline(
        self,
        *,
        mode: str = "optuna",
        target_col: str = "HITL_Ensemble_CellType",
        include_morphology: bool = True,
        enable_eb_alignment: bool = True,
        bundle_dir: Optional[str] = None,
    ) -> None:
        """Run Stages 1 -> 2 -> 3 end-to-end and apply predictions to IRIS."""
        if self.raw_df is None or self.raw_df.empty:
            self.refresh_from_iris()
        if self.raw_df is None or self.raw_df.empty:
            raise ValueError("No cell DataFrame is loaded for HITL ensemble phenotyping.")

        self.chk_stage1_morph.setChecked(bool(include_morphology))
        self.chk_stage2_morph.setChecked(bool(include_morphology))
        self.chk_eb_align.setChecked(bool(enable_eb_alignment))
        if target_col:
            self.txt_target_col.setText(str(target_col).strip())
        if mode in _KEY_TO_MODE_LABEL:
            self.combo_stage2_mode.setCurrentText(_KEY_TO_MODE_LABEL[mode])

        prior_cur = self.prior_widget.get_prior()
        if prior_cur.empty:
            self.seed_prior_from_gating()
            prior_cur = self.prior_widget.get_prior()
        self.prior_df = prior_cur

        cfg = self._build_config()
        raw_snapshot = self.raw_df.copy()
        func_markers = self._active_functional_markers()
        eff_mode = str(mode or "optuna")
        selected_models = list(cfg.model_names)

        self._set_busy(True, "Running HITL quick pipeline (Stages 1-3)...")

        def _compute() -> Tuple[Stage1Result, Stage2Result, Stage3Result]:
            s1 = run_stage1_seed_selection(
                raw_snapshot,
                prior_cur,
                config=cfg,
                enable_eb_alignment=cfg.enable_eb_alignment,
                functional_markers=func_markers,
                build_adata=True,
            )
            if eff_mode == "loaded" or bundle_dir:
                if not bundle_dir:
                    raise ValueError("bundle_dir must be provided when mode='loaded'.")
                s2 = load_model_bundle(bundle_dir, model_names=None)
            else:
                hc_df = s1.df_eb[s1.df_eb["is_high_confidence"].fillna(False)].copy()
                s2 = train_stage2_models(
                    hc_df,
                    prior=prior_cur,
                    df_full=s1.df_eb,
                    cal_thresh_df=resolve_stage2_cal_thresh_df(
                        s1.df_eb, s1.cal_thresh_df, config=cfg
                    ),
                    markers=s1.phenotyping_markers,
                    model_names=selected_models,
                    mode=eff_mode,
                    run_outer_cv=False,
                    config=cfg,
                    progress_callback=lambda m, p, f: self.stage2Progress.emit(
                        str(m), str(p), float(f)
                    ),
                )
            s3 = run_stage3_ensemble(
                s1.df_eb,
                s2,
                cal_thresh_df=s1.cal_thresh_df,
                prior=prior_cur,
                scores_df=s1.scores_df,
                model_names=list(s2.models.keys()),
                config=cfg,
                adata=s1.adata,
                compute_evaluations=True,
            )
            return s1, s2, s3

        def _on_done(res: Tuple[Stage1Result, Stage2Result, Stage3Result]) -> None:
            self._set_busy(False)
            s1, s2, s3 = res
            self._on_stage1_done(s1)
            self._on_stage2_done(s2)
            self._on_stage3_done(s3)
            self.apply_predictions_to_iris(target_col=self.txt_target_col.text().strip())

        def _on_error(exc: Exception) -> None:
            self._set_busy(False)
            self._update_header_status(f"Quick pipeline failed: {exc}", is_error=True)
            iris_log("IRIS-Phenotyper", "HITL Ensemble", f"Pipeline error: {exc}", level="ERROR")

        self._run_background_or_sync(
            _compute,
            _on_done,
            _on_error,
            error_title="HITL Ensemble Error",
            error_prefix="HITL quick pipeline failed:",
        )

    def apply_predictions_to_iris(self, target_col: Optional[str] = None) -> Optional[dict]:
        """Push current Stage 3/4 predictions back to IRIS host panel and emit summary."""
        col = str(target_col or self.txt_target_col.text().strip() or "HITL_Ensemble_CellType")
        pred_df = (
            self.df_working
            if self.df_working is not None and not self.df_working.empty
            else (self.stage3_res.df_pred if self.stage3_res is not None else None)
        )
        if pred_df is None or pred_df.empty:
            self._update_header_status("No predictions available to apply", is_error=True)
            return None

        conf_s = pred_df["confidence_level"].astype(str)
        n_low = int((conf_s == "LOW").sum())
        if "review_status" in pred_df.columns:
            rev_s = pred_df["review_status"].fillna("").astype(str).str.strip().str.lower()
            n_pending_low = int(
                ((conf_s == "LOW") & (~rev_s.isin(["reviewed", "auto_unassigned"]))).sum()
            )
        else:
            n_pending_low = n_low

        lbl_col = "final_phenotype" if "final_phenotype" in pred_df.columns else "ensemble_label"
        summary: Dict[str, Any] = {
            "target_col": col,
            "n_cells": int(len(pred_df)),
            "n_high": int((conf_s == "HIGH").sum()),
            "n_low": n_low,
            "n_pending_low": n_pending_low,
            "n_human_verified": int((conf_s == "HUMAN_VERIFIED").sum()),
            "n_verified_unassigned": int((conf_s == "VERIFIED_UNASSIGNED").sum()),
            "classes": sorted(pred_df[lbl_col].dropna().astype(str).unique().tolist()),
            "round": int(self.review_round),
            "n_seeds": int(self.stage1_res.summary["n_seeds"]) if self.stage1_res else 0,
        }

        markers = (
            list(self.stage1_res.phenotyping_markers)
            if self.stage1_res is not None
            else (
                list(self.stage2_res.phenotyping_markers)
                if self.stage2_res is not None
                else self._active_phenotyping_markers()
            )
        )

        if self.host_panel is not None and hasattr(self.host_panel, "apply_hitl_predictions"):
            host_res = self.host_panel.apply_hitl_predictions(
                pred_df, target_col=col, markers=markers
            )
            if isinstance(host_res, dict):
                summary.update(host_res)

        self._predictions_applied_once = True
        self.predictionsApplied.emit(summary)
        self._sync_stepper_buttons()
        self._update_header_status(f"Applied {col}")
        iris_log(
            "IRIS-Phenotyper",
            "HITL Ensemble",
            f"Applied predictions to '{col}': {summary['n_cells']:,} cells "
            f"(HIGH={summary['n_high']:,}, LOW={summary['n_low']:,}).",
        )
        return summary

    def get_session_summary(self) -> Dict[str, Any]:
        """Return a structured summary of the active HITL studio session state."""
        n_cells = (
            len(self.df_working)
            if self.df_working is not None
            else (len(self.raw_df) if self.raw_df is not None else 0)
        )
        prior_cur = (
            self.prior_widget.get_prior()
            if hasattr(self, "prior_widget")
            else (self.prior_df if self.prior_df is not None else pd.DataFrame())
        )
        n_high = n_low = n_pending_low = n_hv = n_vu = n_rev = n_auto = 0
        if self.df_working is not None and not self.df_working.empty:
            conf_c, rev_c = self._ensure_working_cache()
            n_high = int(np.count_nonzero(conf_c == 1))
            n_low = int(np.count_nonzero(conf_c == 2))
            n_hv = int(np.count_nonzero(conf_c == 3))
            n_vu = int(np.count_nonzero(conf_c == 4))
            n_rev = int(np.count_nonzero(rev_c == 1))
            n_auto = int(np.count_nonzero(rev_c == 2))
            if "confidence_level" in self.df_working.columns:
                n_pending_low = int(np.count_nonzero((conf_c == 2) & (rev_c == 0)))
            elif "review_status" in self.df_working.columns:
                n_pending_low = int(np.count_nonzero(rev_c == 0))

        return {
            "n_cells": int(n_cells),
            "n_phenotypes": int(len(prior_cur)),
            "n_phenotyping_markers": len(self._active_phenotyping_markers()),
            "n_seeds": int(self.stage1_res.summary["n_seeds"]) if self.stage1_res else 0,
            "models_trained": list(self.stage2_res.models.keys()) if self.stage2_res else [],
            "round": int(self.review_round),
            "n_high": n_high,
            "n_low": n_low,
            "n_pending_low": n_pending_low,
            "n_auto_unassigned": n_auto,
            "n_human_verified": n_hv,
            "n_verified_unassigned": n_vu,
            "n_reviewed": n_rev,
            "target_col": self.txt_target_col.text().strip() or "HITL_Ensemble_CellType",
        }

    # Stage 1 execution & views

    def _set_busy(self, busy: bool, msg: Optional[str] = None) -> None:
        for btn in (
            self.btn_run_stage1,
            self.btn_run_stage2,
            self.btn_run_stage3,
            self.btn_run_al_retrain,
            self.btn_header_apply,
        ):
            btn.setEnabled(not busy)
        if msg:
            self._update_header_status(msg)

    def _on_run_stage1_clicked(self) -> None:
        if self.raw_df is None or self.raw_df.empty:
            self.refresh_from_iris()
        if self.raw_df is None or self.raw_df.empty:
            self._update_header_status("No cell cohort available for Stage 1", is_error=True)
            return

        prior_cur = self.prior_widget.get_prior()
        if prior_cur.empty:
            self._update_header_status("Prior matrix is empty; add phenotypes first", is_error=True)
            return
        self.prior_df = prior_cur

        cfg = self._build_config()
        raw_snapshot = self.raw_df.copy()
        func_markers = self._active_functional_markers()

        self._set_busy(True, "Selecting high-confidence cells...")

        def _compute() -> Stage1Result:
            return run_stage1_seed_selection(
                raw_snapshot,
                prior_cur,
                config=cfg,
                enable_eb_alignment=cfg.enable_eb_alignment,
                functional_markers=func_markers,
                build_adata=True,
            )

        def _on_done(res: Stage1Result) -> None:
            self._set_busy(False)
            self._on_stage1_done(res)

        def _on_error(exc: Exception) -> None:
            self._set_busy(False)
            self._update_header_status(f"Stage 1 failed: {exc}", is_error=True)
            iris_log("IRIS-Phenotyper", "HITL Ensemble", f"Stage 1 failed: {exc}", level="ERROR")

        self._run_background_or_sync(
            _compute,
            _on_done,
            _on_error,
            error_title="Stage 1 High-Confidence Selection Error",
            error_prefix="Stage 1 failed:",
        )

    def _on_stage1_done(self, res: Stage1Result) -> None:
        self.stage1_res = res
        self.adata = res.adata
        self.prior_df = res.prior.copy()
        self._sync_patch_provider_counts()
        self.lbl_stage1_summary.setText(
            f"Stage 1 complete: {res.summary['n_seeds']:,} / {res.summary['n_cells']:,} "
            f"high-confidence cells ({res.summary['seed_pct']:.1f}%) across "
            f"{res.summary['n_classes_seeded']} classes | "
            f"Cores: {res.summary['n_cores']} | EB aligned: {res.summary['eb_enabled']}"
        )
        self._refresh_adjudicate_label_combo()
        self._refresh_stage2_gallery_selectors()
        self._render_stage1_diagnostics()
        self._sync_stepper_buttons()
        self._update_header_status("Step 1 complete")
        iris_log(
            "IRIS-Phenotyper",
            "HITL Ensemble",
            f"Stage 1 complete: {res.summary['n_seeds']:,} high-confidence cells across "
            f"{res.summary['n_classes_seeded']} classes.",
        )

    def _compute_stage1_plot_payload(
        self, view_name: str
    ) -> Tuple[Optional[Callable[..., None]], Optional[pd.DataFrame], List[str]]:
        if self.stage1_res is None:
            return None, None, []
        res = self.stage1_res

        if view_name in ("High-Confidence Class Distribution", "Seed Class Distribution"):
            counts = res.hc_labels.dropna().value_counts()
            tbl = pd.DataFrame({"Phenotype": counts.index, "High-Confidence Cells": counts.values})

            def _plot(fig: Figure, is_dark: bool, _cmap_name: str = "Auto") -> None:
                fg = "#E0E0E0" if is_dark else "#111111"
                bg = "#14161d" if is_dark else "#FFFFFF"
                fig.patch.set_facecolor(bg)
                ax = fig.add_subplot(111)
                ax.set_facecolor(bg)
                if counts.empty:
                    ax.text(
                        0.5,
                        0.5,
                        "No Stage 1 high-confidence cells selected.",
                        ha="center",
                        va="center",
                        color=fg,
                    )
                    return
                y_pos = np.arange(len(counts))
                colors = [
                    DEFAULT_CELLTYPE_PALETTE[i % len(DEFAULT_CELLTYPE_PALETTE)]
                    for i in range(len(counts))
                ]
                ax.barh(y_pos, counts.values[::-1], color=colors[::-1], alpha=0.9)
                ax.set_yticks(y_pos)
                ax.set_yticklabels(list(counts.index)[::-1], color=fg, fontsize=8.5)
                ax.set_xlabel("High-Confidence Cell Count", color=fg)
                ax.set_title(
                    "Stage 1 High-Confidence Class Distribution", color=fg, fontweight="bold"
                )
                ax.tick_params(colors=fg)
                for sp in ("top", "right"):
                    ax.spines[sp].set_visible(False)

            return _plot, tbl, list(counts.index.astype(str))

        if view_name in ("Empirical-Bayes Aligned Marker Heatmap", "EB-Aligned Marker Heatmap"):
            hc = res.df_eb[res.df_eb["is_high_confidence"].fillna(False)]
            markers = [m for m in res.phenotyping_markers if m in hc.columns]
            if hc.empty or not markers:
                return None, pd.DataFrame(), []
            cal_is_asinh = (
                bool(res.cal_ref["is_arcsinh"])
                if isinstance(res.cal_ref, Mapping) and res.cal_ref.get("is_arcsinh") is not None
                else _extract_cal_is_arcsinh(res.cal_thresh_df)
            )
            hc_mat = hc[markers].apply(pd.to_numeric, errors="coerce")
            if _is_already_arcsinh(hc_mat, already_arcsinh=cal_is_asinh):
                z_df = hc_mat.astype(float).copy()
            else:
                z_df = np.arcsinh(hc_mat.clip(lower=0.0) / max(res.cal_ref["cofactor"], 1e-6))
            z_df["hc_label"] = hc["hc_label"].astype(str).to_numpy()
            mat = z_df.groupby("hc_label")[markers].mean()

            def _plot(fig: Figure, is_dark: bool, cmap_name: str = "Auto") -> None:
                eff_cmap = cmap_name if (cmap_name and cmap_name != "Auto") else "viridis"
                PhenotyperDiagnosticDialog._draw_heatmap_matrix(
                    fig,
                    mat,
                    cmap_name=eff_cmap,
                    vmin=0.0,
                    vmax=None,
                    cbar_label="Mean arcsinh(Intensity)",
                    title=(
                        "Empirical-Bayes Aligned Marker Expression Heatmap "
                        "(High-Confidence Cells)"
                    ),
                    xlabel="Marker",
                    ylabel="High-Confidence Phenotype",
                    is_dark=is_dark,
                )

            return _plot, mat.reset_index(), list(mat.index.astype(str))

        if view_name == "Calibration Thresholds":
            cal_df = res.cal_thresh_df.copy()

            def _plot(fig: Figure, is_dark: bool, _cmap_name: str = "Auto") -> None:
                fg = "#E0E0E0" if is_dark else "#111111"
                bg = "#14161d" if is_dark else "#FFFFFF"
                fig.patch.set_facecolor(bg)
                ax = fig.add_subplot(111)
                ax.set_facecolor(bg)
                if cal_df.empty:
                    return
                x = np.arange(len(cal_df))
                w = 0.36
                ax.bar(
                    x - w / 2,
                    cal_df["final_pos_threshold_z"],
                    width=w,
                    color=COLOR_INFO,
                    label="tau_z (Pos Threshold)",
                )
                ax.bar(
                    x + w / 2,
                    cal_df["soft_excl_anchor_z"],
                    width=w,
                    color=COLOR_WARNING,
                    label="excl_z (Exclusion Anchor)",
                )
                ax.set_xticks(x)
                ax.set_xticklabels(
                    cal_df["marker"], rotation=35, ha="right", color=fg, fontsize=8.5
                )
                ax.set_ylabel("arcsinh Threshold", color=fg)
                ax.set_title("Stage 1 Marker Calibration Thresholds", color=fg, fontweight="bold")
                ax.legend(frameon=False, labelcolor=fg)
                ax.tick_params(colors=fg)
                for sp in ("top", "right"):
                    ax.spines[sp].set_visible(False)

            return _plot, cal_df, list(cal_df["marker"].astype(str)) if not cal_df.empty else []

        if view_name in ("Empirical-Bayes Core Alignment", "EB Core Alignment"):
            eb_df = res.eb_diag_df.copy()

            def _plot(fig: Figure, is_dark: bool, _cmap_name: str = "Auto") -> None:
                fg = "#E0E0E0" if is_dark else "#111111"
                bg = "#14161d" if is_dark else "#FFFFFF"
                fig.patch.set_facecolor(bg)
                ax = fig.add_subplot(111)
                ax.set_facecolor(bg)
                if eb_df.empty:
                    ax.text(
                        0.5,
                        0.5,
                        "Empirical-Bayes Core Alignment was disabled or no cores detected.",
                        ha="center",
                        va="center",
                        color=fg,
                    )
                    return
                x = np.arange(len(eb_df))
                ax.bar(x, eb_df["gain"], color=COLOR_INFO, alpha=0.9)
                ax.axhline(1.0, color=COLOR_WARNING, linestyle="--", linewidth=1.2)
                ax.set_xticks(x)
                ax.set_xticklabels(eb_df["file"], rotation=35, ha="right", color=fg, fontsize=8)
                ax.set_ylabel("Illumination Recovery Gain", color=fg)
                ax.set_title(
                    "Empirical-Bayes Core Illumination Gain Diagnostics",
                    color=fg,
                    fontweight="bold",
                )
                ax.tick_params(colors=fg)
                for sp in ("top", "right"):
                    ax.spines[sp].set_visible(False)

            return _plot, eb_df, list(eb_df["file"].astype(str)) if not eb_df.empty else []

        # Reference Concordance
        hc = res.df_eb[res.df_eb["is_high_confidence"].fillna(False)]
        summary_dict, per_cls = evaluate_against_manual_gating(
            hc, hc["hc_label"], list(res.prior.index), model_name="Stage1_HighConf"
        )
        tbl = per_cls if not per_cls.empty else pd.DataFrame([summary_dict])

        def _plot(fig: Figure, is_dark: bool, _cmap_name: str = "Auto") -> None:
            fg = "#E0E0E0" if is_dark else "#111111"
            bg = "#14161d" if is_dark else "#FFFFFF"
            fig.patch.set_facecolor(bg)
            ax = fig.add_subplot(111)
            ax.set_facecolor(bg)
            if per_cls.empty:
                ax.text(
                    0.5,
                    0.5,
                    "No manual gating reference column (GROUP / CellType) available in cohort.",
                    ha="center",
                    va="center",
                    color=fg,
                )
                return
            x = np.arange(len(per_cls))
            ax.bar(
                x - 0.18,
                per_cls["exact_recall"] * 100.0,
                width=0.36,
                color=COLOR_INFO,
                label="Exact Recall (%)",
            )
            ax.bar(
                x + 0.18,
                per_cls["lineage_recall"] * 100.0,
                width=0.36,
                color=CONFIDENCE_HIGH_COLOR,
                label="Lineage Recall (%)",
            )
            ax.set_xticks(x)
            ax.set_xticklabels(
                per_cls["manual_gating_class"], rotation=35, ha="right", color=fg, fontsize=8
            )
            ax.set_ylim(0.0, 108.0)
            ax.set_ylabel("Concordance (%)", color=fg)
            ax.set_title(
                f"Stage 1 High-Confidence Concordance vs Reference "
                f"(Lineage={summary_dict['lineage_concordance']:.1%})",
                color=fg,
                fontweight="bold",
            )
            ax.legend(frameon=False, labelcolor=fg)
            ax.tick_params(colors=fg)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)

        cats = list(per_cls["manual_gating_class"].astype(str)) if not per_cls.empty else []
        return _plot, tbl, cats

    def _render_stage1_diagnostics(self) -> None:
        view_name = self.combo_stage1_view.currentText()
        plot_fn, tbl, _ = self._compute_stage1_plot_payload(view_name)
        _populate_table_from_df(self.table_stage1_diag, tbl)
        if plot_fn is None:
            _draw_empty_fig(
                self.fig_stage1,
                self.canvas_stage1,
                "Run Stage 1 High-Confidence Selection to inspect diagnostic charts.",
            )
            return
        self.fig_stage1.clear()
        plot_fn(self.fig_stage1, True)
        self.fig_stage1.tight_layout()
        self.canvas_stage1.draw_idle()

    # Stage 2 execution & views

    @staticmethod
    def _style_learner_pill(pill: QLabel, phase: str) -> None:
        low = str(phase or "Idle").strip().lower()
        if low == "done":
            bg, fg, brd = COLOR_CTA, "#FFFFFF", CONFIDENCE_HIGH_COLOR
        elif low == "error":
            bg, fg, brd = "#3D1D1D", COLOR_TEXT_HEADER, COLOR_DANGER
        elif low in ("idle", "skipped"):
            bg, fg, brd = COLOR_CARD_BG, COLOR_MUTED, COLOR_CARD_BORDER
        elif low == "queued":
            bg, fg, brd = COLOR_INPUT_BG, COLOR_WARNING, COLOR_WARNING
        else:
            bg, fg, brd = COLOR_STUDIO, "#FFFFFF", COLOR_INFO
        pill.setStyleSheet(
            f"background-color: {bg}; color: {fg}; border: 1px solid {brd}; "
            "border-radius: 4px; padding: 3px 6px; font-size: 11px; font-weight: bold;"
        )

    def _set_learner_pill(self, model_name: str, phase: str) -> None:
        pill = self.stage2_learner_pills.get(model_name)
        if pill is None:
            return
        disp = _MODEL_DISPLAY_NAMES.get(model_name, model_name)
        pill.setText(f"{disp}: {phase}")
        self._style_learner_pill(pill, phase)

    def _on_stage2_timer_tick(self) -> None:
        if self._stage2_start_time > 0.0:
            elapsed = time.monotonic() - self._stage2_start_time
            self.lbl_stage2_timer.setText(f"Elapsed: {elapsed:.1f}s")

    def _on_stage2_progress_update(
        self, model_name: str, phase: str, frac: float
    ) -> None:
        pct = int(round(max(0.0, min(1.0, float(frac))) * 100.0))
        self.progress_stage2.setValue(pct)
        if model_name in self.stage2_learner_pills:
            self._set_learner_pill(model_name, phase)
        disp = _MODEL_DISPLAY_NAMES.get(model_name, model_name)
        self.lbl_stage2_status.setText(f"{disp}: {phase} ({pct}%)")

    def _on_stage2_mode_changed(self) -> None:
        mode_key = _MODE_LABEL_TO_KEY.get(self.combo_stage2_mode.currentText(), "optuna")
        self.spin_optuna_trials.setEnabled(mode_key == "optuna")
        self.spin_random_iter.setEnabled(mode_key == "random_search")
        self.btn_run_stage2.setText(
            "Load Models" if mode_key == "loaded" else "Train Models"
        )

    def _on_stage2_plot_kind_changed(self) -> None:
        is_cm = self.combo_stage2_plot.currentText() == "Validation / OOF Confusion Matrix"
        self.lbl_cm_display.setVisible(is_cm)
        self.combo_cm_display.setVisible(is_cm)
        self._render_stage2_plot()

    def _on_run_stage2_clicked(self) -> None:
        mode_key = _MODE_LABEL_TO_KEY.get(self.combo_stage2_mode.currentText(), "optuna")
        if mode_key == "loaded":
            self._on_load_bundle_clicked()
            return

        if self.stage1_res is None:
            self._update_header_status(
                "Run Stage 1 High-Confidence Selection first", is_error=True
            )
            return
        selected_models = self._selected_model_names()
        if not selected_models:
            self._update_header_status("Select at least one model family", is_error=True)
            return

        hc_mask = self.stage1_res.df_eb["is_high_confidence"].fillna(False)
        hc_df = self.stage1_res.df_eb[hc_mask].copy()
        if hc_df.empty or hc_df["hc_label"].nunique() < 2:
            self._update_header_status(
                "Need at least 2 high-confidence phenotypes from Stage 1 to train models",
                is_error=True,
            )
            return

        cfg = self._build_config()
        prior_cur = self.stage1_res.prior.copy()
        df_full = self.stage1_res.df_eb.copy()
        cal_thresh_df = resolve_stage2_cal_thresh_df(
            df_full,
            (
                self.stage1_res.cal_thresh_df.copy()
                if self.stage1_res.cal_thresh_df is not None
                else None
            ),
            config=cfg,
        )
        pheno_markers = list(self.stage1_res.phenotyping_markers)
        run_cv = bool(self.chk_outer_cv.isChecked())

        self.progress_stage2.setValue(0)
        self._stage2_start_time = time.monotonic()
        self.lbl_stage2_timer.setText("Elapsed: 0.0s")
        self._stage2_timer.start()
        for mname in MODEL_NAMES:
            self._set_learner_pill(
                mname, "Queued" if mname in selected_models else "Skipped"
            )
        self._set_busy(True, f"Training Stage 2 models ({mode_key})...")

        def _compute() -> Stage2Result:
            return train_stage2_models(
                hc_df,
                prior=prior_cur,
                df_full=df_full,
                cal_thresh_df=cal_thresh_df,
                markers=pheno_markers,
                model_names=selected_models,
                mode=mode_key,
                run_outer_cv=run_cv,
                config=cfg,
                progress_callback=lambda m, p, f: self.stage2Progress.emit(
                    str(m), str(p), float(f)
                ),
            )

        def _on_done(res: Stage2Result) -> None:
            self._stage2_timer.stop()
            self._on_stage2_timer_tick()
            self.progress_stage2.setValue(100)
            self._set_busy(False)
            self._on_stage2_done(res)

        def _on_error(exc: Exception) -> None:
            self._stage2_timer.stop()
            self._on_stage2_timer_tick()
            self._set_busy(False)
            for mname in selected_models:
                pill = self.stage2_learner_pills.get(mname)
                if pill is not None and "Done" not in pill.text():
                    self._set_learner_pill(mname, "Error")
            self._update_header_status(f"Stage 2 training failed: {exc}", is_error=True)
            iris_log("IRIS-Phenotyper", "HITL Ensemble", f"Stage 2 error: {exc}", level="ERROR")

        self._run_background_or_sync(
            _compute,
            _on_done,
            _on_error,
            error_title="Stage 2 Training Error",
            error_prefix="Stage 2 training failed:",
        )

    def _on_stage2_done(self, res: Stage2Result) -> None:
        self.stage2_res = res
        _populate_table_from_df(self.table_stage2_metrics, res.metrics_df)

        if not self._stage2_timer.isActive():
            self.progress_stage2.setValue(100)
            for mname in MODEL_NAMES:
                self._set_learner_pill(
                    mname, "Done" if mname in res.models else "Skipped"
                )

        curr_m = str(
            self.combo_stage2_model.currentData() or self.combo_stage2_model.currentText()
        )
        self.combo_stage2_model.blockSignals(True)
        self.combo_stage2_model.clear()
        self.combo_stage2_model.addItem("All Models", "All Models")
        for mname in res.models.keys():
            self.combo_stage2_model.addItem(_MODEL_DISPLAY_NAMES.get(mname, mname), mname)
        if curr_m in (["All Models"] + list(res.models.keys())):
            self.combo_stage2_model.setCurrentText(curr_m)
        self.combo_stage2_model.blockSignals(False)

        self.lbl_stage2_status.setText(
            f"Stage 2 ready ({res.mode}): {len(res.models)} models, "
            f"{len(res.class_names)} classes, {len(res.feature_names)} features."
        )
        self._refresh_adjudicate_label_combo()
        self._refresh_stage2_gallery_selectors()
        self._render_stage2_plot()
        self._sync_stepper_buttons()
        self._update_header_status("Step 2 models ready")
        iris_log(
            "IRIS-Phenotyper",
            "HITL Ensemble",
            f"Stage 2 ready ({res.mode}): models={list(res.models.keys())}, "
            f"classes={len(res.class_names)}.",
        )

    def _compute_stage2_plot_payload(
        self, plot_kind: str, model_choice: str
    ) -> Tuple[Optional[Callable[..., None]], Optional[pd.DataFrame], List[str]]:
        if self.stage2_res is None:
            return None, None, []
        res = self.stage2_res
        avail_models = list(res.models.keys())
        target_model = avail_models[0] if model_choice == "All Models" else model_choice
        if target_model not in res.models and avail_models:
            target_model = avail_models[0]

        if plot_kind == "Feature Importance":
            if not res.feature_importances:
                return None, pd.DataFrame(), []
            if model_choice == "All Models":
                arrays = [
                    arr / max(float(np.sum(arr)), 1e-12)
                    for arr in res.feature_importances.values()
                    if len(arr) == len(res.feature_names)
                ]
                imp = np.mean(arrays, axis=0) if arrays else np.zeros(len(res.feature_names))
                title_txt = "Mean Normalized Feature Importance (All Models)"
            else:
                raw_imp = res.feature_importances.get(target_model)
                if raw_imp is None:
                    return None, pd.DataFrame(), []
                imp = raw_imp / max(float(np.sum(raw_imp)), 1e-12)
                disp_m = _MODEL_DISPLAY_NAMES.get(target_model, target_model)
                title_txt = f"Feature Importance ({disp_m})"

            order = np.argsort(imp)
            feats_ord = [res.feature_names[i] for i in order]
            vals_ord = [float(imp[i]) for i in order]
            tbl = pd.DataFrame({"Feature": feats_ord[::-1], "Importance": vals_ord[::-1]})

            def _plot(fig: Figure, is_dark: bool, _cmap_name: str = "Auto") -> None:
                fg = "#E0E0E0" if is_dark else "#111111"
                bg = "#14161d" if is_dark else "#FFFFFF"
                fig.patch.set_facecolor(bg)
                ax = fig.add_subplot(111)
                ax.set_facecolor(bg)
                y = np.arange(len(feats_ord))
                ax.barh(y, vals_ord, color=COLOR_INFO, alpha=0.9)
                ax.set_yticks(y)
                ax.set_yticklabels(feats_ord, color=fg, fontsize=8.5)
                ax.set_xlabel("Normalized Importance", color=fg)
                ax.set_title(title_txt, color=fg, fontweight="bold")
                ax.tick_params(colors=fg)
                for sp in ("top", "right"):
                    ax.spines[sp].set_visible(False)

            return _plot, tbl, feats_ord

        if plot_kind == "CV Fold Scores":
            fold_df = res.fold_df.copy()
            if fold_df.empty:
                return None, pd.DataFrame(), []

            def _plot(fig: Figure, is_dark: bool, _cmap_name: str = "Auto") -> None:
                fg = "#E0E0E0" if is_dark else "#111111"
                bg = "#14161d" if is_dark else "#FFFFFF"
                fig.patch.set_facecolor(bg)
                ax = fig.add_subplot(111)
                ax.set_facecolor(bg)
                metric_col = "seed_ba" if "seed_ba" in fold_df.columns else "seed_macro_f1"
                for idx, (mname, sub) in enumerate(fold_df.groupby("model")):
                    sub_s = sub.sort_values("fold")
                    ax.plot(
                        sub_s["fold"],
                        sub_s[metric_col] * 100.0,
                        marker="o",
                        linewidth=2.0,
                        color=DEFAULT_CELLTYPE_PALETTE[idx % len(DEFAULT_CELLTYPE_PALETTE)],
                        label=_MODEL_DISPLAY_NAMES.get(str(mname), str(mname)),
                    )
                ax.set_xlabel("Outer CV Fold", color=fg)
                ax.set_ylabel("Balanced Accuracy (%)", color=fg)
                ax.set_title("5-Fold Leak-Free Outer CV Scores", color=fg, fontweight="bold")
                ax.legend(frameon=False, labelcolor=fg)
                ax.tick_params(colors=fg)
                for sp in ("top", "right"):
                    ax.spines[sp].set_visible(False)

            return _plot, fold_df, list(fold_df["model"].astype(str).unique())

        # Validation / OOF Confusion Matrix
        if target_model not in res.models:
            return None, res.metrics_df, list(res.class_names)

        model_disp = _MODEL_DISPLAY_NAMES.get(target_model, target_model)
        oof_entry = (res.oof_predictions or {}).get(target_model)
        val_entry = (res.val_predictions or {}).get(target_model)

        if oof_entry and len(oof_entry.get("y_true", [])) > 0:
            y_true_arr = np.asarray(oof_entry["y_true"], dtype=str)
            y_pred_arr = np.asarray(oof_entry["y_pred"], dtype=str)
            cls_list = [str(c) for c in oof_entry.get("classes", res.class_names)]
            cm_title = f"5-Fold Out-of-Fold Confusion Matrix \u2014 {model_disp}"
            ylabel_txt = "5-Fold OOF Reference"
        elif val_entry and len(val_entry.get("y_true", [])) > 0:
            y_true_arr = np.asarray(val_entry["y_true"], dtype=str)
            y_pred_arr = np.asarray(val_entry["y_pred"], dtype=str)
            cls_list = [str(c) for c in val_entry.get("classes", res.class_names)]
            cm_title = f"Held-Out Validation Confusion Matrix \u2014 {model_disp}"
            ylabel_txt = "Held-Out Validation Reference"
        else:
            if self.stage1_res is None:
                return None, res.metrics_df, list(res.class_names)
            hc_df = self.stage1_res.df_eb[self.stage1_res.df_eb["is_high_confidence"].fillna(False)]
            if hc_df.empty:
                return None, res.metrics_df, list(res.class_names)
            eval_feats = list(res.feature_names_map[target_model])
            eff_prior = (
                self.stage1_res.prior
                if self.stage1_res.prior is not None and not self.stage1_res.prior.empty
                else getattr(res, "prior", None)
            )
            eff_cal_thresh = (
                self.stage1_res.cal_thresh_df
                if (
                    self.stage1_res.cal_thresh_df is not None
                    and not self.stage1_res.cal_thresh_df.empty
                )
                else getattr(res, "cal_thresh_df", None)
            )
            eff_cofactor = float(self._build_config().arcsinh_cofactor)
            include_raw = bool(getattr(res, "include_raw_features", True))
            hc_src = (
                ensure_derived_features(
                    hc_df,
                    eval_feats,
                    prior=eff_prior,
                    cal_thresh_df=eff_cal_thresh,
                    cofactor=eff_cofactor,
                )
                if include_raw or any(str(f).startswith("raw::") for f in eval_feats)
                else hc_df.drop(
                    columns=[c for c in hc_df.columns if str(c).startswith("raw::")],
                    errors="ignore",
                )
            )
            X_all, _ = prepare_features(
                hc_src,
                include_morphology=res.include_morphology,
                markers=res.phenotyping_markers,
                prior=eff_prior,
                cal_thresh_df=eff_cal_thresh,
                include_prior_features=bool(getattr(res, "include_prior_features", True)),
                cofactor=eff_cofactor,
            )
            le = res.label_encoders[target_model]
            known_mask = hc_df["hc_label"].astype(str).isin(list(le.classes_))
            if not known_mask.any():
                return None, res.metrics_df, list(res.class_names)
            X_known = X_all.loc[known_mask]
            y_known, _, _ = encode_labels(
                hc_df.loc[known_mask, "hc_label"], class_order=list(le.classes_)
            )
            g_known = (
                hc_df.loc[known_mask, GROUP_COL].to_numpy()
                if GROUP_COL in hc_df.columns
                else None
            )
            _, X_cal, _, y_cal, _, _ = split_subtrain_calibration(
                X_known,
                y_known,
                g_known,
                n_classes=len(le.classes_),
                random_state=self._build_config().random_state,
            )
            X_eval, y_eval = (X_cal, y_cal) if len(y_cal) > 0 else (X_known, y_known)
            avail_feats = [f for f in eval_feats if f in X_eval.columns]
            if not avail_feats:
                return None, res.metrics_df, list(res.class_names)
            y_pred_int = res.models[target_model].predict(X_eval[avail_feats])
            cls_list = [str(c) for c in le.classes_]
            cls_arr = np.asarray(cls_list, dtype=object)
            y_true_arr = np.asarray(cls_arr[np.asarray(y_eval, dtype=int)], dtype=str)
            y_pred_arr = np.asarray(cls_arr[np.asarray(y_pred_int, dtype=int)], dtype=str)
            cm_title = f"Held-Out Validation Confusion Matrix \u2014 {model_disp}"
            ylabel_txt = "High-Confidence Reference"

        if not cls_list:
            cls_list = sorted(set(y_true_arr.tolist()) | set(y_pred_arr.tolist()))
        cm_raw = confusion_matrix(y_true_arr, y_pred_arr, labels=cls_list)
        row_sums = np.maximum(cm_raw.sum(axis=1, keepdims=True).astype(float), 1.0)
        cm_pct = (cm_raw.astype(float) / row_sums) * 100.0
        cm_raw_df = pd.DataFrame(cm_raw, index=cls_list, columns=cls_list)
        cm_pct_df = pd.DataFrame(cm_pct, index=cls_list, columns=cls_list)

        display_mode = (
            self.combo_cm_display.currentText()
            if hasattr(self, "combo_cm_display")
            else "Counts + (Percentage)"
        )
        plot_df, annot, vmax, cbar_label = (
            PhenotyperDiagnosticDialog._build_concordance_display_data(
                {"confusion_raw": cm_raw_df, "confusion_norm": cm_pct_df},
                display_mode,
            )
        )
        if display_mode != "Raw Counts Only":
            cbar_label = "Row Recall (%)"

        def _plot(fig: Figure, is_dark: bool, cmap_name: str = "Auto") -> None:
            eff_cmap = cmap_name if (cmap_name and cmap_name != "Auto") else "viridis"
            PhenotyperDiagnosticDialog._draw_heatmap_matrix(
                fig,
                plot_df,
                cmap_name=eff_cmap,
                vmin=0.0,
                vmax=vmax,
                cbar_label=cbar_label,
                title=cm_title,
                xlabel="Predicted",
                ylabel=ylabel_txt,
                annot_matrix=annot,
                is_dark=is_dark,
            )

        return _plot, plot_df.reset_index(), cls_list

    def _render_stage2_results(self) -> None:
        self._render_stage2_plot()

    def _render_stage2_plot(self) -> None:
        plot_kind = self.combo_stage2_plot.currentText()
        model_choice = str(
            self.combo_stage2_model.currentData() or self.combo_stage2_model.currentText()
        )
        plot_fn, _, _ = self._compute_stage2_plot_payload(plot_kind, model_choice)
        if plot_fn is None:
            msg = (
                "Enable 'Run 5-Fold Leak-Free Outer CV' and train models to inspect outer CV folds."
                if plot_kind == "CV Fold Scores"
                else "Train or load Stage 2 models to inspect model diagnostics."
            )
            _draw_empty_fig(self.fig_stage2, self.canvas_stage2, msg)
            return
        self.fig_stage2.clear()
        plot_fn(self.fig_stage2, True)
        self.fig_stage2.tight_layout()
        self.canvas_stage2.draw_idle()

    def _refresh_stage2_gallery_selectors(self) -> None:
        if not hasattr(self, "combo_stage2_gallery_type"):
            return
        types_list: List[str] = ["All Phenotypes"]
        seen_t: set[str] = set(types_list)
        for src in (
            list(self.stage3_res.class_names) if self.stage3_res is not None else [],
            list(self.stage2_res.class_names) if self.stage2_res is not None else [],
            [str(c) for c in self.prior_df.index]
            if self.prior_df is not None and not self.prior_df.empty
            else [],
        ):
            for ct in src:
                s = str(ct).strip()
                if s and s not in seen_t:
                    types_list.append(s)
                    seen_t.add(s)

        curr_t = self.combo_stage2_gallery_type.currentText()
        self.combo_stage2_gallery_type.blockSignals(True)
        self.combo_stage2_gallery_type.clear()
        self.combo_stage2_gallery_type.addItems(types_list)
        if curr_t in types_list:
            self.combo_stage2_gallery_type.setCurrentText(curr_t)
        self.combo_stage2_gallery_type.blockSignals(False)

        sources: List[str] = []
        if self.stage1_res is not None:
            sources.append("Stage 1 High-Confidence")
        if self.df_working is not None or self.stage3_res is not None:
            sources.append("Stage 3 Ensemble")
        if self.stage2_res is not None:
            for mname in self.stage2_res.models.keys():
                sources.append(_MODEL_DISPLAY_NAMES.get(mname, mname))
        if not sources:
            sources = ["Stage 1 High-Confidence"]

        curr_s = self.combo_stage2_gallery_source.currentText()
        self.combo_stage2_gallery_source.blockSignals(True)
        self.combo_stage2_gallery_source.clear()
        self.combo_stage2_gallery_source.addItems(sources)
        if curr_s in sources:
            self.combo_stage2_gallery_source.setCurrentText(curr_s)
        self.combo_stage2_gallery_source.blockSignals(False)
        self._build_stage2_gallery_cells(max_cells=None)
        self._update_stage2_canvas_nav()

    def _build_stage2_gallery_cells(
        self, max_cells: Optional[int] = None
    ) -> pd.DataFrame:
        """Select and rank Stage 1/2/3 cells for Step 2 IRIS Canvas patch inspection."""
        ct_choice = (
            self.combo_stage2_gallery_type.currentText().strip()
            if hasattr(self, "combo_stage2_gallery_type")
            else "All Phenotypes"
        )
        source_label = (
            self.combo_stage2_gallery_source.currentText().strip()
            if hasattr(self, "combo_stage2_gallery_source")
            else "Stage 1 High-Confidence"
        )
        sampling_mode = (
            self.combo_stage2_gallery_sampling.currentText().strip()
            if hasattr(self, "combo_stage2_gallery_sampling")
            else "Top Expressing"
        )

        markers = (
            list(self.stage1_res.phenotyping_markers)
            if self.stage1_res is not None
            else (
                list(self.stage2_res.phenotyping_markers)
                if self.stage2_res is not None
                else self._active_phenotyping_markers()
            )
        )

        work_df: Optional[pd.DataFrame] = None
        label_col: Optional[str] = None
        ref_col: Optional[str] = None
        conf_col: Optional[str] = None

        model_key = _DISPLAY_TO_MODEL_NAME.get(source_label)
        if source_label == "Stage 1 High-Confidence" and self.stage1_res is not None:
            eb_df = self.stage1_res.df_eb
            work_df = eb_df[eb_df["is_high_confidence"].fillna(False)].copy()
            label_col = "hc_label"
            conf_col = "sim_best_score"
            if GROUP_COL in work_df.columns and "GROUP" in work_df.columns:
                ref_col = "GROUP"
        elif source_label == "Stage 3 Ensemble" and (
            self.df_working is not None or self.stage3_res is not None
        ):
            work_df = (
                self.df_working.copy()
                if self.df_working is not None and not self.df_working.empty
                else self.stage3_res.df_pred.copy()
            )
            label_col = "ensemble_label"
            conf_col = "ensemble_confidence"
            if "hc_label" in work_df.columns:
                ref_col = "hc_label"
            elif "GROUP" in work_df.columns:
                ref_col = "GROUP"
        elif model_key is not None:
            pred_col = f"pred_{model_key}"
            src_df = (
                self.df_working
                if self.df_working is not None and not self.df_working.empty
                else (self.stage3_res.df_pred if self.stage3_res is not None else None)
            )
            if src_df is not None and pred_col in src_df.columns:
                work_df = src_df.copy()
                label_col = pred_col
                conf_col = (
                    "ensemble_confidence" if "ensemble_confidence" in work_df.columns else None
                )
                if "ensemble_label" in work_df.columns:
                    ref_col = "ensemble_label"
                elif "hc_label" in work_df.columns:
                    ref_col = "hc_label"
            elif (
                self.stage1_res is not None
                and self.stage2_res is not None
                and model_key in self.stage2_res.models
            ):
                eb_df = self.stage1_res.df_eb
                work_df = eb_df[eb_df["is_high_confidence"].fillna(False)].copy()
                if not work_df.empty:
                    feats = self.stage2_res.feature_names_map[model_key]
                    mdl = self.stage2_res.models[model_key]
                    le = self.stage2_res.label_encoders[model_key]
                    X_sub = work_df[feats]
                    preds_int = np.asarray(mdl.predict(X_sub), dtype=int).ravel()
                    probs = np.asarray(mdl.predict_proba(X_sub), dtype=float)
                    work_df[pred_col] = [str(le.classes_[i]) for i in preds_int]
                    work_df["_model_conf"] = np.max(probs, axis=1)
                    label_col = pred_col
                    conf_col = "_model_conf"
                    ref_col = "hc_label"

        title = f"{ct_choice or 'All Phenotypes'} ({source_label} - {sampling_mode})"
        if work_df is None or work_df.empty or label_col is None:
            empty = pd.DataFrame()
            empty.attrs["markers"] = markers
            empty.attrs["title"] = title
            if max_cells is None:
                self._stage2_gallery_pool_df = empty
            return empty

        if ct_choice and ct_choice != "All Phenotypes":
            work_df = work_df[work_df[label_col].astype(str) == ct_choice].copy()
        if work_df.empty:
            empty = pd.DataFrame()
            empty.attrs["markers"] = markers
            empty.attrs["title"] = title
            if max_cells is None:
                self._stage2_gallery_pool_df = empty
            return empty

        limit_n: Optional[int] = (
            int(max_cells) if (max_cells is not None and int(max_cells) > 0) else None
        )
        if sampling_mode == "Validation Disagreements":
            if ref_col is not None and ref_col in work_df.columns:
                ref_vals = work_df[ref_col].fillna("").astype(str)
                dis_mask = (ref_vals != "") & (work_df[label_col].astype(str) != ref_vals)
                dis_df = work_df[dis_mask].copy()
            elif "ensemble_agreement" in work_df.columns:
                dis_df = work_df[
                    pd.to_numeric(work_df["ensemble_agreement"], errors="coerce").fillna(1.0) < 1.0
                ].copy()
            else:
                dis_df = pd.DataFrame()
            if not dis_df.empty and "ensemble_agreement" in dis_df.columns:
                dis_df = dis_df.sort_values("ensemble_agreement", ascending=True)
            sampled = dis_df.head(limit_n).copy() if limit_n is not None else dis_df.copy()
        elif sampling_mode == "Highest Confidence":
            if conf_col is not None and conf_col in work_df.columns:
                work_df["_rank_conf"] = pd.to_numeric(
                    work_df[conf_col], errors="coerce"
                ).fillna(0.0)
                sorted_df = work_df.sort_values("_rank_conf", ascending=False)
                sampled = (
                    sorted_df.head(limit_n).copy() if limit_n is not None else sorted_df.copy()
                )
            else:
                sampled = work_df.head(limit_n).copy() if limit_n is not None else work_df.copy()
        elif sampling_mode == "Random Stratified":
            rng = np.random.default_rng(self._build_config().random_state)
            eff_max = limit_n if limit_n is not None else len(work_df)
            if GROUP_COL in work_df.columns and work_df[GROUP_COL].nunique() > 1:
                groups = list(work_df.groupby(GROUP_COL, sort=True))
                per_grp = max(1, int(np.ceil(eff_max / len(groups))))
                picks = []
                for _, gdf in groups:
                    take_n = min(len(gdf), per_grp)
                    idx_pick = rng.choice(len(gdf), size=take_n, replace=False)
                    picks.append(gdf.iloc[idx_pick])
                sampled = pd.concat(picks, ignore_index=False).head(eff_max).copy()
            else:
                take_n = min(len(work_df), eff_max)
                sampled = work_df.iloc[rng.choice(len(work_df), size=take_n, replace=False)].copy()
        else:
            # Top Expressing
            rank_markers = list(markers)
            prior_ref = (
                self.stage1_res.prior
                if self.stage1_res is not None
                else (self.prior_df if self.prior_df is not None else pd.DataFrame())
            )
            if (
                ct_choice
                and ct_choice != "All Phenotypes"
                and not prior_ref.empty
                and ct_choice in prior_ref.index
            ):
                pos_m = [
                    str(m)
                    for m in prior_ref.columns
                    if prior_ref.loc[ct_choice, m] == 1 and str(m) in work_df.columns
                ]
                if pos_m:
                    rank_markers = pos_m
            avail_rm = [m for m in rank_markers if m in work_df.columns]
            if avail_rm:
                cal_is_asinh = None
                if self.stage1_res is not None:
                    cal_is_asinh = (
                        bool(self.stage1_res.cal_ref["is_arcsinh"])
                        if isinstance(self.stage1_res.cal_ref, Mapping)
                        and self.stage1_res.cal_ref.get("is_arcsinh") is not None
                        else _extract_cal_is_arcsinh(self.stage1_res.cal_thresh_df)
                    )
                all_m_cols = [m for m in markers if m in work_df.columns] or avail_rm
                is_asinh = _is_already_arcsinh(
                    work_df[all_m_cols].apply(pd.to_numeric, errors="coerce"),
                    already_arcsinh=cal_is_asinh,
                )
                raw_expr = (
                    work_df[avail_rm]
                    .apply(pd.to_numeric, errors="coerce")
                    .fillna(0.0)
                    .to_numpy(dtype=float)
                )
                if is_asinh:
                    expr_mat = raw_expr
                else:
                    cof = max(float(self.spin_cofactor.value()), 1e-6)
                    expr_mat = np.arcsinh(np.maximum(raw_expr, 0.0) / cof)
                work_df["_expr_score"] = np.mean(expr_mat, axis=1)
                sorted_df = work_df.sort_values("_expr_score", ascending=False)
                sampled = (
                    sorted_df.head(limit_n).copy() if limit_n is not None else sorted_df.copy()
                )
            else:
                sampled = work_df.head(limit_n).copy() if limit_n is not None else work_df.copy()

        if not sampled.empty:
            sampled["_studio_source"] = "stage2"
            sampled["_studio_df_idx"] = list(sampled.index)
        sampled.attrs["markers"] = markers
        sampled.attrs["title"] = title
        if max_cells is None:
            self._stage2_gallery_pool_df = sampled
        return sampled

    def _update_stage2_canvas_nav(self) -> Tuple[pd.DataFrame, str, str]:
        """Compute current Step 2 slice, grid mode, and nav label from gallery pool."""
        pool = self._stage2_gallery_pool_df
        mode_choice = (
            self.combo_stage2_canvas_mode.currentText()
            if hasattr(self, "combo_stage2_canvas_mode")
            else "Selected Type Grid"
        )
        grid_mode = (
            GRID_MODE_MARKER_SPLIT
            if mode_choice == "Marker Split"
            else GRID_MODE_SELECTED_CLUSTER
        )
        n_cells = len(pool) if pool is not None else 0
        if n_cells == 0:
            nav_txt = (
                "Cell 0 / 0"
                if grid_mode == GRID_MODE_MARKER_SPLIT
                else "Batch 0 / 0 (0 cells)"
            )
            if hasattr(self, "lbl_stage2_canvas_nav"):
                self.lbl_stage2_canvas_nav.setText(nav_txt)
            if hasattr(self, "btn_stage2_prev"):
                self.btn_stage2_prev.setEnabled(False)
            if hasattr(self, "btn_stage2_next"):
                self.btn_stage2_next.setEnabled(False)
            return pd.DataFrame(), grid_mode, nav_txt

        if grid_mode == GRID_MODE_MARKER_SPLIT:
            self._stage2_cell_idx = max(0, min(int(self._stage2_cell_idx), n_cells - 1))
            slice_df = pool.iloc[self._stage2_cell_idx : self._stage2_cell_idx + 1].copy()
            nav_txt = f"Cell {self._stage2_cell_idx + 1} / {n_cells:,}"
            can_prev = self._stage2_cell_idx > 0
            can_next = self._stage2_cell_idx + 1 < n_cells
        else:
            batch_sz = max(1, int(self._stage2_batch_size))
            n_batches = max(1, int(np.ceil(n_cells / batch_sz)))
            self._stage2_batch_idx = max(0, min(int(self._stage2_batch_idx), n_batches - 1))
            start = self._stage2_batch_idx * batch_sz
            end = min(n_cells, start + batch_sz)
            slice_df = pool.iloc[start:end].copy()
            nav_txt = f"Batch {self._stage2_batch_idx + 1} / {n_batches} ({n_cells:,} cells)"
            can_prev = self._stage2_batch_idx > 0
            can_next = self._stage2_batch_idx + 1 < n_batches

        slice_df.attrs = dict(pool.attrs)
        if hasattr(self, "lbl_stage2_canvas_nav"):
            self.lbl_stage2_canvas_nav.setText(nav_txt)
        if hasattr(self, "btn_stage2_prev"):
            self.btn_stage2_prev.setEnabled(can_prev)
        if hasattr(self, "btn_stage2_next"):
            self.btn_stage2_next.setEnabled(can_next)
        return slice_df, grid_mode, nav_txt

    def _project_stage2_canvas(
        self,
        *,
        reset_camera: bool = True,
        rebuild_pool: bool = True,
    ) -> bool:
        if rebuild_pool or self._stage2_gallery_pool_df.empty:
            self._build_stage2_gallery_cells(max_cells=None)
        slice_df, grid_mode, _ = self._update_stage2_canvas_nav()
        if slice_df.empty:
            self.lbl_stage2_canvas_status.setText("No matching cells available for preview.")
            self.lbl_stage2_canvas_status.setVisible(True)
            self._update_header_status("No matching cells for IRIS Canvas preview", is_error=True)
            return False

        markers = self._canvas_projection_markers(
            grid_mode, base_markers=slice_df.attrs.get("markers")
        )
        title = str(slice_df.attrs.get("title") or "Model Validation Cells")
        slice_df = self._stamp_studio_top2_badges(slice_df)

        self._sync_patch_provider_counts()
        self.canvas_grid_ctrl.set_ctx(self.ctx)
        self.canvas_grid_ctrl.page_idx = 0
        if hasattr(self, "spin_patch_radius"):
            self.canvas_grid_ctrl.radius = self._get_patch_radius_px()
        self._apply_contour_style_to_ctrl()
        self._active_canvas_source = "stage2"
        self._projected_queue_signature = None
        if hasattr(self.canvas_grid_ctrl, "hud_review_mode"):
            self.canvas_grid_ctrl.hud_review_mode = False
        ok = self.canvas_grid_ctrl.project_grid(
            grid_mode,
            slice_df,
            markers=markers,
            title=title,
            active_row_pos=0,
            reset_camera=reset_camera,
        )
        if (
            ok
            and hasattr(self, "chk_auto_focus_channels")
            and self.chk_auto_focus_channels.isChecked()
        ):
            self.focus_defining_channels()
        return bool(ok)

    def _step_stage2_canvas(self, delta: int) -> bool:
        if self._stage2_gallery_pool_df.empty:
            self._build_stage2_gallery_cells(max_cells=None)
        pool = self._stage2_gallery_pool_df
        if pool is None or pool.empty:
            return False
        mode_choice = (
            self.combo_stage2_canvas_mode.currentText()
            if hasattr(self, "combo_stage2_canvas_mode")
            else "Selected Type Grid"
        )
        step = int(delta)
        if mode_choice == "Marker Split":
            nxt = self._stage2_cell_idx + step
            if not (0 <= nxt < len(pool)):
                return False
            self._stage2_cell_idx = nxt
        else:
            batch_sz = max(1, int(self._stage2_batch_size))
            n_batches = max(1, int(np.ceil(len(pool) / batch_sz)))
            nxt = self._stage2_batch_idx + step
            if not (0 <= nxt < n_batches):
                return False
            self._stage2_batch_idx = nxt

        self._update_stage2_canvas_nav()
        if self.canvas_grid_ctrl.is_active and self._active_canvas_source == "stage2":
            return self._project_stage2_canvas(reset_camera=False, rebuild_pool=False)
        self._emit_review_state()
        return True

    def _on_stage2_prev_clicked(self) -> bool:
        return self._step_stage2_canvas(-1)

    def _on_stage2_next_clicked(self) -> bool:
        return self._step_stage2_canvas(1)

    def _on_stage2_gallery_filter_changed(self, *_args: Any) -> None:
        self._stage2_batch_idx = 0
        self._stage2_cell_idx = 0
        if self.canvas_grid_ctrl.is_active and self._active_canvas_source == "stage2":
            self._project_stage2_canvas(reset_camera=False, rebuild_pool=True)
        else:
            self._build_stage2_gallery_cells(max_cells=None)
            self._update_stage2_canvas_nav()

    def _on_stage2_canvas_mode_changed(self, *_args: Any) -> None:
        if self.canvas_grid_ctrl.is_active and self._active_canvas_source == "stage2":
            self._project_stage2_canvas(reset_camera=False, rebuild_pool=False)
        else:
            self._update_stage2_canvas_nav()

    def _on_stage2_show_canvas_clicked(self) -> bool:
        return self._project_stage2_canvas(reset_camera=True, rebuild_pool=True)

    def _on_stage2_exit_canvas_clicked(self) -> bool:
        return self.exit_iris_canvas_grid()

    # Stage 3 execution & views

    def _on_run_stage3_clicked(self) -> None:
        if self.stage2_res is None:
            self._update_header_status("Train or load Stage 2 models first", is_error=True)
            return
        if self.raw_df is None or self.raw_df.empty:
            self.refresh_from_iris()
        if self.raw_df is None or self.raw_df.empty:
            self._update_header_status("No cohort table loaded for Stage 3", is_error=True)
            return

        cfg = self._build_config(use_stage3_margin=True)
        s2_res = self.stage2_res
        prior_cur = self.prior_widget.get_prior()
        if prior_cur.empty:
            prior_cur = self.prior_df if self.prior_df is not None else pd.DataFrame()
        s2_prior = getattr(s2_res, "prior", None)
        if s2_prior is not None and not s2_prior.empty:
            if prior_cur.empty or (
                self.stage1_res is not None
                and list(prior_cur.index) != list(s2_prior.index)
            ):
                prior_cur = s2_prior.copy()
        if (
            self.stage1_res is not None
            and getattr(self.stage1_res, "prior", None) is not None
            and not self.stage1_res.prior.empty
            and list(prior_cur.index) != list(self.stage1_res.prior.index)
        ):
            prior_cur = self.stage1_res.prior.copy()
        selected = [m for m in cfg.model_names if m in s2_res.models] or list(s2_res.models.keys())

        if self.stage1_res is not None:
            df_eval = self.stage1_res.df_eb.copy()
            cal_thresh_df = self.stage1_res.cal_thresh_df
            scores_df = self.stage1_res.scores_df
            adata_ref = self.stage1_res.adata
        else:
            df_eval, _ = prepare_cohort_dataframe(
                self.raw_df,
                markers=s2_res.phenotyping_markers,
                include_morphology=s2_res.include_morphology,
            )
            cal_thresh_df = None
            scores_df = None
            if not prior_cur.empty and all(m in df_eval.columns for m in prior_cur.columns):
                cal_ref = fit_prior_calibrator(
                    df_eval,
                    prior_cur,
                    cofactor=cfg.arcsinh_cofactor,
                    spillover_q=cfg.spillover_quantile,
                    random_state=cfg.random_state,
                )
                cal_res = apply_prior_calibrator(df_eval, cal_ref)
                cal_thresh_df = cal_res["calibration_df"]
            adata_ref = self.adata

        al_support = None
        if self.df_working is not None and "review_status" in self.df_working.columns:
            _, rev_c = self._ensure_working_cache()
            rev_pos = np.flatnonzero(rev_c == 1)
            if rev_pos.size > 0:
                rev_only = self.df_working.iloc[rev_pos]
                al_support = compute_al_graduation_support(
                    rev_only,
                    df_eval,
                    cal_thresh_df,
                    prior_cur if not prior_cur.empty else None,
                    cofactor=cfg.arcsinh_cofactor,
                    conflict_thresh=cfg.conflict_violation_threshold,
                )

        self._set_busy(True, "Running consensus inference & triage...")

        def _compute() -> Stage3Result:
            return run_stage3_ensemble(
                df_eval,
                s2_res,
                cal_thresh_df=cal_thresh_df,
                prior=(prior_cur if not prior_cur.empty else None),
                scores_df=scores_df,
                model_names=selected,
                config=cfg,
                al_support=al_support,
                adata=adata_ref,
                compute_evaluations=True,
            )

        def _on_done(res: Stage3Result) -> None:
            self._set_busy(False)
            self._on_stage3_done(res)

        def _on_error(exc: Exception) -> None:
            self._set_busy(False)
            self._update_header_status(f"Stage 3 failed: {exc}", is_error=True)
            iris_log("IRIS-Phenotyper", "HITL Ensemble", f"Stage 3 error: {exc}", level="ERROR")

        self._run_background_or_sync(
            _compute,
            _on_done,
            _on_error,
            error_title="Stage 3 Ensemble Error",
            error_prefix="Stage 3 inference failed:",
        )

    def _on_auto_pan_neg_toggled(self, checked: bool) -> None:
        if self.df_working is None or self.df_working.empty:
            return
        attrs = dict(self.df_working.attrs)
        self.df_working = apply_pan_negative_auto_unassign(
            self.df_working, enabled=bool(checked)
        )
        self.df_working.attrs = attrs
        self._invalidate_stage4_caches()
        if self.adata is not None and len(self.adata) == len(self.df_working):
            for col in ("review_status", "final_phenotype"):
                if col in self.df_working.columns:
                    self.adata.obs[col] = self.df_working[col].to_numpy()
        self._queue_page_idx = 0
        self._refresh_review_queue()
        self._update_header_status()

    def _sync_df_working_from_stage3(self, s3_res: Stage3Result) -> None:
        new_df = initialize_review_table(
            s3_res.df_pred,
            self.df_working,
            auto_assign_pan_negative=bool(self.chk_auto_pan_neg.isChecked()),
            config=self._build_config(),
        )
        new_df.attrs["ensemble_probs"] = s3_res.ensemble_probs
        new_df.attrs["ensemble_weights"] = dict(s3_res.ensemble_weights)
        new_df.attrs["ensemble_classes"] = list(s3_res.class_names)
        self.df_working = new_df
        self._invalidate_stage4_caches()
        self._sync_patch_provider_counts()

    def _record_convergence_snapshot(self, df_pred: pd.DataFrame, *, round_num: int) -> None:
        conf_s = df_pred["confidence_level"].astype(str)
        n_seeds = (
            int(self.stage1_res.summary["n_seeds"])
            if self.stage1_res is not None
            else int(df_pred.get("is_high_confidence", pd.Series(False)).fillna(False).sum())
        )
        n_classes = (
            len(self.stage3_res.class_names)
            if self.stage3_res is not None
            else int(df_pred["ensemble_label"].nunique())
        )
        row = {
            "round": int(round_num),
            "corpus_size": n_seeds,
            "n_classes": n_classes,
            "n_reviewed_added": int(
                ((conf_s == "HUMAN_VERIFIED") | (conf_s == "VERIFIED_UNASSIGNED")).sum()
            ),
            "n_high_confidence": int((conf_s == "HIGH").sum()),
            "n_pending_review": int((conf_s == "LOW").sum()),
            "n_human_verified": int((conf_s == "HUMAN_VERIFIED").sum()),
            "n_verified_unassigned": int((conf_s == "VERIFIED_UNASSIGNED").sum()),
        }
        if self.convergence_df.empty:
            self.convergence_df = pd.DataFrame([row])
        elif int(round_num) not in set(self.convergence_df["round"].astype(int)):
            self.convergence_df = pd.concat(
                [self.convergence_df, pd.DataFrame([row])], ignore_index=True
            )

    def _on_stage3_done(self, res: Stage3Result) -> None:
        self.stage3_res = res
        self._sync_df_working_from_stage3(res)
        self._record_convergence_snapshot(res.df_pred, round_num=self.review_round)

        # Populate weights table
        weights_rows = []
        quals = self.stage2_res.model_qualities if self.stage2_res else {}
        for mname, w in res.ensemble_weights.items():
            weights_rows.append(
                {
                    "Model": _MODEL_DISPLAY_NAMES.get(mname, mname),
                    "Weight (%)": round(float(w) * 100.0, 2),
                    "Quality": round(float(quals.get(mname, 1.0)), 4),
                }
            )
        _populate_table_from_df(self.table_ensemble_weights, pd.DataFrame(weights_rows))

        conf_s = res.df_pred["confidence_level"].astype(str)
        self.lbl_stage3_status.setText(
            f"Consensus complete: {len(res.df_pred):,} cells | "
            f"HIGH={int((conf_s == 'HIGH').sum()):,}, "
            f"LOW={int((conf_s == 'LOW').sum()):,}, "
            f"HUMAN_VERIFIED={int((conf_s == 'HUMAN_VERIFIED').sum()):,}"
        )

        self._render_stage3_diagnostics()
        self._refresh_stage2_gallery_selectors()
        self._refresh_review_filters_and_queue()
        self._refresh_adjudicate_label_combo()
        self._render_tab5_convergence()
        self._sync_stepper_buttons()
        self._update_header_status("Step 3 complete")
        self._emit_review_state()
        iris_log(
            "IRIS-Phenotyper",
            "HITL Ensemble",
            f"Stage 3 complete on {len(res.df_pred):,} cells "
            f"(HIGH={(conf_s == 'HIGH').sum():,}, LOW={(conf_s == 'LOW').sum():,}).",
        )

    def _compute_stage3_plot_payload(
        self, view_name: str
    ) -> Tuple[Optional[Callable[..., None]], Optional[pd.DataFrame], List[str]]:
        if self.stage3_res is None:
            return None, None, []
        res = self.stage3_res
        df_p = res.df_pred

        if view_name == "Confidence Composition":
            ct_counts = (
                df_p.groupby(["ensemble_label", "confidence_level"])
                .size()
                .unstack(fill_value=0)
            )
            tbl = ct_counts.reset_index()

            def _plot(fig: Figure, is_dark: bool, _cmap_name: str = "Auto") -> None:
                fg = "#E0E0E0" if is_dark else "#111111"
                bg = "#14161d" if is_dark else "#FFFFFF"
                fig.patch.set_facecolor(bg)
                ax = fig.add_subplot(111)
                ax.set_facecolor(bg)
                if ct_counts.empty:
                    return
                y = np.arange(len(ct_counts))
                left = np.zeros(len(ct_counts), dtype=float)
                for lvl in ("HIGH", "HUMAN_VERIFIED", "LOW", "VERIFIED_UNASSIGNED"):
                    if lvl not in ct_counts.columns:
                        continue
                    vals = ct_counts[lvl].to_numpy(dtype=float)
                    ax.barh(
                        y,
                        vals,
                        left=left,
                        color=_CONF_COLORS.get(lvl, "#607D8B"),
                        label=lvl,
                        alpha=0.92,
                    )
                    left += vals
                ax.set_yticks(y)
                ax.set_yticklabels(list(ct_counts.index.astype(str)), color=fg, fontsize=8.5)
                ax.set_xlabel("Cell Count", color=fg)
                ax.set_title(
                    "Ensemble Predictions & Confidence Composition", color=fg, fontweight="bold"
                )
                ax.legend(frameon=False, labelcolor=fg)
                ax.tick_params(colors=fg)
                for sp in ("top", "right"):
                    ax.spines[sp].set_visible(False)

            return _plot, tbl, list(ct_counts.index.astype(str))

        if view_name == "Pairwise Model Agreement":
            mat = res.pairwise_agreement.copy()
            if mat.empty:
                return None, pd.DataFrame(), []

            def _plot(fig: Figure, is_dark: bool, cmap_name: str = "Auto") -> None:
                eff_cmap = cmap_name if (cmap_name and cmap_name != "Auto") else "YlGnBu"
                PhenotyperDiagnosticDialog._draw_heatmap_matrix(
                    fig,
                    mat * 100.0,
                    cmap_name=eff_cmap,
                    vmin=0.0,
                    vmax=100.0,
                    cbar_label="Pairwise Agreement (%)",
                    title="Base Model Pairwise Agreement (%)",
                    xlabel="Model",
                    ylabel="Model",
                    fmt=".1f",
                    is_dark=is_dark,
                )

            return _plot, mat.reset_index(), list(mat.index.astype(str))

        if view_name == "Triage Breakdown":
            tcat_df = (
                res.triage_category_summary.copy()
                if getattr(res, "triage_category_summary", None) is not None
                and not res.triage_category_summary.empty
                else pd.DataFrame()
            )
            if not tcat_df.empty:
                def _plot(fig: Figure, is_dark: bool, _cmap_name: str = "Auto") -> None:
                    fg = "#E0E0E0" if is_dark else "#111111"
                    bg = "#14161d" if is_dark else "#FFFFFF"
                    fig.patch.set_facecolor(bg)
                    ax = fig.add_subplot(111)
                    ax.set_facecolor(bg)
                    disp_df = tcat_df.iloc[::-1].reset_index(drop=True)
                    labels = [
                        f"{r['triage_category']} [{r['confidence_tier']}]"
                        for _, r in disp_df.iterrows()
                    ]
                    colors = [
                        _CATEGORY_COLORS.get(str(r["triage_category"]), "#607D8B")
                        for _, r in disp_df.iterrows()
                    ]
                    y = np.arange(len(disp_df))
                    ax.barh(y, disp_df["n_cells"], color=colors, alpha=0.92)
                    for idx_r, r in disp_df.iterrows():
                        ax.text(
                            float(r["n_cells"]) * 1.01,
                            idx_r,
                            f"{int(r['n_cells']):,} ({float(r['pct_cells']):.1f}%)",
                            va="center",
                            ha="left",
                            color=fg,
                            fontsize=8,
                        )
                    ax.set_yticks(y)
                    ax.set_yticklabels(labels, color=fg, fontsize=8.5)
                    ax.set_xlim(0.0, max(float(disp_df["n_cells"].max()) * 1.24, 1.0))
                    ax.set_xlabel("Cell Count", color=fg)
                    ax.set_title(
                        "Stage 3 Consolidated Triage Category Breakdown",
                        color=fg,
                        fontweight="bold",
                    )
                    ax.tick_params(colors=fg)
                    for sp in ("top", "right"):
                        ax.spines[sp].set_visible(False)

                return (
                    _plot,
                    tcat_df,
                    list(tcat_df["triage_category"].astype(str)),
                )

            t_df = res.triage_summary.copy()

            def _plot(fig: Figure, is_dark: bool, _cmap_name: str = "Auto") -> None:
                fg = "#E0E0E0" if is_dark else "#111111"
                bg = "#14161d" if is_dark else "#FFFFFF"
                fig.patch.set_facecolor(bg)
                ax = fig.add_subplot(111)
                ax.set_facecolor(bg)
                if t_df.empty:
                    return
                labels = [
                    f"{r['confidence_level']}: {r['triage_reason']}" for _, r in t_df.iterrows()
                ]
                colors = [
                    _CONF_COLORS.get(str(r["confidence_level"]), "#607D8B")
                    for _, r in t_df.iterrows()
                ]
                y = np.arange(len(t_df))
                ax.barh(y, t_df["Count"], color=colors, alpha=0.9)
                ax.set_yticks(y)
                ax.set_yticklabels(labels, color=fg, fontsize=8)
                ax.set_xlabel("Cell Count", color=fg)
                ax.set_title("Stage 3 Triage Reason Breakdown", color=fg, fontweight="bold")
                ax.tick_params(colors=fg)
                for sp in ("top", "right"):
                    ax.spines[sp].set_visible(False)

            return _plot, t_df, list(t_df["triage_reason"].astype(str)) if not t_df.empty else []

        if view_name == "5-Tier Generalizability":
            tier_df = res.tier_summary.copy() if res.tier_summary is not None else pd.DataFrame()

            def _plot(fig: Figure, is_dark: bool, _cmap_name: str = "Auto") -> None:
                fg = "#E0E0E0" if is_dark else "#111111"
                bg = "#14161d" if is_dark else "#FFFFFF"
                fig.patch.set_facecolor(bg)
                ax = fig.add_subplot(111)
                ax.set_facecolor(bg)
                if tier_df.empty:
                    ax.text(
                        0.5, 0.5, "5-Tier summary unavailable.", ha="center", va="center", color=fg
                    )
                    return
                x = np.arange(len(tier_df))
                ax.bar(x, tier_df["pct_high"].fillna(0.0), color=COLOR_INFO, alpha=0.9)
                ax.set_xticks(x)
                ax.set_xticklabels(tier_df["tier"], rotation=25, ha="right", color=fg, fontsize=8)
                ax.set_ylim(0.0, 108.0)
                ax.set_ylabel("HIGH Confidence (%)", color=fg)
                ax.set_title("5-Tier Certainty Stratification", color=fg, fontweight="bold")
                ax.tick_params(colors=fg)
                for sp in ("top", "right"):
                    ax.spines[sp].set_visible(False)

            return _plot, tier_df, list(tier_df["tier"].astype(str)) if not tier_df.empty else []

        # Per-Core Concordance
        core_df = (
            res.per_core_summary.copy() if res.per_core_summary is not None else pd.DataFrame()
        )

        def _plot(fig: Figure, is_dark: bool, _cmap_name: str = "Auto") -> None:
            fg = "#E0E0E0" if is_dark else "#111111"
            bg = "#14161d" if is_dark else "#FFFFFF"
            fig.patch.set_facecolor(bg)
            ax = fig.add_subplot(111)
            ax.set_facecolor(bg)
            if core_df.empty:
                ax.text(
                    0.5, 0.5, "Per-core summary unavailable.", ha="center", va="center", color=fg
                )
                return
            x = np.arange(len(core_df))
            ax.bar(x, core_df["pct_high"].fillna(0.0), color=CONFIDENCE_HIGH_COLOR, alpha=0.9)
            ax.set_xticks(x)
            ax.set_xticklabels(core_df[GROUP_COL], rotation=35, ha="right", color=fg, fontsize=8)
            ax.set_ylim(0.0, 108.0)
            ax.set_ylabel("HIGH Confidence (%)", color=fg)
            ax.set_title("Per-Core / Per-Sample Ensemble Coverage", color=fg, fontweight="bold")
            ax.tick_params(colors=fg)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)

        return _plot, core_df, list(core_df[GROUP_COL].astype(str)) if not core_df.empty else []

    def _render_stage3_diagnostics(self) -> None:
        view_name = self.combo_stage3_view.currentText()
        plot_fn, tbl, _ = self._compute_stage3_plot_payload(view_name)
        _populate_table_from_df(self.table_stage3_diag, tbl)
        if plot_fn is None:
            _draw_empty_fig(
                self.fig_stage3,
                self.canvas_stage3,
                "Run Stage 3 Ensemble Inference to inspect ensemble diagnostics.",
            )
            return
        self.fig_stage3.clear()
        plot_fn(self.fig_stage3, True)
        self.fig_stage3.tight_layout()
        self.canvas_stage3.draw_idle()

    # Stage 4 Queue & Canvas Bridge

    def _is_cluster_queue_mode(self) -> bool:
        return self.combo_queue_mode.currentText() in (
            "Expression Clusters",
            "Micro-Cluster Batches",
        )

    def _cluster_resolution_value(self) -> float:
        if not hasattr(self, "combo_cluster_granularity"):
            return 1.0
        txt = self.combo_cluster_granularity.currentText().strip()
        return float(_CLUSTER_GRANULARITY_RESOLUTIONS.get(txt, 1.0))

    def _resolve_probs_row_for_df_idx(self, df_idx: Any) -> Optional[np.ndarray]:
        if self.stage3_res is None or self.df_working is None or df_idx is None:
            return None
        if df_idx not in self.df_working.index:
            return None
        try:
            pos = self.df_working.index.get_loc(df_idx)
            if (
                isinstance(pos, (int, np.integer))
                and 0 <= int(pos) < len(self.stage3_res.ensemble_probs)
            ):
                return self.stage3_res.ensemble_probs[int(pos)]
        except Exception:
            pass
        return None

    def _stamp_studio_top2_badges(self, df: pd.DataFrame) -> pd.DataFrame:
        if df is None or df.empty:
            return df
        out = df.copy()
        class_names = list(self.stage3_res.class_names) if self.stage3_res is not None else None
        badges: List[str] = []
        for idx, row_s in out.iterrows():
            row_dict = row_s.to_dict()
            df_idx = row_dict.get("_studio_df_idx", idx)
            probs_row = self._resolve_probs_row_for_df_idx(df_idx)
            badge = format_cell_top2_badge(row_dict, probs_row=probs_row, class_names=class_names)
            if not badge:
                badge = str(
                    row_dict.get("candidate_label")
                    or row_dict.get("ensemble_label")
                    or row_dict.get("hc_label")
                    or ""
                ).strip()
            badges.append(str(badge))
        out["_studio_top2_badge"] = badges
        return out

    def _ordered_cluster_member_indices(self, mc: HITLMicroCluster) -> List[Any]:
        if self.df_working is None or self.df_working.empty:
            return []
        return list(
            dict.fromkeys(
                idx
                for idx in (*mc.prototype_df_indices, *mc.member_df_indices)
                if idx in self.df_working.index
            )
        )

    def _apply_contour_style_to_ctrl(self) -> None:
        tw = (
            float(self.spin_target_contour_width.value())
            if hasattr(self, "spin_target_contour_width")
            else 2.0
        )
        nw = (
            float(self.spin_neighbor_contour_width.value())
            if hasattr(self, "spin_neighbor_contour_width")
            else 1.2
        )
        nuc_s = str(getattr(self, "_nuclear_contour_style", "Solid") or "Solid")
        cyto_s = str(getattr(self, "_cyto_contour_style", "Dashed") or "Dashed")
        try:
            self.canvas_grid_ctrl.set_contour_style(
                target_width=tw,
                neighbor_width=nw,
                target_color=self._target_contour_hex,
                neighbor_color=self._neighbor_contour_hex,
                nuclear_style=nuc_s,
                cyto_style=cyto_s,
            )
        except TypeError:
            try:
                self.canvas_grid_ctrl.set_contour_style(
                    target_width=tw,
                    neighbor_width=nw,
                    target_color=self._target_contour_hex,
                    neighbor_color=self._neighbor_contour_hex,
                )
            except TypeError:
                self.canvas_grid_ctrl.set_contour_style(
                    width=tw,
                    target_color=self._target_contour_hex,
                    neighbor_color=self._neighbor_contour_hex,
                )

    def _sync_adjudication_button_labels(
        self, candidate_label: str, runner_up_label: str
    ) -> None:
        """Update Accept and Runner-Up button texts from active candidate and runner-up."""
        cand = str(candidate_label or "").strip()
        rup = str(runner_up_label or "").strip()
        if hasattr(self, "btn_accept_candidate"):
            if cand:
                self.btn_accept_candidate.setText(
                    f"Accept: {_truncate_button_label(cand, 18)}"
                )
                self.btn_accept_candidate.setToolTip(f"Accept candidate phenotype: {cand}")
            else:
                self.btn_accept_candidate.setText("Accept")
                self.btn_accept_candidate.setToolTip("Accept top candidate phenotype")
        if hasattr(self, "btn_assign_runner_up"):
            if rup and rup != cand and rup != "Mixed Runner-Up":
                self.btn_assign_runner_up.setText(
                    f"Runner-Up: {_truncate_button_label(rup, 18)}"
                )
                self.btn_assign_runner_up.setToolTip(f"Assign runner-up phenotype: {rup}")
            else:
                self.btn_assign_runner_up.setText("Runner-Up")
                self.btn_assign_runner_up.setToolTip("Assign runner-up candidate phenotype")

    def _emit_review_state(self) -> None:
        """Emit current Stage 4 review and canvas-grid snapshot for docked controls and HUD."""
        snapshot = self.get_review_state_snapshot()
        self._sync_adjudication_button_labels(
            snapshot.get("candidate_label", ""),
            snapshot.get("runner_up_label", ""),
        )
        if hasattr(self, "btn_paint_tiles_mode"):
            paint_val = bool(snapshot.get("paint_mode", False))
            if self.btn_paint_tiles_mode.isChecked() != paint_val:
                self.btn_paint_tiles_mode.blockSignals(True)
                self.btn_paint_tiles_mode.setChecked(paint_val)
                self.btn_paint_tiles_mode.blockSignals(False)
        ctrl = getattr(self, "canvas_grid_ctrl", None)
        if ctrl is not None:
            ctrl._available_phenotypes = list(snapshot.get("phenotypes") or [])
            if hasattr(ctrl, "update_hud_state"):
                try:
                    ctrl.update_hud_state(snapshot)
                except Exception:
                    pass
            self._sync_hud_mirrors()
        if hasattr(self, "reviewStateChanged"):
            self.reviewStateChanged.emit(snapshot)

    def _sync_hud_mirrors(self) -> None:
        """Lazily mirror floating Canvas HUD paint/phenotype changes back into Studio."""
        ctrl = getattr(self, "canvas_grid_ctrl", None)
        hud = getattr(ctrl, "hud", None) if ctrl is not None else None
        if hud is None:
            return
        hud_id = id(hud)
        if hud_id in self._connected_hud_ids:
            return
        self._connected_hud_ids.add(hud_id)
        if hasattr(hud, "btn_hud_paint"):
            hud.btn_hud_paint.toggled.connect(self._on_hud_paint_mirrored)
        if hasattr(hud, "combo_hud_phenotype"):
            hud.combo_hud_phenotype.currentTextChanged.connect(
                self._on_hud_phenotype_mirrored
            )

    def _on_hud_paint_mirrored(self, checked: bool) -> None:
        ctrl = getattr(self, "canvas_grid_ctrl", None)
        hud = getattr(ctrl, "hud", None) if ctrl is not None else None
        if self._syncing_hud_mirrors or getattr(hud, "_syncing_ui", False):
            return
        self._syncing_hud_mirrors = True
        try:
            if hasattr(self, "btn_paint_tiles_mode"):
                val = bool(checked)
                if self.btn_paint_tiles_mode.isChecked() != val:
                    self.btn_paint_tiles_mode.blockSignals(True)
                    self.btn_paint_tiles_mode.setChecked(val)
                    self.btn_paint_tiles_mode.blockSignals(False)
            if hasattr(self, "reviewStateChanged"):
                self.reviewStateChanged.emit(self.get_review_state_snapshot())
        finally:
            self._syncing_hud_mirrors = False

    def _on_hud_phenotype_mirrored(self, text: str) -> None:
        ctrl = getattr(self, "canvas_grid_ctrl", None)
        hud = getattr(ctrl, "hud", None) if ctrl is not None else None
        if self._syncing_hud_mirrors or getattr(hud, "_syncing_ui", False):
            return
        lbl = str(text or "").strip()
        if not lbl:
            return
        self._syncing_hud_mirrors = True
        try:
            if ctrl is not None and hasattr(ctrl, "paint_phenotype"):
                ctrl.paint_phenotype = lbl
            if hasattr(self, "combo_adjudicate_label"):
                idx = self.combo_adjudicate_label.findText(lbl)
                if idx >= 0 and self.combo_adjudicate_label.currentText() != lbl:
                    self.combo_adjudicate_label.blockSignals(True)
                    self.combo_adjudicate_label.setCurrentText(lbl)
                    self.combo_adjudicate_label.blockSignals(False)
            if hasattr(self, "reviewStateChanged"):
                self.reviewStateChanged.emit(self.get_review_state_snapshot())
        finally:
            self._syncing_hud_mirrors = False

    def _current_queue_signature(self) -> Tuple[str, Tuple[Any, ...]]:
        if self._is_cluster_queue_mode():
            return ("clusters", tuple(mc.cluster_id for mc in self._displayed_clusters))
        return ("cells", tuple(self._displayed_queue_indices))

    def _resolve_active_cell_row(self) -> Optional[Dict[str, Any]]:
        """Return dict for primary selected cell or primary cluster prototype."""
        if self.df_working is None or self.df_working.empty:
            return None
        if self._is_cluster_queue_mode():
            clusters = self._selected_clusters()
            if not clusters and self._displayed_clusters:
                clusters = [self._displayed_clusters[0]]
            if not clusters:
                return None
            mc = clusters[0]
            members = self._ordered_cluster_member_indices(mc)
            if not members:
                return None
            pos = max(0, min(int(self._cluster_member_cell_idx), len(members) - 1))
            idx = members[pos]
            row = self.df_working.loc[idx].to_dict()
            row["_studio_cluster_id"] = mc.cluster_id
            row["_studio_df_idx"] = idx
            return row
        rows = self._selected_queue_rows()
        if not rows and self._displayed_queue_indices:
            rows = [0]
        if not rows or not (0 <= rows[0] < len(self._displayed_queue_indices)):
            return None
        df_idx = self._displayed_queue_indices[rows[0]]
        if df_idx not in self.df_working.index:
            return None
        row = self.df_working.loc[df_idx].to_dict()
        row["_studio_df_idx"] = df_idx
        return row

    def _update_stage4_canvas_nav(self, mode_override: Optional[str] = None) -> str:
        """Refresh Step 4 canvas navigation label and Prev/Next button states."""
        nav_txt = "No active target"
        can_prev = False
        can_next = False
        mode = mode_override or (
            self.combo_canvas_grid_mode.currentText()
            if hasattr(self, "combo_canvas_grid_mode")
            else (
                self.canvas_grid_ctrl.active_mode
                if (self.canvas_grid_ctrl.is_active and self.canvas_grid_ctrl.active_mode)
                else GRID_MODE_SELECTED_CLUSTER
            )
        )
        if self.df_working is not None and not self.df_working.empty:
            if self._is_cluster_queue_mode() and self._displayed_clusters:
                sel_rows = self._selected_queue_rows()
                cur_row = sel_rows[0] if sel_rows else 0
                cur_row = max(0, min(cur_row, len(self._displayed_clusters) - 1))
                mc = self._displayed_clusters[cur_row]
                members = self._ordered_cluster_member_indices(mc)
                n_mem = len(members)
                if mode == GRID_MODE_MARKER_SPLIT:
                    self._cluster_member_cell_idx = max(
                        0, min(int(self._cluster_member_cell_idx), max(0, n_mem - 1))
                    )
                    nav_txt = (
                        f"{mc.cluster_id} Cell {self._cluster_member_cell_idx + 1}/{n_mem:,}"
                        if n_mem > 0
                        else f"{mc.cluster_id} (0 cells)"
                    )
                    can_prev = (
                        self._cluster_member_cell_idx > 0
                        or cur_row > 0
                        or self._queue_page_idx > 0
                    )
                    can_next = (
                        self._cluster_member_cell_idx + 1 < n_mem
                        or cur_row + 1 < len(self._displayed_clusters)
                        or self._queue_page_idx + 1 < self._queue_total_pages()
                    )
                elif mode == GRID_MODE_SELECTED_CLUSTER:
                    pg_sz = max(1, int(self._cluster_member_page_size))
                    n_pg = max(1, int(np.ceil(n_mem / pg_sz))) if n_mem > 0 else 0
                    self._cluster_member_page_idx = max(
                        0, min(int(self._cluster_member_page_idx), max(0, n_pg - 1))
                    )
                    nav_txt = (
                        f"{mc.cluster_id} Pg {self._cluster_member_page_idx + 1}/{n_pg} "
                        f"({n_mem:,} cells)"
                        if n_mem > 0
                        else f"{mc.cluster_id} (0 cells)"
                    )
                    can_prev = (
                        self._cluster_member_page_idx > 0
                        or cur_row > 0
                        or self._queue_page_idx > 0
                    )
                    can_next = (
                        self._cluster_member_page_idx + 1 < n_pg
                        or cur_row + 1 < len(self._displayed_clusters)
                        or self._queue_page_idx + 1 < self._queue_total_pages()
                    )
                else:
                    nav_txt = f"{mc.cluster_id} ({cur_row + 1}/{len(self._displayed_clusters)})"
                    can_prev = cur_row > 0 or self._queue_page_idx > 0
                    can_next = (
                        cur_row + 1 < len(self._displayed_clusters)
                        or self._queue_page_idx + 1 < self._queue_total_pages()
                    )
            elif not self._is_cluster_queue_mode() and self._displayed_queue_indices:
                sel_rows = self._selected_queue_rows()
                cur_row = sel_rows[0] if sel_rows else 0
                cur_row = max(0, min(cur_row, len(self._displayed_queue_indices) - 1))
                nav_txt = f"Cell {cur_row + 1}/{len(self._displayed_queue_indices)}"
                can_prev = cur_row > 0 or self._queue_page_idx > 0
                can_next = (
                    cur_row + 1 < len(self._displayed_queue_indices)
                    or self._queue_page_idx + 1 < self._queue_total_pages()
                )

        if hasattr(self, "lbl_stage4_canvas_nav"):
            self.lbl_stage4_canvas_nav.setText(nav_txt)
        if hasattr(self, "btn_stage4_canvas_prev"):
            self.btn_stage4_canvas_prev.setEnabled(can_prev)
        if hasattr(self, "btn_stage4_canvas_next"):
            self.btn_stage4_canvas_next.setEnabled(can_next)
        return nav_txt

    def _canvas_projection_markers(
        self,
        mode: str,
        *,
        base_markers: Optional[Sequence[str]] = None,
    ) -> List[str]:
        """Return ordered markers to project onto the IRIS canvas for *mode*."""
        if base_markers is not None:
            base = [str(m).strip() for m in base_markers if str(m).strip()]
        else:
            base = (
                list(self.stage1_res.phenotyping_markers)
                if self.stage1_res is not None
                else self._active_phenotyping_markers()
            )
        if mode == GRID_MODE_MARKER_SPLIT:
            return base
        seen = set(base)
        nuclear_extras = [
            m
            for m in self._available_markers
            if m not in seen
            and is_nuclear_counterstain_marker(m)
            and _normalize_role_key(self.channel_roles.get(m, "technical")) != "exclude"
        ]
        return [*nuclear_extras, *base]

    def _build_stage4_canvas_payload(
        self, mode: str
    ) -> Tuple[pd.DataFrame, int, List[str], str]:
        """Build ``(items_df, active_row_pos, markers, title)`` for Step 4 Canvas Grid."""
        markers = self._canvas_projection_markers(mode)
        if self.df_working is None or self.df_working.empty:
            return pd.DataFrame(), 0, markers, mode

        max_tiles = max(1, int(self.canvas_grid_ctrl.max_tiles_per_page))
        sel_rows = self._selected_queue_rows()
        cur_row = sel_rows[0] if sel_rows else 0

        if mode == GRID_MODE_MARKER_SPLIT:
            active_row = self._resolve_active_cell_row()
            if active_row is None:
                return pd.DataFrame(), 0, markers, mode
            active_row["_studio_source"] = "stage4"
            cid = self._extract_row_cell_id(active_row)
            title = f"Marker Split | Cell {cid if cid is not None else '?'}"
            return pd.DataFrame([active_row]), 0, markers, title

        if self._is_cluster_queue_mode():
            if not self._displayed_clusters:
                return pd.DataFrame(), 0, markers, mode
            if mode == GRID_MODE_SELECTED_CLUSTER:
                clusters = self._selected_clusters()
                mc = clusters[0] if clusters else self._displayed_clusters[0]
                all_members = self._ordered_cluster_member_indices(mc)
                pg_sz = min(max(1, int(self._cluster_member_page_size)), max_tiles)
                n_pg = max(1, int(np.ceil(len(all_members) / pg_sz))) if all_members else 1
                self._cluster_member_page_idx = max(
                    0, min(int(self._cluster_member_page_idx), n_pg - 1)
                )
                start = self._cluster_member_page_idx * pg_sz
                end = min(len(all_members), start + pg_sz)
                cand_indices = all_members[start:end]
                rows_out: List[Dict[str, Any]] = []
                for idx in cand_indices:
                    r = self.df_working.loc[idx].to_dict()
                    r["_studio_source"] = "stage4"
                    r["_studio_cluster_id"] = mc.cluster_id
                    r["_studio_df_idx"] = idx
                    rows_out.append(r)
                disp_lbl = getattr(mc, "display_name", "") or mc.candidate_label
                title = (
                    f"{mc.cluster_id} | {disp_lbl} "
                    f"(Pg {self._cluster_member_page_idx + 1}/{n_pg}, {mc.n_cells:,} cells)"
                )
                return pd.DataFrame(rows_out), 0, markers, title

            # GRID_MODE_ALL_CLUSTERS
            rows_out = []
            active_pos = 0
            for q_pos, mc in enumerate(self._displayed_clusters[:max_tiles]):
                rep_idx = next(
                    (
                        idx
                        for idx in (*mc.prototype_df_indices, *mc.member_df_indices)
                        if idx in self.df_working.index
                    ),
                    None,
                )
                if rep_idx is None:
                    continue
                if q_pos == cur_row:
                    active_pos = len(rows_out)
                r = self.df_working.loc[rep_idx].to_dict()
                r["candidate_label"] = mc.candidate_label
                r["_studio_source"] = "stage4"
                r["_studio_cluster_id"] = mc.cluster_id
                r["_studio_queue_row"] = q_pos
                r["_studio_df_idx"] = rep_idx
                rows_out.append(r)
            return pd.DataFrame(rows_out), active_pos, markers, "Expression Clusters"

        # Individual Cells queue mode
        if not self._displayed_queue_indices:
            return pd.DataFrame(), 0, markers, mode
        all_valid = [idx for idx in self._displayed_queue_indices if idx in self.df_working.index]
        if not all_valid:
            return pd.DataFrame(), 0, markers, mode
        cur_clamped = max(0, min(cur_row, len(all_valid) - 1))
        page_start = (cur_clamped // max_tiles) * max_tiles
        valid_indices = all_valid[page_start : page_start + max_tiles]
        rows_out = []
        active_pos = 0
        sel_df_idx = all_valid[cur_clamped]
        for local_i, idx in enumerate(valid_indices):
            if idx == sel_df_idx:
                active_pos = len(rows_out)
            r = self.df_working.loc[idx].to_dict()
            r["_studio_source"] = "stage4"
            r["_studio_queue_row"] = page_start + local_i
            r["_studio_df_idx"] = idx
            rows_out.append(r)
        return pd.DataFrame(rows_out), active_pos, markers, "Review Cells"

    def _project_stage4_canvas(
        self,
        *,
        grid_mode: Optional[str] = None,
        reset_camera: bool = True,
    ) -> bool:
        if grid_mode is not None and grid_mode in _ACTIVE_CANVAS_MODES:
            self.combo_canvas_grid_mode.blockSignals(True)
            self.combo_canvas_grid_mode.setCurrentText(grid_mode)
            self.combo_canvas_grid_mode.blockSignals(False)

        if grid_mode == GRID_MODE_ALL_CLUSTERS:
            mode = GRID_MODE_ALL_CLUSTERS
        else:
            mode = self.combo_canvas_grid_mode.currentText()
            if mode not in _ACTIVE_CANVAS_MODES:
                mode = GRID_MODE_SELECTED_CLUSTER

        self._sync_patch_provider_counts()
        self.canvas_grid_ctrl.set_ctx(self.ctx)
        self.canvas_grid_ctrl.page_idx = 0
        self.canvas_grid_ctrl.radius = self._get_patch_radius_px()
        self._apply_contour_style_to_ctrl()

        items_df, active_pos, markers, title = self._build_stage4_canvas_payload(mode)
        self._update_stage4_canvas_nav(mode_override=mode)
        if items_df.empty:
            self.lbl_canvas_grid_status.setText("No cells available to project.")
            self._emit_review_state()
            return False

        items_df = self._stamp_studio_top2_badges(items_df)
        self._active_canvas_source = "stage4"
        self._projected_queue_signature = self._current_queue_signature()
        if (
            not self._is_cluster_queue_mode()
            or self._last_inspected_cluster_id != self._painted_cluster_id
        ):
            self._painted_df_indices_in_grid.clear()
            self._painted_cluster_id = None
        if hasattr(self.canvas_grid_ctrl, "hud_review_mode"):
            self.canvas_grid_ctrl.hud_review_mode = True
        self.canvas_grid_ctrl._available_phenotypes = self._get_adjudication_phenotype_options()
        if hasattr(self, "combo_adjudicate_label") and hasattr(
            self.canvas_grid_ctrl, "paint_phenotype"
        ):
            self.canvas_grid_ctrl.paint_phenotype = (
                self.combo_adjudicate_label.currentText().strip()
            )
        ok = self.canvas_grid_ctrl.project_grid(
            mode,
            items_df,
            markers=markers,
            title=title,
            active_row_pos=active_pos,
            reset_camera=reset_camera,
        )
        if not ok:
            self._projected_queue_signature = None
        else:
            if (
                hasattr(self, "chk_auto_focus_channels")
                and self.chk_auto_focus_channels.isChecked()
            ):
                self.focus_defining_channels()
            self._emit_review_state()
        return bool(ok)

    def show_on_iris_canvas(self, grid_mode: Optional[str] = None) -> bool:
        """Project the active Stage 4 review queue/selection onto the main IRIS canvas."""
        return self._project_stage4_canvas(grid_mode=grid_mode, reset_camera=True)

    def exit_iris_canvas_grid(self) -> bool:
        """Exit the active IRIS canvas patch grid and restore slide layers & camera."""
        ok = bool(self.canvas_grid_ctrl.exit_grid())
        self._projected_queue_signature = None
        self._painted_df_indices_in_grid.clear()
        self._painted_cluster_id = None
        if hasattr(self, "btn_paint_tiles_mode") and self.btn_paint_tiles_mode.isChecked():
            self.btn_paint_tiles_mode.blockSignals(True)
            self.btn_paint_tiles_mode.setChecked(False)
            self.btn_paint_tiles_mode.blockSignals(False)
        self._emit_review_state()
        return ok

    def fit_canvas_grid(self) -> bool:
        """Fit the Napari camera tightly to the currently projected patch grid."""
        return bool(self.canvas_grid_ctrl.fit_to_grid())

    def set_grid_dimensions(self, rows: int, cols: int) -> None:
        """Set synced grid rows x cols across Step 2, Step 4, and the IRIS canvas controller."""
        r = max(1, min(8, int(rows)))
        c = max(1, min(10, int(cols)))
        if self._syncing_grid_dims:
            return
        self._syncing_grid_dims = True
        try:
            self._grid_rows = r
            self._grid_cols = c
            page_sz = r * c
            self._stage2_batch_size = page_sz
            self._cluster_member_page_size = page_sz
            for sp_r in (
                getattr(self, "spin_grid_rows", None),
                getattr(self, "spin_stage2_grid_rows", None),
            ):
                if sp_r is not None:
                    sp_r.blockSignals(True)
                    sp_r.setValue(r)
                    sp_r.blockSignals(False)
            for sp_c in (
                getattr(self, "spin_grid_cols", None),
                getattr(self, "spin_stage2_grid_cols", None),
            ):
                if sp_c is not None:
                    sp_c.blockSignals(True)
                    sp_c.setValue(c)
                    sp_c.blockSignals(False)
            if hasattr(self.canvas_grid_ctrl, "set_grid_dimensions"):
                self.canvas_grid_ctrl.set_grid_dimensions(r, c)
            else:
                self.canvas_grid_ctrl.max_tiles_per_page = page_sz
        finally:
            self._syncing_grid_dims = False

        if self.canvas_grid_ctrl.is_active:
            if self._active_canvas_source == "stage2":
                self._project_stage2_canvas(reset_camera=True, rebuild_pool=False)
            else:
                self._project_stage4_canvas(reset_camera=True)
        else:
            self._update_stage2_canvas_nav()
            self._update_stage4_canvas_nav()
        self._emit_review_state()

    def set_compartment_contour_styles(self, nuclear_style: str, cyto_style: str) -> None:
        """Set synced nuclear and cytoplasm contour styles across Step 2, Step 4, and canvas."""
        if self._syncing_contour_styles:
            return

        def _norm_style(val: Any, fallback: str) -> str:
            low = str(val or "").strip().lower()
            for opt in CONTOUR_LINE_STYLES:
                if opt.lower() == low:
                    return opt
            return fallback

        nuc = _norm_style(nuclear_style, "Solid")
        cyto = _norm_style(cyto_style, "Dashed")
        self._syncing_contour_styles = True
        try:
            self._nuclear_contour_style = nuc
            self._cyto_contour_style = cyto
            for cb_n in (
                getattr(self, "combo_nuclear_style", None),
                getattr(self, "combo_stage2_nuclear_style", None),
            ):
                if cb_n is not None and cb_n.findText(nuc) >= 0:
                    cb_n.blockSignals(True)
                    cb_n.setCurrentText(nuc)
                    cb_n.blockSignals(False)
            for cb_c in (
                getattr(self, "combo_cyto_style", None),
                getattr(self, "combo_stage2_cyto_style", None),
            ):
                if cb_c is not None and cb_c.findText(cyto) >= 0:
                    cb_c.blockSignals(True)
                    cb_c.setCurrentText(cyto)
                    cb_c.blockSignals(False)
            self._apply_contour_style_to_ctrl()
        finally:
            self._syncing_contour_styles = False
        self._emit_review_state()

    def focus_defining_channels(self) -> List[str]:
        """Show only the defining lineage and nuclear markers on the IRIS canvas grid."""
        avail = list(self.canvas_grid_ctrl.available_channels() or [])
        if not avail:
            avail = list(self._available_markers or self._active_phenotyping_markers())
        if not avail:
            return []

        prior = self.stage1_res.prior if self.stage1_res is not None else self.prior_df
        candidate_label = ""
        runner_up_label = ""
        marker_signature = ""
        row_or_df: Any = None

        if self._active_canvas_source == "stage2" or (
            not self.canvas_grid_ctrl.is_active and self.tabs.currentIndex() == 1
        ):
            ct_choice = (
                self.combo_stage2_gallery_type.currentText().strip()
                if hasattr(self, "combo_stage2_gallery_type")
                else ""
            )
            if ct_choice and ct_choice != "All Phenotypes":
                candidate_label = ct_choice
            if not self._stage2_gallery_pool_df.empty:
                row_or_df = self._stage2_gallery_pool_df
        elif self.df_working is not None and not self.df_working.empty:
            if self._is_cluster_queue_mode() and self._displayed_clusters:
                clusters = self._selected_clusters() or [self._displayed_clusters[0]]
                mc = clusters[0]
                candidate_label = str(mc.candidate_label or "")
                runner_up_label = str(mc.runner_up_label or "")
                marker_signature = str(
                    getattr(mc, "marker_signature", "") or mc.marker_summary or ""
                )
                mem_indices = [
                    idx for idx in mc.member_df_indices if idx in self.df_working.index
                ]
                if mem_indices:
                    row_or_df = self.df_working.loc[mem_indices]
            else:
                row = self._resolve_active_cell_row()
                if row is not None:
                    candidate_label = str(row.get("candidate_label", "") or "")
                    runner_up_label = self._extract_runner_up(row)
                    row_or_df = row

        focused = list(
            select_cluster_focus_markers(
                avail,
                prior_df=prior,
                candidate_label=candidate_label,
                runner_up_label=runner_up_label,
                marker_signature=marker_signature,
                row_or_df=row_or_df,
                max_lineage_markers=4,
            )
            or []
        )
        focused_set = set(focused)
        if focused_set:
            for marker in avail:
                self.canvas_grid_ctrl.set_channel_params(
                    marker, visible=(marker in focused_set)
                )
        return focused

    def focus_canvas_hud_view(self) -> bool:
        """Ensure Stage 4 canvas HUD is active and move Studio so the canvas is unobstructed."""
        if not self.canvas_grid_ctrl.is_active or self._active_canvas_source != "stage4":
            ok = self.show_on_iris_canvas()
        else:
            ok = True

        viewer = getattr(self.ctx, "viewer", None) if self.ctx is not None else None
        main_win = getattr(getattr(viewer, "window", None), "_qt_window", None)
        if main_win is None and self.parentWidget() is not None:
            cand_win = self.parentWidget().window()
            if cand_win is not self:
                main_win = cand_win

        if hasattr(self, "btn_compact_view") and not self.btn_compact_view.isChecked():
            self.btn_compact_view.setChecked(True)

        screen = self.screen() or QApplication.primaryScreen()
        avail = screen.availableGeometry() if screen is not None else None
        if main_win is not None and hasattr(main_win, "isVisible") and main_win.isVisible():
            main_geo = main_win.frameGeometry()
            placed = False
            if avail is not None:
                right_x = main_geo.right() + 8
                left_x = main_geo.left() - self.width() - 8
                y = max(
                    avail.top() + 20,
                    min(main_geo.top(), avail.bottom() - self.height()),
                )
                if right_x + self.width() <= avail.right():
                    self.move(int(right_x), int(y))
                    placed = True
                elif left_x >= avail.left():
                    self.move(int(left_x), int(y))
                    placed = True
            if not placed or self.frameGeometry().intersects(main_geo):
                self.showMinimized()
            main_win.raise_()
            main_win.activateWindow()
        else:
            self.showMinimized()
        return bool(ok)

    def set_dual_contour_widths(self, target_width: float, neighbor_width: float) -> None:
        """Set synced target and neighbor contour widths across Step 2, Step 4, and canvas."""
        tw = max(0.0, min(8.0, float(target_width)))
        nw = max(0.0, min(6.0, float(neighbor_width)))
        if self._syncing_contour_widths:
            return
        self._syncing_contour_widths = True
        try:
            for sp_t in (
                getattr(self, "spin_target_contour_width", None),
                getattr(self, "spin_stage2_target_width", None),
            ):
                if sp_t is not None:
                    sp_t.blockSignals(True)
                    sp_t.setValue(tw)
                    sp_t.blockSignals(False)
            for sp_n in (
                getattr(self, "spin_neighbor_contour_width", None),
                getattr(self, "spin_stage2_neighbor_width", None),
            ):
                if sp_n is not None:
                    sp_n.blockSignals(True)
                    sp_n.setValue(nw)
                    sp_n.blockSignals(False)
            self._apply_contour_style_to_ctrl()
        finally:
            self._syncing_contour_widths = False
        self._emit_review_state()

    def step_canvas_prev(self) -> bool:
        """Step backward in the active canvas preview (Stage 2 or Stage 4) keeping camera static."""
        return self._step_canvas_by(-1)

    def step_canvas_next(self) -> bool:
        """Step forward in the active canvas preview (Stage 2 or Stage 4) keeping camera static."""
        return self._step_canvas_by(1)

    def _step_canvas_by(self, delta: int) -> bool:
        step = int(delta)
        if step == 0:
            return False
        if (
            self.canvas_grid_ctrl.is_active and self._active_canvas_source == "stage2"
        ) or (not self.canvas_grid_ctrl.is_active and self.tabs.currentIndex() == 1):
            return self._step_stage2_canvas(step)

        if self.df_working is None or self.df_working.empty:
            return False
        mode = (
            self.canvas_grid_ctrl.active_mode
            if (self.canvas_grid_ctrl.is_active and self.canvas_grid_ctrl.active_mode)
            else self.combo_canvas_grid_mode.currentText()
        )
        if self._is_cluster_queue_mode():
            if not self._displayed_clusters:
                return False
            mc = (self._selected_clusters() or [self._displayed_clusters[0]])[0]
            members = self._ordered_cluster_member_indices(mc)
            if mode == GRID_MODE_SELECTED_CLUSTER:
                pg_sz = max(1, int(self._cluster_member_page_size))
                n_pages = max(1, int(np.ceil(len(members) / pg_sz))) if members else 1
                nxt_pg = self._cluster_member_page_idx + step
                if 0 <= nxt_pg < n_pages:
                    self._cluster_member_page_idx = nxt_pg
                    if self.canvas_grid_ctrl.is_active:
                        self._project_stage4_canvas(reset_camera=False)
                    else:
                        self._update_stage4_canvas_nav()
                    self._emit_review_state()
                    return True
                if self.step_review_queue(step):
                    new_mc = (self._selected_clusters() or [self._displayed_clusters[0]])[0]
                    new_members = self._ordered_cluster_member_indices(new_mc)
                    new_pages = (
                        max(1, int(np.ceil(len(new_members) / pg_sz))) if new_members else 1
                    )
                    self._cluster_member_page_idx = 0 if step > 0 else max(0, new_pages - 1)
                    if self.canvas_grid_ctrl.is_active:
                        self._project_stage4_canvas(reset_camera=False)
                    else:
                        self._update_stage4_canvas_nav()
                    self._emit_review_state()
                    return True
                return False

            if mode == GRID_MODE_MARKER_SPLIT:
                n_mem = len(members)
                nxt_cell = self._cluster_member_cell_idx + step
                if 0 <= nxt_cell < n_mem:
                    self._cluster_member_cell_idx = nxt_cell
                    if self.canvas_grid_ctrl.is_active:
                        self._project_stage4_canvas(reset_camera=False)
                    else:
                        self._update_stage4_canvas_nav()
                    self._emit_review_state()
                    return True
                if self.step_review_queue(step):
                    new_mc = (self._selected_clusters() or [self._displayed_clusters[0]])[0]
                    new_members = self._ordered_cluster_member_indices(new_mc)
                    self._cluster_member_cell_idx = (
                        0 if step > 0 else max(0, len(new_members) - 1)
                    )
                    if self.canvas_grid_ctrl.is_active:
                        self._project_stage4_canvas(reset_camera=False)
                    else:
                        self._update_stage4_canvas_nav()
                    self._emit_review_state()
                    return True
                return False

        moved = self.step_review_queue(step)
        if moved and self.canvas_grid_ctrl.is_active and not self.chk_auto_sync_canvas.isChecked():
            self._project_stage4_canvas(reset_camera=False)
        return moved

    def step_review_queue(self, delta: int) -> bool:
        """Step the Stage 4 review queue selection by *delta* rows (across pages if needed)."""
        if self.df_working is None or self.df_working.empty:
            return False
        n_rows = self.table_review_queue.rowCount()
        if n_rows <= 0:
            return False
        step = int(delta)
        if step == 0:
            cur = max(0, self.table_review_queue.currentRow())
            self.table_review_queue.selectRow(cur)
            return True

        cur = self.table_review_queue.currentRow()
        if cur < 0:
            target = 0 if step > 0 else n_rows - 1
            self.table_review_queue.selectRow(target)
            self.table_review_queue.setCurrentCell(target, 0)
            return True

        next_row = cur + step
        if 0 <= next_row < n_rows:
            self.table_review_queue.selectRow(next_row)
            self.table_review_queue.setCurrentCell(next_row, 0)
            return True

        total_pages = self._queue_total_pages()
        if step > 0 and self._queue_page_idx + 1 < total_pages:
            self._queue_page_idx += 1
            self._render_current_queue_page()
            return self.table_review_queue.rowCount() > 0

        if step < 0 and self._queue_page_idx > 0:
            self._queue_page_idx -= 1
            self._render_current_queue_page()
            last_row = max(0, self.table_review_queue.rowCount() - 1)
            if self.table_review_queue.rowCount() > 0:
                self.table_review_queue.selectRow(last_row)
                self.table_review_queue.setCurrentCell(last_row, 0)
            return self.table_review_queue.rowCount() > 0

        return False

    def adjudicate_from_dock(self, action: str, custom_label: str = "") -> int:
        """Apply a docked review action (``accept``, ``runner_up``, ``unassigned``, ``custom``)."""
        act = str(action or "").strip().lower()
        if act == "accept":
            return self._adjudicate_selected("accept")
        if act in ("runner_up", "runner-up"):
            return self._adjudicate_selected("runner_up")
        if act == "unassigned":
            return self._adjudicate_selected("unassigned")
        clean = str(custom_label or "").strip() or self.combo_adjudicate_label.currentText().strip()
        if not clean:
            return 0
        self.combo_adjudicate_label.setCurrentText(clean)
        return self._adjudicate_selected("custom", custom_label=clean)

    def trigger_retrain_from_dock(self, dry_run: bool = False) -> None:
        """Trigger Stage 4 active-learning retrain from the docked IRIS panel."""
        self.chk_al_dry_run.setChecked(bool(dry_run))
        self._on_run_al_retrain_clicked()

    def get_review_state_snapshot(self) -> Dict[str, Any]:
        """Return current Stage 4 review queue and canvas-grid state for docked UI sync."""
        queue_mode = self.combo_queue_mode.currentText()
        has_data = self.df_working is not None and not self.df_working.empty
        is_cluster_mode = self._is_cluster_queue_mode()
        if is_cluster_mode:
            has_queue = has_data and len(self._displayed_clusters) > 0
        else:
            has_queue = has_data and len(self._displayed_queue_indices) > 0

        summary = self.get_session_summary()
        target_summary = "No active review queue"
        candidate_label = ""
        runner_up_label = ""
        top2_summary = ""
        display_name = ""
        marker_signature = ""

        if has_queue:
            if is_cluster_mode:
                clusters = self._selected_clusters()
                if not clusters and self._displayed_clusters:
                    clusters = [self._displayed_clusters[0]]
                if clusters:
                    mc = clusters[0]
                    candidate_label = str(mc.candidate_label or "")
                    runner_up_label = str(mc.runner_up_label or "")
                    marker_signature = str(
                        getattr(mc, "marker_signature", "") or mc.marker_summary or ""
                    )
                    top2_summary = str(
                        getattr(mc, "top2_summary", "")
                        or f"{mc.candidate_label} vs {mc.runner_up_label}"
                    )
                    display_name = str(
                        getattr(mc, "display_name", "")
                        or (
                            f"{marker_signature} | {top2_summary}"
                            if marker_signature
                            else top2_summary
                        )
                    )
                    if len(clusters) > 1:
                        tot = sum(c.n_cells for c in clusters)
                        target_summary = f"{len(clusters)} clusters ({tot:,} cells)"
                    else:
                        target_summary = f"{display_name} ({mc.n_cells:,} cells)"
            else:
                sel_rows = self._selected_queue_rows()
                r_idx = sel_rows[0] if sel_rows else 0
                if 0 <= r_idx < len(self._displayed_queue_indices):
                    df_idx = self._displayed_queue_indices[r_idx]
                    row_s = self.df_working.loc[df_idx]
                    row_d = row_s.to_dict()
                    cid_val = self._extract_row_cell_id(row_s)
                    cid_str = str(cid_val) if cid_val is not None else str(df_idx)
                    sample_txt = str(row_s.get(GROUP_COL, "Sample_1") or "Sample_1")
                    candidate_label = str(row_s.get("candidate_label", "") or "")
                    runner_up_label = self._extract_runner_up(row_s)
                    probs_row = self._resolve_probs_row_for_df_idx(df_idx)
                    cls_names = (
                        list(self.stage3_res.class_names) if self.stage3_res is not None else None
                    )
                    top2_summary = format_cell_top2_badge(
                        row_d, probs_row=probs_row, class_names=cls_names
                    ) or (candidate_label or "Unassigned")
                    display_name = f"{top2_summary} ({sample_txt})"
                    if len(sel_rows) > 1:
                        target_summary = f"{len(sel_rows)} cells ({display_name})"
                    else:
                        target_summary = f"Cell {cid_str} ({sample_txt}): {top2_summary}"
        elif has_data:
            target_summary = "No items match filters"

        grid_active = bool(self.canvas_grid_ctrl.is_active)
        grid_mode = (
            self.canvas_grid_ctrl.active_mode
            if grid_active and self.canvas_grid_ctrl.active_mode
            else self.combo_canvas_grid_mode.currentText()
        )
        canvas_nav_text = (
            self.lbl_stage2_canvas_nav.text()
            if (self._active_canvas_source == "stage2" and hasattr(self, "lbl_stage2_canvas_nav"))
            else (
                self.lbl_stage4_canvas_nav.text()
                if hasattr(self, "lbl_stage4_canvas_nav")
                else ""
            )
        )
        target_w = (
            float(self.spin_target_contour_width.value())
            if hasattr(self, "spin_target_contour_width")
            else 2.0
        )
        neighbor_w = (
            float(self.spin_neighbor_contour_width.value())
            if hasattr(self, "spin_neighbor_contour_width")
            else 1.2
        )
        ctrl = getattr(self, "canvas_grid_ctrl", None)
        paint_mode_val = (
            bool(getattr(ctrl, "paint_mode_enabled", False))
            if (ctrl is not None and hasattr(ctrl, "paint_mode_enabled"))
            else (
                bool(self.btn_paint_tiles_mode.isChecked())
                if hasattr(self, "btn_paint_tiles_mode")
                else False
            )
        )
        paint_pheno = str(
            (getattr(ctrl, "paint_phenotype", "") if ctrl is not None else "")
            or (
                self.combo_adjudicate_label.currentText()
                if hasattr(self, "combo_adjudicate_label")
                else ""
            )
            or ""
        ).strip()
        return {
            "has_queue": bool(has_queue),
            "queue_mode": str(queue_mode),
            "grid_active": grid_active,
            "grid_mode": str(grid_mode),
            "grid_rows": int(self._grid_rows),
            "grid_cols": int(self._grid_cols),
            "nuclear_contour_style": str(self._nuclear_contour_style),
            "cyto_contour_style": str(self._cyto_contour_style),
            "auto_focus_channels": (
                bool(self.chk_auto_focus_channels.isChecked())
                if hasattr(self, "chk_auto_focus_channels")
                else False
            ),
            "paint_mode": paint_mode_val,
            "paint_phenotype": paint_pheno,
            "hud_review_mode": bool(self._active_canvas_source == "stage4"),
            "target_summary": target_summary,
            "candidate_label": candidate_label,
            "runner_up_label": runner_up_label,
            "top2_summary": top2_summary,
            "display_name": display_name,
            "marker_signature": marker_signature,
            "canvas_nav_text": canvas_nav_text,
            "target_contour_width": target_w,
            "neighbor_contour_width": neighbor_w,
            "n_pending_low": int(summary["n_pending_low"]),
            "n_verified": int(summary["n_human_verified"]) + int(summary["n_verified_unassigned"]),
            "phenotypes": self._get_adjudication_phenotype_options(),
            "page_info": self.lbl_queue_page.text(),
        }

    def _on_grid_dims_changed(self, *_args: Any) -> None:
        if self._syncing_grid_dims:
            return
        r = int(self.spin_grid_rows.value()) if hasattr(self, "spin_grid_rows") else 4
        c = int(self.spin_grid_cols.value()) if hasattr(self, "spin_grid_cols") else 4
        self.set_grid_dimensions(r, c)

    def _on_stage2_grid_dims_changed(self, *_args: Any) -> None:
        if self._syncing_grid_dims:
            return
        r = (
            int(self.spin_stage2_grid_rows.value())
            if hasattr(self, "spin_stage2_grid_rows")
            else 4
        )
        c = (
            int(self.spin_stage2_grid_cols.value())
            if hasattr(self, "spin_stage2_grid_cols")
            else 4
        )
        self.set_grid_dimensions(r, c)

    def _on_compartment_contour_style_changed(self, *_args: Any) -> None:
        if self._syncing_contour_styles:
            return
        nuc = (
            self.combo_nuclear_style.currentText()
            if hasattr(self, "combo_nuclear_style")
            else "Solid"
        )
        cyto = (
            self.combo_cyto_style.currentText()
            if hasattr(self, "combo_cyto_style")
            else "Dashed"
        )
        self.set_compartment_contour_styles(nuc, cyto)

    def _on_stage2_compartment_contour_style_changed(self, *_args: Any) -> None:
        if self._syncing_contour_styles:
            return
        nuc = (
            self.combo_stage2_nuclear_style.currentText()
            if hasattr(self, "combo_stage2_nuclear_style")
            else "Solid"
        )
        cyto = (
            self.combo_stage2_cyto_style.currentText()
            if hasattr(self, "combo_stage2_cyto_style")
            else "Dashed"
        )
        self.set_compartment_contour_styles(nuc, cyto)

    def _on_auto_focus_channels_toggled(self, checked: bool) -> None:
        if checked and self.canvas_grid_ctrl.is_active:
            self.focus_defining_channels()
        self._emit_review_state()

    def _on_paint_tiles_mode_toggled(self, checked: bool) -> None:
        if hasattr(self.canvas_grid_ctrl, "paint_mode_enabled"):
            self.canvas_grid_ctrl.paint_mode_enabled = bool(checked)
        if hasattr(self.canvas_grid_ctrl, "paint_phenotype") and hasattr(
            self, "combo_adjudicate_label"
        ):
            paint_lbl = self.combo_adjudicate_label.currentText().strip()
            if not paint_lbl and self.combo_adjudicate_label.count() > 0:
                paint_lbl = self.combo_adjudicate_label.itemText(0).strip()
            self.canvas_grid_ctrl.paint_phenotype = paint_lbl
        self.canvas_grid_ctrl._available_phenotypes = self._get_adjudication_phenotype_options()
        self._emit_review_state()

    def _on_adjudicate_label_changed(self, text: str) -> None:
        if hasattr(self.canvas_grid_ctrl, "paint_phenotype"):
            self.canvas_grid_ctrl.paint_phenotype = str(text or "").strip()
        if (
            not getattr(self, "_syncing_hud_mirrors", False)
            and getattr(self.canvas_grid_ctrl, "is_active", False)
        ):
            self._emit_review_state()

    def _resolve_payload_df_indices(self, payload: Mapping[str, Any]) -> List[Any]:
        if self.df_working is None or self.df_working.empty:
            return []
        rows = payload.get("rows")
        if not rows and isinstance(payload.get("row"), Mapping):
            rows = [payload["row"]]
        if not rows and "tile_index" in payload:
            try:
                t_idx = int(payload["tile_index"])
                tiles = self.canvas_grid_ctrl.tiles
                if 0 <= t_idx < len(tiles):
                    t_row = tiles[t_idx].get("row")
                    if isinstance(t_row, Mapping):
                        rows = [t_row]
            except (TypeError, ValueError):
                pass
        if not rows:
            return self._selected_tile_df_indices()
        out: List[Any] = []
        seen: set[Any] = set()
        has_cid_col = "cell_id" in self.df_working.columns
        for r in rows:
            if not isinstance(r, Mapping):
                continue
            df_idx = r.get("_studio_df_idx")
            if df_idx is not None and df_idx in self.df_working.index:
                if df_idx not in seen:
                    seen.add(df_idx)
                    out.append(df_idx)
                continue
            cid = r.get("cell_id")
            if cid is not None and has_cid_col:
                for m_idx in self.df_working.index[self.df_working["cell_id"] == cid].tolist():
                    if m_idx not in seen:
                        seen.add(m_idx)
                        out.append(m_idx)
        return out

    def _on_canvas_review_action(
        self, action: str, payload: Optional[Mapping[str, Any]] = None
    ) -> None:
        """Handle review, paint, navigation, channel, and menu actions from the IRIS HUD."""
        act = str(action or "").strip().lower()
        data = dict(payload or {})

        if act == "paint_tile":
            label = str(
                data.get("label")
                or getattr(self.canvas_grid_ctrl, "paint_phenotype", "")
                or (
                    self.combo_adjudicate_label.currentText()
                    if hasattr(self, "combo_adjudicate_label")
                    else ""
                )
            ).strip()
            if not label or self.df_working is None or self.df_working.empty:
                return
            tile_df_indices = self._resolve_payload_df_indices(data)
            if not tile_df_indices:
                return
            has_cid_col = "cell_id" in self.df_working.columns
            cids = [
                self.df_working.at[i, "cell_id"] if has_cid_col else i
                for i in tile_df_indices
            ]
            notes = (
                self.edit_review_notes.text().strip()
                if hasattr(self, "edit_review_notes")
                else ""
            )
            n_adj = self.record_expert_adjudication(cids, label, notes=notes, refresh=False)
            if n_adj > 0:
                self._painted_df_indices_in_grid.update(tile_df_indices)
                self._painted_cluster_id = (
                    self._last_inspected_cluster_id if self._is_cluster_queue_mode() else None
                )
                if "tile_index" in data and hasattr(self.canvas_grid_ctrl, "_painted_tiles"):
                    try:
                        t_idx = int(data["tile_index"])
                        if self.canvas_grid_ctrl._painted_tiles.get(t_idx) != label:
                            self.canvas_grid_ctrl._painted_tiles[t_idx] = label
                            if hasattr(self.canvas_grid_ctrl, "_refresh_tile_frame_styles"):
                                self.canvas_grid_ctrl._refresh_tile_frame_styles()
                    except (TypeError, ValueError):
                        pass
                elif hasattr(self.canvas_grid_ctrl, "_painted_tiles"):
                    rows_arg = data.get("rows") or (
                        [data["row"]] if isinstance(data.get("row"), Mapping) else []
                    )
                    target_keys = {
                        r.get("_studio_df_idx")
                        for r in rows_arg
                        if isinstance(r, Mapping) and r.get("_studio_df_idx") is not None
                    }
                    if target_keys:
                        changed = False
                        for tile in getattr(self.canvas_grid_ctrl, "tiles", []) or []:
                            t_row = tile.get("row")
                            if (
                                isinstance(t_row, Mapping)
                                and t_row.get("_studio_df_idx") in target_keys
                            ):
                                try:
                                    t_idx = int(tile.get("tile_index", -1))
                                except (TypeError, ValueError):
                                    t_idx = -1
                                if t_idx >= 0 and (
                                    self.canvas_grid_ctrl._painted_tiles.get(t_idx) != label
                                ):
                                    self.canvas_grid_ctrl._painted_tiles[t_idx] = label
                                    changed = True
                        if changed and hasattr(
                            self.canvas_grid_ctrl, "_refresh_tile_frame_styles"
                        ):
                            self.canvas_grid_ctrl._refresh_tile_frame_styles()
                self._refresh_adjudicate_label_combo()
                if hasattr(self, "combo_adjudicate_label"):
                    self.combo_adjudicate_label.blockSignals(True)
                    self.combo_adjudicate_label.setCurrentText(label)
                    self.combo_adjudicate_label.blockSignals(False)
                if hasattr(self.canvas_grid_ctrl, "paint_phenotype"):
                    self.canvas_grid_ctrl.paint_phenotype = label
                if (
                    hasattr(self, "btn_paint_tiles_mode")
                    and getattr(self.canvas_grid_ctrl, "paint_mode_enabled", False)
                    and not self.btn_paint_tiles_mode.isChecked()
                ):
                    self.btn_paint_tiles_mode.blockSignals(True)
                    self.btn_paint_tiles_mode.setChecked(True)
                    self.btn_paint_tiles_mode.blockSignals(False)
                self._update_graduation_telemetry()
                self._sync_stepper_buttons()
                self._update_header_status(f"Painted {n_adj} cell(s) as {label}")
                self._emit_review_state()
            return

        if act == "paint_mode_toggled":
            enabled = bool(
                data.get(
                    "enabled",
                    data.get(
                        "checked",
                        not (
                            self.btn_paint_tiles_mode.isChecked()
                            if hasattr(self, "btn_paint_tiles_mode")
                            else False
                        ),
                    ),
                )
            )
            lbl = str(data.get("label") or "").strip()
            if lbl and hasattr(self, "combo_adjudicate_label"):
                self.combo_adjudicate_label.setCurrentText(lbl)
            if hasattr(self, "btn_paint_tiles_mode"):
                self.btn_paint_tiles_mode.setChecked(enabled)
            else:
                self._on_paint_tiles_mode_toggled(enabled)
            return

        if act in ("accept_cluster", "runner_up_cluster", "unassigned_cluster", "custom_cluster"):
            mode = act.replace("_cluster", "")
            custom_lbl = str(data.get("label") or "").strip()
            if mode == "custom" and custom_lbl and hasattr(self, "combo_adjudicate_label"):
                self.combo_adjudicate_label.setCurrentText(custom_lbl)
            row_info = data.get("row")
            if not isinstance(row_info, Mapping) and "tile_index" in data:
                try:
                    t_idx = int(data["tile_index"])
                except (TypeError, ValueError):
                    t_idx = -1
                if t_idx >= 0:
                    for tile in getattr(self.canvas_grid_ctrl, "tiles", []) or []:
                        if isinstance(tile, Mapping) and tile.get("tile_index") == t_idx:
                            row_info = tile.get("row")
                            break
            if self._is_cluster_queue_mode() and isinstance(row_info, Mapping):
                cid = row_info.get("_studio_cluster_id")
                sel_cids = {mc.cluster_id for mc in self._selected_clusters()}
                if cid is not None and cid not in sel_cids:
                    for r_i, mc in enumerate(self._displayed_clusters):
                        if mc.cluster_id == cid:
                            self.table_review_queue.blockSignals(True)
                            self.table_review_queue.selectRow(r_i)
                            self.table_review_queue.setCurrentCell(r_i, 0)
                            self.table_review_queue.blockSignals(False)
                            break
            self._adjudicate_selected(
                mode, custom_label=custom_lbl, ignore_selected_tiles=True
            )
            return

        if act in ("accept_tiles", "runner_up_tiles", "unassigned_tiles", "custom_tiles"):
            if self.df_working is None or self.df_working.empty:
                return
            mode = act.replace("_tiles", "")
            tile_df_indices = self._resolve_payload_df_indices(data)
            if not tile_df_indices:
                return
            custom_lbl = str(data.get("label") or "").strip()
            if mode == "custom" and custom_lbl and hasattr(self, "combo_adjudicate_label"):
                self.combo_adjudicate_label.setCurrentText(custom_lbl)
            prev_row = self.table_review_queue.currentRow()
            prev_cluster_id = self._last_inspected_cluster_id
            total = self._adjudicate_tile_df_indices(
                tile_df_indices, mode, custom_label=custom_lbl
            )
            if total > 0:
                self.canvas_grid_ctrl.clear_multi_selection()
                if hasattr(self, "chk_apply_selected_tiles_only"):
                    self.chk_apply_selected_tiles_only.blockSignals(True)
                    self.chk_apply_selected_tiles_only.setChecked(False)
                    self.chk_apply_selected_tiles_only.blockSignals(False)
                self._finalize_adjudication_refresh(
                    total,
                    prev_row=prev_row,
                    prev_cluster_id=prev_cluster_id,
                    is_outlier_split=True,
                )
            return

        if act == "prev":
            self.step_canvas_prev()
        elif act == "next":
            self.step_canvas_next()
        elif act == "fit":
            self.fit_canvas_grid()
        elif act == "focus_channels":
            self.focus_defining_channels()
        elif act == "auto_channels_toggled":
            enabled = bool(
                data.get(
                    "enabled",
                    data.get(
                        "checked",
                        not (
                            self.chk_auto_focus_channels.isChecked()
                            if hasattr(self, "chk_auto_focus_channels")
                            else False
                        ),
                    ),
                )
            )
            if hasattr(self, "chk_auto_focus_channels"):
                self.chk_auto_focus_channels.setChecked(enabled)
            else:
                self._on_auto_focus_channels_toggled(enabled)
        elif act == "locate_tile":
            row: Optional[Mapping[str, Any]] = None
            rows = data.get("rows")
            if isinstance(rows, list) and rows and isinstance(rows[0], Mapping):
                row = rows[0]
            elif isinstance(data.get("row"), Mapping):
                row = data["row"]
            elif "tile_index" in data:
                try:
                    t_idx = int(data["tile_index"])
                    tiles = self.canvas_grid_ctrl.tiles
                    if 0 <= t_idx < len(tiles) and isinstance(tiles[t_idx].get("row"), Mapping):
                        row = tiles[t_idx]["row"]
                except (TypeError, ValueError):
                    row = None
            self._locate_row_on_slide(row or self._resolve_active_cell_row())
        elif act == "retrain":
            if "dry_run" in data:
                self.trigger_retrain_from_dock(dry_run=bool(data["dry_run"]))
            else:
                self._on_run_al_retrain_clicked()
        elif act == "exit":
            self.exit_iris_canvas_grid()

    def _on_canvas_grid_mode_changed(self, *_args: Any) -> None:
        if self.canvas_grid_ctrl.is_active and self.chk_auto_sync_canvas.isChecked():
            self._project_stage4_canvas(reset_camera=True)
        else:
            self._update_stage4_canvas_nav()
        self._emit_review_state()

    def _get_patch_radius_px(self) -> int:
        """Return the configured IRIS Canvas patch crop radius in integer pixels."""
        return _resolve_radius_px(
            self.spin_patch_radius, self._scale_factor, self._scale_calibrated
        )

    def set_scale_calibration(self, scale_factor: float, calibrated: bool) -> None:
        """Rescale patch crop radius between px and µm units and sync grid radius."""
        sf, is_cal = _rescale_radius_spinbox(
            self.spin_patch_radius,
            self._scale_factor,
            self._scale_calibrated,
            scale_factor,
            calibrated,
            base_min_px=20.0,
            base_max_px=120.0,
            base_step_px=5.0,
        )
        self._scale_factor = sf
        self._scale_calibrated = is_cal
        if getattr(self, "canvas_grid_ctrl", None) is not None and hasattr(
            self, "spin_patch_radius"
        ):
            self.canvas_grid_ctrl.radius = self._get_patch_radius_px()
        for child_attr in ("patch_gallery", "iris_grid_dialog"):
            child = getattr(self, child_attr, None)
            if child is not None and hasattr(child, "set_scale_calibration"):
                child.set_scale_calibration(sf, is_cal)

    def _on_patch_radius_changed(self, _val: float) -> None:
        self.canvas_grid_ctrl.radius = self._get_patch_radius_px()
        if self.canvas_grid_ctrl.is_active and self.chk_auto_sync_canvas.isChecked():
            if self._active_canvas_source == "stage2":
                self._project_stage2_canvas(reset_camera=False, rebuild_pool=False)
            else:
                self._project_stage4_canvas(reset_camera=False)

    def _on_contour_style_changed(self, *_args: Any) -> None:
        if self._syncing_contour_widths:
            return
        tw = (
            float(self.spin_target_contour_width.value())
            if hasattr(self, "spin_target_contour_width")
            else 2.0
        )
        nw = (
            float(self.spin_neighbor_contour_width.value())
            if hasattr(self, "spin_neighbor_contour_width")
            else 1.2
        )
        self.set_dual_contour_widths(tw, nw)

    def _on_stage2_contour_width_changed(self, *_args: Any) -> None:
        if self._syncing_contour_widths:
            return
        tw = (
            float(self.spin_stage2_target_width.value())
            if hasattr(self, "spin_stage2_target_width")
            else 2.0
        )
        nw = (
            float(self.spin_stage2_neighbor_width.value())
            if hasattr(self, "spin_stage2_neighbor_width")
            else 1.2
        )
        self.set_dual_contour_widths(tw, nw)

    def _on_pick_target_swatch(self) -> None:
        chosen = QColorDialog.getColor(
            QColor(self._target_contour_hex), self, "Select Target Cell Contour Color"
        )
        if chosen.isValid():
            self._target_contour_hex = chosen.name()
            qss = _solid_swatch_qss(self._target_contour_hex)
            self.btn_target_swatch.setStyleSheet(qss)
            if hasattr(self, "btn_stage2_target_swatch"):
                self.btn_stage2_target_swatch.setStyleSheet(qss)
            self._apply_contour_style_to_ctrl()

    def _on_pick_neighbor_swatch(self) -> None:
        chosen = QColorDialog.getColor(
            QColor(self._neighbor_contour_hex), self, "Select Neighbor Cell Contour Color"
        )
        if chosen.isValid():
            self._neighbor_contour_hex = chosen.name()
            qss = _solid_swatch_qss(self._neighbor_contour_hex)
            self.btn_neighbor_swatch.setStyleSheet(qss)
            if hasattr(self, "btn_stage2_neighbor_swatch"):
                self.btn_stage2_neighbor_swatch.setStyleSheet(qss)
            self._apply_contour_style_to_ctrl()

    # Inline Channel Tuning Sync

    def _refresh_channel_tuning_options(self) -> None:
        avail = list(self.canvas_grid_ctrl.available_channels() or [])
        if not avail:
            avail = list(self._active_phenotyping_markers() or self._available_markers)
        self._syncing_channel_tuning = True
        selected_marker = ""
        try:
            for bar in self._channel_tuning_bars:
                combo: QComboBox = bar["channel"]
                prev = combo.currentText().strip()
                combo.blockSignals(True)
                combo.clear()
                combo.addItems(avail)
                if prev in avail:
                    combo.setCurrentText(prev)
                elif avail:
                    combo.setCurrentIndex(0)
                combo.blockSignals(False)
                if not selected_marker and combo.currentText().strip():
                    selected_marker = combo.currentText().strip()
        finally:
            self._syncing_channel_tuning = False
        if selected_marker:
            params = self.canvas_grid_ctrl.get_channel_params(selected_marker)
            self._populate_tuning_bars_for_channel(selected_marker, params)

    def _populate_tuning_bars_for_channel(
        self, marker: str, params: Optional[Mapping[str, Any]] = None
    ) -> None:
        if not marker:
            return
        info = dict(params or self.canvas_grid_ctrl.get_channel_params(marker) or {})
        if not info:
            return
        clims = info.get("contrast_limits")
        clim_range = info.get("contrast_limits_range")
        step_clim = 1.0
        if clim_range is not None and len(clim_range) >= 2:
            span = abs(float(clim_range[1]) - float(clim_range[0]))
            if span > 0:
                step_clim = max(0.01, min(100.0, span / 50.0))

        self._syncing_channel_tuning = True
        try:
            for bar in self._channel_tuning_bars:
                combo: QComboBox = bar["channel"]
                if combo.findText(marker) >= 0:
                    combo.blockSignals(True)
                    combo.setCurrentText(marker)
                    combo.blockSignals(False)
                if clims is not None and len(clims) >= 2:
                    lo, hi = float(clims[0]), float(clims[1])
                    for sp, val in ((bar["clim_lo"], lo), (bar["clim_hi"], hi)):
                        sp.blockSignals(True)
                        sp.setSingleStep(step_clim)
                        sp.setValue(val)
                        sp.blockSignals(False)
                if info.get("opacity") is not None:
                    bar["opacity"].blockSignals(True)
                    bar["opacity"].setValue(float(info["opacity"]))
                    bar["opacity"].blockSignals(False)
                if info.get("gamma") is not None:
                    bar["gamma"].blockSignals(True)
                    bar["gamma"].setValue(float(info["gamma"]))
                    bar["gamma"].blockSignals(False)
                if info.get("blending") is not None:
                    b_str = str(info["blending"])
                    cb: QComboBox = bar["blending"]
                    cb.blockSignals(True)
                    if cb.findText(b_str) < 0:
                        cb.addItem(b_str)
                    cb.setCurrentText(b_str)
                    cb.blockSignals(False)
                if info.get("interpolation2d") is not None:
                    i_str = str(info["interpolation2d"])
                    ci: QComboBox = bar["interp"]
                    ci.blockSignals(True)
                    if ci.findText(i_str) < 0:
                        ci.addItem(i_str)
                    ci.setCurrentText(i_str)
                    ci.blockSignals(False)
        finally:
            self._syncing_channel_tuning = False

    def _on_canvas_channel_params_changed(
        self, marker: str, params: Dict[str, Any]
    ) -> None:
        if self._syncing_channel_tuning:
            return
        self._populate_tuning_bars_for_channel(marker, params)

    def _on_tuning_channel_selected(self, bar: Dict[str, Any], marker: str) -> None:
        if self._syncing_channel_tuning or not marker:
            return
        self.canvas_grid_ctrl.select_channel_layer(marker)
        params = self.canvas_grid_ctrl.get_channel_params(marker)
        self._populate_tuning_bars_for_channel(marker, params)

    def _on_tuning_clim_changed(self, bar: Dict[str, Any]) -> None:
        if self._syncing_channel_tuning:
            return
        marker = bar["channel"].currentText().strip()
        if not marker:
            return
        lo = float(bar["clim_lo"].value())
        hi = float(bar["clim_hi"].value())
        if hi <= lo:
            hi = lo + 1e-3
        self.canvas_grid_ctrl.set_channel_params(marker, contrast_limits=(lo, hi))
        self._populate_tuning_bars_for_channel(marker)

    def _on_tuning_opacity_changed(self, bar: Dict[str, Any], val: float) -> None:
        if self._syncing_channel_tuning:
            return
        marker = bar["channel"].currentText().strip()
        if not marker:
            return
        self.canvas_grid_ctrl.set_channel_params(marker, opacity=float(val))
        self._populate_tuning_bars_for_channel(marker)

    def _on_tuning_gamma_changed(self, bar: Dict[str, Any], val: float) -> None:
        if self._syncing_channel_tuning:
            return
        marker = bar["channel"].currentText().strip()
        if not marker:
            return
        self.canvas_grid_ctrl.set_channel_params(marker, gamma=float(val))
        self._populate_tuning_bars_for_channel(marker)

    def _on_tuning_blending_changed(self, bar: Dict[str, Any], txt: str) -> None:
        if self._syncing_channel_tuning or not txt:
            return
        marker = bar["channel"].currentText().strip()
        if not marker:
            return
        self.canvas_grid_ctrl.set_channel_params(marker, blending=str(txt))
        self._populate_tuning_bars_for_channel(marker)

    def _on_tuning_interp_changed(self, bar: Dict[str, Any], txt: str) -> None:
        if self._syncing_channel_tuning or not txt:
            return
        marker = bar["channel"].currentText().strip()
        if not marker:
            return
        self.canvas_grid_ctrl.set_channel_params(marker, interpolation2d=str(txt))
        self._populate_tuning_bars_for_channel(marker)

    def _on_tuning_reset_clicked(self, bar: Dict[str, Any]) -> None:
        marker = bar["channel"].currentText().strip()
        if not marker:
            return
        params = self.canvas_grid_ctrl.reset_channel_params(marker)
        self._populate_tuning_bars_for_channel(marker, params)

    def _on_link_images_clicked(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select Image & Mask Folder")
        if not folder:
            return
        counts = self._patch_provider.set_external_folder(folder)
        self._sync_patch_provider_counts()
        self.lbl_canvas_grid_status.setText(
            f"Linked {Path(folder).name}: {counts['images']} images, {counts['masks']} masks"
        )
        if self.canvas_grid_ctrl.is_active:
            if self._active_canvas_source == "stage2":
                self._project_stage2_canvas(reset_camera=False, rebuild_pool=False)
            else:
                self._project_stage4_canvas(reset_camera=False)

    def _locate_row_on_slide(self, row: Optional[Mapping[str, Any]]) -> None:
        if row is None:
            self.lbl_canvas_grid_status.setText("No cell selected to locate.")
            return
        sample_name = ""
        for col in _SAMPLE_COL_CANDIDATES:
            val = row.get(col)
            if val is not None and str(val).strip():
                sample_name = str(val).strip()
                break
        if not sample_name:
            sample_name = "Sample_1"

        px = _extract_first_finite(
            row, ("voron_x", "Pos_X", "pos_x", "centroid_x", "Centroid_X", "x")
        )
        py = _extract_first_finite(
            row, ("voron_y", "Pos_Y", "pos_y", "centroid_y", "Centroid_Y", "y")
        )
        cid_val = self._extract_row_cell_id(row)
        cid_int = int(cid_val) if isinstance(cid_val, (int, np.integer)) else -1
        if px is None or py is None:
            self.lbl_canvas_grid_status.setText("Selected cell lacks spatial coordinates.")
            return

        if self.canvas_grid_ctrl.is_active:
            self.exit_iris_canvas_grid()

        if self.host_panel is not None and hasattr(self.host_panel, "jump_to_cell_on_canvas"):
            try:
                ok = bool(self.host_panel.jump_to_cell_on_canvas(sample_name, px, py, cid_int))
                self.lbl_canvas_grid_status.setText(
                    f"Centered on {sample_name} (cell {cid_int})"
                    if ok
                    else f"'{sample_name}' not loaded on canvas"
                )
                return
            except Exception as exc:
                self.lbl_canvas_grid_status.setText(f"Locate failed: {exc}")
                return

        viewer = getattr(self.ctx, "viewer", None) if self.ctx is not None else None
        if viewer is not None and hasattr(viewer, "camera"):
            try:
                viewer.camera.center = (float(py), float(px))
                viewer.camera.zoom = max(float(getattr(viewer.camera, "zoom", 1.0)), 4.0)
                self.lbl_canvas_grid_status.setText(f"Centered on cell {cid_int}")
                return
            except Exception as exc:
                self.lbl_canvas_grid_status.setText(f"Locate failed: {exc}")
                return
        self.lbl_canvas_grid_status.setText("No active IRIS canvas.")

    def _on_locate_on_slide_clicked(self) -> None:
        self._locate_row_on_slide(self._resolve_active_cell_row())

    def _on_canvas_grid_state_changed(self, active: bool, msg: str) -> None:
        self.btn_exit_canvas_grid.setEnabled(bool(active))
        if hasattr(self, "btn_stage2_exit_canvas"):
            self.btn_stage2_exit_canvas.setEnabled(bool(active))
        if hasattr(self, "btn_stage4_fit_grid"):
            self.btn_stage4_fit_grid.setEnabled(bool(active))
        if hasattr(self, "btn_stage2_fit_grid"):
            self.btn_stage2_fit_grid.setEnabled(bool(active))
        cleaned = str(msg or ("Canvas grid active" if active else "Slide view active"))
        self.lbl_canvas_grid_status.setText(cleaned)
        if hasattr(self, "lbl_stage2_canvas_status"):
            self.lbl_stage2_canvas_status.setText(cleaned)
            self.lbl_stage2_canvas_status.setVisible(
                bool(cleaned) and self._active_canvas_source == "stage2"
            )
        if active:
            self._refresh_channel_tuning_options()
            if self._active_canvas_source == "stage4":
                self._update_stage4_canvas_nav()
            elif self._active_canvas_source == "stage2":
                self._update_stage2_canvas_nav()
        else:
            self._projected_queue_signature = None
            if (
                hasattr(self, "btn_paint_tiles_mode")
                and self.btn_paint_tiles_mode.isChecked()
            ):
                self.btn_paint_tiles_mode.blockSignals(True)
                self.btn_paint_tiles_mode.setChecked(False)
                self.btn_paint_tiles_mode.blockSignals(False)
        self._emit_review_state()

    def _on_canvas_tile_selected(self, tile_meta: Dict[str, Any]) -> None:
        if not isinstance(tile_meta, Mapping):
            return
        row = tile_meta.get("row") or {}
        if isinstance(row, Mapping) and row.get("_studio_source") == "stage2":
            return
        if self.df_working is None or self.df_working.empty:
            return

        target_row: Optional[int] = None
        if self._is_cluster_queue_mode():
            cid = row.get("_studio_cluster_id") if isinstance(row, Mapping) else None
            if cid is not None:
                for r_i, mc in enumerate(self._displayed_clusters):
                    if mc.cluster_id == cid:
                        target_row = r_i
                        break
            if target_row is None:
                df_idx = row.get("_studio_df_idx") if isinstance(row, Mapping) else None
                cell_id = tile_meta.get("cell_id")
                for r_i, mc in enumerate(self._displayed_clusters):
                    if df_idx is not None and df_idx in mc.member_df_indices:
                        target_row = r_i
                        break
                    if cell_id is not None and cell_id in mc.member_cell_ids:
                        target_row = r_i
                        break
        else:
            df_idx = row.get("_studio_df_idx") if isinstance(row, Mapping) else None
            if df_idx is not None and df_idx in self._displayed_queue_indices:
                target_row = self._displayed_queue_indices.index(df_idx)
            else:
                cell_id = tile_meta.get("cell_id")
                if cell_id is not None and "cell_id" in self.df_working.columns:
                    for r_i, q_idx in enumerate(self._displayed_queue_indices):
                        if self.df_working.at[q_idx, "cell_id"] == cell_id:
                            target_row = r_i
                            break
                if target_row is None:
                    q_row = row.get("_studio_queue_row") if isinstance(row, Mapping) else None
                    if (
                        isinstance(q_row, (int, np.integer))
                        and 0 <= int(q_row) < len(self._displayed_queue_indices)
                    ):
                        target_row = int(q_row)

        if target_row is None or not (0 <= target_row < self.table_review_queue.rowCount()):
            return

        self._handling_canvas_tile_select = True
        try:
            self.table_review_queue.blockSignals(True)
            self.table_review_queue.selectRow(target_row)
            self.table_review_queue.setCurrentCell(target_row, 0)
            self.table_review_queue.blockSignals(False)
            self._inspect_queue_row(target_row)
        finally:
            self.table_review_queue.blockSignals(False)
            self._handling_canvas_tile_select = False

    def _on_stage4_progress_update(
        self, model_name: str, phase: str, frac: float
    ) -> None:
        pct = int(round(max(0.0, min(1.0, float(frac))) * 100.0))
        self.progress_stage4.setValue(pct)
        disp = _MODEL_DISPLAY_NAMES.get(model_name, model_name)
        self.lbl_stage4_progress.setText(f"{disp}: {phase} ({pct}%)")

    def _on_queue_filter_changed(self, *_args: Any) -> None:
        self._queue_page_idx = 0
        self._refresh_review_queue()

    def _on_queue_prev_page(self) -> None:
        if self._queue_page_idx > 0:
            self._queue_page_idx -= 1
            self._render_current_queue_page()

    def _on_queue_next_page(self) -> None:
        total_pages = self._queue_total_pages()
        if self._queue_page_idx + 1 < total_pages:
            self._queue_page_idx += 1
            self._render_current_queue_page()

    def _queue_total_pages(self) -> int:
        if self._is_cluster_queue_mode():
            total = len(self._all_clusters)
            page_sz = max(1, self._queue_page_size_clusters)
        else:
            total = len(self._all_filtered_queue_indices)
            page_sz = max(1, self._queue_page_size_cells)
        return max(1, int(np.ceil(total / page_sz)))

    def _sync_retrain_drawer_toggle_text(self) -> None:
        arrow = "\u25be" if self.btn_retrain_drawer_toggle.isChecked() else "\u25b8"
        self.btn_retrain_drawer_toggle.setText(
            f"Retrain ({self._verified_total_count:,}) {arrow}"
        )

    def _on_retrain_drawer_toggled(self, checked: bool) -> None:
        self.retrain_drawer_container.setVisible(bool(checked))
        self._sync_retrain_drawer_toggle_text()

    def _get_adjudication_phenotype_options(self) -> List[str]:
        return [
            self.combo_adjudicate_label.itemText(i)
            for i in range(self.combo_adjudicate_label.count())
            if self.combo_adjudicate_label.itemText(i).strip()
        ]

    def _refresh_adjudicate_label_combo(self) -> None:
        choices: List[str] = []
        if self.prior_df is not None and not self.prior_df.empty:
            choices.extend(str(c) for c in self.prior_df.index)
        if self.stage2_res is not None:
            choices.extend(str(c) for c in self.stage2_res.class_names)
        if self.df_working is not None and "human_label" in self.df_working.columns:
            for raw_lbl in self.df_working["human_label"].dropna().unique():
                s_lbl = str(raw_lbl).strip()
                if s_lbl and s_lbl != "Unassigned":
                    choices.append(s_lbl)
        unique_choices = list(dict.fromkeys([c for c in choices if c] + ["Unassigned"]))
        curr = self.combo_adjudicate_label.currentText()
        self.combo_adjudicate_label.blockSignals(True)
        self.combo_adjudicate_label.clear()
        self.combo_adjudicate_label.addItems(unique_choices)
        if curr.strip():
            self.combo_adjudicate_label.setCurrentText(curr)
        self.combo_adjudicate_label.blockSignals(False)
        if getattr(self, "canvas_grid_ctrl", None) is not None:
            self.canvas_grid_ctrl._available_phenotypes = list(unique_choices)
            if hasattr(self.canvas_grid_ctrl, "paint_phenotype"):
                self.canvas_grid_ctrl.paint_phenotype = (
                    self.combo_adjudicate_label.currentText().strip()
                )

    def _clear_stage4_inspectors(
        self, message: str = "No items match the active queue filters."
    ) -> None:
        self.stage4_quant_profile.clear(message)
        self.lbl_stage4_profile_banner.setText(message)
        self.lbl_adjudication_target.setText("Target: None")
        if (
            self.canvas_grid_ctrl.is_active
            and self.chk_auto_sync_canvas.isChecked()
            and self._active_canvas_source == "stage4"
        ):
            self.exit_iris_canvas_grid()
        self._emit_review_state()

    def _refresh_review_filters_and_queue(self) -> None:
        df = self.df_working
        if df is None or df.empty:
            self._all_clusters = []
            self._displayed_clusters = []
            self._all_filtered_queue_indices = []
            self._displayed_queue_indices = []
            self._queue_page_idx = 0
            self.table_review_queue.setRowCount(0)
            self.lbl_queue_counts.setText("Queue: 0 items")
            self.lbl_queue_page.setText("Page 1 / 1")
            self.btn_queue_prev.setEnabled(False)
            self.btn_queue_next.setEnabled(False)
            self._clear_stage4_inspectors()
            return

        phenos = ["All Phenotypes"] + sorted(
            p for p in df["candidate_label"].dropna().astype(str).unique() if p
        )
        samples = (
            ["All Samples"]
            + sorted(s for s in df[GROUP_COL].dropna().astype(str).unique() if s)
            if GROUP_COL in df.columns
            else ["All Samples"]
        )

        for combo, items in (
            (self.combo_review_pheno, phenos),
            (self.combo_review_sample, samples),
        ):
            curr = combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(items)
            if curr in items:
                combo.setCurrentText(curr)
            combo.blockSignals(False)

        self._queue_page_idx = 0
        self._refresh_review_queue()

    def _invalidate_stage4_caches(self) -> None:
        """Clear cached micro-clusters, status code vectors, and lookup tables."""
        self._cluster_cache.clear()
        self._cluster_pos_by_id.clear()
        self._working_cache_df_id = None
        self._working_cache_len = -1
        self._conf_code_arr = None
        self._rev_code_arr = None
        self._cid_to_pos = None
        self._adjudication_version += 1
        self._graduation_cache = None

    def _ensure_working_cache(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return cached ``(conf_codes, rev_codes)`` uint8 vectors for ``self.df_working``."""
        df = self.df_working
        if df is None or df.empty:
            empty = np.zeros(0, dtype=np.uint8)
            return empty, empty
        if (
            self._working_cache_df_id == id(df)
            and self._working_cache_len == len(df)
            and self._conf_code_arr is not None
            and self._rev_code_arr is not None
        ):
            return self._conf_code_arr, self._rev_code_arr

        n = len(df)
        conf_c = np.full(n, 2, dtype=np.uint8)
        if "confidence_level" in df.columns:
            conf_s = df["confidence_level"].fillna("").astype(str).str.strip().str.upper()
            conf_arr = conf_s.to_numpy()
            conf_c = np.zeros(n, dtype=np.uint8)
            conf_c[conf_arr == "HIGH"] = 1
            conf_c[conf_arr == "LOW"] = 2
            conf_c[conf_arr == "HUMAN_VERIFIED"] = 3
            conf_c[conf_arr == "VERIFIED_UNASSIGNED"] = 4

        rev_c = np.zeros(n, dtype=np.uint8)
        if "review_status" in df.columns:
            rev_s = df["review_status"].fillna("").astype(str).str.strip().str.lower()
            rev_arr = rev_s.to_numpy()
            rev_c[rev_arr == "reviewed"] = 1
            rev_c[rev_arr == "auto_unassigned"] = 2

        self._cluster_cache.clear()
        self._cluster_pos_by_id.clear()
        self._working_cache_df_id = id(df)
        self._working_cache_len = n
        self._conf_code_arr = conf_c
        self._rev_code_arr = rev_c
        self._cid_to_pos = None
        self._adjudication_version += 1
        self._graduation_cache = None
        return conf_c, rev_c

    @staticmethod
    def _sort_micro_clusters(
        clusters: List[HITLMicroCluster], sort_mode: str
    ) -> List[HITLMicroCluster]:
        if sort_mode == "Conflict Score":
            clusters.sort(key=lambda mc: (-mc.mean_conflict, -mc.n_cells))
        elif sort_mode == "Low Agreement":
            clusters.sort(key=lambda mc: (mc.mean_agreement, mc.mean_confidence, -mc.n_cells))
        elif sort_mode == "Narrow Margin":
            clusters.sort(key=lambda mc: (mc.mean_confidence, -mc.n_cells))
        else:
            clusters.sort(
                key=lambda mc: (
                    -(
                        (1.0 - mc.mean_confidence)
                        + (1.0 - mc.mean_agreement)
                        + 0.5 * min(max(mc.mean_conflict, 0.0), 4.0)
                    ),
                    -mc.n_cells,
                )
            )
        return clusters

    @staticmethod
    def _clone_micro_cluster_for_mask(
        base: HITLMicroCluster,
        orig_pos: np.ndarray,
        proto_pos_in_members: np.ndarray,
        keep_mask: np.ndarray,
    ) -> Optional[HITLMicroCluster]:
        n_kept = int(np.count_nonzero(keep_mask))
        if n_kept == 0:
            return None
        if n_kept == len(orig_pos):
            return HITLMicroCluster(
                cluster_id=base.cluster_id,
                triage_category=base.triage_category,
                candidate_label=base.candidate_label,
                runner_up_label=base.runner_up_label,
                n_cells=base.n_cells,
                mean_confidence=base.mean_confidence,
                mean_agreement=base.mean_agreement,
                mean_conflict=base.mean_conflict,
                marker_summary=base.marker_summary,
                prototype_cell_ids=list(base.prototype_cell_ids),
                prototype_df_indices=list(base.prototype_df_indices),
                member_df_indices=list(base.member_df_indices),
                member_cell_ids=list(base.member_cell_ids),
                marker_signature=base.marker_signature,
                top2_summary=base.top2_summary,
                display_name=base.display_name,
                candidate_pct=base.candidate_pct,
                runner_up_pct=base.runner_up_pct,
                cohesion_score=base.cohesion_score,
            )
        kept_slots = np.flatnonzero(keep_mask)
        kept_df_indices = [base.member_df_indices[int(s)] for s in kept_slots]
        kept_cids = [base.member_cell_ids[int(s)] for s in kept_slots]
        proto_df: List[Any] = []
        proto_cids: List[Any] = []
        seen_slots: set[int] = set()
        for slot in proto_pos_in_members:
            s_i = int(slot)
            if 0 <= s_i < len(keep_mask) and keep_mask[s_i]:
                seen_slots.add(s_i)
                proto_df.append(base.member_df_indices[s_i])
                proto_cids.append(base.member_cell_ids[s_i])
        if len(proto_df) < min(16, n_kept):
            for s_i in kept_slots:
                si = int(s_i)
                if si not in seen_slots:
                    seen_slots.add(si)
                    proto_df.append(base.member_df_indices[si])
                    proto_cids.append(base.member_cell_ids[si])
                    if len(proto_df) >= 16:
                        break
        return HITLMicroCluster(
            cluster_id=base.cluster_id,
            triage_category=base.triage_category,
            candidate_label=base.candidate_label,
            runner_up_label=base.runner_up_label,
            n_cells=n_kept,
            mean_confidence=base.mean_confidence,
            mean_agreement=base.mean_agreement,
            mean_conflict=base.mean_conflict,
            marker_summary=base.marker_summary,
            prototype_cell_ids=proto_cids,
            prototype_df_indices=proto_df,
            member_df_indices=kept_df_indices,
            member_cell_ids=kept_cids,
            marker_signature=base.marker_signature,
            top2_summary=base.top2_summary,
            display_name=base.display_name,
            candidate_pct=base.candidate_pct,
            runner_up_pct=base.runner_up_pct,
            cohesion_score=base.cohesion_score,
        )

    def _build_and_wrap_cluster_records(
        self,
        df: pd.DataFrame,
        meta_mask: Optional[np.ndarray],
        status_key: str,
        resolution: float,
        cfg: HITLEnsembleConfig,
    ) -> List[Dict[str, Any]]:
        sub_for_cluster = df if meta_mask is None else df.loc[meta_mask]
        markers = (
            list(self.stage1_res.phenotyping_markers)
            if self.stage1_res is not None
            else self._active_phenotyping_markers()
        )
        cal_df = self.stage1_res.cal_thresh_df if self.stage1_res is not None else None
        ens_probs_raw = (
            self.stage3_res.ensemble_probs
            if self.stage3_res is not None
            else df.attrs.get("ensemble_probs")
        )
        ens_probs_sub: Optional[np.ndarray] = None
        if ens_probs_raw is not None:
            try:
                ens_arr = np.asarray(ens_probs_raw, dtype=float)
                if len(ens_arr) == len(df):
                    ens_probs_sub = ens_arr if meta_mask is None else ens_arr[meta_mask]
            except Exception:
                ens_probs_sub = None
        cls_names = (
            list(self.stage3_res.class_names)
            if self.stage3_res is not None
            else df.attrs.get("ensemble_classes")
        )
        try:
            raw_clusters = build_hitl_micro_clusters(
                sub_for_cluster,
                markers,
                target_total_clusters=cfg.micro_cluster_target_k,
                n_prototypes=16,
                cofactor=cfg.arcsinh_cofactor,
                status_filter=status_key,
                random_state=cfg.random_state,
                cal_thresh_df=cal_df,
                ensemble_probs=ens_probs_sub,
                class_names=cls_names,
                resolution=resolution,
                clustering_mode="expression",
            )
        except TypeError:
            raw_clusters = build_hitl_micro_clusters(
                sub_for_cluster,
                markers,
                target_total_clusters=cfg.micro_cluster_target_k,
                n_prototypes=16,
                cofactor=cfg.arcsinh_cofactor,
                status_filter=status_key,
                random_state=cfg.random_state,
            )

        records: List[Dict[str, Any]] = []
        df_index = df.index
        for mc in raw_clusters:
            pos = df_index.get_indexer(mc.member_df_indices)
            valid_slots = pos >= 0
            if not np.all(valid_slots):
                pos = pos[valid_slots]
                mc.member_df_indices = [
                    idx for idx, ok in zip(mc.member_df_indices, valid_slots) if ok
                ]
                mc.member_cell_ids = [
                    cid for cid, ok in zip(mc.member_cell_ids, valid_slots) if ok
                ]
                mc.n_cells = len(mc.member_df_indices)
            slot_lookup = {idx_val: s_i for s_i, idx_val in enumerate(mc.member_df_indices)}
            proto_slots = np.array(
                [slot_lookup[p_idx] for p_idx in mc.prototype_df_indices if p_idx in slot_lookup],
                dtype=np.intp,
            )
            records.append(
                {
                    "base": mc,
                    "orig_pos": np.asarray(pos, dtype=np.intp),
                    "proto_slots": proto_slots,
                }
            )
        return records

    def _refresh_review_queue(self) -> None:
        df = self.df_working
        if df is None or df.empty:
            self._all_clusters = []
            self._cluster_pos_by_id.clear()
            self._displayed_clusters = []
            self._all_filtered_queue_indices = []
            self._displayed_queue_indices = []
            self.table_review_queue.setRowCount(0)
            self.lbl_queue_counts.setText("Queue: 0 items")
            self.lbl_queue_page.setText("Page 1 / 1")
            self.btn_queue_prev.setEnabled(False)
            self.btn_queue_next.setEnabled(False)
            self._clear_stage4_inspectors()
            return

        if "triage_category" not in df.columns:
            df["triage_category"] = [
                map_triage_reason_to_category(r, c)
                for r, c in zip(
                    df.get("triage_reason", pd.Series("", index=df.index)),
                    df.get("confidence_level", pd.Series("LOW", index=df.index)),
                )
            ]

        conf_c, rev_c = self._ensure_working_cache()

        status_mode = self.combo_review_status.currentText()
        cat_flt = self.combo_triage_category.currentText()
        pheno_flt = self.combo_review_pheno.currentText()
        sample_flt = self.combo_review_sample.currentText()
        sort_mode = self.combo_review_sort.currentText()
        is_cluster_mode = self._is_cluster_queue_mode()
        if hasattr(self, "combo_cluster_granularity"):
            self.combo_cluster_granularity.setEnabled(is_cluster_mode)

        has_meta_filter = bool(
            (cat_flt and cat_flt != "All Categories")
            or (pheno_flt and pheno_flt != "All Phenotypes")
            or (sample_flt and sample_flt != "All Samples" and GROUP_COL in df.columns)
        )

        def _compute_meta_mask() -> Optional[np.ndarray]:
            if not has_meta_filter:
                return None
            m_mask = np.ones(len(df), dtype=bool)
            if cat_flt and cat_flt != "All Categories":
                m_mask &= (df["triage_category"].astype(str) == cat_flt).to_numpy()
            if pheno_flt and pheno_flt != "All Phenotypes":
                m_mask &= (
                    (df["candidate_label"].astype(str) == pheno_flt)
                    | df["top2_candidates"].astype(str).str.contains(re.escape(pheno_flt), na=False)
                ).to_numpy()
            if sample_flt and sample_flt != "All Samples" and GROUP_COL in df.columns:
                m_mask &= (df[GROUP_COL].astype(str) == sample_flt).to_numpy()
            return m_mask

        if is_cluster_mode:
            status_map = {
                "Pending LOW": "pending",
                "Reviewed": "reviewed",
                "Auto-Unassigned": "auto_unassigned",
                "All": "all",
            }
            status_key = status_map.get(status_mode, "pending")
            cfg = self._build_config(use_stage3_margin=True)
            resolution = self._cluster_resolution_value()
            filter_sig = (
                cat_flt or "All Categories",
                pheno_flt or "All Phenotypes",
                (sample_flt or "All Samples") if GROUP_COL in df.columns else "All Samples",
            )
            core_key = (
                int(self.review_round),
                round(float(resolution), 4),
                round(float(cfg.arcsinh_cofactor), 4),
            )
            cache_key = (
                *core_key,
                filter_sig,
                status_key,
            )

            clusters: List[HITLMicroCluster] = []
            self._cluster_pos_by_id.clear()

            if status_key == "reviewed":
                pending_key = (*core_key, filter_sig, "pending")
                pending_records = self._cluster_cache.get(pending_key, [])
                covered_pos: set[int] = set()
                for rec in pending_records:
                    orig_pos = rec["orig_pos"]
                    keep = rev_c[orig_pos] == 1
                    if np.any(keep):
                        kept_pos = orig_pos[keep]
                        covered_pos.update(int(p) for p in kept_pos)
                        mc_proj = self._clone_micro_cluster_for_mask(
                            rec["base"], orig_pos, rec["proto_slots"], keep
                        )
                        if mc_proj is not None:
                            clusters.append(mc_proj)
                            self._cluster_pos_by_id[mc_proj.cluster_id] = kept_pos

                meta_mask = _compute_meta_mask()
                rev_mask = rev_c == 1
                if meta_mask is not None:
                    rev_mask = rev_mask & meta_mask
                all_rev_pos = np.flatnonzero(rev_mask)
                uncovered_pos = (
                    np.array([p for p in all_rev_pos if int(p) not in covered_pos], dtype=np.intp)
                    if covered_pos
                    else all_rev_pos
                )
                if uncovered_pos.size > 0:
                    uncov_key = (*cache_key, "uncovered", tuple(uncovered_pos.tolist()))
                    uncov_records = self._cluster_cache.get(uncov_key)
                    if uncov_records is None:
                        uncov_mask = np.zeros(len(df), dtype=bool)
                        uncov_mask[uncovered_pos] = True
                        uncov_records = self._build_and_wrap_cluster_records(
                            df, uncov_mask, "reviewed", resolution, cfg
                        )
                        existing_ids = {c.cluster_id for c in clusters}
                        offset = len(existing_ids)
                        for idx_u, rec in enumerate(uncov_records):
                            cand_id = rec["base"].cluster_id
                            if cand_id in existing_ids:
                                cand_id = f"MC-R{offset + idx_u + 1:03d}"
                                rec["base"].cluster_id = cand_id
                            existing_ids.add(cand_id)
                        self._cluster_cache[uncov_key] = uncov_records
                    for rec in uncov_records:
                        orig_pos = rec["orig_pos"]
                        keep = rev_c[orig_pos] == 1
                        mc_proj = self._clone_micro_cluster_for_mask(
                            rec["base"], orig_pos, rec["proto_slots"], keep
                        )
                        if mc_proj is not None:
                            clusters.append(mc_proj)
                            self._cluster_pos_by_id[mc_proj.cluster_id] = orig_pos[keep]
            else:
                records = self._cluster_cache.get(cache_key)
                if records is None:
                    meta_mask = _compute_meta_mask()
                    records = self._build_and_wrap_cluster_records(
                        df, meta_mask, status_key, resolution, cfg
                    )
                    self._cluster_cache[cache_key] = records

                for rec in records:
                    orig_pos = rec["orig_pos"]
                    if status_key == "pending":
                        keep = (conf_c[orig_pos] == 2) & (rev_c[orig_pos] == 0)
                    elif status_key == "auto_unassigned":
                        keep = rev_c[orig_pos] == 2
                    else:
                        keep = np.ones(len(orig_pos), dtype=bool)
                    mc_proj = self._clone_micro_cluster_for_mask(
                        rec["base"], orig_pos, rec["proto_slots"], keep
                    )
                    if mc_proj is not None:
                        clusters.append(mc_proj)
                        self._cluster_pos_by_id[mc_proj.cluster_id] = orig_pos[keep]

            self._sort_micro_clusters(clusters, sort_mode)
            self._all_clusters = clusters
            self._all_filtered_queue_indices = []
        else:
            if status_mode == "Pending LOW":
                status_mask = (conf_c == 2) & (rev_c == 0)
            elif status_mode == "Reviewed":
                status_mask = rev_c == 1
            elif status_mode == "Auto-Unassigned":
                status_mask = rev_c == 2
            else:
                status_mask = np.ones(len(df), dtype=bool)

            meta_mask = _compute_meta_mask()
            comb_mask = status_mask if meta_mask is None else (meta_mask & status_mask)
            pos_sel = np.flatnonzero(comb_mask)
            if pos_sel.size > 0:
                sub = df.iloc[pos_sel]
                conf_v = pd.to_numeric(sub["ensemble_confidence"], errors="coerce").fillna(0.0).to_numpy()
                agr_v = pd.to_numeric(sub["ensemble_agreement"], errors="coerce").fillna(0.0).to_numpy()
                mrg_v = pd.to_numeric(sub["top2_prob_margin"], errors="coerce").fillna(1.0).to_numpy()
                cfl_v = pd.to_numeric(sub["max_conflict_score"], errors="coerce").fillna(0.0).to_numpy()
                if sort_mode == "Conflict Score":
                    sort_keys = -cfl_v
                elif sort_mode == "Low Agreement":
                    sort_keys = agr_v + 0.1 * conf_v
                elif sort_mode == "Narrow Margin":
                    sort_keys = mrg_v + 0.1 * conf_v
                else:
                    sort_keys = -(
                        (1.0 - conf_v)
                        + (1.0 - agr_v)
                        + 0.5 * np.clip(cfl_v, 0.0, 4.0)
                        - 0.5 * mrg_v
                    )
                order = np.argsort(sort_keys, kind="mergesort")
                self._all_filtered_queue_indices = list(df.index[pos_sel[order]])
            else:
                self._all_filtered_queue_indices = []
            self._all_clusters = []
            self._cluster_pos_by_id.clear()

        self._render_current_queue_page()

    def _render_current_queue_page(self, *_args: Any) -> None:
        df = self.df_working
        if df is None or df.empty:
            return
        conf_c, rev_c = self._ensure_working_cache()
        n_pending = int(np.count_nonzero((conf_c == 2) & (rev_c == 0)))
        n_rev = int(np.count_nonzero(rev_c == 1))
        n_auto = int(np.count_nonzero(rev_c == 2))

        total_pages = self._queue_total_pages()
        self._queue_page_idx = max(0, min(self._queue_page_idx, total_pages - 1))
        is_cluster_mode = self._is_cluster_queue_mode()
        show_all_cols = bool(self.chk_queue_all_cols.isChecked())
        prev_row = self.table_review_queue.currentRow()
        keep_row = self.sender() is self.chk_queue_all_cols

        self.table_review_queue.blockSignals(True)
        try:
            hdr = self.table_review_queue.horizontalHeader()
            if is_cluster_mode:
                if show_all_cols:
                    headers = [
                        "Cluster",
                        "Marker Signature",
                        "Top-2 Candidates",
                        "Cells",
                        "Triage",
                        "Conf",
                        "Agree",
                        "Status",
                        "Assigned",
                    ]
                else:
                    headers = [
                        "Cluster",
                        "Marker Signature",
                        "Top-2 Candidates",
                        "Cells",
                    ]
                self.table_review_queue.setColumnCount(len(headers))
                self.table_review_queue.setHorizontalHeaderLabels(headers)
                start = self._queue_page_idx * self._queue_page_size_clusters
                end = min(len(self._all_clusters), start + self._queue_page_size_clusters)
                shown_clusters = self._all_clusters[start:end]
                self._displayed_clusters = list(shown_clusters)
                self._displayed_queue_indices = []
                self.table_review_queue.setRowCount(len(shown_clusters))

                has_rev_col = "review_status" in df.columns
                has_hlbl_col = "human_label" in df.columns
                for r_idx, mc in enumerate(shown_clusters):
                    conf_txt = f"{mc.mean_confidence * 100.0:.1f}%"
                    agree_txt = f"{mc.mean_agreement * 100.0:.0f}%"
                    conflict_txt = f"{mc.mean_conflict:.2f}"
                    sig_txt = (
                        str(getattr(mc, "marker_signature", "") or "").strip()
                        or mc.marker_summary
                        or "Mixed"
                    )
                    top2_txt = (
                        str(getattr(mc, "top2_summary", "") or "").strip()
                        or f"{mc.candidate_label} vs {mc.runner_up_label}"
                    )
                    cluster_status = "pending"
                    cluster_assigned = ""
                    mc_pos = self._cluster_pos_by_id.get(mc.cluster_id)
                    if mc_pos is None:
                        raw_pos = df.index.get_indexer(mc.member_df_indices)
                        mc_pos = raw_pos[raw_pos >= 0]
                    if mc_pos.size > 0 and has_rev_col:
                        mem_rev_c = rev_c[mc_pos]
                        if np.all(mem_rev_c == 1):
                            cluster_status = "reviewed"
                        elif np.any(mem_rev_c == 1):
                            cluster_status = "partial"
                        elif np.all(mem_rev_c == 2):
                            cluster_status = "auto_unassigned"
                        if has_hlbl_col and np.any(mem_rev_c == 1):
                            hlbl_col_idx = df.columns.get_loc("human_label")
                            hlbls = [
                                str(v).strip()
                                for v in df.iloc[mc_pos, hlbl_col_idx].dropna().unique()
                                if str(v).strip()
                            ]
                            if hlbls:
                                cluster_assigned = hlbls[0] if len(hlbls) == 1 else "Mixed"

                    if show_all_cols:
                        vals = [
                            mc.cluster_id,
                            sig_txt,
                            top2_txt,
                            f"{mc.n_cells:,}",
                            mc.triage_category,
                            conf_txt,
                            agree_txt,
                            cluster_status,
                            cluster_assigned,
                        ]
                    else:
                        vals = [
                            mc.cluster_id,
                            sig_txt,
                            top2_txt,
                            f"{mc.n_cells:,}",
                        ]
                    tooltip = (
                        f"Cluster: {mc.cluster_id}\n"
                        f"Marker Signature: {sig_txt}\n"
                        f"Top-2: {top2_txt}\n"
                        f"Cells: {mc.n_cells:,}\n"
                        f"Category: {mc.triage_category}\n"
                        f"Confidence: {conf_txt}\n"
                        f"Agreement: {agree_txt}\n"
                        f"Conflict: {conflict_txt}\n"
                        f"Marker Summary: {mc.marker_summary or 'N/A'}"
                    )
                    cat_color = _CATEGORY_COLORS.get(mc.triage_category)
                    for c_idx, txt in enumerate(vals):
                        item = QTableWidgetItem(txt)
                        item.setFlags(Qt.ItemIsSelectable | Qt.ItemIsEnabled)
                        item.setData(Qt.UserRole, mc.cluster_id)
                        item.setToolTip(tooltip)
                        if show_all_cols and c_idx == 4 and cat_color:
                            item.setForeground(QColor(cat_color))
                        elif show_all_cols and cluster_status == "reviewed" and c_idx in (7, 8):
                            item.setForeground(QColor(CONFIDENCE_HIGH_COLOR))
                        self.table_review_queue.setItem(r_idx, c_idx, item)

                if show_all_cols:
                    for c_i in range(len(headers)):
                        hdr.setSectionResizeMode(c_i, QHeaderView.Interactive)
                    self.table_review_queue.resizeColumnsToContents()
                else:
                    for c_i in range(len(headers)):
                        hdr.setSectionResizeMode(
                            c_i,
                            QHeaderView.Stretch if c_i in (1, 2) else QHeaderView.ResizeToContents,
                        )

                total_cells_in_clusters = sum(mc.n_cells for mc in self._all_clusters)
                self.lbl_queue_counts.setText(
                    f"Expression Clusters: {len(self._all_clusters)} "
                    f"({total_cells_in_clusters:,} cells) | "
                    f"Pending: {n_pending:,} | Auto-Unassigned: {n_auto:,} | Reviewed: {n_rev:,}"
                )
                n_shown = len(shown_clusters)
            else:
                if show_all_cols:
                    headers = [
                        "Top-2 Candidates",
                        "Triage",
                        "Sample",
                        "Conf",
                        "Agree",
                        "Margin",
                        "Conflict",
                        "Status",
                        "Assigned",
                        "cell_id",
                    ]
                else:
                    headers = [
                        "Top-2 Candidates",
                        "Triage",
                        "Sample",
                        "Conf",
                    ]
                self.table_review_queue.setColumnCount(len(headers))
                self.table_review_queue.setHorizontalHeaderLabels(headers)
                start = self._queue_page_idx * self._queue_page_size_cells
                end = min(
                    len(self._all_filtered_queue_indices), start + self._queue_page_size_cells
                )
                shown_indices = self._all_filtered_queue_indices[start:end]
                self._displayed_queue_indices = list(shown_indices)
                self._displayed_clusters = []
                shown = df.loc[shown_indices]
                self.table_review_queue.setRowCount(len(shown))

                cls_names = (
                    list(self.stage3_res.class_names) if self.stage3_res is not None else None
                )
                for r_idx, (df_idx, row) in enumerate(shown.iterrows()):
                    row_dict = row.to_dict()
                    cat_str = str(row.get("triage_category", ""))
                    if not cat_str:
                        cat_str = map_triage_reason_to_category(
                            row.get("triage_reason", ""),
                            row.get("confidence_level", "LOW"),
                        )
                    if "cell_id" in row and pd.notna(row["cell_id"]):
                        raw_cid = row["cell_id"]
                        try:
                            cell_id_str = str(int(raw_cid))
                        except (TypeError, ValueError):
                            cell_id_str = str(raw_cid)
                    else:
                        cell_id_str = str(df_idx)
                    sample_str = str(row.get(GROUP_COL, "Sample_1"))
                    cand_str = str(row.get("candidate_label", ""))
                    probs_row = self._resolve_probs_row_for_df_idx(df_idx)
                    top2_badge = format_cell_top2_badge(
                        row_dict, probs_row=probs_row, class_names=cls_names
                    ) or cand_str
                    conf_pct = float(row.get("ensemble_confidence", 0.0) or 0.0) * 100.0
                    agr_pct = float(row.get("ensemble_agreement", 0.0) or 0.0) * 100.0
                    margin_val = float(row.get("top2_prob_margin", 0.0) or 0.0)
                    conflict_val = float(row.get("max_conflict_score", 0.0) or 0.0)
                    status_str = str(row.get("review_status", "pending"))
                    human_str = str(row.get("human_label", "") or "")
                    reason_str = str(row.get("triage_reason", "") or "N/A")

                    if show_all_cols:
                        vals = [
                            top2_badge,
                            cat_str,
                            sample_str,
                            f"{conf_pct:.1f}%",
                            f"{agr_pct:.0f}%",
                            f"{margin_val:.2f}",
                            f"{conflict_val:.2f}",
                            status_str,
                            human_str,
                            cell_id_str,
                        ]
                    else:
                        vals = [
                            top2_badge,
                            cat_str,
                            sample_str,
                            f"{conf_pct:.1f}%",
                        ]
                    tooltip = (
                        f"cell_id: {cell_id_str} | Sample: {sample_str}\n"
                        f"Category: {cat_str} | Top-2: {top2_badge} ({conf_pct:.1f}%)\n"
                        f"Agreement: {agr_pct:.0f}% | Margin: {margin_val:.2f} | "
                        f"Conflict: {conflict_val:.2f}\n"
                        f"Status: {status_str} | Human Label: {human_str or 'None'}\n"
                        f"Triage Reason: {reason_str}"
                    )
                    is_rev = status_str.lower() == "reviewed"
                    cat_color = _CATEGORY_COLORS.get(cat_str)
                    for c_idx, txt in enumerate(vals):
                        item = QTableWidgetItem(txt)
                        item.setFlags(Qt.ItemIsSelectable | Qt.ItemIsEnabled)
                        item.setData(Qt.UserRole, int(df_idx))
                        item.setToolTip(tooltip)
                        if show_all_cols and is_rev and c_idx in (7, 8):
                            item.setForeground(QColor(CONFIDENCE_HIGH_COLOR))
                        elif c_idx == 1 and cat_color:
                            item.setForeground(QColor(cat_color))
                        self.table_review_queue.setItem(r_idx, c_idx, item)

                if show_all_cols:
                    for c_i in range(len(headers)):
                        hdr.setSectionResizeMode(c_i, QHeaderView.Interactive)
                    self.table_review_queue.resizeColumnsToContents()
                else:
                    for c_i in range(len(headers)):
                        hdr.setSectionResizeMode(
                            c_i,
                            QHeaderView.Stretch if c_i == 0 else QHeaderView.ResizeToContents,
                        )

                self.lbl_queue_counts.setText(
                    f"Showing {len(shown):,} of {len(self._all_filtered_queue_indices):,} cells | "
                    f"Pending: {n_pending:,} | Auto-Unassigned: {n_auto:,} | Reviewed: {n_rev:,}"
                )
                n_shown = len(shown)
        finally:
            self.table_review_queue.blockSignals(False)

        self.lbl_queue_page.setText(f"Page {self._queue_page_idx + 1} / {total_pages}")
        self.btn_queue_prev.setEnabled(self._queue_page_idx > 0)
        self.btn_queue_next.setEnabled(self._queue_page_idx + 1 < total_pages)
        self._update_graduation_telemetry()

        if n_shown > 0:
            target_row = prev_row if (keep_row and 0 <= prev_row < n_shown) else 0
            self.table_review_queue.blockSignals(True)
            self.table_review_queue.selectRow(target_row)
            self.table_review_queue.setCurrentCell(target_row, 0)
            self.table_review_queue.blockSignals(False)
            self._inspect_queue_row(target_row)
        else:
            self._update_stage4_canvas_nav()
            self._clear_stage4_inspectors("No cells or clusters match active filters.")

    def _on_queue_current_cell_changed(
        self, row: int, _col: int, _prev_r: int, _prev_c: int
    ) -> None:
        if self._is_cluster_queue_mode():
            if 0 <= row < len(self._displayed_clusters):
                self._inspect_queue_row(row)
        elif 0 <= row < len(self._displayed_queue_indices):
            self._inspect_queue_row(row)

    def _on_queue_selection_changed(self) -> None:
        rows = sorted({idx.row() for idx in self.table_review_queue.selectedIndexes()})
        if rows:
            self._inspect_queue_row(rows[0])

    def _inspect_queue_row(self, table_row: int) -> None:
        if self.df_working is None or self.df_working.empty:
            return

        markers = (
            list(self.stage1_res.phenotyping_markers)
            if self.stage1_res is not None
            else self._active_phenotyping_markers()
        )
        cal_df = self.stage1_res.cal_thresh_df if self.stage1_res is not None else None
        prior = (
            self.stage1_res.prior
            if self.stage1_res is not None
            else (self.prior_df if self.prior_df is not None else None)
        )
        cfg = self._build_config()

        class_names: List[str] = []
        model_names: List[str] = []
        weights: Dict[str, float] = {}
        if self.stage3_res is not None:
            class_names = list(self.stage3_res.class_names)
            model_names = list(self.stage3_res.ensemble_weights.keys())
            weights = dict(self.stage3_res.ensemble_weights)

        active_cluster_id: Optional[str] = None
        active_df_idx: Optional[Any] = None

        if self._is_cluster_queue_mode():
            if not (0 <= table_row < len(self._displayed_clusters)):
                return
            mc = self._displayed_clusters[table_row]
            active_cluster_id = mc.cluster_id
            if self._last_inspected_cluster_id != active_cluster_id:
                self._cluster_member_page_idx = 0
                self._cluster_member_cell_idx = 0
                self._last_inspected_cluster_id = active_cluster_id
                if active_cluster_id != self._painted_cluster_id:
                    self._painted_df_indices_in_grid.clear()
                    self._painted_cluster_id = None
            proto_indices = [
                idx for idx in mc.prototype_df_indices if idx in self.df_working.index
            ]
            if not proto_indices:
                proto_indices = [
                    idx for idx in mc.member_df_indices[:16] if idx in self.df_working.index
                ]
            proto_df = self.df_working.loc[proto_indices].copy()

            mem_indices = [
                idx for idx in mc.member_df_indices if idx in self.df_working.index
            ]
            mem_df = self.df_working.loc[mem_indices].copy() if mem_indices else proto_df
            probs_slice: Optional[np.ndarray] = None
            if self.stage3_res is not None and mem_indices:
                locs = [
                    self.df_working.index.get_loc(idx)
                    for idx in mem_indices
                ]
                int_locs = [
                    int(loc)
                    for loc in locs
                    if isinstance(loc, (int, np.integer))
                    and 0 <= int(loc) < len(self.stage3_res.ensemble_probs)
                ]
                if int_locs:
                    probs_slice = self.stage3_res.ensemble_probs[int_locs]

            prior_row = (
                prior.loc[mc.candidate_label]
                if prior is not None and mc.candidate_label in prior.index
                else None
            )
            vote_cols = [f"pred_{m}" for m in model_names if f"pred_{m}" in mem_df.columns]
            disp_lbl = (
                str(getattr(mc, "display_name", "") or "").strip()
                or f"{mc.candidate_label} vs {mc.runner_up_label}"
            )
            prof_title = (
                f"{mc.cluster_id}: {mc.triage_category} | {disp_lbl} (n={mc.n_cells:,})"
            )
            self.lbl_stage4_profile_banner.setText(prof_title)
            self.stage4_quant_profile.update_profile(
                mem_df,
                markers,
                model_vote_cols=vote_cols,
                prior_row=prior_row,
                title=prof_title,
                cofactor=cfg.arcsinh_cofactor,
                cal_thresh_df=cal_df,
                class_names=class_names,
                probs_row=probs_slice,
                model_names=model_names,
                ensemble_weights=weights,
            )
            if (
                self.quant_profile_dialog is not None
                and self.quant_profile_dialog.isVisible()
            ):
                self.quant_profile_dialog.update_profile(
                    mem_df,
                    markers,
                    model_vote_cols=vote_cols,
                    prior_row=prior_row,
                    title=prof_title,
                    cofactor=cfg.arcsinh_cofactor,
                    cal_thresh_df=cal_df,
                    class_names=class_names,
                    probs_row=probs_slice,
                    model_names=model_names,
                    ensemble_weights=weights,
                )
            sel_clusters = self._selected_clusters()
            sel_rows = self._selected_queue_rows()
            if len(sel_clusters) > 1 and table_row in sel_rows:
                total_c = sum(c.n_cells for c in sel_clusters)
                self.lbl_adjudication_target.setText(
                    f"Target: {len(sel_clusters)} clusters ({total_c:,} cells)"
                )
            else:
                self.lbl_adjudication_target.setText(
                    f"Target: {mc.cluster_id} | {disp_lbl} ({mc.n_cells:,} cells)"
                )
        else:
            self._last_inspected_cluster_id = None
            self._painted_cluster_id = None
            if not (0 <= table_row < len(self._displayed_queue_indices)):
                return
            df_idx = self._displayed_queue_indices[table_row]
            active_df_idx = df_idx
            row_s = self.df_working.loc[df_idx]
            if "cell_id" in row_s and pd.notna(row_s["cell_id"]):
                try:
                    cid_str = str(int(row_s["cell_id"]))
                except (TypeError, ValueError):
                    cid_str = str(row_s["cell_id"])
            else:
                cid_str = str(df_idx)
            cand_str = str(row_s.get("candidate_label", ""))

            probs_row: Optional[np.ndarray] = None
            if self.stage3_res is not None:
                pos = self.df_working.index.get_loc(df_idx)
                if isinstance(pos, (int, np.integer)) and pos < len(self.stage3_res.ensemble_probs):
                    probs_row = self.stage3_res.ensemble_probs[int(pos)]

            prior_row = (
                prior.loc[cand_str]
                if prior is not None and cand_str in prior.index
                else None
            )
            row_dict = row_s.to_dict()
            vote_cols = [f"pred_{m}" for m in model_names if f"pred_{m}" in row_dict]
            sample_txt = str(row_dict.get(GROUP_COL, "Sample_1") or "Sample_1")
            prof_title = (
                f"Cell {cid_str} ({sample_txt}): "
                f"{cand_str} [{row_dict.get('confidence_level', 'LOW')}]"
            )
            self.lbl_stage4_profile_banner.setText(prof_title)
            self.stage4_quant_profile.update_profile(
                row_dict,
                markers,
                model_vote_cols=vote_cols,
                prior_row=prior_row,
                title=prof_title,
                cofactor=cfg.arcsinh_cofactor,
                cal_thresh_df=cal_df,
                class_names=class_names,
                probs_row=probs_row,
                model_names=model_names,
                ensemble_weights=weights,
            )
            if (
                self.quant_profile_dialog is not None
                and self.quant_profile_dialog.isVisible()
            ):
                self.quant_profile_dialog.update_profile(
                    row_dict,
                    markers,
                    model_vote_cols=vote_cols,
                    prior_row=prior_row,
                    title=prof_title,
                    cofactor=cfg.arcsinh_cofactor,
                    cal_thresh_df=cal_df,
                    class_names=class_names,
                    probs_row=probs_row,
                    model_names=model_names,
                    ensemble_weights=weights,
                )
            sel_rows = self._selected_queue_rows()
            if len(sel_rows) > 1 and table_row in sel_rows:
                self.lbl_adjudication_target.setText(
                    f"Target: {len(sel_rows)} cells (Primary: Cell {cid_str})"
                )
            else:
                self.lbl_adjudication_target.setText(f"Target: Cell {cid_str} ({sample_txt})")

        self._update_stage4_canvas_nav()

        if (
            self.canvas_grid_ctrl.is_active
            and self.chk_auto_sync_canvas.isChecked()
            and self._active_canvas_source == "stage4"
            and not self._handling_canvas_tile_select
        ):
            same_queue = (
                getattr(self, "_projected_queue_signature", None)
                == self._current_queue_signature()
            )
            active_mode = self.canvas_grid_ctrl.active_mode
            if active_mode == GRID_MODE_ALL_CLUSTERS and same_queue:
                matched_tile = self._find_projected_tile_index(
                    cluster_id=active_cluster_id,
                    df_idx=active_df_idx,
                    fallback_pos=table_row,
                )
                if matched_tile is not None:
                    self.canvas_grid_ctrl.select_tile_index(matched_tile)
                    if (
                        hasattr(self, "chk_auto_focus_channels")
                        and self.chk_auto_focus_channels.isChecked()
                    ):
                        self.focus_defining_channels()
                else:
                    self._project_stage4_canvas(reset_camera=False)
            else:
                self._project_stage4_canvas(reset_camera=False)
        elif (
            self.canvas_grid_ctrl.is_active
            and hasattr(self, "chk_auto_focus_channels")
            and self.chk_auto_focus_channels.isChecked()
        ):
            self.focus_defining_channels()

        self._emit_review_state()

    def _find_projected_tile_index(
        self,
        *,
        cluster_id: Optional[str] = None,
        df_idx: Optional[Any] = None,
        fallback_pos: int = 0,
    ) -> Optional[int]:
        tiles = self.canvas_grid_ctrl.tiles
        if not tiles:
            return None
        for tile in tiles:
            row = tile.get("row") or {}
            if cluster_id is not None and row.get("_studio_cluster_id") == cluster_id:
                return int(tile["tile_index"])
            if df_idx is not None and row.get("_studio_df_idx") == df_idx:
                return int(tile["tile_index"])
        if 0 <= fallback_pos < len(tiles):
            return fallback_pos
        return None

    def _show_quant_profile_dialog(
        self, payload: Optional[Mapping[str, Any]]
    ) -> QuantitativeProfileDialog:
        if self.quant_profile_dialog is not None:
            try:
                self.quant_profile_dialog.close()
            except Exception:
                pass
        dlg = QuantitativeProfileDialog(parent=self)
        if payload is not None:
            dlg.update_profile(
                payload["data"],
                payload["markers"],
                model_vote_cols=payload.get("model_vote_cols", ()),
                prior_row=payload.get("prior_row"),
                title=payload.get("title", ""),
                cofactor=payload.get("cofactor", 5.0),
                cal_thresh_df=payload.get("cal_thresh_df"),
                class_names=payload.get("class_names", ()),
                probs_row=payload.get("probs_row"),
                model_names=payload.get("model_names", ()),
                ensemble_weights=payload.get("ensemble_weights", {}),
            )
        self.quant_profile_dialog = dlg
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()
        return dlg

    def _on_open_quant_profile_dialog(self) -> QuantitativeProfileDialog:
        args = getattr(self.stage4_quant_profile, "_last_args", None)
        return self._show_quant_profile_dialog(args)

    def _selected_queue_rows(self) -> List[int]:
        rows = sorted({idx.row() for idx in self.table_review_queue.selectedIndexes()})
        if not rows:
            cur = self.table_review_queue.currentRow()
            if cur >= 0:
                rows = [cur]
        return rows

    def _selected_clusters(self) -> List[HITLMicroCluster]:
        return [
            self._displayed_clusters[r]
            for r in self._selected_queue_rows()
            if 0 <= r < len(self._displayed_clusters)
        ]

    def _selected_df_indices(self) -> List[int]:
        rows = self._selected_queue_rows()
        if self._is_cluster_queue_mode():
            out: List[int] = []
            for r in rows:
                if 0 <= r < len(self._displayed_clusters):
                    out.extend(self._displayed_clusters[r].member_df_indices)
            return out
        return [
            self._displayed_queue_indices[r]
            for r in rows
            if 0 <= r < len(self._displayed_queue_indices)
        ]

    def _on_canvas_multi_tiles_selected(
        self, indices: List[int], rows: List[Dict[str, Any]]
    ) -> None:
        _ = rows
        if not hasattr(self, "chk_apply_selected_tiles_only"):
            return
        if len(indices) > 1:
            self.chk_apply_selected_tiles_only.blockSignals(True)
            self.chk_apply_selected_tiles_only.setChecked(True)
            self.chk_apply_selected_tiles_only.blockSignals(False)
            self.lbl_adjudication_target.setText(
                f"Target: {len(indices)} selected tiles (Outlier Split)"
            )
        elif len(indices) <= 1 and self.chk_apply_selected_tiles_only.isChecked():
            self.chk_apply_selected_tiles_only.blockSignals(True)
            self.chk_apply_selected_tiles_only.setChecked(False)
            self.chk_apply_selected_tiles_only.blockSignals(False)
            sel = self._selected_queue_rows()
            if sel:
                self._inspect_queue_row(sel[0])
        self._emit_review_state()

    def _on_selected_tiles_only_toggled(self, checked: bool) -> None:
        if checked:
            rows = self.canvas_grid_ctrl.selected_tile_rows()
            if len(rows) > 0:
                self.lbl_adjudication_target.setText(
                    f"Target: {len(rows)} selected tiles (Outlier Split)"
                )
        else:
            sel = self._selected_queue_rows()
            if sel:
                self._inspect_queue_row(sel[0])
        self._emit_review_state()

    def _selected_tile_df_indices(self) -> List[Any]:
        if self.df_working is None or self.df_working.empty:
            return []
        tile_rows = list(self.canvas_grid_ctrl.selected_tile_rows() or [])
        if not tile_rows:
            return []
        out: List[Any] = []
        seen: set[Any] = set()
        has_cid_col = "cell_id" in self.df_working.columns
        for r in tile_rows:
            if not isinstance(r, Mapping):
                continue
            df_idx = r.get("_studio_df_idx")
            if df_idx is not None and df_idx in self.df_working.index:
                if df_idx not in seen:
                    seen.add(df_idx)
                    out.append(df_idx)
                continue
            cid = r.get("cell_id")
            if cid is not None and has_cid_col:
                matches = self.df_working.index[self.df_working["cell_id"] == cid].tolist()
                for m_idx in matches:
                    if m_idx not in seen:
                        seen.add(m_idx)
                        out.append(m_idx)
        return out

    def _is_text_input_focused(self) -> bool:
        fw = QApplication.focusWidget()
        return isinstance(fw, (QLineEdit, QAbstractSpinBox))

    def _bind_review_shortcuts(self) -> None:
        self._shortcuts = []

        def _add_sc(seq: str, fn: Callable[[], Any]) -> None:
            sc = QShortcut(QKeySequence(seq), self)
            sc.setContext(Qt.WidgetWithChildrenShortcut)
            sc.activated.connect(fn)
            self._shortcuts.append(sc)

        _add_sc("Ctrl+[", self.step_canvas_prev)
        _add_sc("Ctrl+]", self.step_canvas_next)
        _add_sc("[", lambda: None if self._is_text_input_focused() else self.step_canvas_prev())
        _add_sc("]", lambda: None if self._is_text_input_focused() else self.step_canvas_next())
        _add_sc("Ctrl+1", self._on_accept_candidate_clicked)
        _add_sc("Ctrl+2", self._on_assign_runner_up_clicked)
        _add_sc("Ctrl+U", self._on_mark_unassigned_clicked)

    @staticmethod
    def _extract_runner_up(row: Union[pd.Series, Mapping[str, Any]]) -> str:
        top2_txt = str(row.get("top2_candidates", "") or "")
        m = _TOP2_PARSE_RE.match(top2_txt.strip())
        if m:
            return m.group(2).strip()
        return str(row.get("candidate_label", "Unassigned"))

    @staticmethod
    def _extract_row_cell_id(row: Mapping[str, Any]) -> Optional[Any]:
        if "cell_id" in row:
            cid_val = row.get("cell_id")
            if (
                cid_val is not None
                and not isinstance(cid_val, (bool, np.bool_))
                and not pd.isna(cid_val)
            ):
                if isinstance(cid_val, (int, np.integer)):
                    return int(cid_val)
                if isinstance(cid_val, (float, np.floating)):
                    return int(round(float(cid_val)))
                return cid_val
        return extract_positive_cell_id(row)

    def _find_next_pending_row(self, start_row: int) -> Optional[int]:
        if self.df_working is None or self.df_working.empty:
            return None
        n_rows = self.table_review_queue.rowCount()
        if n_rows <= 0:
            return None
        if self._is_cluster_queue_mode():
            _, rev_c = self._ensure_working_cache()
            for r_i in range(max(0, start_row), n_rows):
                mc = self._displayed_clusters[r_i]
                mc_pos = self._cluster_pos_by_id.get(mc.cluster_id)
                if mc_pos is None:
                    raw_pos = self.df_working.index.get_indexer(mc.member_df_indices)
                    mc_pos = raw_pos[raw_pos >= 0]
                if mc_pos.size == 0:
                    continue
                if not np.all(rev_c[mc_pos] == 1):
                    return r_i
            return min(max(0, start_row), n_rows - 1)
        for r_i in range(max(0, start_row), n_rows):
            df_idx = self._displayed_queue_indices[r_i]
            if df_idx not in self.df_working.index:
                continue
            rev = str(self.df_working.at[df_idx, "review_status"] or "").strip().lower()
            if rev != "reviewed":
                return r_i
        return min(max(0, start_row), n_rows - 1)

    def _finalize_adjudication_refresh(
        self,
        n_reviewed: int,
        *,
        prev_row: int = 0,
        prev_cluster_id: Optional[str] = None,
        is_outlier_split: bool = False,
    ) -> None:
        status_mode = self.combo_review_status.currentText()
        auto_adv = (
            bool(self.chk_auto_advance_review.isChecked())
            if hasattr(self, "chk_auto_advance_review")
            else True
        )
        self._refresh_adjudicate_label_combo()
        self._refresh_review_queue()

        n_shown = self.table_review_queue.rowCount()
        target_row: Optional[int] = None
        if n_shown > 0:
            if is_outlier_split:
                if prev_cluster_id and self._is_cluster_queue_mode():
                    for r_i, mc in enumerate(self._displayed_clusters):
                        if mc.cluster_id == prev_cluster_id:
                            target_row = r_i
                            break
                if target_row is None:
                    target_row = max(0, min(prev_row, n_shown - 1))
            elif auto_adv:
                if status_mode == "Pending LOW":
                    target_row = max(0, min(prev_row, n_shown - 1))
                else:
                    target_row = self._find_next_pending_row(prev_row + 1)

            if target_row is not None and target_row != self.table_review_queue.currentRow():
                self.table_review_queue.blockSignals(True)
                self.table_review_queue.selectRow(target_row)
                self.table_review_queue.setCurrentCell(target_row, 0)
                self.table_review_queue.blockSignals(False)
                self._inspect_queue_row(target_row)
            elif (
                self.canvas_grid_ctrl.is_active
                and self._active_canvas_source == "stage4"
                and (is_outlier_split or status_mode != "Pending LOW")
            ):
                self._project_stage4_canvas(reset_camera=False)

        self._sync_stepper_buttons()
        self._update_header_status(f"Reviewed {n_reviewed} cell(s)")
        self._emit_review_state()

    def record_expert_adjudication(
        self,
        cell_ids: Sequence[Any],
        label: str,
        *,
        notes: str = "",
        refresh: bool = True,
    ) -> int:
        """Apply expert adjudication *label* to all rows matching *cell_ids*."""
        df = self.df_working
        if df is None or df.empty or not cell_ids:
            return 0
        clean_lbl = str(label).strip()
        if not clean_lbl:
            return 0

        conf_c, rev_c = self._ensure_working_cache()
        if "cell_id" in df.columns:
            if self._cid_to_pos is None:
                cids_arr = df["cell_id"].to_numpy()
                cid_map: Dict[Any, int] = {}
                for pos_i, raw_v in enumerate(cids_arr):
                    v_py = raw_v.item() if hasattr(raw_v, "item") else raw_v
                    cid_map[v_py] = pos_i
                self._cid_to_pos = cid_map
            matched_pos_list: List[int] = []
            seen_pos: set[int] = set()
            for cid in cell_ids:
                c_py = cid.item() if hasattr(cid, "item") else cid
                pos_hit = self._cid_to_pos.get(c_py)
                if pos_hit is None and isinstance(c_py, (float, np.floating)) and np.isfinite(c_py):
                    pos_hit = self._cid_to_pos.get(int(round(float(c_py))))
                if pos_hit is not None and pos_hit not in seen_pos:
                    seen_pos.add(pos_hit)
                    matched_pos_list.append(pos_hit)
            if matched_pos_list:
                pos_idx = np.asarray(matched_pos_list, dtype=np.intp)
            else:
                idx_pos = df.index.get_indexer(list(dict.fromkeys(cell_ids)))
                pos_idx = idx_pos[idx_pos >= 0]
        else:
            idx_pos = df.index.get_indexer(list(dict.fromkeys(cell_ids)))
            pos_idx = idx_pos[idx_pos >= 0]

        n_matched = int(pos_idx.size)
        if n_matched == 0:
            return 0

        is_unassigned = clean_lbl == "Unassigned"
        new_conf_lbl = "VERIFIED_UNASSIGNED" if is_unassigned else "HUMAN_VERIFIED"
        new_ens_lbl = "Unassigned" if is_unassigned else clean_lbl

        col_updates: List[Tuple[str, Any]] = [
            ("review_status", "reviewed"),
            ("human_label", clean_lbl),
            ("final_phenotype", clean_lbl),
            ("reviewed_round", int(self.review_round)),
            ("ensemble_label", new_ens_lbl),
            ("confidence_level", new_conf_lbl),
        ]
        if notes:
            col_updates.append(("review_notes", notes))

        for col_name, val in col_updates:
            if col_name not in df.columns:
                df[col_name] = "" if isinstance(val, str) else 0
            col_loc = df.columns.get_loc(col_name)
            if df[col_name].dtype.name == "category" and val not in df[col_name].cat.categories:
                df[col_name] = df[col_name].cat.add_categories([val])
            df.iloc[pos_idx, col_loc] = val

        rev_c[pos_idx] = 1
        conf_c[pos_idx] = 4 if is_unassigned else 3
        self._adjudication_version += 1
        self._graduation_cache = None

        if self.adata is not None and len(self.adata) == len(df):
            for col_name, val in col_updates:
                if col_name in self.adata.obs.columns:
                    obs_col = self.adata.obs[col_name]
                    if obs_col.dtype.name == "category" and val not in obs_col.cat.categories:
                        self.adata.obs[col_name] = obs_col.cat.add_categories([val])
                    col_loc_obs = self.adata.obs.columns.get_loc(col_name)
                    self.adata.obs.iloc[pos_idx, col_loc_obs] = val

        if refresh:
            self._finalize_adjudication_refresh(n_matched)
        return n_matched

    def _adjudicate_tile_df_indices(
        self,
        tile_df_indices: Sequence[Any],
        mode: str,
        *,
        custom_label: str = "",
    ) -> int:
        if self.df_working is None or self.df_working.empty or not tile_df_indices:
            return 0
        notes = self.edit_review_notes.text().strip()
        has_cid_col = "cell_id" in self.df_working.columns
        total = 0
        if mode == "unassigned":
            cids = [self.df_working.at[i, "cell_id"] if has_cid_col else i for i in tile_df_indices]
            total = self.record_expert_adjudication(
                cids, "Unassigned", notes=notes, refresh=False
            )
        elif mode == "custom":
            chosen = str(custom_label or self.combo_adjudicate_label.currentText()).strip()
            if not chosen:
                return 0
            cids = [self.df_working.at[i, "cell_id"] if has_cid_col else i for i in tile_df_indices]
            total = self.record_expert_adjudication(cids, chosen, notes=notes, refresh=False)
        elif mode == "accept":
            by_label: Dict[str, List[Any]] = {}
            for i in tile_df_indices:
                lbl = str(self.df_working.at[i, "candidate_label"])
                cid = self.df_working.at[i, "cell_id"] if has_cid_col else i
                by_label.setdefault(lbl, []).append(cid)
            for lbl, cids in by_label.items():
                total += self.record_expert_adjudication(cids, lbl, notes=notes, refresh=False)
        elif mode == "runner_up":
            by_label = {}
            for i in tile_df_indices:
                lbl = self._extract_runner_up(self.df_working.loc[i])
                cid = self.df_working.at[i, "cell_id"] if has_cid_col else i
                by_label.setdefault(lbl, []).append(cid)
            for lbl, cids in by_label.items():
                total += self.record_expert_adjudication(cids, lbl, notes=notes, refresh=False)
        return total

    def _cluster_target_cids_excluding_painted(
        self, mc: HITLMicroCluster
    ) -> Tuple[List[Any], List[Any]]:
        """Return ``(cell_ids, df_indices)`` for *mc*, preserving painted outlier cells."""
        painted = self._painted_df_indices_in_grid
        if not painted or self.df_working is None or self.df_working.empty:
            valid_idx = [
                i
                for i in mc.member_df_indices
                if self.df_working is not None and i in self.df_working.index
            ]
            return list(mc.member_cell_ids), valid_idx
        has_cid_col = "cell_id" in self.df_working.columns
        rem_idx = [
            i
            for i in mc.member_df_indices
            if i in self.df_working.index and i not in painted
        ]
        cids = [self.df_working.at[i, "cell_id"] if has_cid_col else i for i in rem_idx]
        return cids, rem_idx

    def _adjudicate_selected(
        self,
        mode: str,
        *,
        custom_label: str = "",
        ignore_selected_tiles: bool = False,
    ) -> int:
        if self.df_working is None or self.df_working.empty:
            return 0
        notes = self.edit_review_notes.text().strip()
        prev_row = self.table_review_queue.currentRow()
        prev_cluster_id = self._last_inspected_cluster_id
        total = 0

        use_selected_tiles = (
            not ignore_selected_tiles
            and hasattr(self, "chk_apply_selected_tiles_only")
            and self.chk_apply_selected_tiles_only.isChecked()
        )
        if use_selected_tiles:
            tile_df_indices = self._selected_tile_df_indices()
            if not tile_df_indices:
                return 0
            total = self._adjudicate_tile_df_indices(
                tile_df_indices, mode, custom_label=custom_label
            )
            if total > 0:
                self.canvas_grid_ctrl.clear_multi_selection()
                self.chk_apply_selected_tiles_only.blockSignals(True)
                self.chk_apply_selected_tiles_only.setChecked(False)
                self.chk_apply_selected_tiles_only.blockSignals(False)
                self._finalize_adjudication_refresh(
                    total,
                    prev_row=prev_row,
                    prev_cluster_id=prev_cluster_id,
                    is_outlier_split=True,
                )
            return total

        is_cluster_mode = self._is_cluster_queue_mode()
        had_painted = bool(self._painted_df_indices_in_grid)
        if mode == "unassigned":
            chosen = "Unassigned"
            if is_cluster_mode:
                cids = [
                    cid
                    for mc in self._selected_clusters()
                    for cid in self._cluster_target_cids_excluding_painted(mc)[0]
                ]
            else:
                idxs = self._selected_df_indices()
                cids = [
                    self.df_working.at[i, "cell_id"] if "cell_id" in self.df_working.columns else i
                    for i in idxs
                ]
            if cids:
                total = self.record_expert_adjudication(cids, chosen, notes=notes, refresh=False)
        elif mode == "custom":
            chosen = str(custom_label or self.combo_adjudicate_label.currentText()).strip()
            if not chosen:
                return 0
            if is_cluster_mode:
                cids = [
                    cid
                    for mc in self._selected_clusters()
                    for cid in self._cluster_target_cids_excluding_painted(mc)[0]
                ]
            else:
                idxs = self._selected_df_indices()
                cids = [
                    self.df_working.at[i, "cell_id"] if "cell_id" in self.df_working.columns else i
                    for i in idxs
                ]
            if cids:
                total = self.record_expert_adjudication(cids, chosen, notes=notes, refresh=False)
        elif mode == "accept":
            if is_cluster_mode:
                for mc in self._selected_clusters():
                    cids, _ = self._cluster_target_cids_excluding_painted(mc)
                    if cids:
                        total += self.record_expert_adjudication(
                            cids, mc.candidate_label, notes=notes, refresh=False
                        )
            else:
                has_cid_col = "cell_id" in self.df_working.columns
                by_label: Dict[str, List[Any]] = {}
                for i in self._selected_df_indices():
                    lbl = str(self.df_working.at[i, "candidate_label"])
                    cid = self.df_working.at[i, "cell_id"] if has_cid_col else i
                    by_label.setdefault(lbl, []).append(cid)
                for lbl, cids in by_label.items():
                    total += self.record_expert_adjudication(cids, lbl, notes=notes, refresh=False)
        elif mode == "runner_up":
            if is_cluster_mode:
                for mc in self._selected_clusters():
                    cids, rem_idx = self._cluster_target_cids_excluding_painted(mc)
                    if not cids:
                        continue
                    if mc.runner_up_label and mc.runner_up_label != "Mixed Runner-Up":
                        total += self.record_expert_adjudication(
                            cids, mc.runner_up_label, notes=notes, refresh=False
                        )
                    else:
                        by_label = {}
                        for i in rem_idx:
                            lbl = self._extract_runner_up(self.df_working.loc[i])
                            cid = (
                                self.df_working.at[i, "cell_id"]
                                if "cell_id" in self.df_working.columns
                                else i
                            )
                            by_label.setdefault(lbl, []).append(cid)
                        for lbl, g_cids in by_label.items():
                            total += self.record_expert_adjudication(
                                g_cids, lbl, notes=notes, refresh=False
                            )
            else:
                has_cid_col = "cell_id" in self.df_working.columns
                by_label = {}
                for i in self._selected_df_indices():
                    lbl = self._extract_runner_up(self.df_working.loc[i])
                    cid = self.df_working.at[i, "cell_id"] if has_cid_col else i
                    by_label.setdefault(lbl, []).append(cid)
                for lbl, cids in by_label.items():
                    total += self.record_expert_adjudication(cids, lbl, notes=notes, refresh=False)

        if total > 0 or had_painted:
            self._painted_df_indices_in_grid.clear()
            self._painted_cluster_id = None
            self._finalize_adjudication_refresh(
                total,
                prev_row=prev_row,
                prev_cluster_id=prev_cluster_id,
                is_outlier_split=False,
            )
        return total

    def _on_accept_candidate_clicked(self) -> None:
        self._adjudicate_selected("accept")

    def _on_assign_runner_up_clicked(self) -> None:
        self._adjudicate_selected("runner_up")

    def _on_mark_unassigned_clicked(self) -> None:
        self._adjudicate_selected("unassigned")

    def _on_apply_review_label_clicked(self) -> None:
        self._adjudicate_selected("custom", custom_label=self.combo_adjudicate_label.currentText())

    def _update_graduation_telemetry(self) -> None:
        df = self.df_working
        if df is None or df.empty:
            self.lbl_graduation_telemetry.setText(
                "Verified: 0 biological, 0 Unassigned | Graduated pairs: 0 | Dim-class support: 0"
            )
            self._verified_total_count = 0
            self._sync_retrain_drawer_toggle_text()
            return

        _, rev_c = self._ensure_working_cache()
        cfg = self._build_config(use_stage3_margin=True)
        rev_pos = np.flatnonzero(rev_c == 1)
        if rev_pos.size == 0:
            self.lbl_graduation_telemetry.setText(
                "Verified: 0 biological, 0 Unassigned "
                f"(min class={cfg.min_unassigned_class_samples}) | "
                "Tracked boundary pairs: 0 (graduated=0) | "
                "Dim-class support: 0"
            )
            self._verified_total_count = 0
            self._sync_retrain_drawer_toggle_text()
            return

        grad_key = (
            int(self._adjudication_version),
            round(float(cfg.arcsinh_cofactor), 4),
            round(float(cfg.conflict_violation_threshold), 4),
            id(self.stage1_res),
        )
        if self._graduation_cache is not None and self._graduation_cache[0] == grad_key:
            sup = self._graduation_cache[1]
        else:
            rev_sub = df.iloc[rev_pos]
            full_eb = self.stage1_res.df_eb if self.stage1_res is not None else df
            if full_eb is df or len(full_eb) == len(df):
                eb_sub = full_eb.iloc[rev_pos]
            elif "cell_id" in full_eb.columns and "cell_id" in rev_sub.columns:
                if self._eb_cid_to_pos is None or self._eb_cid_to_pos[0] != id(full_eb):
                    eb_map: Dict[Any, int] = {}
                    for p_i, raw_v in enumerate(full_eb["cell_id"].to_numpy()):
                        v_py = raw_v.item() if hasattr(raw_v, "item") else raw_v
                        eb_map[v_py] = p_i
                    self._eb_cid_to_pos = (id(full_eb), eb_map)
                eb_lookup = self._eb_cid_to_pos[1]
                eb_pos = [
                    eb_lookup[v.item() if hasattr(v, "item") else v]
                    for v in rev_sub["cell_id"].to_numpy()
                    if (v.item() if hasattr(v, "item") else v) in eb_lookup
                ]
                eb_sub = full_eb.iloc[eb_pos] if eb_pos else full_eb.iloc[:0]
            else:
                eb_sub = full_eb
            cal_df = self.stage1_res.cal_thresh_df if self.stage1_res is not None else None
            prior = self.stage1_res.prior if self.stage1_res is not None else self.prior_df
            sup = compute_al_graduation_support(
                rev_sub,
                eb_sub,
                cal_df,
                prior,
                cofactor=cfg.arcsinh_cofactor,
                conflict_thresh=cfg.conflict_violation_threshold,
            )
            self._graduation_cache = (grad_key, sup)

        n_bio = len(sup["verified_human_map"])
        n_un = len(sup["verified_unassigned_ids"])
        grad_pairs = sum(1 for v in sup["pair_counts"].values() if v >= cfg.al_pair_decay_n0)
        dim_cnt = sum(sup["dim_class_counts"].values())
        self.lbl_graduation_telemetry.setText(
            f"Verified: {n_bio:,} biological, {n_un:,} Unassigned "
            f"(min class={cfg.min_unassigned_class_samples}) | "
            f"Tracked boundary pairs: {len(sup['pair_counts'])} (graduated={grad_pairs}) | "
            f"Dim-class support: {dim_cnt:,}"
        )
        self._verified_total_count = int(n_bio + n_un)
        self._sync_retrain_drawer_toggle_text()

    def _on_run_al_retrain_clicked(self) -> None:
        if self.stage2_res is None or self.df_working is None or self.df_working.empty:
            self._update_header_status(
                "Run Steps 1-3 before active-learning retrain", is_error=True
            )
            return

        self.btn_retrain_drawer_toggle.setChecked(True)
        self.retrain_drawer_container.setVisible(True)
        self.progress_stage4.setVisible(True)
        self.lbl_stage4_progress.setVisible(True)

        cfg = self._build_config(use_stage3_margin=True)
        dry_run = bool(self.chk_al_dry_run.isChecked())
        _, rev_c = self._ensure_working_cache()
        reviewed_df = self.df_working.iloc[np.flatnonzero(rev_c == 1)].copy()

        if self.stage1_res is not None:
            full_eb_df = self.stage1_res.df_eb.copy()
            base_corpus_df = full_eb_df[full_eb_df["is_high_confidence"].fillna(False)].copy()
            cal_thresh_df = self.stage1_res.cal_thresh_df
            prior = self.stage1_res.prior
            scores_df = self.stage1_res.scores_df
            adata_ref = self.stage1_res.adata if not dry_run else None
        else:
            full_eb_df = self.df_working.copy()
            base_corpus_df = full_eb_df[full_eb_df["confidence_level"].astype(str) == "HIGH"].copy()
            base_corpus_df["hc_label"] = base_corpus_df["ensemble_label"]
            cal_thresh_df = None
            prior = self.prior_df
            scores_df = None
            adata_ref = self.adata if not dry_run else None

        base_corpus_df["label_source"] = "stage1_seed"
        base_corpus_df["sample_weight"] = 1.0

        s2_template = self.stage2_res
        conv_copy = self.convergence_df.copy()
        next_round = int(self.review_round + 1)

        self.progress_stage4.setValue(0)
        self.lbl_stage4_progress.setText(f"Starting round {next_round}")
        self._set_busy(
            True,
            f"Retraining round {next_round} (dry_run={dry_run})...",
        )

        def _compute() -> ActiveLearningRoundResult:
            return run_active_learning_round(
                base_corpus_df,
                reviewed_df,
                full_eb_df,
                cal_thresh_df,
                prior,
                s2_template,
                config=cfg,
                model_names=list(s2_template.models.keys()),
                dry_run=dry_run,
                adata=adata_ref,
                round_num=next_round,
                convergence_df=conv_copy,
                scores_df=scores_df,
                compute_evaluations=True,
                progress_callback=lambda m, p, f: self.stage4Progress.emit(
                    str(m), str(p), float(f)
                ),
            )

        def _on_done(al_res: ActiveLearningRoundResult) -> None:
            self.progress_stage4.setValue(100)
            self.lbl_stage4_progress.setText(f"Round {al_res.round_num} complete")
            self._set_busy(False)
            self._on_al_retrain_done(al_res)

        def _on_error(exc: Exception) -> None:
            self.lbl_stage4_progress.setText("Retrain failed")
            self._set_busy(False)
            self._update_header_status(f"Active learning failed: {exc}", is_error=True)
            iris_log("IRIS-Phenotyper", "HITL Ensemble", f"Stage 4 error: {exc}", level="ERROR")

        self._run_background_or_sync(
            _compute,
            _on_done,
            _on_error,
            error_title="Active Learning Error",
            error_prefix="Stage 4 active learning failed:",
        )

    def _on_al_retrain_done(self, al_res: ActiveLearningRoundResult) -> None:
        self.last_al_res = al_res
        rs = al_res.round_summary
        if al_res.dry_run:
            self._update_header_status(
                f"Dry-Run Round {al_res.round_num}: corpus={rs['corpus_size']:,}, "
                f"HIGH={rs['n_high_confidence']:,}, Pending LOW={rs['n_pending_review']:,}"
            )
            self._emit_review_state()
            iris_log(
                "IRIS-Phenotyper",
                "HITL Ensemble",
                f"Dry-run AL round {al_res.round_num}: HIGH={rs['n_high_confidence']:,}, "
                f"LOW={rs['n_pending_review']:,}.",
            )
            return

        self.review_round = int(al_res.round_num)
        self._invalidate_stage4_caches()
        self.convergence_df = al_res.convergence_df.copy()
        self._on_stage2_done(al_res.stage2_res)
        self._on_stage3_done(al_res.stage3_res)
        self._sync_stepper_buttons()
        self._update_header_status(
            f"Retrained Round {self.review_round}: HIGH={rs['n_high_confidence']:,}, "
            f"LOW={rs['n_pending_review']:,}"
        )
        self._emit_review_state()

    # Tab 5 Convergence & Exports

    def _compute_convergence_plot_payload(
        self,
    ) -> Tuple[Optional[Callable[..., None]], Optional[pd.DataFrame], List[str]]:
        conv = self.convergence_df.copy()
        if conv.empty:
            return None, None, []
        conv = conv.sort_values("round").reset_index(drop=True)
        series_cols = [
            ("n_high_confidence", "HIGH", CONFIDENCE_HIGH_COLOR),
            ("n_pending_review", "Pending LOW", COLOR_DANGER),
            ("n_human_verified", "HUMAN_VERIFIED", COLOR_INFO),
            ("n_verified_unassigned", "VERIFIED_UNASSIGNED", COLOR_MUTED),
        ]

        def _plot(fig: Figure, is_dark: bool, _cmap_name: str = "Auto") -> None:
            fg = COLOR_TEXT_HEADER if is_dark else "#111111"
            bg = COLOR_WELL_BG if is_dark else "#FFFFFF"
            fig.patch.set_facecolor(bg)
            ax = fig.add_subplot(111)
            ax.set_facecolor(bg)
            for col, lbl, color in series_cols:
                if col in conv.columns:
                    ax.plot(
                        conv["round"],
                        conv[col],
                        marker="o",
                        linewidth=2.2,
                        color=color,
                        label=lbl,
                    )
            ax.set_xticks(conv["round"].tolist())
            ax.set_xlabel("Active-Learning Round", color=fg)
            ax.set_ylabel("Cell Count", color=fg)
            ax.set_title(
                "HITL Active-Learning Convergence Across Rounds", color=fg, fontweight="bold"
            )
            ax.legend(frameon=False, labelcolor=fg)
            ax.tick_params(colors=fg)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)

        return _plot, conv, [lbl for _, lbl, _ in series_cols]

    def _render_tab5_convergence(self) -> None:
        plot_fn, conv_df, _ = self._compute_convergence_plot_payload()
        _populate_table_from_df(self.table_conv_history, conv_df)
        if plot_fn is None:
            _draw_empty_fig(
                self.fig_conv,
                self.canvas_conv,
                "Run Stage 3 and Active-Learning Retrain rounds to view convergence.",
            )
            return
        self.fig_conv.clear()
        plot_fn(self.fig_conv, True)
        self.fig_conv.tight_layout()
        self.canvas_conv.draw_idle()

    # File Dialogs & Exports

    def _on_browse_cohort_clicked(self) -> None:
        filepaths, _ = QFileDialog.getOpenFileNames(
            self,
            "Load Single-Cell Cohort",
            "",
            "Cohort Files (*.h5ad *.csv *.tsv *.xlsx *.xls *.parquet);;All Files (*)",
        )
        paths = [str(p) for p in (filepaths or []) if str(p).strip()]
        if not paths:
            return
        try:
            if len(paths) == 1:
                self.load_cohort_file(paths[0])
            else:
                self.load_cohort_files(paths)
        except Exception as exc:
            QMessageBox.critical(self, "Load Cohort Failed", f"Could not load cohort: {exc}")

    def export_review_log(self, path: Union[str, Path]) -> Path:
        """Export current Stage 4 human adjudications to *path*."""
        src_df = (
            self.df_working
            if self.df_working is not None and not self.df_working.empty
            else (self.stage3_res.df_pred if self.stage3_res is not None else None)
        )
        if src_df is None or src_df.empty:
            raise ValueError("No Stage 3/4 review table is available to export.")
        saved = export_adjudication_log(src_df, path)
        self._update_header_status(f"Exported review log to {saved.name}")
        iris_log("IRIS-Phenotyper", "HITL Ensemble", f"Exported review log to {saved}.")
        return saved

    def import_review_log(self, path: Union[str, Path]) -> pd.DataFrame:
        """Load an adjudication ledger CSV from *path* and apply it to ``df_working``."""
        if self.df_working is None or self.df_working.empty:
            base_df = (
                self.stage3_res.df_pred
                if self.stage3_res is not None and self.stage3_res.df_pred is not None
                else self.raw_df
            )
            if base_df is None or base_df.empty:
                raise ValueError("Load a cohort or run Stage 3 inference before importing a review log.")
            self.df_working = initialize_review_table(
                base_df,
                base_df if "review_status" in base_df.columns else None,
                auto_assign_pan_negative=bool(self.chk_auto_pan_neg.isChecked()),
                config=self._build_config(),
            )
        log_df = load_adjudication_log(path)
        self.df_working = apply_adjudication_log(self.df_working, log_df)
        if self.adata is not None and len(self.adata) == len(self.df_working):
            for col_name in (
                "review_status",
                "human_label",
                "final_phenotype",
                "reviewed_round",
                "ensemble_label",
                "confidence_level",
                "review_notes",
            ):
                if col_name in self.df_working.columns:
                    self.adata.obs[col_name] = self.df_working[col_name].to_numpy()
        self._invalidate_stage4_caches()
        self._adjudication_version += 1
        self._refresh_adjudicate_label_combo()
        self._refresh_review_filters_and_queue()
        self._refresh_review_queue()
        self._sync_stepper_buttons()
        n_rev = int(
            (
                self.df_working["review_status"]
                .fillna("")
                .astype(str)
                .str.strip()
                .str.lower()
                == "reviewed"
            ).sum()
        )
        self._update_header_status(f"Imported review log ({n_rev:,} reviewed cells)")
        self._emit_review_state()
        iris_log(
            "IRIS-Phenotyper",
            "HITL Ensemble",
            f"Imported review log from {path} ({len(log_df):,} events; {n_rev:,} reviewed cells).",
        )
        return self.df_working

    def _on_export_review_log_clicked(self) -> None:
        src_df = (
            self.df_working
            if self.df_working is not None and not self.df_working.empty
            else (self.stage3_res.df_pred if self.stage3_res is not None else None)
        )
        if src_df is None or src_df.empty:
            QMessageBox.information(
                self, "No Review Table", "Run Stage 3 inference or load an annotated cohort first."
            )
            return
        filepath, _ = QFileDialog.getSaveFileName(
            self,
            "Export HITL Review Log",
            "adjudication_log.csv",
            "CSV File (*.csv)",
        )
        if not filepath:
            return
        try:
            self.export_review_log(filepath)
        except Exception as exc:
            QMessageBox.critical(self, "Export Review Log Failed", f"Could not export log: {exc}")

    def _on_import_review_log_clicked(self) -> None:
        if (
            (self.df_working is None or self.df_working.empty)
            and (self.stage3_res is None or self.stage3_res.df_pred is None)
            and (self.raw_df is None or self.raw_df.empty)
        ):
            QMessageBox.information(
                self, "No Cohort", "Load a cohort or run Stage 3 inference first."
            )
            return
        filepath, _ = QFileDialog.getOpenFileName(
            self,
            "Import HITL Review Log",
            "",
            "CSV File (*.csv);;All Files (*)",
        )
        if not filepath:
            return
        try:
            self.import_review_log(filepath)
        except Exception as exc:
            QMessageBox.critical(self, "Import Review Log Failed", f"Could not import log: {exc}")

    def _on_save_cohort_clicked(self) -> None:
        if self.adata is None:
            if self.raw_df is None or self.raw_df.empty:
                QMessageBox.information(self, "No Cohort", "Load or sync a cell cohort first.")
                return
            df_src = self.df_working if self.df_working is not None else self.raw_df
            pheno = self._active_phenotyping_markers()
            df_clean, _ = prepare_cohort_dataframe(
                df_src, markers=pheno, include_morphology=self.chk_stage1_morph.isChecked()
            )
            self.adata = build_initial_cohort_adata(
                df_clean,
                phenotyping_markers=pheno,
                functional_markers=self._active_functional_markers(),
                prior=self.prior_df,
            )

        filepath, _ = QFileDialog.getSaveFileName(
            self,
            "Save Cohort AnnData",
            "hitl_cohort.h5ad",
            "AnnData HDF5 (*.h5ad)",
        )
        if not filepath:
            return
        try:
            saved = save_cohort_adata(self.adata, filepath)
            iris_log("IRIS-Phenotyper", "HITL Ensemble", f"Saved cohort AnnData to {saved}.")
        except Exception as exc:
            QMessageBox.critical(self, "Save Cohort Failed", f"Could not save cohort: {exc}")

    def _on_save_bundle_clicked(self) -> None:
        if self.stage2_res is None:
            QMessageBox.information(self, "No Models", "Train or load Stage 2 models first.")
            return
        dirpath = QFileDialog.getExistingDirectory(self, "Select Model Bundle Output Directory")
        if not dirpath:
            return
        try:
            saved = save_model_bundle(self.stage2_res, dirpath)
            self._update_header_status(f"Saved model bundle to {saved.name}")
            iris_log("IRIS-Phenotyper", "HITL Ensemble", f"Saved model bundle to {saved}.")
        except Exception as exc:
            QMessageBox.critical(self, "Save Bundle Failed", f"Could not save bundle: {exc}")

    def _on_load_bundle_clicked(self) -> None:
        dirpath = QFileDialog.getExistingDirectory(self, "Select Saved Model Bundle Directory")
        if not dirpath:
            return
        try:
            self.load_models_from_dir(dirpath)
        except Exception as exc:
            QMessageBox.critical(self, "Load Bundle Failed", f"Could not load bundle: {exc}")

    def _on_export_csv_clicked(self) -> None:
        pred_df = (
            self.df_working
            if self.df_working is not None and not self.df_working.empty
            else (self.stage3_res.df_pred if self.stage3_res is not None else None)
        )
        if pred_df is None or pred_df.empty:
            QMessageBox.information(self, "No Predictions", "Run Stage 3 inference first.")
            return
        filepath, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Export HITL Predictions",
            "hitl_ensemble_predictions.csv",
            "CSV Files (*.csv);;Excel Workbook (*.xlsx)",
        )
        if not filepath:
            return
        if not Path(filepath).suffix:
            ext = ".xlsx" if "xlsx" in str(selected_filter or "").lower() else ".csv"
            filepath = f"{filepath}{ext}"
        try:
            export_condensed_hitl_table(
                pred_df,
                filepath,
                raw_source_df=self._raw_cohort_df,
            )
            self._update_header_status(f"Exported predictions to {Path(filepath).name}")
            iris_log(
                "IRIS-Phenotyper",
                "HITL Ensemble",
                f"Exported condensed HITL predictions to {filepath}.",
            )
        except Exception as exc:
            QMessageBox.critical(self, "Export Failed", f"Could not export predictions: {exc}")

    def _on_open_diagnostics_clicked(self) -> None:
        if self.host_panel is not None and hasattr(self.host_panel, "open_phenotyping_diagnostics"):
            self.host_panel.open_phenotyping_diagnostics()
            return
        df_src = self.df_working if self.df_working is not None else self.raw_df
        if self.diag_dialog is None:
            self.diag_dialog = PhenotyperDiagnosticDialog(df=df_src, ctx=self.ctx, parent=self)
        else:
            self.diag_dialog.refresh_data(df_src)
        self.diag_dialog.show()
        self.diag_dialog.raise_()
        self.diag_dialog.activateWindow()

    # Figure Studio handoff

    def open_publication_studio(self) -> Optional[PublicationPlotStudioDialog]:
        """Open IRIS Figure Studio for the active tab's primary diagnostic figure."""
        tab_idx = self.tabs.currentIndex()
        plot_fn_raw: Optional[Callable[..., None]] = None
        summary_df: Optional[pd.DataFrame] = None
        stats_df: Optional[pd.DataFrame] = None
        categories: Optional[List[str]] = None
        title = "HITL Ensemble Studio - Figure Studio"
        cfg = PlotStyleConfig(theme="IRIS Dark")

        if tab_idx == 0:
            v = self.combo_stage1_view.currentText()
            plot_fn_raw, summary_df, categories = self._compute_stage1_plot_payload(v)
            title = f"Stage 1: {v} - Figure Studio"
        elif tab_idx == 1:
            p_kind = self.combo_stage2_plot.currentText()
            m_sel = str(
                self.combo_stage2_model.currentData() or self.combo_stage2_model.currentText()
            )
            plot_fn_raw, summary_df, categories = self._compute_stage2_plot_payload(p_kind, m_sel)
            if self.stage2_res is not None:
                stats_df = self.stage2_res.metrics_df.copy()
            title = f"Stage 2: {p_kind} - Figure Studio"
        elif tab_idx == 2:
            v = self.combo_stage3_view.currentText()
            plot_fn_raw, summary_df, categories = self._compute_stage3_plot_payload(v)
            if self.stage3_res is not None:
                tcat = getattr(self.stage3_res, "triage_category_summary", None)
                stats_df = (
                    tcat.copy()
                    if tcat is not None and not tcat.empty
                    else self.stage3_res.triage_summary.copy()
                )
            title = f"Stage 3: {v} - Figure Studio"
        elif tab_idx == 3:
            args = getattr(self.stage4_quant_profile, "_last_args", None)
            if args is not None:
                def _plot_quant(fig: Figure, is_dark: bool, _cmap_name: str = "Auto") -> None:
                    draw_quantitative_profile_figure(
                        fig,
                        args["data"],
                        args["markers"],
                        model_vote_cols=args["model_vote_cols"],
                        prior_row=args["prior_row"],
                        title=args["title"],
                        cofactor=args["cofactor"],
                        cal_thresh_df=args["cal_thresh_df"],
                        class_names=args["class_names"],
                        probs_row=args["probs_row"],
                        model_names=args["model_names"],
                        ensemble_weights=args["ensemble_weights"],
                        is_dark=is_dark,
                    )

                plot_fn_raw = _plot_quant
                raw_data = args["data"]
                summary_df = (
                    raw_data.copy()
                    if isinstance(raw_data, pd.DataFrame)
                    else pd.DataFrame([dict(raw_data)])
                )
                categories = list(args.get("class_names", []))
                title = f"{args.get('title') or 'Quantitative Profile'} - Figure Studio"
        else:
            plot_fn_raw, summary_df, categories = self._compute_convergence_plot_payload()
            stats_df = summary_df
            title = "HITL Active-Learning Convergence - Figure Studio"

        if plot_fn_raw is None:
            self._update_header_status(
                "Run the active stage first to open its plot in Figure Studio",
                is_error=True,
            )
            iris_log(
                "IRIS-Phenotyper",
                "HITL Ensemble",
                "Skipped Figure Studio launch: no active stage plot available.",
                level="WARN",
            )
            return None

        def _studio_plot_fn(fig: Figure, style_cfg: PlotStyleConfig) -> None:
            preset = THEME_PRESETS.get(style_cfg.theme, THEME_PRESETS["IRIS Dark"])
            is_dark = bool(preset.get("is_dark", True))
            cmap_choice = str(getattr(style_cfg, "cmap_name", "Auto") or "Auto")
            try:
                plot_fn_raw(fig, is_dark, cmap_choice)
            except TypeError:
                plot_fn_raw(fig, is_dark)

        if self.studio_dialog is not None:
            self.studio_dialog.close()

        self.studio_dialog = PublicationPlotStudioDialog(
            plot_fn=_studio_plot_fn,
            summary_df=summary_df,
            stats_df=stats_df,
            categories=categories,
            config=cfg,
            title=title,
            parent=self,
        )
        self.studio_dialog.show()
        self.studio_dialog.raise_()
        self.studio_dialog.activateWindow()
        iris_log("IRIS-Phenotyper", "HITL Ensemble", f"Opened Figure Studio: {title}.")
        return self.studio_dialog

    open_figure_studio = open_publication_studio

    def export_ui_state(self) -> Dict[str, Any]:
        """Export active HITL Ensemble Studio stage tab, hyperparameters, and review filters."""
        return {
            "active_stage_tab": int(self.tabs.currentIndex()),
            "target_col": self.txt_target_col.text(),
            "cofactor": float(self.spin_cofactor.value()),
            "top_pct": int(self.spin_top_pct.value()),
            "min_margin": float(self.spin_min_margin.value()),
            "min_seeds": int(self.spin_min_seeds.value()),
            "spillover_q": float(self.spin_spillover_q.value()),
            "eb_align": bool(self.chk_eb_align.isChecked()),
            "include_morph": bool(self.chk_stage1_morph.isChecked()),
            "selected_models": self._selected_model_names(),
            "stage2_mode": self.combo_stage2_mode.currentText(),
            "optuna_trials": int(self.spin_optuna_trials.value()),
            "random_iter": int(self.spin_random_iter.value()),
            "imbalance": str(
                self.combo_imbalance.currentData() or self.combo_imbalance.currentText()
            ),
            "outer_cv": bool(self.chk_outer_cv.isChecked()),
            "cv_group_col": self.combo_cv_group_col.currentText(),
            "user_selected_cv_group": bool(self._user_selected_cv_group),
            "input_transformed": bool(self.chk_input_transformed.isChecked()),
            "user_toggled_input_transformed": bool(self._user_toggled_input_transformed),
            "auto_pan_neg": bool(self.chk_auto_pan_neg.isChecked()),
            "agree_thresh": float(self.spin_agree_thresh.value()),
            "max_jsd": float(self.spin_max_jsd.value()),
            "min_prob": float(self.spin_min_prob.value()),
            "top2_margin": float(self.spin_top2_margin.value()),
            "pan_neg_ratio": float(self.spin_pan_neg_ratio.value()),
            "conflict_thresh": float(self.spin_conflict_thresh.value()),
            "unanimous_relief": bool(self.chk_unanimous_relief.isChecked()),
            "queue_mode": self.combo_queue_mode.currentText(),
            "cluster_granularity": self.combo_cluster_granularity.currentText(),
            "review_status": self.combo_review_status.currentText(),
            "review_sort": self.combo_review_sort.currentText(),
            "triage_category": self.combo_triage_category.currentText(),
            "grid_rows": int(self._grid_rows),
            "grid_cols": int(self._grid_cols),
            "patch_radius": float(self.spin_patch_radius.value()),
            "predictions_applied_once": bool(self._predictions_applied_once),
        }

    def apply_ui_state(self, cfg: Dict[str, Any]) -> None:
        """Restore HITL Ensemble Studio stage tab, hyperparameters, and review filters."""
        if not isinstance(cfg, dict):
            return
        if "target_col" in cfg and cfg["target_col"] is not None:
            self.txt_target_col.setText(str(cfg["target_col"]))
        for key, spin, cast_fn in (
            ("cofactor", self.spin_cofactor, float),
            ("top_pct", self.spin_top_pct, int),
            ("min_margin", self.spin_min_margin, float),
            ("min_seeds", self.spin_min_seeds, int),
            ("spillover_q", self.spin_spillover_q, float),
            ("optuna_trials", self.spin_optuna_trials, int),
            ("random_iter", self.spin_random_iter, int),
            ("agree_thresh", self.spin_agree_thresh, float),
            ("max_jsd", self.spin_max_jsd, float),
            ("min_prob", self.spin_min_prob, float),
            ("top2_margin", self.spin_top2_margin, float),
            ("pan_neg_ratio", self.spin_pan_neg_ratio, float),
            ("conflict_thresh", self.spin_conflict_thresh, float),
            ("patch_radius", self.spin_patch_radius, float),
        ):
            if key in cfg and cfg[key] is not None:
                spin.blockSignals(True)
                spin.setValue(cast_fn(cfg[key]))
                spin.blockSignals(False)

        if "eb_align" in cfg:
            self.chk_eb_align.setChecked(bool(cfg["eb_align"]))
        if "include_morph" in cfg:
            self.chk_stage1_morph.setChecked(bool(cfg["include_morph"]))
            self.chk_stage2_morph.setChecked(bool(cfg["include_morph"]))

        if isinstance(cfg.get("selected_models"), list):
            sel_m = {str(m) for m in cfg["selected_models"]}
            for mname, chk in self.chk_models.items():
                chk.setChecked(mname in sel_m)

        if "stage2_mode" in cfg and self.combo_stage2_mode.findText(str(cfg["stage2_mode"])) >= 0:
            self.combo_stage2_mode.blockSignals(True)
            self.combo_stage2_mode.setCurrentText(str(cfg["stage2_mode"]))
            self.combo_stage2_mode.blockSignals(False)
            self._on_stage2_mode_changed()

        if "imbalance" in cfg:
            idx_imb = self.combo_imbalance.findData(str(cfg["imbalance"]))
            if idx_imb < 0:
                idx_imb = self.combo_imbalance.findText(str(cfg["imbalance"]))
            if idx_imb >= 0:
                self.combo_imbalance.setCurrentIndex(idx_imb)

        if "outer_cv" in cfg:
            self.chk_outer_cv.setChecked(bool(cfg["outer_cv"]))
        if "user_selected_cv_group" in cfg:
            self._user_selected_cv_group = bool(cfg["user_selected_cv_group"])
        if "cv_group_col" in cfg and cfg["cv_group_col"]:
            cv_val = str(cfg["cv_group_col"])
            if self.combo_cv_group_col.findText(cv_val) < 0 and cv_val != _CV_GROUP_NONE_LABEL:
                self.combo_cv_group_col.addItem(cv_val, cv_val)
            if self.combo_cv_group_col.findText(cv_val) >= 0:
                self.combo_cv_group_col.blockSignals(True)
                self.combo_cv_group_col.setCurrentText(cv_val)
                self.combo_cv_group_col.blockSignals(False)

        if "user_toggled_input_transformed" in cfg:
            self._user_toggled_input_transformed = bool(cfg["user_toggled_input_transformed"])
        if "input_transformed" in cfg:
            self.chk_input_transformed.blockSignals(True)
            self.chk_input_transformed.setChecked(bool(cfg["input_transformed"]))
            self.chk_input_transformed.blockSignals(False)

        if "auto_pan_neg" in cfg:
            self.chk_auto_pan_neg.blockSignals(True)
            self.chk_auto_pan_neg.setChecked(bool(cfg["auto_pan_neg"]))
            self.chk_auto_pan_neg.blockSignals(False)
        if "unanimous_relief" in cfg:
            self.chk_unanimous_relief.setChecked(bool(cfg["unanimous_relief"]))

        for key, combo in (
            ("queue_mode", self.combo_queue_mode),
            ("cluster_granularity", self.combo_cluster_granularity),
            ("review_status", self.combo_review_status),
            ("review_sort", self.combo_review_sort),
            ("triage_category", self.combo_triage_category),
        ):
            if key in cfg and cfg[key]:
                combo.blockSignals(True)
                combo.setCurrentText(str(cfg[key]))
                combo.blockSignals(False)

        if "grid_rows" in cfg and "grid_cols" in cfg:
            self._grid_rows = max(1, min(8, int(cfg["grid_rows"])))
            self._grid_cols = max(1, min(10, int(cfg["grid_cols"])))
            for spin_r, spin_c in (
                (self.spin_grid_rows, self.spin_grid_cols),
                (self.spin_stage2_grid_rows, self.spin_stage2_grid_cols),
            ):
                spin_r.blockSignals(True)
                spin_c.blockSignals(True)
                spin_r.setValue(self._grid_rows)
                spin_c.setValue(self._grid_cols)
                spin_r.blockSignals(False)
                spin_c.blockSignals(False)
            if hasattr(self.canvas_grid_ctrl, "set_grid_dimensions"):
                self.canvas_grid_ctrl.set_grid_dimensions(self._grid_rows, self._grid_cols)

        if "predictions_applied_once" in cfg:
            self._predictions_applied_once = bool(cfg["predictions_applied_once"])

        stage_tab = cfg.get("active_stage_tab")
        if isinstance(stage_tab, int):
            self.show_stage_tab(stage_tab)

    def closeEvent(self, event: Any) -> None:
        """Disconnect active workers, stop timers, exit canvas patch grid, and close dialogs.

        Args:
            event: Qt close event instance.
        """
        self._closing = True
        self._stage2_timer.stop()
        for sig, slot in (
            (self.stage2Progress, self._on_stage2_progress_update),
            (self.stage4Progress, self._on_stage4_progress_update),
        ):
            try:
                sig.disconnect(slot)
            except Exception:
                pass
        for worker, cb_done in list(self._active_studio_workers):
            if worker is None:
                continue
            for sig_name, cb in (("returned", cb_done),):
                sig_obj = getattr(worker, sig_name, None)
                if sig_obj is not None:
                    try:
                        sig_obj.disconnect(cb)
                    except Exception:
                        pass
            if hasattr(worker, "quit"):
                try:
                    worker.quit()
                except Exception:
                    pass
        self._active_studio_workers.clear()
        own_worker = getattr(self, "_active_worker", None)
        if own_worker is not None:
            for sig_name in ("returned", "errored", "finished"):
                sig_obj = getattr(own_worker, sig_name, None)
                if sig_obj is not None:
                    try:
                        sig_obj.disconnect()
                    except Exception:
                        pass
            if hasattr(own_worker, "quit"):
                try:
                    own_worker.quit()
                except Exception:
                    pass
            self._active_worker = None
        if getattr(self, "canvas_grid_ctrl", None) is not None and self.canvas_grid_ctrl.is_active:
            try:
                self.canvas_grid_ctrl.exit_grid()
            except Exception:
                pass
        for dlg in (
            self.studio_dialog,
            self.diag_dialog,
            self.channel_roles_dialog,
            self.prior_matrix_dialog,
            self.quant_profile_dialog,
        ):
            if dlg is not None:
                try:
                    dlg.close()
                except Exception:
                    pass
        super().closeEvent(event)


__all__ = ["HITLEnsembleStudioDialog"]
