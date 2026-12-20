"""Main dockable phenotyping panel widget orchestrating single-cell phenotyping workflows.

Provides unified sub-panels for:
  - Manual biaxial/trivariate gating (ManualGatingWidget)
  - Unsupervised community detection & clustering (Leiden, PhenoGraph, KMeans)
  - ASTIR (probabilistic Bayesian variational inference)
  - MAPS (Mahmood Lab 4-layer feed-forward MLP phenotyping)
  - STELLAR (spatial graph label transfer & novel population discovery)
  - CellSighter (ResNet50 multi-channel image crop ensemble)
  - Nimbus (zero-shot Residual U-Net marker positivity inference)
  - HITL Ensemble (4-stage self-calibrating ensemble with active-learning triage)
"""

import os
import re
import sys
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from iris_common.logging import iris_log
from iris_common.schema import normalize_sample_id
from iris_common.widgets.sample_scope import (
    SCOPE_ACTIVE,
    SCOPE_ALL,
    SCOPE_SELECTED,
    SampleScopeBar,
)
from iris_common.widgets.sample_scope import (
    _normalize_sample_name as _base_normalize_sample_name,
)
from iris_common.widgets.theme import (
    COLOR_CARD_BORDER,
    COLOR_DANGER,
    COLOR_INFO,
    COLOR_INPUT_BG,
    COLOR_MUTED,
    COLOR_STUDIO,
    COLOR_STUDIO_BORDER,
    COLOR_TEXT_HEADER,
    COLOR_WELL_BG,
    CONFIDENCE_HIGH_COLOR,
    DataComboBox,
    segmented_nav_button_style,
)
from iris_viewer.widgets.marker_expression.dialog import (
    _discover_biological_markers,
    _discover_categorical_phenotype_columns,
)
from iris_viewer.widgets.phenotyping.diagnostics_dialog import PhenotyperDiagnosticDialog
from iris_viewer.widgets.phenotyping.ensemble_inspector_widgets import (
    combine_whole_cell_mask,
)
from iris_viewer.widgets.phenotyping.manual_gating import ManualGatingWidget
from iris_viewer.widgets.phenotyping.sample_impact_dialog import _ScopeComboBox
from iris_viewer.widgets.phenotyping.thresholding import (
    arcsinh_transform,
    find_sample_column,
    resolve_marker_col,
)
from iris_viewer.widgets.styles import (
    BUTTON_CTA,
    BUTTON_DANGER,
    BUTTON_PRIMARY,
    BUTTON_SECONDARY,
    POPOUT_BUTTON_STYLE,
    SECTION_SUBTITLE_STYLE,
    SECTION_TITLE_STYLE,
    SHARED_DARK_THEME,
    create_section_card,
    style_section_header,
)

_PANEL_IMAGE_SUFFIXES: Tuple[str, ...] = (
    "_image.ome.tiff",
    "_image.ome.tif",
    "_image.qptiff",
    "_image.tiff",
    "_image.tif",
)


def _normalize_sample_name(value: object) -> str:
    """Strip TIFF, OME-TIFF, QPTIFF, and ``_image``/``_mask`` suffixes."""
    text = _base_normalize_sample_name(value)
    low = text.lower()
    for suffix in (*_PANEL_IMAGE_SUFFIXES, ".qptiff"):
        if low.endswith(suffix):
            text = text[: -len(suffix)]
            break
    if text.lower().endswith("_image"):
        text = text[:-6]
    elif text.lower().endswith("_mask"):
        text = text[:-5]
    return text


def _resolve_nimbus_checkpoint() -> str:
    """Resolve the default Nimbus V1.pt checkpoint path across portable locations.

    Searches ``IRIS_NIMBUS_CHECKPOINT``, ``IRIS_BENCHMARKS_DIR``, OS user cache
    directories (``LOCALAPPDATA/iris`` on Windows, ``XDG_CACHE_HOME/iris``, and
    ``~/.cache/iris``), and bounded relative workspace ancestors.

    Returns:
        First existing checkpoint path string, or an empty string if none exist.
    """
    env_ckpt = os.environ.get("IRIS_NIMBUS_CHECKPOINT", "").strip()
    if env_ckpt:
        ckpt_path = Path(env_ckpt).expanduser()
        if ckpt_path.is_file():
            return str(ckpt_path)

    candidate_roots: List[Path] = []
    if env_ckpt:
        ckpt_dir = Path(env_ckpt).expanduser()
        if ckpt_dir.is_dir():
            candidate_roots.append(ckpt_dir)

    env_dir = os.environ.get("IRIS_BENCHMARKS_DIR", "").strip()
    if env_dir:
        env_path = Path(env_dir).expanduser()
        candidate_roots.extend([env_path / "nimbus", env_path])

    if sys.platform == "win32":
        local_app = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app:
            candidate_roots.extend([
                Path(local_app) / "iris" / "nimbus",
                Path(local_app) / "iris",
            ])

    xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg_cache:
        candidate_roots.extend([
            Path(xdg_cache) / "iris" / "nimbus",
            Path(xdg_cache) / "iris",
        ])

    home_cache = Path.home() / ".cache" / "iris"
    candidate_roots.extend([home_cache / "nimbus", home_cache])

    seen_parents: set[Path] = set()
    for anchor in (Path.cwd().resolve(), Path(__file__).resolve()):
        for parent in (anchor, *anchor.parents[:6]):
            if parent in seen_parents:
                continue
            seen_parents.add(parent)
            candidate_roots.extend([
                parent / "checkpoints" / "nimbus",
                parent / "checkpoints",
                parent / "models" / "nimbus",
                parent / "IRIS_Benchmarks" / "nimbus",
            ])

    rel_subpaths = (
        Path("checkpoints") / "V1.pt",
        Path("V1.pt"),
        Path("upstream_repo") / "src" / "nimbus_inference" / "assets" / "V1.pt",
        Path("upstream_repo") / "checkpoints" / "V1.pt",
    )
    for root in candidate_roots:
        for rel in rel_subpaths:
            candidate = root / rel
            if candidate.is_file():
                return str(candidate)
    return ""


_UNLABELED_SENTINELS = {"", "unassigned", "unknown", "unresolved", "nan", "none"}


class _ClassOrInstanceMethod:
    """Bind *instance* (or ``None`` on class access) as the first argument."""

    def __init__(self, func: Any) -> None:
        self.func = func

    def __get__(self, instance: Any, owner: Any = None) -> Any:
        return partial(self.func, instance)


class PhenotyperPanelWidget(QWidget):
    """Main dockable container for the Phenotyper tab."""

    phenotypesUpdated = Signal()

    def __init__(self, parent=None, ctx=None):
        """Initialize the Phenotyper dock panel widget.

        Args:
            parent: Optional parent Qt widget.
            ctx: Optional IRIS viewer context providing shared state and layers.
        """
        super().__init__(parent)
        self._ctx = ctx
        self.diagnostics_dialog: Optional[PhenotyperDiagnosticDialog] = None
        self.ensemble_studio_dialog: Optional[Any] = None
        self._connected_review_studio_id: Optional[int] = None
        self._syncing_dock_review: bool = False
        self._applying_hitl_predictions: bool = False
        self._propagating_columns: bool = False
        self._hitl_scoped_row_mask: Optional[np.ndarray] = None
        self._astir_yaml_path: Optional[str] = None
        self._astir_yaml_panel: Any = None
        self._astir_marker_config: Optional[Dict[str, Any]] = None
        self._syncing_scope: bool = False
        self._scale_factor: float = 1.0
        self._scale_calibrated: bool = False
        self.setStyleSheet(SHARED_DARK_THEME)

        self._build_ui()
        state = getattr(self._ctx, "state", None) if self._ctx is not None else None
        if state is not None and hasattr(state, "scale_calibrated"):
            self.set_scale_calibration(
                getattr(state, "scale_factor", 1.0),
                bool(getattr(state, "scale_calibrated", False)),
            )

    @property
    def ctx(self):
        """Current IRIS viewer context attached to this panel."""
        return self._ctx

    @ctx.setter
    def ctx(self, val):
        self._ctx = val
        if hasattr(self, "manual_gating"):
            self.manual_gating.ctx = val
        if getattr(self, "ensemble_studio_dialog", None) is not None:
            self.ensemble_studio_dialog.ctx = val
        if val is not None:
            self.sync_sample_scope()
            state = getattr(val, "state", None)
            if state is not None and hasattr(state, "scale_calibrated"):
                self.set_scale_calibration(
                    getattr(state, "scale_factor", 1.0),
                    bool(getattr(state, "scale_calibrated", False)),
                )

    def _build_ui(self):
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(2)

        header_wrap = QWidget()
        hw_lyt = QVBoxLayout(header_wrap)
        hw_lyt.setContentsMargins(10, 10, 10, 0)
        hw_lyt.setSpacing(0)

        # Top Configuration Card
        config_box, cb = create_section_card(margins=(10, 6, 10, 10), spacing=8)

        hdr_row = QHBoxLayout()
        title = QLabel("Phenotyping Module")
        title.setStyleSheet(SECTION_TITLE_STYLE)
        hdr_row.addWidget(title)
        hdr_row.addStretch(1)

        self.btn_diagnostics_popout = QPushButton("⤢ Pop-up Window")
        self.btn_diagnostics_popout.setToolTip(
            "Open Phenotyping Diagnostics, Nimbus Heatmap & Method Concordance Studio"
        )
        self.btn_diagnostics_popout.setStyleSheet(POPOUT_BUTTON_STYLE)
        self.btn_diagnostics_popout.setMinimumHeight(28)
        self.btn_diagnostics_popout.clicked.connect(self.open_diagnostics_dialog)
        hdr_row.addWidget(self.btn_diagnostics_popout)
        cb.addLayout(hdr_row)

        # Compact 2-row navigation bar across all 8 tabs
        nav_row1 = QHBoxLayout()
        nav_row1.setSpacing(4)
        self.btn_nav_gating = QPushButton("Manual Gating")
        self.btn_nav_cluster = QPushButton("Clustering")
        self.btn_nav_hitl_ensemble = QPushButton("HITL Ensemble")
        self.btn_nav_astir = QPushButton("ASTIR")

        self.nav_buttons = [
            self.btn_nav_gating,
            self.btn_nav_cluster,
            self.btn_nav_hitl_ensemble,
            self.btn_nav_astir,
        ]
        for i, btn in enumerate(self.nav_buttons):
            btn.setCheckable(True)
            btn.setMinimumHeight(28)
            btn.clicked.connect(lambda checked, idx=i: self._switch_sub_panel(idx))
            nav_row1.addWidget(btn)
        cb.addLayout(nav_row1)

        nav_row2 = QHBoxLayout()
        nav_row2.setSpacing(4)
        self.btn_nav_maps = QPushButton("MAPS")
        self.btn_nav_stellar = QPushButton("STELLAR")
        self.btn_nav_cellsighter = QPushButton("CellSighter")
        self.btn_nav_nimbus = QPushButton("Nimbus")

        self.dl_nav_buttons = [
            self.btn_nav_maps,
            self.btn_nav_stellar,
            self.btn_nav_cellsighter,
            self.btn_nav_nimbus,
        ]
        for offset, btn in enumerate(self.dl_nav_buttons, start=4):
            btn.setCheckable(True)
            btn.setMinimumHeight(28)
            btn.clicked.connect(lambda checked, idx=offset: self._switch_sub_panel(idx))
            nav_row2.addWidget(btn)
        cb.addLayout(nav_row2)

        self.all_nav_buttons = self.nav_buttons + self.dl_nav_buttons
        self.btn_nav_gating.setChecked(True)

        self.sample_scope_bar = SampleScopeBar(
            default_mode=SCOPE_ALL,
            label="Sample Scope:",
            compact=True,
            parent=config_box,
        )
        self.sample_scope_bar.scopeChanged.connect(self._on_sample_scope_changed)
        cb.addWidget(self.sample_scope_bar)

        self.lbl_summary = QLabel("Gating: Ready | Hierarchy: 0 gates | Active Mode: 2D Biaxial")
        self.lbl_summary.setStyleSheet(SECTION_SUBTITLE_STYLE)
        self.lbl_summary.setWordWrap(True)
        cb.addWidget(self.lbl_summary)

        hw_lyt.addWidget(config_box)
        main_layout.addWidget(header_wrap)

        # Stacked Sub-panels with full-height expanding policies
        self.stack = QStackedWidget()
        self.stack.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        # Manual Gating (Index 0)
        self.manual_gating = ManualGatingWidget(parent=self, ctx=self.ctx)
        self.manual_gating_widget = self.manual_gating
        self.manual_gating.scopeChanged.connect(self._on_manual_gating_scope_changed)
        self.manual_gating.phenotypesUpdated.connect(
            lambda *_a: self.phenotypesUpdated.emit()
        )
        self.stack.addWidget(self.manual_gating)

        # Unsupervised Clustering Subpanel (Index 1)
        self.cluster_widget = self._build_clustering_panel()
        self.stack.addWidget(self.cluster_widget)

        # HITL Ensemble Subpanel (Index 2)
        self.hitl_ensemble_widget = self._build_hitl_ensemble_panel()
        self.stack.addWidget(self.hitl_ensemble_widget)

        # ASTIR Subpanel (Index 3)
        self.astir_widget = self._build_astir_panel()
        self.stack.addWidget(self.astir_widget)

        # MAPS Subpanel (Index 4)
        self.maps_widget = self._build_maps_panel()
        self.stack.addWidget(self.maps_widget)

        # STELLAR Subpanel (Index 5)
        self.stellar_widget = self._build_stellar_panel()
        self.stack.addWidget(self.stellar_widget)

        # CellSighter Subpanel (Index 6)
        self.cellsighter_widget = self._build_cellsighter_panel()
        self.stack.addWidget(self.cellsighter_widget)

        # Nimbus Subpanel (Index 7)
        self.nimbus_widget = self._build_nimbus_panel()
        self.stack.addWidget(self.nimbus_widget)

        main_layout.addWidget(self.stack, 1)
        for sa in self.findChildren(QScrollArea):
            sa.setFrameShape(QFrame.NoFrame)
            sa.viewport().setAutoFillBackground(False)
            if sa.widget() is not None:
                sa.widget().setAutoFillBackground(False)
        self._update_nav_styles(0)

    def _build_astir_panel(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        content = QWidget()
        content.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.MinimumExpanding)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(12)

        # Model Configuration Box
        box_cfg, bl_cfg = create_section_card(
            "ASTIR Model Configuration",
            "Automated single-cell identification using PyTorch variational Bayes and marker-to-cell-type priors.",
            margins=(10, 6, 10, 10),
            spacing=8,
        )

        row_yaml = QHBoxLayout()
        row_yaml.addWidget(QLabel("Marker Rules:"))
        self.edit_astir_yaml = QLineEdit()
        self.edit_astir_yaml.setPlaceholderText(
            "Optional YAML / Excel / CSV (e.g. prior_marker_info.xlsx)"
        )
        row_yaml.addWidget(self.edit_astir_yaml, 1)
        self.btn_load_astir_yaml = QPushButton("Load Marker Config")
        self.btn_load_astir_yaml.setMinimumHeight(28)
        self.btn_load_astir_yaml.clicked.connect(self._browse_astir_yaml)
        row_yaml.addWidget(self.btn_load_astir_yaml)
        bl_cfg.addLayout(row_yaml)

        self.lbl_astir_yaml_summary = QLabel(
            "Source: Gating hierarchy rules or detected marker panel"
        )
        self.lbl_astir_yaml_summary.setStyleSheet(f"color: {COLOR_INFO}; font-size: 11px;")
        bl_cfg.addWidget(self.lbl_astir_yaml_summary)

        row_epochs = QHBoxLayout()
        row_epochs.addWidget(QLabel("Max Epochs:"))
        self.spin_astir_epochs = QSpinBox()
        self.spin_astir_epochs.setRange(10, 5000)
        self.spin_astir_epochs.setValue(100)
        self.spin_astir_epochs.setSingleStep(25)
        row_epochs.addWidget(self.spin_astir_epochs)

        row_epochs.addWidget(QLabel("Learning Rate:"))
        self.spin_astir_lr = QDoubleSpinBox()
        self.spin_astir_lr.setRange(1e-5, 1e-1)
        self.spin_astir_lr.setValue(0.002)
        self.spin_astir_lr.setDecimals(5)
        self.spin_astir_lr.setSingleStep(0.0005)
        row_epochs.addWidget(self.spin_astir_lr)
        bl_cfg.addLayout(row_epochs)

        row_batch = QHBoxLayout()
        row_batch.addWidget(QLabel("Batch Size:"))
        self.spin_astir_batch = QSpinBox()
        self.spin_astir_batch.setRange(16, 2048)
        self.spin_astir_batch.setValue(128)
        self.spin_astir_batch.setSingleStep(32)
        row_batch.addWidget(self.spin_astir_batch)
        row_batch.addStretch(1)
        bl_cfg.addLayout(row_batch)

        layout.addWidget(box_cfg)

        # Marker Association & Thresholding
        box_thresh, bl_thresh = create_section_card(
            "Marker Association & Quality Threshold",
            margins=(10, 6, 10, 10),
            spacing=8,
        )

        row_cut = QHBoxLayout()
        row_cut.addWidget(QLabel("Confidence Cutoff:"))
        self.spin_astir_cutoff = QDoubleSpinBox()
        self.spin_astir_cutoff.setRange(0.0, 1.0)
        self.spin_astir_cutoff.setValue(0.50)
        self.spin_astir_cutoff.setSingleStep(0.05)
        row_cut.addWidget(self.spin_astir_cutoff)

        row_cut.addWidget(QLabel("Unknown Cutoff:"))
        self.spin_astir_unk = QDoubleSpinBox()
        self.spin_astir_unk.setRange(0.0, 1.0)
        self.spin_astir_unk.setValue(0.30)
        self.spin_astir_unk.setSingleStep(0.05)
        row_cut.addWidget(self.spin_astir_unk)
        bl_thresh.addLayout(row_cut)

        row_target_col = QHBoxLayout()
        row_target_col.addWidget(QLabel("Output Phenotype Column:"))
        self.txt_astir_col = QLineEdit("ASTIR_CellType")
        row_target_col.addWidget(self.txt_astir_col)
        bl_thresh.addLayout(row_target_col)

        layout.addWidget(box_thresh)

        # Model Execution & Status
        box_exec, bl_exec = create_section_card(
            "Execution & Pipeline Status",
            margins=(10, 6, 10, 10),
            spacing=8,
        )

        self.btn_run_astir = QPushButton("Run ASTIR Phenotyper")
        self.btn_run_astir.setStyleSheet(BUTTON_CTA)
        self.btn_run_astir.setMinimumHeight(28)
        self.btn_run_astir.clicked.connect(self._run_astir)
        bl_exec.addWidget(self.btn_run_astir)

        self.lbl_astir_status = QLabel("Status: Ready to initialize ASTIR.")
        self.lbl_astir_status.setWordWrap(True)
        style_section_header(self.lbl_astir_status, subtitle=True)
        bl_exec.addWidget(self.lbl_astir_status)

        layout.addWidget(box_exec)
        layout.addStretch(1)

        scroll.setWidget(content)
        panel = QWidget()
        panel.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        p_lyt = QVBoxLayout(panel)
        p_lyt.setContentsMargins(0, 0, 0, 0)
        p_lyt.addWidget(scroll)
        return panel
    def _build_maps_panel(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        content = QWidget()
        content.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.MinimumExpanding)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(12)

        # MAPS MLP Configuration Box
        box_arch, bl_arch = create_section_card(
            "MAPS Feed-Forward MLP Architecture",
            "4-layer feed-forward MLP with z-score feature standardization and class-balanced sampling.",
            margins=(10, 6, 10, 10),
            spacing=8,
        )

        row_mode = QHBoxLayout()
        row_mode.addWidget(QLabel("Execution Mode:"))
        self.combo_maps_mode = QComboBox()
        self.combo_maps_mode.addItems([
            "Train from Reference Column",
            "Load Checkpoint (.pt)",
            "Marker-Rule Fallback",
        ])
        self.combo_maps_mode.currentIndexChanged.connect(self._on_maps_mode_changed)
        row_mode.addWidget(self.combo_maps_mode, 1)
        bl_arch.addLayout(row_mode)

        row_ref = QHBoxLayout()
        row_ref.addWidget(QLabel("Training Label Column:"))
        self.combo_maps_ref_col = QComboBox()
        row_ref.addWidget(self.combo_maps_ref_col, 1)
        bl_arch.addLayout(row_ref)

        row_ckpt = QHBoxLayout()
        row_ckpt.addWidget(QLabel("Checkpoint (.pt):"))
        self.edit_maps_ckpt = QLineEdit()
        self.edit_maps_ckpt.setPlaceholderText("Path to trained MAPS .pt checkpoint...")
        row_ckpt.addWidget(self.edit_maps_ckpt, 1)
        self.btn_maps_browse = QPushButton("Browse")
        self.btn_maps_browse.setStyleSheet(BUTTON_SECONDARY)
        self.btn_maps_browse.setMinimumHeight(28)
        self.btn_maps_browse.clicked.connect(self._browse_maps_ckpt)
        row_ckpt.addWidget(self.btn_maps_browse)
        bl_arch.addLayout(row_ckpt)

        layout.addWidget(box_arch)

        # Hyperparameters Box
        box_hp, bl_hp = create_section_card(
            "MLP Hyperparameters & Output",
            margins=(10, 6, 10, 10),
            spacing=8,
        )

        row_dim = QHBoxLayout()
        row_dim.addWidget(QLabel("Hidden Dim:"))
        self.spin_maps_hidden = QSpinBox()
        self.spin_maps_hidden.setRange(32, 2048)
        self.spin_maps_hidden.setValue(512)
        self.spin_maps_hidden.setSingleStep(64)
        row_dim.addWidget(self.spin_maps_hidden)

        row_dim.addWidget(QLabel("Dropout:"))
        self.spin_maps_dropout = QDoubleSpinBox()
        self.spin_maps_dropout.setRange(0.0, 0.80)
        self.spin_maps_dropout.setValue(0.10)
        self.spin_maps_dropout.setDecimals(2)
        self.spin_maps_dropout.setSingleStep(0.05)
        row_dim.addWidget(self.spin_maps_dropout)
        bl_hp.addLayout(row_dim)

        row_params = QHBoxLayout()
        row_params.addWidget(QLabel("Max Epochs:"))
        self.spin_maps_epochs = QSpinBox()
        self.spin_maps_epochs.setRange(1, 1000)
        self.spin_maps_epochs.setValue(50)
        row_params.addWidget(self.spin_maps_epochs)

        row_params.addWidget(QLabel("Learning Rate:"))
        self.spin_maps_lr = QDoubleSpinBox()
        self.spin_maps_lr.setRange(1e-5, 1e-1)
        self.spin_maps_lr.setValue(0.001)
        self.spin_maps_lr.setDecimals(5)
        self.spin_maps_lr.setSingleStep(0.0005)
        row_params.addWidget(self.spin_maps_lr)
        bl_hp.addLayout(row_params)

        row_batch = QHBoxLayout()
        row_batch.addWidget(QLabel("Batch Size:"))
        self.spin_maps_batch = QSpinBox()
        self.spin_maps_batch.setRange(8, 4096)
        self.spin_maps_batch.setValue(128)
        self.spin_maps_batch.setSingleStep(32)
        row_batch.addWidget(self.spin_maps_batch)

        row_batch.addWidget(QLabel("Output Phenotype Column:"))
        self.txt_maps_col = QLineEdit("MAPS_CellType")
        row_batch.addWidget(self.txt_maps_col)
        bl_hp.addLayout(row_batch)

        layout.addWidget(box_hp)

        # Execution & Status
        box_exec, bl_exec = create_section_card(
            "Execution & Pipeline Status",
            margins=(10, 6, 10, 10),
            spacing=8,
        )

        self.btn_run_maps = QPushButton("Run MAPS Phenotyper")
        self.btn_run_maps.setStyleSheet(BUTTON_CTA)
        self.btn_run_maps.setMinimumHeight(28)
        self.btn_run_maps.clicked.connect(self._run_maps)
        bl_exec.addWidget(self.btn_run_maps)

        self.lbl_maps_status = QLabel("Status: Ready for MAPS MLP phenotyping.")
        self.lbl_maps_status.setWordWrap(True)
        style_section_header(self.lbl_maps_status, subtitle=True)
        bl_exec.addWidget(self.lbl_maps_status)

        layout.addWidget(box_exec)
        layout.addStretch(1)

        self._on_maps_mode_changed()

        scroll.setWidget(content)
        panel = QWidget()
        panel.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        p_lyt = QVBoxLayout(panel)
        p_lyt.setContentsMargins(0, 0, 0, 0)
        p_lyt.addWidget(scroll)
        return panel
    def _build_stellar_panel(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        content = QWidget()
        content.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.MinimumExpanding)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(12)

        # Reference & Target Mapping Box
        box_ref, bl_ref = create_section_card(
            "STELLAR Spatial Graph Label Transfer",
            "Transductive GraphSAGE encoder transferring annotations from spatial reference samples to target samples while discovering novel cell populations.",
            margins=(10, 6, 10, 10),
            spacing=8,
        )

        row_ref_col = QHBoxLayout()
        row_ref_col.addWidget(QLabel("Training Label Column:"))
        self.combo_stellar_ref_col = QComboBox()
        row_ref_col.addWidget(self.combo_stellar_ref_col, 1)
        bl_ref.addLayout(row_ref_col)

        samples_row = QHBoxLayout()
        samples_row.setSpacing(8)

        ref_col_lyt = QVBoxLayout()
        ref_col_lyt.addWidget(QLabel("Reference Samples:"))
        self.list_stellar_ref_samples = QListWidget()
        self.list_stellar_ref_samples.setFixedHeight(78)
        ref_col_lyt.addWidget(self.list_stellar_ref_samples)
        samples_row.addLayout(ref_col_lyt)

        tgt_col_lyt = QVBoxLayout()
        tgt_col_lyt.addWidget(QLabel("Target Samples:"))
        self.list_stellar_target_samples = QListWidget()
        self.list_stellar_target_samples.setFixedHeight(78)
        tgt_col_lyt.addWidget(self.list_stellar_target_samples)
        samples_row.addLayout(tgt_col_lyt)
        bl_ref.addLayout(samples_row)

        layout.addWidget(box_ref)

        # Hyperparameters Box
        box_hp, bl_hp = create_section_card(
            "Spatial Graph & Novelty Parameters",
            margins=(10, 6, 10, 10),
            spacing=8,
        )

        row_g1 = QHBoxLayout()
        row_g1.addWidget(QLabel("Distance Threshold:"))
        self.spin_stellar_dist = QDoubleSpinBox()
        self.spin_stellar_dist.setRange(0.1, 10000.0)
        self.spin_stellar_dist.setValue(50.0)
        self.spin_stellar_dist.setDecimals(1)
        self.spin_stellar_dist.setSuffix(" px")
        row_g1.addWidget(self.spin_stellar_dist)

        row_g1.addWidget(QLabel("Epochs:"))
        self.spin_stellar_epochs = QSpinBox()
        self.spin_stellar_epochs.setRange(1, 500)
        self.spin_stellar_epochs.setValue(20)
        row_g1.addWidget(self.spin_stellar_epochs)
        bl_hp.addLayout(row_g1)

        row_g2 = QHBoxLayout()
        row_g2.addWidget(QLabel("Learning Rate:"))
        self.spin_stellar_lr = QDoubleSpinBox()
        self.spin_stellar_lr.setRange(1e-5, 1e-1)
        self.spin_stellar_lr.setValue(0.001)
        self.spin_stellar_lr.setDecimals(5)
        self.spin_stellar_lr.setSingleStep(0.0005)
        row_g2.addWidget(self.spin_stellar_lr)

        row_g2.addWidget(QLabel("Num Seed Classes:"))
        self.spin_stellar_seed_classes = QSpinBox()
        self.spin_stellar_seed_classes.setRange(0, 50)
        self.spin_stellar_seed_classes.setValue(3)
        row_g2.addWidget(self.spin_stellar_seed_classes)
        bl_hp.addLayout(row_g2)

        row_g3 = QHBoxLayout()
        row_g3.addWidget(QLabel("Novelty Confidence Threshold:"))
        self.spin_stellar_novel_thresh = QDoubleSpinBox()
        self.spin_stellar_novel_thresh.setRange(0.0, 1.0)
        self.spin_stellar_novel_thresh.setValue(0.50)
        self.spin_stellar_novel_thresh.setDecimals(2)
        self.spin_stellar_novel_thresh.setSingleStep(0.05)
        row_g3.addWidget(self.spin_stellar_novel_thresh)

        row_g3.addWidget(QLabel("Output Phenotype Column:"))
        self.txt_stellar_col = QLineEdit("STELLAR_CellType")
        row_g3.addWidget(self.txt_stellar_col)
        bl_hp.addLayout(row_g3)

        row_ckpt = QHBoxLayout()
        row_ckpt.addWidget(QLabel("Optional Checkpoint:"))
        self.edit_stellar_ckpt = QLineEdit()
        self.edit_stellar_ckpt.setPlaceholderText("Optional .pt weights path...")
        row_ckpt.addWidget(self.edit_stellar_ckpt, 1)
        self.btn_stellar_browse = QPushButton("Browse")
        self.btn_stellar_browse.setStyleSheet(BUTTON_SECONDARY)
        self.btn_stellar_browse.setMinimumHeight(28)
        self.btn_stellar_browse.clicked.connect(self._browse_stellar_ckpt)
        row_ckpt.addWidget(self.btn_stellar_browse)
        bl_hp.addLayout(row_ckpt)

        layout.addWidget(box_hp)

        # Execution
        box_exec, bl_exec = create_section_card(
            "Execution & Pipeline Status",
            margins=(10, 6, 10, 10),
            spacing=8,
        )

        self.btn_run_stellar = QPushButton("Run STELLAR Label Transfer")
        self.btn_run_stellar.setStyleSheet(BUTTON_CTA)
        self.btn_run_stellar.setMinimumHeight(28)
        self.btn_run_stellar.clicked.connect(self._run_stellar)
        bl_exec.addWidget(self.btn_run_stellar)

        self.lbl_stellar_status = QLabel("Status: Ready for spatial graph label transfer.")
        self.lbl_stellar_status.setWordWrap(True)
        style_section_header(self.lbl_stellar_status, subtitle=True)
        bl_exec.addWidget(self.lbl_stellar_status)

        layout.addWidget(box_exec)
        layout.addStretch(1)

        scroll.setWidget(content)
        panel = QWidget()
        panel.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        p_lyt = QVBoxLayout(panel)
        p_lyt.setContentsMargins(0, 0, 0, 0)
        p_lyt.addWidget(scroll)
        return panel
    def _build_cellsighter_panel(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        content = QWidget()
        content.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.MinimumExpanding)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(12)

        box_cfg, bl_cfg = create_section_card(
            "CellSighter Image-Crop CNN Ensemble",
            "ResNet50 multi-channel image-crop CNN ensemble operating on multiplexed image crops and segmentation masks.",
            margins=(10, 6, 10, 10),
            spacing=8,
        )

        row_mode = QHBoxLayout()
        row_mode.addWidget(QLabel("Mode:"))
        self.combo_cs_mode = QComboBox()
        self.combo_cs_mode.addItems(["Load Ensemble (.pt)", "Train on Reference Column"])
        self.combo_cs_mode.currentIndexChanged.connect(self._on_cs_mode_changed)
        row_mode.addWidget(self.combo_cs_mode, 1)
        bl_cfg.addLayout(row_mode)

        row_ref = QHBoxLayout()
        row_ref.addWidget(QLabel("Training Label Column:"))
        self.combo_cs_ref_col = QComboBox()
        row_ref.addWidget(self.combo_cs_ref_col, 1)
        bl_cfg.addLayout(row_ref)

        row_ckpt = QHBoxLayout()
        row_ckpt.addWidget(QLabel("Checkpoint (.pt):"))
        self.edit_cs_ckpt = QLineEdit()
        self.edit_cs_ckpt.setPlaceholderText("Path to CellSighter ensemble .pt...")
        row_ckpt.addWidget(self.edit_cs_ckpt, 1)
        self.btn_cs_browse = QPushButton("Browse")
        self.btn_cs_browse.setStyleSheet(BUTTON_SECONDARY)
        self.btn_cs_browse.setMinimumHeight(28)
        self.btn_cs_browse.clicked.connect(self._browse_cs_ckpt)
        row_ckpt.addWidget(self.btn_cs_browse)
        bl_cfg.addLayout(row_ckpt)

        layout.addWidget(box_cfg)

        box_hp, bl_hp = create_section_card(
            "Crop & Training Settings",
            margins=(10, 6, 10, 10),
            spacing=8,
        )

        row_crop = QHBoxLayout()
        self.lbl_cs_crop_size = QLabel("Crop Size:")
        row_crop.addWidget(self.lbl_cs_crop_size)
        self.spin_cs_crop_size = QDoubleSpinBox()
        self.spin_cs_crop_size.setDecimals(0)
        self.spin_cs_crop_size.setRange(8.0, 512.0)
        self.spin_cs_crop_size.setSingleStep(8.0)
        self.spin_cs_crop_size.setValue(128.0)
        self.spin_cs_crop_size.setSuffix(" px")
        self.spin_cs_crop_size.setToolTip(
            "CellSighter patch crop window size around each cell (converted to px on run)."
        )
        row_crop.addWidget(self.spin_cs_crop_size)

        row_crop.addWidget(QLabel("Input Size:"))
        self.spin_cs_crop_input_size = QSpinBox()
        self.spin_cs_crop_input_size.setRange(8, 512)
        self.spin_cs_crop_input_size.setValue(60)
        row_crop.addWidget(self.spin_cs_crop_input_size)
        bl_hp.addLayout(row_crop)

        row_norm = QHBoxLayout()
        row_norm.addWidget(QLabel("Normalization:"))
        self.combo_cs_norm = DataComboBox()
        self.combo_cs_norm.addItem("Quantile", "quantile")
        self.combo_cs_norm.addItem("Anscombe", "anscombe")
        row_norm.addWidget(self.combo_cs_norm)

        row_norm.addWidget(QLabel("Epochs:"))
        self.spin_cs_epochs = QSpinBox()
        self.spin_cs_epochs.setRange(1, 500)
        self.spin_cs_epochs.setValue(15)
        row_norm.addWidget(self.spin_cs_epochs)
        bl_hp.addLayout(row_norm)

        row_lr = QHBoxLayout()
        row_lr.addWidget(QLabel("Learning Rate:"))
        self.spin_cs_lr = QDoubleSpinBox()
        self.spin_cs_lr.setRange(1e-6, 1e-1)
        self.spin_cs_lr.setValue(1e-4)
        self.spin_cs_lr.setDecimals(6)
        self.spin_cs_lr.setSingleStep(1e-4)
        row_lr.addWidget(self.spin_cs_lr)

        row_lr.addWidget(QLabel("Output Phenotype Column:"))
        self.txt_cs_col = QLineEdit("CellSighter_CellType")
        row_lr.addWidget(self.txt_cs_col)
        bl_hp.addLayout(row_lr)

        layout.addWidget(box_hp)

        box_exec, bl_exec = create_section_card(
            "Execution & Pipeline Status",
            margins=(10, 6, 10, 10),
            spacing=8,
        )

        self.btn_run_cs = QPushButton("Run CellSighter Phenotyper")
        self.btn_run_cs.setStyleSheet(BUTTON_CTA)
        self.btn_run_cs.setMinimumHeight(28)
        self.btn_run_cs.clicked.connect(self._run_cellsighter)
        bl_exec.addWidget(self.btn_run_cs)

        self.lbl_cs_status = QLabel("Status: Ready for CellSighter crop phenotyping.")
        self.lbl_cs_status.setWordWrap(True)
        style_section_header(self.lbl_cs_status, subtitle=True)
        bl_exec.addWidget(self.lbl_cs_status)

        layout.addWidget(box_exec)
        layout.addStretch(1)

        self._on_cs_mode_changed()

        scroll.setWidget(content)
        panel = QWidget()
        panel.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        p_lyt = QVBoxLayout(panel)
        p_lyt.setContentsMargins(0, 0, 0, 0)
        p_lyt.addWidget(scroll)
        return panel
    def _build_nimbus_panel(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        content = QWidget()
        content.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.MinimumExpanding)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(12)

        box_cfg, bl_cfg = create_section_card(
            "Nimbus Zero-Shot Residual U-Net",
            "Pretrained Residual U-Net predicting calibrated per-cell marker positivity scores from multiplexed images and masks.",
            margins=(10, 6, 10, 10),
            spacing=8,
        )

        default_ckpt = _resolve_nimbus_checkpoint()

        row_ckpt = QHBoxLayout()
        row_ckpt.addWidget(QLabel("Checkpoint (.pt):"))
        self.edit_nimbus_ckpt = QLineEdit(default_ckpt)
        self.edit_nimbus_ckpt.setPlaceholderText("Path to Nimbus V1.pt checkpoint or 'latest'")
        row_ckpt.addWidget(self.edit_nimbus_ckpt, 1)
        self.btn_nimbus_browse = QPushButton("Browse")
        self.btn_nimbus_browse.setStyleSheet(BUTTON_SECONDARY)
        self.btn_nimbus_browse.setMinimumHeight(28)
        self.btn_nimbus_browse.clicked.connect(self._browse_nimbus_ckpt)
        row_ckpt.addWidget(self.btn_nimbus_browse)
        bl_cfg.addLayout(row_ckpt)

        row_q = QHBoxLayout()
        row_q.addWidget(QLabel("Quantile:"))
        self.spin_nimbus_quantile = QDoubleSpinBox()
        self.spin_nimbus_quantile.setRange(0.500, 1.000)
        self.spin_nimbus_quantile.setValue(0.999)
        self.spin_nimbus_quantile.setDecimals(3)
        self.spin_nimbus_quantile.setSingleStep(0.001)
        row_q.addWidget(self.spin_nimbus_quantile)

        row_q.addWidget(QLabel("Positivity Threshold:"))
        self.spin_nimbus_pos_thresh = QDoubleSpinBox()
        self.spin_nimbus_pos_thresh.setRange(0.05, 0.95)
        self.spin_nimbus_pos_thresh.setValue(0.50)
        self.spin_nimbus_pos_thresh.setDecimals(2)
        self.spin_nimbus_pos_thresh.setSingleStep(0.05)
        row_q.addWidget(self.spin_nimbus_pos_thresh)
        bl_cfg.addLayout(row_q)

        self.chk_nimbus_tta = QCheckBox("Test-Time Augmentation (6-view TTA)")
        self.chk_nimbus_tta.setChecked(True)
        bl_cfg.addWidget(self.chk_nimbus_tta)

        layout.addWidget(box_cfg)

        box_ds, bl_ds = create_section_card(
            "Downstream Cell-Type Calling & Output",
            margins=(10, 6, 10, 10),
            spacing=8,
        )

        row_mode = QHBoxLayout()
        row_mode.addWidget(QLabel("Downstream Mode:"))
        self.combo_nimbus_mode = QComboBox()
        self.combo_nimbus_mode.addItems(["Panel Marker Rules", "Consensus Clustering"])
        self.combo_nimbus_mode.currentIndexChanged.connect(self._on_nimbus_mode_changed)
        row_mode.addWidget(self.combo_nimbus_mode, 1)
        bl_ds.addLayout(row_mode)

        row_n_rules = QHBoxLayout()
        row_n_rules.addWidget(QLabel("Panel Rules:"))
        self.edit_nimbus_rules = QLineEdit()
        self.edit_nimbus_rules.setPlaceholderText(
            "Optional YAML / Excel / CSV (e.g. prior_marker_info.xlsx)"
        )
        row_n_rules.addWidget(self.edit_nimbus_rules, 1)
        self.btn_nimbus_load_rules = QPushButton("Load Rules")
        self.btn_nimbus_load_rules.setMinimumHeight(28)
        self.btn_nimbus_load_rules.clicked.connect(self._browse_astir_yaml)
        row_n_rules.addWidget(self.btn_nimbus_load_rules)
        bl_ds.addLayout(row_n_rules)

        row_k = QHBoxLayout()
        row_k.addWidget(QLabel("Number of Clusters:"))
        self.spin_nimbus_clusters = QSpinBox()
        self.spin_nimbus_clusters.setRange(2, 60)
        self.spin_nimbus_clusters.setValue(12)
        row_k.addWidget(self.spin_nimbus_clusters)

        row_k.addWidget(QLabel("Output Phenotype Column:"))
        self.txt_nimbus_col = QLineEdit("Nimbus_CellType")
        row_k.addWidget(self.txt_nimbus_col)
        bl_ds.addLayout(row_k)

        layout.addWidget(box_ds)

        box_exec, bl_exec = create_section_card(
            "Execution & Pipeline Status",
            margins=(10, 6, 10, 10),
            spacing=8,
        )

        self.btn_run_nimbus = QPushButton("Run Nimbus Phenotyper")
        self.btn_run_nimbus.setStyleSheet(BUTTON_CTA)
        self.btn_run_nimbus.setMinimumHeight(28)
        self.btn_run_nimbus.clicked.connect(self._run_nimbus)
        bl_exec.addWidget(self.btn_run_nimbus)

        self.lbl_nimbus_status = QLabel(
            "Status: Ready for Nimbus zero-shot positivity inference."
        )
        self.lbl_nimbus_status.setWordWrap(True)
        style_section_header(self.lbl_nimbus_status, subtitle=True)
        bl_exec.addWidget(self.lbl_nimbus_status)

        layout.addWidget(box_exec)
        layout.addStretch(1)

        self._on_nimbus_mode_changed()

        scroll.setWidget(content)
        panel = QWidget()
        panel.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        p_lyt = QVBoxLayout(panel)
        p_lyt.setContentsMargins(0, 0, 0, 0)
        p_lyt.addWidget(scroll)
        return panel

    def _build_hitl_ensemble_panel(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        content = QWidget()
        content.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.MinimumExpanding)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)

        # Card 1: Studio & Prior Setup
        box_prior, bl_prior = create_section_card(
            "HITL Ensemble Phenotyping",
            "Self-calibrating active-learning phenotyping and IRIS canvas review.",
            margins=(10, 6, 10, 10),
            spacing=6,
        )

        self.lbl_hitl_prior_status = QLabel(
            "Prior: Auto-populate from Manual Gating or load a prior file."
        )
        self.lbl_hitl_prior_status.setWordWrap(True)
        self.lbl_hitl_prior_status.setStyleSheet(f"color: {COLOR_INFO}; font-size: 11px;")
        bl_prior.addWidget(self.lbl_hitl_prior_status)

        row_prior_btns = QHBoxLayout()
        row_prior_btns.setSpacing(6)
        self.btn_hitl_load_prior = QPushButton("Load Prior")
        self.btn_hitl_load_prior.setMinimumHeight(28)
        self.btn_hitl_load_prior.clicked.connect(self._browse_and_load_hitl_prior)
        row_prior_btns.addWidget(self.btn_hitl_load_prior)

        self.btn_hitl_seed_gating = QPushButton("Populate from Gating")
        self.btn_hitl_seed_gating.setMinimumHeight(28)
        self.btn_hitl_seed_gating.clicked.connect(self._seed_hitl_prior_from_gating)
        row_prior_btns.addWidget(self.btn_hitl_seed_gating)
        bl_prior.addLayout(row_prior_btns)

        row_hitl_col = QHBoxLayout()
        row_hitl_col.addWidget(QLabel("Output Phenotype Column:"))
        self.txt_hitl_col = QLineEdit("HITL_Ensemble_CellType")
        row_hitl_col.addWidget(self.txt_hitl_col, 1)
        bl_prior.addLayout(row_hitl_col)

        self.chk_hitl_morph = QCheckBox("Include Morphology (Area/Shape)")
        self.chk_hitl_morph.setChecked(True)
        bl_prior.addWidget(self.chk_hitl_morph)

        self.chk_hitl_eb = QCheckBox("Empirical-Bayes Core Alignment")
        self.chk_hitl_eb.setChecked(True)
        bl_prior.addWidget(self.chk_hitl_eb)

        self.btn_open_hitl_studio = QPushButton("Open Phenotyping Studio")
        self.btn_open_hitl_studio.setStyleSheet(POPOUT_BUTTON_STYLE)
        self.btn_open_hitl_studio.setMinimumHeight(28)
        self.btn_open_hitl_studio.clicked.connect(
            lambda _checked=False: self.open_ensemble_studio_dialog()
        )
        bl_prior.addWidget(self.btn_open_hitl_studio)

        layout.addWidget(box_prior)

        # Card 2: Quick Stage 1-3 Pipeline
        box_exec, bl_exec = create_section_card(
            "Quick Pipeline (Stages 1-3)",
            margins=(10, 6, 10, 10),
            spacing=6,
        )

        row_mode = QHBoxLayout()
        row_mode.addWidget(QLabel("Mode:"))
        self.combo_hitl_mode = QComboBox()
        self.combo_hitl_mode.addItems([
            "Optuna Bayesian HPO",
            "Fast Calibrated Preset",
            "Load Saved Model Bundle",
        ])
        self.combo_hitl_mode.setCurrentText("Optuna Bayesian HPO")
        self.combo_hitl_mode.currentIndexChanged.connect(self._on_hitl_mode_changed)
        row_mode.addWidget(self.combo_hitl_mode, 1)
        bl_exec.addLayout(row_mode)

        row_bundle = QHBoxLayout()
        row_bundle.addWidget(QLabel("Bundle:"))
        self.edit_hitl_bundle = QLineEdit()
        self.edit_hitl_bundle.setPlaceholderText("Saved HITL ensemble model directory")
        row_bundle.addWidget(self.edit_hitl_bundle, 1)
        self.btn_hitl_browse_bundle = QPushButton("Browse")
        self.btn_hitl_browse_bundle.setMinimumHeight(28)
        self.btn_hitl_browse_bundle.clicked.connect(self._browse_hitl_bundle)
        row_bundle.addWidget(self.btn_hitl_browse_bundle)
        bl_exec.addLayout(row_bundle)

        self.btn_run_hitl = QPushButton("Run Pipeline")
        self.btn_run_hitl.setStyleSheet(BUTTON_CTA)
        self.btn_run_hitl.setMinimumHeight(28)
        self.btn_run_hitl.clicked.connect(self._run_hitl_quick_pipeline)
        bl_exec.addWidget(self.btn_run_hitl)

        self.lbl_hitl_status = QLabel("Status: Idle. Populate prior or open Studio.")
        self.lbl_hitl_status.setWordWrap(True)
        style_section_header(self.lbl_hitl_status, subtitle=True)
        bl_exec.addWidget(self.lbl_hitl_status)

        layout.addWidget(box_exec)

        # Card 3: IRIS Canvas Patch Review (synced two-way with Studio)
        box_queue, bl_queue = create_section_card(
            "IRIS Canvas Patch Review",
            margins=(10, 6, 10, 10),
            spacing=6,
        )

        self.lbl_hitl_queue_summary = QLabel(
            "Round 0 | High-Confidence: 0 | HIGH: 0 | Pending LOW: 0 | Verified: 0"
        )
        self.lbl_hitl_queue_summary.setWordWrap(True)
        self.lbl_hitl_queue_summary.setStyleSheet("color: #CFD8DC; font-size: 11px;")
        bl_queue.addWidget(self.lbl_hitl_queue_summary)

        # Row 1: Canvas grid mode + Show on Canvas / Exit Grid
        row_canvas = QHBoxLayout()
        row_canvas.setSpacing(4)
        row_canvas.addWidget(QLabel("Canvas:"))
        self.combo_dock_grid_mode = QComboBox()
        self.combo_dock_grid_mode.addItems([
            "Selected Cluster",
            "Marker Split",
        ])
        self.combo_dock_grid_mode.currentTextChanged.connect(
            self._on_dock_grid_mode_changed
        )
        row_canvas.addWidget(self.combo_dock_grid_mode, 1)

        self.btn_dock_show_grid = QPushButton("Show on Canvas")
        self.btn_dock_show_grid.setStyleSheet(BUTTON_PRIMARY)
        self.btn_dock_show_grid.setMinimumHeight(26)
        self.btn_dock_show_grid.clicked.connect(self._on_dock_show_grid_clicked)
        row_canvas.addWidget(self.btn_dock_show_grid)

        self.btn_dock_exit_grid = QPushButton("Exit Grid")
        self.btn_dock_exit_grid.setStyleSheet(BUTTON_SECONDARY)
        self.btn_dock_exit_grid.setMinimumHeight(26)
        self.btn_dock_exit_grid.clicked.connect(self._on_dock_exit_grid_clicked)
        row_canvas.addWidget(self.btn_dock_exit_grid)
        bl_queue.addLayout(row_canvas)

        # Row 2: Fit Grid + Rows x Cols + Focus Channels
        row_grid_tools = QHBoxLayout()
        row_grid_tools.setSpacing(4)
        self.btn_hitl_dock_fit_grid = QPushButton("Fit Grid")
        self.btn_hitl_dock_fit_grid.setStyleSheet(BUTTON_SECONDARY)
        self.btn_hitl_dock_fit_grid.setMinimumHeight(26)
        self.btn_hitl_dock_fit_grid.setToolTip("Fit the active patch grid to the IRIS canvas")
        self.btn_hitl_dock_fit_grid.clicked.connect(self._on_dock_fit_grid_clicked)
        row_grid_tools.addWidget(self.btn_hitl_dock_fit_grid)

        row_grid_tools.addWidget(QLabel("Grid:"))
        self.spin_hitl_dock_rows = QSpinBox()
        self.spin_hitl_dock_rows.setRange(1, 8)
        self.spin_hitl_dock_rows.setValue(4)
        self.spin_hitl_dock_rows.setMinimumWidth(44)
        self.spin_hitl_dock_rows.setMaximumWidth(54)
        self.spin_hitl_dock_rows.setToolTip("Patch grid rows (1-8)")
        self.spin_hitl_dock_rows.valueChanged.connect(self._on_dock_grid_dims_changed)
        row_grid_tools.addWidget(self.spin_hitl_dock_rows)

        row_grid_tools.addWidget(QLabel("x"))
        self.spin_hitl_dock_cols = QSpinBox()
        self.spin_hitl_dock_cols.setRange(1, 10)
        self.spin_hitl_dock_cols.setValue(4)
        self.spin_hitl_dock_cols.setMinimumWidth(44)
        self.spin_hitl_dock_cols.setMaximumWidth(54)
        self.spin_hitl_dock_cols.setToolTip("Patch grid columns (1-10)")
        self.spin_hitl_dock_cols.valueChanged.connect(self._on_dock_grid_dims_changed)
        row_grid_tools.addWidget(self.spin_hitl_dock_cols)

        self.btn_hitl_dock_focus_channels = QPushButton("Focus Channels")
        self.btn_hitl_dock_focus_channels.setStyleSheet(BUTTON_SECONDARY)
        self.btn_hitl_dock_focus_channels.setMinimumHeight(26)
        self.btn_hitl_dock_focus_channels.setToolTip(
            "Focus Napari channels on defining markers for the active cluster"
        )
        self.btn_hitl_dock_focus_channels.clicked.connect(self._on_dock_focus_channels_clicked)
        row_grid_tools.addWidget(self.btn_hitl_dock_focus_channels)
        row_grid_tools.addStretch(1)
        bl_queue.addLayout(row_grid_tools)

        # Row 3: Dual contour widths
        row_canvas_tools = QHBoxLayout()
        row_canvas_tools.setSpacing(4)
        row_canvas_tools.addWidget(QLabel("Target W:"))
        self.spin_hitl_dock_target_w = QDoubleSpinBox()
        self.spin_hitl_dock_target_w.setRange(0.0, 8.0)
        self.spin_hitl_dock_target_w.setSingleStep(0.5)
        self.spin_hitl_dock_target_w.setDecimals(1)
        self.spin_hitl_dock_target_w.setValue(2.0)
        self.spin_hitl_dock_target_w.setMinimumWidth(52)
        self.spin_hitl_dock_target_w.setMaximumWidth(64)
        self.spin_hitl_dock_target_w.setToolTip("Target cell contour line width")
        self.spin_hitl_dock_target_w.valueChanged.connect(self._on_dock_contour_widths_changed)
        row_canvas_tools.addWidget(self.spin_hitl_dock_target_w)

        row_canvas_tools.addWidget(QLabel("Neighbor W:"))
        self.spin_hitl_dock_neighbor_w = QDoubleSpinBox()
        self.spin_hitl_dock_neighbor_w.setRange(0.0, 6.0)
        self.spin_hitl_dock_neighbor_w.setSingleStep(0.5)
        self.spin_hitl_dock_neighbor_w.setDecimals(1)
        self.spin_hitl_dock_neighbor_w.setValue(1.2)
        self.spin_hitl_dock_neighbor_w.setMinimumWidth(52)
        self.spin_hitl_dock_neighbor_w.setMaximumWidth(64)
        self.spin_hitl_dock_neighbor_w.setToolTip("Neighbor cell contour line width")
        self.spin_hitl_dock_neighbor_w.valueChanged.connect(self._on_dock_contour_widths_changed)
        row_canvas_tools.addWidget(self.spin_hitl_dock_neighbor_w)
        row_canvas_tools.addStretch(1)
        bl_queue.addLayout(row_canvas_tools)

        # Row 4: Compartment contour styles (Nuc & Cyto)
        row_contour_styles = QHBoxLayout()
        row_contour_styles.setSpacing(4)
        row_contour_styles.addWidget(QLabel("Nuc:"))
        self.combo_hitl_dock_nuc_style = QComboBox()
        self.combo_hitl_dock_nuc_style.addItems(["Solid", "Dashed", "Dotted", "Hidden"])
        self.combo_hitl_dock_nuc_style.setCurrentText("Solid")
        self.combo_hitl_dock_nuc_style.setToolTip("Nuclear compartment contour style")
        self.combo_hitl_dock_nuc_style.currentTextChanged.connect(
            self._on_dock_contour_styles_changed
        )
        row_contour_styles.addWidget(self.combo_hitl_dock_nuc_style, 1)

        row_contour_styles.addWidget(QLabel("Cyto:"))
        self.combo_hitl_dock_cyto_style = QComboBox()
        self.combo_hitl_dock_cyto_style.addItems(["Solid", "Dashed", "Dotted", "Hidden"])
        self.combo_hitl_dock_cyto_style.setCurrentText("Dashed")
        self.combo_hitl_dock_cyto_style.setToolTip("Cytoplasm / whole-cell contour style")
        self.combo_hitl_dock_cyto_style.currentTextChanged.connect(
            self._on_dock_contour_styles_changed
        )
        row_contour_styles.addWidget(self.combo_hitl_dock_cyto_style, 1)
        bl_queue.addLayout(row_contour_styles)

        # Row 3: Queue & canvas navigation
        row_nav = QHBoxLayout()
        row_nav.setSpacing(4)
        self.btn_dock_prev = QPushButton("< Prev")
        self.btn_dock_prev.setStyleSheet(BUTTON_SECONDARY)
        self.btn_dock_prev.setMinimumHeight(26)
        self.btn_dock_prev.clicked.connect(
            lambda _checked=False: self._on_dock_step_queue(-1)
        )
        row_nav.addWidget(self.btn_dock_prev)

        self.lbl_dock_review_target = QLabel("No active review queue")
        self.lbl_dock_review_target.setWordWrap(True)
        self.lbl_dock_review_target.setStyleSheet("color: #CFD8DC; font-size: 11px;")
        row_nav.addWidget(self.lbl_dock_review_target, 1)

        self.btn_dock_next = QPushButton("Next >")
        self.btn_dock_next.setStyleSheet(BUTTON_SECONDARY)
        self.btn_dock_next.setMinimumHeight(26)
        self.btn_dock_next.clicked.connect(
            lambda _checked=False: self._on_dock_step_queue(1)
        )
        row_nav.addWidget(self.btn_dock_next)
        bl_queue.addLayout(row_nav)

        # Row 3: Quick adjudication actions
        row_adj = QHBoxLayout()
        row_adj.setSpacing(4)
        self.btn_dock_accept = QPushButton("Accept")
        self.btn_dock_accept.setStyleSheet(BUTTON_CTA)
        self.btn_dock_accept.setMinimumHeight(26)
        self.btn_dock_accept.setToolTip("Accept ensemble candidate label")
        self.btn_dock_accept.clicked.connect(
            lambda _checked=False: self._on_dock_adjudicate("accept")
        )
        row_adj.addWidget(self.btn_dock_accept, 1)

        self.btn_dock_runner_up = QPushButton("Runner-Up")
        self.btn_dock_runner_up.setStyleSheet(BUTTON_PRIMARY)
        self.btn_dock_runner_up.setMinimumHeight(26)
        self.btn_dock_runner_up.setToolTip("Assign runner-up candidate label")
        self.btn_dock_runner_up.clicked.connect(
            lambda _checked=False: self._on_dock_adjudicate("runner_up")
        )
        row_adj.addWidget(self.btn_dock_runner_up, 1)

        self.btn_dock_unassigned = QPushButton("Unassigned")
        self.btn_dock_unassigned.setStyleSheet(BUTTON_DANGER)
        self.btn_dock_unassigned.setMinimumHeight(26)
        self.btn_dock_unassigned.clicked.connect(
            lambda _checked=False: self._on_dock_adjudicate("unassigned")
        )
        row_adj.addWidget(self.btn_dock_unassigned, 1)
        bl_queue.addLayout(row_adj)

        # Row 4: Editable custom phenotype + Assign + Retrain
        row_custom = QHBoxLayout()
        row_custom.setSpacing(4)
        self.combo_dock_phenotype = QComboBox()
        self.combo_dock_phenotype.setEditable(True)
        self.combo_dock_phenotype.setInsertPolicy(QComboBox.NoInsert)
        if self.combo_dock_phenotype.lineEdit() is not None:
            self.combo_dock_phenotype.lineEdit().setPlaceholderText("Phenotype label")
        row_custom.addWidget(self.combo_dock_phenotype, 1)

        self.btn_dock_assign = QPushButton("Assign")
        self.btn_dock_assign.setStyleSheet(BUTTON_SECONDARY)
        self.btn_dock_assign.setMinimumHeight(26)
        self.btn_dock_assign.clicked.connect(self._on_dock_assign_custom)
        row_custom.addWidget(self.btn_dock_assign)

        self.btn_dock_retrain = QPushButton("Retrain")
        self.btn_dock_retrain.setStyleSheet(BUTTON_PRIMARY)
        self.btn_dock_retrain.setMinimumHeight(26)
        self.btn_dock_retrain.clicked.connect(self._on_dock_retrain_clicked)
        row_custom.addWidget(self.btn_dock_retrain)
        bl_queue.addLayout(row_custom)

        self.btn_hitl_review_queue = QPushButton("Open Review in Studio")
        self.btn_hitl_review_queue.setStyleSheet(POPOUT_BUTTON_STYLE)
        self.btn_hitl_review_queue.setMinimumHeight(28)
        self.btn_hitl_review_queue.clicked.connect(
            lambda _checked=False: self.open_ensemble_studio_dialog(stage_index=3)
        )
        bl_queue.addWidget(self.btn_hitl_review_queue)

        layout.addWidget(box_queue)
        layout.addStretch(1)

        self._on_hitl_mode_changed()
        self._on_studio_review_state_changed({})

        scroll.setWidget(content)
        panel = QWidget()
        panel.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        p_lyt = QVBoxLayout(panel)
        p_lyt.setContentsMargins(0, 0, 0, 0)
        p_lyt.addWidget(scroll)
        return panel

    def _get_or_create_ensemble_studio(self) -> Any:
        is_new = self.ensemble_studio_dialog is None
        return self._ensure_ensemble_studio_dialog(refresh=is_new)

    @staticmethod
    def _sanitize_dock_target_text(text: str) -> str:
        """Strip legacy Bio- prefix (keeping 001) and internal MC-xxx / Cxxxx IDs."""
        cleaned = re.sub(r"\bBio-(?=\d)", "", str(text or ""), flags=re.IGNORECASE)
        cleaned = re.sub(r"\bMC-\d+\b\s*[:|\-]?\s*", "", cleaned)
        cleaned = re.sub(r"\bC\d{3,}\b\s*[:|\-]?\s*", "", cleaned)
        return re.sub(r"\s{2,}", " ", cleaned).strip(" |:-")

    @staticmethod
    def _shorten_dock_label(label: str, max_len: int = 16) -> str:
        """Shorten a phenotype label for compact docked buttons without ellipsis."""
        clean = str(label or "").strip()
        if len(clean) <= max_len:
            return clean
        return clean[:max_len].rstrip(" .:-/")

    @classmethod
    def _format_dock_target_label(cls, data: Dict[str, Any]) -> str:
        """Build clean biological cluster / top-2 / canvas navigation text."""
        has_queue = bool(data.get("has_queue", False))
        grid_active = bool(data.get("grid_active", False))
        display_name = cls._sanitize_dock_target_text(str(data.get("display_name", "") or ""))
        top2_summary = cls._sanitize_dock_target_text(str(data.get("top2_summary", "") or ""))
        marker_sig = cls._sanitize_dock_target_text(str(data.get("marker_signature", "") or ""))
        target_summary = cls._sanitize_dock_target_text(str(data.get("target_summary", "") or ""))
        canvas_nav = cls._sanitize_dock_target_text(str(data.get("canvas_nav_text", "") or ""))
        page_info = cls._sanitize_dock_target_text(str(data.get("page_info", "") or ""))

        if display_name:
            if top2_summary and top2_summary not in display_name:
                header_txt = f"{display_name} | {top2_summary}"
            else:
                header_txt = display_name
        elif marker_sig and top2_summary:
            header_txt = f"{marker_sig} | {top2_summary}"
        elif top2_summary:
            header_txt = top2_summary
        else:
            header_txt = target_summary

        nav_txt = canvas_nav or page_info
        if header_txt:
            if nav_txt and nav_txt not in header_txt:
                return f"{header_txt}\n{nav_txt}"
            return header_txt
        if has_queue or grid_active:
            return nav_txt or "Review queue ready"
        return "No active review queue"

    def _on_studio_review_state_changed(self, payload: Optional[Dict[str, Any]]) -> None:
        """Sync docked IRIS Canvas Patch Review controls from Studio state snapshot."""
        if not hasattr(self, "lbl_dock_review_target"):
            return
        if payload is None:
            data: Dict[str, Any] = {}
        elif isinstance(payload, dict):
            data = dict(payload)
        else:
            try:
                data = dict(payload)
            except (TypeError, ValueError):
                data = {}
        has_queue = bool(data.get("has_queue", False))
        grid_active = bool(data.get("grid_active", False))
        grid_mode = str(data.get("grid_mode", "") or "").strip()
        candidate_label = str(data.get("candidate_label", "") or "").strip()
        runner_up_label = str(data.get("runner_up_label", "") or "").strip()
        phenotypes = [
            str(p).strip() for p in (data.get("phenotypes") or []) if str(p).strip()
        ]
        n_verified = int(data.get("n_verified", 0) or 0)

        self._syncing_dock_review = True
        try:
            if grid_mode and self.combo_dock_grid_mode.findText(grid_mode) >= 0:
                self.combo_dock_grid_mode.blockSignals(True)
                try:
                    self.combo_dock_grid_mode.setCurrentText(grid_mode)
                finally:
                    self.combo_dock_grid_mode.blockSignals(False)

            self.lbl_dock_review_target.setText(self._format_dock_target_label(data))

            for attr_name, key in (
                ("spin_hitl_dock_rows", "grid_rows"),
                ("spin_hitl_dock_cols", "grid_cols"),
            ):
                spin_i = getattr(self, attr_name, None)
                if spin_i is not None and key in data and data[key] is not None:
                    spin_i.blockSignals(True)
                    try:
                        val_i = int(data[key])
                        val_i = max(spin_i.minimum(), min(spin_i.maximum(), val_i))
                        if spin_i.value() != val_i:
                            spin_i.setValue(val_i)
                    except (TypeError, ValueError):
                        pass
                    finally:
                        spin_i.blockSignals(False)

            for attr_name, key in (
                ("combo_hitl_dock_nuc_style", "nuclear_contour_style"),
                ("combo_hitl_dock_cyto_style", "cyto_contour_style"),
            ):
                combo_s = getattr(self, attr_name, None)
                style_val = str(data.get(key, "") or "").strip()
                if combo_s is not None and style_val:
                    idx_s = combo_s.findText(style_val, Qt.MatchFixedString)
                    if idx_s >= 0:
                        combo_s.blockSignals(True)
                        try:
                            if combo_s.currentIndex() != idx_s:
                                combo_s.setCurrentIndex(idx_s)
                        finally:
                            combo_s.blockSignals(False)

            for attr_name, key in (
                ("spin_hitl_dock_target_w", "target_contour_width"),
                ("spin_hitl_dock_neighbor_w", "neighbor_contour_width"),
            ):
                spin = getattr(self, attr_name, None)
                if spin is not None and key in data and data[key] is not None:
                    spin.blockSignals(True)
                    try:
                        val = float(data[key])
                        if abs(spin.value() - val) > 1e-6:
                            spin.setValue(val)
                    except (TypeError, ValueError):
                        pass
                    finally:
                        spin.blockSignals(False)

            prev_text = self.combo_dock_phenotype.currentText().strip()
            self.combo_dock_phenotype.blockSignals(True)
            try:
                self.combo_dock_phenotype.clear()
                if phenotypes:
                    self.combo_dock_phenotype.addItems(list(dict.fromkeys(phenotypes)))
                if candidate_label and self.combo_dock_phenotype.findText(candidate_label) >= 0:
                    self.combo_dock_phenotype.setCurrentText(candidate_label)
                elif prev_text and (
                    self.combo_dock_phenotype.findText(prev_text) >= 0 or not phenotypes
                ):
                    self.combo_dock_phenotype.setEditText(prev_text)
                elif phenotypes:
                    self.combo_dock_phenotype.setCurrentIndex(0)
            finally:
                self.combo_dock_phenotype.blockSignals(False)

            cand_clean = (
                candidate_label
                if candidate_label.lower() not in ("", "none", "nan")
                else ""
            )
            rup_clean = (
                runner_up_label
                if runner_up_label.lower() not in ("", "none", "nan")
                else ""
            )
            if has_queue and cand_clean:
                self.btn_dock_accept.setText(f"Accept: {self._shorten_dock_label(cand_clean)}")
                self.btn_dock_accept.setToolTip(f"Accept ensemble candidate: {cand_clean}")
            else:
                self.btn_dock_accept.setText("Accept")
                self.btn_dock_accept.setToolTip("Accept ensemble candidate label")

            if has_queue and rup_clean and rup_clean != cand_clean:
                self.btn_dock_runner_up.setText(
                    f"Runner-Up: {self._shorten_dock_label(rup_clean)}"
                )
                self.btn_dock_runner_up.setToolTip(f"Assign runner-up label: {rup_clean}")
            else:
                self.btn_dock_runner_up.setText("Runner-Up")
                self.btn_dock_runner_up.setToolTip("Assign runner-up candidate label")

            self.btn_dock_show_grid.setEnabled(has_queue)
            self.btn_dock_exit_grid.setEnabled(grid_active)
            if hasattr(self, "btn_hitl_dock_fit_grid"):
                self.btn_hitl_dock_fit_grid.setEnabled(grid_active)
            self.btn_dock_prev.setEnabled(has_queue or grid_active)
            self.btn_dock_next.setEnabled(has_queue or grid_active)
            self.btn_dock_accept.setEnabled(has_queue)
            self.btn_dock_runner_up.setEnabled(has_queue)
            self.btn_dock_unassigned.setEnabled(has_queue)
            self.combo_dock_phenotype.setEnabled(has_queue)
            self.btn_dock_assign.setEnabled(has_queue)
            self.btn_dock_retrain.setEnabled(has_queue or n_verified > 0)
        finally:
            self._syncing_dock_review = False

        if self.ensemble_studio_dialog is not None and hasattr(
            self.ensemble_studio_dialog, "get_session_summary"
        ):
            self._sync_hitl_telemetry_from_dialog(self.ensemble_studio_dialog)

    def _on_dock_grid_mode_changed(self, mode_text: str) -> None:
        if self._syncing_dock_review:
            return
        dlg = self.ensemble_studio_dialog
        if dlg is None:
            return
        combo = getattr(dlg, "combo_canvas_grid_mode", None)
        if combo is not None and combo.findText(mode_text) >= 0:
            combo.blockSignals(True)
            combo.setCurrentText(mode_text)
            combo.blockSignals(False)
        ctrl = getattr(dlg, "canvas_grid_ctrl", None)
        if ctrl is not None and getattr(ctrl, "is_active", False) and hasattr(
            dlg, "show_on_iris_canvas"
        ):
            dlg.show_on_iris_canvas(grid_mode=mode_text)

    def _on_dock_show_grid_clicked(self) -> None:
        was_none = self.ensemble_studio_dialog is None
        pre_rows = (
            int(self.spin_hitl_dock_rows.value())
            if hasattr(self, "spin_hitl_dock_rows")
            else 4
        )
        pre_cols = (
            int(self.spin_hitl_dock_cols.value())
            if hasattr(self, "spin_hitl_dock_cols")
            else 4
        )
        pre_nuc = (
            self.combo_hitl_dock_nuc_style.currentText()
            if hasattr(self, "combo_hitl_dock_nuc_style")
            else "Solid"
        )
        pre_cyto = (
            self.combo_hitl_dock_cyto_style.currentText()
            if hasattr(self, "combo_hitl_dock_cyto_style")
            else "Dashed"
        )
        dlg = self._get_or_create_ensemble_studio()
        if was_none:
            if (pre_rows, pre_cols) != (4, 4) and hasattr(dlg, "set_grid_dimensions"):
                dlg.set_grid_dimensions(pre_rows, pre_cols)
            if (pre_nuc, pre_cyto) != ("Solid", "Dashed") and hasattr(
                dlg, "set_compartment_contour_styles"
            ):
                dlg.set_compartment_contour_styles(pre_nuc, pre_cyto)
        if hasattr(dlg, "show_on_iris_canvas"):
            dlg.show_on_iris_canvas(grid_mode=self.combo_dock_grid_mode.currentText())
        if hasattr(dlg, "get_review_state_snapshot"):
            self._on_studio_review_state_changed(dlg.get_review_state_snapshot())

    def _on_dock_exit_grid_clicked(self) -> None:
        dlg = self._get_or_create_ensemble_studio()
        if hasattr(dlg, "exit_iris_canvas_grid"):
            dlg.exit_iris_canvas_grid()
        if hasattr(dlg, "get_review_state_snapshot"):
            self._on_studio_review_state_changed(dlg.get_review_state_snapshot())

    def _on_dock_fit_grid_clicked(self) -> None:
        dlg = self._get_or_create_ensemble_studio()
        if hasattr(dlg, "fit_canvas_grid"):
            dlg.fit_canvas_grid()
        else:
            ctrl = getattr(dlg, "canvas_grid_ctrl", None)
            if ctrl is not None and hasattr(ctrl, "fit_to_grid"):
                ctrl.fit_to_grid()
        if hasattr(dlg, "get_review_state_snapshot"):
            self._on_studio_review_state_changed(dlg.get_review_state_snapshot())

    def _on_dock_grid_dims_changed(self, *_args: Any) -> None:
        if getattr(self, "_syncing_dock_review", False):
            return
        dlg = self.ensemble_studio_dialog
        if dlg is None:
            return
        rows = int(self.spin_hitl_dock_rows.value())
        cols = int(self.spin_hitl_dock_cols.value())
        if hasattr(dlg, "set_grid_dimensions"):
            dlg.set_grid_dimensions(rows, cols)

    def _on_dock_contour_styles_changed(self, *_args: Any) -> None:
        if getattr(self, "_syncing_dock_review", False):
            return
        dlg = self.ensemble_studio_dialog
        if dlg is None:
            return
        nuc_style = self.combo_hitl_dock_nuc_style.currentText()
        cyto_style = self.combo_hitl_dock_cyto_style.currentText()
        if hasattr(dlg, "set_compartment_contour_styles"):
            dlg.set_compartment_contour_styles(nuc_style, cyto_style)

    def _on_dock_focus_channels_clicked(self) -> None:
        dlg = self._get_or_create_ensemble_studio()
        if hasattr(dlg, "focus_defining_channels"):
            dlg.focus_defining_channels()
        if hasattr(dlg, "get_review_state_snapshot"):
            self._on_studio_review_state_changed(dlg.get_review_state_snapshot())

    def _on_dock_contour_widths_changed(self, *_args: Any) -> None:
        if getattr(self, "_syncing_dock_review", False):
            return
        dlg = self.ensemble_studio_dialog
        if dlg is None:
            return
        target_w = float(self.spin_hitl_dock_target_w.value())
        neighbor_w = float(self.spin_hitl_dock_neighbor_w.value())
        if hasattr(dlg, "set_dual_contour_widths"):
            dlg.set_dual_contour_widths(target_w, neighbor_w)

    def _on_hitl_dock_step_cluster(self, delta: int) -> None:
        dlg = self._get_or_create_ensemble_studio()
        if hasattr(dlg, "step_review_queue"):
            dlg.step_review_queue(int(delta))
        if hasattr(dlg, "get_review_state_snapshot"):
            self._on_studio_review_state_changed(dlg.get_review_state_snapshot())

    def _on_dock_step_queue(self, delta: int) -> None:
        dlg = self._get_or_create_ensemble_studio()
        ctrl = getattr(dlg, "canvas_grid_ctrl", None)
        if ctrl is not None and getattr(ctrl, "is_active", False):
            stepped = False
            if delta < 0 and hasattr(dlg, "step_canvas_prev"):
                dlg.step_canvas_prev()
                stepped = True
            elif delta > 0 and hasattr(dlg, "step_canvas_next"):
                dlg.step_canvas_next()
                stepped = True
            if stepped:
                if hasattr(dlg, "get_review_state_snapshot"):
                    self._on_studio_review_state_changed(dlg.get_review_state_snapshot())
                return
        self._on_hitl_dock_step_cluster(delta)

    def _on_dock_adjudicate(self, action: str, custom_label: str = "") -> None:
        dlg = self._get_or_create_ensemble_studio()
        if hasattr(dlg, "adjudicate_from_dock"):
            if action == "custom":
                dlg.adjudicate_from_dock("custom", custom_label)
            else:
                dlg.adjudicate_from_dock(action)
        if hasattr(dlg, "get_review_state_snapshot"):
            self._on_studio_review_state_changed(dlg.get_review_state_snapshot())

    def _on_dock_assign_custom(self) -> None:
        label = self.combo_dock_phenotype.currentText().strip()
        if not label:
            return
        self._on_dock_adjudicate("custom", label)

    def _on_dock_retrain_clicked(self) -> None:
        dlg = self._get_or_create_ensemble_studio()
        if hasattr(dlg, "trigger_retrain_from_dock"):
            dlg.trigger_retrain_from_dock(dry_run=False)
        if hasattr(dlg, "get_review_state_snapshot"):
            self._on_studio_review_state_changed(dlg.get_review_state_snapshot())

    def _on_hitl_mode_changed(self) -> None:
        if not hasattr(self, "combo_hitl_mode"):
            return
        is_bundle = self.combo_hitl_mode.currentText() == "Load Saved Model Bundle"
        self.edit_hitl_bundle.setEnabled(is_bundle)
        self.btn_hitl_browse_bundle.setEnabled(is_bundle)

    def _browse_and_load_hitl_prior(self) -> None:
        filepath, _ = QFileDialog.getOpenFileName(
            self,
            "Select Prior Marker Matrix",
            "",
            "Prior Matrix (*.xlsx *.xls *.csv *.tsv *.txt);;All Files (*)",
        )
        if not filepath:
            return
        try:
            dlg = self._ensure_ensemble_studio_dialog(refresh=True)
            dlg.load_prior_file(filepath)
            summary = dlg.get_session_summary() if hasattr(dlg, "get_session_summary") else {}
            n_types = summary.get(
                "n_phenotypes",
                summary.get("n_cell_types", summary.get("n_prior_types", "?")),
            )
            n_markers = summary.get(
                "n_phenotyping_markers",
                summary.get("n_markers", summary.get("n_prior_markers", "?")),
            )
            self.lbl_hitl_prior_status.setText(
                f"Prior: {Path(filepath).name} ({n_types} types, {n_markers} markers)"
            )
            self.lbl_hitl_prior_status.setStyleSheet(
                f"color: {CONFIDENCE_HIGH_COLOR}; font-size: 11px;"
            )
            self._sync_hitl_telemetry_from_dialog(dlg)
            iris_log(
                "IRIS-Phenotyper",
                "HITL Ensemble",
                f"Loaded prior marker matrix from {filepath}.",
            )
        except Exception as exc:
            self.lbl_hitl_prior_status.setText(f"Prior load failed: {str(exc)[:60]}")
            self.lbl_hitl_prior_status.setStyleSheet(f"color: {COLOR_DANGER}; font-size: 11px;")

    def _seed_hitl_prior_from_gating(self) -> None:
        try:
            dlg = self._ensure_ensemble_studio_dialog(refresh=True)
            dlg.seed_prior_from_gating()
            summary = dlg.get_session_summary() if hasattr(dlg, "get_session_summary") else {}
            n_types = summary.get(
                "n_phenotypes",
                summary.get("n_cell_types", summary.get("n_prior_types", "?")),
            )
            n_markers = summary.get(
                "n_phenotyping_markers",
                summary.get("n_markers", summary.get("n_prior_markers", "?")),
            )
            self.lbl_hitl_prior_status.setText(
                f"Prior: Populated from Manual Gating ({n_types} types, {n_markers} markers)"
            )
            self.lbl_hitl_prior_status.setStyleSheet(f"color: {COLOR_INFO}; font-size: 11px;")
            self._sync_hitl_telemetry_from_dialog(dlg)
            iris_log(
                "IRIS-Phenotyper",
                "HITL Ensemble",
                "Populated prior marker matrix from Manual Gating rules.",
            )
        except Exception as exc:
            self.lbl_hitl_prior_status.setText(f"Populate gating failed: {str(exc)[:60]}")
            self.lbl_hitl_prior_status.setStyleSheet(f"color: {COLOR_DANGER}; font-size: 11px;")

    def _browse_hitl_bundle(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self,
            "Select Saved HITL Ensemble Model Bundle",
            "",
        )
        if folder:
            self.edit_hitl_bundle.setText(folder)

    def _run_hitl_quick_pipeline(self) -> None:
        raw_df = (
            self.manual_gating.get_active_dataframe()
            if hasattr(self, "manual_gating")
            else None
        )
        if raw_df is None or raw_df.empty:
            self.lbl_hitl_status.setText("No active cell dataframe available.")
            self.lbl_hitl_status.setStyleSheet(f"color: {COLOR_DANGER}; font-size: 11px;")
            return

        row_mask, scoped_df, scope_desc, _resolved = self._resolve_scoped_rows_and_df(raw_df)
        if scoped_df is None or scoped_df.empty or not np.any(row_mask):
            self.lbl_hitl_status.setText(f"No cells match sample scope ({scope_desc}).")
            self.lbl_hitl_status.setStyleSheet(f"color: {COLOR_DANGER}; font-size: 11px;")
            return

        mode_label = self.combo_hitl_mode.currentText()
        bundle_dir: Optional[str] = None
        if mode_label == "Optuna Bayesian HPO":
            mode = "optuna"
        elif mode_label == "Load Saved Model Bundle":
            bundle_dir = self.edit_hitl_bundle.text().strip()
            if not bundle_dir or not Path(bundle_dir).is_dir():
                self.lbl_hitl_status.setText(
                    "Select a valid saved HITL model bundle directory."
                )
                self.lbl_hitl_status.setStyleSheet(f"color: {COLOR_DANGER}; font-size: 11px;")
                return
            mode = "loaded"
        else:
            mode = "fast_preset"

        target_col = self.txt_hitl_col.text().strip() or "HITL_Ensemble_CellType"
        include_morph = bool(self.chk_hitl_morph.isChecked())
        enable_eb = bool(self.chk_hitl_eb.isChecked())

        self.btn_run_hitl.setEnabled(False)
        self.lbl_hitl_status.setText(
            f"Running HITL Ensemble ({mode_label}, scope={scope_desc}) -> '{target_col}'..."
        )
        self.lbl_hitl_status.setStyleSheet(f"color: {COLOR_INFO}; font-size: 11px;")
        iris_log(
            "IRIS-Phenotyper",
            "HITL Ensemble",
            (
                f"Starting quick pipeline (mode={mode}, morph={include_morph}, "
                f"eb={enable_eb}, target='{target_col}', scope={scope_desc}) on {len(scoped_df):,} cells."
            ),
        )
        try:
            dlg = self._ensure_ensemble_studio_dialog(refresh=True)
            dlg.run_quick_pipeline(
                mode=mode,
                target_col=target_col,
                include_morphology=include_morph,
                enable_eb_alignment=enable_eb,
                bundle_dir=bundle_dir,
            )
            self._sync_hitl_telemetry_from_dialog(dlg)
            if hasattr(dlg, "get_review_state_snapshot"):
                self._on_studio_review_state_changed(dlg.get_review_state_snapshot())
        except Exception as exc:
            self.lbl_hitl_status.setText(f"HITL Ensemble error: {str(exc)[:80]}")
            self.lbl_hitl_status.setStyleSheet(f"color: {COLOR_DANGER}; font-size: 11px;")
            iris_log(
                "IRIS-Phenotyper",
                "HITL Ensemble",
                f"Quick pipeline execution error: {exc}",
                level="ERROR",
            )
        finally:
            self.btn_run_hitl.setEnabled(True)

    def _sync_hitl_telemetry_from_dialog(self, dlg: Any) -> None:
        if dlg is None or not hasattr(dlg, "get_session_summary"):
            return
        try:
            summary = dlg.get_session_summary() or {}
        except Exception:
            return
        round_num = int(
            summary.get("round", summary.get("al_round", summary.get("round_num", 0))) or 0
        )
        n_seeds = int(
            summary.get("n_seeds", summary.get("n_high_conf_seeds", summary.get("seeds", 0)))
            or 0
        )
        n_high = int(summary.get("n_high", 0) or 0)
        n_pending_low = int(summary.get("n_pending_low", summary.get("n_low", 0)) or 0)
        if "n_verified" in summary:
            n_verified = int(summary.get("n_verified") or 0)
        else:
            n_verified = int(summary.get("n_human_verified", 0) or 0) + int(
                summary.get("n_verified_unassigned", 0) or 0
            )
        if hasattr(self, "lbl_hitl_queue_summary"):
            self.lbl_hitl_queue_summary.setText(
                f"Round {round_num} | High-Confidence: {n_seeds:,} | HIGH: {n_high:,} | "
                f"Pending LOW: {n_pending_low:,} | Verified: {n_verified:,}"
            )

    def _refresh_hitl_dock_summary_from_df(self, df: Optional[pd.DataFrame]) -> None:
        if df is None or df.empty or not hasattr(self, "lbl_hitl_queue_summary"):
            return
        target_col = (
            self.txt_hitl_col.text().strip()
            if hasattr(self, "txt_hitl_col") and self.txt_hitl_col.text().strip()
            else "HITL_Ensemble_CellType"
        )
        level_col = f"{target_col}_ConfidenceLevel"
        if level_col not in df.columns:
            return
        levels = df[level_col].astype(str)
        n_high = int((levels == "HIGH").sum())
        n_low = int((levels == "LOW").sum())
        n_verified = int(levels.isin(["HUMAN_VERIFIED", "VERIFIED_UNASSIGNED"]).sum())
        round_num = 0
        n_seeds = 0
        if self.ensemble_studio_dialog is not None and hasattr(
            self.ensemble_studio_dialog, "get_session_summary"
        ):
            try:
                s = self.ensemble_studio_dialog.get_session_summary() or {}
                round_num = int(s.get("round", s.get("al_round", s.get("round_num", 0))) or 0)
                n_seeds = int(
                    s.get("n_seeds", s.get("n_high_conf_seeds", s.get("seeds", 0))) or 0
                )
            except Exception:
                pass
        self.lbl_hitl_queue_summary.setText(
            f"Round {round_num} | High-Confidence: {n_seeds:,} | HIGH: {n_high:,} | "
            f"Pending LOW: {n_low:,} | Verified: {n_verified:,}"
        )

    def _on_studio_predictions_applied(self, summary: Dict[str, Any]) -> None:
        if hasattr(self, "btn_run_hitl"):
            self.btn_run_hitl.setEnabled(True)
        if not isinstance(summary, dict):
            return
        target_col = str(summary.get("target_col", "HITL_Ensemble_CellType"))
        n_cells = int(summary.get("n_cells", 0) or 0)
        n_high = int(summary.get("n_high", 0) or 0)
        n_low = int(summary.get("n_low", 0) or 0)
        n_pending_low = int(summary.get("n_pending_low", n_low) or 0)
        if "n_verified" in summary:
            n_verified = int(summary.get("n_verified") or 0)
        else:
            n_verified = int(summary.get("n_human_verified", 0) or 0) + int(
                summary.get("n_verified_unassigned", 0) or 0
            )
        round_num = int(
            summary.get("round", summary.get("al_round", summary.get("round_num", 0))) or 0
        )
        n_seeds = int(
            summary.get("n_seeds", summary.get("n_high_conf_seeds", summary.get("seeds", 0)))
            or 0
        )
        if (round_num == 0 or n_seeds == 0) and self.ensemble_studio_dialog is not None:
            try:
                ds = self.ensemble_studio_dialog.get_session_summary() or {}
                round_num = round_num or int(
                    ds.get("round", ds.get("al_round", ds.get("round_num", 0))) or 0
                )
                n_seeds = n_seeds or int(
                    ds.get("n_seeds", ds.get("n_high_conf_seeds", ds.get("seeds", 0))) or 0
                )
            except Exception:
                pass
        if hasattr(self, "lbl_hitl_status"):
            self.lbl_hitl_status.setText(
                f"HITL Ensemble applied: {n_cells:,} cells -> '{target_col}' "
                f"({n_high:,} HIGH, {n_low:,} LOW)."
            )
            self.lbl_hitl_status.setStyleSheet(
                f"color: {CONFIDENCE_HIGH_COLOR}; font-weight: bold; font-size: 11px;"
            )
        if hasattr(self, "lbl_hitl_queue_summary"):
            self.lbl_hitl_queue_summary.setText(
                f"Round {round_num} | High-Confidence: {n_seeds:,} | HIGH: {n_high:,} | "
                f"Pending LOW: {n_pending_low:,} | Verified: {n_verified:,}"
            )
        if self.ensemble_studio_dialog is not None:
            dlg = self.ensemble_studio_dialog
            if (
                getattr(dlg, "df_working", None) is not None
                and hasattr(dlg, "_refresh_review_filters_and_queue")
                and not getattr(dlg, "_all_clusters", None)
                and not getattr(dlg, "_all_filtered_queue_indices", None)
            ):
                try:
                    dlg._refresh_review_filters_and_queue()
                except Exception:
                    pass
            if hasattr(dlg, "get_review_state_snapshot"):
                try:
                    self._on_studio_review_state_changed(dlg.get_review_state_snapshot())
                except Exception:
                    pass

    def _on_maps_mode_changed(self) -> None:
        if not hasattr(self, "combo_maps_mode"):
            return
        mode = self.combo_maps_mode.currentText()
        is_train = mode == "Train from Reference Column"
        is_ckpt = mode == "Load Checkpoint (.pt)"
        self.combo_maps_ref_col.setEnabled(is_train)
        self.edit_maps_ckpt.setEnabled(is_ckpt)
        self.btn_maps_browse.setEnabled(is_ckpt)
        self.spin_maps_hidden.setEnabled(is_train)
        self.spin_maps_dropout.setEnabled(is_train)
        self.spin_maps_epochs.setEnabled(is_train)
        self.spin_maps_lr.setEnabled(is_train)
        self.spin_maps_batch.setEnabled(is_train or is_ckpt)

    def _on_cs_mode_changed(self) -> None:
        if not hasattr(self, "combo_cs_mode"):
            return
        is_train = self.combo_cs_mode.currentText() == "Train on Reference Column"
        self.combo_cs_ref_col.setEnabled(is_train)
        self.spin_cs_epochs.setEnabled(is_train)
        self.spin_cs_lr.setEnabled(is_train)
        self.edit_cs_ckpt.setEnabled(not is_train)
        self.btn_cs_browse.setEnabled(not is_train)

    def _on_nimbus_mode_changed(self) -> None:
        if not hasattr(self, "combo_nimbus_mode"):
            return
        is_cluster = self.combo_nimbus_mode.currentText() == "Consensus Clustering"
        self.spin_nimbus_clusters.setEnabled(is_cluster)
        if hasattr(self, "edit_nimbus_rules"):
            self.edit_nimbus_rules.setEnabled(not is_cluster)
        if hasattr(self, "btn_nimbus_load_rules"):
            self.btn_nimbus_load_rules.setEnabled(not is_cluster)

    def _browse_astir_yaml(self) -> None:
        filepath, _ = QFileDialog.getOpenFileName(
            self,
            "Select Marker Rules (YAML / Excel / CSV)",
            "",
            "YAML / Excel / CSV (*.yml *.yaml *.xlsx *.xls *.csv);;All Files (*)",
        )
        if filepath:
            try:
                self.load_astir_yaml(filepath)
            except Exception as exc:
                msg = f"Failed to load marker rules: {str(exc)[:60]}"
                self.lbl_astir_status.setText(msg)
                self.lbl_astir_status.setStyleSheet(f"color: {COLOR_DANGER}; font-size: 11px;")
                if hasattr(self, "lbl_nimbus_status"):
                    self.lbl_nimbus_status.setText(msg)
                    self.lbl_nimbus_status.setStyleSheet(f"color: {COLOR_DANGER}; font-size: 11px;")

    def load_astir_yaml(self, path: str):
        """Parse a YAML/Excel/CSV marker file into ASTIR & Nimbus ``CellTypePanel`` rules.

        Args:
            path: Filesystem path to a YAML, Excel, CSV, or TSV marker rule table.

        Returns:
            Constructed ``CellTypePanel`` object synced to ASTIR and Nimbus controls.
        """
        from iris_phenotyper.astir.pipeline import normalize_marker_config
        from iris_viewer.core.types import CellTypePanel, CellTypeRule

        yaml_path = Path(path)
        ct_dict, state_dict, hierarchy_dict = normalize_marker_config(yaml_path)
        if not ct_dict:
            raise ValueError(f"No cell-type marker entries found in {yaml_path.name}.")

        neg_map: Dict[str, List[str]] = {}
        if yaml_path.suffix.lower() in {".xlsx", ".xls", ".csv", ".tsv"}:
            from iris_phenotyper.hitl_ensemble.schema_bridge import load_prior_marker_info

            prior_df = load_prior_marker_info(yaml_path)
            for ct_name, row in prior_df.iterrows():
                neg_markers = [
                    str(c).strip()
                    for c, val in row.items()
                    if pd.notna(val) and np.isfinite(float(val)) and float(val) < 0.5
                ]
                if neg_markers:
                    neg_map[str(ct_name).strip()] = neg_markers

        parent_map: Dict[str, str] = {}
        if isinstance(hierarchy_dict, dict):
            for parent_name, children in hierarchy_dict.items():
                if isinstance(children, (list, tuple, set)):
                    for child in children:
                        parent_map[str(child)] = str(parent_name)

        rules = [
            CellTypeRule(
                cell_type=str(ct),
                markers_positive=[str(m) for m in markers],
                markers_negative=neg_map.get(str(ct), []),
                parent=parent_map.get(str(ct)),
            )
            for ct, markers in ct_dict.items()
            if markers
        ]
        panel = CellTypePanel(rules=rules, panel_file=yaml_path)
        cfg_payload: Dict[str, Any] = {"cell_types": ct_dict}
        if state_dict:
            cfg_payload["cell_states"] = state_dict
        if hierarchy_dict:
            cfg_payload["hierarchy"] = hierarchy_dict

        self._astir_yaml_path = str(yaml_path)
        self._astir_yaml_panel = panel
        self._astir_marker_config = cfg_payload
        self.edit_astir_yaml.setText(str(yaml_path))
        if hasattr(self, "edit_nimbus_rules"):
            self.edit_nimbus_rules.setText(str(yaml_path))
        n_states = len(state_dict) if state_dict else 0
        summary_msg = f"Loaded {len(rules)} cell types, {n_states} cell states from {yaml_path.name}"
        self.lbl_astir_yaml_summary.setText(summary_msg)
        self.lbl_astir_yaml_summary.setStyleSheet(
            f"color: {CONFIDENCE_HIGH_COLOR}; font-size: 11px;"
        )
        if hasattr(self, "lbl_nimbus_status"):
            self.lbl_nimbus_status.setText(
                f"Loaded panel rules ({len(rules)} types) from {yaml_path.name}"
            )
            self.lbl_nimbus_status.setStyleSheet(
                f"color: {CONFIDENCE_HIGH_COLOR}; font-size: 11px;"
            )
        return panel

    def _browse_maps_ckpt(self) -> None:
        filepath, _ = QFileDialog.getOpenFileName(
            self,
            "Select MAPS Checkpoint",
            "",
            "PyTorch Checkpoints (*.pt *.pth);;All Files (*)",
        )
        if filepath:
            self.edit_maps_ckpt.setText(filepath)

    def _browse_stellar_ckpt(self) -> None:
        filepath, _ = QFileDialog.getOpenFileName(
            self,
            "Select STELLAR Checkpoint",
            "",
            "PyTorch Checkpoints (*.pt *.pth);;All Files (*)",
        )
        if filepath:
            self.edit_stellar_ckpt.setText(filepath)

    def _browse_cs_ckpt(self) -> None:
        filepath, _ = QFileDialog.getOpenFileName(
            self,
            "Select CellSighter Ensemble Checkpoint",
            "",
            "PyTorch Checkpoints (*.pt *.pth);;All Files (*)",
        )
        if filepath:
            self.edit_cs_ckpt.setText(filepath)

    def _browse_nimbus_ckpt(self) -> None:
        filepath, _ = QFileDialog.getOpenFileName(
            self,
            "Select Nimbus Checkpoint",
            "",
            "PyTorch Checkpoints (*.pt *.pth);;All Files (*)",
        )
        if filepath:
            self.edit_nimbus_ckpt.setText(filepath)

    def open_phenotyping_diagnostics(self) -> PhenotyperDiagnosticDialog:
        """Open or refresh the pop-up Phenotyping Diagnostics & Concordance dialog."""
        raw_df = (
            self.manual_gating.get_active_dataframe()
            if hasattr(self, "manual_gating")
            else None
        )
        if self.diagnostics_dialog is None:
            parent_win = self.window() if hasattr(self, "window") else None
            self.diagnostics_dialog = PhenotyperDiagnosticDialog(
                df=raw_df,
                ctx=self.ctx,
                parent=parent_win,
            )
        else:
            self.diagnostics_dialog.ctx = self.ctx
            self.diagnostics_dialog.refresh_data(raw_df)
        self.diagnostics_dialog.show()
        self.diagnostics_dialog.raise_()
        self.diagnostics_dialog.activateWindow()
        return self.diagnostics_dialog

    def _ensure_ensemble_studio_dialog(self, *, refresh: bool = True) -> Any:
        """Lazily create or refresh the HITL Ensemble Studio dialog instance."""
        from iris_viewer.widgets.phenotyping.ensemble_studio_dialog import (
            HITLEnsembleStudioDialog,
        )

        raw_df = (
            self.manual_gating.get_active_dataframe()
            if hasattr(self, "manual_gating")
            else None
        )
        if raw_df is not None and not raw_df.empty:
            row_mask, scoped_df, _scope_desc, _resolved = self._resolve_scoped_rows_and_df(raw_df)
            self._hitl_scoped_row_mask = np.asarray(row_mask, dtype=bool)
        else:
            scoped_df = raw_df
            self._hitl_scoped_row_mask = None

        if self.ensemble_studio_dialog is None:
            parent_win = self.window() if hasattr(self, "window") else None
            self.ensemble_studio_dialog = HITLEnsembleStudioDialog(
                df=scoped_df,
                ctx=self.ctx,
                host_panel=self,
                parent=parent_win,
            )
            if hasattr(self.ensemble_studio_dialog, "predictionsApplied"):
                self.ensemble_studio_dialog.predictionsApplied.connect(
                    self._on_studio_predictions_applied
                )
        else:
            self.ensemble_studio_dialog.ctx = self.ctx
            self.ensemble_studio_dialog.host_panel = self
            if refresh:
                self.ensemble_studio_dialog.refresh_from_iris(scoped_df)

        dlg = self.ensemble_studio_dialog
        if hasattr(dlg, "set_scale_calibration"):
            dlg.set_scale_calibration(self._scale_factor, self._scale_calibrated)
        if (
            hasattr(dlg, "reviewStateChanged")
            and getattr(self, "_connected_review_studio_id", None) != id(dlg)
        ):
            dlg.reviewStateChanged.connect(self._on_studio_review_state_changed)
            self._connected_review_studio_id = id(dlg)
        if hasattr(dlg, "get_review_state_snapshot"):
            try:
                self._on_studio_review_state_changed(dlg.get_review_state_snapshot())
            except Exception:
                pass
        return dlg

    def open_ensemble_studio_dialog(self, stage_index: Optional[int] = None) -> Any:
        """Open or focus the 4-stage HITL Ensemble Phenotyping Studio dialog."""
        dlg = self._ensure_ensemble_studio_dialog(refresh=True)
        if isinstance(stage_index, int) and not isinstance(stage_index, bool):
            dlg.show_stage_tab(stage_index)
        if hasattr(dlg, "get_review_state_snapshot"):
            try:
                self._on_studio_review_state_changed(dlg.get_review_state_snapshot())
            except Exception:
                pass
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()
        return dlg

    def open_diagnostics_dialog(self) -> Any:
        """Route Pop-up Window to HITL Ensemble Studio when active, else Diagnostics."""
        if (
            hasattr(self, "stack")
            and hasattr(self, "hitl_ensemble_widget")
            and self.stack.currentWidget() is self.hitl_ensemble_widget
        ):
            return self.open_ensemble_studio_dialog()
        return self.open_phenotyping_diagnostics()

    open_popup_window = open_diagnostics_dialog

    def _build_clustering_panel(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        content = QWidget()
        content.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.MinimumExpanding)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(12)

        # Algorithm Box
        box_alg, bl_alg = create_section_card(
            "Unsupervised Clustering Algorithm",
            margins=(10, 6, 10, 10),
            spacing=8,
        )

        # Sample Cohort Scope
        row_scope = QHBoxLayout()
        row_scope.addWidget(QLabel("Sample Scope:"))
        self.combo_cluster_scope = _ScopeComboBox()
        self.combo_cluster_scope.addItems([
            SCOPE_ALL,
            SCOPE_SELECTED,
            SCOPE_ACTIVE,
        ])
        self.combo_cluster_scope.currentIndexChanged.connect(self._on_cluster_scope_changed)
        row_scope.addWidget(self.combo_cluster_scope, 1)
        bl_alg.addLayout(row_scope)

        # Marker Selection for Clustering
        row_m_hdr = QHBoxLayout()
        row_m_hdr.addWidget(QLabel("Clustering Markers:"))
        self.lbl_cluster_marker_count = QLabel("All biological markers selected")
        self.lbl_cluster_marker_count.setStyleSheet(f"color: {COLOR_INFO}; font-size: 11px;")
        row_m_hdr.addWidget(self.lbl_cluster_marker_count, 1)
        self.btn_toggle_cluster_markers = QPushButton("Customize Markers ▾")
        self.btn_toggle_cluster_markers.setCheckable(True)
        self.btn_toggle_cluster_markers.setChecked(False)
        self.btn_toggle_cluster_markers.setStyleSheet(
            f"QPushButton {{ background-color: {COLOR_INPUT_BG}; color: {COLOR_TEXT_HEADER}; "
            f"border: 1px solid {COLOR_CARD_BORDER}; border-radius: 3px; "
            "padding: 2px 8px; font-size: 11px; } "
            "QPushButton:hover { background-color: #343A48; color: #FFFFFF; } "
            f"QPushButton:checked {{ background-color: {COLOR_STUDIO}; color: #FFFFFF; "
            f"border-color: {COLOR_STUDIO_BORDER}; }}"
        )
        self.btn_toggle_cluster_markers.clicked.connect(self._toggle_cluster_markers_panel)
        row_m_hdr.addWidget(self.btn_toggle_cluster_markers)
        bl_alg.addLayout(row_m_hdr)

        self.box_cluster_markers = QWidget()
        m_chk_lyt = QVBoxLayout(self.box_cluster_markers)
        m_chk_lyt.setContentsMargins(0, 2, 0, 4)
        m_chk_lyt.setSpacing(4)

        m_btn_row = QHBoxLayout()
        m_btn_row.setSpacing(6)
        btn_m_all = QPushButton("Select All")
        btn_m_pheno = QPushButton("Biological Only")
        btn_m_none = QPushButton("Clear All")
        btn_m_all.setStyleSheet(BUTTON_SECONDARY)
        btn_m_pheno.setStyleSheet(BUTTON_SECONDARY)
        btn_m_pheno.setToolTip("Selects phenotypic markers and unchecks technical/nuclear channels (DAPI, Hoechst, TRITC, Cy5, FITC, etc.)")
        btn_m_none.setStyleSheet(BUTTON_SECONDARY)
        btn_m_all.clicked.connect(self._select_all_cluster_markers)
        btn_m_pheno.clicked.connect(self._select_phenotypic_cluster_markers)
        btn_m_none.clicked.connect(self._select_none_cluster_markers)
        m_btn_row.addWidget(btn_m_all)
        m_btn_row.addWidget(btn_m_pheno)
        m_btn_row.addWidget(btn_m_none)
        m_btn_row.addStretch(1)
        m_chk_lyt.addLayout(m_btn_row)

        self.txt_filter_cluster_markers = QLineEdit()
        self.txt_filter_cluster_markers.setPlaceholderText("Filter markers...")
        self.txt_filter_cluster_markers.setStyleSheet(
            f"background-color: {COLOR_INPUT_BG}; color: {COLOR_TEXT_HEADER}; "
            f"border: 1px solid {COLOR_CARD_BORDER}; border-radius: 3px; "
            "padding: 2px 6px; font-size: 11px;"
        )
        self.txt_filter_cluster_markers.textChanged.connect(self._filter_cluster_markers_list)
        m_chk_lyt.addWidget(self.txt_filter_cluster_markers)

        self.list_cluster_markers = QListWidget()
        self.list_cluster_markers.setFixedHeight(105)
        self.list_cluster_markers.setStyleSheet(f"""
            QListWidget {{
                background-color: #1b1f27; color: {COLOR_TEXT_HEADER};
                border: 1px solid {COLOR_CARD_BORDER};
                border-radius: 3px; padding: 2px; font-size: 11px;
            }}
        """)
        self.list_cluster_markers.itemChanged.connect(self._on_cluster_marker_item_changed)
        m_chk_lyt.addWidget(self.list_cluster_markers)
        self.box_cluster_markers.setVisible(False)
        bl_alg.addWidget(self.box_cluster_markers)

        # Algorithm Selection
        row_alg = QHBoxLayout()
        row_alg.addWidget(QLabel("Method:"))
        self.combo_cluster_method = QComboBox()
        self.combo_cluster_method.addItems(["Leiden", "PhenoGraph", "KMeans"])
        row_alg.addWidget(self.combo_cluster_method, 1)
        bl_alg.addLayout(row_alg)

        # Algorithm-Specific Parameter Stack
        self.stack_cluster_params = QStackedWidget()

        # Page 0: Leiden (k-NN + Resolution)
        page_leiden = QWidget()
        l_lyt = QVBoxLayout(page_leiden)
        l_lyt.setContentsMargins(0, 2, 0, 2)
        l_lyt.setSpacing(4)
        row_l = QHBoxLayout()
        row_l.addWidget(QLabel("k-NN:"))
        self.spin_leiden_knn = QSpinBox()
        self.spin_leiden_knn.setRange(5, 300)
        self.spin_leiden_knn.setValue(30)
        self.spin_leiden_knn.setToolTip("Number of nearest neighbors for cell-cell graph construction (typical: 15-50)")
        row_l.addWidget(self.spin_leiden_knn)
        row_l.addWidget(QLabel("Resolution:"))
        self.spin_leiden_res = QDoubleSpinBox()
        self.spin_leiden_res.setRange(0.05, 5.0)
        self.spin_leiden_res.setValue(0.80)
        self.spin_leiden_res.setSingleStep(0.05)
        self.spin_leiden_res.setDecimals(2)
        self.spin_leiden_res.setToolTip("Partition resolution parameter. Higher values produce smaller subclusters.")
        row_l.addWidget(self.spin_leiden_res)
        l_lyt.addLayout(row_l)
        lbl_l_hint = QLabel("Graph community detection. Higher resolution yields finer sub-populations.")
        lbl_l_hint.setStyleSheet(f"color: {COLOR_MUTED}; font-size: 10px; font-style: italic;")
        l_lyt.addWidget(lbl_l_hint)
        self.stack_cluster_params.addWidget(page_leiden)

        # Page 1: PhenoGraph (k-NN + Min Cluster Size)
        page_pheno = QWidget()
        p_lyt = QVBoxLayout(page_pheno)
        p_lyt.setContentsMargins(0, 2, 0, 2)
        p_lyt.setSpacing(4)
        row_p = QHBoxLayout()
        row_p.addWidget(QLabel("k-NN (k):"))
        self.spin_pheno_k = QSpinBox()
        self.spin_pheno_k.setRange(10, 150)
        self.spin_pheno_k.setValue(30)
        self.spin_pheno_k.setToolTip("Number of nearest neighbors (k) for Jaccard k-NN graph construction")
        row_p.addWidget(self.spin_pheno_k)
        row_p.addWidget(QLabel("Min Cluster Size:"))
        self.spin_pheno_min_size = QSpinBox()
        self.spin_pheno_min_size.setRange(5, 500)
        self.spin_pheno_min_size.setValue(10)
        self.spin_pheno_min_size.setToolTip("Minimum number of cells required to form a retained community/cluster.")
        row_p.addWidget(self.spin_pheno_min_size)
        p_lyt.addLayout(row_p)
        lbl_p_hint = QLabel("Jaccard k-NN graph modularity clustering. Smaller k yields finer clusters.")
        lbl_p_hint.setStyleSheet("color: #9AA4B2; font-size: 10px; font-style: italic;")
        p_lyt.addWidget(lbl_p_hint)
        self.stack_cluster_params.addWidget(page_pheno)

        # Page 2: KMeans (Clusters k + Batch Size)
        page_kmeans = QWidget()
        k_lyt = QVBoxLayout(page_kmeans)
        k_lyt.setContentsMargins(0, 2, 0, 2)
        k_lyt.setSpacing(4)
        row_k = QHBoxLayout()
        row_k.addWidget(QLabel("Clusters (k):"))
        self.spin_kmeans_k = QSpinBox()
        self.spin_kmeans_k.setRange(2, 60)
        self.spin_kmeans_k.setValue(8)
        self.spin_kmeans_k.setToolTip("Target number of clusters/centroids k to partition dataset into.")
        row_k.addWidget(self.spin_kmeans_k)
        row_k.addWidget(QLabel("Batch Size:"))
        self.spin_kmeans_batch = QSpinBox()
        self.spin_kmeans_batch.setRange(64, 8192)
        self.spin_kmeans_batch.setSingleStep(128)
        self.spin_kmeans_batch.setValue(1024)
        self.spin_kmeans_batch.setToolTip("Mini-batch size for stochastic centroid updates.")
        row_k.addWidget(self.spin_kmeans_batch)
        k_lyt.addLayout(row_k)
        lbl_k_hint = QLabel("Centroid-based spatial clustering minimizing within-cluster inertia.")
        lbl_k_hint.setStyleSheet("color: #9AA4B2; font-size: 10px; font-style: italic;")
        k_lyt.addWidget(lbl_k_hint)
        self.stack_cluster_params.addWidget(page_kmeans)

        self.combo_cluster_method.currentIndexChanged.connect(self.stack_cluster_params.setCurrentIndex)
        bl_alg.addWidget(self.stack_cluster_params)

        self.chk_cluster_input_transformed = QCheckBox("Input already transformed")
        self.chk_cluster_input_transformed.setChecked(False)
        self.chk_cluster_input_transformed.setToolTip(
            "Skip intensity transformation when marker columns are already arcsinh, log, or z-score transformed."
        )
        bl_alg.addWidget(self.chk_cluster_input_transformed)

        self.btn_run_cluster = QPushButton("Run Unsupervised Clustering")
        self.btn_run_cluster.setStyleSheet(BUTTON_CTA)
        self.btn_run_cluster.setMinimumHeight(28)
        self.btn_run_cluster.clicked.connect(self._run_clustering)
        bl_alg.addWidget(self.btn_run_cluster)

        self.lbl_cluster_status = QLabel("Status: Idle. Click Run to perform clustering.")
        style_section_header(self.lbl_cluster_status, subtitle=True)
        bl_alg.addWidget(self.lbl_cluster_status)

        layout.addWidget(box_alg)

        # Cluster Selection & Exploration
        box_sel, bl_sel = create_section_card(
            "Cluster Selection & Expression Heatmap",
            margins=(10, 6, 10, 10),
            spacing=8,
        )

        self.list_clusters = QListWidget()
        self.list_clusters.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.list_clusters.setFixedHeight(120)
        self.list_clusters.itemSelectionChanged.connect(self._on_cluster_selection_changed)
        bl_sel.addWidget(self.list_clusters)

        # Profile Card for Selected Cluster
        self.card_cluster_profile = QFrame()
        self.card_cluster_profile.setStyleSheet(f"""
            QFrame {{
                background-color: {COLOR_WELL_BG}; border: 1px solid {COLOR_CARD_BORDER};
                border-radius: 4px; padding: 4px;
            }}
        """)
        cp_lyt = QVBoxLayout(self.card_cluster_profile)
        cp_lyt.setContentsMargins(6, 4, 6, 4)
        cp_lyt.setSpacing(2)

        self.lbl_profile_title = QLabel("Select cluster(s) above to inspect enriched markers.")
        self.lbl_profile_title.setStyleSheet(
            f"color: {COLOR_TEXT_HEADER}; font-weight: bold; font-size: 11px;"
        )
        cp_lyt.addWidget(self.lbl_profile_title)

        self.lbl_profile_markers = QLabel("")
        self.lbl_profile_markers.setStyleSheet(f"color: {COLOR_INFO}; font-size: 11px;")
        self.lbl_profile_markers.setWordWrap(True)
        cp_lyt.addWidget(self.lbl_profile_markers)
        bl_sel.addWidget(self.card_cluster_profile)

        btn_row_c = QHBoxLayout()
        self.btn_cluster_heatmap = QPushButton("Show Expression Heatmap")
        self.btn_cluster_heatmap.setStyleSheet(POPOUT_BUTTON_STYLE)
        self.btn_cluster_heatmap.setMinimumHeight(28)
        self.btn_cluster_heatmap.clicked.connect(self._show_cluster_heatmap)
        btn_row_c.addWidget(self.btn_cluster_heatmap)
        bl_sel.addLayout(btn_row_c)

        layout.addWidget(box_sel)

        # Phenotype Assignment
        box_assign, bl_assign = create_section_card(
            "Assign Clusters to Phenotype",
            margins=(10, 6, 10, 10),
            spacing=8,
        )

        row_name = QHBoxLayout()
        row_name.addWidget(QLabel("Label Name:"))
        self.txt_cluster_pheno = QLineEdit()
        self.txt_cluster_pheno.setPlaceholderText("e.g. CD8+ Effector T cells")
        row_name.addWidget(self.txt_cluster_pheno)
        bl_assign.addLayout(row_name)

        self.btn_assign_cluster = QPushButton("Apply Phenotype to Selected Clusters")
        self.btn_assign_cluster.setStyleSheet(BUTTON_CTA)
        self.btn_assign_cluster.setMinimumHeight(28)
        self.btn_assign_cluster.clicked.connect(self._apply_cluster_phenotype)
        bl_assign.addWidget(self.btn_assign_cluster)

        self.lbl_cluster_assign_feedback = QLabel("")
        self.lbl_cluster_assign_feedback.setStyleSheet(
            f"color: {CONFIDENCE_HIGH_COLOR}; font-weight: bold; font-size: 11px;"
        )
        bl_assign.addWidget(self.lbl_cluster_assign_feedback)

        layout.addWidget(box_assign)
        layout.addStretch(1)

        scroll.setWidget(content)
        panel = QWidget()
        panel.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        p_lyt = QVBoxLayout(panel)
        p_lyt.setContentsMargins(0, 0, 0, 0)
        p_lyt.addWidget(scroll)
        return panel
    def _should_run_async(self) -> bool:
        return (
            self.ctx is not None
            and getattr(self.ctx, "track_worker", None) is not None
        )

    def _dispatch_heavy_task(
        self,
        fn,
        on_done,
        on_error,
        error_title: str,
        error_prefix: str,
    ) -> None:
        """Run *fn* off the main thread via thread_worker when ctx.track_worker exists."""
        if self._should_run_async():
            from napari.qt import thread_worker

            @thread_worker
            def _worker():
                return fn()

            worker = _worker()
            worker.returned.connect(on_done)
            self.ctx.track_worker(
                worker,
                on_error=on_error,
                error_title=error_title,
                error_prefix=error_prefix,
            )
            self._active_worker = worker
            worker.start()
        else:
            try:
                result = fn()
            except Exception as exc:
                on_error(exc)
                return
            on_done(result)

    def _resolve_panel_markers(self, raw_df: pd.DataFrame) -> List[str]:
        """Resolve clean marker names present in *raw_df* directly or via suffix."""
        avail = (
            getattr(self.manual_gating, "available_markers", [])
            if hasattr(self, "manual_gating")
            else []
        )
        markers = [m for m in avail if resolve_marker_col(raw_df, m) is not None]
        if not markers:
            markers = [
                m
                for m in _discover_biological_markers(raw_df)
                if resolve_marker_col(raw_df, m) is not None
            ]
        return markers

    @staticmethod
    def _build_backend_feature_frame(
        raw_df: pd.DataFrame,
        markers: List[str],
    ) -> pd.DataFrame:
        """Build a thread-safe DataFrame copy with canonical `<marker>_mean` aliases."""
        df_copy = raw_df.copy()
        for m in markers:
            col = resolve_marker_col(df_copy, m)
            if col is not None and f"{m}_mean" not in df_copy.columns:
                df_copy[f"{m}_mean"] = df_copy[col]
        return df_copy

    @staticmethod
    def _discover_reference_columns(raw_df: Optional[pd.DataFrame]) -> List[str]:
        return _discover_categorical_phenotype_columns(
            raw_df,
            min_unique=2,
            max_unique=200,
            priority=(
                "cell_type",
                "CellType",
                "Verified_CellType",
                "GROUP",
                "Manual_Gate",
                "Cluster_Phenotype",
                "Cluster",
                "HITL_Phenotype",
                "HITL_Ensemble_CellType",
                "ASTIR_CellType",
                "MAPS_CellType",
                "STELLAR_CellType",
                "CellSighter_CellType",
                "Nimbus_CellType",
            ),
        )

    def _sync_reference_columns(self, raw_df: Optional[pd.DataFrame] = None) -> None:
        df = raw_df
        if df is None and hasattr(self, "manual_gating"):
            df = self.manual_gating.get_active_dataframe()
        cols = self._discover_reference_columns(df)
        for combo_name in ("combo_maps_ref_col", "combo_stellar_ref_col", "combo_cs_ref_col"):
            combo = getattr(self, combo_name, None)
            if combo is None:
                continue
            curr = combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(cols)
            if curr in cols:
                combo.setCurrentText(curr)
            elif cols:
                combo.setCurrentIndex(0)
            combo.blockSignals(False)

    def _sync_stellar_samples(self, raw_df: Optional[pd.DataFrame] = None) -> None:
        if not hasattr(self, "list_stellar_ref_samples"):
            return
        df = raw_df
        if df is None and hasattr(self, "manual_gating"):
            df = self.manual_gating.get_active_dataframe()

        samples: List[str] = []
        if df is not None and not df.empty:
            scol = find_sample_column(df)
            if scol is not None:
                samples = [str(s).strip() for s in df[scol].dropna().unique()]
        if not samples and self.ctx and getattr(self.ctx, "state", None) is not None:
            state = self.ctx.state
            samples = (
                list(state.sample_layers_map.keys())
                or list(state.multi_sample_images.keys())
                or list(state.file_map.keys())
            )

        prev_ref = {
            self.list_stellar_ref_samples.item(i).text().strip()
            for i in range(self.list_stellar_ref_samples.count())
            if self.list_stellar_ref_samples.item(i).checkState() == Qt.Checked
        }
        prev_tgt = {
            self.list_stellar_target_samples.item(i).text().strip()
            for i in range(self.list_stellar_target_samples.count())
            if self.list_stellar_target_samples.item(i).checkState() == Qt.Checked
        }
        existing_all = {
            self.list_stellar_ref_samples.item(i).text().strip()
            for i in range(self.list_stellar_ref_samples.count())
        }
        same_samples = bool(samples) and existing_all == set(samples)

        self.list_stellar_ref_samples.clear()
        self.list_stellar_target_samples.clear()
        for idx, s in enumerate(samples):
            ref_item = QListWidgetItem(s)
            ref_item.setFlags(ref_item.flags() | Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)
            if same_samples:
                ref_checked = s in prev_ref
            elif len(samples) >= 2:
                ref_checked = idx == 0
            else:
                ref_checked = True
            ref_item.setCheckState(Qt.Checked if ref_checked else Qt.Unchecked)
            self.list_stellar_ref_samples.addItem(ref_item)

            tgt_item = QListWidgetItem(s)
            tgt_item.setFlags(tgt_item.flags() | Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)
            if same_samples:
                tgt_checked = s in prev_tgt
            elif len(samples) >= 2:
                tgt_checked = idx > 0
            else:
                tgt_checked = True
            tgt_item.setCheckState(Qt.Checked if tgt_checked else Qt.Unchecked)
            self.list_stellar_target_samples.addItem(tgt_item)

    @staticmethod
    def _checked_list_items(lw: QListWidget) -> List[str]:
        return [
            lw.item(i).text().strip()
            for i in range(lw.count())
            if lw.item(i).checkState() == Qt.Checked
        ]

    def _propagate_prediction_columns(
        self,
        raw_df: pd.DataFrame,
        columns: Sequence[str],
        *,
        primary_col: str,
        unique_types: Optional[Sequence[str]] = None,
        markers: Optional[Sequence[str]] = None,
        palette: Optional[Sequence[str]] = None,
    ) -> None:
        """Propagate prediction columns across ViewerAppState, combo_ref, canvas, and explorers."""
        cols = [c for c in columns if c in raw_df.columns]
        state = getattr(self.ctx, "state", None) if self.ctx is not None else None
        if self.ctx is not None:
            if state is not None:
                for attr in ("master_df", "features_df", "current_mapped_df"):
                    target_df = getattr(state, attr, None)
                    if (
                        target_df is not None
                        and target_df is not raw_df
                        and len(target_df) == len(raw_df)
                    ):
                        for c in cols:
                            target_df[c] = raw_df[c].to_numpy()
                if getattr(state, "resolved_dfs", None):
                    scol_name = find_sample_column(raw_df)
                    norm_ids = (
                        raw_df[scol_name].map(normalize_sample_id) if scol_name is not None else None
                    )
                    for sname, rdf in list(state.resolved_dfs.items()):
                        if rdf is raw_df:
                            continue
                        if norm_ids is not None:
                            m_s = norm_ids == normalize_sample_id(sname)
                            if m_s.any() and len(rdf) == int(m_s.sum()):
                                for c in cols:
                                    rdf[c] = raw_df.loc[m_s, c].to_numpy()
                        elif len(state.resolved_dfs) == 1 and len(rdf) == len(raw_df):
                            for c in cols:
                                rdf[c] = raw_df[c].to_numpy()
                sync_fn = getattr(state, "sync_phenotype_column", None)
                if callable(sync_fn) and primary_col in raw_df.columns:
                    sync_fn(primary_col, raw_df)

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
                    if cb.findText(primary_col) == -1:
                        cb.addItem(primary_col)
                    cb.setCurrentText(primary_col)
                    if hasattr(cb, "setEnabled"):
                        cb.setEnabled(True)
                    cb.blockSignals(False)

            pal = list(
                palette
                or [
                    "#00E5FF",
                    "#FF0055",
                    "#66BB6A",
                    "#FFD600",
                    "#D500F9",
                    "#FF6D00",
                    "#00B0FF",
                    "#00E676",
                    "#FF1744",
                    "#651FFF",
                ]
            )
            multi_svc = getattr(self.ctx, "multi_sample_svc", None)
            legend_widget = getattr(self.ctx, "legend_widget", None)
            color_svc = getattr(self.ctx, "color_svc", None)
            state_colors = (
                state.celltype_colors
                if state is not None
                and hasattr(state, "celltype_colors")
                and isinstance(state.celltype_colors, dict)
                else None
            )
            svc_colors = (
                color_svc.celltype_colors
                if color_svc is not None
                and hasattr(color_svc, "celltype_colors")
                and isinstance(color_svc.celltype_colors, dict)
                else None
            )

            if unique_types:
                for idx, ct_name in enumerate(unique_types):
                    ct_str = str(ct_name).strip()
                    if not ct_str:
                        continue
                    ct_low = ct_str.lower()
                    hex_c = pal[idx % len(pal)]
                    if state_colors is not None:
                        existing = state_colors.get(ct_low) or state_colors.get(ct_str)
                        chosen_hex = existing or hex_c
                        state_colors[ct_str] = chosen_hex
                        state_colors[ct_low] = chosen_hex
                    else:
                        chosen_hex = hex_c
                    if svc_colors is not None:
                        svc_colors.setdefault(ct_str, chosen_hex)
                        svc_colors.setdefault(ct_low, chosen_hex)
                    if multi_svc is None and legend_widget is not None:
                        try:
                            legend_widget.add_ref_ct_row(None, ct_str, chosen_hex)
                        except Exception:
                            pass

            self._propagating_columns = True
            if hasattr(self, "manual_gating"):
                self.manual_gating._updating_canvas = True
            try:
                if multi_svc is not None:
                    try:
                        multi_svc.update_phenotypes_on_canvas()
                    except Exception:
                        pass
            finally:
                self._propagating_columns = False
                if hasattr(self, "manual_gating"):
                    self.manual_gating._updating_canvas = False

            eff_markers = (
                list(markers)
                if markers is not None
                else list(getattr(state, "markers", None) or ())
            )
            marker_widget = getattr(self.ctx, "marker_widget", None)
            if marker_widget is not None:
                try:
                    marker_widget.set_data(
                        df=raw_df,
                        markers=eff_markers,
                        celltype_col=primary_col,
                    )
                except Exception:
                    pass

            analyzer_panel = getattr(self.ctx, "analyzer_panel", None)
            if analyzer_panel is not None:
                try:
                    scale_val = (
                        float(self._scale_factor)
                        if getattr(self, "_scale_calibrated", False) and self._scale_factor > 0
                        else float(getattr(state, "scale_factor", 1.0) or 1.0)
                    )
                    analyzer_panel.set_data(
                        df=raw_df,
                        markers=eff_markers,
                        celltype_col=primary_col,
                        scale_factor=scale_val,
                        ctx=self.ctx,
                    )
                except Exception:
                    pass
            self.phenotypesUpdated.emit()

        self._sync_reference_columns(raw_df)
        if self.diagnostics_dialog is not None and self.diagnostics_dialog.isVisible():
            try:
                self.diagnostics_dialog.refresh_data(raw_df)
            except Exception:
                pass
        if (
            not getattr(self, "_applying_hitl_predictions", False)
            and getattr(self, "ensemble_studio_dialog", None) is not None
            and self.ensemble_studio_dialog.isVisible()
        ):
            try:
                row_mask, scoped_df, _desc, _res = self._resolve_scoped_rows_and_df(raw_df)
                self._hitl_scoped_row_mask = np.asarray(row_mask, dtype=bool)
                self.ensemble_studio_dialog.refresh_from_iris(scoped_df)
            except Exception:
                pass

    def resolve_fov_for_cell_crop(
        self, sample_name: Optional[str]
    ) -> Optional[Tuple[np.ndarray, Optional[np.ndarray], List[str]]]:
        """Return ``(img_chw, mask_hw_or_none, channel_names)`` for a sample or ``None``."""
        if self.ctx is None or getattr(self.ctx, "state", None) is None:
            return None
        state = self.ctx.state
        loaded = self._load_fov_for_sample(
            sample_name, state, load_from_disk=True, require_mask=False
        )
        if loaded is None and sample_name in (None, "", "Sample_1"):
            multi_imgs = getattr(state, "multi_sample_images", None) or {}
            file_map = getattr(state, "file_map", None) or {}
            if len(multi_imgs) <= 1 and len(file_map) <= 1:
                loaded = self._load_fov_for_sample(
                    None, state, load_from_disk=True, require_mask=False
                )
                if loaded is None and len(file_map) == 1:
                    sole_sample = next(iter(file_map.keys()))
                    loaded = self._load_fov_for_sample(
                        sole_sample, state, load_from_disk=True, require_mask=False
                    )
                elif loaded is None and len(multi_imgs) == 1:
                    sole_sample = next(iter(multi_imgs.keys()))
                    loaded = self._load_fov_for_sample(
                        sole_sample, state, load_from_disk=True, require_mask=False
                    )
        if loaded is None:
            return None

        _resolved_name, img_chw, mask_hw = loaded
        try:
            raw_df = (
                self.manual_gating.get_active_dataframe()
                if hasattr(self, "manual_gating")
                else None
            )
        except Exception:
            raw_df = getattr(state, "master_df", None)
        if raw_df is None:
            raw_df = pd.DataFrame()
        ch_names = self._resolve_channel_names_for_image(raw_df, int(img_chw.shape[0]))
        return img_chw, mask_hw, ch_names

    def _resolve_sample_canvas_translate(
        self, sample_name: Optional[str]
    ) -> Tuple[float, float]:
        """Extract ``(dy, dx)`` translation offset from ``mosaic_core_slots`` or ``sample_layers_map``."""
        state = getattr(self.ctx, "state", None) if self.ctx is not None else None
        if state is None:
            return (0.0, 0.0)
        target = sample_name or getattr(state, "current_sample_name", None)
        mosaic_slots = getattr(state, "mosaic_core_slots", None)
        if isinstance(mosaic_slots, dict) and mosaic_slots and target is not None:
            slot = mosaic_slots.get(str(target)) or self._lookup_dict_by_sample(
                mosaic_slots, str(target)
            )
            if isinstance(slot, dict):
                sy, sx = self._resolve_sample_canvas_scale(sample_name)
                return (
                    (float(slot["ty"]) - float(slot.get("origin_y", 0.0))) * sy,
                    (float(slot["tx"]) - float(slot.get("origin_x", 0.0))) * sx,
                )
        smap = getattr(state, "sample_layers_map", None) or {}
        layers = (
            self._lookup_dict_by_sample(smap, str(target))
            if target is not None and smap
            else None
        )
        if not layers and len(smap) == 1:
            layers = next(iter(smap.values()))
        if not layers:
            return (0.0, 0.0)

        if target is not None:
            bounds_name = f"Bounds - {target}"
            for lyr in layers:
                if getattr(lyr, "name", None) == bounds_name:
                    t = getattr(lyr, "translate", None)
                    if isinstance(t, (tuple, list, np.ndarray)) and len(t) >= 2:
                        return (float(t[-2]), float(t[-1]))
        for lyr in layers:
            t = getattr(lyr, "translate", None)
            if isinstance(t, (tuple, list, np.ndarray)) and len(t) >= 2:
                return (float(t[-2]), float(t[-1]))
        return (0.0, 0.0)

    def _resolve_sample_canvas_scale(
        self, sample_name: Optional[str]
    ) -> Tuple[float, float]:
        """Resolve effective ``(sy, sx)`` scale matching active canvas layers."""
        def _extract_layer_scale(lyr: Any) -> Optional[Tuple[float, float]]:
            sc = getattr(lyr, "scale", None)
            if isinstance(sc, (tuple, list, np.ndarray)) and len(sc) >= 2:
                try:
                    sy_v = float(sc[-2])
                    sx_v = float(sc[-1])
                    if np.isfinite(sy_v) and sy_v > 0.0 and np.isfinite(sx_v) and sx_v > 0.0:
                        return (sy_v, sx_v)
                except (TypeError, ValueError):
                    pass
            return None

        state = getattr(self.ctx, "state", None) if self.ctx is not None else None
        if state is not None:
            smap = getattr(state, "sample_layers_map", None) or {}
            target = sample_name or getattr(state, "current_sample_name", None)
            layers = (
                self._lookup_dict_by_sample(smap, str(target))
                if target is not None and smap
                else None
            )
            if not layers and len(smap) == 1:
                layers = next(iter(smap.values()))
            if layers:
                if target is not None:
                    bounds_name = f"Bounds - {target}"
                    for lyr in layers:
                        if getattr(lyr, "name", None) == bounds_name:
                            res = _extract_layer_scale(lyr)
                            if res is not None:
                                return res
                for lyr in layers:
                    if getattr(lyr, "name", None) != "HITL Selected Cell":
                        res = _extract_layer_scale(lyr)
                        if res is not None:
                            return res

        viewer = getattr(self.ctx, "viewer", None) if self.ctx is not None else None
        if viewer is not None:
            for lyr in getattr(viewer, "layers", []) or ():
                if getattr(lyr, "name", None) == "HITL Selected Cell":
                    continue
                res = _extract_layer_scale(lyr)
                if res is not None:
                    return res

        if state is not None:
            is_cal = bool(getattr(state, "scale_calibrated", False))
            if is_cal:
                try:
                    sf = float(getattr(state, "scale_factor", 1.0) or 1.0)
                    if np.isfinite(sf) and sf > 0.0:
                        return (sf, sf)
                except (TypeError, ValueError):
                    pass
            return (1.0, 1.0)

        scale_val = (
            float(self._scale_factor)
            if self._scale_calibrated and self._scale_factor > 0
            else 1.0
        )
        return (scale_val, scale_val)

    def jump_to_cell_on_canvas(
        self,
        sample_name: Optional[str],
        pos_x: float,
        pos_y: float,
        cell_id: Optional[int] = None,
    ) -> bool:
        """Center the Napari camera and highlight ring on ``(pos_x, pos_y)``."""
        try:
            x_val = float(pos_x)
            y_val = float(pos_y)
        except (TypeError, ValueError):
            return False
        if not (np.isfinite(x_val) and np.isfinite(y_val)):
            return False
        if self.ctx is None or getattr(self.ctx, "viewer", None) is None:
            iris_log(
                "IRIS-Phenotyper",
                "HITL Ensemble",
                "Cannot jump to cell: no active IRIS viewer canvas.",
                level="WARN",
            )
            return False

        viewer = self.ctx.viewer
        state = getattr(self.ctx, "state", None)
        if state is None:
            iris_log(
                "IRIS-Phenotyper",
                "HITL Ensemble",
                "Cannot jump to cell: IRIS viewer state is unavailable.",
                level="WARN",
            )
            return False

        dlg = getattr(self, "ensemble_studio_dialog", None)
        if dlg is not None:
            ctrl = getattr(dlg, "canvas_grid_ctrl", None)
            if ctrl is not None and getattr(ctrl, "is_active", False):
                try:
                    if hasattr(dlg, "exit_iris_canvas_grid"):
                        dlg.exit_iris_canvas_grid()
                    else:
                        ctrl.exit_grid()
                except Exception:
                    pass

        req_sample = str(sample_name).strip() if sample_name is not None else ""
        smap = getattr(state, "sample_layers_map", None) or {}
        layers = getattr(viewer, "layers", None)

        if smap:
            target_key = req_sample or str(getattr(state, "current_sample_name", "") or "").strip()
            matched_layers = (
                self._lookup_dict_by_sample(smap, target_key) if target_key else None
            )
            if not matched_layers:
                iris_log(
                    "IRIS-Phenotyper",
                    "HITL Ensemble",
                    (
                        f"Cannot jump to cell: sample '{target_key or 'Unknown'}' is not "
                        "loaded on the active IRIS canvas."
                    ),
                    level="WARN",
                )
                return False
        else:
            has_raw = getattr(state, "raw_image", None) is not None
            has_canvas_layers = any(
                getattr(lyr, "name", None) != "HITL Selected Cell"
                for lyr in (layers or [])
            )
            if not (has_raw or has_canvas_layers):
                iris_log(
                    "IRIS-Phenotyper",
                    "HITL Ensemble",
                    (
                        f"Cannot jump to cell ({req_sample or 'active'}): active IRIS canvas "
                        "has no loaded image or layers."
                    ),
                    level="WARN",
                )
                return False
            cur_sample = str(getattr(state, "current_sample_name", "") or "").strip()
            if req_sample and cur_sample and not self._sample_names_match(req_sample, cur_sample):
                iris_log(
                    "IRIS-Phenotyper",
                    "HITL Ensemble",
                    (
                        f"Cannot jump to cell: sample '{req_sample}' does not match "
                        f"active canvas sample '{cur_sample}'."
                    ),
                    level="WARN",
                )
                return False

        dy, dx = self._resolve_sample_canvas_translate(sample_name)
        sy, sx = self._resolve_sample_canvas_scale(sample_name)

        camera = getattr(viewer, "camera", None)
        if camera is not None:
            camera.center = (y_val * sy + dy, x_val * sx + dx)
            cur_zoom = float(getattr(camera, "zoom", 1.0))
            camera.zoom = max(cur_zoom if np.isfinite(cur_zoom) else 1.0, 4.0)

        coords = np.array([[y_val, x_val]], dtype=float)
        layer_name = "HITL Selected Cell"
        layers = getattr(viewer, "layers", None)
        lyr = None
        if layers is not None and layer_name in layers:
            try:
                lyr = layers[layer_name]
                lyr.data = coords
                lyr.scale = (sy, sx)
                lyr.translate = (dy, dx)
                lyr.visible = True
            except Exception:
                pass
        elif hasattr(viewer, "add_points"):
            hitl_meta = {
                "_iris_overlay": True,
                "layer_type": "spatial_overlay",
                "base_name": layer_name,
            }
            try:
                lyr = viewer.add_points(
                    coords,
                    name=layer_name,
                    size=24,
                    face_color="transparent",
                    border_color="#00E5FF",
                    symbol="ring",
                    scale=(sy, sx),
                    translate=(dy, dx),
                    metadata=hitl_meta,
                )
            except TypeError:
                try:
                    lyr = viewer.add_points(
                        coords,
                        name=layer_name,
                        size=24,
                        face_color="transparent",
                        edge_color="#00E5FF",
                        symbol="ring",
                        scale=(sy, sx),
                        translate=(dy, dx),
                    )
                except TypeError:
                    lyr = viewer.add_points(coords, name=layer_name)

        legend_widget = getattr(self.ctx, "legend_widget", None)
        if (
            lyr is not None
            and legend_widget is not None
            and hasattr(legend_widget, "add_spatial_overlay_row")
        ):
            legend_widget.add_spatial_overlay_row(
                lyr, layer_name, "#00E5FF", layer_type="points"
            )

        cid_txt = f"cell_id={cell_id}" if cell_id is not None else "cell"
        iris_log(
            "IRIS-Phenotyper",
            "HITL Ensemble",
            (
                f"Focused canvas on {cid_txt} ({sample_name or 'active'}) "
                f"at ({x_val:.1f}, {y_val:.1f})."
            ),
        )
        return True

    def _align_hitl_predictions_to_raw_df(
        self,
        raw_df: pd.DataFrame,
        pred_df: pd.DataFrame,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(raw_row_mask, matched_pred_positions)`` aligning *pred_df* onto *raw_df*."""
        n_raw = len(raw_df)
        n_pred = len(pred_df)
        row_mask = np.zeros(n_raw, dtype=bool)
        if n_raw == 0 or n_pred == 0:
            return row_mask, np.zeros(0, dtype=int)

        if "_source_row_idx" in pred_df.columns and n_pred == n_raw:
            src_idx = pd.to_numeric(pred_df["_source_row_idx"], errors="coerce")
            if src_idx.notna().all():
                idx_arr = src_idx.to_numpy(dtype=np.int64)
                if np.all((idx_arr >= 0) & (idx_arr < n_raw)) and len(np.unique(idx_arr)) == n_raw:
                    row_mask[:] = True
                    return row_mask, np.argsort(idx_arr)

        scoped_mask = getattr(self, "_hitl_scoped_row_mask", None)
        if (
            scoped_mask is not None
            and len(scoped_mask) == n_raw
            and int(np.sum(scoped_mask)) == n_pred
            and n_pred > 0
        ):
            raw_scol = find_sample_column(raw_df)
            pred_scol = find_sample_column(pred_df) or (
                "file" if "file" in pred_df.columns else None
            )
            samples_match = True
            if raw_scol is not None and pred_scol is not None:
                raw_norms = {
                    _normalize_sample_name(s) or str(s).strip()
                    for s in raw_df.loc[scoped_mask, raw_scol].dropna().astype(str)
                }
                pred_norms = {
                    _normalize_sample_name(s) or str(s).strip()
                    for s in pred_df[pred_scol].dropna().astype(str)
                }
                if raw_norms and pred_norms and raw_norms != pred_norms:
                    samples_match = False
            if samples_match:
                scoped_indices = np.flatnonzero(scoped_mask)
                if "_source_row_idx" in pred_df.columns:
                    src_idx = pd.to_numeric(pred_df["_source_row_idx"], errors="coerce")
                    if src_idx.notna().all():
                        idx_arr = src_idx.to_numpy(dtype=np.int64)
                        if (
                            np.all((idx_arr >= 0) & (idx_arr < n_pred))
                            and len(np.unique(idx_arr)) == n_pred
                        ):
                            row_mask[scoped_indices] = True
                            return row_mask, np.argsort(idx_arr)
                row_mask[scoped_indices] = True
                return row_mask, np.arange(n_pred, dtype=int)

        def _match_by_keys(
            raw_id_series: pd.Series,
            pred_id_series: pd.Series,
        ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
            raw_scol = find_sample_column(raw_df)
            pred_scol = find_sample_column(pred_df) or (
                "file" if "file" in pred_df.columns else None
            )
            use_sample = raw_scol is not None and pred_scol is not None
            lookup: Dict[Any, int] = {}
            p_ids = pd.to_numeric(pred_id_series, errors="coerce").to_numpy()
            if use_sample:
                p_samples = pred_df[pred_scol].astype(str).str.strip().tolist()
                for p_pos, (ps, pid) in enumerate(zip(p_samples, p_ids)):
                    if np.isfinite(pid):
                        norm_s = _normalize_sample_name(ps) or ps
                        lookup[(norm_s, int(pid))] = p_pos
            else:
                for p_pos, pid in enumerate(p_ids):
                    if np.isfinite(pid):
                        lookup[int(pid)] = p_pos

            if not lookup:
                return None

            r_ids = pd.to_numeric(raw_id_series, errors="coerce").to_numpy()
            matched_raw: List[int] = []
            matched_pred: List[int] = []
            if use_sample:
                r_samples = raw_df[raw_scol].astype(str).str.strip().tolist()
                for r_pos, (rs, rid) in enumerate(zip(r_samples, r_ids)):
                    if np.isfinite(rid):
                        norm_s = _normalize_sample_name(rs) or rs
                        p_pos = lookup.get((norm_s, int(rid)))
                        if p_pos is not None:
                            matched_raw.append(r_pos)
                            matched_pred.append(p_pos)
            else:
                for r_pos, rid in enumerate(r_ids):
                    if np.isfinite(rid):
                        p_pos = lookup.get(int(rid))
                        if p_pos is not None:
                            matched_raw.append(r_pos)
                            matched_pred.append(p_pos)

            if not matched_raw:
                return None
            out_mask = np.zeros(n_raw, dtype=bool)
            out_mask[np.asarray(matched_raw, dtype=int)] = True
            return out_mask, np.asarray(matched_pred, dtype=int)

        pred_obj_col = (
            "_orig_object_number"
            if "_orig_object_number" in pred_df.columns
            else ("ObjectNumber" if "ObjectNumber" in pred_df.columns else None)
        )
        raw_obj_col = next(
            (c for c in ("ObjectNumber", "object_number") if c in raw_df.columns), None
        )
        if pred_obj_col is not None and raw_obj_col is not None:
            matched = _match_by_keys(raw_df[raw_obj_col], pred_df[pred_obj_col])
            if matched is not None:
                return matched

        raw_id_col = next(
            (
                c
                for c in ("cell_id", "Cell_ID", "ObjectNumber", "object_number")
                if c in raw_df.columns
            ),
            None,
        )
        if raw_id_col is not None and "cell_id" in pred_df.columns:
            matched = _match_by_keys(raw_df[raw_id_col], pred_df["cell_id"])
            if matched is not None:
                return matched

        if n_pred == n_raw:
            row_mask[:] = True
            return row_mask, np.arange(n_raw, dtype=int)

        if "_source_row_idx" in pred_df.columns:
            src_idx = pd.to_numeric(pred_df["_source_row_idx"], errors="coerce")
            valid_pos = [
                (int(r_idx), p_pos)
                for p_pos, r_idx in enumerate(src_idx)
                if pd.notna(r_idx) and 0 <= int(r_idx) < n_raw
            ]
            if valid_pos:
                seen_r: Dict[int, int] = {}
                for r_idx, p_pos in valid_pos:
                    seen_r[r_idx] = p_pos
                ordered_r = sorted(seen_r.keys())
                row_mask[np.asarray(ordered_r, dtype=int)] = True
                return row_mask, np.asarray([seen_r[r] for r in ordered_r], dtype=int)

        return row_mask, np.zeros(0, dtype=int)

    def apply_hitl_predictions(
        self,
        pred_df: pd.DataFrame,
        *,
        target_col: str = "HITL_Ensemble_CellType",
        markers: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Align *pred_df* onto active IRIS table, write 6 HITL columns, and propagate."""
        raw_df = (
            self.manual_gating.get_active_dataframe()
            if hasattr(self, "manual_gating")
            else None
        )
        if raw_df is None or raw_df.empty:
            raise ValueError("No active cell dataframe available in IRIS.")
        if pred_df is None or pred_df.empty:
            raise ValueError("Prediction DataFrame is empty.")

        col_name = (target_col or "").strip() or "HITL_Ensemble_CellType"
        pred_clean = pred_df.reset_index(drop=True)
        row_mask, pred_pos = self._align_hitl_predictions_to_raw_df(raw_df, pred_clean)
        if not np.any(row_mask):
            raise ValueError("Could not align HITL predictions back onto active IRIS rows.")

        matched = pred_clean.iloc[pred_pos]
        label_src = next(
            (
                col
                for col in ("final_phenotype", "ensemble_label", "HITL_Phenotype", "cell_type")
                if col in matched.columns
            ),
            None,
        )
        if label_src is not None:
            s_lbl = matched[label_src].replace("", np.nan)
            if label_src == "final_phenotype" and "ensemble_label" in matched.columns:
                s_lbl = s_lbl.fillna(matched["ensemble_label"].replace("", np.nan))
            labels_arr = s_lbl.fillna("Unassigned").astype(str).to_numpy()
        else:
            labels_arr = np.full(len(matched), "Unassigned", dtype=object)
        conf_src = (
            "ensemble_confidence"
            if "ensemble_confidence" in matched.columns
            else ("confidence" if "confidence" in matched.columns else None)
        )
        conf_arr = (
            pd.to_numeric(matched[conf_src], errors="coerce").to_numpy(dtype=float)
            if conf_src is not None
            else np.full(len(matched), np.nan, dtype=float)
        )
        agree_arr = (
            pd.to_numeric(matched["ensemble_agreement"], errors="coerce").to_numpy(dtype=float)
            if "ensemble_agreement" in matched.columns
            else np.full(len(matched), np.nan, dtype=float)
        )
        level_arr = (
            matched["confidence_level"].fillna("LOW").astype(str).to_numpy()
            if "confidence_level" in matched.columns
            else np.full(len(matched), "HIGH", dtype=object)
        )
        reason_arr = (
            matched["triage_reason"].fillna("").astype(str).to_numpy()
            if "triage_reason" in matched.columns
            else np.full(len(matched), "", dtype=object)
        )
        low_bool_arr = np.asarray(level_arr == "LOW", dtype=bool)

        conf_col = f"{col_name}_Confidence"
        agree_col = f"{col_name}_Agreement"
        level_col = f"{col_name}_ConfidenceLevel"
        reason_col = f"{col_name}_TriageReason"
        low_col = f"{col_name}_IsLowConf"

        self._assign_scoped_column(
            raw_df, row_mask, col_name, labels_arr, default_value="Unassigned"
        )
        self._assign_scoped_column(raw_df, row_mask, conf_col, conf_arr, default_value=np.nan)
        self._assign_scoped_column(raw_df, row_mask, agree_col, agree_arr, default_value=np.nan)
        self._assign_scoped_column(
            raw_df, row_mask, level_col, level_arr, default_value="Unassigned"
        )
        self._assign_scoped_column(raw_df, row_mask, reason_col, reason_arr, default_value="")
        self._assign_scoped_column(raw_df, row_mask, low_col, low_bool_arr, default_value=False)

        cols_written = [col_name, conf_col, agree_col, level_col, reason_col, low_col]
        unique_cts = [
            str(ct)
            for ct in raw_df.loc[row_mask, col_name].dropna().unique()
            if str(ct) not in ("Unassigned", "Unknown", "Unresolved", "VERIFIED_UNASSIGNED", "")
        ]
        resolved_markers = markers if markers is not None else self._resolve_panel_markers(raw_df)

        self._applying_hitl_predictions = True
        try:
            self._propagate_prediction_columns(
                raw_df,
                cols_written,
                primary_col=col_name,
                unique_types=unique_cts,
                markers=resolved_markers,
            )
            state = getattr(self.ctx, "state", None) if self.ctx is not None else None
            dlg = getattr(self, "ensemble_studio_dialog", None)
            dlg_adata = getattr(dlg, "adata", None) if dlg is not None else None
            if state is not None and dlg_adata is not None:
                if getattr(state, "master_df", None) is not None and callable(
                    getattr(state, "sync_master_anndata", None)
                ):
                    if getattr(state, "master_adata", None) is None:
                        state.sync_master_anndata()
                elif getattr(state, "features_df", None) is not None and callable(
                    getattr(state, "sync_features_anndata", None)
                ):
                    if getattr(state, "features_adata", None) is None:
                        state.sync_features_anndata()
                for ad_attr in ("master_adata", "features_adata"):
                    dst_ad = getattr(state, ad_attr, None)
                    if dst_ad is None or not hasattr(dst_ad, "uns"):
                        continue
                    src_uns = getattr(dlg_adata, "uns", None)
                    if isinstance(src_uns, dict):
                        for k_uns, v_uns in src_uns.items():
                            if str(k_uns) != "iris":
                                dst_ad.uns[str(k_uns)] = v_uns
                    if len(dst_ad) == len(dlg_adata) and hasattr(dlg_adata, "obsm"):
                        for k_obsm, v_obsm in dlg_adata.obsm.items():
                            if str(k_obsm) != "spatial":
                                dst_ad.obsm[str(k_obsm)] = v_obsm
                    if (
                        hasattr(dlg_adata, "var")
                        and hasattr(dst_ad, "var")
                        and "used_for_phenotyping" in dlg_adata.var.columns
                    ):
                        common_vars = [v for v in dlg_adata.var_names if v in dst_ad.var_names]
                        if common_vars:
                            if "used_for_phenotyping" not in dst_ad.var.columns:
                                dst_ad.var["used_for_phenotyping"] = False
                            dst_ad.var.loc[common_vars, "used_for_phenotyping"] = (
                                dlg_adata.var.loc[common_vars, "used_for_phenotyping"].to_numpy()
                            )
        finally:
            self._applying_hitl_predictions = False

        n_cells = int(np.sum(row_mask))
        levels_s = pd.Series(level_arr, dtype=str)
        n_high = int((levels_s == "HIGH").sum())
        n_low = int((levels_s == "LOW").sum())
        n_human_verified = int((levels_s == "HUMAN_VERIFIED").sum())
        n_verified_unassigned = int((levels_s == "VERIFIED_UNASSIGNED").sum())
        if "review_status" in matched.columns:
            rev_s = matched["review_status"].fillna("").astype(str).str.lower()
            reviewed_flags = levels_s.isin(["HUMAN_VERIFIED", "VERIFIED_UNASSIGNED"]) | rev_s.isin(
                ["human_verified", "verified_unassigned", "reviewed", "accepted", "reassigned"]
            )
            n_verified = int(reviewed_flags.sum())
            n_pending_low = int(((levels_s == "LOW") & (~reviewed_flags)).sum())
        else:
            n_verified = n_human_verified + n_verified_unassigned
            n_pending_low = n_low

        round_num = 0
        n_seeds = 0
        if self.ensemble_studio_dialog is not None and hasattr(
            self.ensemble_studio_dialog, "get_session_summary"
        ):
            try:
                ds = self.ensemble_studio_dialog.get_session_summary() or {}
                round_num = int(
                    ds.get("round", ds.get("al_round", ds.get("round_num", 0))) or 0
                )
                n_seeds = int(
                    ds.get("n_seeds", ds.get("n_high_conf_seeds", ds.get("seeds", 0))) or 0
                )
            except Exception:
                pass

        summary: Dict[str, Any] = {
            "target_col": col_name,
            "n_cells": n_cells,
            "n_high": n_high,
            "n_low": n_low,
            "n_pending_low": n_pending_low,
            "n_human_verified": n_human_verified,
            "n_verified_unassigned": n_verified_unassigned,
            "n_verified": n_verified,
            "classes": unique_cts,
            "round": round_num,
            "n_seeds": n_seeds,
        }
        self._on_studio_predictions_applied(summary)
        iris_log(
            "IRIS-Phenotyper",
            "HITL Ensemble",
            (
                f"Applied {n_cells:,} predictions -> '{col_name}' "
                f"(HIGH={n_high:,}, LOW={n_low:,}, Verified={n_verified:,}, "
                f"classes={len(unique_cts)})."
            ),
        )
        return summary

    @staticmethod
    def _sample_names_match(a: Optional[str], b: Optional[str]) -> bool:
        if a is None or b is None:
            return False
        sa = str(a).strip()
        sb = str(b).strip()
        if not sa or not sb:
            return False
        if sa == sb:
            return True
        na = _normalize_sample_name(sa)
        nb = _normalize_sample_name(sb)
        return bool(na and nb and na == nb)

    def _collect_samples_from_state(
        self,
        raw_df: Optional[pd.DataFrame] = None,
    ) -> Tuple[List[str], List[str]]:
        """Collect deduplicated (all_samples, active_samples) from *raw_df* and *ctx.state*."""
        all_list: List[str] = []
        seen_norm: set[str] = set()

        def _add_candidate(val: Any) -> None:
            if val is None:
                return
            text = str(val).strip()
            if not text:
                return
            norm = _normalize_sample_name(text) or text
            if text not in all_list and norm not in seen_norm:
                all_list.append(text)
                seen_norm.add(norm)

        if raw_df is not None and not raw_df.empty:
            scol = find_sample_column(raw_df)
            if scol is not None:
                for val in raw_df[scol].dropna().unique():
                    _add_candidate(val)

        active_list: List[str] = []
        state = getattr(self.ctx, "state", None) if self.ctx is not None else None
        if state is not None:
            smap = getattr(state, "sample_layers_map", None) or {}
            mimgs = getattr(state, "multi_sample_images", None) or {}
            fmap = getattr(state, "file_map", None) or {}
            for k in smap.keys():
                _add_candidate(k)
            for k in mimgs.keys():
                _add_candidate(k)
            for k in fmap.keys():
                _add_candidate(k)

            if smap:
                active_list = [str(k).strip() for k in smap.keys() if str(k).strip()]
            elif getattr(state, "current_sample_name", None):
                cur = str(state.current_sample_name).strip()
                if cur:
                    _add_candidate(cur)
                    active_list = [cur]

        return all_list, active_list

    def _sync_summary_label(self, raw_df: Optional[pd.DataFrame] = None) -> None:
        if not hasattr(self, "lbl_summary"):
            return
        df = raw_df
        if df is None and hasattr(self, "manual_gating"):
            df = self.manual_gating.get_active_dataframe()
        h_cnt = (
            len(self.manual_gating.hierarchy_root.get_all_nodes()) - 1
            if hasattr(self, "manual_gating")
            else 0
        )
        mode = (
            self.sample_scope_bar.get_scope_mode()
            if hasattr(self, "sample_scope_bar")
            else SCOPE_ALL
        )
        resolved = (
            self.sample_scope_bar.resolve_samples()
            if hasattr(self, "sample_scope_bar")
            else []
        )
        if df is not None and not df.empty:
            self.lbl_summary.setText(
                f"Gating: Ready | Hierarchy: {h_cnt} gates | "
                f"Dataset: {len(df):,} cells | Scope: {mode} ({len(resolved)})"
            )
        else:
            self.lbl_summary.setText(
                f"Gating: Ready | Hierarchy: {h_cnt} gates | Scope: {mode}"
            )

    def sync_sample_scope(self, df: Optional[pd.DataFrame] = None) -> List[str]:
        """Synchronize ``self.sample_scope_bar`` and ``ManualGatingWidget`` scope."""
        raw_df = df
        if raw_df is None and hasattr(self, "manual_gating"):
            raw_df = self.manual_gating.get_active_dataframe()
        all_samples, active_samples = self._collect_samples_from_state(raw_df)
        if hasattr(self, "sample_scope_bar"):
            self.sample_scope_bar.set_samples(all_samples, active_samples, emit=False)
            resolved = self.sample_scope_bar.resolve_samples()
            mode = self.sample_scope_bar.get_scope_mode()
            if hasattr(self, "manual_gating") and not self._syncing_scope:
                self._syncing_scope = True
                try:
                    self.manual_gating.set_scope_samples(mode, resolved, emit=False)
                finally:
                    self._syncing_scope = False
            self._sync_summary_label(raw_df)
            return resolved
        return []

    def _on_sample_scope_changed(self, mode: str, resolved_samples: List[str]) -> None:
        if self._syncing_scope:
            return
        self._syncing_scope = True
        try:
            if hasattr(self, "manual_gating"):
                self.manual_gating.set_scope_samples(mode, resolved_samples, emit=False)
            if hasattr(self, "combo_cluster_scope"):
                self.combo_cluster_scope.blockSignals(True)
                self.combo_cluster_scope.setCurrentText(mode)
                self.combo_cluster_scope.blockSignals(False)
            if hasattr(self, "list_stellar_target_samples") and mode != SCOPE_ALL:
                for i in range(self.list_stellar_target_samples.count()):
                    it = self.list_stellar_target_samples.item(i)
                    s_name = it.text().strip()
                    matched = any(
                        self._sample_names_match(s_name, t) for t in resolved_samples
                    )
                    it.setCheckState(Qt.Checked if matched else Qt.Unchecked)
            self._sync_summary_label()
            iris_log(
                "IRIS-Phenotyper",
                "Scope",
                f"Sample scope updated -> '{mode}' ({len(resolved_samples)} sample(s)).",
            )
        finally:
            self._syncing_scope = False

    def _on_manual_gating_scope_changed(self, scope_text: str) -> None:
        if self._syncing_scope or not hasattr(self, "sample_scope_bar"):
            return
        self._syncing_scope = True
        try:
            if scope_text.startswith("Selected"):
                self.sample_scope_bar.set_scope_mode(SCOPE_SELECTED, emit=False)
                sel = self.manual_gating._get_selected_samples()
                if sel:
                    self.sample_scope_bar.set_checked_samples(sel, emit=False)
            elif scope_text.startswith("Active"):
                self.sample_scope_bar.set_scope_mode(SCOPE_ACTIVE, emit=False)
            else:
                self.sample_scope_bar.set_scope_mode(SCOPE_ALL, emit=False)
            self._sync_summary_label()
        finally:
            self._syncing_scope = False

    def _resolve_scoped_rows_and_df(
        self,
        raw_df: Optional[pd.DataFrame],
    ) -> Tuple[np.ndarray, Optional[pd.DataFrame], str, List[str]]:
        """Resolve ``(row_mask, scoped_df, scope_desc, resolved_samples)`` via ``sample_scope_bar``."""
        if raw_df is None or raw_df.empty:
            return np.zeros(0, dtype=bool), raw_df, "no data", []

        if hasattr(self, "sample_scope_bar"):
            all_samples, active_samples = self._collect_samples_from_state(raw_df)
            if not self.sample_scope_bar._all_samples and all_samples:
                self.sample_scope_bar.set_samples(all_samples, active_samples, emit=False)
            else:
                self.sample_scope_bar.set_active_samples(active_samples, emit=False)

            mode = self.sample_scope_bar.get_scope_mode()
            resolved_samples = self.sample_scope_bar.resolve_samples()

            if mode == SCOPE_ALL:
                row_mask = np.ones(len(raw_df), dtype=bool)
                scoped_df = self.sample_scope_bar.filter_dataframe(raw_df)
                scope_desc = (
                    f"all {len(resolved_samples)} sample(s)"
                    if resolved_samples
                    else "all samples"
                )
                return row_mask, scoped_df, scope_desc, resolved_samples

            scol = find_sample_column(raw_df)
            if scol is not None:
                tmp_df = raw_df[[scol]].copy()
                tmp_df.index = pd.RangeIndex(len(raw_df))
                filtered_idx = self.sample_scope_bar.filter_dataframe(
                    tmp_df, sample_col=scol
                ).index
                row_mask = np.zeros(len(raw_df), dtype=bool)
                if len(filtered_idx) > 0:
                    row_mask[filtered_idx.to_numpy(dtype=int)] = True
                scoped_df = raw_df.iloc[row_mask].copy()
            elif mode == SCOPE_SELECTED and not resolved_samples:
                row_mask = np.zeros(len(raw_df), dtype=bool)
                scoped_df = raw_df.iloc[0:0].copy()
            else:
                row_mask = np.ones(len(raw_df), dtype=bool)
                scoped_df = raw_df.copy()

            if mode == SCOPE_ACTIVE:
                scope_desc = (
                    f"active ({', '.join(resolved_samples)})"
                    if resolved_samples
                    else "active (none)"
                )
            else:
                preview = ", ".join(resolved_samples[:3])
                if len(resolved_samples) > 3:
                    preview += ", ..."
                scope_desc = (
                    f"{len(resolved_samples)} selected ({preview})"
                    if resolved_samples
                    else "0 selected"
                )
            return row_mask, scoped_df, scope_desc, resolved_samples

        return np.ones(len(raw_df), dtype=bool), raw_df.copy(), "all samples", []

    @staticmethod
    def _assign_scoped_column(
        raw_df: pd.DataFrame,
        row_mask: np.ndarray,
        col: str,
        values: Any,
        *,
        default_value: Any,
    ) -> None:
        """Write scoped predictions to ``raw_df.loc[row_mask, col]`` cleanly."""
        if col not in raw_df.columns:
            raw_df[col] = default_value
        elif raw_df[col].dtype.name == "category":
            raw_df[col] = raw_df[col].astype(object)
        raw_df.loc[row_mask, col] = values

    @staticmethod
    def _lookup_dict_by_sample(mapping: Optional[Dict[str, Any]], sample_name: str) -> Any:
        if not mapping:
            return None
        if sample_name in mapping:
            return mapping[sample_name]
        target_norm = _normalize_sample_name(sample_name)
        for k, v in mapping.items():
            if str(k).strip() == str(sample_name).strip():
                return v
            if target_norm and _normalize_sample_name(k) == target_norm:
                return v
        return None

    @staticmethod
    def _count_mask_cells(mask_path: Path) -> Optional[int]:
        """Count distinct positive instance IDs in the combined whole-cell mask."""
        try:
            from iris_viewer.io.loaders import load_existing_mask

            raw = load_existing_mask(mask_path)
            combined = combine_whole_cell_mask(raw)
            if combined is None or combined.size == 0:
                return 0
            max_v = int(combined.max())
            if max_v <= 0:
                return 0
            if (
                np.issubdtype(combined.dtype, np.unsignedinteger)
                or (np.issubdtype(combined.dtype, np.integer) and int(combined.min()) >= 0)
            ) and max_v <= 2_000_000:
                bins = np.bincount(combined.ravel())
                return int(np.count_nonzero(bins[1:] > 0))
            uniq = np.unique(combined)
            return int(np.count_nonzero(uniq > 0))
        except Exception:
            return None

    def _expected_cell_count_for_sample(
        self,
        sample_name: str,
        *,
        img_path: Optional[Path] = None,
        df_override: Optional[pd.DataFrame] = None,
    ) -> Optional[int]:
        """Return expected cell count for *sample_name* from active IRIS dataframe."""
        state = getattr(self.ctx, "state", None) if self.ctx is not None else None
        norm_name = _normalize_sample_name(sample_name) or sample_name
        img_stem = img_path.stem if img_path is not None else ""
        img_stem_norm = (
            _normalize_sample_name(img_path.name) or img_stem
            if img_path is not None
            else ""
        )

        if state is not None:
            resolved_dfs = getattr(state, "resolved_dfs", None) or {}
            for probe in (sample_name, norm_name, img_stem, img_stem_norm):
                if not probe:
                    continue
                sub = self._lookup_dict_by_sample(resolved_dfs, probe)
                if isinstance(sub, pd.DataFrame) and not sub.empty:
                    return int(len(sub))

        df: Optional[pd.DataFrame] = df_override
        if (df is None or df.empty) and hasattr(self, "manual_gating"):
            try:
                df = self.manual_gating.get_active_dataframe()
            except Exception:
                df = None
        if (df is None or df.empty) and state is not None:
            getter = getattr(state, "get_active_df", None)
            if callable(getter):
                df = getter()
            if df is None or df.empty:
                for attr in ("master_df", "features_df", "current_mapped_df"):
                    cand = getattr(state, attr, None)
                    if cand is not None and not cand.empty:
                        df = cand
                        break
        if df is None or df.empty:
            return None

        scol = find_sample_column(df)
        if scol is None and "file" in df.columns:
            scol = "file"
        file_map = (getattr(state, "file_map", None) or {}) if state is not None else {}

        if scol is not None:
            target_raw = {
                str(k).strip()
                for k in (sample_name, norm_name, img_stem, img_stem_norm)
                if str(k or "").strip()
            }
            target_norm = {
                _normalize_sample_name(k)
                for k in (sample_name, norm_name, img_stem, img_stem_norm)
                if _normalize_sample_name(k)
            }
            s_vals = df[scol].astype(str).str.strip()
            mask = s_vals.isin(target_raw)
            if target_norm:
                mask = mask | s_vals.map(_normalize_sample_name).isin(target_norm)
            cnt = int(mask.sum())
            if cnt > 0:
                return cnt
            if df[scol].nunique(dropna=True) <= 1 and len(file_map) <= 1:
                return int(len(df))
            return None

        if len(file_map) <= 1:
            return int(len(df))
        return None

    @_ClassOrInstanceMethod
    def _find_companion_mask_path(
        panel_inst: Optional["PhenotyperPanelWidget"],
        sample_name: str,
        img_path: Path,
        expected_cell_count: Optional[int] = None,
    ) -> Optional[Path]:
        norm_name = _normalize_sample_name(sample_name) or sample_name
        img_stem_norm = _normalize_sample_name(img_path.name) or img_path.stem
        root_candidates = [
            img_path.parent / f"{sample_name}_mask.tiff",
            img_path.parent / f"{sample_name}_mask.tif",
            img_path.parent / f"{norm_name}_mask.tiff",
            img_path.parent / f"{norm_name}_mask.tif",
            img_path.parent / f"{img_path.stem}_mask.tiff",
            img_path.parent / f"{img_path.stem}_mask.tif",
            img_path.with_name(f"{sample_name}_segmentation_mask.tiff"),
            img_path.with_name(f"{sample_name}_segmentation_mask.tif"),
            img_path.with_name(f"{norm_name}_segmentation_mask.tiff"),
            img_path.with_name(f"{norm_name}_segmentation_mask.tif"),
        ]

        excluded_names = {
            "exclusion_mask.tiff",
            "exclusion_mask.tif",
            "annotated_regions_mask.tiff",
            "annotated_regions_mask.tif",
        }

        def _is_excluded(pipeline_name: str, cand: Path) -> bool:
            low_name = cand.name.lower()
            low_pipe = str(pipeline_name or "").strip().lower()
            if cand.name.startswith(".") or low_name in excluded_names:
                return True
            if "exclusion_mask" in low_name or "annotated_regions_mask" in low_name:
                return True
            if "exclusion_mask" in low_pipe or "annotated_regions_mask" in low_pipe:
                return True
            return False

        def _rank_pipeline_mask(pipeline_name: str, cand: Path) -> Tuple[int, str]:
            pname = str(pipeline_name or "").strip().lower().replace("_", " ")
            fname = cand.name.lower()
            combined = f"{pname} {fname}"
            if "final curated" in combined or "final_curated" in fname:
                prio = 0
            elif "whole cell" in combined or "whole_cell" in fname:
                prio = 1
            elif "cellpose" in combined:
                prio = 2
            elif "stardist" in combined:
                prio = 3
            elif "instanseg" in combined:
                prio = 4
            elif "cyto" in combined:
                prio = 5
            else:
                prio = 6
            return (prio, fname)

        best_by_path: Dict[Path, Tuple[Tuple[int, int, str], Path]] = {}

        def _add_candidate(rank_tuple: Tuple[int, int, str], cand: Path) -> None:
            if not cand.is_file():
                return
            try:
                key = cand.resolve()
            except OSError:
                key = cand
            prev = best_by_path.get(key)
            if prev is None or rank_tuple < prev[0]:
                best_by_path[key] = (rank_tuple, cand)

        for idx, cand in enumerate(root_candidates):
            if cand.is_file():
                _add_candidate((-1, idx, cand.name.lower()), cand)

        target_keys = {
            str(k).strip().lower()
            for k in (sample_name, norm_name, img_stem_norm, img_path.stem)
            if str(k or "").strip()
        }
        target_norms = {
            _normalize_sample_name(k).lower()
            for k in (sample_name, norm_name, img_stem_norm, img_path.stem)
            if _normalize_sample_name(k)
        }

        try:
            from iris_viewer.io.mask_store import discover_saved_masks_in_directory

            discovered = discover_saved_masks_in_directory(img_path.parent) or {}
            for disc_sample, pipe_map in discovered.items():
                ds_str = str(disc_sample or "").strip()
                ds_norm = _normalize_sample_name(ds_str).lower()
                if ds_str.lower() not in target_keys and ds_norm not in target_norms:
                    continue
                if not isinstance(pipe_map, dict):
                    continue
                for p_name, p_path in pipe_map.items():
                    cand = Path(p_path)
                    if not cand.is_file() or _is_excluded(str(p_name), cand):
                        continue
                    prio, fname = _rank_pipeline_mask(str(p_name), cand)
                    _add_candidate((prio, 0, fname), cand)
        except Exception:
            pass

        iris_masks_dir = img_path.parent / "iris_masks"
        if iris_masks_dir.is_dir():
            dir_names: List[str] = []
            for cand_name in (sample_name, norm_name, img_stem_norm, img_path.stem):
                cleaned = str(cand_name or "").strip()
                if cleaned and cleaned not in dir_names:
                    dir_names.append(cleaned)
            for d_name in dir_names:
                sample_dir = iris_masks_dir / d_name
                if not sample_dir.is_dir():
                    continue
                for cand in sorted(sample_dir.iterdir()):
                    if not cand.is_file() or _is_excluded("", cand):
                        continue
                    low = cand.name.lower()
                    if low.endswith((".tiff", ".tif")) and (
                        "_mask." in low
                        or low.endswith(("_mask.tiff", "_mask.tif"))
                        or "whole_cell" in low
                        or "cellpose" in low
                        or "stardist" in low
                        or "instanseg" in low
                        or "final_curated" in low
                        or low in ("mask.tiff", "mask.tif")
                    ):
                        prio, fname = _rank_pipeline_mask(cand.stem, cand)
                        _add_candidate((prio, 1, fname), cand)

        if panel_inst is not None and getattr(panel_inst, "ctx", None) is not None:
            st = getattr(panel_inst.ctx, "state", None)
            s_idx = getattr(st, "saved_mask_index", None) if st is not None else None
            if isinstance(s_idx, dict):
                for idx_sample, pipe_map in s_idx.items():
                    ds_str = str(idx_sample or "").strip()
                    ds_norm = _normalize_sample_name(ds_str).lower()
                    if ds_str.lower() not in target_keys and ds_norm not in target_norms:
                        continue
                    if not isinstance(pipe_map, dict):
                        continue
                    for p_name, p_path in pipe_map.items():
                        cand = Path(p_path)
                        if not cand.is_file() or _is_excluded(str(p_name), cand):
                            continue
                        prio, fname = _rank_pipeline_mask(str(p_name), cand)
                        _add_candidate((prio, 2, fname), cand)

        all_cands = sorted(best_by_path.values(), key=lambda item: item[0])
        if not all_cands:
            return None
        if len(all_cands) == 1:
            return all_cands[0][1]

        expected = expected_cell_count
        if expected is None and panel_inst is not None:
            expected = panel_inst._expected_cell_count_for_sample(
                sample_name, img_path=img_path
            )
        if expected is not None and expected > 0:
            best_score: Optional[Tuple[int, Tuple[int, int, str]]] = None
            best_path: Optional[Path] = None
            for prio_tuple, cand_path in all_cands:
                n_cells = PhenotyperPanelWidget._count_mask_cells(cand_path)
                diff = abs(n_cells - expected) if n_cells is not None else 10**12
                score = (diff, prio_tuple)
                if best_score is None or score < best_score:
                    best_score = score
                    best_path = cand_path
            if best_path is not None:
                return best_path

        return all_cands[0][1]

    @staticmethod
    def _combine_nuc_cyto_masks(
        nuc_mask: Any,
        cyto_mask: Any,
    ) -> Optional[np.ndarray]:
        """Combine nuclear and cytoplasm masks into one solid whole-cell 2D array."""
        nuc_2d = PhenotyperPanelWidget._coerce_2d_mask(nuc_mask) if nuc_mask is not None else None
        cyto_2d = PhenotyperPanelWidget._coerce_2d_mask(cyto_mask) if cyto_mask is not None else None
        if nuc_2d is not None and nuc_2d.size > 0 and cyto_2d is not None and cyto_2d.size > 0:
            if nuc_2d.shape == cyto_2d.shape:
                return np.where(cyto_2d > 0, cyto_2d, nuc_2d)
            return cyto_2d if np.max(cyto_2d) > 0 else nuc_2d
        if cyto_2d is not None and cyto_2d.size > 0:
            return cyto_2d
        if nuc_2d is not None and nuc_2d.size > 0:
            return nuc_2d
        return None

    @staticmethod
    def _extract_mask_from_batch(
        batch_entry: Any,
        *,
        preferred_method: Optional[str] = None,
    ) -> Optional[np.ndarray]:
        if batch_entry is None:
            return None
        if not isinstance(batch_entry, dict):
            return PhenotyperPanelWidget._coerce_2d_mask(batch_entry)

        mask_keys = ("cytoplasm", "cytoplasm_mask", "nuclear", "nuclear_mask", "mask")
        if any(k in batch_entry for k in mask_keys):
            nuc_raw = next(
                (batch_entry[k] for k in ("nuclear", "nuclear_mask") if batch_entry.get(k) is not None),
                None,
            )
            cyto_raw = next(
                (
                    batch_entry[k]
                    for k in ("cytoplasm", "cytoplasm_mask")
                    if batch_entry.get(k) is not None
                ),
                None,
            )
            gen_raw = batch_entry.get("mask")
            if nuc_raw is not None or cyto_raw is not None:
                combined = PhenotyperPanelWidget._combine_nuc_cyto_masks(nuc_raw, cyto_raw)
                if combined is not None and combined.size > 0 and np.max(combined) > 0:
                    return combined
                if gen_raw is not None:
                    gen_2d = PhenotyperPanelWidget._coerce_2d_mask(gen_raw)
                    if gen_2d is not None and gen_2d.size > 0 and np.max(gen_2d) > 0:
                        return gen_2d
                return combined
            if gen_raw is not None:
                return PhenotyperPanelWidget._coerce_2d_mask(gen_raw)
            return None

        # Nested method/pipeline dictionary (e.g. state.segmentation_results or batch_results[sample])
        ordered_keys: List[Any] = []
        for pref in (preferred_method, "Final Curated", "Whole Cell"):
            if pref and pref in batch_entry and pref not in ordered_keys:
                ordered_keys.append(pref)
        for k in batch_entry.keys():
            if k not in ordered_keys:
                ordered_keys.append(k)

        fallback_mask: Optional[np.ndarray] = None
        for key in ordered_keys:
            val = batch_entry.get(key)
            if isinstance(val, dict) or hasattr(val, "shape") or hasattr(val, "compute"):
                sub = PhenotyperPanelWidget._extract_mask_from_batch(
                    val, preferred_method=preferred_method
                )
                if sub is not None and sub.size > 0:
                    if np.max(sub) > 0:
                        return sub
                    if fallback_mask is None:
                        fallback_mask = sub
        return fallback_mask

    @classmethod
    def _extract_active_mask(cls, state: Any) -> Optional[np.ndarray]:
        """Extract active whole-cell 2D segmentation mask from IrisViewerState or mock."""
        active_method = getattr(state, "active_segmentation_method", None)
        empty_fallback: Optional[np.ndarray] = None
        get_masks = getattr(state, "get_active_masks", None)
        if callable(get_masks):
            res = get_masks()
            if isinstance(res, tuple):
                nuc_mask = res[0] if len(res) > 0 else None
                cyto_mask = res[1] if len(res) > 1 else None
                combined = cls._combine_nuc_cyto_masks(nuc_mask, cyto_mask)
                if combined is not None and combined.size > 0:
                    if np.max(combined) > 0:
                        return combined
                    empty_fallback = combined
            elif res is not None:
                coerced = cls._coerce_2d_mask(res)
                if coerced is not None and coerced.size > 0:
                    if np.max(coerced) > 0:
                        return coerced
                    empty_fallback = coerced

        nuc = getattr(state, "nuclear_mask", None)
        cur = getattr(state, "current_mask", None)
        cyto = getattr(state, "cytoplasm_mask", None)
        nuc_eff = nuc if nuc is not None else cur
        if nuc_eff is not None or cyto is not None:
            combined_attr = cls._combine_nuc_cyto_masks(nuc_eff, cyto)
            if combined_attr is not None and combined_attr.size > 0:
                if np.max(combined_attr) > 0:
                    return combined_attr
                if empty_fallback is None:
                    empty_fallback = combined_attr

        seg_mask = cls._extract_mask_from_batch(
            getattr(state, "segmentation_results", None),
            preferred_method=active_method,
        )
        if seg_mask is not None:
            return seg_mask
        return empty_fallback

    @staticmethod
    def _coerce_2d_mask(msk: Any) -> Optional[np.ndarray]:
        if msk is None:
            return None
        if isinstance(msk, dict):
            return PhenotyperPanelWidget._extract_mask_from_batch(msk)
        combined = combine_whole_cell_mask(msk)
        if combined is not None:
            return combined
        raw = msk.compute() if hasattr(msk, "compute") else msk
        arr = np.squeeze(np.asarray(raw))
        if arr.ndim == 3:
            if arr.shape[0] >= 2:
                return np.where(arr[1] > 0, arr[1], arr[0])
            return arr[0]
        return arr

    @staticmethod
    def _coerce_chw_image(img: Any, mask_hw: Optional[np.ndarray] = None) -> Any:
        is_lazy = hasattr(img, "compute")
        arr = img if is_lazy else np.asarray(img)
        while arr.ndim > 3 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim == 4:
            arr = arr[0]
        if arr.ndim == 2:
            return arr[np.newaxis, ...]
        if arr.ndim == 3:
            if mask_hw is not None and getattr(mask_hw, "ndim", 0) == 2:
                mh, mw = int(mask_hw.shape[0]), int(mask_hw.shape[1])
                if (
                    arr.shape[0] == mh
                    and arr.shape[1] == mw
                    and arr.shape[2] <= 64
                    and arr.shape[2] != mh
                ):
                    return arr.transpose((2, 0, 1)) if is_lazy else np.moveaxis(arr, -1, 0)
                if arr.shape[1] == mh and arr.shape[2] == mw:
                    return arr
            if arr.shape[2] <= 64 and (
                (arr.shape[0] > 64 and arr.shape[1] > 64)
                or (arr.shape[0] > arr.shape[2] and arr.shape[1] > arr.shape[2])
                or (arr.shape[-1] in (3, 4) and arr.shape[0] > 4)
            ):
                return arr.transpose((2, 0, 1)) if is_lazy else np.moveaxis(arr, -1, 0)
        return arr

    @classmethod
    def _extract_sample_mem_mask(
        cls,
        state: Any,
        sample_name: str,
    ) -> Optional[np.ndarray]:
        """Resolve in-memory sample mask, preferring combined nuc+cyto over nuclear-only."""
        masks_map = getattr(state, "masks_map", None) or {}
        batch_res = getattr(state, "batch_results", None) or {}
        active_method = getattr(state, "active_segmentation_method", None)
        masks_entry = cls._lookup_dict_by_sample(masks_map, sample_name)
        batch_entry = cls._lookup_dict_by_sample(batch_res, sample_name)
        if isinstance(masks_entry, dict) or (
            masks_entry is not None and np.ndim(masks_entry) >= 3
        ):
            m_val = cls._extract_mask_from_batch(
                masks_entry, preferred_method=active_method
            )
            if m_val is not None:
                return m_val
        b_val = cls._extract_mask_from_batch(
            batch_entry, preferred_method=active_method
        )
        if b_val is not None:
            return b_val
        return cls._extract_mask_from_batch(
            masks_entry, preferred_method=active_method
        )

    def _can_resolve_fovs(self, target_samples: Optional[Sequence[str]] = None) -> bool:
        """Fast check (no disk TIFF reads) whether at least one scoped FOV has image+mask."""
        if self.ctx is None or getattr(self.ctx, "state", None) is None:
            return False
        state = self.ctx.state
        raw_img = getattr(state, "raw_image", None)
        multi_imgs = getattr(state, "multi_sample_images", None) or {}
        masks_map = getattr(state, "masks_map", None) or {}
        batch_res = getattr(state, "batch_results", None) or {}
        file_map = getattr(state, "file_map", None) or {}

        samples = list(target_samples) if target_samples is not None else []
        if not samples and hasattr(self, "sample_scope_bar") and self.sample_scope_bar._all_samples:
            samples = self.sample_scope_bar.resolve_samples()

        def _has_stored_mask(sname: str) -> bool:
            return (
                self._extract_mask_from_batch(self._lookup_dict_by_sample(masks_map, sname))
                is not None
                or self._extract_mask_from_batch(self._lookup_dict_by_sample(batch_res, sname))
                is not None
            )

        if not samples:
            if raw_img is not None and self._extract_active_mask(state) is not None:
                return True
            for sname, img in multi_imgs.items():
                if img is not None and _has_stored_mask(sname):
                    return True
            for sname, fpath in file_map.items():
                p = Path(fpath)
                if p.is_file() and (
                    _has_stored_mask(sname)
                    or self._find_companion_mask_path(sname, p) is not None
                ):
                    return True
            return False

        cur_name = getattr(state, "current_sample_name", None)
        for sname in samples:
            if raw_img is not None and (cur_name is None or self._sample_names_match(sname, cur_name)):
                if self._extract_active_mask(state) is not None or _has_stored_mask(sname):
                    return True
            if self._lookup_dict_by_sample(multi_imgs, sname) is not None and _has_stored_mask(sname):
                return True
            fpath = self._lookup_dict_by_sample(file_map, sname)
            if fpath is not None:
                p = Path(fpath)
                if p.is_file() and (
                    _has_stored_mask(sname)
                    or self._find_companion_mask_path(sname, p) is not None
                ):
                    return True
        return False

    @classmethod
    def _load_fov_from_state(
        cls,
        sample_name: Optional[str],
        state: Any,
        *,
        load_from_disk: bool = True,
        require_mask: bool = True,
        expected_cell_count: Optional[int] = None,
    ) -> Optional[Tuple[Optional[str], Any, Optional[np.ndarray]]]:
        """Resolve ``(sample_name, (C, H, W) image, (H, W) mask or None)`` from a state object."""
        raw_img = getattr(state, "raw_image", None)
        cur_name = getattr(state, "current_sample_name", None)
        multi_imgs = getattr(state, "multi_sample_images", None) or {}
        file_map = getattr(state, "file_map", None) or {}

        def _load_disk_mask_for(sname: Optional[str]) -> Optional[np.ndarray]:
            if not load_from_disk or sname is None:
                return None
            fpath = cls._lookup_dict_by_sample(file_map, sname)
            if fpath is None:
                return None
            img_path = Path(fpath)
            if not img_path.is_file():
                return None
            mask_path = cls._find_companion_mask_path(
                sname, img_path, expected_cell_count=expected_cell_count
            )
            if mask_path is None:
                pipe_map = cls._lookup_dict_by_sample(
                    getattr(state, "saved_mask_index", None), sname
                )
                if isinstance(pipe_map, dict):
                    for p_path in pipe_map.values():
                        cand = Path(p_path)
                        if cand.is_file():
                            mask_path = cand
                            break
            if mask_path is None:
                return None
            from iris_viewer.io.loaders import load_existing_mask

            return load_existing_mask(mask_path)

        # 1. Check active in-memory raw_image + active mask when matching active sample
        if raw_img is not None and (
            sample_name is None
            or cur_name is None
            or cls._sample_names_match(sample_name, cur_name)
        ):
            lookup_name = sample_name or (str(cur_name) if cur_name is not None else None)
            mask = cls._extract_active_mask(state)
            if mask is None and lookup_name is not None:
                mask = cls._extract_sample_mem_mask(state, lookup_name)
            if mask is None:
                mask = _load_disk_mask_for(lookup_name)
            if mask is not None or not require_mask:
                mask_hw = cls._coerce_2d_mask(mask) if mask is not None else None
                img_in = raw_img if hasattr(raw_img, "compute") else np.asarray(raw_img)
                return (
                    sample_name or cur_name,
                    cls._coerce_chw_image(img_in, mask_hw=mask_hw),
                    mask_hw,
                )

        if sample_name is None:
            return None

        # 2. Check multi_sample_images + masks_map / batch_results
        img_in_mem = cls._lookup_dict_by_sample(multi_imgs, sample_name)
        mask_in_mem = cls._extract_sample_mem_mask(state, sample_name)
        if img_in_mem is not None:
            if mask_in_mem is None:
                mask_in_mem = _load_disk_mask_for(sample_name)
            if mask_in_mem is not None or not require_mask:
                mask_hw = cls._coerce_2d_mask(mask_in_mem) if mask_in_mem is not None else None
                img_in = img_in_mem if hasattr(img_in_mem, "compute") else np.asarray(img_in_mem)
                return (
                    sample_name,
                    cls._coerce_chw_image(img_in, mask_hw=mask_hw),
                    mask_hw,
                )

        # 3. Load from disk via file_map (lazy Dask image + companion/curated mask)
        if load_from_disk:
            fpath = cls._lookup_dict_by_sample(file_map, sample_name)
            if fpath is not None:
                img_path = Path(fpath)
                if img_path.is_file():
                    from iris_viewer.io.loaders import load_multichannel_tiff

                    msk = mask_in_mem
                    if msk is None:
                        msk = _load_disk_mask_for(sample_name)
                    if msk is not None or not require_mask:
                        da_img, _ = load_multichannel_tiff(img_path)
                        slice_fn = getattr(state, "slice_selected_channels", None)
                        if callable(slice_fn):
                            da_img = slice_fn(sample_name, da_img)
                        mask_hw = cls._coerce_2d_mask(msk) if msk is not None else None
                        img_in = da_img if hasattr(da_img, "compute") else np.asarray(da_img)
                        return (
                            sample_name,
                            cls._coerce_chw_image(img_in, mask_hw=mask_hw),
                            mask_hw,
                        )
        return None

    def _load_fov_for_sample(
        self,
        sample_name: Optional[str],
        state: Any,
        *,
        load_from_disk: bool = True,
        require_mask: bool = True,
    ) -> Optional[Tuple[Optional[str], Any, Optional[np.ndarray]]]:
        """Resolve (sample_name, (C, H, W) image (lazy if Dask), (H, W) mask or None)."""
        expected_count: Optional[int] = None
        if sample_name is not None:
            file_map = getattr(state, "file_map", None) or {}
            fpath = self._lookup_dict_by_sample(file_map, sample_name)
            img_path = Path(fpath) if fpath is not None else None
            expected_count = self._expected_cell_count_for_sample(sample_name, img_path=img_path)
        return self._load_fov_from_state(
            sample_name,
            state,
            load_from_disk=load_from_disk,
            require_mask=require_mask,
            expected_cell_count=expected_count,
        )

    def _snapshot_fov_state(
        self,
        df_snap: Optional[pd.DataFrame],
        target_samples: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Capture an immutable FOV state snapshot on the Qt main thread before worker launch."""
        samples = list(target_samples) if target_samples is not None else []
        if not samples and hasattr(self, "sample_scope_bar") and self.sample_scope_bar._all_samples:
            samples = list(self.sample_scope_bar.resolve_samples())

        state = getattr(self.ctx, "state", None) if self.ctx is not None else None
        if "_resolve_active_fovs" in self.__dict__:
            prefetched_fovs = self._resolve_active_fovs(
                target_samples=target_samples, load_from_disk=True
            )
            state_markers = list(getattr(state, "markers", []) or []) if state is not None else []
            panel_markers = self._resolve_panel_markers(df_snap) if df_snap is not None else []
            prefetched_channels = (
                self._resolve_channel_names_for_image(df_snap, int(prefetched_fovs[0][1].shape[0]))
                if prefetched_fovs
                and df_snap is not None
                and "_resolve_channel_names_for_image" in self.__dict__
                else None
            )
            return {
                "prefetched_fovs": list(prefetched_fovs),
                "prefetched_channel_names": prefetched_channels,
                "state_markers": state_markers,
                "panel_markers": panel_markers,
            }

        if state is None:
            return {"state": None, "samples": samples, "expected_counts": {}}

        raw_img = getattr(state, "raw_image", None)
        cur_name = getattr(state, "current_sample_name", None)
        active_mask = self._extract_active_mask(state)
        multi_imgs = dict(getattr(state, "multi_sample_images", None) or {})
        masks_map = dict(getattr(state, "masks_map", None) or {})
        batch_res = dict(getattr(state, "batch_results", None) or {})
        file_map = {
            str(k): str(v) for k, v in (getattr(state, "file_map", None) or {}).items()
        }
        active_method = getattr(state, "active_segmentation_method", None)
        state_markers = list(getattr(state, "markers", []) or [])
        panel_markers = self._resolve_panel_markers(df_snap) if df_snap is not None else []

        candidate_samples: List[str] = []
        for s in [*samples, cur_name, *multi_imgs.keys(), *file_map.keys()]:
            if s and str(s) not in candidate_samples:
                candidate_samples.append(str(s))

        expected_counts: Dict[str, Optional[int]] = {}
        for sname in candidate_samples:
            fpath = self._lookup_dict_by_sample(file_map, sname)
            img_path = Path(fpath) if fpath is not None else None
            expected_counts[sname] = self._expected_cell_count_for_sample(
                sname, img_path=img_path, df_override=df_snap
            )

        state_snap = SimpleNamespace(
            raw_image=raw_img,
            current_sample_name=cur_name,
            nuclear_mask=active_mask,
            current_mask=active_mask,
            cytoplasm_mask=None,
            segmentation_results={},
            multi_sample_images=multi_imgs,
            masks_map=masks_map,
            batch_results=batch_res,
            file_map=file_map,
            active_segmentation_method=active_method,
            markers=state_markers,
        )
        return {
            "state": state_snap,
            "samples": samples,
            "expected_counts": expected_counts,
            "state_markers": state_markers,
            "panel_markers": panel_markers,
        }

    @classmethod
    def _resolve_fovs_from_snapshot(
        cls,
        snapshot: Dict[str, Any],
        *,
        load_from_disk: bool = True,
    ) -> List[Tuple[Optional[str], np.ndarray, np.ndarray]]:
        """Resolve ``(sample_name, (C, H, W) image, (H, W) mask)`` purely from a state snapshot."""
        if "prefetched_fovs" in snapshot:
            return list(snapshot["prefetched_fovs"])
        state = snapshot.get("state")
        if state is None:
            return []

        expected_counts: Dict[str, Optional[int]] = snapshot.get("expected_counts") or {}
        samples: List[str] = list(snapshot.get("samples") or [])

        def _materialize_fov(
            item: Tuple[Optional[str], Any, Optional[np.ndarray]],
        ) -> Tuple[Optional[str], np.ndarray, np.ndarray]:
            sname, img_arr, msk_arr = item
            img_np = np.asarray(img_arr.compute() if hasattr(img_arr, "compute") else img_arr)
            return (sname, img_np, msk_arr)

        if samples:
            fovs: List[Tuple[Optional[str], np.ndarray, np.ndarray]] = []
            for sname in samples:
                loaded = cls._load_fov_from_state(
                    sname,
                    state,
                    load_from_disk=load_from_disk,
                    expected_cell_count=expected_counts.get(sname),
                )
                if loaded is not None:
                    fovs.append(_materialize_fov(loaded))
            if fovs:
                return fovs
            if getattr(state, "raw_image", None) is not None and len(samples) == 1:
                loaded = cls._load_fov_from_state(
                    None,
                    state,
                    load_from_disk=load_from_disk,
                    expected_cell_count=expected_counts.get(samples[0]),
                )
                if loaded is not None:
                    _, img_np, msk_np = _materialize_fov(loaded)
                    return [(samples[0], img_np, msk_np)]
            return fovs

        cur_name = getattr(state, "current_sample_name", None)
        loaded_single = cls._load_fov_from_state(
            cur_name,
            state,
            load_from_disk=load_from_disk,
            expected_cell_count=expected_counts.get(str(cur_name)) if cur_name else None,
        )
        if loaded_single is not None:
            return [_materialize_fov(loaded_single)]

        fovs = []
        multi_imgs = getattr(state, "multi_sample_images", None) or {}
        for sname in multi_imgs.keys():
            loaded = cls._load_fov_from_state(
                sname,
                state,
                load_from_disk=load_from_disk,
                expected_cell_count=expected_counts.get(str(sname)),
            )
            if loaded is not None:
                fovs.append(_materialize_fov(loaded))
        if fovs:
            return fovs

        if load_from_disk:
            file_map = getattr(state, "file_map", None) or {}
            for sname in file_map.keys():
                loaded = cls._load_fov_from_state(
                    sname,
                    state,
                    load_from_disk=True,
                    expected_cell_count=expected_counts.get(str(sname)),
                )
                if loaded is not None:
                    fovs.append(_materialize_fov(loaded))
        return fovs

    def _resolve_active_fovs(
        self,
        target_samples: Optional[Sequence[str]] = None,
        *,
        load_from_disk: bool = True,
    ) -> List[Tuple[Optional[str], np.ndarray, np.ndarray]]:
        """Resolve scoped (sample_name, (C, H, W) image, (H, W) mask) tuples from ctx.state."""
        if self.ctx is None or getattr(self.ctx, "state", None) is None:
            return []
        snapshot = self._snapshot_fov_state(None, target_samples=target_samples)
        return self._resolve_fovs_from_snapshot(snapshot, load_from_disk=load_from_disk)

    @staticmethod
    def _channel_names_from_snapshot(
        state_markers: Sequence[str],
        panel_markers: Sequence[str],
        n_channels: int,
    ) -> List[str]:
        markers_list = list(state_markers)
        if len(markers_list) == n_channels:
            return markers_list
        panel_list = list(panel_markers)
        if len(panel_list) == n_channels:
            return panel_list
        if markers_list and len(markers_list) > n_channels:
            return markers_list[:n_channels]
        return [f"Marker_{i}" for i in range(n_channels)]

    def _resolve_channel_names_for_image(
        self,
        raw_df: pd.DataFrame,
        n_channels: int,
    ) -> List[str]:
        state = getattr(self.ctx, "state", None) if self.ctx is not None else None
        state_markers = list(getattr(state, "markers", []) or [])
        panel_markers = self._resolve_panel_markers(raw_df)
        return self._channel_names_from_snapshot(state_markers, panel_markers, n_channels)

    @staticmethod
    def _resolve_fov_mask_ids_for_rows(
        sub_df: pd.DataFrame,
        msk_2d: Optional[np.ndarray],
    ) -> np.ndarray:
        """Resolve per-row mask IDs onto *msk_2d* via ID overlap, coordinates, and centroids."""
        n_rows = len(sub_df)
        if n_rows == 0:
            return np.empty(0, dtype=np.int64)

        mask = combine_whole_cell_mask(msk_2d) if msk_2d is not None else None
        if mask is None or getattr(mask, "ndim", 0) != 2:
            for col in ("ObjectNumber", "Cell_ID", "_orig_object_number", "cell_id"):
                if col in sub_df.columns:
                    vals = pd.to_numeric(sub_df[col], errors="coerce").to_numpy(dtype=np.float64)
                    return np.where(
                        np.isfinite(vals) & (vals > 0), np.rint(vals).astype(np.int64), 0
                    )
            return np.arange(1, n_rows + 1, dtype=np.int64)

        mask_arr = np.asarray(mask)
        unique_ids = np.unique(mask_arr)
        pos_mask_ids = unique_ids[unique_ids > 0].astype(np.int64)
        if pos_mask_ids.size == 0:
            return np.zeros(n_rows, dtype=np.int64)
        pos_mask_set = set(int(v) for v in pos_mask_ids.tolist())

        lower_cols = {str(c).strip().lower(): str(c) for c in sub_df.columns}
        x_col = next(
            (
                lower_cols[k]
                for k in ("voron_x", "pos_x", "centroid_x", "x_cent", "centroid-1", "x")
                if k in lower_cols and pd.api.types.is_numeric_dtype(sub_df[lower_cols[k]])
            ),
            None,
        )
        y_col = next(
            (
                lower_cols[k]
                for k in ("voron_y", "pos_y", "centroid_y", "y_cent", "centroid-0", "y")
                if k in lower_cols and pd.api.types.is_numeric_dtype(sub_df[lower_cols[k]])
            ),
            None,
        )

        direct_ids = np.zeros(n_rows, dtype=np.int64)
        xs = np.empty(0, dtype=np.float64)
        ys = np.empty(0, dtype=np.float64)
        has_coords = x_col is not None and y_col is not None
        h, w = int(mask_arr.shape[0]), int(mask_arr.shape[1])
        if has_coords:
            xs = pd.to_numeric(sub_df[x_col], errors="coerce").to_numpy(dtype=np.float64)
            ys = pd.to_numeric(sub_df[y_col], errors="coerce").to_numpy(dtype=np.float64)
            finite_xy = np.isfinite(xs) & np.isfinite(ys)
            if np.any(finite_xy):
                ix = np.rint(xs[finite_xy]).astype(np.int64)
                iy = np.rint(ys[finite_xy]).astype(np.int64)
                in_bounds = (iy >= 0) & (iy < h) & (ix >= 0) & (ix < w)
                valid_idx = np.flatnonzero(finite_xy)[in_bounds]
                if valid_idx.size > 0:
                    direct_ids[valid_idx] = mask_arr[iy[in_bounds], ix[in_bounds]].astype(
                        np.int64
                    )

        for id_cand in ("ObjectNumber", "Cell_ID", "_orig_object_number", "cell_id"):
            if id_cand not in sub_df.columns:
                continue
            vals = pd.to_numeric(sub_df[id_cand], errors="coerce").to_numpy(dtype=np.float64)
            pos_valid = np.isfinite(vals) & (vals > 0)
            if not np.any(pos_valid):
                continue
            int_vals = np.where(pos_valid, np.rint(vals).astype(np.int64), 0)
            pos_ints = int_vals[pos_valid]
            overlap = sum(1 for v in pos_ints.tolist() if v in pos_mask_set) / len(pos_ints)
            if overlap <= 0.50:
                continue
            if id_cand == "cell_id" and has_coords and np.sum(direct_ids > 0) > 0.50 * n_rows:
                coord_agree = int(np.sum((int_vals == direct_ids) & (direct_ids > 0)))
                if coord_agree <= 0.10 * n_rows:
                    continue
            return int_vals

        if not has_coords:
            if n_rows == pos_mask_ids.size:
                return pos_mask_ids.copy()
            return np.zeros(n_rows, dtype=np.int64)

        resolved = direct_ids.copy()
        for i in np.flatnonzero(resolved <= 0).tolist():
            if not (np.isfinite(xs[i]) and np.isfinite(ys[i])):
                continue
            ix = int(round(float(xs[i])))
            iy = int(round(float(ys[i])))
            y0, y1 = max(0, iy - 6), min(h, iy + 7)
            x0, x1 = max(0, ix - 6), min(w, ix + 7)
            if y1 <= y0 or x1 <= x0:
                continue
            ys_rel, xs_rel = np.nonzero(mask_arr[y0:y1, x0:x1] > 0)
            if ys_rel.size > 0:
                yy = (ys_rel + y0).astype(np.float64)
                xx = (xs_rel + x0).astype(np.float64)
                d2 = (yy - float(ys[i])) ** 2 + (xx - float(xs[i])) ** 2
                min_idx = int(np.argmin(d2))
                if d2[min_idx] <= 36.0 + 1e-9:
                    resolved[i] = int(mask_arr[int(yy[min_idx]), int(xx[min_idx])])

        pos_hits = resolved[resolved > 0]
        needs_1to1 = (pos_hits.size < n_rows) or (np.unique(pos_hits).size < n_rows)
        if needs_1to1 and n_rows == pos_mask_ids.size:
            from scipy.optimize import linear_sum_assignment
            from skimage.measure import regionprops_table

            props = regionprops_table(mask_arr.astype(np.int32), properties=("label", "centroid"))
            centroid_map = {
                int(lbl): (float(cx), float(cy))
                for lbl, cy, cx in zip(props["label"], props["centroid-0"], props["centroid-1"])
            }
            id_to_rows: Dict[int, List[int]] = {}
            for row_i, mid in enumerate(resolved.tolist()):
                if mid > 0:
                    id_to_rows.setdefault(int(mid), []).append(row_i)
            for mid, row_list in id_to_rows.items():
                if len(row_list) <= 1:
                    continue
                cx_m, cy_m = centroid_map.get(mid, (0.0, 0.0))
                best_row = min(
                    row_list,
                    key=lambda r: (
                        (float(xs[r]) - cx_m) ** 2 + (float(ys[r]) - cy_m) ** 2
                        if (np.isfinite(xs[r]) and np.isfinite(ys[r]))
                        else float("inf")
                    ),
                )
                for r in row_list:
                    if r != best_row:
                        resolved[r] = 0

            assigned = {int(v) for v in resolved.tolist() if v > 0}
            unused_ids = [int(mid) for mid in pos_mask_ids.tolist() if int(mid) not in assigned]
            unmatched_rows = np.flatnonzero(resolved <= 0)
            if unmatched_rows.size > 0 and unmatched_rows.size == len(unused_ids):
                row_xy = np.column_stack(
                    (
                        np.nan_to_num(xs[unmatched_rows], nan=0.0),
                        np.nan_to_num(ys[unmatched_rows], nan=0.0),
                    )
                )
                mask_xy = np.asarray(
                    [centroid_map.get(mid, (0.0, 0.0)) for mid in unused_ids],
                    dtype=np.float64,
                )
                cost = (
                    (row_xy[:, None, 0] - mask_xy[None, :, 0]) ** 2
                    + (row_xy[:, None, 1] - mask_xy[None, :, 1]) ** 2
                )
                r_ind, c_ind = linear_sum_assignment(cost)
                unused_arr = np.asarray(unused_ids, dtype=np.int64)
                resolved[unmatched_rows[r_ind]] = unused_arr[c_ind]

        return resolved

    @staticmethod
    def _align_series_to_mask(
        raw_df: pd.DataFrame,
        row_mask: np.ndarray,
        series: pd.Series,
        default_val: Any,
        *,
        msk_2d: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Align a mask-ID-indexed Series onto rows matching *row_mask*."""
        n_sub = int(np.sum(row_mask))
        out = np.full(n_sub, default_val, dtype=object if isinstance(default_val, str) else float)
        if series.empty or n_sub == 0:
            return out

        lookup = {int(k): v for k, v in series.items()}
        if msk_2d is not None:
            sub_ids = PhenotyperPanelWidget._resolve_fov_mask_ids_for_rows(
                raw_df.loc[row_mask], msk_2d
            )
            matched = 0
            for i, cid in enumerate(sub_ids):
                if int(cid) > 0 and int(cid) in lookup:
                    out[i] = lookup[int(cid)]
                    matched += 1
            if matched > 0:
                return out

        id_col = next(
            (c for c in ("ObjectNumber", "Cell_ID", "cell_id") if c in raw_df.columns),
            None,
        )
        if id_col is not None:
            sub_ids = pd.to_numeric(raw_df.loc[row_mask, id_col], errors="coerce").to_numpy()
            matched = 0
            for i, cid in enumerate(sub_ids):
                if np.isfinite(cid) and int(cid) in lookup:
                    out[i] = lookup[int(cid)]
                    matched += 1
            if matched > 0:
                return out

        if len(series) == n_sub:
            return series.to_numpy()
        return out

    def _run_astir(self):
        raw_df = (
            self.manual_gating.get_active_dataframe()
            if hasattr(self, "manual_gating")
            else None
        )
        if raw_df is None or raw_df.empty:
            self.lbl_astir_status.setText("No active cell dataframe available.")
            self.lbl_astir_status.setStyleSheet(f"color: {COLOR_DANGER}; font-size: 11px;")
            return

        row_mask, scoped_df, scope_desc, _resolved = self._resolve_scoped_rows_and_df(raw_df)
        if scoped_df is None or scoped_df.empty or not np.any(row_mask):
            self.lbl_astir_status.setText(f"No cells match sample scope ({scope_desc}).")
            self.lbl_astir_status.setStyleSheet(f"color: {COLOR_DANGER}; font-size: 11px;")
            return

        yaml_text = self.edit_astir_yaml.text().strip() if hasattr(self, "edit_astir_yaml") else ""
        if yaml_text and Path(yaml_text).is_file() and yaml_text != self._astir_yaml_path:
            try:
                self.load_astir_yaml(yaml_text)
            except Exception as exc:
                self.lbl_astir_status.setText(f"ASTIR YAML error: {str(exc)[:60]}")
                self.lbl_astir_status.setStyleSheet(f"color: {COLOR_DANGER}; font-size: 11px;")
                return

        epochs = self.spin_astir_epochs.value()
        lr = self.spin_astir_lr.value()
        batch_size = self.spin_astir_batch.value()
        col = self.txt_astir_col.text().strip() or "ASTIR_CellType"
        cutoff = self.spin_astir_cutoff.value()
        unk_cutoff = self.spin_astir_unk.value()

        markers = self._resolve_panel_markers(scoped_df)
        if not markers:
            self.lbl_astir_status.setText("ASTIR failed: No numeric marker columns detected.")
            self.lbl_astir_status.setStyleSheet(f"color: {COLOR_DANGER}; font-size: 11px;")
            return

        from iris_viewer.core.types import CellTypePanel, CellTypeRule, MarkerPanel
        from iris_viewer.engine.phenotyping.astir_backend import ASTIRBackend

        panel = None
        marker_config = None
        if self._astir_yaml_panel is not None:
            matched_rules = [
                CellTypeRule(
                    cell_type=r.cell_type,
                    markers_positive=[
                        m for m in r.markers_positive if resolve_marker_col(scoped_df, m) is not None
                    ],
                    markers_negative=[
                        m
                        for m in getattr(r, "markers_negative", [])
                        if resolve_marker_col(scoped_df, m) is not None
                    ],
                    parent=r.parent,
                )
                for r in self._astir_yaml_panel.rules
            ]
            matched_rules = [r for r in matched_rules if r.markers_positive]
            if len(matched_rules) >= 2:
                panel = CellTypePanel(rules=matched_rules, panel_file=self._astir_yaml_panel.panel_file)
                marker_config = self._astir_marker_config

        if panel is None:
            tree_nodes = (
                [
                    n
                    for n in self.manual_gating.hierarchy_root.get_all_nodes()
                    if n.parent is not None and n.markers
                ]
                if hasattr(self.manual_gating, "hierarchy_root")
                else []
            )
            rules = []
            if len(tree_nodes) >= 2:
                for n in tree_nodes:
                    rules.append(
                        CellTypeRule(
                            cell_type=n.name,
                            markers_positive=list(n.markers),
                            parent=n.parent.name if n.parent and n.parent.parent else None,
                        )
                    )
            else:
                for m in markers[:10]:
                    rules.append(CellTypeRule(cell_type=f"{m}+ Population", markers_positive=[m]))
            panel = CellTypePanel(rules=rules)

        all_panel_markers = list(
            dict.fromkeys(
                markers
                + [m for r in panel.rules for m in r.markers_positive]
                + [m for r in panel.rules for m in getattr(r, "markers_negative", [])]
            )
        )
        valid_markers = [m for m in all_panel_markers if resolve_marker_col(scoped_df, m) is not None]
        mp = MarkerPanel(markers=valid_markers)
        df_input = self._build_backend_feature_frame(scoped_df, valid_markers)
        cids = ASTIRBackend._cell_ids_from_features(df_input)

        self.btn_run_astir.setEnabled(False)
        self.lbl_astir_status.setText(
            f"Running ASTIR VI optimization ({epochs} epochs, lr={lr}, scope={scope_desc})..."
        )
        self.lbl_astir_status.setStyleSheet("color: #44AAFF; font-size: 11px;")
        iris_log(
            "IRIS-Phenotyper",
            "ASTIR",
            f"Starting ASTIR (epochs={epochs}, lr={lr}) on {len(df_input):,} cells (scope={scope_desc}).",
        )

        def _compute():
            t0 = time.perf_counter()
            backend = ASTIRBackend()
            is_vi_ready = backend.is_vi_available()
            prob_dict = backend.predict(
                df_input,
                cell_type_panel=panel,
                marker_panel=mp,
                marker_config=marker_config,
                max_epochs=epochs,
                learning_rate=lr,
                batch_size=batch_size,
                arcsinh_cofactor=5.0,
                threshold=cutoff,
            )
            prob_df = getattr(backend, "last_probabilities_", None)
            assignments: List[str] = []
            confidences: List[float] = []
            if prob_df is not None and len(prob_df) == len(df_input) and not prob_df.empty:
                col_names = [str(c) for c in prob_df.columns]
                arr = prob_df.to_numpy(dtype=float)
                best_idx = arr.argmax(axis=1)
                best_probs = arr.max(axis=1)
                for idx_i, p_val in zip(best_idx, best_probs):
                    best_type = col_names[int(idx_i)]
                    p_f = float(np.clip(p_val, 0.0, 1.0))
                    confidences.append(p_f)
                    if p_f >= cutoff:
                        assignments.append(best_type)
                    elif p_f < unk_cutoff:
                        assignments.append("Unknown")
                    else:
                        assignments.append(f"{best_type} (Low Conf)")
            else:
                for cid in cids:
                    probs = prob_dict.get(cid, {})
                    if probs:
                        best_type, best_prob = max(probs.items(), key=lambda kv: kv[1])
                        p_f = float(np.clip(best_prob, 0.0, 1.0))
                        confidences.append(p_f)
                        if p_f >= cutoff:
                            assignments.append(best_type)
                        elif p_f < unk_cutoff:
                            assignments.append("Unknown")
                        else:
                            assignments.append(f"{best_type} (Low Conf)")
                    else:
                        assignments.append("Unassigned")
                        confidences.append(0.0)
            elapsed = time.perf_counter() - t0
            return assignments, confidences, is_vi_ready, elapsed

        def _on_done(result):
            try:
                assignments, confidences, is_vi_ready, elapsed = result
                conf_col = f"{col}_Confidence"
                self._assign_scoped_column(
                    raw_df, row_mask, col, assignments, default_value="Unassigned"
                )
                self._assign_scoped_column(
                    raw_df, row_mask, conf_col, confidences, default_value=np.nan
                )
                unique_cts = [
                    str(ct)
                    for ct in raw_df.loc[row_mask, col].dropna().unique()
                    if str(ct) not in ("Unknown", "Unassigned")
                ]
                self._propagate_prediction_columns(
                    raw_df,
                    [col, conf_col],
                    primary_col=col,
                    unique_types=unique_cts,
                    markers=valid_markers,
                )

                engine_label = "ASTIR VI" if is_vi_ready else "ASTIR rule fallback"
                n_scoped = int(np.sum(row_mask))
                self.lbl_astir_status.setText(
                    f"{engine_label} complete: classified {n_scoped:,} cells "
                    f"({scope_desc}) into {len(unique_cts)} types -> '{col}'."
                )
                self.lbl_astir_status.setStyleSheet(
                    f"color: {CONFIDENCE_HIGH_COLOR}; font-weight: bold; font-size: 11px;"
                )
                iris_log(
                    "IRIS-Phenotyper",
                    "ASTIR",
                    f"Completed {engine_label} in {elapsed:.2f}s: {n_scoped:,} cells -> "
                    f"{len(unique_cts)} types ({', '.join(unique_cts[:5])}) into '{col}' (scope={scope_desc}).",
                )
            finally:
                self.btn_run_astir.setEnabled(True)

        def _on_error(exc: Exception):
            self.btn_run_astir.setEnabled(True)
            self.lbl_astir_status.setText(f"ASTIR execution error: {str(exc)[:60]}")
            self.lbl_astir_status.setStyleSheet(f"color: {COLOR_DANGER}; font-size: 11px;")
            iris_log("IRIS-Phenotyper", "ASTIR", f"Execution error: {exc}", level="ERROR")

        self._dispatch_heavy_task(
            _compute,
            _on_done,
            _on_error,
            error_title="ASTIR Phenotyping Error",
            error_prefix="ASTIR phenotyping failed",
        )

    def _run_maps(self):
        raw_df = (
            self.manual_gating.get_active_dataframe()
            if hasattr(self, "manual_gating")
            else None
        )
        if raw_df is None or raw_df.empty:
            self.lbl_maps_status.setText("No active cell dataframe available.")
            self.lbl_maps_status.setStyleSheet(f"color: {COLOR_DANGER}; font-size: 11px;")
            return

        row_mask, scoped_df, scope_desc, _resolved = self._resolve_scoped_rows_and_df(raw_df)
        if scoped_df is None or scoped_df.empty or not np.any(row_mask):
            self.lbl_maps_status.setText(f"No cells match sample scope ({scope_desc}).")
            self.lbl_maps_status.setStyleSheet(f"color: {COLOR_DANGER}; font-size: 11px;")
            return

        if self.combo_maps_ref_col.count() == 0:
            self._sync_reference_columns(raw_df)

        mode = self.combo_maps_mode.currentText()
        ref_col = self.combo_maps_ref_col.currentText().strip()
        ckpt_path = self.edit_maps_ckpt.text().strip()
        hidden_dim = self.spin_maps_hidden.value()
        dropout = self.spin_maps_dropout.value()
        epochs = self.spin_maps_epochs.value()
        lr = self.spin_maps_lr.value()
        batch_size = self.spin_maps_batch.value()
        col = self.txt_maps_col.text().strip() or "MAPS_CellType"

        markers = self._resolve_panel_markers(scoped_df)
        if not markers:
            self.lbl_maps_status.setText("MAPS failed: No marker columns detected.")
            self.lbl_maps_status.setStyleSheet(f"color: {COLOR_DANGER}; font-size: 11px;")
            return

        if mode == "Load Checkpoint (.pt)" and (not ckpt_path or not Path(ckpt_path).is_file()):
            self.lbl_maps_status.setText("Please select a valid MAPS checkpoint (.pt) file.")
            self.lbl_maps_status.setStyleSheet(f"color: {COLOR_DANGER}; font-size: 11px;")
            return

        from iris_viewer.core.types import CellTypePanel, CellTypeRule
        from iris_viewer.engine.phenotyping.maps_backend import MAPSBackend

        rules = [CellTypeRule(cell_type=f"MAPS_{m}+", markers_positive=[m]) for m in markers[:8]]
        panel = CellTypePanel(rules=rules)
        df_input = self._build_backend_feature_frame(scoped_df, markers)
        feat_cols = [
            resolve_marker_col(df_input, m) or f"{m}_mean"
            for m in markers
            if (resolve_marker_col(df_input, m) or f"{m}_mean") in df_input.columns
        ]
        cids = MAPSBackend._cell_ids_from_features(df_input)

        # Determine if training mode has a valid >=2-class reference column in scoped rows
        train_df = None
        effective_mode = mode
        if mode == "Train from Reference Column":
            if ref_col and ref_col in df_input.columns:
                lbl_ser = df_input[ref_col].astype(str).str.strip()
                valid_mask = (
                    df_input[ref_col].notna()
                    & (~lbl_ser.str.lower().isin(_UNLABELED_SENTINELS))
                )
                n_classes = int(lbl_ser[valid_mask].nunique())
                if int(valid_mask.sum()) >= 2 and n_classes >= 2:
                    train_df = df_input.loc[valid_mask].copy()
                else:
                    effective_mode = "Marker-Rule Fallback"
            else:
                effective_mode = "Marker-Rule Fallback"

        self.btn_run_maps.setEnabled(False)
        self.lbl_maps_status.setText(f"Running MAPS ({effective_mode}, scope={scope_desc})...")
        self.lbl_maps_status.setStyleSheet("color: #44AAFF; font-size: 11px;")
        iris_log(
            "IRIS-Phenotyper",
            "MAPS",
            f"Starting MAPS ({effective_mode}, epochs={epochs}) on {len(df_input):,} cells (scope={scope_desc}).",
        )

        def _compute():
            t0 = time.perf_counter()
            backend = MAPSBackend()
            if effective_mode == "Load Checkpoint (.pt)":
                preds = backend.predict(
                    df_input,
                    checkpoint_path=ckpt_path,
                    batch_size=batch_size,
                )
            elif effective_mode == "Train from Reference Column" and train_df is not None:
                backend.fit(
                    train_df,
                    label_col=ref_col,
                    feature_cols=feat_cols,
                    hidden_dim=hidden_dim,
                    dropout=dropout,
                    max_epochs=epochs,
                    min_epochs=min(epochs, 10),
                    patience=max(10, epochs // 2),
                    learning_rate=lr,
                    batch_size=batch_size,
                    val_fraction=0.0 if len(train_df) < 10 else 0.2,
                )
                preds = backend.predict(df_input, batch_size=batch_size)
            else:
                preds = backend.predict(df_input, cell_types=panel)

            prob_df = getattr(backend, "last_probabilities_", None)
            assignments: List[str] = []
            confidences: List[float] = []
            if prob_df is not None and len(prob_df) == len(df_input) and not prob_df.empty:
                col_names = [str(c) for c in prob_df.columns]
                arr = prob_df.to_numpy(dtype=float)
                best_idx = arr.argmax(axis=1)
                best_probs = arr.max(axis=1)
                for idx_i, p_val in zip(best_idx, best_probs):
                    assignments.append(col_names[int(idx_i)])
                    confidences.append(float(np.clip(p_val, 0.0, 1.0)))
            else:
                for cid in cids:
                    p = preds.get(cid, {})
                    if p:
                        best_ct, best_p = max(p.items(), key=lambda kv: kv[1])
                        assignments.append(best_ct)
                        confidences.append(float(np.clip(best_p, 0.0, 1.0)))
                    else:
                        assignments.append("Unresolved")
                        confidences.append(0.0)
            elapsed = time.perf_counter() - t0
            return assignments, confidences, elapsed

        def _on_done(result):
            try:
                assignments, confidences, elapsed = result
                conf_col = f"{col}_Confidence"
                self._assign_scoped_column(
                    raw_df, row_mask, col, assignments, default_value="Unassigned"
                )
                self._assign_scoped_column(
                    raw_df, row_mask, conf_col, confidences, default_value=np.nan
                )
                palette = ["#00FFFF", "#FF00AA", "#00FF66", "#FFBB00", "#7700FF", "#00AAFF"]
                unique_cts = [
                    str(ct)
                    for ct in raw_df.loc[row_mask, col].dropna().unique()
                    if str(ct) not in ("Unresolved", "Unassigned")
                ]
                self._propagate_prediction_columns(
                    raw_df,
                    [col, conf_col],
                    primary_col=col,
                    unique_types=unique_cts,
                    markers=markers,
                    palette=palette,
                )
                n_scoped = int(np.sum(row_mask))
                self.lbl_maps_status.setText(
                    f"MAPS ({effective_mode}) finished: {n_scoped:,} cells "
                    f"({scope_desc}) classified into {len(unique_cts)} types -> '{col}'."
                )
                self.lbl_maps_status.setStyleSheet(
                    f"color: {CONFIDENCE_HIGH_COLOR}; font-weight: bold; font-size: 11px;"
                )
                iris_log(
                    "IRIS-Phenotyper",
                    "MAPS",
                    f"Completed MAPS ({effective_mode}) in {elapsed:.2f}s: {n_scoped:,} cells -> "
                    f"{len(unique_cts)} types ({', '.join(unique_cts[:5])}) into '{col}' (scope={scope_desc}).",
                )
            finally:
                self.btn_run_maps.setEnabled(True)

        def _on_error(exc: Exception):
            self.btn_run_maps.setEnabled(True)
            self.lbl_maps_status.setText(f"MAPS error: {str(exc)[:60]}")
            self.lbl_maps_status.setStyleSheet(f"color: {COLOR_DANGER}; font-size: 11px;")
            iris_log("IRIS-Phenotyper", "MAPS", f"Execution error: {exc}", level="ERROR")

        self._dispatch_heavy_task(
            _compute,
            _on_done,
            _on_error,
            error_title="MAPS Phenotyping Error",
            error_prefix="MAPS phenotyping failed",
        )

    def _run_stellar(self):
        raw_df = (
            self.manual_gating.get_active_dataframe()
            if hasattr(self, "manual_gating")
            else None
        )
        if raw_df is None or raw_df.empty:
            self.lbl_stellar_status.setText("No active cell dataframe available.")
            self.lbl_stellar_status.setStyleSheet(f"color: {COLOR_DANGER}; font-size: 11px;")
            return

        if self.combo_stellar_ref_col.count() == 0:
            self._sync_reference_columns(raw_df)
        if self.list_stellar_ref_samples.count() == 0:
            self._sync_stellar_samples(raw_df)

        ref_col = self.combo_stellar_ref_col.currentText().strip()
        if not ref_col or ref_col not in raw_df.columns:
            self.lbl_stellar_status.setText(
                "Select a valid Training Label Column for STELLAR."
            )
            self.lbl_stellar_status.setStyleSheet(f"color: {COLOR_DANGER}; font-size: 11px;")
            return

        markers = self._resolve_panel_markers(raw_df)
        feat_cols = [
            c
            for m in markers
            if (c := resolve_marker_col(raw_df, m)) is not None
            and pd.api.types.is_numeric_dtype(raw_df[c])
        ]
        if not feat_cols:
            self.lbl_stellar_status.setText("STELLAR failed: No numeric marker columns found.")
            self.lbl_stellar_status.setStyleSheet(f"color: {COLOR_DANGER}; font-size: 11px;")
            return

        ui_dist = float(self.spin_stellar_dist.value())
        dist_thres = (
            (ui_dist / self._scale_factor)
            if (self._scale_calibrated and self._scale_factor > 0)
            else ui_dist
        )
        epochs = self.spin_stellar_epochs.value()
        lr = self.spin_stellar_lr.value()
        num_seed_class = self.spin_stellar_seed_classes.value()
        novel_thresh = self.spin_stellar_novel_thresh.value()
        ckpt_path = self.edit_stellar_ckpt.text().strip()
        col = self.txt_stellar_col.text().strip() or "STELLAR_CellType"

        scope_row_mask, _, scope_desc, _resolved = self._resolve_scoped_rows_and_df(raw_df)
        scope_mode = (
            self.sample_scope_bar.get_scope_mode()
            if hasattr(self, "sample_scope_bar")
            else SCOPE_ALL
        )

        scol = find_sample_column(raw_df)
        ref_samples = self._checked_list_items(self.list_stellar_ref_samples)
        tgt_samples = self._checked_list_items(self.list_stellar_target_samples)

        lbl_ser = raw_df[ref_col].astype(str).str.strip()
        valid_lbl_mask = (
            raw_df[ref_col].notna() & (~lbl_ser.str.lower().isin(_UNLABELED_SENTINELS))
        ).to_numpy()

        if scol is not None and ref_samples:
            s_vals = raw_df[scol].astype(str).str.strip()
            ref_norms = {_normalize_sample_name(s) for s in ref_samples}
            ref_sample_mask = (
                s_vals.isin(ref_samples) | s_vals.map(_normalize_sample_name).isin(ref_norms)
            ).to_numpy()
            train_mask = ref_sample_mask & valid_lbl_mask
        else:
            train_mask = valid_lbl_mask

        if scope_mode == SCOPE_ALL:
            if scol is not None and tgt_samples:
                s_vals = raw_df[scol].astype(str).str.strip()
                tgt_norms = {_normalize_sample_name(s) for s in tgt_samples}
                target_mask = (
                    s_vals.isin(tgt_samples) | s_vals.map(_normalize_sample_name).isin(tgt_norms)
                ).to_numpy()
            elif (~valid_lbl_mask).any():
                target_mask = ~valid_lbl_mask
            else:
                target_mask = np.ones(len(raw_df), dtype=bool)
        else:
            if scol is not None and tgt_samples:
                s_vals = raw_df[scol].astype(str).str.strip()
                tgt_norms = {_normalize_sample_name(s) for s in tgt_samples}
                list_tgt_mask = (
                    s_vals.isin(tgt_samples) | s_vals.map(_normalize_sample_name).isin(tgt_norms)
                ).to_numpy()
                combined = list_tgt_mask & scope_row_mask
                target_mask = combined if np.any(combined) else scope_row_mask
            else:
                target_mask = scope_row_mask

        if not np.any(train_mask):
            self.lbl_stellar_status.setText(
                f"No labeled reference cells found in '{ref_col}' for selected reference samples."
            )
            self.lbl_stellar_status.setStyleSheet(f"color: {COLOR_DANGER}; font-size: 11px;")
            return
        if not np.any(target_mask):
            self.lbl_stellar_status.setText(f"No target cells selected in scope ({scope_desc}).")
            self.lbl_stellar_status.setStyleSheet(f"color: {COLOR_DANGER}; font-size: 11px;")
            return

        train_df = raw_df.loc[train_mask].copy()
        target_df = raw_df.loc[target_mask].copy()

        self.btn_run_stellar.setEnabled(False)
        self.lbl_stellar_status.setText(
            f"Running STELLAR ({len(train_df):,} ref -> {len(target_df):,} target cells, scope={scope_desc})..."
        )
        self.lbl_stellar_status.setStyleSheet("color: #44AAFF; font-size: 11px;")
        iris_log(
            "IRIS-Phenotyper",
            "STELLAR",
            f"Starting STELLAR (epochs={epochs}, dist={dist_thres}) on {len(train_df):,} ref -> "
            f"{len(target_df):,} target cells (scope={scope_desc}).",
        )

        def _compute():
            t0 = time.perf_counter()
            from iris_phenotyper.stellar import STELLARPhenotyper

            stellar = STELLARPhenotyper(
                distance_thres=dist_thres,
                epochs=epochs,
                seed_epochs=min(epochs, 20),
                lr=lr,
                num_seed_class=num_seed_class,
                feature_columns=feat_cols,
                label_col=ref_col,
            )
            if ckpt_path and Path(ckpt_path).is_file():
                import torch

                from iris_phenotyper.stellar.pipeline import (
                    STELLARConfig,
                    STELLARPipeline,
                    _build_model_classes,
                )

                payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                if isinstance(payload, dict) and "model_state" in payload:
                    cfg_obj = STELLARConfig(
                        distance_thres=dist_thres,
                        epochs=epochs,
                        lr=lr,
                        num_seed_class=num_seed_class,
                    )
                    pipe = STELLARPipeline(cfg_obj)
                    pipe.known_classes = list(payload["known_classes"])
                    pipe.novel_classes = list(payload.get("novel_classes", []))
                    pipe.class_names = list(payload["class_names"])
                    pipe.input_dim = int(payload["input_dim"])
                    pipe.num_heads = int(payload["num_heads"])
                    pipe.device_used = "cpu"
                    classes_dict = _build_model_classes()
                    pipe.model = classes_dict["STELLAREncoder"](
                        pipe.input_dim, pipe.num_heads, hidden_dim=cfg_obj.hidden_dim
                    )
                    pipe.model.load_state_dict(payload["model_state"])
                    stellar._pipeline = pipe
                    stellar._resolved_features = list(payload.get("feature_columns", feat_cols))
                    res = stellar.predict(target_df, retrain=False)
                else:
                    res = stellar.fit_predict(
                        train_df,
                        target_df,
                        feature_columns=feat_cols,
                        label_col=ref_col,
                    )
            else:
                res = stellar.fit_predict(
                    train_df,
                    target_df,
                    feature_columns=feat_cols,
                    label_col=ref_col,
                )

            labels_arr = res.labels.astype(str).to_numpy()
            conf_arr = res.confidence.to_numpy(dtype=float)
            base_novel = (
                res.is_novel.to_numpy(dtype=bool)
                if res.is_novel is not None
                else np.zeros(len(target_df), dtype=bool)
            )
            is_novel_arr = base_novel | (conf_arr < novel_thresh)
            elapsed = time.perf_counter() - t0
            return labels_arr, conf_arr, is_novel_arr, elapsed

        def _on_done(result):
            try:
                labels_arr, conf_arr, is_novel_arr, elapsed = result
                conf_col = f"{col}_Confidence"
                novel_col = f"{col}_IsNovel"

                self._assign_scoped_column(
                    raw_df, target_mask, col, labels_arr, default_value="Unassigned"
                )
                self._assign_scoped_column(
                    raw_df, target_mask, conf_col, conf_arr, default_value=np.nan
                )
                self._assign_scoped_column(
                    raw_df, target_mask, novel_col, is_novel_arr, default_value=False
                )

                unique_cts = [
                    str(ct)
                    for ct in raw_df.loc[target_mask, col].dropna().unique()
                    if str(ct) not in ("Unassigned", "Unknown")
                ]
                palette = [
                    "#00E5FF",
                    "#66BB6A",
                    "#FFD600",
                    "#FF0055",
                    "#D500F9",
                    "#FF6D00",
                    "#00B0FF",
                    "#00E676",
                ]
                self._propagate_prediction_columns(
                    raw_df,
                    [col, conf_col, novel_col],
                    primary_col=col,
                    unique_types=unique_cts,
                    markers=markers,
                    palette=palette,
                )
                n_novel = int(np.sum(is_novel_arr))
                self.lbl_stellar_status.setText(
                    f"STELLAR transfer complete: {len(target_df):,} target cells "
                    f"({n_novel:,} novel flagged) -> '{col}'."
                )
                self.lbl_stellar_status.setStyleSheet(
                    f"color: {CONFIDENCE_HIGH_COLOR}; font-weight: bold; font-size: 11px;"
                )
                iris_log(
                    "IRIS-Phenotyper",
                    "STELLAR",
                    f"Completed STELLAR in {elapsed:.2f}s: {len(target_df):,} target cells -> "
                    f"{len(unique_cts)} types ({n_novel:,} novel) into '{col}' (scope={scope_desc}).",
                )
            finally:
                self.btn_run_stellar.setEnabled(True)

        def _on_error(exc: Exception):
            self.btn_run_stellar.setEnabled(True)
            self.lbl_stellar_status.setText(f"STELLAR error: {str(exc)[:60]}")
            self.lbl_stellar_status.setStyleSheet(f"color: {COLOR_DANGER}; font-size: 11px;")
            iris_log("IRIS-Phenotyper", "STELLAR", f"Execution error: {exc}", level="ERROR")

        self._dispatch_heavy_task(
            _compute,
            _on_done,
            _on_error,
            error_title="STELLAR Phenotyping Error",
            error_prefix="STELLAR label transfer failed",
        )

    def _run_cellsighter(self):
        raw_df = (
            self.manual_gating.get_active_dataframe()
            if hasattr(self, "manual_gating")
            else None
        )
        if raw_df is None or raw_df.empty:
            self.lbl_cs_status.setText("No active cell dataframe available.")
            self.lbl_cs_status.setStyleSheet(f"color: {COLOR_DANGER}; font-size: 11px;")
            return

        row_mask, scoped_df, scope_desc, resolved_samples = self._resolve_scoped_rows_and_df(raw_df)
        if scoped_df is None or scoped_df.empty or not np.any(row_mask):
            self.lbl_cs_status.setText(f"No cells match sample scope ({scope_desc}).")
            self.lbl_cs_status.setStyleSheet(f"color: {COLOR_DANGER}; font-size: 11px;")
            return

        if self.combo_cs_ref_col.count() == 0:
            self._sync_reference_columns(raw_df)

        if not self._can_resolve_fovs(resolved_samples):
            self.lbl_cs_status.setText(
                "CellSighter requires an active or saved image and segmentation mask."
            )
            self.lbl_cs_status.setStyleSheet(f"color: {COLOR_DANGER}; font-size: 11px;")
            return

        mode = self.combo_cs_mode.currentText()
        ref_col = self.combo_cs_ref_col.currentText().strip()
        ckpt_path = self.edit_cs_ckpt.text().strip()
        crop_size = self._get_cs_crop_size_px()
        crop_input_size = min(crop_size, int(self.spin_cs_crop_input_size.value()))
        normalization = str(
            self.combo_cs_norm.currentData() or self.combo_cs_norm.currentText()
        ).strip().lower()
        epochs = self.spin_cs_epochs.value()
        lr = self.spin_cs_lr.value()
        col = self.txt_cs_col.text().strip() or "CellSighter_CellType"

        if mode == "Load Ensemble (.pt)" and (not ckpt_path or not Path(ckpt_path).is_file()):
            self.lbl_cs_status.setText("Please select a valid CellSighter checkpoint (.pt) file.")
            self.lbl_cs_status.setStyleSheet(f"color: {COLOR_DANGER}; font-size: 11px;")
            return

        if mode == "Train on Reference Column":
            if not ref_col or ref_col not in raw_df.columns:
                self.lbl_cs_status.setText(
                    "Select a valid Training Label Column for CellSighter training."
                )
                self.lbl_cs_status.setStyleSheet(f"color: {COLOR_DANGER}; font-size: 11px;")
                return
            lbl_ser = scoped_df[ref_col].astype(str).str.strip()
            n_valid_lbl = int(
                (scoped_df[ref_col].notna() & (~lbl_ser.str.lower().isin(_UNLABELED_SENTINELS))).sum()
            )
            if n_valid_lbl < 2:
                self.lbl_cs_status.setText(
                    f"Need at least 2 labeled cells in '{ref_col}' within scope ({scope_desc})."
                )
                self.lbl_cs_status.setStyleSheet(f"color: {COLOR_DANGER}; font-size: 11px;")
                return

        scol = find_sample_column(raw_df)

        self.btn_run_cs.setEnabled(False)
        self.lbl_cs_status.setText(f"Running CellSighter ({mode}, scope={scope_desc})...")
        self.lbl_cs_status.setStyleSheet("color: #44AAFF; font-size: 11px;")
        iris_log(
            "IRIS-Phenotyper",
            "CellSighter",
            f"Starting CellSighter ({mode}, epochs={epochs}) on {len(scoped_df):,} cells (scope={scope_desc}).",
        )

        df_snap = scoped_df.copy()
        n_raw_rows = len(raw_df)
        scoped_indices = np.flatnonzero(row_mask)
        fov_snapshot = self._snapshot_fov_state(df_snap, target_samples=resolved_samples)

        def _compute():
            t0 = time.perf_counter()
            from iris_phenotyper.cellsighter import CellSighterPhenotyper

            fovs = PhenotyperPanelWidget._resolve_fovs_from_snapshot(
                fov_snapshot, load_from_disk=True
            )
            if not fovs:
                raise RuntimeError("No matching image and mask FOVs found for selected sample scope.")

            first_img = fovs[0][1]
            channel_names = fov_snapshot.get("prefetched_channel_names")
            if channel_names is None:
                channel_names = PhenotyperPanelWidget._channel_names_from_snapshot(
                    fov_snapshot.get("state_markers") or (),
                    fov_snapshot.get("panel_markers") or (),
                    int(first_img.shape[0]),
                )

            fov_specs: List[Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[int, str]]] = []
            for sname, img, msk in fovs:
                if sname and scol is not None and scol in df_snap.columns:
                    s_vals = df_snap[scol].astype(str).str.strip()
                    sname_norm = _normalize_sample_name(sname)
                    sub_mask = (
                        (s_vals == str(sname).strip())
                        | (s_vals.map(_normalize_sample_name) == sname_norm)
                    ).to_numpy()
                    if not np.any(sub_mask) and len(fovs) == 1 and df_snap[scol].nunique(dropna=True) <= 1:
                        sub_mask = np.ones(len(df_snap), dtype=bool)
                else:
                    sub_mask = np.ones(len(df_snap), dtype=bool)

                if not np.any(sub_mask):
                    continue

                fov_row_mask = np.zeros(n_raw_rows, dtype=bool)
                fov_row_mask[scoped_indices[sub_mask]] = True

                lbl_dict: Dict[int, str] = {}
                if mode == "Train on Reference Column" and ref_col in df_snap.columns:
                    sub = df_snap.loc[sub_mask]
                    resolved_ids = PhenotyperPanelWidget._resolve_fov_mask_ids_for_rows(sub, msk)
                    for row_pos, (_r_idx, r_val) in enumerate(sub[ref_col].items()):
                        if pd.isna(r_val):
                            continue
                        s_val = str(r_val).strip()
                        if s_val.lower() in _UNLABELED_SENTINELS:
                            continue
                        cid_val = int(resolved_ids[row_pos])
                        if cid_val > 0:
                            lbl_dict[cid_val] = s_val
                fov_specs.append((fov_row_mask, img, msk, lbl_dict))

            if not fov_specs:
                raise RuntimeError("No cells in raw_df matched the resolved FOV sample names.")
            if mode == "Train on Reference Column" and sum(len(s[3]) for s in fov_specs) < 2:
                raise ValueError(f"Need at least 2 labeled cells in '{ref_col}' to train CellSighter.")

            if mode == "Load Ensemble (.pt)":
                cs = CellSighterPhenotyper(
                    checkpoint_path=ckpt_path,
                    crop_size=crop_size,
                    crop_input_size=crop_input_size,
                    normalization=normalization,
                )
            else:
                all_labels = [lbl for _, _, _, d in fov_specs for lbl in d.values()]
                class_names = sorted(set(all_labels))
                n_total_lbl = len(all_labels)
                cs = CellSighterPhenotyper(
                    crop_size=crop_size,
                    crop_input_size=crop_input_size,
                    normalization=normalization,
                    epochs=epochs,
                    lr=lr,
                    batch_size=min(64, max(4, n_total_lbl)),
                    val_fraction=0.0 if n_total_lbl < 10 else 0.1,
                    sample_batch=len(class_names) > 1,
                )
                cs.fit(
                    images=[img for _, img, _, _ in fov_specs],
                    masks=[msk for _, _, msk, _ in fov_specs],
                    labels=[d for _, _, _, d in fov_specs],
                    channel_names=channel_names,
                    class_names=class_names,
                )

            per_fov_results = []
            for fov_row_mask, img, msk, _ in fov_specs:
                res = cs.predict(img, msk, channel_names=channel_names)
                per_fov_results.append((fov_row_mask, msk, res))
            elapsed = time.perf_counter() - t0
            return per_fov_results, channel_names, elapsed

        def _on_done(result):
            try:
                per_fov_results, channel_names, elapsed = result
                conf_col = f"{col}_Confidence"
                written_mask = np.zeros(len(raw_df), dtype=bool)
                for fov_row_mask, msk, res in per_fov_results:
                    self._assign_scoped_column(
                        raw_df,
                        fov_row_mask,
                        col,
                        self._align_series_to_mask(
                            raw_df, fov_row_mask, res.labels.astype(str), "Unassigned", msk_2d=msk
                        ),
                        default_value="Unassigned",
                    )
                    self._assign_scoped_column(
                        raw_df,
                        fov_row_mask,
                        conf_col,
                        self._align_series_to_mask(
                            raw_df, fov_row_mask, res.confidence.astype(float), np.nan, msk_2d=msk
                        ),
                        default_value=np.nan,
                    )
                    written_mask |= fov_row_mask

                unique_cts = [
                    str(ct)
                    for ct in raw_df.loc[written_mask, col].dropna().unique()
                    if str(ct) not in ("Unassigned", "Unknown")
                ]
                self._propagate_prediction_columns(
                    raw_df,
                    [col, conf_col],
                    primary_col=col,
                    unique_types=unique_cts,
                    markers=channel_names,
                )
                n_classified = int(np.sum(written_mask))
                self.lbl_cs_status.setText(
                    f"CellSighter complete: classified {n_classified:,} cells "
                    f"({scope_desc}) into {len(unique_cts)} types -> '{col}'."
                )
                self.lbl_cs_status.setStyleSheet(
                    f"color: {CONFIDENCE_HIGH_COLOR}; font-weight: bold; font-size: 11px;"
                )
                iris_log(
                    "IRIS-Phenotyper",
                    "CellSighter",
                    f"Completed CellSighter ({mode}) in {elapsed:.2f}s across {len(per_fov_results)} FOV(s): "
                    f"{n_classified:,} cells -> {len(unique_cts)} types ({', '.join(unique_cts[:5])}) into '{col}' (scope={scope_desc}).",
                )
            finally:
                self.btn_run_cs.setEnabled(True)

        def _on_error(exc: Exception):
            self.btn_run_cs.setEnabled(True)
            self.lbl_cs_status.setText(f"CellSighter error: {str(exc)[:60]}")
            self.lbl_cs_status.setStyleSheet(f"color: {COLOR_DANGER}; font-size: 11px;")
            iris_log("IRIS-Phenotyper", "CellSighter", f"Execution error: {exc}", level="ERROR")

        self._dispatch_heavy_task(
            _compute,
            _on_done,
            _on_error,
            error_title="CellSighter Phenotyping Error",
            error_prefix="CellSighter phenotyping failed",
        )

    def _run_nimbus(self):
        raw_df = (
            self.manual_gating.get_active_dataframe()
            if hasattr(self, "manual_gating")
            else None
        )
        if raw_df is None or raw_df.empty:
            self.lbl_nimbus_status.setText("No active cell dataframe available.")
            self.lbl_nimbus_status.setStyleSheet(f"color: {COLOR_DANGER}; font-size: 11px;")
            return

        row_mask, scoped_df, scope_desc, resolved_samples = self._resolve_scoped_rows_and_df(raw_df)
        if scoped_df is None or scoped_df.empty or not np.any(row_mask):
            self.lbl_nimbus_status.setText(f"No cells match sample scope ({scope_desc}).")
            self.lbl_nimbus_status.setStyleSheet(f"color: {COLOR_DANGER}; font-size: 11px;")
            return

        if not self._can_resolve_fovs(resolved_samples):
            self.lbl_nimbus_status.setText(
                "Nimbus requires an active or saved image and segmentation mask."
            )
            self.lbl_nimbus_status.setStyleSheet(f"color: {COLOR_DANGER}; font-size: 11px;")
            return

        ckpt_text = self.edit_nimbus_ckpt.text().strip()
        if ckpt_text and ckpt_text != "latest" and not Path(ckpt_text).is_file():
            self.lbl_nimbus_status.setText("Specified Nimbus checkpoint (.pt) does not exist.")
            self.lbl_nimbus_status.setStyleSheet(f"color: {COLOR_DANGER}; font-size: 11px;")
            return

        quantile = self.spin_nimbus_quantile.value()
        pos_thresh = self.spin_nimbus_pos_thresh.value()
        tta = self.chk_nimbus_tta.isChecked()
        ds_mode = self.combo_nimbus_mode.currentText()
        n_clusters = self.spin_nimbus_clusters.value()
        col = self.txt_nimbus_col.text().strip() or "Nimbus_CellType"
        scol = find_sample_column(raw_df)

        panel_preset = None
        if ds_mode == "Panel Marker Rules":
            from iris_viewer.core.types import CellTypePanel, CellTypeRule

            rules_text = (
                self.edit_nimbus_rules.text().strip()
                if hasattr(self, "edit_nimbus_rules")
                else ""
            ) or (self.edit_astir_yaml.text().strip() if hasattr(self, "edit_astir_yaml") else "")
            if rules_text and Path(rules_text).is_file() and rules_text != self._astir_yaml_path:
                try:
                    self.load_astir_yaml(rules_text)
                except Exception as exc:
                    self.lbl_nimbus_status.setText(f"Panel rules error: {str(exc)[:60]}")
                    self.lbl_nimbus_status.setStyleSheet(f"color: {COLOR_DANGER}; font-size: 11px;")
                    return

            if self._astir_yaml_panel is not None:
                panel_preset = self._astir_yaml_panel
            elif hasattr(self.manual_gating, "hierarchy_root"):
                nodes = [
                    n
                    for n in self.manual_gating.hierarchy_root.get_all_nodes()
                    if n.parent is not None and n.markers
                ]
                if nodes:
                    panel_preset = CellTypePanel(
                        rules=[
                            CellTypeRule(cell_type=n.name, markers_positive=list(n.markers))
                            for n in nodes
                        ]
                    )

        self.btn_run_nimbus.setEnabled(False)
        self.lbl_nimbus_status.setText(f"Running Nimbus ({ds_mode}, TTA={tta}, scope={scope_desc})...")
        self.lbl_nimbus_status.setStyleSheet("color: #44AAFF; font-size: 11px;")
        iris_log(
            "IRIS-Phenotyper",
            "Nimbus",
            f"Starting Nimbus ({ds_mode}, TTA={tta}, q={quantile}) on {len(scoped_df):,} cells (scope={scope_desc}).",
        )

        df_snap = scoped_df.copy()
        n_raw_rows = len(raw_df)
        scoped_indices = np.flatnonzero(row_mask)
        fov_snapshot = self._snapshot_fov_state(df_snap, target_samples=resolved_samples)

        def _compute():
            t0 = time.perf_counter()
            from iris_phenotyper.nimbus import NimbusPhenotyper
            from iris_viewer.core.types import CellTypePanel, CellTypeRule

            fovs = PhenotyperPanelWidget._resolve_fovs_from_snapshot(
                fov_snapshot, load_from_disk=True
            )
            if not fovs:
                raise RuntimeError("No matching image and mask FOVs found for selected sample scope.")

            first_img = fovs[0][1]
            channel_names = fov_snapshot.get("prefetched_channel_names")
            if channel_names is None:
                channel_names = PhenotyperPanelWidget._channel_names_from_snapshot(
                    fov_snapshot.get("state_markers") or (),
                    fov_snapshot.get("panel_markers") or (),
                    int(first_img.shape[0]),
                )
            panel = panel_preset
            if ds_mode == "Panel Marker Rules" and panel is None:
                panel = CellTypePanel(
                    rules=[
                        CellTypeRule(cell_type=f"{m}+ Population", markers_positive=[m])
                        for m in channel_names
                    ]
                )

            fov_masks_map: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
            for sname, img, msk in fovs:
                if sname and scol is not None and scol in df_snap.columns:
                    s_vals = df_snap[scol].astype(str).str.strip()
                    sname_norm = _normalize_sample_name(sname)
                    sub_mask = (
                        (s_vals == str(sname).strip())
                        | (s_vals.map(_normalize_sample_name) == sname_norm)
                    ).to_numpy()
                    if not np.any(sub_mask) and len(fovs) == 1 and df_snap[scol].nunique(dropna=True) <= 1:
                        sub_mask = np.ones(len(df_snap), dtype=bool)
                else:
                    sub_mask = np.ones(len(df_snap), dtype=bool)
                if np.any(sub_mask):
                    fov_row_mask = np.zeros(n_raw_rows, dtype=bool)
                    fov_row_mask[scoped_indices[sub_mask]] = True
                    fov_masks_map.append((fov_row_mask, img, msk))

            if not fov_masks_map:
                raise RuntimeError("No cells in raw_df matched the resolved FOV sample names.")

            ckpt_arg = ckpt_text if ckpt_text else "latest"
            # Avoid 0.5x magnification shrinking small test/ROI crops below U-Net bottleneck
            min_hw = min(
                min(int(img.shape[-2]), int(img.shape[-1]))
                for _, img, _ in fov_masks_map
            )
            extra_kwargs = {"dataset_magnification": 10.0} if min_hw < 64 else {}
            nimbus = NimbusPhenotyper(
                checkpoint=ckpt_arg,
                allow_download=(ckpt_arg == "latest"),
                quantile=quantile,
                positive_threshold=pos_thresh,
                test_time_aug=tta,
                clustering_method="consensus",
                n_clusters=n_clusters if ds_mode == "Consensus Clustering" else None,
                **extra_kwargs,
            )
            per_fov_results = []
            for fov_row_mask, img, msk in fov_masks_map:
                res = nimbus.predict(
                    img,
                    msk,
                    channel_names=channel_names,
                    cell_type_panel=panel,
                )
                per_fov_results.append((fov_row_mask, msk, res))
            elapsed = time.perf_counter() - t0
            return per_fov_results, channel_names, elapsed

        def _on_done(result):
            try:
                per_fov_results, channel_names, elapsed = result
                conf_col = f"{col}_Confidence"
                pos_cols_written: List[str] = []
                written_mask = np.zeros(len(raw_df), dtype=bool)
                for fov_row_mask, msk, res in per_fov_results:
                    self._assign_scoped_column(
                        raw_df,
                        fov_row_mask,
                        col,
                        self._align_series_to_mask(
                            raw_df, fov_row_mask, res.labels.astype(str), "Unassigned", msk_2d=msk
                        ),
                        default_value="Unassigned",
                    )
                    self._assign_scoped_column(
                        raw_df,
                        fov_row_mask,
                        conf_col,
                        self._align_series_to_mask(
                            raw_df, fov_row_mask, res.confidence.astype(float), np.nan, msk_2d=msk
                        ),
                        default_value=np.nan,
                    )
                    if res.marker_positivity is not None and not res.marker_positivity.empty:
                        for marker_name in res.marker_positivity.columns:
                            p_col = f"{marker_name}_nimbus_positivity"
                            self._assign_scoped_column(
                                raw_df,
                                fov_row_mask,
                                p_col,
                                self._align_series_to_mask(
                                    raw_df,
                                    fov_row_mask,
                                    res.marker_positivity[marker_name].astype(float),
                                    np.nan,
                                    msk_2d=msk,
                                ),
                                default_value=np.nan,
                            )
                            if p_col not in pos_cols_written:
                                pos_cols_written.append(p_col)
                    written_mask |= fov_row_mask

                unique_cts = [
                    str(ct)
                    for ct in raw_df.loc[written_mask, col].dropna().unique()
                    if str(ct) not in ("Unassigned", "Unknown")
                ]
                self._propagate_prediction_columns(
                    raw_df,
                    [col, conf_col, *pos_cols_written],
                    primary_col=col,
                    unique_types=unique_cts,
                    markers=channel_names,
                )
                n_classified = int(np.sum(written_mask))
                self.lbl_nimbus_status.setText(
                    f"Nimbus complete: {n_classified:,} cells ({scope_desc}) classified -> '{col}' "
                    f"({len(pos_cols_written)} positivity markers)."
                )
                self.lbl_nimbus_status.setStyleSheet(
                    f"color: {CONFIDENCE_HIGH_COLOR}; font-weight: bold; font-size: 11px;"
                )
                iris_log(
                    "IRIS-Phenotyper",
                    "Nimbus",
                    f"Completed Nimbus ({ds_mode}) in {elapsed:.2f}s across {len(per_fov_results)} FOV(s): "
                    f"{n_classified:,} cells, {len(pos_cols_written)} positivity markers -> '{col}' (scope={scope_desc}).",
                )
            finally:
                self.btn_run_nimbus.setEnabled(True)

        def _on_error(exc: Exception):
            self.btn_run_nimbus.setEnabled(True)
            self.lbl_nimbus_status.setText(f"Nimbus error: {str(exc)[:60]}")
            self.lbl_nimbus_status.setStyleSheet(f"color: {COLOR_DANGER}; font-size: 11px;")
            iris_log("IRIS-Phenotyper", "Nimbus", f"Execution error: {exc}", level="ERROR")

        self._dispatch_heavy_task(
            _compute,
            _on_done,
            _on_error,
            error_title="Nimbus Phenotyping Error",
            error_prefix="Nimbus phenotyping failed",
        )

    def _get_selected_samples(self) -> List[str]:
        if hasattr(self, 'manual_gating') and hasattr(self.manual_gating, '_get_selected_samples'):
            sel = self.manual_gating._get_selected_samples()
            if sel:
                return sel
        if self.ctx and hasattr(self.ctx, 'state') and self.ctx.state:
            return list(self.ctx.state.sample_layers_map.keys()) or ([self.ctx.state.current_sample_name] if self.ctx.state.current_sample_name else [])
        return []

    def _on_cluster_scope_changed(self):
        scope = self.combo_cluster_scope.currentText()
        if not self._syncing_scope and hasattr(self, "sample_scope_bar"):
            self._syncing_scope = True
            try:
                self.sample_scope_bar.set_scope_mode(scope, emit=False)
                resolved = self.sample_scope_bar.resolve_samples()
                if hasattr(self, "manual_gating"):
                    self.manual_gating.set_scope_samples(scope, resolved, emit=False)
                self._sync_summary_label()
            finally:
                self._syncing_scope = False

    @staticmethod
    def _is_technical_channel(m: str) -> bool:
        low = str(m).lower().strip()
        tech_stems = (
            "dapi",
            "hoechst",
            "dna",
            "dna_amount",
            "integrated_dna",
            "nuclear",
            "nuclear_area",
            "nucleus",
            "cyto_area",
            "dilated_area",
            "annular_area",
            "tritc",
            "cy5",
            "cy3",
            "fitc",
            "alexa488",
            "alexa555",
            "alexa647",
            "af488",
            "af555",
            "af647",
            "autofluorescence",
            "af",
            "brightfield",
            "bf",
            "area",
            "eccentricity",
            "solidity",
            "perimeter",
            "circularity",
            "sphericity",
            "elongation",
            "roundness",
            "objectnumber",
            "cell_id",
            "pos_x",
            "pos_y",
            "voron_x",
            "voron_y",
        )
        for stem in tech_stems:
            if (
                low == stem
                or low.startswith(f"{stem}_")
                or low.endswith(f"_{stem}")
                or low.startswith(f"{stem} ")
                or f"_{stem}_" in low
            ):
                return True
        return False

    def _sync_clustering_markers(self):
        if not hasattr(self, 'list_cluster_markers'):
            return
        raw_df = self.manual_gating.get_active_dataframe() if hasattr(self, 'manual_gating') else None
        all_markers = (
            [
                m for m in self.manual_gating.available_markers
                if raw_df is not None and resolve_marker_col(raw_df, m) is not None
            ]
            if hasattr(self, 'manual_gating')
            else []
        )
        if not all_markers and raw_df is not None:
            all_markers = [
                m
                for m in _discover_biological_markers(raw_df)
                if resolve_marker_col(raw_df, m) is not None
            ]

        curr_checked = set(self._get_checked_clustering_markers())
        self.list_cluster_markers.blockSignals(True)
        self.list_cluster_markers.clear()
        for m in all_markers:
            item = QListWidgetItem(m)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)
            is_tech = self._is_technical_channel(m)
            if not curr_checked:
                item.setCheckState(Qt.Unchecked if is_tech else Qt.Checked)
            else:
                item.setCheckState(Qt.Checked if m in curr_checked else Qt.Unchecked)
            self.list_cluster_markers.addItem(item)
        self.list_cluster_markers.blockSignals(False)
        self._update_cluster_marker_count()

    def _get_checked_clustering_markers(self) -> List[str]:
        if not hasattr(self, 'list_cluster_markers'):
            return []
        checked = [
            self.list_cluster_markers.item(i).text().strip()
            for i in range(self.list_cluster_markers.count())
            if self.list_cluster_markers.item(i).checkState() == Qt.Checked
        ]
        return checked

    def _update_cluster_marker_count(self):
        if not hasattr(self, 'list_cluster_markers') or not hasattr(self, 'lbl_cluster_marker_count'):
            return
        total = self.list_cluster_markers.count()
        checked = len(self._get_checked_clustering_markers())
        self.lbl_cluster_marker_count.setText(f"{checked} / {total} markers selected")
        if checked == 0:
            self.lbl_cluster_marker_count.setStyleSheet(f"color: {COLOR_DANGER}; font-size: 11px;")
        else:
            self.lbl_cluster_marker_count.setStyleSheet(f"color: {COLOR_INFO}; font-size: 11px;")

    def _toggle_cluster_markers_panel(self):
        is_open = self.btn_toggle_cluster_markers.isChecked()
        self.box_cluster_markers.setVisible(is_open)
        self.btn_toggle_cluster_markers.setText("Collapse Markers ▴" if is_open else "Customize Markers ▾")

    def _select_all_cluster_markers(self):
        self.list_cluster_markers.blockSignals(True)
        for i in range(self.list_cluster_markers.count()):
            self.list_cluster_markers.item(i).setCheckState(Qt.Checked)
        self.list_cluster_markers.blockSignals(False)
        self._update_cluster_marker_count()

    def _select_phenotypic_cluster_markers(self):
        self.list_cluster_markers.blockSignals(True)
        for i in range(self.list_cluster_markers.count()):
            item = self.list_cluster_markers.item(i)
            is_tech = self._is_technical_channel(item.text())
            item.setCheckState(Qt.Unchecked if is_tech else Qt.Checked)
        self.list_cluster_markers.blockSignals(False)
        self._update_cluster_marker_count()

    def _select_none_cluster_markers(self):
        self.list_cluster_markers.blockSignals(True)
        for i in range(self.list_cluster_markers.count()):
            self.list_cluster_markers.item(i).setCheckState(Qt.Unchecked)
        self.list_cluster_markers.blockSignals(False)
        self._update_cluster_marker_count()

    def _filter_cluster_markers_list(self, text: str):
        pat = text.strip().lower()
        for i in range(self.list_cluster_markers.count()):
            item = self.list_cluster_markers.item(i)
            item.setHidden(bool(pat and pat not in item.text().lower()))

    def _on_cluster_marker_item_changed(self, item):
        self._update_cluster_marker_count()

    def _on_cluster_selection_changed(self):
        selected_items = self.list_clusters.selectedItems()
        if not selected_items:
            self.lbl_profile_title.setText("Select cluster(s) above to inspect enriched markers.")
            self.lbl_profile_markers.setText("")
            return

        c_names = [item.text().split(":")[0].strip() for item in selected_items]
        profiles = [item.data(Qt.UserRole + 1) for item in selected_items if item.data(Qt.UserRole + 1)]

        if len(c_names) == 1:
            c_name = c_names[0]
            prof = profiles[0] if profiles else {}
            cnt = prof.get('count', 0)
            pct = prof.get('pct', 0.0)
            desc = prof.get('profile_desc', 'No profile available')
            self.lbl_profile_title.setText(f"{c_name}: {cnt:,} cells ({pct:.1f}%)")
            self.lbl_profile_markers.setText(f"Enriched: {desc}")
            sugg = prof.get('suggested_label')
            if sugg and not self.txt_cluster_pheno.text().strip():
                self.txt_cluster_pheno.setText(sugg)
            elif sugg:
                self.txt_cluster_pheno.setPlaceholderText(sugg)
        else:
            total_cells = sum(p.get('count', 0) for p in profiles)
            self.lbl_profile_title.setText(f"Selected {len(c_names)} clusters ({total_cells:,} cells total)")
            all_top = []
            for p in profiles:
                all_top.extend(p.get('short_names', []))
            seen = set()
            uniq_top = [x for x in all_top if not (x in seen or seen.add(x))]
            self.lbl_profile_markers.setText(f"Enriched across selection: {', '.join(uniq_top[:4])}")
            if uniq_top and not self.txt_cluster_pheno.text().strip():
                self.txt_cluster_pheno.setText(f"{' '.join(uniq_top[:2])} Population")

    def _run_clustering(self):
        raw_df = None
        mg_source = getattr(self, "manual_gating_widget", None) or getattr(
            self, "manual_gating", None
        )
        if mg_source is not None:
            raw_df = mg_source.get_active_dataframe()
        if raw_df is None or raw_df.empty:
            self.lbl_cluster_status.setText("No active cell dataframe available.")
            self.lbl_cluster_status.setStyleSheet(f"color: {COLOR_DANGER}; font-size: 11px;")
            return

        # Determine sample cohort mask from shared sample scope
        mask_cells, _, scope_desc, _ = self._resolve_scoped_rows_and_df(raw_df)

        markers = self._get_checked_clustering_markers()
        if not markers:
            markers = self._resolve_panel_markers(raw_df)

        marker_pairs = []
        for m in markers:
            col = resolve_marker_col(raw_df, m)
            if col is not None and pd.api.types.is_numeric_dtype(raw_df[col]):
                marker_pairs.append((m, col))

        if not marker_pairs:
            self.lbl_cluster_status.setText("Please select at least one marker for clustering.")
            self.lbl_cluster_status.setStyleSheet(f"color: {COLOR_DANGER}; font-size: 11px;")
            return

        display_markers = [m for m, _ in marker_pairs]
        marker_cols = [c for _, c in marker_pairs]
        self.last_clustered_markers = list(display_markers)

        n_subset = int(mask_cells.sum())
        if n_subset < 2:
            self.lbl_cluster_status.setText(f"Insufficient cells ({n_subset}) in {scope_desc}.")
            self.lbl_cluster_status.setStyleSheet(f"color: {COLOR_DANGER}; font-size: 11px;")
            return

        method = self.combo_cluster_method.currentText()
        knn = self.spin_leiden_knn.value()
        res = self.spin_leiden_res.value()
        k_val = self.spin_pheno_k.value()
        min_size = self.spin_pheno_min_size.value()
        kmeans_k = self.spin_kmeans_k.value()
        kmeans_batch = self.spin_kmeans_batch.value()
        mg = getattr(self, "manual_gating_widget", None) or getattr(self, "manual_gating", None)
        spin_cf = getattr(mg, "spin_cofactor", None) if mg is not None else None
        cofactor = (
            max(float(spin_cf.value()), 0.1)
            if spin_cf is not None and hasattr(spin_cf, "value")
            else 5.0
        )
        combo_sc = getattr(mg, "combo_scale", None) if mg is not None else None
        ui_scale_mode = (
            str(combo_sc.currentText()).strip()
            if combo_sc is not None and hasattr(combo_sc, "currentText")
            else "Arcsinh"
        )
        df_attrs = getattr(raw_df, "attrs", None) or {}
        attr_scale = str(df_attrs.get("intensity_scale") or "").strip().lower()
        attr_already = bool(df_attrs.get("input_already_transformed", False))
        ui_already = bool(
            hasattr(self, "chk_cluster_input_transformed")
            and self.chk_cluster_input_transformed.isChecked()
        )
        sub_df = raw_df.loc[mask_cells, marker_cols].copy()

        self.btn_run_cluster.setEnabled(False)
        self.lbl_cluster_status.setText(
            f"Clustering {n_subset:,} cells across {scope_desc} "
            f"using {len(display_markers)} markers with {method}..."
        )
        self.lbl_cluster_status.setStyleSheet(f"color: {COLOR_INFO}; font-size: 11px;")
        iris_log(
            "IRIS-Phenotyper",
            "Clustering",
            f"Starting {method} on {n_subset:,} cells (scope={scope_desc}, {len(display_markers)} markers).",
        )

        def _compute():
            t0 = time.perf_counter()
            from iris_phenotyper.clustering import (
                run_leiden,
                run_minibatch_kmeans,
                run_phenograph,
            )

            raw_mat = sub_df.to_numpy(dtype=np.float64, copy=True)
            raw_mat = np.where(np.isfinite(raw_mat), raw_mat, 0.0)
            has_negatives = bool(raw_mat.size > 0 and float(np.min(raw_mat)) < -1e-6)
            is_pre_transformed = (
                ui_already
                or attr_already
                or attr_scale
                in (
                    "arcsinh",
                    "asinh",
                    "log1p",
                    "log10",
                    "log",
                    "zscore",
                    "z-score",
                    "standardized",
                )
                or has_negatives
            )
            if is_pre_transformed:
                X = raw_mat
            else:
                scale_low = ui_scale_mode.lower()
                if "linear" in scale_low or attr_scale == "linear":
                    X = raw_mat
                elif "log10" in scale_low:
                    X = np.log10(np.maximum(raw_mat, 0.0) + 1.0)
                elif "min-max" in scale_low or "minmax" in scale_low:
                    col_min = np.min(raw_mat, axis=0, keepdims=True)
                    col_max = np.max(raw_mat, axis=0, keepdims=True)
                    denom = col_max - col_min
                    safe_denom = np.where(denom > 0.0, denom, 1.0)
                    X = np.where(denom > 0.0, (raw_mat - col_min) / safe_denom, 0.0)
                else:
                    X = arcsinh_transform(raw_mat, cofactor=cofactor)
            fallback_msg = None

            if "Leiden" in method:
                try:
                    labels = run_leiden(
                        X,
                        n_neighbors=min(knn, max(2, len(X) - 1)),
                        resolution=float(res),
                        random_state=42,
                    )
                except Exception as sc_err:
                    k_est = max(2, min(int(round(res * 10)), 30, len(X)))
                    labels = run_minibatch_kmeans(
                        X,
                        n_clusters=k_est,
                        batch_size=min(1024, len(X)),
                        random_state=42,
                    )
                    fallback_msg = (
                        f"Leiden fallback ({str(sc_err)[:30]}). Fitted k={k_est}."
                    )

            elif "PhenoGraph" in method:
                try:
                    labels = run_phenograph(
                        X,
                        k=min(k_val, max(2, len(X) - 1)),
                        min_cluster_size=min_size,
                        resolution=1.0,
                        random_state=42,
                    )
                except Exception as pg_err:
                    labels = run_minibatch_kmeans(
                        X,
                        n_clusters=min(8, len(X)),
                        batch_size=min(1024, len(X)),
                        random_state=42,
                    )
                    fallback_msg = f"PhenoGraph fallback ({str(pg_err)[:30]})."

            else:  # KMeans
                labels = run_minibatch_kmeans(
                    X,
                    n_clusters=min(kmeans_k, len(X)),
                    batch_size=min(kmeans_batch, len(X)),
                    random_state=42,
                )

            labels_arr = np.asarray(labels, dtype=np.int32)
            norm_labels = np.where(labels_arr >= 0, labels_arr, -1)
            formatted_labels = [
                f"Cluster {int(c)}" if c >= 0 else "Noise / Outlier" for c in norm_labels
            ]

            raw_vals = sub_df.to_numpy(dtype=np.float64, copy=False)
            x_mat = np.asarray(X, dtype=np.float64)
            n_rows_sub, n_cols_sub = x_mat.shape
            ddof = 1 if n_rows_sub > 1 else 0
            if np.isnan(raw_vals).any():
                x_mat = np.where(np.isnan(raw_vals), np.nan, x_mat)
                m_means = np.nanmean(x_mat, axis=0)
                m_means = np.where(np.isfinite(m_means), m_means, 0.0)
                m_stds = np.nanstd(x_mat, axis=0, ddof=ddof)
                m_stds = np.where(np.isfinite(m_stds) & (m_stds != 0.0), m_stds, 1.0) + 1e-6
            else:
                m_means = x_mat.mean(axis=0)
                m_stds = x_mat.std(axis=0, ddof=ddof)
                m_stds = np.where(m_stds == 0.0, 1.0, m_stds) + 1e-6
            z_mat = (x_mat - m_means) / m_stds

            uniq_codes, inv_idx = np.unique(norm_labels, return_inverse=True)
            code_counts = np.bincount(inv_idx, minlength=len(uniq_codes))
            n_groups = len(uniq_codes)
            group_means = np.empty((n_groups, n_cols_sub), dtype=np.float64)
            has_nan_z = bool(np.isnan(z_mat).any())
            for j in range(n_cols_sub):
                col_z = z_mat[:, j]
                if has_nan_z:
                    valid = np.isfinite(col_z)
                    sums = np.bincount(
                        inv_idx[valid], weights=col_z[valid], minlength=n_groups
                    )
                    cnts = np.bincount(inv_idx[valid], minlength=n_groups)
                    group_means[:, j] = np.where(cnts > 0, sums / np.maximum(cnts, 1), np.nan)
                else:
                    sums = np.bincount(inv_idx, weights=col_z, minlength=n_groups)
                    group_means[:, j] = sums / np.maximum(code_counts, 1)

            code_to_row = {int(code): g_idx for g_idx, code in enumerate(uniq_codes)}
            ordered_codes = sorted([int(c) for c in uniq_codes if c >= 0])
            if -1 in code_to_row:
                ordered_codes.append(-1)

            unique_c: List[str] = []
            profiles: Dict[str, Dict[str, Any]] = {}
            total_cells = len(norm_labels)
            for code in ordered_codes:
                c_name = f"Cluster {code}" if code >= 0 else "Noise / Outlier"
                unique_c.append(c_name)
                g_row = code_to_row[code]
                c_cnt = int(code_counts[g_row])
                c_pct = (c_cnt / total_cells) * 100.0
                c_mean_z = pd.Series(group_means[g_row], index=display_markers)
                top_z = c_mean_z.sort_values(ascending=False).head(4)
                pos_markers = [m for m, val in top_z.items() if val > 0.35]
                if not pos_markers:
                    pos_markers = list(top_z.head(2).index)
                profile_desc = ", ".join(
                    [f"{m}+ (z={c_mean_z[m]:+.1f})" for m in pos_markers[:3]]
                )
                short_names = [f"{m}+" for m in pos_markers[:2]]
                profiles[c_name] = {
                    "name": c_name,
                    "count": c_cnt,
                    "pct": c_pct,
                    "profile_desc": profile_desc,
                    "short_names": short_names,
                    "suggested_label": (
                        f"{' '.join(short_names)} Population"
                        if short_names
                        else f"{c_name} Population"
                    ),
                    "top_z": c_mean_z.to_dict(),
                }

            elapsed = time.perf_counter() - t0
            return formatted_labels, fallback_msg, profiles, unique_c, elapsed

        def _on_done(result):
            try:
                formatted_labels, fallback_msg, profiles, unique_c, elapsed = result

                self._assign_scoped_column(
                    raw_df, mask_cells, "Cluster", formatted_labels, default_value="Unassigned"
                )

                self.cluster_profiles = profiles
                self.list_clusters.clear()
                for c in unique_c:
                    prof = profiles[c]
                    item = QListWidgetItem(
                        f"{c}: {prof['count']:,} cells ({prof['pct']:.1f}%) "
                        f"— {', '.join(prof['short_names'])}"
                    )
                    item.setData(Qt.UserRole, c)
                    item.setData(Qt.UserRole + 1, prof)
                    self.list_clusters.addItem(item)

                if fallback_msg:
                    self.lbl_cluster_status.setText(fallback_msg)
                else:
                    self.lbl_cluster_status.setText(
                        f"{method} complete: {len(unique_c)} clusters "
                        f"across {scope_desc} ({n_subset:,} cells)."
                    )
                self.lbl_cluster_status.setStyleSheet(
                    f"color: {CONFIDENCE_HIGH_COLOR}; font-weight: bold; font-size: 11px;"
                )
                iris_log(
                    "IRIS-Phenotyper",
                    "Clustering",
                    f"Completed {method} in {elapsed:.2f}s: {len(unique_c)} clusters across "
                    f"{n_subset:,} cells (scope={scope_desc}).",
                )

                if self.list_clusters.count() > 0:
                    self.list_clusters.setCurrentRow(0)

                self._propagate_prediction_columns(
                    raw_df,
                    ["Cluster"],
                    primary_col="Cluster",
                    unique_types=unique_c,
                    markers=display_markers,
                )
            finally:
                self.btn_run_cluster.setEnabled(True)

        def _on_error(exc: Exception):
            self.btn_run_cluster.setEnabled(True)
            self.lbl_cluster_status.setText(f"Clustering failed: {str(exc)[:45]}")
            self.lbl_cluster_status.setStyleSheet(f"color: {COLOR_DANGER}; font-size: 11px;")
            iris_log("IRIS-Phenotyper", "Clustering", f"Execution error: {exc}", level="ERROR")

        self._dispatch_heavy_task(
            _compute,
            _on_done,
            _on_error,
            error_title="Clustering Error",
            error_prefix="Unsupervised clustering failed",
        )

    def _show_cluster_heatmap(self):
        raw_df = self.manual_gating.get_active_dataframe() if hasattr(self, 'manual_gating') else None
        if raw_df is None or raw_df.empty:
            self.lbl_cluster_status.setText("No active cell dataframe available.")
            self.lbl_cluster_status.setStyleSheet(f"color: {COLOR_DANGER}; font-size: 11px;")
            return

        if 'Cluster' not in raw_df.columns:
            self.lbl_cluster_status.setText("Run clustering first to generate cluster phenotypes.")
            self.lbl_cluster_status.setStyleSheet(f"color: {COLOR_DANGER}; font-size: 11px;")
            return

        # Use the specific markers selected for clustering
        markers = getattr(self, 'last_clustered_markers', None)
        if not markers:
            markers = self._get_checked_clustering_markers()
        if not markers:
            markers = self._resolve_panel_markers(raw_df)

        if self.ctx and hasattr(self.ctx, 'marker_widget') and self.ctx.marker_widget:
            try:
                target_ds = SCOPE_ALL
                subset_list = None
                if hasattr(self, "sample_scope_bar"):
                    target_ds = self.sample_scope_bar.get_scope_mode()
                    if target_ds == SCOPE_SELECTED:
                        subset_list = self.sample_scope_bar.get_checked_samples()

                selected_s = self._get_selected_samples()
                self.ctx.marker_widget.set_data(
                    df=raw_df,
                    markers=markers,
                    celltype_col='Cluster',
                    selected_samples=selected_s,
                )
                self.ctx.marker_widget.set_group_by('Cluster')
                self.ctx.marker_widget.set_current_dataset(target_ds, subset_samples=subset_list)
                self.ctx.marker_widget.set_assignment_callback(self._on_phenotype_assigned_from_heatmap)
                self.ctx.marker_widget.open_popup_window()
                if self.ctx.marker_widget.popup_dialog is not None:
                    self.ctx.marker_widget.popup_dialog.set_assignment_callback(self._on_phenotype_assigned_from_heatmap)
                    self.ctx.marker_widget.popup_dialog.set_group_by('Cluster')
                    self.ctx.marker_widget.popup_dialog.set_current_dataset(target_ds, subset_samples=subset_list)
            except Exception as e:
                self.lbl_cluster_status.setText(f"Heatmap error: {str(e)[:40]}")

    def _apply_cluster_phenotype(self):
        selected_items = self.list_clusters.selectedItems()
        if not selected_items:
            self.lbl_cluster_assign_feedback.setText("Select one or more clusters first.")
            self.lbl_cluster_assign_feedback.setStyleSheet(f"color: {COLOR_DANGER}; font-size: 11px;")
            return
        label_name = self.txt_cluster_pheno.text().strip() or self.txt_cluster_pheno.placeholderText().strip()
        if not label_name:
            self.lbl_cluster_assign_feedback.setText("Enter a phenotype label name.")
            self.lbl_cluster_assign_feedback.setStyleSheet(f"color: {COLOR_DANGER}; font-size: 11px;")
            return

        raw_df = self.manual_gating.get_active_dataframe() if hasattr(self, 'manual_gating') else None
        if raw_df is None or 'Cluster' not in raw_df.columns:
            self.lbl_cluster_assign_feedback.setText("Run clustering before assigning.")
            self.lbl_cluster_assign_feedback.setStyleSheet(f"color: {COLOR_DANGER}; font-size: 11px;")
            return

        c_targets = [str(item.data(Qt.UserRole)).strip() for item in selected_items]
        c_ints = set()
        for item in selected_items:
            val = item.data(Qt.UserRole)
            if isinstance(val, int):
                c_ints.add(val)
            else:
                m = re.findall(r'\d+', str(val))
                if m:
                    c_ints.add(int(m[0]))

        mask = raw_df['Cluster'].astype(str).str.strip().isin(c_targets)
        if not mask.any() and c_ints:
            mask = raw_df['Cluster'].isin(c_ints)

        cnt = int(mask.sum())
        if cnt == 0:
            self.lbl_cluster_assign_feedback.setText("No cells matched selected cluster(s).")
            self.lbl_cluster_assign_feedback.setStyleSheet(f"color: {COLOR_DANGER}; font-size: 11px;")
            return

        target_col = "CellType"
        if self.ctx and hasattr(self.ctx, "control_widget") and hasattr(self.ctx.control_widget, "combo_ref"):
            ref = self.ctx.control_widget.combo_ref.currentText().strip()
            if ref == "GROUP" or ref.lower() in {
                "group",
                "pathologist_gt",
                "cluster",
                "clusters",
                "leiden",
                "louvain",
                "seurat_clusters",
            }:
                target_col = "Cluster_Phenotype"
            elif ref and not ref.startswith("("):
                target_col = ref

        if target_col not in raw_df.columns:
            raw_df[target_col] = "Unassigned"
        if raw_df[target_col].dtype.name == 'category':
            if label_name not in raw_df[target_col].cat.categories:
                raw_df[target_col] = raw_df[target_col].cat.add_categories([label_name])
        raw_df.loc[mask, target_col] = label_name
        sync_fn = getattr(getattr(self.ctx, "state", None), "sync_phenotype_column", None)
        if callable(sync_fn):
            sync_fn(target_col, raw_df)

        self.manual_gating.on_gate_applied({
            'label': label_name,
            'color': '#00E5FF',
            'target_col': target_col,
            'count': cnt,
            'pct': (cnt / len(raw_df)) * 100.0,
            'markers': tuple(c_targets),
            'mask': mask.to_numpy() if hasattr(mask, 'to_numpy') else np.asarray(mask),
        })
        iris_log(
            "IRIS-Phenotyper",
            "Clustering",
            f"Assigned {cnt:,} cells from {c_targets} -> '{label_name}' ({target_col}).",
        )
        self.lbl_cluster_assign_feedback.setText(f"Assigned {cnt:,} cells from {c_targets} to '{label_name}'.")
        self.lbl_cluster_assign_feedback.setStyleSheet(
            f"color: {CONFIDENCE_HIGH_COLOR}; font-weight: bold; font-size: 11px;"
        )

    def _on_phenotype_assigned_from_heatmap(self, cluster_names: List[str], label_name: str):
        raw_df = self.manual_gating.get_active_dataframe() if hasattr(self, 'manual_gating') else None
        if raw_df is None or 'Cluster' not in raw_df.columns:
            return

        c_targets = [str(c).strip() for c in cluster_names]
        c_ints = set()
        for c in cluster_names:
            m = re.findall(r'\d+', str(c))
            if m:
                c_ints.add(int(m[0]))

        mask = raw_df['Cluster'].astype(str).str.strip().isin(c_targets)
        if not mask.any() and c_ints:
            mask = raw_df['Cluster'].isin(c_ints)

        cnt = int(mask.sum())
        if cnt == 0:
            return

        target_col = "CellType"
        if self.ctx and hasattr(self.ctx, "control_widget") and hasattr(self.ctx.control_widget, "combo_ref"):
            ref = self.ctx.control_widget.combo_ref.currentText().strip()
            if ref == "GROUP" or ref.lower() in {
                "group",
                "pathologist_gt",
                "cluster",
                "clusters",
                "leiden",
                "louvain",
                "seurat_clusters",
            }:
                target_col = "Cluster_Phenotype"
            elif ref and not ref.startswith("("):
                target_col = ref

        if target_col not in raw_df.columns:
            raw_df[target_col] = "Unassigned"
        if raw_df[target_col].dtype.name == 'category':
            if label_name not in raw_df[target_col].cat.categories:
                raw_df[target_col] = raw_df[target_col].cat.add_categories([label_name])
        raw_df.loc[mask, target_col] = label_name
        sync_fn = getattr(getattr(self.ctx, "state", None), "sync_phenotype_column", None)
        if callable(sync_fn):
            sync_fn(target_col, raw_df)

        self.manual_gating.on_gate_applied({
            'label': label_name,
            'color': '#00E5FF',
            'target_col': target_col,
            'count': cnt,
            'pct': (cnt / len(raw_df)) * 100.0,
            'markers': tuple(cluster_names),
            'mask': mask.to_numpy() if hasattr(mask, 'to_numpy') else np.asarray(mask),
        })
        iris_log(
            "IRIS-Phenotyper",
            "Clustering",
            f"Assigned {cnt:,} cells from heatmap {cluster_names} -> '{label_name}' ({target_col}).",
        )
        self.lbl_cluster_assign_feedback.setText(f"Assigned {cnt:,} cells from {cluster_names} to '{label_name}'.")
        self.lbl_cluster_assign_feedback.setStyleSheet(
            f"color: {CONFIDENCE_HIGH_COLOR}; font-weight: bold; font-size: 11px;"
        )

    def _switch_sub_panel(self, idx: int):
        self.stack.setCurrentIndex(idx)
        self._update_nav_styles(idx)
        if hasattr(self, "btn_diagnostics_popout"):
            is_hitl = (
                hasattr(self, "hitl_ensemble_widget")
                and self.stack.currentWidget() is self.hitl_ensemble_widget
            )
            if is_hitl:
                self.btn_diagnostics_popout.setToolTip(
                    "Open Human-in-the-Loop Active Learning Ensemble Phenotyping Studio Window"
                )
            else:
                self.btn_diagnostics_popout.setToolTip(
                    "Open Phenotyping Diagnostics, Nimbus Heatmap & Method Concordance Studio"
                )

    def _update_nav_styles(self, active_idx: int):
        for i, btn in enumerate(self.all_nav_buttons):
            btn.blockSignals(True)
            btn.setChecked(i == active_idx)
            btn.blockSignals(False)
            btn.setStyleSheet(segmented_nav_button_style(i == active_idx))

    def _get_cs_crop_size_px(self) -> int:
        """Return CellSighter crop window size converted to integer pixels."""
        eff = (
            float(self._scale_factor)
            if (self._scale_calibrated and self._scale_factor > 0.0)
            else 1.0
        )
        return max(8, int(round(float(self.spin_cs_crop_size.value()) / eff)))

    def set_scale_calibration(self, scale_factor: float, calibrated: bool) -> None:
        """Update physical scale (µm/px) and rescale spatial thresholds and child dialogs."""
        sf = (
            float(scale_factor)
            if (
                scale_factor is not None
                and float(scale_factor) > 0.0
                and np.isfinite(float(scale_factor))
            )
            else 1.0
        )
        is_cal = bool(calibrated and sf > 0.0)
        prev_eff = self._scale_factor if self._scale_calibrated else 1.0
        new_eff = sf if is_cal else 1.0

        if hasattr(self, "spin_stellar_dist"):
            self.spin_stellar_dist.blockSignals(True)
            try:
                val = float(self.spin_stellar_dist.value())
                px_val = val / prev_eff
                new_val = px_val * new_eff
                if not is_cal:
                    new_val = round(new_val, 1)
                self.spin_stellar_dist.setDecimals(2 if is_cal else 1)
                self.spin_stellar_dist.setSuffix(" \u00b5m" if is_cal else " px")
                self.spin_stellar_dist.setValue(new_val)
            finally:
                self.spin_stellar_dist.blockSignals(False)

        if hasattr(self, "spin_cs_crop_size"):
            self.spin_cs_crop_size.blockSignals(True)
            try:
                val = float(self.spin_cs_crop_size.value())
                px_val = val / prev_eff if prev_eff > 0.0 else val
                new_val = px_val * new_eff
                if not is_cal:
                    new_val = float(round(new_val))
                min_val = round(8.0 * new_eff, 1) if is_cal else 8.0
                if min_val <= 0.0:
                    min_val = 0.1
                max_val = max(512.0, round(512.0 * new_eff, 1)) if is_cal else 512.0
                self.spin_cs_crop_size.setRange(min_val, max_val)
                self.spin_cs_crop_size.setDecimals(1 if is_cal else 0)
                self.spin_cs_crop_size.setSingleStep(
                    round(max(0.5, 8.0 * new_eff), 1) if is_cal else 8.0
                )
                self.spin_cs_crop_size.setSuffix(" \u00b5m" if is_cal else " px")
                self.spin_cs_crop_size.setValue(max(min_val, min(max_val, new_val)))
            finally:
                self.spin_cs_crop_size.blockSignals(False)

        self._scale_factor = sf
        self._scale_calibrated = is_cal
        for child_attr in ("patch_gallery", "ensemble_studio_dialog", "iris_grid_dialog"):
            child = getattr(self, child_attr, None)
            if child is not None and hasattr(child, "set_scale_calibration"):
                child.set_scale_calibration(sf, is_cal)

    def _rebuild_cluster_profiles_from_df(self, raw_df: Optional[pd.DataFrame]) -> None:
        """Rebuild ``cluster_profiles`` and ``list_clusters`` cards from an existing ``Cluster`` column."""
        if not hasattr(self, "list_clusters"):
            return
        if raw_df is None or raw_df.empty or "Cluster" not in raw_df.columns:
            self.cluster_profiles = {}
            self.list_clusters.clear()
            return

        c_ser = raw_df["Cluster"].where(raw_df["Cluster"].notna(), "").astype(str).str.strip()
        valid_mask = (~c_ser.str.lower().isin(_UNLABELED_SENTINELS)).to_numpy(dtype=bool)
        if not np.any(valid_mask):
            self.cluster_profiles = {}
            self.list_clusters.clear()
            return

        markers = (
            getattr(self, "last_clustered_markers", None)
            or self._get_checked_clustering_markers()
            or self._resolve_panel_markers(raw_df)
        )
        marker_pairs = [
            (m, col)
            for m in markers
            for col in (resolve_marker_col(raw_df, m),)
            if col is not None and pd.api.types.is_numeric_dtype(raw_df[col])
        ]
        display_markers = [m for m, _ in marker_pairs]
        marker_cols = [c for _, c in marker_pairs]

        valid_labels = c_ser.to_numpy()[valid_mask]
        total_cells = len(valid_labels)

        def _cluster_sort_key(lbl: str) -> Tuple[int, int, str]:
            if lbl == "Noise / Outlier":
                return (2, 0, lbl)
            m_num = re.search(r"(-?\d+)", lbl)
            if m_num:
                return (0, int(m_num.group(1)), lbl)
            return (1, 0, lbl)

        unique_c = sorted(set(str(x) for x in valid_labels), key=_cluster_sort_key)

        z_mat: Optional[np.ndarray] = None
        if marker_cols:
            mg = getattr(self, "manual_gating_widget", None) or getattr(self, "manual_gating", None)
            spin_cf = getattr(mg, "spin_cofactor", None) if mg is not None else None
            cofactor = (
                max(float(spin_cf.value()), 0.1)
                if spin_cf is not None and hasattr(spin_cf, "value")
                else 5.0
            )
            raw_mat = raw_df.loc[valid_mask, marker_cols].to_numpy(dtype=np.float64, copy=True)
            finite_vals = np.where(np.isfinite(raw_mat), raw_mat, 0.0)
            df_attrs = getattr(raw_df, "attrs", None) or {}
            attr_scale = str(df_attrs.get("intensity_scale") or "").strip().lower()
            is_pre = (
                bool(
                    hasattr(self, "chk_cluster_input_transformed")
                    and self.chk_cluster_input_transformed.isChecked()
                )
                or bool(df_attrs.get("input_already_transformed", False))
                or attr_scale
                in ("arcsinh", "asinh", "log1p", "log10", "log", "zscore", "z-score", "standardized")
                or bool(finite_vals.size > 0 and float(np.min(finite_vals)) < -1e-6)
            )
            x_mat = finite_vals if is_pre else arcsinh_transform(finite_vals, cofactor=cofactor)
            ddof = 1 if len(x_mat) > 1 else 0
            m_means = x_mat.mean(axis=0)
            m_stds = x_mat.std(axis=0, ddof=ddof)
            m_stds = np.where(m_stds == 0.0, 1.0, m_stds) + 1e-6
            z_mat = (x_mat - m_means) / m_stds

        profiles: Dict[str, Dict[str, Any]] = {}
        for c_name in unique_c:
            c_mask = valid_labels == c_name
            c_cnt = int(np.count_nonzero(c_mask))
            c_pct = (c_cnt / total_cells) * 100.0 if total_cells > 0 else 0.0
            if z_mat is not None and display_markers and c_cnt > 0:
                c_mean_z = pd.Series(z_mat[c_mask].mean(axis=0), index=display_markers)
                top_z = c_mean_z.sort_values(ascending=False).head(4)
                pos_markers = [m for m, val in top_z.items() if val > 0.35]
                if not pos_markers:
                    pos_markers = list(top_z.head(2).index)
                profile_desc = ", ".join([f"{m}+ (z={c_mean_z[m]:+.1f})" for m in pos_markers[:3]])
                short_names = [f"{m}+" for m in pos_markers[:2]]
                top_z_dict = c_mean_z.to_dict()
            else:
                profile_desc = "No marker profile available"
                short_names = []
                top_z_dict = {}
            profiles[c_name] = {
                "name": c_name,
                "count": c_cnt,
                "pct": c_pct,
                "profile_desc": profile_desc,
                "short_names": short_names,
                "suggested_label": (
                    f"{' '.join(short_names)} Population"
                    if short_names
                    else f"{c_name} Population"
                ),
                "top_z": top_z_dict,
            }

        self.cluster_profiles = profiles
        self.list_clusters.blockSignals(True)
        self.list_clusters.clear()
        for c in unique_c:
            prof = profiles[c]
            suffix = f" \u2014 {', '.join(prof['short_names'])}" if prof["short_names"] else ""
            item = QListWidgetItem(
                f"{c}: {prof['count']:,} cells ({prof['pct']:.1f}%){suffix}"
            )
            item.setData(Qt.UserRole, c)
            item.setData(Qt.UserRole + 1, prof)
            self.list_clusters.addItem(item)
        self.list_clusters.blockSignals(False)
        if self.list_clusters.count() > 0:
            self.list_clusters.setCurrentRow(0)
        if hasattr(self, "lbl_cluster_status"):
            self.lbl_cluster_status.setText(
                f"Loaded {len(unique_c)} clusters ({total_cells:,} cells)."
            )
            self.lbl_cluster_status.setStyleSheet(
                f"color: {CONFIDENCE_HIGH_COLOR}; font-weight: bold; font-size: 11px;"
            )

    def set_data(self, df: Optional[pd.DataFrame] = None, markers: Optional[List[str]] = None):
        """Update child phenotyping sub-panels and scope controls for new cell data.

        Args:
            df: Optional single-cell feature DataFrame.
            markers: Optional ordered marker channel names.
        """
        if getattr(self, "_propagating_columns", False) or (
            hasattr(self, "manual_gating") and getattr(self.manual_gating, "_updating_canvas", False)
        ):
            return
        if hasattr(self, "manual_gating"):
            self.manual_gating.set_data(df, markers)
        self.sync_sample_scope(df)
        self._sync_clustering_markers()
        self._sync_reference_columns(df)
        self._sync_stellar_samples(df)
        raw_df = (
            df
            if df is not None
            else (
                self.manual_gating.get_active_dataframe()
                if hasattr(self, "manual_gating")
                else None
            )
        )
        self._rebuild_cluster_profiles_from_df(raw_df)
        if (
            getattr(self, "ensemble_studio_dialog", None) is not None
            and self.ensemble_studio_dialog.isVisible()
        ):
            try:
                _, scoped_ensemble_df, _, _ = self._resolve_scoped_rows_and_df(raw_df)
                self.ensemble_studio_dialog.refresh_from_iris(scoped_ensemble_df)
            except Exception:
                pass
        self._refresh_hitl_dock_summary_from_df(raw_df)

    def export_ui_state(self) -> Dict[str, Any]:
        """Export active Phenotyping sub-tab, scope, clustering, HITL dock, and ML controls."""
        mg_state = (
            self.manual_gating.export_ui_state()
            if hasattr(self, "manual_gating") and hasattr(self.manual_gating, "export_ui_state")
            else {}
        )
        return {
            "active_tab": int(self.stack.currentIndex()),
            "scope_mode": self.sample_scope_bar.get_scope_mode(),
            "scoped_samples": self.sample_scope_bar.get_checked_samples(),
            "manual_gating": mg_state,
            "clustering": {
                "scope": self.combo_cluster_scope.currentText(),
                "method": self.combo_cluster_method.currentText(),
                "checked_markers": self._get_checked_clustering_markers(),
                "markers_expanded": bool(self.btn_toggle_cluster_markers.isChecked()),
                "leiden_knn": int(self.spin_leiden_knn.value()),
                "leiden_res": float(self.spin_leiden_res.value()),
                "pheno_k": int(self.spin_pheno_k.value()),
                "pheno_min_size": int(self.spin_pheno_min_size.value()),
                "kmeans_k": int(self.spin_kmeans_k.value()),
                "kmeans_batch": int(self.spin_kmeans_batch.value()),
                "input_transformed": bool(self.chk_cluster_input_transformed.isChecked()),
                "label_name": self.txt_cluster_pheno.text(),
            },
            "hitl_dock": {
                "output_col": self.txt_hitl_col.text(),
                "include_morph": bool(self.chk_hitl_morph.isChecked()),
                "eb_align": bool(self.chk_hitl_eb.isChecked()),
                "mode": self.combo_hitl_mode.currentText(),
                "bundle_path": self.edit_hitl_bundle.text(),
                "grid_mode": self.combo_dock_grid_mode.currentText(),
                "grid_rows": int(self.spin_hitl_dock_rows.value()),
                "grid_cols": int(self.spin_hitl_dock_cols.value()),
                "target_w": float(self.spin_hitl_dock_target_w.value()),
                "neighbor_w": float(self.spin_hitl_dock_neighbor_w.value()),
                "nuc_style": self.combo_hitl_dock_nuc_style.currentText(),
                "cyto_style": self.combo_hitl_dock_cyto_style.currentText(),
            },
            "astir": {
                "yaml_path": self.edit_astir_yaml.text(),
                "epochs": int(self.spin_astir_epochs.value()),
                "lr": float(self.spin_astir_lr.value()),
                "batch": int(self.spin_astir_batch.value()),
                "cutoff": float(self.spin_astir_cutoff.value()),
                "unk_cutoff": float(self.spin_astir_unk.value()),
                "output_col": self.txt_astir_col.text(),
            },
            "maps": {
                "mode": self.combo_maps_mode.currentText(),
                "ref_col": self.combo_maps_ref_col.currentText(),
                "ckpt": self.edit_maps_ckpt.text(),
                "hidden": int(self.spin_maps_hidden.value()),
                "dropout": float(self.spin_maps_dropout.value()),
                "epochs": int(self.spin_maps_epochs.value()),
                "lr": float(self.spin_maps_lr.value()),
                "batch": int(self.spin_maps_batch.value()),
                "output_col": self.txt_maps_col.text(),
            },
            "stellar": {
                "ref_col": self.combo_stellar_ref_col.currentText(),
                "ref_samples": self._checked_list_items(self.list_stellar_ref_samples),
                "target_samples": self._checked_list_items(self.list_stellar_target_samples),
                "dist": float(self.spin_stellar_dist.value()),
                "epochs": int(self.spin_stellar_epochs.value()),
                "lr": float(self.spin_stellar_lr.value()),
                "seed_classes": int(self.spin_stellar_seed_classes.value()),
                "novel_thresh": float(self.spin_stellar_novel_thresh.value()),
                "ckpt": self.edit_stellar_ckpt.text(),
                "output_col": self.txt_stellar_col.text(),
            },
            "cellsighter": {
                "mode": self.combo_cs_mode.currentText(),
                "ref_col": self.combo_cs_ref_col.currentText(),
                "ckpt": self.edit_cs_ckpt.text(),
                "crop_size": float(self.spin_cs_crop_size.value()),
                "input_size": int(self.spin_cs_crop_input_size.value()),
                "norm": str(self.combo_cs_norm.currentData() or self.combo_cs_norm.currentText()),
                "epochs": int(self.spin_cs_epochs.value()),
                "lr": float(self.spin_cs_lr.value()),
                "output_col": self.txt_cs_col.text(),
            },
            "nimbus": {
                "ckpt": self.edit_nimbus_ckpt.text(),
                "quantile": float(self.spin_nimbus_quantile.value()),
                "pos_thresh": float(self.spin_nimbus_pos_thresh.value()),
                "tta": bool(self.chk_nimbus_tta.isChecked()),
                "mode": self.combo_nimbus_mode.currentText(),
                "rules": self.edit_nimbus_rules.text(),
                "clusters": int(self.spin_nimbus_clusters.value()),
                "output_col": self.txt_nimbus_col.text(),
            },
        }

    def apply_ui_state(self, cfg: Dict[str, Any]) -> None:
        """Restore Phenotyping sub-tab, scope, clustering, HITL dock, and ML controls."""
        if not isinstance(cfg, dict):
            return

        if "scoped_samples" in cfg and isinstance(cfg["scoped_samples"], list):
            self.sample_scope_bar.set_checked_samples(
                [str(s) for s in cfg["scoped_samples"]], emit=False
            )
        if "scope_mode" in cfg and cfg["scope_mode"]:
            try:
                self.sample_scope_bar.set_scope_mode(str(cfg["scope_mode"]), emit=False)
            except Exception:
                pass

        mg_cfg = cfg.get("manual_gating")
        if (
            isinstance(mg_cfg, dict)
            and hasattr(self, "manual_gating")
            and hasattr(self.manual_gating, "apply_ui_state")
        ):
            self.manual_gating.apply_ui_state(mg_cfg)

        cl = cfg.get("clustering")
        if isinstance(cl, dict):
            if "scope" in cl and cl["scope"]:
                self.combo_cluster_scope.blockSignals(True)
                self.combo_cluster_scope.setCurrentText(str(cl["scope"]))
                self.combo_cluster_scope.blockSignals(False)
            if "method" in cl and self.combo_cluster_method.findText(str(cl["method"])) >= 0:
                self.combo_cluster_method.setCurrentText(str(cl["method"]))
            if isinstance(cl.get("checked_markers"), list) and self.list_cluster_markers.count() > 0:
                target_m = {str(m) for m in cl["checked_markers"]}
                self.list_cluster_markers.blockSignals(True)
                for i in range(self.list_cluster_markers.count()):
                    it = self.list_cluster_markers.item(i)
                    it.setCheckState(Qt.Checked if it.text().strip() in target_m else Qt.Unchecked)
                self.list_cluster_markers.blockSignals(False)
                self._update_cluster_marker_count()
            if "markers_expanded" in cl:
                self.btn_toggle_cluster_markers.setChecked(bool(cl["markers_expanded"]))
                self._toggle_cluster_markers_panel()
            for key, spin, cast_fn in (
                ("leiden_knn", self.spin_leiden_knn, int),
                ("leiden_res", self.spin_leiden_res, float),
                ("pheno_k", self.spin_pheno_k, int),
                ("pheno_min_size", self.spin_pheno_min_size, int),
                ("kmeans_k", self.spin_kmeans_k, int),
                ("kmeans_batch", self.spin_kmeans_batch, int),
            ):
                if key in cl and cl[key] is not None:
                    spin.setValue(cast_fn(cl[key]))
            if "input_transformed" in cl:
                self.chk_cluster_input_transformed.setChecked(bool(cl["input_transformed"]))
            if "label_name" in cl and cl["label_name"] is not None:
                self.txt_cluster_pheno.setText(str(cl["label_name"]))

        hd = cfg.get("hitl_dock")
        if isinstance(hd, dict):
            if "output_col" in hd and hd["output_col"] is not None:
                self.txt_hitl_col.setText(str(hd["output_col"]))
            if "include_morph" in hd:
                self.chk_hitl_morph.setChecked(bool(hd["include_morph"]))
            if "eb_align" in hd:
                self.chk_hitl_eb.setChecked(bool(hd["eb_align"]))
            if "mode" in hd and self.combo_hitl_mode.findText(str(hd["mode"])) >= 0:
                self.combo_hitl_mode.setCurrentText(str(hd["mode"]))
            if "bundle_path" in hd and hd["bundle_path"] is not None:
                self.edit_hitl_bundle.setText(str(hd["bundle_path"]))
            if "grid_mode" in hd and self.combo_dock_grid_mode.findText(str(hd["grid_mode"])) >= 0:
                self.combo_dock_grid_mode.blockSignals(True)
                self.combo_dock_grid_mode.setCurrentText(str(hd["grid_mode"]))
                self.combo_dock_grid_mode.blockSignals(False)
            for key, spin, cast_fn in (
                ("grid_rows", self.spin_hitl_dock_rows, int),
                ("grid_cols", self.spin_hitl_dock_cols, int),
                ("target_w", self.spin_hitl_dock_target_w, float),
                ("neighbor_w", self.spin_hitl_dock_neighbor_w, float),
            ):
                if key in hd and hd[key] is not None:
                    spin.blockSignals(True)
                    spin.setValue(cast_fn(hd[key]))
                    spin.blockSignals(False)
            for key, combo in (
                ("nuc_style", self.combo_hitl_dock_nuc_style),
                ("cyto_style", self.combo_hitl_dock_cyto_style),
            ):
                if key in hd and combo.findText(str(hd[key])) >= 0:
                    combo.blockSignals(True)
                    combo.setCurrentText(str(hd[key]))
                    combo.blockSignals(False)

        ast = cfg.get("astir")
        if isinstance(ast, dict):
            yp = str(ast.get("yaml_path") or "").strip()
            if yp:
                self.edit_astir_yaml.setText(yp)
                if Path(yp).is_file():
                    try:
                        self.load_astir_yaml(yp)
                    except Exception:
                        pass
            for key, spin, cast_fn in (
                ("epochs", self.spin_astir_epochs, int),
                ("lr", self.spin_astir_lr, float),
                ("batch", self.spin_astir_batch, int),
                ("cutoff", self.spin_astir_cutoff, float),
                ("unk_cutoff", self.spin_astir_unk, float),
            ):
                if key in ast and ast[key] is not None:
                    spin.setValue(cast_fn(ast[key]))
            if "output_col" in ast and ast["output_col"] is not None:
                self.txt_astir_col.setText(str(ast["output_col"]))

        mp = cfg.get("maps")
        if isinstance(mp, dict):
            if "mode" in mp and self.combo_maps_mode.findText(str(mp["mode"])) >= 0:
                self.combo_maps_mode.setCurrentText(str(mp["mode"]))
            if "ref_col" in mp and self.combo_maps_ref_col.findText(str(mp["ref_col"])) >= 0:
                self.combo_maps_ref_col.setCurrentText(str(mp["ref_col"]))
            if "ckpt" in mp and mp["ckpt"] is not None:
                self.edit_maps_ckpt.setText(str(mp["ckpt"]))
            for key, spin, cast_fn in (
                ("hidden", self.spin_maps_hidden, int),
                ("dropout", self.spin_maps_dropout, float),
                ("epochs", self.spin_maps_epochs, int),
                ("lr", self.spin_maps_lr, float),
                ("batch", self.spin_maps_batch, int),
            ):
                if key in mp and mp[key] is not None:
                    spin.setValue(cast_fn(mp[key]))
            if "output_col" in mp and mp["output_col"] is not None:
                self.txt_maps_col.setText(str(mp["output_col"]))

        st = cfg.get("stellar")
        if isinstance(st, dict):
            if "ref_col" in st and self.combo_stellar_ref_col.findText(str(st["ref_col"])) >= 0:
                self.combo_stellar_ref_col.setCurrentText(str(st["ref_col"]))
            for key, lw in (
                ("ref_samples", self.list_stellar_ref_samples),
                ("target_samples", self.list_stellar_target_samples),
            ):
                if isinstance(st.get(key), list):
                    sel_set = {str(s) for s in st[key]}
                    for i in range(lw.count()):
                        it = lw.item(i)
                        it.setCheckState(Qt.Checked if it.text().strip() in sel_set else Qt.Unchecked)
            for key, spin, cast_fn in (
                ("dist", self.spin_stellar_dist, float),
                ("epochs", self.spin_stellar_epochs, int),
                ("lr", self.spin_stellar_lr, float),
                ("seed_classes", self.spin_stellar_seed_classes, int),
                ("novel_thresh", self.spin_stellar_novel_thresh, float),
            ):
                if key in st and st[key] is not None:
                    spin.setValue(cast_fn(st[key]))
            if "ckpt" in st and st["ckpt"] is not None:
                self.edit_stellar_ckpt.setText(str(st["ckpt"]))
            if "output_col" in st and st["output_col"] is not None:
                self.txt_stellar_col.setText(str(st["output_col"]))

        cs = cfg.get("cellsighter")
        if isinstance(cs, dict):
            if "mode" in cs and self.combo_cs_mode.findText(str(cs["mode"])) >= 0:
                self.combo_cs_mode.setCurrentText(str(cs["mode"]))
            if "ref_col" in cs and self.combo_cs_ref_col.findText(str(cs["ref_col"])) >= 0:
                self.combo_cs_ref_col.setCurrentText(str(cs["ref_col"]))
            if "ckpt" in cs and cs["ckpt"] is not None:
                self.edit_cs_ckpt.setText(str(cs["ckpt"]))
            for key, spin, cast_fn in (
                ("crop_size", self.spin_cs_crop_size, float),
                ("input_size", self.spin_cs_crop_input_size, int),
                ("epochs", self.spin_cs_epochs, int),
                ("lr", self.spin_cs_lr, float),
            ):
                if key in cs and cs[key] is not None:
                    spin.setValue(cast_fn(cs[key]))
            if "norm" in cs:
                idx_n = self.combo_cs_norm.findData(str(cs["norm"]))
                if idx_n < 0:
                    idx_n = self.combo_cs_norm.findText(str(cs["norm"]))
                if idx_n >= 0:
                    self.combo_cs_norm.setCurrentIndex(idx_n)
            if "output_col" in cs and cs["output_col"] is not None:
                self.txt_cs_col.setText(str(cs["output_col"]))

        nb = cfg.get("nimbus")
        if isinstance(nb, dict):
            if "ckpt" in nb and nb["ckpt"] is not None:
                self.edit_nimbus_ckpt.setText(str(nb["ckpt"]))
            for key, spin, cast_fn in (
                ("quantile", self.spin_nimbus_quantile, float),
                ("pos_thresh", self.spin_nimbus_pos_thresh, float),
                ("clusters", self.spin_nimbus_clusters, int),
            ):
                if key in nb and nb[key] is not None:
                    spin.setValue(cast_fn(nb[key]))
            if "tta" in nb:
                self.chk_nimbus_tta.setChecked(bool(nb["tta"]))
            if "mode" in nb and self.combo_nimbus_mode.findText(str(nb["mode"])) >= 0:
                self.combo_nimbus_mode.setCurrentText(str(nb["mode"]))
            if "rules" in nb and nb["rules"] is not None:
                self.edit_nimbus_rules.setText(str(nb["rules"]))
            if "output_col" in nb and nb["output_col"] is not None:
                self.txt_nimbus_col.setText(str(nb["output_col"]))

        active_tab = cfg.get("active_tab")
        if isinstance(active_tab, int) and 0 <= active_tab < self.stack.count():
            self._switch_sub_panel(active_tab)

    def closeEvent(self, event) -> None:
        """Close child diagnostics and studio windows and tear down canvas patch grids.

        Args:
            event: Qt close event instance.
        """
        if getattr(self, "ensemble_studio_dialog", None) is not None:
            dlg = self.ensemble_studio_dialog
            try:
                if hasattr(dlg, "exit_iris_canvas_grid"):
                    dlg.exit_iris_canvas_grid()
                elif getattr(dlg, "canvas_grid_ctrl", None) is not None and getattr(
                    dlg.canvas_grid_ctrl, "is_active", False
                ):
                    dlg.canvas_grid_ctrl.exit_grid()
            except Exception:
                pass
        if getattr(self, "diagnostics_dialog", None) is not None:
            try:
                self.diagnostics_dialog.close()
            except Exception:
                pass
        if getattr(self, "ensemble_studio_dialog", None) is not None:
            try:
                self.ensemble_studio_dialog.close()
            except Exception:
                pass
        super().closeEvent(event)
