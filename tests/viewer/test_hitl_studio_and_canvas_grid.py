"""Consolidated HITL Ensemble Studio, Prior Matrix, Patch Gallery, IRIS Grid, Canvas Patch Grid, HUD, and real ES TMA cohort tests."""
from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import dask.array as da
import matplotlib.colors as mcolors
import napari
import numpy as np
import pandas as pd
import pytest
import tifffile
from napari.utils.colormaps import Colormap
from qtpy.QtCore import Qt
from qtpy.QtGui import QImage
from qtpy.QtTest import QTest
from qtpy.QtWidgets import (
    QAction,
    QApplication,
    QCheckBox,
    QComboBox,
    QGraphicsPathItem,
    QGraphicsPixmapItem,
    QLabel,
    QMenu,
    QPushButton,
    QTableWidgetSelectionRange,
    QTabWidget,
)

from iris_phenotyper.hitl_ensemble import (
    HITLEnsembleConfig,
    run_stage1_seed_selection,
    train_stage2_models,
)
from iris_viewer.app.services.color_service import ColorService
from iris_viewer.core.context import AppContext
from iris_viewer.core.state import ViewerAppState
from iris_viewer.widgets.canvas_legend import CanvasLegendOverlay
from iris_viewer.widgets.legend import ViewerLegendWidget
from iris_viewer.widgets.phenotyping.canvas_patch_grid import (
    CANVAS_GRID_MODES,
    CONTOUR_LINE_STYLES,
    GRID_MODE_ALL_CLUSTERS,
    GRID_MODE_MARKER_SPLIT,
    GRID_MODE_SELECTED_CLUSTER,
    CanvasPatchGridController,
    CanvasPatchReviewHUD,
    style_contour_polylines,
)
from iris_viewer.widgets.phenotyping.diagnostics_dialog import PhenotyperDiagnosticDialog
from iris_viewer.widgets.phenotyping.ensemble_inspector_widgets import (
    PriorMarkerMatrixWidget,
    combine_whole_cell_mask,
    extract_patch_contour_polylines,
    extract_positive_cell_id,
    resolve_patch_mask_and_target_id,
    split_compartment_masks,
)
from iris_viewer.widgets.phenotyping.ensemble_studio_dialog import (
    HITLEnsembleStudioDialog,
    _normalize_role_key,
)
from iris_viewer.widgets.phenotyping.panel import PhenotyperPanelWidget
from iris_viewer.widgets.phenotyping.patch_gallery_widget import (
    ChannelRolesDialog,
    DiskBackedFOVPatchProvider,
    IRISGridDialog,
    PriorMarkerMatrixDialog,
    QuantitativeProfileDialog,
    SpatialPatchGalleryWidget,
)


class _DummySignal:
    def __init__(self) -> None:
        self._callbacks: List[Any] = []

    def connect(self, fn: Any) -> None:
        self._callbacks.append(fn)

    def emit(self, event: Any = None) -> None:
        for cb in list(self._callbacks):
            cb(event)


class _DummyLayer:
    def __init__(self, data: Any, name: str, layer_type: str = "image", **kwargs: Any) -> None:
        self.data = data
        self.name = name
        self.layer_type = layer_type
        self.visible = bool(kwargs.get("visible", True))
        self.scale = kwargs.get("scale", (1.0, 1.0))
        self.translate = kwargs.get("translate", (0.0, 0.0))
        self.metadata = dict(kwargs.get("metadata") or {})
        self.colormap = kwargs.get("colormap", "gray")
        self.contrast_limits = list(kwargs.get("contrast_limits", [0.0, 1.0]))
        self.gamma = float(kwargs.get("gamma", 1.0))
        self.opacity = float(kwargs.get("opacity", 1.0))
        self.blending = kwargs.get("blending", "translucent")
        self.interpolation2d = kwargs.get("interpolation2d", "nearest")
        self.edge_color = kwargs.get("edge_color", "#FFFFFF")
        self.edge_width = kwargs.get("edge_width", 1.0)
        self.face_color = kwargs.get("face_color", "transparent")
        self.mode = "pan_zoom"
        self.events = SimpleNamespace(
            data=_DummySignal(),
            visible=_DummySignal(),
            colormap=_DummySignal(),
            contrast_limits=_DummySignal(),
        )


class _FakeLayerList(list):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.selection = SimpleNamespace(active=None)

    def __contains__(self, item: Any) -> bool:
        if isinstance(item, str):
            return any(lyr.name == item for lyr in self)
        return super().__contains__(item)

    def __getitem__(self, item: Any) -> Any:
        if isinstance(item, str):
            for lyr in self:
                if lyr.name == item:
                    return lyr
            raise KeyError(item)
        return super().__getitem__(item)


class _FakeViewer:
    def __init__(self) -> None:
        self.layers = _FakeLayerList()
        self.camera = SimpleNamespace(center=(32.0, 32.0), zoom=1.0)
        self.grid = SimpleNamespace(enabled=False)
        self.mouse_drag_callbacks: List[Any] = []

    def add_points(self, data: Any, name: str = "Points", **kwargs: Any) -> _DummyLayer:
        lyr = _DummyLayer(data, name=name, layer_type="points", **kwargs)
        self.layers.append(lyr)
        return lyr

    def add_image(self, data: Any, name: str = "Image", **kwargs: Any) -> _DummyLayer:
        lyr = _DummyLayer(data, name=name, layer_type="image", **kwargs)
        self.layers.append(lyr)
        return lyr

    def add_shapes(self, data: Any, name: str = "Shapes", **kwargs: Any) -> _DummyLayer:
        lyr = _DummyLayer(data, name=name, layer_type="shapes", **kwargs)
        self.layers.append(lyr)
        return lyr

    def reset_view(self) -> None:
        pass


def _make_r12_standard_prior() -> pd.DataFrame:
    """Build a 4-class x 5-marker hierarchical prior matrix."""
    data = {
        "CD3": [1.0, 1.0, 0.0, 0.0],
        "CD4": [1.0, 0.0, 0.0, 0.0],
        "CD8": [0.0, 1.0, 0.0, 0.0],
        "CD20": [0.0, 0.0, 1.0, 0.0],
        "CK": [0.0, 0.0, 0.0, 1.0],
    }
    return pd.DataFrame(
        data,
        index=pd.Index(
            ["CD4+ T cells", "CD8+ T cells", "B cells", "Epithelial cells"],
            name="CellTypes",
        ),
    )


def _make_r12_multicore_cohort(
    n_per_core: int = 80,
    n_cores: int = 4,
    *,
    dim_core_idx: Optional[int] = None,
    bg_core_idx: Optional[int] = None,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generate a synthetic multi-core cohort with IRIS _mean & regionprops columns."""
    rng = np.random.default_rng(seed)
    prior = _make_r12_standard_prior()
    cell_types = list(prior.index)

    rows: List[Dict[str, Any]] = []
    for c_idx in range(n_cores):
        core_name = f"Core_{c_idx + 1}"
        gain = 0.55 if dim_core_idx is not None and c_idx == dim_core_idx else 1.0
        for obj_num in range(1, n_per_core + 1):
            ct = cell_types[(obj_num - 1) % len(cell_types)]
            sig = prior.loc[ct]
            cd3 = (rng.normal(24.0, 2.5) if sig["CD3"] == 1 else rng.normal(0.5, 0.2)) * gain
            cd4 = (rng.normal(22.0, 2.2) if sig["CD4"] == 1 else rng.normal(0.5, 0.2)) * gain
            cd8 = (rng.normal(22.0, 2.2) if sig["CD8"] == 1 else rng.normal(0.5, 0.2)) * gain
            cd20 = (rng.normal(26.0, 2.5) if sig["CD20"] == 1 else rng.normal(0.5, 0.2)) * gain
            ck = (rng.normal(28.0, 3.0) if sig["CK"] == 1 else rng.normal(0.5, 0.2)) * gain
            if bg_core_idx is not None and c_idx == bg_core_idx:
                cd20 += 4.5

            rows.append(
                {
                    "ObjectNumber": obj_num,
                    "Image": core_name,
                    "Pos_X": float(12.0 + (obj_num % 10) * 18.0 + rng.normal(0, 1.0)),
                    "Pos_Y": float(12.0 + (obj_num // 10) * 18.0 + rng.normal(0, 1.0)),
                    "area": float(rng.uniform(70.0, 140.0)),
                    "perimeter": float(rng.uniform(32.0, 44.0)),
                    "major_axis_length": float(rng.uniform(11.0, 16.0)),
                    "minor_axis_length": float(rng.uniform(7.5, 10.5)),
                    "eccentricity": float(rng.uniform(0.3, 0.75)),
                    "DAPI_mean": float(rng.normal(30.0, 3.0)),
                    "Ki67_mean": float(rng.normal(6.0, 2.0)),
                    "CD3_mean": max(0.05, float(cd3)),
                    "CD4_mean": max(0.05, float(cd4)),
                    "CD8_mean": max(0.05, float(cd8)),
                    "CD20_mean": max(0.05, float(cd20)),
                    "CK_mean": max(0.05, float(ck)),
                    "GROUP": ct,
                }
            )
    return pd.DataFrame(rows), prior


def _make_r12_gui_scene(
    n_per_sample: int = 36,
    *,
    seed: int = 19,
) -> Tuple[pd.DataFrame, List[str], np.ndarray, np.ndarray, AppContext]:
    """Create a 2-sample GUI cohort plus (6, 64, 64) FOV image, mask, and fake viewer."""
    rng = np.random.default_rng(seed)
    rows: List[Dict[str, Any]] = []
    for s_idx, sample_name in enumerate(("Sample_A", "Sample_B")):
        for obj_num in range(1, n_per_sample + 1):
            bucket = (obj_num - 1) % 3
            grid_i = (obj_num - 1) % 6
            px = float(8 + (grid_i % 3) * 18)
            py = float(8 + (grid_i // 3) * 24)
            is_ambig = obj_num in (1, 2) and s_idx == 0
            cd3 = float(rng.normal(24.0, 2.0)) if bucket == 0 else float(rng.normal(0.4, 0.15))
            cd20 = float(rng.normal(24.0, 2.0)) if bucket == 1 else float(rng.normal(0.4, 0.15))
            ck = float(rng.normal(26.0, 2.0)) if bucket == 2 else float(rng.normal(0.4, 0.15))
            if is_ambig:
                cd3, cd20, ck = 14.0, 14.0, 0.4
            rows.append(
                {
                    "ObjectNumber": obj_num,
                    "Image": sample_name,
                    "Pos_X": px,
                    "Pos_Y": py,
                    "area": 100.0,
                    "perimeter": 36.0,
                    "major_axis_length": 12.0,
                    "minor_axis_length": 10.0,
                    "eccentricity": 0.5,
                    "DAPI_mean": 30.0,
                    "CD3_mean": max(0.05, cd3),
                    "CD20_mean": max(0.05, cd20),
                    "CK_mean": max(0.05, ck),
                    "Ref_CellType": ["T cells", "B cells", "Epithelial cells"][bucket],
                }
            )

    df = pd.DataFrame(rows)
    markers = ["DAPI", "CD3", "CD20", "CK"]
    img = rng.uniform(0.1, 1.0, size=(len(markers), 64, 64)).astype(np.float32)
    mask = np.zeros((64, 64), dtype=np.int32)
    for idx in range(6):
        r0 = 4 + (idx // 3) * 24
        c0 = 4 + (idx % 3) * 18
        mask[r0 : r0 + 10, c0 : c0 + 10] = idx + 1
        img[0, r0 : r0 + 10, c0 : c0 + 10] = 25.0
        img[1 + (idx % 3), r0 : r0 + 10, c0 : c0 + 10] = 20.0

    state = ViewerAppState()
    state.features_df = df
    state.master_df = df.copy()
    state.current_mapped_df = df.copy()
    state.resolved_dfs = {
        "Sample_A": df[df["Image"] == "Sample_A"].copy(),
        "Sample_B": df[df["Image"] == "Sample_B"].copy(),
    }
    state.markers = list(markers)
    state.raw_image = img
    state.current_mask = mask
    state.current_sample_name = "Sample_A"
    state.multi_sample_images = {"Sample_A": img, "Sample_B": img}
    state.masks_map = {"Sample_A": mask, "Sample_B": mask}

    combo_ref = QComboBox()
    combo_ref.addItems(["Ref_CellType"])
    cw = SimpleNamespace(combo_ref=combo_ref)
    viewer = _FakeViewer()
    ctx = AppContext(viewer=viewer, state=state, control_widget=cw)
    return df, markers, img, mask, ctx


def test_phenotyper_panel_hitl_quick_pipeline_and_diagnostics_gui(qapp):
    """Verify 8-tab panel, header pop-out routing, 6-column propagation, and diagnostics."""
    df, markers, _, _, ctx = _make_r12_gui_scene(n_per_sample=36)
    panel = PhenotyperPanelWidget(ctx=ctx)
    panel.set_data(df=df, markers=markers)

    # Verify 4x2 nav grid & HITL Ensemble at index 2
    assert len(panel.nav_buttons) == 4
    assert len(panel.dl_nav_buttons) == 4
    assert [b.text() for b in panel.nav_buttons] == [
        "Manual Gating",
        "Clustering",
        "HITL Ensemble",
        "ASTIR",
    ]
    assert [b.text() for b in panel.dl_nav_buttons] == [
        "MAPS",
        "STELLAR",
        "CellSighter",
        "Nimbus",
    ]
    assert panel.stack.count() == 8
    assert panel.btn_diagnostics_popout.text() == "\u2922 Pop-up Window"

    # Switch to tab 0 -> Pop-up opens PhenotyperDiagnosticDialog
    panel.all_nav_buttons[0].click()
    qapp.processEvents()
    diag_popup = panel.open_diagnostics_dialog()
    assert isinstance(diag_popup, PhenotyperDiagnosticDialog)
    diag_popup.close()

    # Switch to tab 2 -> Seed gating & run quick Stage 1-3 pipeline
    panel.btn_nav_hitl_ensemble.click()
    qapp.processEvents()
    assert panel.stack.currentIndex() == 2

    panel.btn_hitl_seed_gating.click()
    qapp.processEvents()
    assert "Populated" in panel.lbl_hitl_prior_status.text()

    assert panel.combo_hitl_mode.currentText() == "Optuna Bayesian HPO"
    panel_modes = [
        panel.combo_hitl_mode.itemText(i) for i in range(panel.combo_hitl_mode.count())
    ]
    assert "Fast Calibrated Preset" in panel_modes
    assert "Load Saved Model Bundle" in panel_modes
    panel.combo_hitl_mode.setCurrentText("Fast Calibrated Preset")
    assert panel.combo_hitl_mode.currentText() == "Fast Calibrated Preset"
    panel.btn_run_hitl.click()
    qapp.processEvents()

    expected_cols = [
        "HITL_Ensemble_CellType",
        "HITL_Ensemble_CellType_Confidence",
        "HITL_Ensemble_CellType_Agreement",
        "HITL_Ensemble_CellType_ConfidenceLevel",
        "HITL_Ensemble_CellType_TriageReason",
        "HITL_Ensemble_CellType_IsLowConf",
    ]
    for col in expected_cols:
        assert col in df.columns
        assert col in ctx.state.master_df.columns
        assert col in ctx.state.current_mapped_df.columns
        assert col in ctx.state.resolved_dfs["Sample_A"].columns
    assert ctx.control_widget.combo_ref.findText("HITL_Ensemble_CellType") >= 0
    assert "HITL Ensemble applied" in panel.lbl_hitl_status.text()

    # PhenotyperDiagnosticDialog discovery of HITL_Ensemble_CellType & _IsLowConf
    diag = PhenotyperDiagnosticDialog(df=df, ctx=ctx)
    cat_cols = [diag.combo_conc_a.itemText(i) for i in range(diag.combo_conc_a.count())]
    conf_cols = [diag.combo_conf_col.itemText(i) for i in range(diag.combo_conf_col.count())]
    novel_cols = [diag.combo_novel_col.itemText(i) for i in range(diag.combo_novel_col.count())]
    assert "HITL_Ensemble_CellType" in cat_cols
    assert "HITL_Ensemble_CellType_Confidence" in conf_cols
    assert "HITL_Ensemble_CellType_IsLowConf" in novel_cols

    diag.combo_conf_col.setCurrentText("HITL_Ensemble_CellType_Confidence")
    diag.combo_novel_col.setCurrentText("HITL_Ensemble_CellType_IsLowConf")
    diag._render_confidence_tab()
    assert "Mean" in diag.lbl_conf_summary.text()

    # Context-aware header Pop-up on tab 2 opens HITLEnsembleStudioDialog
    studio_popup = panel.open_diagnostics_dialog()
    assert isinstance(studio_popup, HITLEnsembleStudioDialog)

    diag.close()
    panel.close()
    qapp.processEvents()


def test_hitl_studio_dialog_end_to_end_gui_and_pub_studio(qapp):
    """Verify PriorMatrixWidget cycling, Stage 1-4 Studio flow, FOV crop, jump, AL, & Studio."""
    # 1. PriorMarkerMatrixWidget cell cycling (1 -> 0 -> NaN -> 1)
    pmw = PriorMarkerMatrixWidget()
    init_prior = pd.DataFrame(
        {"CD3": [1.0, 0.0], "CD20": [0.0, 1.0]},
        index=pd.Index(["T cells", "B cells"], name="CellTypes"),
    )
    pmw.set_prior(init_prior, all_markers=["CD3", "CD20"])
    pmw._on_cell_clicked(0, 0)  # 1 -> 0
    assert pmw.get_prior().iloc[0, 0] == 0.0
    pmw._on_cell_clicked(0, 0)  # 0 -> NaN (Ignore)
    assert np.isnan(pmw.get_prior().iloc[0, 0])
    pmw._on_cell_clicked(0, 0)  # NaN -> 1
    assert pmw.get_prior().iloc[0, 0] == 1.0

    assert pmw.add_phenotype("NK cells") is True
    assert pmw.set_unset_to_zero() == 2
    assert (pmw.get_prior().loc["NK cells"] == 0.0).all()
    pmw.close()

    # 2. Full HITLEnsembleStudioDialog integrated with PhenotyperPanelWidget
    df, markers, _, _, ctx = _make_r12_gui_scene(n_per_sample=45)
    panel = PhenotyperPanelWidget(ctx=ctx)
    panel.set_data(df=df, markers=markers)
    panel.btn_nav_hitl_ensemble.click()
    qapp.processEvents()

    studio = panel.open_ensemble_studio_dialog(stage_index=0)
    assert isinstance(studio, HITLEnsembleStudioDialog)
    assert studio.tabs.count() == 5
    assert panel.combo_hitl_mode.currentText() == "Optuna Bayesian HPO"
    assert studio.combo_stage2_mode.currentText() == "Optuna Bayesian HPO"
    studio_modes = [
        studio.combo_stage2_mode.itemText(i)
        for i in range(studio.combo_stage2_mode.count())
    ]
    assert "Fast Calibrated Preset" in studio_modes
    assert studio.chk_models["xgboost"].isChecked() is True
    assert studio.chk_models["catboost"].isChecked() is True
    assert studio.chk_models["lightgbm"].isChecked() is False
    assert studio.chk_models["random_forest"].isChecked() is False
    assert studio.chk_models["lightgbm"].isEnabled() is True
    assert studio.chk_models["random_forest"].isEnabled() is True
    assert studio._selected_model_names() == ["xgboost", "catboost"]
    studio.chk_models["lightgbm"].setChecked(True)
    studio.chk_models["random_forest"].setChecked(True)
    assert set(studio._selected_model_names()) == {
        "xgboost",
        "catboost",
        "lightgbm",
        "random_forest",
    }
    studio.chk_models["lightgbm"].setChecked(False)
    studio.chk_models["random_forest"].setChecked(False)
    assert studio._selected_model_names() == ["xgboost", "catboost"]

    # Seed prior & run Stage 1
    studio.seed_prior_from_gating()
    studio.spin_min_seeds.setValue(10)
    studio._on_run_stage1_clicked()
    qapp.processEvents()
    assert studio.stage1_res is not None
    assert studio.stage1_res.summary["n_seeds"] >= 15

    # Run Stage 2 (fast_preset, no outer CV for speed) with default learner checkboxes
    studio.chk_outer_cv.setChecked(False)
    studio.combo_stage2_mode.setCurrentText("Fast Calibrated Preset")
    assert studio.combo_stage2_mode.currentText() == "Fast Calibrated Preset"
    studio._on_run_stage2_clicked()
    qapp.processEvents()
    assert studio.stage2_res is not None
    assert studio.table_stage2_metrics.rowCount() == 2
    assert set(studio.stage2_res.models.keys()) == {"xgboost", "catboost"}

    # Run Stage 3 (tight agreement / prob margin so some LOW cells enter queue)
    studio.spin_agree_thresh.setValue(0.80)
    studio.spin_top2_margin.setValue(0.30)
    studio._on_run_stage3_clicked()
    qapp.processEvents()
    assert studio.stage3_res is not None
    assert studio.df_working is not None

    # Switch to Stage 4 (tab index 3) and inspect queue + filters (Individual Cells mode)
    studio.show_stage_tab(3)
    qapp.processEvents()
    studio.combo_queue_mode.setCurrentText("Individual Cells")
    studio.combo_review_status.setCurrentText("All")
    studio.combo_review_sample.setCurrentText("Sample_A")
    studio.combo_review_sort.setCurrentText("Conflict Score")
    qapp.processEvents()
    assert studio.table_review_queue.rowCount() > 0

    # Verify Stage 4 Quantitative Profile, Locate on Slide, and native IRIS Canvas Patch Grid
    studio.table_review_queue.selectRow(0)
    studio._inspect_queue_row(0)
    qapp.processEvents()
    assert len(studio.stage4_quant_profile.fig.axes) == 2

    assert studio.btn_locate_on_slide.isEnabled() is True
    studio.btn_locate_on_slide.click()
    qapp.processEvents()
    selected_row = studio._resolve_active_cell_row()
    assert selected_row is not None
    assert selected_row.get("file") == "Sample_A"
    assert "HITL Selected Cell" in ctx.viewer.layers
    assert ctx.viewer.camera.zoom >= 4.0

    # Project All Micro-Clusters onto ctx.viewer and exit cleanly
    assert studio.show_on_iris_canvas("All Micro-Clusters") is True
    qapp.processEvents()
    assert studio.canvas_grid_ctrl.is_active is True
    assert studio.btn_exit_canvas_grid.isEnabled() is True
    assert any(lyr.name.startswith("Patch Grid - ") for lyr in ctx.viewer.layers)
    assert studio.exit_iris_canvas_grid() is True
    qapp.processEvents()
    assert studio.canvas_grid_ctrl.is_active is False
    assert not any(lyr.name.startswith("Patch Grid - ") for lyr in ctx.viewer.layers)
    assert "HITL Selected Cell" in ctx.viewer.layers

    # Adjudicate cells: Accept Candidate, Assign Runner-Up, Mark Unassigned, Novel Phenotype
    studio.table_review_queue.selectRow(0)
    studio.btn_accept_candidate.click()
    if studio.table_review_queue.rowCount() > 1:
        studio.table_review_queue.selectRow(1)
        studio.btn_assign_runner_up.click()
    if studio.table_review_queue.rowCount() > 2:
        studio.table_review_queue.selectRow(2)
        studio.btn_mark_unassigned.click()
    if studio.table_review_queue.rowCount() > 4:
        studio.table_review_queue.selectRow(3)
        studio.combo_adjudicate_label.setCurrentText("Novel_APC_Subset")
        studio.btn_apply_review_label.click()
        studio.table_review_queue.selectRow(4)
        studio.combo_adjudicate_label.setCurrentText("Novel_APC_Subset")
        studio.btn_apply_review_label.click()
    qapp.processEvents()

    reviewed_mask = studio.df_working["review_status"].astype(str) == "reviewed"
    assert int(reviewed_mask.sum()) >= 1

    # Run Iterative Active-Learning Retrain (live) & check convergence table
    studio.chk_al_dry_run.setChecked(False)
    studio.btn_run_al_retrain.click()
    qapp.processEvents()
    assert studio.review_round == 1
    assert len(studio.convergence_df) >= 2
    assert studio.table_conv_history.rowCount() >= 2

    # Open Figure Studio across tabs 0..4 and verify clean rendering
    for tab_idx in range(5):
        studio.show_stage_tab(tab_idx)
        qapp.processEvents()
        if tab_idx == 3 and studio.stage4_quant_profile._last_args is None:
            studio.combo_review_status.setCurrentText("All")
            if studio.table_review_queue.rowCount() > 0:
                studio._inspect_queue_row(0)
        pub = studio.open_publication_studio()
        assert pub is not None
        assert bool(pub.windowFlags() & Qt.Window)
        pub.close()

    panel.close()
    qapp.processEvents()


def _make_prior_4x4() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "CD3": [1.0, 1.0, 0.0, 0.0],
            "CD4": [1.0, 0.0, 0.0, 0.0],
            "CD20": [0.0, 0.0, 1.0, 0.0],
            "CK": [0.0, 0.0, 0.0, 1.0],
        },
        index=pd.Index(
            ["CD4+ T cells", "CD8+ T cells", "B cells", "Epithelial cells"],
            name="CellTypes",
        ),
    )


def _make_r13_multicore_cohort(
    n_cores: int = 5,
    n_per_core: int = 48,
    *,
    seed: int = 101,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    prior = pd.DataFrame(
        {
            "CD3": [1.0, 1.0, 0.0, 0.0],
            "CD4": [1.0, 0.0, 0.0, 0.0],
            "CD8": [0.0, 1.0, 0.0, 0.0],
            "CD20": [0.0, 0.0, 1.0, 0.0],
            "CK": [0.0, 0.0, 0.0, 1.0],
        },
        index=pd.Index(
            ["CD4+ T cells", "CD8+ T cells", "B cells", "Epithelial cells"],
            name="CellTypes",
        ),
    )
    cts = list(prior.index)
    rows: List[Dict[str, Any]] = []
    for c_idx in range(n_cores):
        cname = f"Core_{c_idx + 1}"
        for obj_num in range(1, n_per_core + 1):
            ct = cts[(obj_num - 1) % len(cts)]
            sig = prior.loc[ct]
            grid_i = (obj_num - 1) % 6
            px = float(14 + (grid_i % 3) * 24)
            py = float(14 + (grid_i // 3) * 28)
            rows.append(
                {
                    "ObjectNumber": obj_num,
                    "Image": cname,
                    "Pos_X": px,
                    "Pos_Y": py,
                    "area": float(rng.uniform(75.0, 130.0)),
                    "perimeter": float(rng.uniform(32.0, 42.0)),
                    "major_axis_length": float(rng.uniform(11.0, 15.0)),
                    "minor_axis_length": float(rng.uniform(8.0, 10.5)),
                    "eccentricity": float(rng.uniform(0.3, 0.7)),
                    "DAPI_mean": float(rng.normal(28.0, 2.5)),
                    "Ki67_mean": float(rng.normal(5.0, 1.5)),
                    "CD3_mean": max(
                        0.05, float(rng.normal(24.0 if sig["CD3"] == 1 else 0.4, 2.0))
                    ),
                    "CD4_mean": max(
                        0.05, float(rng.normal(22.0 if sig["CD4"] == 1 else 0.4, 2.0))
                    ),
                    "CD8_mean": max(
                        0.05, float(rng.normal(22.0 if sig["CD8"] == 1 else 0.4, 2.0))
                    ),
                    "CD20_mean": max(
                        0.05, float(rng.normal(25.0 if sig["CD20"] == 1 else 0.4, 2.0))
                    ),
                    "CK_mean": max(
                        0.05, float(rng.normal(26.0 if sig["CK"] == 1 else 0.4, 2.0))
                    ),
                    "GROUP": ct,
                }
            )
    return pd.DataFrame(rows), prior


def _make_r13_panel_ctx(
    df: pd.DataFrame,
    markers: List[str],
    *,
    img: Optional[np.ndarray] = None,
    mask: Optional[np.ndarray] = None,
    sample_name: Optional[str] = None,
) -> AppContext:
    state = ViewerAppState()
    state.features_df = df
    state.master_df = df.copy()
    state.current_mapped_df = df.copy()
    if "Image" in df.columns:
        state.resolved_dfs = {
            str(s): df[df["Image"] == s].copy() for s in df["Image"].unique()
        }
    state.markers = list(markers)
    state.raw_image = img
    state.current_mask = mask
    state.current_sample_name = sample_name
    if img is not None and sample_name:
        state.multi_sample_images = {sample_name: img}
    if mask is not None and sample_name:
        state.masks_map = {sample_name: mask}

    combo_ref = QComboBox()
    ref_cols = [c for c in ("GROUP", "Ref_CellType") if c in df.columns]
    if ref_cols:
        combo_ref.addItems(ref_cols)
    cw = SimpleNamespace(combo_ref=combo_ref)
    return AppContext(viewer=_FakeViewer(), state=state, control_widget=cw)


@pytest.mark.slow_regression
def test_round13_nav_bar_order_and_popup_routing(qapp):
    """Verify Round 13 2x4 nav layout (HITL Ensemble at index 2) and Pop-up routing."""
    df, _ = _make_r13_multicore_cohort(n_cores=2, n_per_core=16, seed=11)
    markers = ["DAPI", "Ki67", "CD3", "CD4", "CD8", "CD20", "CK"]
    ctx = _make_r13_panel_ctx(df, markers)
    panel = PhenotyperPanelWidget(ctx=ctx)
    panel.set_data(df=df, markers=markers)

    try:
        assert [b.text() for b in panel.nav_buttons] == [
            "Manual Gating",
            "Clustering",
            "HITL Ensemble",
            "ASTIR",
        ]
        assert [b.text() for b in panel.dl_nav_buttons] == [
            "MAPS",
            "STELLAR",
            "CellSighter",
            "Nimbus",
        ]
        assert panel.stack.count() == 8

        # Index 2 activates hitl_ensemble_widget and routes Pop-up to HITLEnsembleStudioDialog
        panel.nav_buttons[2].click()
        qapp.processEvents()
        assert panel.stack.currentIndex() == 2
        assert panel.stack.currentWidget() is panel.hitl_ensemble_widget
        studio_dlg = panel.open_diagnostics_dialog()
        assert isinstance(studio_dlg, HITLEnsembleStudioDialog)

        # Index 3 activates astir_widget and routes Pop-up to PhenotyperDiagnosticDialog
        panel.nav_buttons[3].click()
        qapp.processEvents()
        assert panel.stack.currentIndex() == 3
        assert panel.stack.currentWidget() is panel.astir_widget
        diag_dlg = panel.open_diagnostics_dialog()
        assert isinstance(diag_dlg, PhenotyperDiagnosticDialog)
    finally:
        panel.close()
        qapp.processEvents()


# 2. Studio Naming, Stage 1 Pop-ups & Matrix Colors


@pytest.mark.slow_regression
def test_round13_studio_naming_collapsible_popups_and_matrix_colors(qapp):
    """Verify Studio naming, collapsible settings, ChannelRolesDialog, and Prior Matrix sync."""
    df, prior = _make_r13_multicore_cohort(n_cores=2, n_per_core=20, seed=22)
    studio = HITLEnsembleStudioDialog(df=df)
    studio.show()
    qapp.processEvents()

    try:
        assert (
            studio.windowTitle()
            == "Human-in-the-Loop Active Learning Ensemble Phenotyping Studio"
        )
        assert studio.tabs.tabText(0) == "1. High Confidence Cell Selection"

        stage1_tab = studio.tabs.widget(0)
        label_texts = [lbl.text() for lbl in stage1_tab.findChildren(QLabel)]
        combo_items = [
            studio.combo_stage1_view.itemText(i)
            for i in range(studio.combo_stage1_view.count())
        ]
        all_stage1_text = " ".join(label_texts + combo_items + [studio.chk_eb_align.text()])
        assert "Empirical-Bayes" in all_stage1_text
        assert any("Step 1:" in txt for txt in label_texts)
        assert "Channel Roles" in label_texts
        assert "Prior Marker Knowledge Matrix" in label_texts
        assert studio.btn_run_stage1.text() == "Select Cells"
        assert "Empirical-Bayes Aligned Marker Heatmap" in combo_items
        assert "Empirical-Bayes Core Alignment" in combo_items

        # Spillover Quantile hidden initially inside collapsed Advanced Calibration Settings
        assert studio.btn_adv_cal_toggle.isChecked() is False
        assert studio.adv_cal_container.isVisible() is False
        assert studio.spin_spillover_q.isVisible() is False

        studio.btn_adv_cal_toggle.click()
        qapp.processEvents()
        assert studio.btn_adv_cal_toggle.isChecked() is True
        assert studio.adv_cal_container.isVisible() is True
        assert studio.spin_spillover_q.isVisible() is True

        # ChannelRolesDialog search filter + batch buttons + two-way sync
        roles_dlg = studio._on_open_channel_roles_dialog()
        assert isinstance(roles_dlg, ChannelRolesDialog)
        qapp.processEvents()

        roles_dlg.edit_search.setText("CD3")
        qapp.processEvents()
        markers_order = roles_dlg._markers
        cd3_row = markers_order.index("CD3")
        for r_idx in range(roles_dlg.table_roles.rowCount()):
            assert roles_dlg.table_roles.isRowHidden(r_idx) is (r_idx != cd3_row)

        roles_dlg.edit_search.setText("")
        qapp.processEvents()

        cd20_row = markers_order.index("CD20")
        ki67_row = markers_order.index("Ki67")

        roles_dlg.table_roles.clearSelection()
        roles_dlg.table_roles.selectRow(ki67_row)
        roles_dlg.btn_set_technical.click()
        assert roles_dlg.get_roles()["Ki67"] == "technical"

        roles_dlg.table_roles.clearSelection()
        roles_dlg.table_roles.selectRow(cd20_row)
        roles_dlg.btn_set_exclude.click()
        assert roles_dlg.get_roles()["CD20"] in ("exclude", "functional_state")

        roles_dlg.table_roles.clearSelection()
        roles_dlg.table_roles.selectRow(cd3_row)
        roles_dlg.btn_set_pheno.click()
        assert roles_dlg.get_roles()["CD3"] == "phenotyping"

        roles_dlg.btn_apply_close.click()
        qapp.processEvents()
        assert studio.channel_roles["Ki67"] == "technical"
        assert studio.channel_roles["CD20"] == "exclude"
        assert studio.channel_roles["CD3"] == "phenotyping"
        assert studio._role_combos["Ki67"].currentText() == "Technical"
        assert studio._role_combos["CD20"].currentText() == "Exclude"

        # Two-way Studio -> ChannelRolesDialog sync while open
        roles_dlg2 = studio._on_open_channel_roles_dialog()
        qapp.processEvents()
        studio._role_combos["CD20"].setCurrentText("Phenotyping")
        qapp.processEvents()
        assert roles_dlg2._roles["CD20"] == "phenotyping"
        assert roles_dlg2._row_combos["CD20"].currentText() == "Phenotyping"
        roles_dlg2.close()

        # PriorMarkerMatrixWidget cell colors: 1 -> #1565C0, 0 -> #8E2424, Ignore -> #2C313C
        pmw = PriorMarkerMatrixWidget()
        try:
            mixed_prior = pd.DataFrame(
                {
                    "CD3": [1.0, 0.0],
                    "CD4": [np.nan, 0.0],
                    "CD20": [0.0, 1.0],
                },
                index=pd.Index(["CD4+ T cells", "B cells"], name="CellTypes"),
            )
            pmw.set_prior(mixed_prior, all_markers=["CD3", "CD4", "CD20"])
            assert pmw.table_prior.item(0, 0).background().color().name().lower() == "#1565c0"
            assert pmw.table_prior.item(0, 2).background().color().name().lower() == "#8e2424"
            assert pmw.table_prior.item(0, 1).background().color().name().lower() == "#2c313c"
        finally:
            pmw.close()

        # PriorMarkerMatrixDialog filtering + multi-cell batch apply syncing back to Studio
        studio.prior_widget.set_prior(prior, all_markers=list(prior.columns))
        qapp.processEvents()
        pm_dlg = studio._on_open_prior_matrix_dialog()
        assert isinstance(pm_dlg, PriorMarkerMatrixDialog)
        qapp.processEvents()

        pm_dlg.edit_search_phenotype.setText("B cells")
        pm_dlg.edit_search_marker.setText("CD20")
        qapp.processEvents()
        b_idx = pm_dlg.matrix_widget._cell_types.index("B cells")
        cd20_cidx = pm_dlg.matrix_widget._markers.index("CD20")
        for r in range(pm_dlg.matrix_widget.table_prior.rowCount()):
            assert pm_dlg.matrix_widget.table_prior.isRowHidden(r) is (r != b_idx)
        for c in range(pm_dlg.matrix_widget.table_prior.columnCount()):
            assert pm_dlg.matrix_widget.table_prior.isColumnHidden(c) is (c != cd20_cidx)

        pm_dlg.edit_search_phenotype.setText("")
        pm_dlg.edit_search_marker.setText("")
        qapp.processEvents()

        tbl = pm_dlg.matrix_widget.table_prior
        tbl.clearSelection()
        tbl.setRangeSelected(QTableWidgetSelectionRange(0, 0, 1, 1), True)
        pm_dlg.btn_set_one.click()
        qapp.processEvents()
        assert (pm_dlg.get_prior_df().iloc[0:2, 0:2] == 1.0).all().all()
        assert (studio.prior_widget.get_prior().iloc[0:2, 0:2] == 1.0).all().all()

        tbl.clearSelection()
        tbl.setRangeSelected(QTableWidgetSelectionRange(2, 0, 3, 1), True)
        pm_dlg.btn_set_zero.click()
        qapp.processEvents()
        assert (pm_dlg.get_prior_df().iloc[2:4, 0:2] == 0.0).all().all()
        assert (studio.prior_widget.get_prior().iloc[2:4, 0:2] == 0.0).all().all()

        tbl.clearSelection()
        tbl.setRangeSelected(QTableWidgetSelectionRange(2, 0, 3, 1), True)
        pm_dlg.btn_set_ignore.click()
        qapp.processEvents()
        assert pm_dlg.get_prior_df().iloc[2:4, 0:2].isna().all().all()
        assert studio.prior_widget.get_prior().iloc[2:4, 0:2].isna().all().all()

        pm_dlg.btn_apply_close.click()
        qapp.processEvents()
        assert studio.prior_df is not None
        assert (studio.prior_df.iloc[0:2, 0:2] == 1.0).all().all()
    finally:
        studio.close()
        qapp.processEvents()


@pytest.mark.slow_regression
def test_round13_stage2_callbacks_cm_modes_and_patch_gallery(qapp, tmp_path):
    """Verify Stage 2 progress callbacks, 3 CM modes, OOF/Val titles, and Patch Gallery."""
    df_raw, prior = _make_r13_multicore_cohort(n_cores=5, n_per_core=44, seed=33)
    cfg = HITLEnsembleConfig(min_cells_per_type=25, n_cv_folds=5)
    s1 = run_stage1_seed_selection(df_raw, prior, config=cfg, build_adata=False)
    hc_df = s1.df_eb[s1.df_eb["is_high_confidence"]].copy()

    events: List[Tuple[str, str, float]] = []
    s2_oof = train_stage2_models(
        hc_df,
        prior=prior,
        df_full=s1.df_clean,
        markers=s1.phenotyping_markers,
        mode="fast_preset",
        run_outer_cv=True,
        config=cfg,
        progress_callback=lambda m, s, f: events.append((m, s, f)),
    )

    assert len(events) >= 8
    assert all(
        isinstance(m, str) and isinstance(s, str) and isinstance(f, float)
        for m, s, f in events
    )
    fracs = [f for _, _, f in events]
    assert fracs == sorted(fracs)
    assert fracs[-1] == pytest.approx(1.0)
    for mname in s2_oof.models:
        assert mname in s2_oof.val_predictions
        assert len(s2_oof.val_predictions[mname]["y_true"]) > 0
        assert mname in s2_oof.oof_predictions
        assert len(s2_oof.oof_predictions[mname]["y_true"]) > 0

    # Prepare synthetic disk TIFFs for Stage 2 Cell-Type Patch Gallery rendering
    img_dir = tmp_path / "fov_tiffs"
    img_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(5)
    for c_idx in range(1, 6):
        cname = f"Core_{c_idx}"
        img = rng.uniform(0.1, 1.0, size=(5, 96, 96)).astype(np.float32)
        mask = np.zeros((96, 96), dtype=np.int32)
        for g in range(6):
            r0 = 6 + (g // 3) * 28
            c0 = 6 + (g % 3) * 24
            mask[r0 : r0 + 14, c0 : c0 + 14] = g + 1
            img[g % 5, r0 : r0 + 14, c0 : c0 + 14] = 22.0
        tifffile.imwrite(str(img_dir / f"{cname}_image.tiff"), img, photometric="minisblack")
        tifffile.imwrite(str(img_dir / f"{cname}_whole_cell_mask.tiff"), mask)

    # Studio Stage 2 Confusion Matrix + Inspect on IRIS Canvas
    viewer = napari.Viewer(show=False)
    ctx = SimpleNamespace(viewer=viewer, state=None, control_widget=None, legend_widget=None)
    studio = HITLEnsembleStudioDialog(df=df_raw, ctx=ctx)
    studio._patch_provider.set_external_folder(str(img_dir))
    try:
        studio.prior_widget.set_prior(prior, all_markers=list(prior.columns))
        studio.spin_min_seeds.setValue(25)
        studio._on_run_stage1_clicked()
        qapp.processEvents()

        # First run Stage 2 WITHOUT outer CV -> Held-Out Validation Confusion Matrix
        studio.chk_outer_cv.setChecked(False)
        studio.combo_stage2_mode.setCurrentText("Fast Calibrated Preset")
        studio._on_run_stage2_clicked()
        qapp.processEvents()
        assert studio.progress_stage2.value() == 100
        for mname in ("xgboost", "catboost"):
            assert "Done" in studio.stage2_learner_pills[mname].text()
        for mname in ("lightgbm", "random_forest"):
            assert "Skipped" in studio.stage2_learner_pills[mname].text()

        studio.show_stage_tab(1)
        studio.combo_stage2_plot.setCurrentText("Validation / OOF Confusion Matrix")
        studio.combo_stage2_model.setCurrentText("xgboost")
        qapp.processEvents()
        val_title = studio.fig_stage2.axes[0].get_title()
        assert "Held-Out Validation Confusion Matrix" in val_title
        assert "Calibration Confusion Matrix" not in val_title

        # Now apply OOF Stage2Result -> 5-Fold Out-of-Fold Confusion Matrix + all 3 CM modes
        studio._on_stage2_done(s2_oof)
        qapp.processEvents()
        oof_title = studio.fig_stage2.axes[0].get_title()
        assert "5-Fold Out-of-Fold Confusion Matrix" in oof_title
        assert "Calibration Confusion Matrix" not in oof_title

        studio.combo_cm_display.setCurrentText("Counts + (Percentage)")
        qapp.processEvents()
        texts_both = [t.get_text() for t in studio.fig_stage2.axes[0].texts]
        assert texts_both and all("\n(" in tx and "%)" in tx for tx in texts_both)

        studio.combo_cm_display.setCurrentText("Normalized Percentage Only")
        qapp.processEvents()
        texts_pct = [t.get_text() for t in studio.fig_stage2.axes[0].texts]
        assert texts_pct and all(tx.endswith("%") and "\n" not in tx for tx in texts_pct)

        studio.combo_cm_display.setCurrentText("Raw Counts Only")
        qapp.processEvents()
        texts_raw = [t.get_text() for t in studio.fig_stage2.axes[0].texts]
        assert texts_raw and all("%" not in tx and tx.isdigit() for tx in texts_raw)

        # Stage 2 Inspect on IRIS Canvas across Top Expressing, Highest Confidence,
        # and Validation Disagreements
        studio._on_run_stage3_clicked()
        qapp.processEvents()
        assert studio.df_working is not None

        # Inject a deterministic disagreement in df_working so Validation Disagreements is non-empty
        mask_b = studio.df_working["ensemble_label"].astype(str) == "B cells"
        first_b_idx = studio.df_working.index[mask_b][0]
        studio.df_working.at[first_b_idx, "hc_label"] = "CD4+ T cells"

        studio.combo_stage2_gallery_type.setCurrentText("B cells")
        studio.combo_stage2_gallery_source.setCurrentText("Stage 3 Ensemble")
        qapp.processEvents()

        for smode in ("Top Expressing", "Highest Confidence", "Validation Disagreements"):
            studio.combo_stage2_gallery_sampling.setCurrentText(smode)
            sampled = studio._build_stage2_gallery_cells()
            assert len(sampled) >= 1, f"Empty Stage 2 cells for {smode}"
            assert (sampled["ensemble_label"].astype(str) == "B cells").all()

        studio.combo_stage2_gallery_sampling.setCurrentText("Top Expressing")
        studio.combo_stage2_canvas_mode.setCurrentText("Selected Type Grid")
        studio.btn_stage2_show_canvas.click()
        qapp.processEvents()
        assert studio.canvas_grid_ctrl.is_active is True
        assert studio.btn_stage2_exit_canvas.isEnabled() is True
        assert len(studio.canvas_grid_ctrl.tiles) >= 1
        assert studio.canvas_grid_ctrl.active_mode == "Selected Cluster"

        studio.btn_stage2_exit_canvas.click()
        qapp.processEvents()
        assert studio.canvas_grid_ctrl.is_active is False
        assert studio.btn_stage2_exit_canvas.isEnabled() is False
        assert not any(lyr.name.startswith("Patch Grid - ") for lyr in viewer.layers)

        studio.combo_stage2_canvas_mode.setCurrentText("Marker Split")
        studio.btn_stage2_show_canvas.click()
        qapp.processEvents()
        assert studio.canvas_grid_ctrl.is_active is True
        assert studio.canvas_grid_ctrl.active_mode == "Marker Split"
        assert studio.canvas_grid_ctrl.tiles[0]["label"] == "Composite"

        studio.btn_stage2_exit_canvas.click()
        qapp.processEvents()
        assert studio.canvas_grid_ctrl.is_active is False
    finally:
        studio.close()
        viewer.close()
        qapp.processEvents()


# 5. Disk-Backed SpatialPatchGalleryWidget, Custom Styling & IRIS Grid


@pytest.mark.slow_regression
def test_round13_disk_backed_gallery_styling_napari_grid_and_canvas_guard(qapp, tmp_path):
    """Verify disk-backed TIFF slicing, channel/contour styling, IRIS Grid, and canvas guard."""
    rng = np.random.default_rng(77)
    markers = ["DAPI", "CD3", "CD20", "CK"]

    # Sample_Disk_1 and Sample_Disk_2 exist ONLY on disk (not loaded into ctx.state!)
    for s_idx, sname in enumerate(("Sample_Disk_1", "Sample_Disk_2")):
        img = np.zeros((4, 96, 96), dtype=np.float32)
        mask = np.zeros((96, 96), dtype=np.int32)
        # Target cell at (48, 48) with ID=1 and neighboring cell at (34, 48) with ID=2
        mask[42:54, 42:54] = 1
        mask[42:54, 28:38] = 2
        img[0, 42:54, 42:54] = 30.0
        img[1 + s_idx, 42:54, 42:54] = 25.0
        img[3, 42:54, 28:38] = 20.0
        img += rng.uniform(0.0, 0.2, size=img.shape).astype(np.float32)
        tifffile.imwrite(str(tmp_path / f"{sname}_image.tiff"), img, photometric="minisblack")
        tifffile.imwrite(str(tmp_path / f"{sname}_whole_cell_mask.tiff"), mask)

    # Host panel state knows only Sample_Loaded_A (NOT Sample_Disk_1/2)
    df_panel = pd.DataFrame(
        {
            "ObjectNumber": [1],
            "Image": ["Sample_Loaded_A"],
            "Pos_X": [20.0],
            "Pos_Y": [20.0],
            "DAPI_mean": [20.0],
            "CD3_mean": [15.0],
            "CD20_mean": [1.0],
            "CK_mean": [1.0],
        }
    )
    loaded_img = np.ones((4, 64, 64), dtype=np.float32)
    loaded_mask = np.ones((64, 64), dtype=np.int32)
    ctx = _make_r13_panel_ctx(
        df_panel, markers, img=loaded_img, mask=loaded_mask, sample_name="Sample_Loaded_A"
    )
    panel = PhenotyperPanelWidget(ctx=ctx)
    panel.set_data(df=df_panel, markers=markers)

    provider = DiskBackedFOVPatchProvider(host_panel=panel, external_folder=str(tmp_path))
    assert provider.indexed_samples() == ["sample_disk_1", "sample_disk_2"]
    provider.set_default_channel_names(markers)

    gallery = SpatialPatchGalleryWidget(provider=provider, host_panel=panel, ctx=ctx)
    cells_df = pd.DataFrame(
        [
            {
                "cell_id": 10,
                "_orig_object_number": 1,
                "file": "Sample_Disk_1",
                "voron_x": 48.0,
                "voron_y": 48.0,
                "ensemble_confidence": 0.62,
                "candidate_label": "T cells",
                "triage_reason": "ambiguous_boundary_tie",
            },
            {
                "cell_id": 20,
                "_orig_object_number": 1,
                "file": "Sample_Disk_2",
                "voron_x": 48.0,
                "voron_y": 48.0,
                "ensemble_confidence": 0.58,
                "candidate_label": "B cells",
                "triage_reason": "model_disagreement",
            },
        ]
    )

    try:
        gallery.set_gallery_cells(cells_df, markers=markers, title="Disk Multi-Sample Test")
        qapp.processEvents()

        assert gallery.btn_jump_canvas.text() == "Jump to Cell on IRIS Canvas"
        assert "Napari Canvas" not in gallery.btn_jump_canvas.text()
        assert len(gallery._tile_cards) == 2
        for card in gallery._tile_cards:
            pix = card.lbl_image.pixmap()
            assert pix is not None and not pix.isNull()
            assert "FOV unavailable" not in card.lbl_image.text()

        # Custom channel color override
        row0 = cells_df.iloc[0].to_dict()
        rgb_before = gallery._render_tile_rgb(row0)
        gallery.set_channel_color("CD3", "#FF00AA")
        qapp.processEvents()
        assert gallery._channel_hex["CD3"] == "#ff00aa"
        assert "#ff00aa" in gallery._channel_swatches["CD3"].styleSheet().lower()
        rgb_after_color = gallery._render_tile_rgb(row0)
        assert rgb_before is not None and rgb_after_color is not None
        assert not np.allclose(rgb_before, rgb_after_color)

        # Contour thickness (0.0, 2.0, 3.5) & custom contour colors
        gallery.set_contour_style(0.0)
        rgb_w0 = gallery._render_tile_rgb(row0)
        gallery.set_contour_style(2.0, target_hex="#00FF00", neighbor_hex="#FFFF00")
        rgb_w2 = gallery._render_tile_rgb(row0)
        gallery.set_contour_style(3.5, target_hex="#00FF00", neighbor_hex="#FFFF00")
        rgb_w35 = gallery._render_tile_rgb(row0)

        assert rgb_w0 is not None and rgb_w2 is not None and rgb_w35 is not None
        assert gallery.spin_mask_width.value() == pytest.approx(3.5)
        green_rgb = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        n_green_w0 = int(np.all(np.isclose(rgb_w0, green_rgb, atol=0.05), axis=-1).sum())
        n_green_w2 = int(np.all(np.isclose(rgb_w2, green_rgb, atol=0.05), axis=-1).sum())
        n_green_w35 = int(np.all(np.isclose(rgb_w35, green_rgb, atol=0.05), axis=-1).sum())
        assert n_green_w0 == 0
        assert n_green_w2 > 0
        assert n_green_w35 > n_green_w2

        # IRIS Grid mosaic pop-out leaves real napari.Viewer untouched (always closed in finally)
        viewer = napari.Viewer(show=False)
        dlg = None
        try:
            dlg = gallery.open_in_iris_grid()
            qapp.processEvents()
            assert isinstance(dlg, IRISGridDialog)
            assert bool(dlg.windowFlags() & Qt.Window)
            assert dlg.rendered_patch_count() == 2
            assert viewer.grid.enabled is False
            assert not any(lyr.name.startswith("HITL Gallery | ") for lyr in viewer.layers)
        finally:
            if dlg is not None:
                dlg.close()
            viewer.close()
            qapp.processEvents()

        # Safe canvas jump guard on unloaded / mismatched sample
        orig_center = ctx.viewer.camera.center
        orig_zoom = ctx.viewer.camera.zoom
        assert panel.jump_to_cell_on_canvas("unloaded_sample_xyz", 20.0, 20.0) is False
        assert ctx.viewer.camera.center == orig_center
        assert ctx.viewer.camera.zoom == orig_zoom
        assert "HITL Selected Cell" not in ctx.viewer.layers

        # Empty canvas state also returns False safely
        ctx.state.raw_image = None
        assert panel.jump_to_cell_on_canvas("unloaded_sample_xyz", 20.0, 20.0) is False
    finally:
        gallery.close()
        panel.close()
        qapp.processEvents()


@pytest.mark.slow_regression
def test_round13_stage4_microcluster_studio_batch_adjudication_and_quant_dialog(qapp):
    """Verify 1-click Accept Candidate adjudicates micro-cluster and opens QuantitativeProfileDialog."""
    df_cohort, cohort_prior = _make_r13_multicore_cohort(n_cores=3, n_per_core=36, seed=44)
    studio = HITLEnsembleStudioDialog(df=df_cohort)
    try:
        studio.prior_widget.set_prior(cohort_prior, all_markers=list(cohort_prior.columns))
        studio.spin_min_seeds.setValue(15)
        studio._on_run_stage1_clicked()
        qapp.processEvents()

        studio.chk_outer_cv.setChecked(False)
        studio.combo_stage2_mode.setCurrentText("Fast Calibrated Preset")
        studio._on_run_stage2_clicked()
        qapp.processEvents()

        # Raise thresholds so plenty of LOW cells enter Stage 4 micro-clusters
        studio.spin_agree_thresh.setValue(0.85)
        studio.spin_top2_margin.setValue(0.95)
        studio.chk_unanimous_relief.setChecked(False)
        studio._on_run_stage3_clicked()
        qapp.processEvents()

        studio.show_stage_tab(3)
        studio.combo_queue_mode.setCurrentText("Micro-Cluster Batches")
        studio.combo_review_status.setCurrentText("Pending LOW")
        qapp.processEvents()

        assert studio.table_review_queue.rowCount() >= 1
        assert len(studio._displayed_clusters) >= 1
        # Pick the largest cluster to guarantee multi-cell batch adjudication
        largest_row = max(
            range(len(studio._displayed_clusters)),
            key=lambda r: studio._displayed_clusters[r].n_cells,
        )
        target_mc = studio._displayed_clusters[largest_row]
        assert target_mc.n_cells >= 2
        member_ids = list(target_mc.member_cell_ids)

        studio.table_review_queue.selectRow(largest_row)
        studio._inspect_queue_row(largest_row)
        qapp.processEvents()

        # Pop-out QuantitativeProfileDialog renders cleanly
        q_dlg = studio._on_open_quant_profile_dialog()
        assert isinstance(q_dlg, QuantitativeProfileDialog)
        qapp.processEvents()
        assert len(q_dlg.fig.axes) == 2

        # 1 click on Accept Candidate adjudicates ALL member cells of target_mc
        studio.btn_accept_candidate.click()
        qapp.processEvents()

        rows_adj = studio.df_working[studio.df_working["cell_id"].isin(member_ids)]
        assert len(rows_adj) == len(member_ids)
        assert (rows_adj["review_status"].astype(str) == "reviewed").all()
        assert (rows_adj["confidence_level"].astype(str) == "HUMAN_VERIFIED").all()
        assert (rows_adj["human_label"].astype(str) == target_mc.candidate_label).all()
        assert (rows_adj["final_phenotype"].astype(str) == target_mc.candidate_label).all()
        q_dlg.close()
    finally:
        studio.close()
        qapp.processEvents()


def _qpixmap_to_rgb_array(pixmap: Any) -> np.ndarray:
    """Convert a QPixmap into an ``(H, W, 3)`` uint8 numpy array."""
    qimg = pixmap.toImage().convertToFormat(QImage.Format_RGB888)
    w, h = int(qimg.width()), int(qimg.height())
    ptr = qimg.bits()
    ptr.setsize(qimg.sizeInBytes())
    raw = np.frombuffer(ptr, dtype=np.uint8).reshape((h, qimg.bytesPerLine()))
    return raw[:, : w * 3].reshape((h, w, 3)).copy()


def _make_r14_panel_ctx(
    df: pd.DataFrame,
    markers: List[str],
    *,
    viewer: Optional[Any] = None,
    file_map: Optional[Dict[str, str]] = None,
) -> AppContext:
    state = ViewerAppState()
    state.features_df = df
    state.master_df = df.copy()
    state.current_mapped_df = df.copy()
    if "Image" in df.columns:
        state.resolved_dfs = {
            str(s): df[df["Image"] == s].copy() for s in df["Image"].unique()
        }
    state.markers = list(markers)
    if file_map is not None:
        state.file_map = dict(file_map)

    combo_ref = QComboBox()
    ref_cols = [c for c in ("GROUP", "Ref_CellType") if c in df.columns]
    if ref_cols:
        combo_ref.addItems(ref_cols)
    cw = SimpleNamespace(combo_ref=combo_ref)
    if viewer is None:
        viewer = SimpleNamespace(layers=[], camera=SimpleNamespace(center=(32.0, 32.0), zoom=1.0))
    return AppContext(viewer=viewer, state=state, control_widget=cw)


def _make_r14_multicore_cohort(
    n_cores: int = 4,
    n_per_core: int = 36,
    *,
    seed: int = 202,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    prior = pd.DataFrame(
        {
            "CD3": [1.0, 1.0, 0.0, 0.0],
            "CD4": [1.0, 0.0, 0.0, 0.0],
            "CD8": [0.0, 1.0, 0.0, 0.0],
            "CD20": [0.0, 0.0, 1.0, 0.0],
            "CK": [0.0, 0.0, 0.0, 1.0],
        },
        index=pd.Index(
            ["CD4+ T cells", "CD8+ T cells", "B cells", "Epithelial cells"],
            name="CellTypes",
        ),
    )
    cts = list(prior.index)
    rows: List[Dict[str, Any]] = []
    for c_idx in range(n_cores):
        cname = f"Core_{c_idx + 1}"
        for obj_num in range(1, n_per_core + 1):
            ct = cts[(obj_num - 1) % len(cts)]
            sig = prior.loc[ct]
            grid_i = (obj_num - 1) % 6
            px = float(20 + (grid_i % 3) * 24)
            py = float(20 + (grid_i // 3) * 28)
            rows.append(
                {
                    "ObjectNumber": obj_num,
                    "Image": cname,
                    "Pos_X": px,
                    "Pos_Y": py,
                    "area": float(rng.uniform(75.0, 130.0)),
                    "perimeter": float(rng.uniform(32.0, 42.0)),
                    "major_axis_length": float(rng.uniform(11.0, 15.0)),
                    "minor_axis_length": float(rng.uniform(8.0, 10.5)),
                    "eccentricity": float(rng.uniform(0.3, 0.7)),
                    "DAPI_mean": float(rng.normal(28.0, 2.5)),
                    "Ki67_mean": float(rng.normal(5.0, 1.5)),
                    "CD3_mean": max(
                        0.05, float(rng.normal(24.0 if sig["CD3"] == 1 else 0.4, 2.0))
                    ),
                    "CD4_mean": max(
                        0.05, float(rng.normal(22.0 if sig["CD4"] == 1 else 0.4, 2.0))
                    ),
                    "CD8_mean": max(
                        0.05, float(rng.normal(22.0 if sig["CD8"] == 1 else 0.4, 2.0))
                    ),
                    "CD20_mean": max(
                        0.05, float(rng.normal(25.0 if sig["CD20"] == 1 else 0.4, 2.0))
                    ),
                    "CK_mean": max(
                        0.05, float(rng.normal(26.0 if sig["CK"] == 1 else 0.4, 2.0))
                    ),
                    "GROUP": ct,
                }
            )
    return pd.DataFrame(rows), prior


def _collect_napari_grid_hits(root_widget: Any) -> List[str]:
    hits: List[str] = []
    for cls in (QPushButton, QAction, QLabel, QCheckBox):
        for w in root_widget.findChildren(cls):
            for txt in (w.text(), w.toolTip()):
                if txt and "napari grid" in txt.lower():
                    hits.append(f"{cls.__name__}: {txt!r}")
    for tw in root_widget.findChildren(QTabWidget):
        for i in range(tw.count()):
            ttxt = tw.tabText(i)
            if "napari grid" in ttxt.lower():
                hits.append(f"QTabWidget[{i}]: {ttxt!r}")
    return hits


@pytest.mark.slow_regression
def test_round14_iris_masks_discovery_and_unmasked_fallback(qapp, tmp_path):
    """Verify iris_masks pipeline mask discovery, QC mask ignoring, and unmasked fallback."""
    markers = ["DAPI", "CD3", "CD20", "CK"]

    img_alpha = np.zeros((4, 96, 96), dtype=np.float32)
    img_alpha[0, 42:54, 42:54] = 25.0
    img_alpha_path = tmp_path / "SampleAlpha_image.tiff"
    tifffile.imwrite(str(img_alpha_path), img_alpha, photometric="minisblack")

    img_beta = np.zeros((4, 96, 96), dtype=np.float32)
    img_beta[2, 42:54, 42:54] = 25.0
    img_beta_path = tmp_path / "SampleBeta_image.tiff"
    tifffile.imwrite(str(img_beta_path), img_beta, photometric="minisblack")

    # Zero-signal unmasked images so reticle pixels are unambiguously testable
    img_unmasked = np.zeros((4, 96, 96), dtype=np.float32)
    img_unmasked_path = tmp_path / "SampleUnmasked_image.tiff"
    tifffile.imwrite(str(img_unmasked_path), img_unmasked, photometric="minisblack")

    img_bare_path = tmp_path / "SampleBare_image.tiff"
    tifffile.imwrite(str(img_bare_path), img_unmasked, photometric="minisblack")

    masks_root = tmp_path / "iris_masks"
    alpha_dir = masks_root / "SampleAlpha"
    beta_dir = masks_root / "SampleBeta"
    unmasked_dir = masks_root / "SampleUnmasked"
    alpha_dir.mkdir(parents=True)
    beta_dir.mkdir(parents=True)
    unmasked_dir.mkdir(parents=True)

    mask_alpha = np.zeros((96, 96), dtype=np.int32)
    mask_alpha[42:54, 42:54] = 3
    tifffile.imwrite(str(alpha_dir / "StarDist_mask.tiff"), mask_alpha)

    mask_beta = np.zeros((96, 96), dtype=np.int32)
    mask_beta[42:54, 42:54] = 5
    tifffile.imwrite(str(beta_dir / "InstanSeg_mask.tiff"), mask_beta)

    # QC masks must be ignored as cell segmentation masks everywhere
    qc_mask = np.ones((96, 96), dtype=np.int32) * 99
    for qc_parent in (tmp_path, alpha_dir, beta_dir, unmasked_dir):
        tifffile.imwrite(str(qc_parent / "exclusion_mask.tiff"), qc_mask)
        tifffile.imwrite(str(qc_parent / "annotated_regions_mask.tiff"), qc_mask)

    # 1. Verify PhenotyperPanelWidget._find_companion_mask_path
    resolved_a = PhenotyperPanelWidget._find_companion_mask_path("SampleAlpha", img_alpha_path)
    resolved_b = PhenotyperPanelWidget._find_companion_mask_path("SampleBeta", img_beta_path)
    resolved_u = PhenotyperPanelWidget._find_companion_mask_path(
        "SampleUnmasked", img_unmasked_path
    )
    resolved_bare = PhenotyperPanelWidget._find_companion_mask_path("SampleBare", img_bare_path)

    assert resolved_a is not None and resolved_a.name == "StarDist_mask.tiff"
    assert resolved_b is not None and resolved_b.name == "InstanSeg_mask.tiff"
    assert resolved_u is None
    assert resolved_bare is None

    # 2. Verify DiskBackedFOVPatchProvider discovery
    provider = DiskBackedFOVPatchProvider(external_folder=str(tmp_path))
    provider.set_default_channel_names(markers)
    assert provider.indexed_samples() == [
        "samplealpha",
        "samplebare",
        "samplebeta",
        "sampleunmasked",
    ]
    assert provider._mask_index["samplealpha"][1].name == "StarDist_mask.tiff"
    assert provider._mask_index["samplebeta"][1].name == "InstanSeg_mask.tiff"
    assert "sampleunmasked" not in provider._mask_index
    assert "samplebare" not in provider._mask_index

    fov_a = provider.resolve_fov("SampleAlpha")
    fov_b = provider.resolve_fov("SampleBeta")
    fov_u = provider.resolve_fov("SampleUnmasked")
    assert fov_a is not None and fov_a[1] is not None and 3 in fov_a[1]
    assert fov_b is not None and fov_b[1] is not None and 5 in fov_b[1]
    assert fov_u is not None and fov_u[1] is None

    # 3. Verify resolve_fov_for_cell_crop (require_mask=False) vs require_mask=True
    df_panel = pd.DataFrame(
        {
            "ObjectNumber": [1, 1, 1],
            "Image": ["SampleAlpha", "SampleUnmasked", "SampleBare"],
            "Pos_X": [48.0, 48.0, 48.0],
            "Pos_Y": [48.0, 48.0, 48.0],
            "DAPI_mean": [10.0, 0.0, 0.0],
            "CD3_mean": [1.0, 0.0, 0.0],
            "CD20_mean": [1.0, 0.0, 0.0],
            "CK_mean": [1.0, 0.0, 0.0],
        }
    )
    ctx = _make_r14_panel_ctx(
        df_panel,
        markers,
        file_map={
            "SampleAlpha": str(img_alpha_path),
            "SampleUnmasked": str(img_unmasked_path),
            "SampleBare": str(img_bare_path),
        },
    )
    panel = PhenotyperPanelWidget(ctx=ctx)
    gallery = SpatialPatchGalleryWidget(provider=provider, host_panel=panel, ctx=ctx)
    try:
        panel.set_data(df=df_panel, markers=markers)

        crop_u = panel.resolve_fov_for_cell_crop("SampleUnmasked")
        assert crop_u is not None
        assert crop_u[0].shape == (4, 96, 96)
        assert crop_u[1] is None
        assert len(crop_u[2]) == 4

        crop_bare = panel.resolve_fov_for_cell_crop("SampleBare")
        assert crop_bare is not None
        assert crop_bare[0].shape == (4, 96, 96)
        assert crop_bare[1] is None

        assert (
            panel._load_fov_for_sample(
                "SampleUnmasked", ctx.state, load_from_disk=True, require_mask=True
            )
            is None
        )
        assert (
            panel._load_fov_for_sample(
                "SampleBare", ctx.state, load_from_disk=True, require_mask=True
            )
            is None
        )
        loaded_a_req = panel._load_fov_for_sample(
            "SampleAlpha", ctx.state, load_from_disk=True, require_mask=True
        )
        assert loaded_a_req is not None and loaded_a_req[2] is not None and 3 in loaded_a_req[2]

        # 4. Verify unmasked target reticle visibility follows Mask Width
        unmasked_df = pd.DataFrame(
            [
                {
                    "cell_id": 1,
                    "file": "SampleUnmasked",
                    "voron_x": 48.0,
                    "voron_y": 48.0,
                    "ensemble_confidence": 0.55,
                    "candidate_label": "T cells",
                }
            ]
        )
        gallery.set_gallery_cells(unmasked_df, markers=markers, title="Unmasked Reticle Test")
        row_u = unmasked_df.iloc[0].to_dict()

        gallery.set_contour_style(2.5, target_hex="#FF0055", neighbor_hex="#00FF88")
        qapp.processEvents()
        rgb_on = gallery._render_tile_rgb(row_u)
        assert rgb_on is not None
        target_rgb = np.array([1.0, 0.0, 85.0 / 255.0], dtype=np.float32)
        n_ret_rgb_on = int(np.all(np.isclose(rgb_on, target_rgb, atol=0.05), axis=-1).sum())
        assert n_ret_rgb_on > 0

        pix_on = gallery._render_tile_pixmap(row_u, 160)
        assert pix_on is not None
        arr_on = _qpixmap_to_rgb_array(pix_on)
        n_ret_pix_on = int(
            ((arr_on[..., 0] > 180) & (arr_on[..., 1] < 40) & (arr_on[..., 2] > 45)).sum()
        )
        assert n_ret_pix_on > 0

        gallery.set_contour_style(0.0, target_hex="#FF0055", neighbor_hex="#00FF88")
        qapp.processEvents()
        rgb_off = gallery._render_tile_rgb(row_u)
        assert rgb_off is not None
        assert float(np.max(rgb_off)) == pytest.approx(0.0, abs=1e-5)

        pix_off = gallery._render_tile_pixmap(row_u, 160)
        assert pix_off is not None
        arr_off = _qpixmap_to_rgb_array(pix_off)
        assert int(arr_off.max()) == 0
    finally:
        gallery.close()
        panel.close()
        qapp.processEvents()


# 2. _orig_object_number == -1 Sentinel, Concave Snap & Anti-Aliased Colors


@pytest.mark.slow_regression
def test_round14_sentinel_fix_concave_snap_and_contour_colors(qapp, tmp_path):
    """Verify -1 sentinel skipping, concave centroid snap, and target/neighbor contours."""
    markers = ["DAPI", "CD3", "CD20", "CK"]
    img = np.zeros((4, 96, 96), dtype=np.float32)
    mask = np.zeros((96, 96), dtype=np.int32)

    # Crescent target cell (ID=7) around (48, 48): center (48, 48) == 0, nearest pixel <= 3 px
    yy, xx = np.ogrid[:96, :96]
    dist = np.sqrt((yy - 48.0) ** 2 + (xx - 48.0) ** 2)
    crescent = (dist >= 2.5) & (dist <= 7.0) & ~((xx > 50) & (yy >= 46) & (yy <= 50))
    mask[crescent] = 7
    # Touching / adjacent neighbor cell (ID=12) on the left rim (x=34..40, touching x=41)
    mask[43:54, 34:41] = 12
    assert int(mask[48, 48]) == 0
    assert np.min(dist[mask == 7]) <= 3.0

    # Faint fluorescence in interior only so contour colors remain clean against dark margin
    img[0, 47:50, 42:45] = 12.0

    tifffile.imwrite(str(tmp_path / "Crescent_image.tiff"), img, photometric="minisblack")
    m_dir = tmp_path / "iris_masks" / "Crescent"
    m_dir.mkdir(parents=True)
    tifffile.imwrite(str(m_dir / "StarDist_mask.tiff"), mask)

    row = {
        "_orig_object_number": -1,
        "cell_id": 99999,
        "file": "Crescent",
        "voron_x": 48.0,
        "voron_y": 48.0,
        "ensemble_confidence": 0.64,
        "candidate_label": "T cells",
        "triage_reason": "model_disagreement",
    }

    # Sentinel -1 is skipped by extract_positive_cell_id
    assert extract_positive_cell_id(row) == 99999
    assert extract_positive_cell_id({"_orig_object_number": -1, "ObjectNumber": -1}) is None

    # Cohort-reindexed 99999 is not in mask -> snaps onto concave crescent ID=7 (NOT -1)
    sub_mask, target_id, _crop_box = resolve_patch_mask_and_target_id(
        mask,
        pos_x=48.0,
        pos_y=48.0,
        radius=40,
        h=96,
        w=96,
        target_cell_id=99999,
        max_snap_px=6.0,
    )
    assert sub_mask is not None
    assert target_id == 7

    provider = DiskBackedFOVPatchProvider(external_folder=str(tmp_path))
    provider.set_default_channel_names(markers)
    gallery = SpatialPatchGalleryWidget(provider=provider)
    try:
        gallery.set_gallery_cells(pd.DataFrame([row]), markers=markers, title="Crescent Snap")
        gallery.set_contour_style(2.5, target_hex="#FF0055", neighbor_hex="#00FF88")
        qapp.processEvents()

        assert gallery.spin_mask_width.value() == pytest.approx(2.5)
        assert "#ff0055" in gallery.btn_target_color.styleSheet().lower()
        assert "#00ff88" in gallery.btn_neighbor_color.styleSheet().lower()

        # _render_tile_rgb pixel verification
        rgb = gallery._render_tile_rgb(row)
        assert rgb is not None
        tgt_mask_rgb = (rgb[..., 0] > 0.85) & (rgb[..., 1] < 0.15) & (rgb[..., 2] > 0.20) & (
            rgb[..., 2] < 0.48
        )
        nb_mask_rgb = (rgb[..., 0] < 0.15) & (rgb[..., 1] > 0.70) & (rgb[..., 2] > 0.35)
        assert int(tgt_mask_rgb.sum()) > 0
        assert int(nb_mask_rgb.sum()) > 0

        # _render_tile_pixmap QImage pixel verification
        pix = gallery._render_tile_pixmap(row, 180)
        assert pix is not None
        arr = _qpixmap_to_rgb_array(pix)
        tgt_mask_pix = (arr[..., 0] > 180) & (arr[..., 1] < 45) & (arr[..., 2] > 45) & (
            arr[..., 2] < 130
        )
        nb_mask_pix = (arr[..., 0] < 45) & (arr[..., 1] > 170) & (arr[..., 2] > 80)
        assert int(tgt_mask_pix.sum()) > 0
        assert int(nb_mask_pix.sum()) > 0

        # Contour width 0.0 disables contours cleanly in both renderers
        gallery.set_contour_style(0.0, target_hex="#FF0055", neighbor_hex="#00FF88")
        qapp.processEvents()
        assert gallery.spin_mask_width.value() == pytest.approx(0.0)

        rgb_zero = gallery._render_tile_rgb(row)
        assert rgb_zero is not None
        assert not bool(
            ((rgb_zero[..., 0] > 0.85) & (rgb_zero[..., 1] < 0.15) & (rgb_zero[..., 2] > 0.20)).any()
        )
        assert not bool(
            ((rgb_zero[..., 0] < 0.15) & (rgb_zero[..., 1] > 0.70) & (rgb_zero[..., 2] > 0.35)).any()
        )

        pix_zero = gallery._render_tile_pixmap(row, 180)
        assert pix_zero is not None
        arr_zero = _qpixmap_to_rgb_array(pix_zero)
        assert int(((arr_zero[..., 0] > 180) & (arr_zero[..., 2] > 45)).sum()) == 0
        assert int(((arr_zero[..., 1] > 170) & (arr_zero[..., 2] > 80)).sum()) == 0
    finally:
        gallery.close()
        qapp.processEvents()


# 3. IRISGridDialog Mosaic Viewer & "IRIS Grid" Terminology


@pytest.mark.slow_regression
def test_round14_iris_grid_dialog_mosaic_zoom_sync_and_terminology(qapp, tmp_path):
    """Verify IRISGridDialog tiles, vector contours, grid/zoom controls, sync, and viewer purity."""
    markers = ["DAPI", "CD3", "CD20", "CK"]
    img = np.zeros((4, 96, 96), dtype=np.float32)
    mask = np.zeros((96, 96), dtype=np.int32)
    mask[42:54, 42:54] = 1
    mask[42:54, 28:38] = 2
    img[0, 42:54, 42:54] = 24.0
    img[1, 42:54, 42:54] = 18.0
    img[2, 42:54, 28:38] = 20.0

    tifffile.imwrite(str(tmp_path / "GridSample_image.tiff"), img, photometric="minisblack")
    m_dir = tmp_path / "iris_masks" / "GridSample"
    m_dir.mkdir(parents=True)
    tifffile.imwrite(str(m_dir / "StarDist_mask.tiff"), mask)

    cells = [
        {
            "cell_id": i + 1,
            "_orig_object_number": 1,
            "file": "GridSample",
            "voron_x": 48.0,
            "voron_y": 48.0,
            "ensemble_confidence": 0.60,
            "candidate_label": "T cells",
            "triage_reason": "model_disagreement",
        }
        for i in range(65)
    ]
    df_cells = pd.DataFrame(cells)

    viewer = napari.Viewer(show=False)
    ctx = _make_r14_panel_ctx(df_cells, markers, viewer=viewer)
    provider = DiskBackedFOVPatchProvider(external_folder=str(tmp_path))
    provider.set_default_channel_names(markers)
    gallery = SpatialPatchGalleryWidget(provider=provider, ctx=ctx)
    dlg: Optional[IRISGridDialog] = None
    try:
        gallery.set_gallery_cells(df_cells, markers=markers, title="IRIS Grid Test")
        qapp.processEvents()

        assert "IRIS Grid" in gallery.btn_iris_grid.text()
        assert _collect_napari_grid_hits(gallery) == []

        dlg = gallery.open_in_iris_grid()
        assert isinstance(dlg, IRISGridDialog)
        assert bool(dlg.windowFlags() & Qt.Window)
        dlg.show()
        qapp.processEvents()
        assert _collect_napari_grid_hits(dlg) == []

        # Mosaic tiles + vector contours in QGraphicsScene
        pixmap_items = [it for it in dlg.scene.items() if isinstance(it, QGraphicsPixmapItem)]
        path_items = [it for it in dlg.scene.items() if isinstance(it, QGraphicsPathItem)]
        assert len(pixmap_items) == 9
        assert len(path_items) >= 9

        # Grid dimension switching across 4x4, 6x6, 8x8
        dlg.combo_grid.setCurrentText("4x4")
        qapp.processEvents()
        assert dlg.grid_dimensions() == (4, 4)
        assert dlg.rendered_patch_count() == 16
        assert (gallery._grid_rows, gallery._grid_cols) == (4, 4)

        dlg.combo_grid.setCurrentText("6x6")
        qapp.processEvents()
        assert dlg.grid_dimensions() == (6, 6)
        assert dlg.rendered_patch_count() == 36

        dlg.combo_grid.setCurrentText("8x8")
        qapp.processEvents()
        assert dlg.grid_dimensions() == (8, 8)
        assert dlg.rendered_patch_count() == 64

        # Zoom controls (1:1, Zoom +, Zoom -, Fit Grid)
        dlg.btn_zoom_reset.click()
        qapp.processEvents()
        assert dlg.view.current_zoom() == pytest.approx(1.0, abs=1e-3)

        dlg.btn_zoom_in.click()
        qapp.processEvents()
        z_in = dlg.view.current_zoom()
        assert z_in > 1.1

        dlg.btn_zoom_out.click()
        qapp.processEvents()
        z_out = dlg.view.current_zoom()
        assert z_out < z_in

        dlg.btn_fit_grid.click()
        qapp.processEvents()
        assert dlg.view.current_zoom() > 0.0

        # Two-way sync: Target Color, Neighbor Color, Mask Width, channel color/toggle
        gallery.set_contour_style(3.0, target_hex="#FF2244", neighbor_hex="#11EE99")
        qapp.processEvents()
        assert dlg.spin_mask_width.value() == pytest.approx(3.0)
        assert "#ff2244" in dlg.btn_target_color.styleSheet().lower()
        assert "#11ee99" in dlg.btn_neighbor_color.styleSheet().lower()
        pen_hexes = {
            it.pen().color().name().lower()
            for it in dlg.scene.items()
            if isinstance(it, QGraphicsPathItem)
        }
        assert "#ff2244" in pen_hexes
        assert "#11ee99" in pen_hexes

        dlg.spin_mask_width.setValue(1.5)
        qapp.processEvents()
        assert gallery.spin_mask_width.value() == pytest.approx(1.5)

        gallery.set_channel_color("CD3", "#CC00FF")
        qapp.processEvents()
        assert "#cc00ff" in dlg._channel_swatches["CD3"].styleSheet().lower()

        prev_cd20 = bool(dlg._channel_pills["CD20"].isChecked())
        dlg._channel_pills["CD20"].click()
        qapp.processEvents()
        assert bool(gallery._channel_pills["CD20"].isChecked()) is (not prev_cd20)

        dlg.spin_mask_width.setValue(0.0)
        qapp.processEvents()
        assert gallery.spin_mask_width.value() == pytest.approx(0.0)
        assert [it for it in dlg.scene.items() if isinstance(it, QGraphicsPathItem)] == []

        # Napari viewer must stay completely untouched
        assert ctx.viewer.grid.enabled is False
        assert not any(lyr.name.startswith("HITL Gallery | ") for lyr in ctx.viewer.layers)
    finally:
        if dlg is not None:
            dlg.close()
        gallery.close()
        viewer.close()
        qapp.processEvents()


# 4. Stage 4 Decluttered Layout, Channels Menu, 5-Col Queue, Drawer & Adjudication


@pytest.mark.slow_regression
def test_round14_stage4_layout_channels_menu_queue_drawer_and_in_grid_adjudication(qapp, tmp_path):
    """Verify Stage 4 stay-open Channels menu, 5-col queue, collapsible drawer, and IRIS Grid actions."""
    df_cohort, cohort_prior = _make_r14_multicore_cohort(n_cores=4, n_per_core=36, seed=202)
    masks_root = tmp_path / "iris_masks"
    for c_idx in range(4):
        cname = f"Core_{c_idx + 1}"
        img = np.zeros((5, 96, 96), dtype=np.float32)
        mask = np.zeros((96, 96), dtype=np.int32)
        for obj_num in range(1, 37):
            grid_i = (obj_num - 1) % 6
            px = int(20 + (grid_i % 3) * 24)
            py = int(20 + (grid_i // 3) * 28)
            mask[py - 5 : py + 5, px - 5 : px + 5] = obj_num
            img[0, py - 5 : py + 5, px - 5 : px + 5] = 20.0
            img[3, py - 5 : py + 5, px - 5 : px + 5] = 18.0
        tifffile.imwrite(str(tmp_path / f"{cname}_image.tiff"), img, photometric="minisblack")
        c_dir = masks_root / cname
        c_dir.mkdir(parents=True)
        tifffile.imwrite(str(c_dir / "StarDist_mask.tiff"), mask)

    viewer = napari.Viewer(show=False)
    ctx = _make_r14_panel_ctx(
        df_cohort,
        ["DAPI", "CD3", "CD4", "CD8", "CD20", "CK"],
        viewer=viewer,
    )
    studio = HITLEnsembleStudioDialog(df=df_cohort, ctx=ctx)
    gal: Optional[SpatialPatchGalleryWidget] = None
    dlg: Optional[IRISGridDialog] = None
    try:
        assert _collect_napari_grid_hits(studio) == []

        studio.prior_widget.set_prior(cohort_prior, all_markers=list(cohort_prior.columns))
        studio.spin_min_seeds.setValue(12)
        studio._on_run_stage1_clicked()
        qapp.processEvents()

        studio.chk_outer_cv.setChecked(False)
        studio.combo_stage2_mode.setCurrentText("Fast Calibrated Preset")
        studio._on_run_stage2_clicked()
        qapp.processEvents()

        studio.spin_agree_thresh.setValue(0.85)
        studio.spin_top2_margin.setValue(0.95)
        studio.chk_unanimous_relief.setChecked(False)
        studio._on_run_stage3_clicked()
        qapp.processEvents()

        studio._patch_provider.set_external_folder(str(tmp_path))
        studio.show()
        studio.show_stage_tab(3)
        qapp.processEvents()

        # 1. Stay-open Channels QMenu & search filtering on standalone SpatialPatchGalleryWidget
        gal = SpatialPatchGalleryWidget(provider=studio._patch_provider, ctx=ctx)
        low_cells = studio.df_working[
            studio.df_working["confidence_level"].astype(str) == "LOW"
        ].head(18)
        gal.set_gallery_cells(
            low_cells,
            markers=["DAPI", "CD3", "CD4", "CD8", "CD20", "CK"],
            title="Stage 4 Standalone Gallery",
        )
        qapp.processEvents()
        assert isinstance(gal.channels_menu, QMenu)
        assert gal.channels_menu.isAncestorOf(gal.edit_channel_search)
        assert gal.channels_menu.isAncestorOf(gal.btn_top_channels)
        assert gal.channels_menu.isAncestorOf(gal.btn_all_channels)
        assert gal.channels_menu.isAncestorOf(gal.chk_local_contrast)
        assert len(gal._channel_pills) >= 4
        assert len(gal._channel_swatches) >= 4
        first_ch = next(iter(gal._channel_pills.keys()))
        assert gal.channels_menu.isAncestorOf(gal._channel_pills[first_ch])
        assert gal.channels_menu.isAncestorOf(gal._channel_swatches[first_ch])

        gal.edit_channel_search.setText("CD20")
        qapp.processEvents()
        assert not gal.channels_menu._row_widgets["CD20"].isHidden()
        assert gal.channels_menu._row_widgets["CD3"].isHidden()
        assert gal.channels_menu._row_widgets["CD4"].isHidden()

        gal.edit_channel_search.setText("")
        qapp.processEvents()
        assert all(not w.isHidden() for w in gal.channels_menu._row_widgets.values())

        # 2. 4-column biological default queue + rich tooltips + chk_queue_all_cols toggle
        studio.combo_queue_mode.setCurrentText("Expression Clusters")
        studio.combo_review_status.setCurrentText("Pending LOW")
        qapp.processEvents()

        assert not studio.chk_queue_all_cols.isChecked()
        assert studio.table_review_queue.columnCount() == 4
        cluster_headers = [
            studio.table_review_queue.horizontalHeaderItem(i).text() for i in range(4)
        ]
        assert cluster_headers == [
            "Cluster",
            "Marker Signature",
            "Top-2 Candidates",
            "Cells",
        ]
        cluster_tip = studio.table_review_queue.item(0, 0).toolTip()
        assert "Cluster:" in cluster_tip
        assert "Agreement:" in cluster_tip
        assert "Conflict:" in cluster_tip
        assert "Marker Summary:" in cluster_tip

        studio.chk_queue_all_cols.setChecked(True)
        qapp.processEvents()
        assert studio.table_review_queue.columnCount() == 9
        studio.chk_queue_all_cols.setChecked(False)
        qapp.processEvents()
        assert studio.table_review_queue.columnCount() == 4

        studio.combo_queue_mode.setCurrentText("Individual Cells")
        qapp.processEvents()
        assert studio.table_review_queue.columnCount() == 4
        cell_headers = [
            studio.table_review_queue.horizontalHeaderItem(i).text() for i in range(4)
        ]
        assert cell_headers == ["Top-2 Candidates", "Triage", "Sample", "Conf"]
        cell_tip = studio.table_review_queue.item(0, 0).toolTip()
        assert "cell_id:" in cell_tip
        assert "Agreement:" in cell_tip
        assert "Margin:" in cell_tip
        assert "Triage Reason:" in cell_tip

        studio.chk_queue_all_cols.setChecked(True)
        qapp.processEvents()
        assert studio.table_review_queue.columnCount() == 10
        studio.chk_queue_all_cols.setChecked(False)
        qapp.processEvents()
        assert studio.table_review_queue.columnCount() == 4

        # 3. Collapsible Retrain & Notes drawer
        assert not studio.retrain_drawer_container.isVisible()
        assert not studio.btn_retrain_drawer_toggle.isChecked()
        assert "Retrain (" in studio.btn_retrain_drawer_toggle.text()

        studio.btn_retrain_drawer_toggle.click()
        qapp.processEvents()
        assert studio.retrain_drawer_container.isVisible()
        assert studio.btn_retrain_drawer_toggle.isChecked()

        studio.btn_retrain_drawer_toggle.click()
        qapp.processEvents()
        assert not studio.retrain_drawer_container.isVisible()

        # 4a. Studio Stage 4 Canvas Patch Grid controller + Show/Exit buttons
        studio.combo_queue_mode.setCurrentText("Micro-Cluster Batches")
        qapp.processEvents()
        assert studio.table_review_queue.rowCount() >= 1
        studio._inspect_queue_row(0)
        qapp.processEvents()

        studio.btn_show_on_canvas.click()
        qapp.processEvents()
        assert studio.canvas_grid_ctrl.is_active is True
        assert studio.btn_exit_canvas_grid.isEnabled() is True
        assert len(studio.canvas_grid_ctrl.tiles) >= 1
        assert "Patch Grid - Target Contours" in [lyr.name for lyr in viewer.layers]

        studio.btn_exit_canvas_grid.click()
        qapp.processEvents()
        assert studio.canvas_grid_ctrl.is_active is False
        assert studio.btn_exit_canvas_grid.isEnabled() is False
        assert not any(lyr.name.startswith("Patch Grid - ") for lyr in viewer.layers)

        # 4b. Standalone IRISGridDialog quick adjudication with explicit callbacks
        mock_events: List[Tuple[str, List[int], str]] = []
        pheno_opts = list(cohort_prior.index)

        def _mock_accept(rows: Any) -> None:
            mock_events.append(("accept", [int(r["cell_id"]) for r in rows], ""))

        def _mock_runner_up(rows: Any) -> None:
            mock_events.append(("runner_up", [int(r["cell_id"]) for r in rows], ""))

        def _mock_unassigned(rows: Any) -> None:
            mock_events.append(("unassigned", [int(r["cell_id"]) for r in rows], ""))

        def _mock_apply(rows: Any, label: str) -> None:
            mock_events.append(("apply", [int(r["cell_id"]) for r in rows], str(label)))

        def _mock_quant(rows: Any) -> None:
            mock_events.append(("quant", [int(r["cell_id"]) for r in rows], ""))

        gal.set_adjudication_callbacks(
            accept_candidate=_mock_accept,
            assign_runner_up=_mock_runner_up,
            mark_unassigned=_mock_unassigned,
            apply_phenotype=_mock_apply,
            open_quant_profile=_mock_quant,
            phenotype_options=lambda: pheno_opts,
        )
        dlg = gal.open_in_iris_grid()
        assert isinstance(dlg, IRISGridDialog)
        dlg.show()
        qapp.processEvents()
        assert dlg.adjudication_bar.isVisible()

        row0_gal = gal.get_selected_cell_row()
        assert row0_gal is not None
        cid0_gal = int(row0_gal["cell_id"])
        dlg.btn_accept_candidate.click()
        dlg.btn_assign_runner_up.click()
        dlg.btn_mark_unassigned.click()
        dlg.combo_phenotype.setCurrentText("Custom_Novel_T")
        dlg.btn_apply_phenotype.click()
        dlg.btn_quant_profile.click()
        qapp.processEvents()

        assert [ev[0] for ev in mock_events] == [
            "accept",
            "runner_up",
            "unassigned",
            "apply",
            "quant",
        ]
        assert all(ev[1] == [cid0_gal] for ev in mock_events)
        assert mock_events[3][2] == "Custom_Novel_T"

        # 4c. Studio Stage 4 adjudication actions update df_working, Retrain (N), and AL dry-run
        studio.combo_queue_mode.setCurrentText("Individual Cells")
        qapp.processEvents()
        assert studio.table_review_queue.rowCount() >= 5

        def _selected_first_cid() -> int:
            idx = studio._selected_df_indices()[0]
            return int(studio.df_working.at[idx, "cell_id"])

        # Action A: Accept
        cid_a = _selected_first_cid()
        cand_a = str(
            studio.df_working.loc[studio.df_working["cell_id"] == cid_a, "candidate_label"].iloc[0]
        )
        studio.btn_accept_candidate.click()
        qapp.processEvents()
        rec_a = studio.df_working[studio.df_working["cell_id"] == cid_a].iloc[0]
        assert rec_a["review_status"] == "reviewed"
        assert rec_a["confidence_level"] == "HUMAN_VERIFIED"
        assert rec_a["human_label"] == cand_a
        assert rec_a["final_phenotype"] == cand_a

        # Action B: Runner-Up
        cid_b = _selected_first_cid()
        row_b = studio.df_working[studio.df_working["cell_id"] == cid_b].iloc[0]
        ru_b = studio._extract_runner_up(row_b)
        studio.btn_assign_runner_up.click()
        qapp.processEvents()
        rec_b = studio.df_working[studio.df_working["cell_id"] == cid_b].iloc[0]
        assert rec_b["review_status"] == "reviewed"
        assert rec_b["confidence_level"] == "HUMAN_VERIFIED"
        assert rec_b["human_label"] == ru_b
        assert rec_b["final_phenotype"] == ru_b

        # Action C: Unassigned
        cid_c = _selected_first_cid()
        studio.btn_mark_unassigned.click()
        qapp.processEvents()
        rec_c = studio.df_working[studio.df_working["cell_id"] == cid_c].iloc[0]
        assert rec_c["review_status"] == "reviewed"
        assert rec_c["confidence_level"] == "VERIFIED_UNASSIGNED"
        assert rec_c["human_label"] == "Unassigned"
        assert rec_c["final_phenotype"] == "Unassigned"

        # Action D: Assign ("B cells")
        cid_d = _selected_first_cid()
        studio.combo_adjudicate_label.setCurrentText("B cells")
        studio.btn_apply_review_label.click()
        qapp.processEvents()
        rec_d = studio.df_working[studio.df_working["cell_id"] == cid_d].iloc[0]
        assert rec_d["review_status"] == "reviewed"
        assert rec_d["confidence_level"] == "HUMAN_VERIFIED"
        assert rec_d["human_label"] == "B cells"
        assert rec_d["final_phenotype"] == "B cells"

        assert studio._verified_total_count >= 4
        assert f"Retrain ({studio._verified_total_count:,})" in studio.btn_retrain_drawer_toggle.text()
        assert not studio.retrain_drawer_container.isVisible()

        # 5. AL dry-run auto-expands Retrain & Notes drawer cleanly
        studio.chk_al_dry_run.setChecked(True)
        studio._on_run_al_retrain_clicked()
        qapp.processEvents()
        assert studio.retrain_drawer_container.isVisible()
        assert studio.btn_retrain_drawer_toggle.isChecked()
        assert studio.last_al_res is not None and studio.last_al_res.dry_run is True

        # Custom novel phenotype via Studio Assign
        cid_e = _selected_first_cid()
        studio.combo_adjudicate_label.setCurrentText("Custom_Novel_T")
        studio.btn_apply_review_label.click()
        qapp.processEvents()
        rec_e = studio.df_working[studio.df_working["cell_id"] == cid_e].iloc[0]
        assert rec_e["human_label"] == "Custom_Novel_T"
        assert rec_e["final_phenotype"] == "Custom_Novel_T"
        assert "Custom_Novel_T" in studio._get_adjudication_phenotype_options()
    finally:
        if dlg is not None:
            dlg.close()
        if gal is not None:
            gal.close()
        studio.close()
        viewer.close()
        qapp.processEvents()


def _collect_canvas_legend_labels(canvas_legend: CanvasLegendOverlay) -> List[Tuple[str, str]]:
    """Extract ``(label_text, hex_color)`` rows currently rendered in CanvasLegendOverlay."""
    rows: List[Tuple[str, str]] = []
    layout = canvas_legend.layout
    for idx in range(layout.count()):
        item = layout.itemAt(idx)
        row_lyt = item.layout() if item is not None else None
        if row_lyt is None or row_lyt.count() < 2:
            continue
        swatch_w = row_lyt.itemAt(0).widget()
        name_w = row_lyt.itemAt(1).widget()
        if isinstance(name_w, QLabel):
            qss = swatch_w.styleSheet() if swatch_w is not None else ""
            match = re.search(r"background-color:\s*(#[0-9a-fA-F]{6})", qss)
            hex_c = match.group(1).lower() if match else ""
            rows.append((name_w.text(), hex_c))
    return rows


def _colormap_endpoint_hex(cmap: Any) -> str:
    """Return lower-case hex color of a Napari colormap's high endpoint."""
    colors = getattr(cmap, "colors", None)
    if colors is not None and len(colors) > 0:
        rgb = np.clip(np.asarray(colors[-1][:3], dtype=float), 0.0, 1.0)
        return mcolors.to_hex(rgb).lower()
    return ""


def _build_synthetic_fov_cohort(
    tmp_path: Path,
    *,
    n_per_core: int = 36,
    seed: int = 2026,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, np.ndarray], Dict[str, Tuple[float, float]]]:
    """Create a 2-sample synthetic cohort with annular 2-plane masks and FOV contrast range."""
    rng = np.random.default_rng(seed)
    markers = ["DAPI", "CD3", "CD8", "CD20", "CK"]
    prior = pd.DataFrame(
        {
            "CD3": [1.0, 0.0, 0.0],
            "CD8": [1.0, 0.0, 0.0],
            "CD20": [0.0, 1.0, 0.0],
            "CK": [0.0, 0.0, 1.0],
        },
        index=pd.Index(["CD8+ T cells", "B cells", "Epithelial cells"], name="CellTypes"),
    )
    cts = list(prior.index)

    rows: List[Dict[str, Any]] = []
    images: Dict[str, np.ndarray] = {}

    for s_name in ("Sample_Alpha", "Sample_Beta"):
        img = rng.uniform(0.05, 0.30, size=(len(markers), 128, 128)).astype(np.float32)
        mask_2ch = np.zeros((2, 128, 128), dtype=np.int32)

        for obj_num in range(1, n_per_core + 1):
            ct = cts[(obj_num - 1) % len(cts)]
            sig = prior.loc[ct]
            slot = (obj_num - 1) % 9
            px = int(20 + (slot % 3) * 40)
            py = int(20 + (slot // 3) * 40)

            # Annular non-overlapping nuclear (ch0) + cytoplasm (ch1)
            mask_2ch[0, py - 3 : py + 3, px - 3 : px + 3] = obj_num
            mask_2ch[1, py - 6 : py + 6, px - 6 : px + 6] = obj_num
            mask_2ch[1, py - 3 : py + 3, px - 3 : px + 3] = 0

            # Slot 0 stays dim (tests zero local per-patch background amplification vs slot >= 1)
            scale = 0.08 if slot == 0 else 1.0
            img[0, py - 5 : py + 5, px - 5 : px + 5] = 28.0 * scale
            if sig["CD3"] == 1:
                img[1, py - 5 : py + 5, px - 5 : px + 5] = 24.0 * scale
            if sig["CD8"] == 1:
                img[2, py - 5 : py + 5, px - 5 : px + 5] = 22.0 * scale
            if sig["CD20"] == 1:
                img[3, py - 5 : py + 5, px - 5 : px + 5] = 25.0 * scale
            if sig["CK"] == 1:
                img[4, py - 5 : py + 5, px - 5 : px + 5] = 26.0 * scale

            rows.append(
                {
                    "ObjectNumber": obj_num,
                    "Image": s_name,
                    "Pos_X": float(px),
                    "Pos_Y": float(py),
                    "area": float(rng.uniform(90.0, 130.0)),
                    "perimeter": float(rng.uniform(34.0, 42.0)),
                    "major_axis_length": float(rng.uniform(11.0, 14.0)),
                    "minor_axis_length": float(rng.uniform(8.5, 11.0)),
                    "eccentricity": float(rng.uniform(0.25, 0.55)),
                    "DAPI_mean": float(rng.normal(28.0, 2.0)),
                    "CD3_mean": max(0.05, float(rng.normal(24.0 if sig["CD3"] == 1 else 0.4, 1.8))),
                    "CD8_mean": max(0.05, float(rng.normal(22.0 if sig["CD8"] == 1 else 0.4, 1.8))),
                    "CD20_mean": max(
                        0.05, float(rng.normal(25.0 if sig["CD20"] == 1 else 0.4, 1.8))
                    ),
                    "CK_mean": max(0.05, float(rng.normal(26.0 if sig["CK"] == 1 else 0.4, 1.8))),
                    "GROUP": ct,
                }
            )

        images[s_name] = img
        tifffile.imwrite(str(tmp_path / f"{s_name}_image.tiff"), img, photometric="minisblack")
        tifffile.imwrite(str(tmp_path / f"{s_name}_mask.tiff"), mask_2ch)

    alpha_img = images["Sample_Alpha"]
    fov_clims: Dict[str, Tuple[float, float]] = {}
    for idx, m in enumerate(markers):
        lo = float(np.percentile(alpha_img[idx], 1))
        hi = float(np.percentile(alpha_img[idx], 99.9))
        if lo >= hi:
            hi = lo + 1.0
        fov_clims[m] = (lo, hi)

    return pd.DataFrame(rows), prior, images, fov_clims


def test_round15_annular_cyto_nuclear_whole_cell_union():
    """Verify combine_whole_cell_mask fills hollow annular cytoplasm with nuclear core."""
    mask_2ch = np.zeros((2, 96, 96), dtype=np.int32)
    mask_2ch[0, 44:52, 44:52] = 25
    mask_2ch[1, 40:56, 40:56] = 25
    mask_2ch[1, 44:52, 44:52] = 0

    assert int(mask_2ch[1, 48, 48]) == 0
    assert int(mask_2ch[0, 48, 48]) == 25

    combined = combine_whole_cell_mask(mask_2ch)
    assert combined is not None
    assert combined.shape == (96, 96)
    assert int(combined[48, 48]) == 25
    assert bool((combined[40:56, 40:56] == 25).all())
    assert int((combined > 0).sum()) == 16 * 16

    # (H, W, 2) orientation also produces the exact same solid 16x16 cell
    combined_hwc = combine_whole_cell_mask(np.moveaxis(mask_2ch, 0, -1))
    assert combined_hwc is not None
    assert np.array_equal(combined, combined_hwc)

    # Centroid lookup hits 100% directly on ID 25 and extracts one clean outer boundary
    sub_mask, target_id, _crop = resolve_patch_mask_and_target_id(
        mask_2ch,
        pos_x=48.0,
        pos_y=48.0,
        radius=20,
        h=96,
        w=96,
    )
    assert target_id == 25
    tgt_polys, nb_polys = extract_patch_contour_polylines(sub_mask, target_id)
    assert len(tgt_polys) == 1
    assert nb_polys == []


# 2. Native IRIS Canvas Patch Grid, Legend Parity & Shader Fidelity


@pytest.mark.slow_regression
def test_round15_canvas_patch_grid_modes_legend_parity_and_shader_fidelity(qapp, tmp_path):
    """Verify All Micro-Clusters, Selected Cluster, Marker Split, Legend, Shader, and Exit."""
    df_cohort, prior, images, fov_clims = _build_synthetic_fov_cohort(tmp_path)
    markers = ["DAPI", "CD3", "CD8", "CD20", "CK"]
    custom_hex = {
        "DAPI": "#2979ff",
        "CD3": "#00e5ff",
        "CD8": "#ffd54f",
        "CD20": "#ff6d00",
        "CK": "#e53935",
    }

    viewer = napari.Viewer(show=False)
    state = ViewerAppState()
    state.features_df = df_cohort
    state.master_df = df_cohort.copy()
    state.current_mapped_df = df_cohort.copy()
    state.markers = list(markers)
    state.current_sample_name = "Sample_Alpha"
    state.channel_colors = dict(custom_hex)
    state.channel_contrast_limits = {m: list(fov_clims[m]) for m in markers}

    lw = ViewerLegendWidget(viewer)
    overlay = CanvasLegendOverlay(viewer)
    overlay.set_visible(True)
    combo_ref = QComboBox()
    combo_ref.addItems(["GROUP"])
    cw = SimpleNamespace(combo_ref=combo_ref, custom_legend=overlay)
    ctx = AppContext(viewer=viewer, state=state, control_widget=cw, legend_widget=lw)
    lw.ctx = ctx

    orig_slide_layers: Dict[str, Any] = {}
    alpha_img = images["Sample_Alpha"]
    for ch_i, m in enumerate(markers):
        rgb = list(mcolors.to_rgb(custom_hex[m]))
        cmap = Colormap(np.array([[0, 0, 0, 0], rgb + [1.0]], dtype=np.float32), name=f"slide_{m}")
        lyr = viewer.add_image(
            alpha_img[ch_i],
            name=m,
            colormap=cmap,
            contrast_limits=list(fov_clims[m]),
            blending="additive",
            visible=(m in ("DAPI", "CD3")),
            metadata={"sample_name": "Sample_Alpha", "marker": m, "layer_type": "channel"},
        )
        orig_slide_layers[m] = lyr
        lw.add_channel_row(lyr, m, custom_hex[m])

    orig_center = (52.0, 58.0)
    orig_zoom = 1.85
    viewer.camera.center = orig_center
    viewer.camera.zoom = orig_zoom
    qapp.processEvents()

    panel = PhenotyperPanelWidget(ctx=ctx)
    panel.set_data(df=df_cohort, markers=markers)
    studio = panel.open_ensemble_studio_dialog(stage_index=0)
    studio._patch_provider.set_default_channel_names(markers)
    studio._patch_provider.set_external_folder(str(tmp_path))

    try:
        studio.prior_widget.set_prior(prior, all_markers=list(prior.columns))
        studio.spin_min_seeds.setValue(10)
        studio._on_run_stage1_clicked()
        qapp.processEvents()

        studio.chk_outer_cv.setChecked(False)
        studio.combo_stage2_mode.setCurrentText("Fast Calibrated Preset")
        studio._on_run_stage2_clicked()
        qapp.processEvents()

        studio.spin_agree_thresh.setValue(0.85)
        studio.spin_top2_margin.setValue(0.95)
        studio.chk_unanimous_relief.setChecked(False)
        studio._on_run_stage3_clicked()
        qapp.processEvents()

        studio.show_stage_tab(3)
        studio.combo_queue_mode.setCurrentText("Micro-Cluster Batches")
        studio.combo_review_status.setCurrentText("Pending LOW")
        qapp.processEvents()
        assert studio.table_review_queue.rowCount() >= 2

        # 1. Project "All Micro-Clusters"
        assert studio.show_on_iris_canvas(GRID_MODE_ALL_CLUSTERS) is True
        qapp.processEvents()

        ctrl = studio.canvas_grid_ctrl
        assert ctrl.is_active is True
        assert ctrl.active_mode == GRID_MODE_ALL_CLUSTERS
        assert viewer.grid.enabled is False
        assert len(ctrl.tiles) >= 2

        # Shader fidelity & whole-FOV contrast limits (synced from active slide limits)
        expected_all_clims = fov_clims
        for m in studio.stage1_res.phenotyping_markers:
            p_lyr = ctrl._channel_layers[m]
            assert p_lyr.blending == "additive"
            assert float(p_lyr.gamma) == pytest.approx(1.0)
            assert str(p_lyr.interpolation2d) == "nearest"
            assert list(p_lyr.contrast_limits) == pytest.approx(
                list(expected_all_clims[m]), abs=1e-4
            )
            assert _colormap_endpoint_hex(p_lyr.colormap) == custom_hex[m]

        # Verify a dim/background cell tile is NOT locally stretched up to the FOV maximum
        dim_tile = next(
            (t for t in ctrl.tiles if t["pos_x"] == pytest.approx(20.0) and t["pos_y"] == pytest.approx(20.0)),
            None,
        )
        if dim_tile is not None:
            y0, x0, y1, x1 = dim_tile["bbox"]
            cd3_patch = np.asarray(ctrl._channel_layers["CD3"].data)[y0:y1, x0:x1]
            # Check center 11x11 target cell region (neighbor slot 3 at 40px overlaps 91x91 edge)
            assert float(np.max(cd3_patch[40:51, 40:51])) < 5.0

        # Patch Grid utility layers present, but skipped in CanvasLegendOverlay
        layer_names = [lyr.name for lyr in viewer.layers]
        assert "Patch Grid - Neighbor Contours" in layer_names
        assert "Patch Grid - Target Contours" in layer_names
        assert "Patch Grid - Tile Frames" in layer_names
        legend_entries = _collect_canvas_legend_labels(overlay)
        assert legend_entries
        assert not any(lbl.startswith("Patch Grid - ") for lbl, _ in legend_entries)

        # Live ViewerLegendWidget toggle updates projected canvas layer + CanvasLegendOverlay
        cd20_row = lw._channel_row_mirrors["CD20"][0]
        assert ctrl._channel_layers["CD20"].visible is False
        cd20_row.checkbox.click()
        qapp.processEvents()
        assert ctrl._channel_layers["CD20"].visible is True
        legend_after_on = [lbl for lbl, _ in _collect_canvas_legend_labels(overlay)]
        assert "CD20" in legend_after_on

        # Simulate clicking tile 1 on canvas -> tileSelected -> selects cluster in Studio
        tile_hits: List[Dict[str, Any]] = []
        ctrl.tileSelected.connect(tile_hits.append)
        tile1 = ctrl.tiles[1]
        ty0, tx0, ty1, tx1 = tile1["bbox"]
        picked = ctrl.select_tile_at(0.5 * (ty0 + ty1), 0.5 * (tx0 + tx1))
        qapp.processEvents()
        assert picked is not None
        assert len(tile_hits) >= 1
        assert tile_hits[-1]["tile_index"] == 1
        assert studio.table_review_queue.currentRow() == 1
        target_cluster_id = tile1["row"]["_studio_cluster_id"]
        assert target_cluster_id in studio.lbl_adjudication_target.text()

        # 2. Project "Selected Cluster" (filter to Sample_Alpha so FOV matches active slide)
        studio.combo_review_sample.setCurrentText("Sample_Alpha")
        qapp.processEvents()
        assert studio.table_review_queue.rowCount() >= 1
        alpha_cluster_id = studio._displayed_clusters[0].cluster_id
        assert studio.show_on_iris_canvas(GRID_MODE_SELECTED_CLUSTER) is True
        qapp.processEvents()
        assert ctrl.active_mode == GRID_MODE_SELECTED_CLUSTER
        assert viewer.grid.enabled is False
        assert len(ctrl.tiles) >= 1
        assert all(t["row"]["_studio_cluster_id"] == alpha_cluster_id for t in ctrl.tiles)
        for m in studio.stage1_res.phenotyping_markers:
            assert list(ctrl._channel_layers[m].contrast_limits) == pytest.approx(
                list(fov_clims[m]), abs=1e-4
            )

        # 3. Project "Marker Split" (Composite tile 0 + individual marker tiles + contours)
        assert studio.show_on_iris_canvas(GRID_MODE_MARKER_SPLIT) is True
        qapp.processEvents()
        assert ctrl.active_mode == GRID_MODE_MARKER_SPLIT
        assert viewer.grid.enabled is False
        split_tiles = ctrl.tiles
        assert split_tiles[0]["tile_type"] == "composite"
        assert split_tiles[0]["label"] == "Composite"
        expected_split_markers = list(studio.stage1_res.phenotyping_markers)
        assert [t["label"] for t in split_tiles[1:]] == expected_split_markers
        assert all(t["tile_type"] == "channel_split" for t in split_tiles[1:])

        for m in expected_split_markers:
            s_name = f"Patch Grid - Split {m}"
            assert s_name in [lyr.name for lyr in viewer.layers]
            s_lyr = ctrl._split_layers[m]
            assert list(s_lyr.contrast_limits) == pytest.approx(list(fov_clims[m]), abs=1e-4)
            assert s_lyr.blending == "additive"
            assert float(s_lyr.gamma) == pytest.approx(1.0)
            assert str(s_lyr.interpolation2d) == "nearest"
            assert _colormap_endpoint_hex(s_lyr.colormap) == custom_hex[m]

        assert len(ctrl._target_contour_layer.data) >= 1
        split_legend = [lbl for lbl, _ in _collect_canvas_legend_labels(overlay)]
        assert not any(lbl.startswith("Patch Grid - ") for lbl in split_legend)

        # 4. Exit Grid restores original slide layers, legend bindings, and camera intact
        assert studio.exit_iris_canvas_grid() is True
        qapp.processEvents()
        assert ctrl.is_active is False
        assert not any(lyr.name.startswith("Patch Grid - ") for lyr in viewer.layers)
        assert set(viewer.layers) == set(orig_slide_layers.values())
        assert orig_slide_layers["DAPI"].visible is True
        assert orig_slide_layers["CD3"].visible is True
        assert orig_slide_layers["CD8"].visible is False
        assert orig_slide_layers["CD20"].visible is False
        assert orig_slide_layers["CK"].visible is False

        # Legend rows rebound cleanly to original slide layers
        cd8_row = lw._channel_row_mirrors["CD8"][0]
        assert cd8_row._bound_layer is orig_slide_layers["CD8"]
        cd8_row.checkbox.click()
        qapp.processEvents()
        assert orig_slide_layers["CD8"].visible is True
        cd8_row.checkbox.click()
        qapp.processEvents()
        assert orig_slide_layers["CD8"].visible is False

        assert tuple(float(v) for v in viewer.camera.center[-2:]) == pytest.approx(
            orig_center, abs=1e-3
        )
        assert float(viewer.camera.zoom) == pytest.approx(orig_zoom, abs=1e-3)
    finally:
        studio.close()
        panel.close()
        viewer.close()
        qapp.processEvents()


# 3. Procedural 5-Step Guided Studio, Collapsed Drawers, Labels & Docked Sync


@pytest.mark.slow_regression
def test_round15_guided_5step_studio_collapsed_drawers_labels_and_docked_sync(qapp, tmp_path):
    """Verify 5-step stepper, Compact View, collapsed Advanced drawers, labels, and dock sync."""
    df_cohort, prior, _images, _clims = _build_synthetic_fov_cohort(tmp_path)
    markers = ["DAPI", "CD3", "CD8", "CD20", "CK"]

    viewer = napari.Viewer(show=False)
    state = ViewerAppState()
    state.features_df = df_cohort
    state.master_df = df_cohort.copy()
    state.current_mapped_df = df_cohort.copy()
    state.markers = list(markers)
    state.current_sample_name = "Sample_Alpha"
    combo_ref = QComboBox()
    combo_ref.addItems(["GROUP"])
    ctx = AppContext(
        viewer=viewer,
        state=state,
        control_widget=SimpleNamespace(combo_ref=combo_ref),
    )

    panel = PhenotyperPanelWidget(ctx=ctx)
    panel.set_data(df=df_cohort, markers=markers)
    panel.btn_nav_hitl_ensemble.click()
    studio = panel.open_ensemble_studio_dialog(stage_index=0)
    studio._patch_provider.set_default_channel_names(markers)
    studio._patch_provider.set_external_folder(str(tmp_path))
    studio.show()
    qapp.processEvents()

    roles_dlg: Optional[ChannelRolesDialog] = None
    pm_dlg: Optional[PriorMarkerMatrixDialog] = None
    try:
        # Procedural 5-step stepper + hidden QTabBar + Compact View
        assert len(studio.step_buttons) == 5
        assert [b.text() for b in studio.step_buttons] == [
            "1. Select Cells",
            "2. Train Models",
            "3. Consensus",
            "4. Review",
            "5. Export",
        ]
        assert studio.tabs.tabBar() is not None
        assert studio.tabs.tabBar().isVisible() is False

        assert studio.btn_compact_view.text() == "Compact View"
        studio.btn_compact_view.setChecked(True)
        qapp.processEvents()
        assert studio.width() <= 720
        studio.btn_compact_view.setChecked(False)
        qapp.processEvents()
        assert studio.width() >= 1200

        # Next buttons advance through steps 0 -> 1 -> 2 -> 3 -> 4
        studio.btn_next_to_stage2.click()
        assert studio.tabs.currentIndex() == 1
        studio.btn_next_to_stage3.click()
        assert studio.tabs.currentIndex() == 2
        studio.btn_next_to_stage4.click()
        assert studio.tabs.currentIndex() == 3
        studio.btn_next_to_stage5.click()
        assert studio.tabs.currentIndex() == 4
        studio.step_buttons[0].click()
        assert studio.tabs.currentIndex() == 0

        # Collapsed Advanced drawers stay hidden until toggled
        for toggle_btn, container in (
            (studio.btn_adv_cal_toggle, studio.adv_cal_container),
            (studio.btn_adv_stage2_toggle, studio.adv_stage2_container),
            (studio.btn_adv_gate_toggle, studio.adv_gate_container),
        ):
            assert toggle_btn.isChecked() is False
            assert container.isVisible() is False
            assert "Advanced" in toggle_btn.text()

        studio.show_stage_tab(0)
        studio.btn_adv_cal_toggle.click()
        qapp.processEvents()
        assert studio.adv_cal_container.isVisible() is True

        studio.show_stage_tab(1)
        studio.btn_adv_stage2_toggle.click()
        qapp.processEvents()
        assert studio.adv_stage2_container.isVisible() is True

        studio.show_stage_tab(2)
        studio.btn_adv_gate_toggle.click()
        qapp.processEvents()
        assert studio.adv_gate_container.isVisible() is True

        # Concise button labels across Studio, pop-ups, and docked panel
        roles_dlg = studio._on_open_channel_roles_dialog()
        pm_dlg = studio._on_open_prior_matrix_dialog()
        qapp.processEvents()
        assert roles_dlg.btn_apply_close.text() == "Close"
        assert pm_dlg.btn_apply_close.text() == "Close"
        roles_dlg.close()
        pm_dlg.close()

        assert studio.btn_run_stage1.text() == "Select Cells"
        assert studio.btn_run_stage2.text() == "Train Models"
        assert studio.btn_run_stage3.text() == "Run Consensus"
        assert studio.btn_accept_candidate.text() == "Accept"
        assert studio.btn_assign_runner_up.text() == "Runner-Up"
        assert studio.btn_mark_unassigned.text() == "Unassigned"
        assert studio.btn_apply_review_label.text() == "Assign"
        assert studio.btn_run_al_retrain.text() == "Retrain"
        assert "Retrain (" in studio.btn_retrain_drawer_toggle.text()
        assert studio.btn_header_apply.text() == "Apply to IRIS"
        assert studio.btn_tab3_apply.text() == "Apply to IRIS"
        assert studio.btn_apply_final.text() == "Apply to IRIS"
        assert studio.btn_popout_roles.text() == "\u2922 Expand"
        assert studio.btn_popout_quant_profile.text() == "\u2922 Expand"
        assert studio.prior_widget.btn_popout_matrix.text() == "\u2922 Expand"

        assert panel.btn_dock_accept.text() == "Accept"
        assert panel.btn_dock_runner_up.text() == "Runner-Up"
        assert panel.btn_dock_unassigned.text() == "Unassigned"
        assert panel.btn_dock_assign.text() == "Assign"
        assert panel.btn_dock_retrain.text() == "Retrain"

        # Run Stages 1-3 -> sync review queue to docked PhenotyperPanelWidget
        studio.show_stage_tab(0)
        studio.prior_widget.set_prior(prior, all_markers=list(prior.columns))
        studio.spin_min_seeds.setValue(10)
        studio._on_run_stage1_clicked()
        qapp.processEvents()

        studio.chk_outer_cv.setChecked(False)
        studio.combo_stage2_mode.setCurrentText("Fast Calibrated Preset")
        studio._on_run_stage2_clicked()
        qapp.processEvents()

        studio.spin_agree_thresh.setValue(0.85)
        studio.spin_top2_margin.setValue(0.95)
        studio.chk_unanimous_relief.setChecked(False)
        studio._on_run_stage3_clicked()
        qapp.processEvents()

        studio.show_stage_tab(3)
        studio.combo_queue_mode.setCurrentText("Individual Cells")
        studio.combo_review_status.setCurrentText("Pending LOW")
        qapp.processEvents()
        assert studio.table_review_queue.rowCount() >= 8

        # Docked Canvas Grid sync: Show on Canvas -> Mode switch -> Exit Grid
        assert [
            panel.combo_dock_grid_mode.itemText(i)
            for i in range(panel.combo_dock_grid_mode.count())
        ] == [GRID_MODE_SELECTED_CLUSTER, GRID_MODE_MARKER_SPLIT]
        panel.combo_dock_grid_mode.setCurrentText(GRID_MODE_MARKER_SPLIT)
        panel.btn_dock_show_grid.click()
        qapp.processEvents()
        assert studio.canvas_grid_ctrl.is_active is True
        assert studio.canvas_grid_ctrl.active_mode == GRID_MODE_MARKER_SPLIT
        assert panel.btn_dock_exit_grid.isEnabled() is True

        panel.combo_dock_grid_mode.setCurrentText(GRID_MODE_SELECTED_CLUSTER)
        qapp.processEvents()
        assert studio.combo_canvas_grid_mode.currentText() == GRID_MODE_SELECTED_CLUSTER
        assert studio.canvas_grid_ctrl.active_mode == GRID_MODE_SELECTED_CLUSTER

        panel.btn_dock_exit_grid.click()
        qapp.processEvents()
        assert studio.canvas_grid_ctrl.is_active is False
        assert panel.btn_dock_exit_grid.isEnabled() is False

        # Docked Prev / Next navigation syncs Studio queue row & target label
        assert studio.table_review_queue.currentRow() == 0
        panel.btn_dock_next.click()
        qapp.processEvents()
        assert studio.table_review_queue.currentRow() == 1
        panel.btn_dock_prev.click()
        qapp.processEvents()
        assert studio.table_review_queue.currentRow() == 0

        def _active_cid() -> int:
            idx = studio._selected_df_indices()[0]
            return int(studio.df_working.at[idx, "cell_id"])

        # Docked adjudication buttons update studio.df_working & refresh review state
        cid_acc = _active_cid()
        cand_acc = str(
            studio.df_working.loc[studio.df_working["cell_id"] == cid_acc, "candidate_label"].iloc[0]
        )
        panel.btn_dock_accept.click()
        qapp.processEvents()
        row_acc = studio.df_working[studio.df_working["cell_id"] == cid_acc].iloc[0]
        assert row_acc["review_status"] == "reviewed"
        assert row_acc["confidence_level"] == "HUMAN_VERIFIED"
        assert row_acc["human_label"] == cand_acc
        assert row_acc["final_phenotype"] == cand_acc

        cid_ru = _active_cid()
        ru_exp = studio._extract_runner_up(
            studio.df_working[studio.df_working["cell_id"] == cid_ru].iloc[0]
        )
        panel.btn_dock_runner_up.click()
        qapp.processEvents()
        row_ru = studio.df_working[studio.df_working["cell_id"] == cid_ru].iloc[0]
        assert row_ru["review_status"] == "reviewed"
        assert row_ru["human_label"] == ru_exp
        assert row_ru["final_phenotype"] == ru_exp

        cid_un = _active_cid()
        panel.btn_dock_unassigned.click()
        qapp.processEvents()
        row_un = studio.df_working[studio.df_working["cell_id"] == cid_un].iloc[0]
        assert row_un["review_status"] == "reviewed"
        assert row_un["confidence_level"] == "VERIFIED_UNASSIGNED"
        assert row_un["human_label"] == "Unassigned"

        cid_cust = _active_cid()
        panel.combo_dock_phenotype.setEditText("Docked_Novel_Subset")
        panel.btn_dock_assign.click()
        qapp.processEvents()
        row_cust = studio.df_working[studio.df_working["cell_id"] == cid_cust].iloc[0]
        assert row_cust["review_status"] == "reviewed"
        assert row_cust["confidence_level"] == "HUMAN_VERIFIED"
        assert row_cust["human_label"] == "Docked_Novel_Subset"
        assert "Verified: 4" in panel.lbl_hitl_queue_summary.text()

        # Docked Retrain updates Studio review_round & docked summary
        panel.btn_dock_retrain.click()
        qapp.processEvents()
        assert studio.review_round == 1
        assert "Round 1 |" in panel.lbl_hitl_queue_summary.text()
    finally:
        if roles_dlg is not None:
            roles_dlg.close()
        if pm_dlg is not None:
            pm_dlg.close()
        studio.close()
        panel.close()
        viewer.close()
        qapp.processEvents()


@pytest.mark.slow_regression
def test_round15_real_es_tma_cohort_lazy_dask_annular_and_canvas_grid(qapp, iris_test_dir: Path):
    """Verify real ES TMA 3-core cohort with lazy Dask slicing, annular union & Canvas Grid."""
    cohort_xlsx = iris_test_dir / "AOneCytoNoOverlap.xlsx"
    channel_xlsx = iris_test_dir / "ES_TMA_BlockA_ChannelList.xlsx"
    img_folder = iris_test_dir / "A1_OnetoManyCytoNooverlap"
    if not (
        cohort_xlsx.is_file()
        and channel_xlsx.is_file()
        and (img_folder / "A1_r1c5_ALL_NM_image.tiff").is_file()
    ):
        pytest.skip("Real ES TMA cohort files not present in iris_test_dir")
    ch_df = pd.read_excel(channel_xlsx)
    markers = [str(m).strip() for m in ch_df["markers"].tolist() if str(m).strip()]
    assert len(markers) == 17

    cores = ["A1_r1c3_ALL_NM", "A1_r1c4_ALL_NM", "A1_r1c5_ALL_NM"]
    df_all = pd.read_excel(cohort_xlsx)
    df_sub = df_all[df_all["file"].isin(cores)].copy().reset_index(drop=True)
    assert set(df_sub["file"].unique()) == set(cores)
    assert len(df_sub) > 1000

    viewer = napari.Viewer(show=False)
    state = ViewerAppState()
    state.features_df = df_sub
    state.master_df = df_sub.copy()
    state.current_mapped_df = df_sub.copy()
    state.markers = list(markers)
    state.current_sample_name = "A1_r1c5_ALL_NM"

    lw = ViewerLegendWidget(viewer)
    overlay = CanvasLegendOverlay(viewer)
    overlay.set_visible(True)
    combo_ref = QComboBox()
    combo_ref.addItems(["GROUP"])
    cw = SimpleNamespace(combo_ref=combo_ref, custom_legend=overlay)
    ctx = AppContext(viewer=viewer, state=state, control_widget=cw, legend_widget=lw)
    lw.ctx = ctx

    color_svc = ColorService(ctx)
    ctx.color_svc = color_svc
    color_svc.load_channel_colors(
        str(iris_test_dir / "ES_TMA_Marker_Color.xlsx"), show_dialog=False
    )
    color_svc.load_celltype_colors(
        str(iris_test_dir / "ES_TMA_CellType_Color.xlsx"), show_dialog=False
    )
    assert str(color_svc.get_marker_color("CD3")).lower() == "#90caf9"
    assert str(color_svc.get_marker_color("CD8")).lower() == "#4caf50"
    assert str(color_svc.get_marker_color("CD20")).lower() == "#30ced8"
    assert len(color_svc.celltype_colors) >= 14

    panel = PhenotyperPanelWidget(ctx=ctx)
    panel.set_data(df=df_sub, markers=markers)
    studio = panel.open_ensemble_studio_dialog(stage_index=0)
    img_folder = img_folder
    studio._patch_provider.set_default_channel_names(markers)
    studio._patch_provider.set_external_folder(str(img_folder))

    try:
        # 1. Verify smart mask matching and lazy Dask slicing on (17, 14273, 2963) + annular (2, 14273, 2963)
        for core in cores:
            m_path = studio._patch_provider._select_mask_path(core)
            assert m_path is not None and m_path.name == f"{core}_mask.tiff"

        fov_c5 = studio._patch_provider.resolve_fov("A1_r1c5_ALL_NM")
        assert fov_c5 is not None
        img_chw, mask_2d, resolved_ch = fov_c5
        assert hasattr(img_chw, "compute")
        assert tuple(img_chw.shape) == (17, 14273, 2963)
        assert mask_2d is not None and tuple(mask_2d.shape) == (14273, 2963)
        assert resolved_ch == markers

        c5_row0 = df_sub[df_sub["file"] == "A1_r1c5_ALL_NM"].iloc[0]
        px0 = int(round(float(c5_row0["voron_x"])))
        py0 = int(round(float(c5_row0["voron_y"])))
        assert int(mask_2d[py0, px0]) > 0

        bundle = studio._patch_provider.extract_patch_bundle(
            "A1_r1c5_ALL_NM",
            float(c5_row0["voron_x"]),
            float(c5_row0["voron_y"]),
            radius=45,
            channel_names_hint=markers,
        )
        assert bundle is not None
        assert bundle["patch_chw"].shape == (17, 91, 91)
        assert bundle["target_id"] > 0
        assert len(bundle["target_polylines"]) >= 1

        fov_clims = studio._patch_provider.resolve_fov_contrast_limits("A1_r1c5_ALL_NM", markers)
        assert set(fov_clims.keys()) == set(markers)

        # Register representative slide layers with ES TMA colors & exact FOV contrast limits
        slide_markers = ["DAPI", "CD3", "CD8", "CD20", "CK"]
        orig_slide_layers: Dict[str, Any] = {}
        for m in slide_markers:
            ch_i = markers.index(m)
            cval = color_svc.get_marker_color(m)
            cmap = color_svc.get_layer_colormap(cval, m)
            hx = mcolors.to_hex(cval) if isinstance(cval, str) and mcolors.is_color_like(cval) else "#FFFFFF"
            state.channel_contrast_limits[m] = list(fov_clims[m])
            lyr = viewer.add_image(
                img_chw[ch_i],
                name=m,
                colormap=cmap,
                contrast_limits=list(fov_clims[m]),
                blending="additive",
                visible=(m in ("DAPI", "CK")),
                metadata={"sample_name": "A1_r1c5_ALL_NM", "marker": m, "layer_type": "channel"},
            )
            orig_slide_layers[m] = lyr
            lw.add_channel_row(lyr, m, hx)

        orig_center = (11742.0, 1769.0)
        orig_zoom = 2.5
        viewer.camera.center = orig_center
        viewer.camera.zoom = orig_zoom
        qapp.processEvents()

        # 2. Run Stages 1-3 on 3-core ES TMA slice
        prior = pd.DataFrame(
            {
                "CD3": [1.0, 1.0, 0.0, 0.0, 0.0],
                "CD4": [1.0, 0.0, 0.0, 0.0, 0.0],
                "CD8": [0.0, 1.0, 0.0, 0.0, 0.0],
                "CD20": [0.0, 0.0, 1.0, 0.0, 0.0],
                "CK": [0.0, 0.0, 0.0, 1.0, 0.0],
                "CD68": [0.0, 0.0, 0.0, 0.0, 1.0],
            },
            index=pd.Index(
                ["CD4+ T cells", "CD8+ T cells", "B cells", "Epithelial cells", "Macrophages"],
                name="CellTypes",
            ),
        )
        studio.prior_widget.set_prior(prior, all_markers=studio._active_phenotyping_markers())
        studio.spin_min_seeds.setValue(20)
        studio._on_run_stage1_clicked()
        qapp.processEvents()
        assert studio.stage1_res is not None
        assert studio.stage1_res.summary["n_seeds"] >= 100

        studio.chk_outer_cv.setChecked(False)
        studio.combo_stage2_mode.setCurrentText("Fast Calibrated Preset")
        studio._on_run_stage2_clicked()
        qapp.processEvents()
        assert studio.stage2_res is not None

        studio._on_run_stage3_clicked()
        qapp.processEvents()
        assert studio.df_working is not None

        studio.show_stage_tab(3)
        studio.combo_queue_mode.setCurrentText("Micro-Cluster Batches")
        studio.combo_review_status.setCurrentText("Pending LOW")
        qapp.processEvents()
        assert studio.table_review_queue.rowCount() >= 1

        # 3. Project all 3 Canvas Grid modes with custom marker colors & unmodified FOV contrast
        ctrl = studio.canvas_grid_ctrl
        assert studio.show_on_iris_canvas(GRID_MODE_ALL_CLUSTERS) is True
        qapp.processEvents()
        assert ctrl.is_active is True
        assert viewer.grid.enabled is False
        assert _colormap_endpoint_hex(ctrl._channel_layers["CD3"].colormap) == "#90caf9"
        assert _colormap_endpoint_hex(ctrl._channel_layers["CD8"].colormap) == "#4caf50"
        assert _colormap_endpoint_hex(ctrl._channel_layers["CD20"].colormap) == "#30ced8"
        first_all_sample = ctrl.tiles[0]["sample"]
        expected_all_clims = (
            fov_clims
            if first_all_sample == "A1_r1c5_ALL_NM"
            else studio._patch_provider.resolve_fov_contrast_limits(first_all_sample, markers)
        )
        for m in ("CD3", "CD8", "CD20"):
            p_lyr = ctrl._channel_layers[m]
            assert p_lyr.blending == "additive"
            assert float(p_lyr.gamma) == pytest.approx(1.0)
            assert str(p_lyr.interpolation2d) == "nearest"
            assert list(p_lyr.contrast_limits) == pytest.approx(
                list(expected_all_clims[m]), abs=1e-4
            )

        # Filter to A1_r1c5_ALL_NM so Selected Cluster & Marker Split match exact active slide FOV clims
        studio.combo_review_sample.setCurrentText("A1_r1c5_ALL_NM")
        qapp.processEvents()
        assert studio.table_review_queue.rowCount() >= 1

        assert studio.show_on_iris_canvas(GRID_MODE_SELECTED_CLUSTER) is True
        qapp.processEvents()
        assert ctrl.is_active is True
        assert ctrl.active_mode == GRID_MODE_SELECTED_CLUSTER
        for m in ("CD3", "CD8", "CD20"):
            assert list(ctrl._channel_layers[m].contrast_limits) == pytest.approx(
                list(fov_clims[m]), abs=1e-4
            )

        assert studio.show_on_iris_canvas(GRID_MODE_MARKER_SPLIT) is True
        qapp.processEvents()
        assert ctrl.is_active is True
        assert ctrl.active_mode == GRID_MODE_MARKER_SPLIT
        assert ctrl.tiles[0]["label"] == "Composite"
        assert _colormap_endpoint_hex(ctrl._split_layers["CD3"].colormap) == "#90caf9"
        assert _colormap_endpoint_hex(ctrl._split_layers["CD8"].colormap) == "#4caf50"
        assert _colormap_endpoint_hex(ctrl._split_layers["CD20"].colormap) == "#30ced8"
        for m in ("CD3", "CD8", "CD20"):
            assert list(ctrl._split_layers[m].contrast_limits) == pytest.approx(
                list(fov_clims[m]), abs=1e-4
            )

        # 4. Exit Grid restores original slide layers, legend bindings, and camera intact
        assert studio.exit_iris_canvas_grid() is True
        qapp.processEvents()
        assert ctrl.is_active is False
        assert not any(lyr.name.startswith("Patch Grid - ") for lyr in viewer.layers)
        assert set(viewer.layers) == set(orig_slide_layers.values())
        assert orig_slide_layers["DAPI"].visible is True
        assert orig_slide_layers["CD3"].visible is False
        assert lw._channel_row_mirrors["CD3"][0]._bound_layer is orig_slide_layers["CD3"]
        assert tuple(float(v) for v in viewer.camera.center[-2:]) == pytest.approx(
            orig_center, abs=1e-3
        )
        assert float(viewer.camera.zoom) == pytest.approx(orig_zoom, abs=1e-3)
    finally:
        studio.close()
        panel.close()
        viewer.close()
        qapp.processEvents()


def _build_r16_synthetic_cohort(
    tmp_path: Path,
    *,
    n_per_core: int = 48,
    seed: int = 2026,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, np.ndarray], Dict[str, Tuple[float, float]]]:
    """Create a 2-sample cohort with >= 32 cells per phenotype for multi-page stepping."""
    rng = np.random.default_rng(seed)
    markers = ["DAPI", "CD3", "CD8", "CD20", "CK"]
    prior = pd.DataFrame(
        {
            "CD3": [1.0, 0.0, 0.0],
            "CD8": [1.0, 0.0, 0.0],
            "CD20": [0.0, 1.0, 0.0],
            "CK": [0.0, 0.0, 1.0],
        },
        index=pd.Index(["CD8+ T cells", "B cells", "Epithelial cells"], name="CellTypes"),
    )
    cts = list(prior.index)

    rows: List[Dict[str, Any]] = []
    images: Dict[str, np.ndarray] = {}

    for s_name in ("Sample_Alpha", "Sample_Beta"):
        img = rng.uniform(0.05, 0.30, size=(len(markers), 160, 160)).astype(np.float32)
        mask_2ch = np.zeros((2, 160, 160), dtype=np.int32)

        for obj_num in range(1, n_per_core + 1):
            ct = cts[(obj_num - 1) % len(cts)]
            sig = prior.loc[ct]
            slot = (obj_num - 1) % 16
            px = int(20 + (slot % 4) * 36)
            py = int(20 + (slot // 4) * 36)

            mask_2ch[0, py - 3 : py + 3, px - 3 : px + 3] = obj_num
            mask_2ch[1, py - 6 : py + 6, px - 6 : px + 6] = obj_num
            mask_2ch[1, py - 3 : py + 3, px - 3 : px + 3] = 0

            # Keep neighbor cell around slot+1 so neighbor contours exist
            img[0, py - 5 : py + 5, px - 5 : px + 5] = 28.0
            if sig["CD3"] == 1:
                img[1, py - 5 : py + 5, px - 5 : px + 5] = 24.0
            if sig["CD8"] == 1:
                img[2, py - 5 : py + 5, px - 5 : px + 5] = 22.0
            if sig["CD20"] == 1:
                img[3, py - 5 : py + 5, px - 5 : px + 5] = 25.0
            if sig["CK"] == 1:
                img[4, py - 5 : py + 5, px - 5 : px + 5] = 26.0

            rows.append(
                {
                    "ObjectNumber": obj_num,
                    "Image": s_name,
                    "Pos_X": float(px),
                    "Pos_Y": float(py),
                    "area": float(rng.uniform(90.0, 130.0)),
                    "perimeter": float(rng.uniform(34.0, 42.0)),
                    "major_axis_length": float(rng.uniform(11.0, 14.0)),
                    "minor_axis_length": float(rng.uniform(8.5, 11.0)),
                    "eccentricity": float(rng.uniform(0.25, 0.55)),
                    "DAPI_mean": float(rng.normal(28.0, 1.5)),
                    "CD3_mean": max(0.05, float(rng.normal(24.0 if sig["CD3"] == 1 else 0.4, 1.2))),
                    "CD8_mean": max(0.05, float(rng.normal(22.0 if sig["CD8"] == 1 else 0.4, 1.2))),
                    "CD20_mean": max(
                        0.05, float(rng.normal(25.0 if sig["CD20"] == 1 else 0.4, 1.2))
                    ),
                    "CK_mean": max(0.05, float(rng.normal(26.0 if sig["CK"] == 1 else 0.4, 1.2))),
                    "GROUP": ct,
                }
            )

        images[s_name] = img
        tifffile.imwrite(str(tmp_path / f"{s_name}_image.tiff"), img, photometric="minisblack")
        tifffile.imwrite(str(tmp_path / f"{s_name}_mask.tiff"), mask_2ch)

    alpha_img = images["Sample_Alpha"]
    fov_clims: Dict[str, Tuple[float, float]] = {}
    for idx, m in enumerate(markers):
        lo = float(np.percentile(alpha_img[idx], 1))
        hi = float(np.percentile(alpha_img[idx], 99.9))
        if lo >= hi:
            hi = lo + 1.0
        fov_clims[m] = (lo, hi)

    return pd.DataFrame(rows), prior, images, fov_clims


def _setup_r16_studio_session(
    tmp_path: Path,
    *,
    n_per_core: int = 48,
    include_large_hidden_slide: bool = False,
) -> Dict[str, Any]:
    """Create Viewer + Legend + Panel + Studio and run Stages 1-3."""
    df_cohort, prior, images, fov_clims = _build_r16_synthetic_cohort(tmp_path, n_per_core=n_per_core)
    markers = ["DAPI", "CD3", "CD8", "CD20", "CK"]
    custom_hex = {
        "DAPI": "#2979ff",
        "CD3": "#00e5ff",
        "CD8": "#ffd54f",
        "CD20": "#ff6d00",
        "CK": "#e53935",
    }

    viewer = napari.Viewer(show=False)
    state = ViewerAppState()
    state.features_df = df_cohort
    state.master_df = df_cohort.copy()
    state.current_mapped_df = df_cohort.copy()
    state.markers = list(markers)
    state.current_sample_name = "Sample_Alpha"
    state.channel_colors = dict(custom_hex)
    state.channel_contrast_limits = {m: list(fov_clims[m]) for m in markers}

    lw = ViewerLegendWidget(viewer)
    overlay = CanvasLegendOverlay(viewer)
    overlay.set_visible(True)
    combo_ref = QComboBox()
    combo_ref.addItems(["GROUP"])
    cw = SimpleNamespace(combo_ref=combo_ref, custom_legend=overlay)
    ctx = AppContext(viewer=viewer, state=state, control_widget=cw, legend_widget=lw)
    lw.ctx = ctx

    orig_slide_layers: Dict[str, Any] = {}
    alpha_img = images["Sample_Alpha"]
    for ch_i, m in enumerate(markers):
        rgb = list(mcolors.to_rgb(custom_hex[m]))
        cmap = Colormap(np.array([[0, 0, 0, 0], rgb + [1.0]], dtype=np.float32), name=f"s_{m}")
        if include_large_hidden_slide and ch_i == 0:
            plane_data: Any = da.zeros((14273, 2963), chunks=(1024, 1024), dtype=np.uint8)
        else:
            plane_data = alpha_img[ch_i]
        lyr = viewer.add_image(
            plane_data,
            name=m,
            colormap=cmap,
            contrast_limits=list(fov_clims[m]),
            blending="additive",
            visible=(m in ("DAPI", "CD3")),
            metadata={"sample_name": "Sample_Alpha", "marker": m, "layer_type": "channel"},
        )
        orig_slide_layers[m] = lyr
        lw.add_channel_row(lyr, m, custom_hex[m])

    panel = PhenotyperPanelWidget(ctx=ctx)
    panel.set_data(df=df_cohort, markers=markers)
    studio = panel.open_ensemble_studio_dialog(stage_index=0)
    studio._patch_provider.set_default_channel_names(markers)
    studio._patch_provider.set_external_folder(str(tmp_path))

    studio.prior_widget.set_prior(prior, all_markers=list(prior.columns))
    studio.spin_min_seeds.setValue(10)
    studio._on_run_stage1_clicked()
    studio.chk_outer_cv.setChecked(False)
    studio.combo_stage2_mode.setCurrentText("Fast Calibrated Preset")
    studio._on_run_stage2_clicked()
    studio.spin_agree_thresh.setValue(0.85)
    studio.spin_top2_margin.setValue(0.95)
    studio.chk_unanimous_relief.setChecked(False)
    studio._on_run_stage3_clicked()

    return {
        "viewer": viewer,
        "state": state,
        "lw": lw,
        "overlay": overlay,
        "ctx": ctx,
        "panel": panel,
        "studio": studio,
        "orig_slide_layers": orig_slide_layers,
        "fov_clims": fov_clims,
        "custom_hex": custom_hex,
        "markers": markers,
        "images": images,
        "df_cohort": df_cohort,
    }


def test_round16_synthetic_sparse_contrast_floor_unconditional():
    """Verify _compute_fov_contrast_limits enforces non-zero floor on sparse uint8 arrays."""
    sparse_uint8 = np.zeros((2, 200, 200), dtype=np.uint8)
    sparse_uint8[0, 50:150, 50:150] = 25
    sparse_uint8[1, 60:70, 60:70] = 12
    clims_synth = DiskBackedFOVPatchProvider._compute_fov_contrast_limits(sparse_uint8)
    assert clims_synth[1][1] >= 64.0


@pytest.mark.slow_regression
def test_round16_raw_unscaled_intensities_and_tma_contrast_floor(iris_test_dir: Path):
    """Verify exact raw pixel placement and non-zero tissue contrast floor on ES TMA."""
    cohort_xlsx = iris_test_dir / "AOneCytoNoOverlap.xlsx"
    channel_xlsx = iris_test_dir / "ES_TMA_BlockA_ChannelList.xlsx"
    img_folder = iris_test_dir / "A1_OnetoManyCytoNooverlap"
    if not (
        cohort_xlsx.is_file()
        and channel_xlsx.is_file()
        and (img_folder / "A1_r1c3_ALL_NM_image.tiff").is_file()
    ):
        pytest.skip("Read-only ES TMA cohort files not present in iris_test_dir")
    ch_df = pd.read_excel(channel_xlsx)
    markers = [str(m).strip() for m in ch_df["markers"].tolist() if str(m).strip()]
    assert len(markers) == 17

    df_all = pd.read_excel(cohort_xlsx)
    c3_rows = df_all[df_all["file"] == "A1_r1c3_ALL_NM"].reset_index(drop=True)
    assert len(c3_rows) > 100

    # 1. Verify _compute_fov_contrast_limits ignores zero padding on synthetic sparse TMA
    sparse_uint8 = np.zeros((2, 200, 200), dtype=np.uint8)
    sparse_uint8[0, 50:150, 50:150] = 25
    sparse_uint8[1, 60:70, 60:70] = 12  # noise floor inside sparse tissue
    clims_synth = DiskBackedFOVPatchProvider._compute_fov_contrast_limits(sparse_uint8)
    assert clims_synth[1][1] >= 64.0

    # 2. Real read-only A1_r1c3_ALL_NM_image.tiff contrast floor on sparse markers
    provider = DiskBackedFOVPatchProvider()
    provider.set_default_channel_names(markers)
    provider.set_external_folder(str(img_folder))

    fov_clims = provider.resolve_fov_contrast_limits("A1_r1c3_ALL_NM", markers)
    for sparse_m in ("CD56", "FoxP3", "CD3", "CD20"):
        lo, hi = fov_clims[sparse_m]
        assert hi > 26.0, f"{sparse_m} collapsed onto background noise: {(lo, hi)}"
        assert hi >= 64.0
        assert lo < hi

    # 3. Verify _place_channel_tile copies raw pixel values without per-core linear scaling
    cell_row = c3_rows.iloc[10]
    px = float(cell_row["voron_x"])
    py = float(cell_row["voron_y"])
    radius = 35
    bundle = provider.extract_patch_bundle(
        "A1_r1c3_ALL_NM",
        px,
        py,
        radius=radius,
        channel_names_hint=markers,
    )
    assert bundle is not None
    patch_chw = bundle["patch_chw"]
    side = 2 * radius + 1
    assert patch_chw.shape == (17, side, side)

    # Compare against raw pixels read directly from A1_r1c3_ALL_NM_image.tiff
    raw_tiff = tifffile.imread(str(img_folder / "A1_r1c3_ALL_NM_image.tiff"))
    cx, cy = int(round(px)), int(round(py))
    h, w = raw_tiff.shape[1], raw_tiff.shape[2]
    y0, y1 = max(0, cy - radius), min(h, cy + radius + 1)
    x0, x1 = max(0, cx - radius), min(w, cx + radius + 1)
    dy0 = y0 - (cy - radius)
    dx0 = x0 - (cx - radius)
    dy1 = dy0 + (y1 - y0)
    dx1 = dx0 + (x1 - x0)

    mosaic = np.zeros((side + 10, side + 10), dtype=np.float32)
    cd3_idx = markers.index("CD3")
    CanvasPatchGridController._place_channel_tile(mosaic, patch_chw[cd3_idx], 4, 4)
    placed_tile = mosaic[4 : 4 + side, 4 : 4 + side]
    expected_raw = np.zeros((side, side), dtype=np.float32)
    expected_raw[dy0:dy1, dx0:dx1] = raw_tiff[cd3_idx, y0:y1, x0:x1].astype(np.float32)
    assert np.array_equal(placed_tile, expected_raw)

    # Verify projecting across two cores via CanvasPatchGridController preserves raw intensities
    c4_rows = df_all[df_all["file"] == "A1_r1c4_ALL_NM"].reset_index(drop=True)
    batch_df = pd.DataFrame([c3_rows.iloc[10].to_dict(), c4_rows.iloc[10].to_dict()])
    viewer = napari.Viewer(show=False)
    state = ViewerAppState()
    state.markers = list(markers)
    ctx = AppContext(viewer=viewer, state=state)
    ctrl = CanvasPatchGridController(ctx=ctx, provider=provider)
    ctrl.radius = radius
    try:
        assert ctrl.project_grid(
            GRID_MODE_SELECTED_CLUSTER, batch_df, markers=markers, reset_camera=True
        )
        t0_y0, t0_x0, t0_y1, t0_x1 = ctrl.tiles[0]["bbox"]
        cd3_mosaic = np.asarray(ctrl._channel_layers["CD3"].data)
        assert np.array_equal(cd3_mosaic[t0_y0:t0_y1, t0_x0:t0_x1], expected_raw)
    finally:
        ctrl.exit_grid()
        viewer.close()


@pytest.mark.slow_regression
def test_round16_static_camera_lock_and_inplace_layer_reuse(qapp, tmp_path):
    """Verify mosaic framing ignores hidden 14273x2963 slide and stepping locks camera & layer ids."""
    env = _setup_r16_studio_session(tmp_path, n_per_core=72, include_large_hidden_slide=True)
    viewer = env["viewer"]
    panel = env["panel"]
    studio = env["studio"]
    ctrl = studio.canvas_grid_ctrl

    try:
        # Step 2: Selected Type Grid -> initial fit frames mosaic, NOT 14273 x 2963 hidden slide
        studio.show_stage_tab(1)
        studio.combo_stage2_canvas_mode.setCurrentText("Selected Type Grid")
        assert studio._on_stage2_show_canvas_clicked() is True
        qapp.processEvents()

        assert ctrl.is_active is True
        assert env["orig_slide_layers"]["DAPI"].visible is False
        ch_h, ch_w = ctrl._canvas_shape
        assert ch_h < 1000 and ch_w < 1000

        init_center = tuple(float(v) for v in viewer.camera.center[-2:])
        init_zoom = float(viewer.camera.zoom)
        assert init_center == pytest.approx((ch_h / 2.0, ch_w / 2.0), abs=1e-2)
        assert init_zoom > 0.3  # Would be ~0.04 if framed to 14273 x 2963 slide

        # Simulate user adjusting zoom slightly, then step Next / Prev in Step 2 Selected Type Grid
        user_zoom = init_zoom * 1.25
        user_center = (init_center[0] + 12.0, init_center[1] - 8.0)
        viewer.camera.center = user_center
        viewer.camera.zoom = user_zoom

        layer_ids_s2_grid = {m: id(lyr) for m, lyr in ctrl._channel_layers.items()}
        frame_id_s2 = id(ctrl._tile_frame_layer)
        tgt_id_s2 = id(ctrl._target_contour_layer)
        nb_id_s2 = id(ctrl._neighbor_contour_layer)

        assert studio.btn_stage2_next.isEnabled() is True
        assert studio.step_canvas_next() is True
        qapp.processEvents()
        assert tuple(float(v) for v in viewer.camera.center[-2:]) == pytest.approx(
            user_center, abs=1e-4
        )
        assert float(viewer.camera.zoom) == pytest.approx(user_zoom, abs=1e-4)
        assert {m: id(lyr) for m, lyr in ctrl._channel_layers.items()} == layer_ids_s2_grid
        assert id(ctrl._tile_frame_layer) == frame_id_s2
        assert id(ctrl._target_contour_layer) == tgt_id_s2
        assert id(ctrl._neighbor_contour_layer) == nb_id_s2

        assert studio.step_canvas_prev() is True
        qapp.processEvents()
        assert tuple(float(v) for v in viewer.camera.center[-2:]) == pytest.approx(
            user_center, abs=1e-4
        )
        assert float(viewer.camera.zoom) == pytest.approx(user_zoom, abs=1e-4)
        assert {m: id(lyr) for m, lyr in ctrl._channel_layers.items()} == layer_ids_s2_grid

        # Step 2: Marker Split stepping keeps camera & all channel+split layer id()s static
        studio.combo_stage2_canvas_mode.setCurrentText("Marker Split")
        qapp.processEvents()
        split_center = tuple(float(v) for v in viewer.camera.center[-2:])
        split_zoom = float(viewer.camera.zoom)
        s2_split_ch_ids = {m: id(lyr) for m, lyr in ctrl._channel_layers.items()}
        s2_split_sp_ids = {m: id(lyr) for m, lyr in ctrl._split_layers.items()}

        assert studio.step_canvas_next() is True
        qapp.processEvents()
        assert tuple(float(v) for v in viewer.camera.center[-2:]) == pytest.approx(
            split_center, abs=1e-4
        )
        assert float(viewer.camera.zoom) == pytest.approx(split_zoom, abs=1e-4)
        assert {m: id(lyr) for m, lyr in ctrl._channel_layers.items()} == s2_split_ch_ids
        assert {m: id(lyr) for m, lyr in ctrl._split_layers.items()} == s2_split_sp_ids

        assert studio.step_canvas_prev() is True
        qapp.processEvents()
        assert tuple(float(v) for v in viewer.camera.center[-2:]) == pytest.approx(
            split_center, abs=1e-4
        )
        assert float(viewer.camera.zoom) == pytest.approx(split_zoom, abs=1e-4)

        # Step 4: Expression Clusters intra-cluster paging (Selected Cluster) & Marker Split
        studio.show_stage_tab(3)
        studio.combo_queue_mode.setCurrentText("Expression Clusters")
        studio.combo_review_status.setCurrentText("Pending LOW")
        studio._cluster_member_page_size = 4  # Force >= 2 intra-cluster pages on any cluster
        qapp.processEvents()

        # Select a cluster with > 4 members
        target_row = next(
            (i for i, mc in enumerate(studio._displayed_clusters) if mc.n_cells > 4), 0
        )
        studio.table_review_queue.selectRow(target_row)
        studio.table_review_queue.setCurrentCell(target_row, 0)
        qapp.processEvents()

        assert studio.show_on_iris_canvas(GRID_MODE_SELECTED_CLUSTER) is True
        qapp.processEvents()
        s4_center = (
            float(viewer.camera.center[-2]) + 5.0,
            float(viewer.camera.center[-1]) - 5.0,
        )
        s4_zoom = float(viewer.camera.zoom) * 1.15
        viewer.camera.center = s4_center
        viewer.camera.zoom = s4_zoom

        s4_ch_ids = {m: id(lyr) for m, lyr in ctrl._channel_layers.items()}
        s4_frame_id = id(ctrl._tile_frame_layer)

        assert studio.step_canvas_next() is True
        qapp.processEvents()
        assert "Pg 2/" in studio.lbl_stage4_canvas_nav.text()
        assert tuple(float(v) for v in viewer.camera.center[-2:]) == pytest.approx(
            s4_center, abs=1e-4
        )
        assert float(viewer.camera.zoom) == pytest.approx(s4_zoom, abs=1e-4)
        assert {m: id(lyr) for m, lyr in ctrl._channel_layers.items()} == s4_ch_ids
        assert id(ctrl._tile_frame_layer) == s4_frame_id

        assert studio.step_canvas_prev() is True
        qapp.processEvents()
        assert "Pg 1/" in studio.lbl_stage4_canvas_nav.text()
        assert tuple(float(v) for v in viewer.camera.center[-2:]) == pytest.approx(
            s4_center, abs=1e-4
        )
        assert float(viewer.camera.zoom) == pytest.approx(s4_zoom, abs=1e-4)
        assert {m: id(lyr) for m, lyr in ctrl._channel_layers.items()} == s4_ch_ids

        # Step 4: Marker Split stepping keeps camera & layer id()s static
        assert studio.show_on_iris_canvas(GRID_MODE_MARKER_SPLIT) is True
        qapp.processEvents()
        s4_sp_center = tuple(float(v) for v in viewer.camera.center[-2:])
        s4_sp_zoom = float(viewer.camera.zoom)
        s4_sp_ch_ids = {m: id(lyr) for m, lyr in ctrl._channel_layers.items()}
        s4_sp_sp_ids = {m: id(lyr) for m, lyr in ctrl._split_layers.items()}

        assert studio.step_canvas_next() is True
        qapp.processEvents()
        assert tuple(float(v) for v in viewer.camera.center[-2:]) == pytest.approx(
            s4_sp_center, abs=1e-4
        )
        assert float(viewer.camera.zoom) == pytest.approx(s4_sp_zoom, abs=1e-4)
        assert {m: id(lyr) for m, lyr in ctrl._channel_layers.items()} == s4_sp_ch_ids
        assert {m: id(lyr) for m, lyr in ctrl._split_layers.items()} == s4_sp_sp_ids

        assert studio.step_canvas_prev() is True
        qapp.processEvents()
        assert tuple(float(v) for v in viewer.camera.center[-2:]) == pytest.approx(
            s4_sp_center, abs=1e-4
        )
        assert float(viewer.camera.zoom) == pytest.approx(s4_sp_zoom, abs=1e-4)
    finally:
        studio.close()
        panel.close()
        viewer.close()
        qapp.processEvents()


# 2c. White #FFFFFF Border, Shift+Click Outlier Split & Independent Widths


@pytest.mark.slow_regression
def test_round16_white_border_multi_tile_outlier_split_and_dual_widths(qapp, tmp_path):
    """Verify #FFFFFF active frame, #FFD54F Shift+Click multi-select, outlier split, and widths."""
    env = _setup_r16_studio_session(tmp_path, n_per_core=48)
    viewer = env["viewer"]
    panel = env["panel"]
    studio = env["studio"]
    ctrl = studio.canvas_grid_ctrl

    try:
        studio.show_stage_tab(3)
        studio.combo_queue_mode.setCurrentText("Expression Clusters")
        studio.combo_review_status.setCurrentText("Pending LOW")
        qapp.processEvents()

        target_row = next(
            (i for i, mc in enumerate(studio._displayed_clusters) if mc.n_cells >= 4), 0
        )
        studio.table_review_queue.selectRow(target_row)
        studio.table_review_queue.setCurrentCell(target_row, 0)
        qapp.processEvents()

        mc = studio._displayed_clusters[target_row]
        assert studio.show_on_iris_canvas(GRID_MODE_SELECTED_CLUSTER) is True
        qapp.processEvents()
        assert len(ctrl.tiles) >= 4

        # Primary selected border is #ffffff (2.6) and unselected is #3c4352 (1.0)
        colors, widths = ctrl._compute_frame_styles()
        assert colors[0].lower() == "#ffffff"
        assert widths[0] == pytest.approx(2.6)
        assert colors[1].lower() == "#3c4352"
        edge_hexes = [mcolors.to_hex(c).lower() for c in ctrl._tile_frame_layer.edge_color]
        assert edge_hexes[0] == "#ffffff"
        assert edge_hexes[1] == "#3c4352"

        # Shift+Click tile 1 + toggle_multi tile 2 -> #ffd54f (2.2) secondary highlight
        t1_y0, t1_x0, t1_y1, t1_x1 = ctrl.tiles[1]["bbox"]
        shift_event = SimpleNamespace(modifiers=["Shift"])
        ctrl._on_viewer_mouse_click(shift_event, 0.5 * (t1_y0 + t1_y1), 0.5 * (t1_x0 + t1_x1))
        ctrl.select_tile_index(2, toggle_multi=True)
        qapp.processEvents()

        assert set(ctrl.selected_tile_indices) == {0, 1, 2}
        colors_m, widths_m = ctrl._compute_frame_styles()
        assert colors_m[0].lower() == "#ffffff"
        assert colors_m[1].lower() == "#ccaa44"
        assert colors_m[2].lower() == "#ccaa44"
        assert widths_m[1] == pytest.approx(2.2)
        if len(colors_m) > 3:
            assert colors_m[3].lower() == "#3c4352"
        edge_hexes_m = [mcolors.to_hex(c).lower() for c in ctrl._tile_frame_layer.edge_color]
        assert edge_hexes_m[0] == "#ffffff"
        assert edge_hexes_m[1] == "#ccaa44"
        assert edge_hexes_m[2] == "#ccaa44"
        assert studio.chk_apply_selected_tiles_only.isChecked() is True

        # Adjudicate Selected Tiles Only -> ONLY tiles 0, 1, 2 become reviewed; rest stay pending
        selected_df_idxs = [ctrl.tiles[i]["row"]["_studio_df_idx"] for i in (0, 1, 2)]
        remaining_df_idxs = [
            idx for idx in mc.member_df_indices if idx not in set(selected_df_idxs)
        ]
        assert len(remaining_df_idxs) >= 1

        n_adj = studio.adjudicate_from_dock("custom", "Outlier_Split_Subset")
        qapp.processEvents()
        assert n_adj == 3
        assert (
            studio.df_working.loc[selected_df_idxs, "human_label"] == "Outlier_Split_Subset"
        ).all()
        assert (studio.df_working.loc[selected_df_idxs, "review_status"] == "reviewed").all()
        assert (studio.df_working.loc[remaining_df_idxs, "review_status"] != "reviewed").all()
        assert studio.chk_apply_selected_tiles_only.isChecked() is False
        assert len(ctrl.selected_tile_indices) <= 1

        # Independent Target W & Neighbor W (neighbor_width=0 hides neighbor contours)
        studio.set_dual_contour_widths(4.5, 2.0)
        qapp.processEvents()
        assert ctrl._target_contour_layer.visible is True
        assert np.allclose(ctrl._target_contour_layer.edge_width, 4.5)
        if len(ctrl._neighbor_contour_layer.data) > 0:
            assert ctrl._neighbor_contour_layer.visible is True
            assert np.allclose(ctrl._neighbor_contour_layer.edge_width, 2.0)

        studio.set_dual_contour_widths(3.5, 0.0)
        qapp.processEvents()
        assert ctrl._target_contour_layer.visible is True
        assert np.allclose(ctrl._target_contour_layer.edge_width, 3.5)
        assert ctrl._neighbor_contour_layer.visible is False
    finally:
        studio.close()
        panel.close()
        viewer.close()
        qapp.processEvents()


# 2d. Two-Way Channel Parameter Sync + Legend Single-Click


@pytest.mark.slow_regression
def test_round16_two_way_channel_sync_and_legend_single_click(qapp, tmp_path):
    """Verify two-way sync across channel/split/tuning/slide layers and Legend single-click."""
    env = _setup_r16_studio_session(tmp_path, n_per_core=48)
    viewer = env["viewer"]
    lw = env["lw"]
    state = env["state"]
    panel = env["panel"]
    studio = env["studio"]
    ctrl = studio.canvas_grid_ctrl
    orig_slides = env["orig_slide_layers"]

    try:
        studio.show_stage_tab(3)
        studio.combo_queue_mode.setCurrentText("Expression Clusters")
        studio.combo_review_status.setCurrentText("Pending LOW")
        qapp.processEvents()

        assert studio.show_on_iris_canvas(GRID_MODE_MARKER_SPLIT) is True
        qapp.processEvents()

        # Direction 1: Inline Studio Step 4 Channel Tuning controls -> _channel_layers, _split_layers,
        # whole-slide layers, persistent_settings, and Step 2 inline tuning widgets
        studio.combo_s4_tune_channel.setCurrentText("CD3")
        studio.spin_s4_opacity.setValue(0.60)
        studio.spin_s4_gamma.setValue(1.50)
        studio.spin_s4_clim_lo.setValue(1.5)
        studio.spin_s4_clim_hi.setValue(18.0)
        studio.combo_s4_blending.setCurrentText("translucent")
        studio.combo_s4_interp.setCurrentText("linear")
        qapp.processEvents()

        for lyr in (ctrl._channel_layers["CD3"], ctrl._split_layers["CD3"], orig_slides["CD3"]):
            assert float(lyr.opacity) == pytest.approx(0.60, abs=1e-4)
            assert float(lyr.gamma) == pytest.approx(1.50, abs=1e-4)
            assert list(lyr.contrast_limits) == pytest.approx([1.5, 18.0], abs=1e-4)
            assert str(lyr.blending) == "translucent"
            assert str(lyr.interpolation2d) == "linear"

        ps_cd3 = state.persistent_settings["CD3"]
        assert float(ps_cd3["opacity"]) == pytest.approx(0.60, abs=1e-4)
        assert float(ps_cd3["gamma"]) == pytest.approx(1.50, abs=1e-4)
        assert list(ps_cd3["contrast_limits"]) == pytest.approx([1.5, 18.0], abs=1e-4)
        assert ps_cd3["blending"] == "translucent"
        assert ps_cd3["interpolation2d"] == "linear"

        assert studio.combo_s2_tune_channel.currentText() == "CD3"
        assert float(studio.spin_s2_opacity.value()) == pytest.approx(0.60, abs=1e-4)
        assert float(studio.spin_s2_gamma.value()) == pytest.approx(1.50, abs=1e-4)

        # Direction 2: Mutate Napari _split_layers["CD3"] directly -> syncs back everywhere
        sp_cd3 = ctrl._split_layers["CD3"]
        sp_cd3.opacity = 0.42
        sp_cd3.gamma = 0.85
        sp_cd3.contrast_limits = [2.5, 22.0]
        sp_cd3.blending = "additive"
        sp_cd3.interpolation2d = "cubic"
        qapp.processEvents()

        for lyr in (ctrl._channel_layers["CD3"], orig_slides["CD3"]):
            assert float(lyr.opacity) == pytest.approx(0.42, abs=1e-4)
            assert float(lyr.gamma) == pytest.approx(0.85, abs=1e-4)
            assert list(lyr.contrast_limits) == pytest.approx([2.5, 22.0], abs=1e-4)
            assert str(lyr.blending) == "additive"
            assert str(lyr.interpolation2d) == "cubic"
        assert float(studio.spin_s4_opacity.value()) == pytest.approx(0.42, abs=1e-4)
        assert float(studio.spin_s4_gamma.value()) == pytest.approx(0.85, abs=1e-4)
        assert float(studio.spin_s4_clim_lo.value()) == pytest.approx(2.5, abs=1e-4)
        assert float(studio.spin_s4_clim_hi.value()) == pytest.approx(22.0, abs=1e-4)
        assert studio.combo_s4_blending.currentText() == "additive"
        assert studio.combo_s4_interp.currentText() == "cubic"

        # Direction 3: Mutate Napari _channel_layers["CD8"] directly -> syncs to split & slide
        ch_cd8 = ctrl._channel_layers["CD8"]
        ch_cd8.opacity = 0.75
        ch_cd8.gamma = 1.25
        ch_cd8.contrast_limits = [1.0, 19.5]
        ch_cd8.blending = "translucent_no_depth"
        ch_cd8.interpolation2d = "linear"
        qapp.processEvents()

        for lyr in (ctrl._split_layers["CD8"], orig_slides["CD8"]):
            assert float(lyr.opacity) == pytest.approx(0.75, abs=1e-4)
            assert float(lyr.gamma) == pytest.approx(1.25, abs=1e-4)
            assert list(lyr.contrast_limits) == pytest.approx([1.0, 19.5], abs=1e-4)
            assert str(lyr.blending) == "translucent_no_depth"
            assert str(lyr.interpolation2d) == "linear"

        # Single-clicking ViewerLegendRow emits layerSelected and activates grid layer
        selected_names: List[str] = []
        lw.layerSelected.connect(selected_names.append)
        cd20_row = lw._channel_row_mirrors["CD20"][0]
        QTest.mouseClick(cd20_row.label, Qt.LeftButton)
        qapp.processEvents()

        assert "CD20" in selected_names
        assert viewer.layers.selection.active is ctrl._channel_layers["CD20"]

        # Exit grid preserves tuned non-visibility parameters on slide layers
        assert studio.exit_iris_canvas_grid() is True
        qapp.processEvents()
        assert float(orig_slides["CD3"].opacity) == pytest.approx(0.42, abs=1e-4)
        assert float(orig_slides["CD8"].opacity) == pytest.approx(0.75, abs=1e-4)
    finally:
        studio.close()
        panel.close()
        viewer.close()
        qapp.processEvents()


def test_round16_canvas_grid_tile_header_sanitization():
    """Verify CanvasPatchGridController tile headers strip internal prefixes and show counts."""
    tile_row = {
        "cell_id": 1234,
        "top2_candidates": "CD8+ T cells (54%) vs CD4+ T cells (39%)",
        "_studio_cluster_id": "Bio-001",
        "_studio_cluster_n_cells": 16,
    }
    hdr_sel = CanvasPatchGridController._format_tile_header(tile_row, GRID_MODE_SELECTED_CLUSTER)
    hdr_all = CanvasPatchGridController._format_tile_header(tile_row, GRID_MODE_ALL_CLUSTERS)
    assert hdr_sel == "CD8+ T cells (54%) / CD4+ T cells (39%)"
    assert hdr_all == "001: CD8+ T cells (54%) / CD4+ T cells (39%) [n=16]"
    assert not re.search(r"\bC\d{3,}\b", hdr_sel)
    assert not re.search(r"\bC\d{3,}\b", hdr_all)


@pytest.mark.slow_regression
def test_round16_docked_panel_sync_fit_widths_stepping_and_bio_labels(qapp, tmp_path):
    """Verify Fit Grid, Target W, Neighbor W, Prev/Next stepping, and sanitized labels in panel.py."""
    env = _setup_r16_studio_session(tmp_path, n_per_core=72)
    viewer = env["viewer"]
    panel = env["panel"]
    studio = env["studio"]
    ctrl = studio.canvas_grid_ctrl

    try:
        studio.show_stage_tab(3)
        studio.combo_queue_mode.setCurrentText("Expression Clusters")
        studio.combo_review_status.setCurrentText("Pending LOW")
        studio._cluster_member_page_size = 4
        qapp.processEvents()

        # Sanitized biological Top-2 label in docked panel (no MC-xxx or Cxxxx)
        lbl_txt = panel.lbl_dock_review_target.text()
        assert lbl_txt and lbl_txt != "No active review queue"
        assert not re.search(r"\bMC-\d+\b", lbl_txt)
        assert not re.search(r"\bC\d{3,}\b", lbl_txt)

        # Inactive grid: < Prev / Next > steps review queue row
        assert ctrl.is_active is False
        assert panel.btn_hitl_dock_fit_grid.isEnabled() is False
        assert studio.table_review_queue.currentRow() == 0
        panel.btn_dock_next.click()
        qapp.processEvents()
        assert studio.table_review_queue.currentRow() == 1
        panel.btn_dock_prev.click()
        qapp.processEvents()
        assert studio.table_review_queue.currentRow() == 0

        # Show grid in Selected Cluster mode -> Fit Grid enabled, Prev/Next step canvas pages
        panel.combo_dock_grid_mode.setCurrentText(GRID_MODE_SELECTED_CLUSTER)
        panel.btn_dock_show_grid.click()
        qapp.processEvents()
        assert ctrl.is_active is True
        assert panel.btn_hitl_dock_fit_grid.isEnabled() is True

        # Pan/zoom away, then click docked Fit Grid -> restores mosaic fit
        expected_center = tuple(float(v) for v in viewer.camera.center)
        expected_zoom = float(viewer.camera.zoom)
        viewer.camera.center = (expected_center[0] + 150.0, expected_center[1] + 150.0)
        viewer.camera.zoom = expected_zoom * 0.35
        panel.btn_hitl_dock_fit_grid.click()
        qapp.processEvents()
        assert tuple(float(v) for v in viewer.camera.center[-2:]) == pytest.approx(
            expected_center[-2:], abs=1e-2
        )
        assert float(viewer.camera.zoom) == pytest.approx(expected_zoom, abs=1e-3)

        # Docked Target W / Neighbor W sync two-way with Studio & Shapes layers
        panel.spin_hitl_dock_target_w.setValue(4.0)
        panel.spin_hitl_dock_neighbor_w.setValue(0.0)
        qapp.processEvents()
        assert float(studio.spin_target_contour_width.value()) == pytest.approx(4.0)
        assert float(studio.spin_neighbor_contour_width.value()) == pytest.approx(0.0)
        assert ctrl._target_contour_layer.visible is True
        assert np.allclose(ctrl._target_contour_layer.edge_width, 4.0)
        assert ctrl._neighbor_contour_layer.visible is False

        # Reverse sync via reviewStateChanged
        studio.set_dual_contour_widths(2.5, 1.5)
        qapp.processEvents()
        assert float(panel.spin_hitl_dock_target_w.value()) == pytest.approx(2.5)
        assert float(panel.spin_hitl_dock_neighbor_w.value()) == pytest.approx(1.5)

        # Active grid: docked Next > / < Prev steps intra-cluster canvas page
        target_row = next(
            (i for i, mc in enumerate(studio._displayed_clusters) if mc.n_cells > 4), 0
        )
        studio.table_review_queue.selectRow(target_row)
        studio.table_review_queue.setCurrentCell(target_row, 0)
        qapp.processEvents()

        assert "Pg 1/" in panel.lbl_dock_review_target.text()
        panel.btn_dock_next.click()
        qapp.processEvents()
        assert "Pg 2/" in panel.lbl_dock_review_target.text()
        panel.btn_dock_prev.click()
        qapp.processEvents()
        assert "Pg 1/" in panel.lbl_dock_review_target.text()

        # Verify reviewStateChanged directly strips legacy MC-xxx / Cxxxx if emitted
        studio.reviewStateChanged.emit(
            {
                "has_queue": True,
                "grid_active": True,
                "display_name": "CD3+ CD8+ | TypeA (55%) / TypeB (45%)",
                "top2_summary": "TypeA (55%) / TypeB (45%)",
                "target_summary": "MC-007: C1234 | TypeA (55%)",
                "canvas_nav_text": "Bio-001 Pg 1/2 (16 cells)",
                "target_contour_width": 3.0,
                "neighbor_contour_width": 1.0,
            }
        )
        qapp.processEvents()
        lbl_sanitized = panel.lbl_dock_review_target.text()
        assert "CD3+ CD8+" in lbl_sanitized
        assert "TypeA (55%) / TypeB (45%)" in lbl_sanitized
        assert not re.search(r"\bMC-\d+\b", lbl_sanitized)
        assert not re.search(r"\bC\d{3,}\b", lbl_sanitized)
    finally:
        studio.close()
        panel.close()
        viewer.close()
        qapp.processEvents()


def _build_synthetic_round17_cohort(
    tmp_path: Path,
    *,
    n_per_core: int = 64,
    seed: int = 2027,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, np.ndarray], Dict[str, Tuple[float, float]]]:
    """Create a 2-sample synthetic cohort with 2-plane masks and 4 cell types."""
    rng = np.random.default_rng(seed)
    markers = ["DAPI", "TRITC", "CD3", "CD4", "CD8", "CD20", "CK"]
    prior = pd.DataFrame(
        {
            "CD3": [1.0, 1.0, 0.0, 0.0],
            "CD4": [1.0, 0.0, 0.0, 0.0],
            "CD8": [0.0, 1.0, 0.0, 0.0],
            "CD20": [0.0, 0.0, 1.0, 0.0],
            "CK": [0.0, 0.0, 0.0, 1.0],
        },
        index=pd.Index(
            ["CD4+ T cells", "CD8+ T cells", "B cells", "Epithelial cells"],
            name="CellTypes",
        ),
    )
    cts = list(prior.index)

    rows: List[Dict[str, Any]] = []
    images: Dict[str, np.ndarray] = {}

    for s_name in ("Sample_Alpha", "Sample_Beta"):
        img = rng.uniform(0.05, 0.25, size=(len(markers), 180, 180)).astype(np.float32)
        mask_2ch = np.zeros((2, 180, 180), dtype=np.int32)

        for obj_num in range(1, n_per_core + 1):
            ct = cts[(obj_num - 1) % len(cts)]
            sig = prior.loc[ct]
            slot = (obj_num - 1) % 16
            px = int(20 + (slot % 4) * 40)
            py = int(20 + (slot // 4) * 40)

            mask_2ch[0, py - 4 : py + 4, px - 4 : px + 4] = obj_num
            mask_2ch[1, py - 8 : py + 8, px - 8 : px + 8] = obj_num
            mask_2ch[1, py - 4 : py + 4, px - 4 : px + 4] = 0

            img[0, py - 6 : py + 6, px - 6 : px + 6] = 30.0
            if sig["CD3"] == 1:
                img[2, py - 6 : py + 6, px - 6 : px + 6] = 24.0
            if sig["CD4"] == 1:
                img[3, py - 6 : py + 6, px - 6 : px + 6] = 23.0
            if sig["CD8"] == 1:
                img[4, py - 6 : py + 6, px - 6 : px + 6] = 22.0
            if sig["CD20"] == 1:
                img[5, py - 6 : py + 6, px - 6 : px + 6] = 25.0
            if sig["CK"] == 1:
                img[6, py - 6 : py + 6, px - 6 : px + 6] = 26.0

            rows.append(
                {
                    "ObjectNumber": obj_num,
                    "Image": s_name,
                    "Pos_X": float(px),
                    "Pos_Y": float(py),
                    "area": float(rng.uniform(90.0, 130.0)),
                    "perimeter": float(rng.uniform(34.0, 42.0)),
                    "major_axis_length": float(rng.uniform(11.0, 14.0)),
                    "minor_axis_length": float(rng.uniform(8.5, 11.0)),
                    "eccentricity": float(rng.uniform(0.25, 0.55)),
                    "DAPI_mean": float(rng.normal(35.0, 1.5)),
                    "TRITC_mean": float(rng.normal(0.5, 0.1)),
                    "CD3_mean": max(
                        0.05, float(rng.normal(24.0 if sig["CD3"] == 1 else 0.4, 1.2))
                    ),
                    "CD4_mean": max(
                        0.05, float(rng.normal(23.0 if sig["CD4"] == 1 else 0.4, 1.2))
                    ),
                    "CD8_mean": max(
                        0.05, float(rng.normal(22.0 if sig["CD8"] == 1 else 0.4, 1.2))
                    ),
                    "CD20_mean": max(
                        0.05, float(rng.normal(25.0 if sig["CD20"] == 1 else 0.4, 1.2))
                    ),
                    "CK_mean": max(
                        0.05, float(rng.normal(26.0 if sig["CK"] == 1 else 0.4, 1.2))
                    ),
                    "GROUP": ct,
                }
            )

        images[s_name] = img
        tifffile.imwrite(str(tmp_path / f"{s_name}_image.tiff"), img, photometric="minisblack")
        tifffile.imwrite(str(tmp_path / f"{s_name}_mask.tiff"), mask_2ch)

    alpha_img = images["Sample_Alpha"]
    fov_clims: Dict[str, Tuple[float, float]] = {}
    for idx, m in enumerate(markers):
        lo = float(np.percentile(alpha_img[idx], 1))
        hi = float(np.percentile(alpha_img[idx], 99.9))
        if lo >= hi:
            hi = lo + 1.0
        fov_clims[m] = (lo, hi)

    return pd.DataFrame(rows), prior, images, fov_clims


def _teardown_round17_studio(env: Dict[str, Any], qapp: Any = None) -> None:
    """Close and schedule deletion for all Qt widgets created by ``_setup_round17_studio``."""
    studio = env.get("studio")
    ctrl = getattr(studio, "canvas_grid_ctrl", None) if studio is not None else None
    if ctrl is not None:
        try:
            ctrl.exit_grid()
        except Exception:
            pass
        hud = getattr(ctrl, "hud", None)
        if hud is not None:
            try:
                hud.close()
                hud.deleteLater()
            except Exception:
                pass
    for key in ("studio", "panel", "lw", "overlay", "combo_ref"):
        widget = env.get(key)
        if widget is not None:
            try:
                widget.close()
                widget.deleteLater()
            except Exception:
                pass
    viewer = env.get("viewer")
    if viewer is not None:
        try:
            viewer.close()
        except Exception:
            pass
    eff_qapp = qapp if qapp is not None else QApplication.instance()
    if eff_qapp is not None:
        eff_qapp.processEvents()


def _setup_round17_studio(
    tmp_path: Path,
    *,
    n_per_core: int = 64,
) -> Dict[str, Any]:
    """Create Viewer + Legend + Panel + Studio and run Stages 1-3 with plenty of LOW cells."""
    df_cohort, prior, images, fov_clims = _build_synthetic_round17_cohort(
        tmp_path, n_per_core=n_per_core
    )
    markers = ["DAPI", "TRITC", "CD3", "CD4", "CD8", "CD20", "CK"]
    custom_hex = {
        "DAPI": "#2979ff",
        "TRITC": "#9e9e9e",
        "CD3": "#00e5ff",
        "CD4": "#ab47bc",
        "CD8": "#ffd54f",
        "CD20": "#ff6d00",
        "CK": "#e53935",
    }

    env: Dict[str, Any] = {}
    try:
        viewer = napari.Viewer(show=False)
        env["viewer"] = viewer
        state = ViewerAppState()
        state.features_df = df_cohort
        state.master_df = df_cohort.copy()
        state.current_mapped_df = df_cohort.copy()
        state.markers = list(markers)
        state.current_sample_name = "Sample_Alpha"
        state.channel_colors = dict(custom_hex)
        state.channel_contrast_limits = {m: list(fov_clims[m]) for m in markers}

        lw = ViewerLegendWidget(viewer)
        env["lw"] = lw
        overlay = CanvasLegendOverlay(viewer)
        env["overlay"] = overlay
        overlay.set_visible(True)
        combo_ref = QComboBox()
        env["combo_ref"] = combo_ref
        combo_ref.addItems(["GROUP"])
        cw = SimpleNamespace(combo_ref=combo_ref, custom_legend=overlay)
        ctx = AppContext(viewer=viewer, state=state, control_widget=cw, legend_widget=lw)
        lw.ctx = ctx

        alpha_img = images["Sample_Alpha"]
        for ch_i, m in enumerate(markers):
            rgb = list(mcolors.to_rgb(custom_hex[m]))
            cmap = Colormap(
                np.array([[0, 0, 0, 0], rgb + [1.0]], dtype=np.float32), name=f"r17_{m}"
            )
            lyr = viewer.add_image(
                alpha_img[ch_i],
                name=m,
                colormap=cmap,
                contrast_limits=list(fov_clims[m]),
                blending="additive",
                visible=(m in ("DAPI", "CD3")),
                metadata={"sample_name": "Sample_Alpha", "marker": m, "layer_type": "channel"},
            )
            lw.add_channel_row(lyr, m, custom_hex[m])

        panel = PhenotyperPanelWidget(ctx=ctx)
        env["panel"] = panel
        panel.set_data(df=df_cohort, markers=markers)
        studio = panel.open_ensemble_studio_dialog(stage_index=0)
        env["studio"] = studio
        studio._patch_provider.set_default_channel_names(markers)
        studio._patch_provider.set_external_folder(str(tmp_path))

        studio.prior_widget.set_prior(prior, all_markers=list(prior.columns))
        studio.spin_min_seeds.setValue(10)
        studio._on_run_stage1_clicked()
        studio.chk_outer_cv.setChecked(False)
        studio.combo_stage2_mode.setCurrentText("Fast Calibrated Preset")
        studio._on_run_stage2_clicked()
        studio.spin_agree_thresh.setValue(0.85)
        studio.spin_top2_margin.setValue(0.95)
        studio.chk_unanimous_relief.setChecked(False)
        studio._on_run_stage3_clicked()

        env.update(
            {
                "state": state,
                "ctx": ctx,
                "prior": prior,
                "markers": markers,
            }
        )
        return env
    except Exception:
        _teardown_round17_studio(env)
        raise


def test_round17_split_compartment_masks_and_contour_styles_unit():
    """Verify 3D/2D/Dask compartment splitting and Solid/Dashed/Dotted/Hidden styling."""
    mask_2ch = np.zeros((2, 48, 48), dtype=np.int32)
    mask_2ch[0, 18:30, 18:30] = 7
    mask_2ch[1, 12:36, 12:36] = 7
    mask_2ch[1, 18:30, 18:30] = 0

    wc, nuc, has_nuc = split_compartment_masks(mask_2ch)
    assert has_nuc is True
    assert wc is not None and nuc is not None
    assert wc.shape == (48, 48) and nuc.shape == (48, 48)
    assert int(wc[24, 24]) == 7
    assert int(nuc[24, 24]) == 7
    assert int(nuc[14, 14]) == 0
    assert int(wc[14, 14]) == 7

    wc_hwc, nuc_hwc, has_hwc = split_compartment_masks(np.moveaxis(mask_2ch, 0, -1))
    assert has_hwc is True
    assert np.array_equal(wc, wc_hwc)
    assert np.array_equal(nuc, nuc_hwc)

    wc_da, nuc_da, has_da = split_compartment_masks(da.from_array(mask_2ch, chunks=(1, 24, 24)))
    assert has_da is True
    assert np.array_equal(wc, wc_da)
    assert np.array_equal(nuc, nuc_da)

    wc_2d, nuc_2d, has_2d = split_compartment_masks(wc)
    assert has_2d is False
    assert nuc_2d is None
    assert np.array_equal(wc_2d, wc)

    assert split_compartment_masks(None) == (None, None, False)

    square = np.array(
        [[10.0, 10.0], [10.0, 30.0], [30.0, 30.0], [30.0, 10.0], [10.0, 10.0]],
        dtype=np.float32,
    )
    solid = style_contour_polylines([square], "Solid")
    dashed = style_contour_polylines([square], "Dashed")
    dotted = style_contour_polylines([square], "Dotted")
    hidden = style_contour_polylines([square], "Hidden")
    assert len(solid) == 1
    assert len(dashed) > 4
    assert len(dotted) > len(dashed)
    assert hidden == []


@pytest.mark.slow_regression
def test_round17_real_tma_dual_nuclear_cyto_contours_and_inplace_styles(qapp, iris_test_dir: Path):
    """Verify dual Nuclear (Solid) + Cytoplasm (Dashed) contours on read-only ES TMA."""
    cohort_xlsx = iris_test_dir / "AOneCytoNoOverlap.xlsx"
    channel_xlsx = iris_test_dir / "ES_TMA_BlockA_ChannelList.xlsx"
    img_folder = iris_test_dir / "A1_OnetoManyCytoNooverlap"
    if not (
        cohort_xlsx.is_file()
        and channel_xlsx.is_file()
        and (img_folder / "A1_r1c3_ALL_NM_image.tiff").is_file()
        and (img_folder / "A1_r1c3_ALL_NM_mask.tiff").is_file()
    ):
        pytest.skip("Read-only ES TMA cohort files not present in iris_test_dir")
    ch_df = pd.read_excel(channel_xlsx)
    markers = [str(m).strip() for m in ch_df["markers"].tolist() if str(m).strip()]
    df_all = pd.read_excel(cohort_xlsx)
    c3_rows = df_all[df_all["file"] == "A1_r1c3_ALL_NM"].reset_index(drop=True)
    assert len(c3_rows) > 100

    # Read-only load of (2, H, W) A1_r1c3_ALL_NM_mask.tiff
    mask_path = img_folder / "A1_r1c3_ALL_NM_mask.tiff"
    raw_mask = tifffile.imread(str(mask_path))
    assert raw_mask.ndim == 3 and raw_mask.shape[0] == 2
    whole_cell, nuclear, has_nuc = split_compartment_masks(raw_mask)
    assert has_nuc is True
    assert whole_cell is not None and nuclear is not None
    assert whole_cell.shape == nuclear.shape == raw_mask.shape[1:]
    assert np.array_equal(nuclear, raw_mask[0])

    provider = DiskBackedFOVPatchProvider()
    provider.set_default_channel_names(markers)
    provider.set_external_folder(str(img_folder))

    row0 = c3_rows.iloc[0]
    bundle = provider.extract_patch_bundle(
        "A1_r1c3_ALL_NM",
        float(row0["voron_x"]),
        float(row0["voron_y"]),
        radius=45,
        channel_names_hint=markers,
    )
    assert bundle is not None
    assert bundle["has_nuclear_mask"] is True
    assert len(bundle["target_nuclear_polylines"]) >= 1
    assert len(bundle["target_cyto_polylines"]) >= 1

    batch_df = c3_rows.head(4).copy().reset_index(drop=True)
    viewer = napari.Viewer(show=False)
    state = ViewerAppState()
    state.features_df = batch_df
    state.master_df = batch_df.copy()
    state.markers = list(markers)
    state.current_sample_name = "A1_r1c3_ALL_NM"
    ctx = AppContext(viewer=viewer, state=state)

    studio = HITLEnsembleStudioDialog(df=batch_df, ctx=ctx)
    studio._patch_provider = provider
    studio.canvas_grid_ctrl.set_provider(provider)
    ctrl = studio.canvas_grid_ctrl
    try:
        assert ctrl.nuclear_contour_style == "Solid"
        assert ctrl.cyto_contour_style == "Dashed"
        assert studio.combo_nuclear_style.currentText() == "Solid"
        assert studio.combo_cyto_style.currentText() == "Dashed"

        assert ctrl.project_grid(
            GRID_MODE_SELECTED_CLUSTER,
            batch_df,
            markers=markers,
            reset_camera=True,
        )
        qapp.processEvents()

        assert len(ctrl._raw_target_nuclear_paths) >= 4
        assert len(ctrl._raw_target_cyto_paths) >= 4
        expected_default = len(
            style_contour_polylines(ctrl._raw_target_nuclear_paths, "Solid")
        ) + len(style_contour_polylines(ctrl._raw_target_cyto_paths, "Dashed"))
        assert len(ctrl._target_contour_layer.data) == expected_default
        assert len(ctrl._target_contour_layer.data) > (
            len(ctrl._raw_target_nuclear_paths) + len(ctrl._raw_target_cyto_paths)
        )

        tgt_lyr = ctrl._target_contour_layer
        nb_lyr = ctrl._neighbor_contour_layer
        cam_center = tuple(float(v) for v in viewer.camera.center)
        cam_zoom = float(viewer.camera.zoom)

        # Dotted nuclear + Hidden cytoplasm updates in-place without recreating layers or moving camera
        studio.set_compartment_contour_styles("Dotted", "Hidden")
        qapp.processEvents()
        assert ctrl.nuclear_contour_style == "Dotted"
        assert ctrl.cyto_contour_style == "Hidden"
        assert ctrl._target_contour_layer is tgt_lyr
        assert ctrl._neighbor_contour_layer is nb_lyr
        assert tuple(float(v) for v in viewer.camera.center) == pytest.approx(cam_center, abs=1e-6)
        assert float(viewer.camera.zoom) == pytest.approx(cam_zoom, abs=1e-6)
        expected_dotted_nuc = len(
            style_contour_polylines(ctrl._raw_target_nuclear_paths, "Dotted")
        )
        assert len(ctrl._target_contour_layer.data) == expected_dotted_nuc
        assert ctrl._target_contour_layer.visible is True

        # Solid nuclear + Solid cytoplasm updates in-place without recreating layers or moving camera
        studio.set_compartment_contour_styles("Solid", "Solid")
        qapp.processEvents()
        assert ctrl.nuclear_contour_style == "Solid"
        assert ctrl.cyto_contour_style == "Solid"
        assert ctrl._target_contour_layer is tgt_lyr
        assert ctrl._neighbor_contour_layer is nb_lyr
        assert tuple(float(v) for v in viewer.camera.center) == pytest.approx(cam_center, abs=1e-6)
        assert float(viewer.camera.zoom) == pytest.approx(cam_zoom, abs=1e-6)
        assert len(ctrl._target_contour_layer.data) == (
            len(ctrl._raw_target_nuclear_paths) + len(ctrl._raw_target_cyto_paths)
        )

        # Hidden + Hidden hides contour layers in-place
        studio.set_compartment_contour_styles("Hidden", "Hidden")
        qapp.processEvents()
        assert ctrl._target_contour_layer is tgt_lyr
        assert ctrl._target_contour_layer.visible is False
        assert ctrl._neighbor_contour_layer.visible is False
    finally:
        ctrl.exit_grid()
        studio.close()
        viewer.close()
        qapp.processEvents()


@pytest.mark.slow_regression
def test_round17_rows_cols_row_gap_and_removed_all_clusters(qapp, tmp_path):
    """Verify CANVAS_GRID_MODES, 2x3 Rows x Cols layout, >=26px row gap, and Marker Split cols."""
    assert CANVAS_GRID_MODES == (GRID_MODE_SELECTED_CLUSTER, GRID_MODE_MARKER_SPLIT)
    assert CONTOUR_LINE_STYLES == ("Solid", "Dashed", "Dotted", "Hidden")
    assert GRID_MODE_ALL_CLUSTERS not in CANVAS_GRID_MODES

    env = _setup_round17_studio(tmp_path, n_per_core=64)
    panel = env["panel"]
    studio = env["studio"]
    ctrl = studio.canvas_grid_ctrl
    assert isinstance(ctrl, CanvasPatchGridController)

    try:
        studio_modes = [
            studio.combo_canvas_grid_mode.itemText(i)
            for i in range(studio.combo_canvas_grid_mode.count())
        ]
        dock_modes = [
            panel.combo_dock_grid_mode.itemText(i)
            for i in range(panel.combo_dock_grid_mode.count())
        ]
        assert studio_modes == ["Selected Cluster", "Marker Split"]
        assert dock_modes == ["Selected Cluster", "Marker Split"]
        assert "All Micro-Clusters" not in studio_modes
        assert "All Micro-Clusters" not in dock_modes

        studio.show_stage_tab(3)
        studio.combo_queue_mode.setCurrentText("Expression Clusters")
        studio.combo_review_status.setCurrentText("Pending LOW")
        qapp.processEvents()

        # Select a cluster with >= 6 cells so 2x3 page fills 6 tiles
        target_row = next(
            (i for i, mc in enumerate(studio._displayed_clusters) if mc.n_cells >= 6), 0
        )
        assert studio._displayed_clusters[target_row].n_cells >= 6
        studio.table_review_queue.selectRow(target_row)
        studio.table_review_queue.setCurrentCell(target_row, 0)
        qapp.processEvents()

        assert studio.show_on_iris_canvas(GRID_MODE_SELECTED_CLUSTER) is True
        qapp.processEvents()

        studio.set_grid_dimensions(2, 3)
        qapp.processEvents()

        assert studio.spin_grid_rows.value() == 2
        assert studio.spin_grid_cols.value() == 3
        assert studio.spin_stage2_grid_rows.value() == 2
        assert studio.spin_stage2_grid_cols.value() == 3
        assert ctrl.grid_rows == 2
        assert ctrl.grid_cols == 3
        assert ctrl.max_tiles_per_page == 6
        assert len(ctrl.tiles) == 6

        # Verify 2 rows x 3 cols geometry and vertical gap >= 26 px
        y0_r0, x0_r0, y1_r0, _x1_r0 = ctrl.tiles[0]["bbox"]
        y0_r0_c2, x0_r0_c2, _, _ = ctrl.tiles[2]["bbox"]
        y0_r1, x0_r1, _y1_r1, _x1_r1 = ctrl.tiles[3]["bbox"]
        side = y1_r0 - y0_r0
        assert y0_r0 == y0_r0_c2
        assert x0_r0 == x0_r1
        assert x0_r0_c2 > x0_r0
        assert (y0_r1 - (y0_r0 + side)) >= 26
        assert ctrl.row_gap >= 26

        # Marker Split lays out 3 columns (row 0 has tiles 0..2, row 1 starts at tile 3)
        assert studio.show_on_iris_canvas(GRID_MODE_MARKER_SPLIT) is True
        qapp.processEvents()
        assert len(ctrl.tiles) >= 6
        ms_y0_r0, ms_x0_r0, ms_y1_r0, _ = ctrl.tiles[0]["bbox"]
        ms_y0_r0_c2, ms_x0_r0_c2, _, _ = ctrl.tiles[2]["bbox"]
        ms_y0_r1, ms_x0_r1, _, _ = ctrl.tiles[3]["bbox"]
        ms_side = ms_y1_r0 - ms_y0_r0
        assert ms_y0_r0 == ms_y0_r0_c2
        assert ms_x0_r0_c2 > ms_x0_r0
        assert ms_x0_r1 == ms_x0_r0
        assert (ms_y0_r1 - (ms_y0_r0 + ms_side)) >= 26

        # Step 2 Selected Type Grid uses 2x3 = 6 tiles per batch
        studio.show_stage_tab(1)
        studio.combo_stage2_canvas_mode.setCurrentText("Selected Type Grid")
        assert studio._on_stage2_show_canvas_clicked() is True
        qapp.processEvents()
        assert len(ctrl.tiles) == 6
    finally:
        _teardown_round17_studio(env, qapp)


# 2d. Floating CanvasPatchReviewHUD, Paint-Outlier, Context Menu & Auto-Channels


@pytest.mark.slow_regression
def test_round17_canvas_hud_paint_outlier_context_menu_and_auto_channels(qapp, tmp_path):
    """Verify CanvasPatchReviewHUD, Paint Tile + Accept, context menu, and Auto-Channels."""
    env = _setup_round17_studio(tmp_path, n_per_core=64)
    studio = env["studio"]
    ctrl = studio.canvas_grid_ctrl
    assert isinstance(ctrl, CanvasPatchGridController)

    try:
        # Stage 2 projection hides Stage 4 review controls on HUD
        studio.show_stage_tab(1)
        assert studio._on_stage2_show_canvas_clicked() is True
        qapp.processEvents()
        assert isinstance(ctrl.hud, CanvasPatchReviewHUD)
        assert not ctrl.hud.isHidden()
        assert ctrl.hud_review_mode is False
        assert ctrl.hud.review_controls_widget.isHidden() is True

        # Stage 4 projection enables Stage 4 review HUD
        studio.show_stage_tab(3)
        studio.combo_queue_mode.setCurrentText("Expression Clusters")
        studio.combo_review_status.setCurrentText("Pending LOW")
        qapp.processEvents()

        # Find a cluster with >= 4 cells and distinct runner-up
        target_row = next(
            (
                i
                for i, mc in enumerate(studio._displayed_clusters)
                if mc.n_cells >= 4
                and mc.runner_up_label
                and mc.runner_up_label != mc.candidate_label
                and mc.runner_up_label != "Mixed Runner-Up"
            ),
            0,
        )
        mc_paint = studio._displayed_clusters[target_row]
        assert mc_paint.n_cells >= 4
        studio.table_review_queue.selectRow(target_row)
        studio.table_review_queue.setCurrentCell(target_row, 0)
        qapp.processEvents()

        assert studio.show_on_iris_canvas(GRID_MODE_SELECTED_CLUSTER) is True
        qapp.processEvents()

        hud = ctrl.hud
        assert hud is not None
        assert not hud.isHidden()
        assert ctrl.hud_review_mode is True
        assert not hud.review_controls_widget.isHidden()

        hud_txt = hud.lbl_hud_target.text()
        assert hud_txt and "Grid Active" not in hud_txt
        assert not re.search(r"\b(?:Bio|MC)-\d+\b", hud_txt)
        assert not re.search(r"\bC\d{3,}\b", hud_txt)
        assert hud.btn_hud_accept.text().startswith("Accept: ")
        if (
            mc_paint.runner_up_label
            and mc_paint.runner_up_label != mc_paint.candidate_label
            and mc_paint.runner_up_label != "Mixed Runner-Up"
        ):
            assert hud.btn_hud_runner_up.text().startswith("Runner-Up: ")

        # 1. Paint Tile mode: two-way sync + click tile 1 paints ONLY tile 1 green (#66BB6A)
        paint_label = "Outlier_Custom_Type"
        studio.combo_adjudicate_label.setCurrentText(paint_label)
        studio.btn_paint_tiles_mode.click()
        qapp.processEvents()
        assert ctrl.paint_mode_enabled is True
        assert hud.btn_hud_paint.isChecked() is True

        # Reverse sync via HUD Paint button off & back on
        hud.btn_hud_paint.click()
        qapp.processEvents()
        assert studio.btn_paint_tiles_mode.isChecked() is False
        assert ctrl.paint_mode_enabled is False
        hud.btn_hud_paint.click()
        qapp.processEvents()
        assert studio.btn_paint_tiles_mode.isChecked() is True
        assert ctrl.paint_mode_enabled is True

        t1_y0, t1_x0, t1_y1, t1_x1 = ctrl.tiles[1]["bbox"]
        tile1_df_idx = ctrl.tiles[1]["row"]["_studio_df_idx"]
        other_df_idxs = [idx for idx in mc_paint.member_df_indices if idx != tile1_df_idx]
        assert len(other_df_idxs) >= 3

        ctrl._on_viewer_mouse_click(
            SimpleNamespace(modifiers=()),
            0.5 * (t1_y0 + t1_y1),
            0.5 * (t1_x0 + t1_x1),
        )
        qapp.processEvents()

        assert ctrl._painted_tiles == {1: paint_label}
        edge_hexes = [mcolors.to_hex(c).lower() for c in ctrl._tile_frame_layer.edge_color]
        assert edge_hexes[1] == "#44aa66"
        assert ctrl.tiles[1]["label"].startswith(f"[{paint_label}] ")
        assert studio.df_working.at[tile1_df_idx, "review_status"] == "reviewed"
        assert studio.df_working.at[tile1_df_idx, "human_label"] == paint_label
        assert (studio.df_working.loc[other_df_idxs, "review_status"] != "reviewed").all()

        # 1-click HUD Accept adjudicates remaining pending cells while preserving painted outlier
        hud.btn_hud_accept.click()
        qapp.processEvents()
        assert studio.df_working.at[tile1_df_idx, "human_label"] == paint_label
        assert (studio.df_working.loc[other_df_idxs, "review_status"] == "reviewed").all()
        assert (studio.df_working.loc[other_df_idxs, "human_label"] == mc_paint.candidate_label).all()

        # 2. HUD Runner-Up adjudication on next pending cluster
        assert len(studio._displayed_clusters) >= 1
        ru_row = next(
            (
                i
                for i, mc in enumerate(studio._displayed_clusters)
                if mc.n_cells >= 2
                and mc.runner_up_label
                and mc.runner_up_label != mc.candidate_label
                and mc.runner_up_label != "Mixed Runner-Up"
            ),
            0,
        )
        mc_ru = studio._displayed_clusters[ru_row]
        studio.table_review_queue.selectRow(ru_row)
        studio.table_review_queue.setCurrentCell(ru_row, 0)
        qapp.processEvents()
        assert studio.show_on_iris_canvas(GRID_MODE_SELECTED_CLUSTER) is True
        qapp.processEvents()

        expected_ru = mc_ru.runner_up_label
        ru_member_idxs = list(mc_ru.member_df_indices)
        hud.btn_hud_runner_up.click()
        qapp.processEvents()
        assert (studio.df_working.loc[ru_member_idxs, "review_status"] == "reviewed").all()
        if expected_ru and expected_ru != "Mixed Runner-Up":
            assert (studio.df_working.loc[ru_member_idxs, "human_label"] == expected_ru).all()

        # 3. Right-click build_tile_context_menu triggers tile outlier assignment without blocking
        ctx_row = next(
            (i for i, mc in enumerate(studio._displayed_clusters) if mc.n_cells >= 3), 0
        )
        mc_ctx = studio._displayed_clusters[ctx_row]
        studio.table_review_queue.selectRow(ctx_row)
        studio.table_review_queue.setCurrentCell(ctx_row, 0)
        qapp.processEvents()
        assert studio.show_on_iris_canvas(GRID_MODE_SELECTED_CLUSTER) is True
        qapp.processEvents()

        menu = ctrl.build_tile_context_menu(1)
        assert isinstance(menu, QMenu)
        try:
            action_texts = [act.text() for act in menu.actions() if act.text()]
            assert "Accept Tile(s)" in action_texts
            assert "Assign Runner-Up" in action_texts
            assert "Mark Tile(s) Unassigned" in action_texts
            assert "Assign Phenotype" in action_texts
            assert "Focus Defining Channels" in action_texts

            tile1_ctx_df_idx = ctrl.tiles[1]["row"]["_studio_df_idx"]
            other_ctx_idxs = [idx for idx in mc_ctx.member_df_indices if idx != tile1_ctx_df_idx]
            act_unass = next(a for a in menu.actions() if a.text() == "Mark Tile(s) Unassigned")
            act_unass.trigger()
            qapp.processEvents()
            assert studio.df_working.at[tile1_ctx_df_idx, "review_status"] == "reviewed"
            assert studio.df_working.at[tile1_ctx_df_idx, "confidence_level"] == "VERIFIED_UNASSIGNED"
            assert studio.df_working.at[tile1_ctx_df_idx, "human_label"] == "Unassigned"
            assert (studio.df_working.loc[other_ctx_idxs, "review_status"] != "reviewed").all()
        finally:
            menu.close()
            menu.deleteLater()
            qapp.processEvents()

        # 4. focus_defining_channels & Auto-Channels toggle
        for m in ctrl.available_channels():
            ctrl.set_channel_params(m, visible=True)
        focused = studio.focus_defining_channels()
        qapp.processEvents()
        non_focused = [m for m in ctrl.available_channels() if m not in focused]
        assert "DAPI" in focused
        assert non_focused
        for m in focused:
            assert ctrl._channel_layers[m].visible is True
        for m in non_focused:
            assert ctrl._channel_layers[m].visible is False

        studio.chk_auto_focus_channels.setChecked(True)
        qapp.processEvents()
        assert hud.chk_hud_auto_channels.isChecked() is True
        for m in ctrl.available_channels():
            ctrl.set_channel_params(m, visible=True)
        assert studio.show_on_iris_canvas(GRID_MODE_SELECTED_CLUSTER) is True
        qapp.processEvents()
        assert ctrl._channel_layers["DAPI"].visible is True
        assert any(
            ctrl._channel_layers[m].visible is False for m in ctrl.available_channels()
        )

        assert studio.exit_iris_canvas_grid() is True
        qapp.processEvents()
        assert hud.isHidden() is True
    finally:
        _teardown_round17_studio(env, qapp)


# 2e. Docked Panel Sync (panel.py)


@pytest.mark.slow_regression
def test_round17_docked_panel_two_way_sync(qapp, tmp_path):
    """Verify Rows x Cols, Nuc/Cyto styles, Focus Channels, dynamic labels, and numeric IDs."""
    env = _setup_round17_studio(tmp_path, n_per_core=64)
    panel = env["panel"]
    studio = env["studio"]
    ctrl = studio.canvas_grid_ctrl
    assert isinstance(ctrl, CanvasPatchGridController)

    try:
        studio.show_stage_tab(3)
        studio.combo_queue_mode.setCurrentText("Expression Clusters")
        studio.combo_review_status.setCurrentText("Pending LOW")
        qapp.processEvents()

        assert [
            panel.combo_dock_grid_mode.itemText(i)
            for i in range(panel.combo_dock_grid_mode.count())
        ] == ["Selected Cluster", "Marker Split"]

        panel.btn_dock_show_grid.click()
        qapp.processEvents()
        assert ctrl.is_active is True

        # Dock -> Studio: Rows x Cols
        panel.spin_hitl_dock_rows.setValue(2)
        panel.spin_hitl_dock_cols.setValue(3)
        qapp.processEvents()
        assert studio.spin_grid_rows.value() == 2
        assert studio.spin_grid_cols.value() == 3
        assert studio.spin_stage2_grid_rows.value() == 2
        assert studio.spin_stage2_grid_cols.value() == 3
        assert ctrl.grid_rows == 2 and ctrl.grid_cols == 3

        # Studio -> Dock reverse sync: Rows x Cols
        studio.set_grid_dimensions(3, 5)
        qapp.processEvents()
        assert panel.spin_hitl_dock_rows.value() == 3
        assert panel.spin_hitl_dock_cols.value() == 5

        # Dock -> Studio: Nuc / Cyto styles
        panel.combo_hitl_dock_nuc_style.setCurrentText("Dotted")
        panel.combo_hitl_dock_cyto_style.setCurrentText("Hidden")
        qapp.processEvents()
        assert studio.combo_nuclear_style.currentText() == "Dotted"
        assert studio.combo_cyto_style.currentText() == "Hidden"
        assert ctrl.nuclear_contour_style == "Dotted"
        assert ctrl.cyto_contour_style == "Hidden"

        # Studio -> Dock reverse sync: Nuc / Cyto styles
        studio.set_compartment_contour_styles("Solid", "Dashed")
        qapp.processEvents()
        assert panel.combo_hitl_dock_nuc_style.currentText() == "Solid"
        assert panel.combo_hitl_dock_cyto_style.currentText() == "Dashed"

        # Dock Focus Channels button activates DAPI + defining channels
        for m in ctrl.available_channels():
            ctrl.set_channel_params(m, visible=True)
        panel.btn_hitl_dock_focus_channels.click()
        qapp.processEvents()
        assert ctrl._channel_layers["DAPI"].visible is True
        assert any(
            ctrl._channel_layers[m].visible is False for m in ctrl.available_channels()
        )

        # Dynamic Accept / Runner-Up labels, tooltips & sanitized numeric cluster IDs
        studio.reviewStateChanged.emit(
            {
                "has_queue": True,
                "grid_active": True,
                "grid_mode": "Selected Cluster",
                "grid_rows": 3,
                "grid_cols": 5,
                "nuclear_contour_style": "Solid",
                "cyto_contour_style": "Dashed",
                "candidate_label": "CD8+ T cells",
                "runner_up_label": "CD4+ T cells",
                "display_name": "CD3+ CD8+ | CD8+ T cells (54%) / CD4+ T cells (41%)",
                "top2_summary": "CD8+ T cells (54%) / CD4+ T cells (41%)",
                "target_summary": "MC-007: C1234 | CD8+ T cells (54%)",
                "canvas_nav_text": "Bio-001 Pg 1/2 (16 cells)",
                "n_verified": 3,
            }
        )
        qapp.processEvents()

        assert panel.btn_dock_accept.text() == "Accept: CD8+ T cells"
        assert "CD8+ T cells" in panel.btn_dock_accept.toolTip()
        assert panel.btn_dock_runner_up.text() == "Runner-Up: CD4+ T cells"
        assert "CD4+ T cells" in panel.btn_dock_runner_up.toolTip()
        assert not panel.btn_dock_accept.text().endswith("...")

        lbl_txt = panel.lbl_dock_review_target.text()
        assert "001" in lbl_txt
        assert "Bio-" not in lbl_txt
        assert "MC-007" not in lbl_txt
        assert "C1234" not in lbl_txt

        # Empty candidate / runner-up resets button captions cleanly
        studio.reviewStateChanged.emit(
            {
                "has_queue": False,
                "grid_active": False,
                "candidate_label": "",
                "runner_up_label": "",
            }
        )
        qapp.processEvents()
        assert panel.btn_dock_accept.text() == "Accept"
        assert panel.btn_dock_runner_up.text() == "Runner-Up"
    finally:
        _teardown_round17_studio(env, qapp)


def _make_cd8_pd1_prior(*, wildcard_cd8_pd1: bool = False) -> pd.DataFrame:
    """Build a 6-class hierarchical prior covering CD8+ vs PD1+ CD8+ and Other T cells."""
    pd1_cd8_val = np.nan if wildcard_cd8_pd1 else 0.0
    data = {
        "CD45": [np.nan, np.nan, np.nan, np.nan, np.nan, 0.0],
        "CD3": [1.0, 1.0, 1.0, 1.0, 0.0, 0.0],
        "CD4": [1.0, 0.0, 0.0, np.nan, 0.0, 0.0],
        "CD8": [0.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        "PD-1": [np.nan, pd1_cd8_val, 1.0, np.nan, 0.0, np.nan],
        "CD20": [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        "CK": [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    }
    return pd.DataFrame(
        data,
        index=pd.Index(
            [
                "CD4+ T cells",
                "CD8+ T cells",
                "PD1+ CD8+ T cells",
                "Other T cells",
                "B cells",
                "Epithelial cells",
            ],
            name="CellTypes",
        ),
    )


def _make_multicore_r19_cohort(
    n_per_core: int = 90,
    n_cores: int = 4,
    *,
    dim_core_idx: int = 1,
    seed: int = 19,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generate a compact multi-core cohort with distinct CD8+ vs PD1+ CD8+ and Other T cells."""
    rng = np.random.default_rng(seed)
    prior = _make_cd8_pd1_prior(wildcard_cd8_pd1=False)
    # 5 core training/eval classes (keep Other T cells explicit too for 6-class coverage)
    class_cycle = (
        ["CD4+ T cells"] * 2
        + ["CD8+ T cells"] * 2
        + ["PD1+ CD8+ T cells"] * 2
        + ["Other T cells"] * 2
        + ["B cells"] * 2
        + ["Epithelial cells"] * 2
    )

    rows: List[Dict[str, Any]] = []
    for c_idx in range(n_cores):
        core_name = f"Core_{c_idx + 1}"
        gain = 0.62 if c_idx == dim_core_idx else 1.0
        for obj_num in range(1, n_per_core + 1):
            ct = class_cycle[(obj_num - 1) % len(class_cycle)]
            sig = prior.loc[ct]

            def _draw(marker: str, hi: float = 24.0, lo: float = 0.15) -> float:
                v = sig[marker]
                if v == 1.0:
                    val = rng.normal(hi, 1.8)
                elif v == 0.0:
                    val = max(0.0, rng.normal(lo, 0.10))
                else:
                    val = max(0.0, rng.normal(lo, 0.10))
                return max(0.0, float(val) * gain)

            rows.append(
                {
                    "ObjectNumber": obj_num,
                    "Image": core_name,
                    "Pos_X": float(10.0 + (obj_num % 12) * 16.0 + rng.normal(0.0, 0.5)),
                    "Pos_Y": float(10.0 + (obj_num // 12) * 16.0 + rng.normal(0.0, 0.5)),
                    "area": float(rng.uniform(75.0, 130.0)),
                    "sphericity": float(rng.uniform(0.70, 0.95)),
                    "elongation": float(rng.uniform(1.05, 1.65)),
                    "CD45_mean": _draw("CD45", hi=22.0),
                    "CD3_mean": _draw("CD3", hi=24.0),
                    "CD4_mean": _draw("CD4", hi=22.0),
                    "CD8_mean": _draw("CD8", hi=23.0),
                    "PD-1_mean": _draw("PD-1", hi=22.0, lo=0.05),
                    "CD20_mean": _draw("CD20", hi=25.0),
                    "CK_mean": _draw("CK", hi=28.0),
                    "GROUP": ct,
                }
            )
    return pd.DataFrame(rows), prior


@pytest.mark.slow_regression
def test_round19_gui_optuna_and_learner_defaults(qapp):
    """Verify default Optuna mode and XGBoost+CatBoost checkboxes in Panel and Studio GUI."""
    df_raw, _ = _make_multicore_r19_cohort(n_per_core=24, n_cores=2, seed=42)
    df_raw = df_raw.rename(columns={"GROUP": "Ref_CellType"})
    markers = ["CD45", "CD3", "CD4", "CD8", "PD-1", "CD20", "CK"]

    state = ViewerAppState()
    state.features_df = df_raw
    state.master_df = df_raw.copy()
    state.current_mapped_df = df_raw.copy()
    state.resolved_dfs = {
        "Core_1": df_raw[df_raw["Image"] == "Core_1"].copy(),
        "Core_2": df_raw[df_raw["Image"] == "Core_2"].copy(),
    }
    state.markers = list(markers)
    state.current_sample_name = "Core_1"

    combo_ref = QComboBox()
    combo_ref.addItems(["Ref_CellType"])
    ctx = AppContext(state=state, control_widget=SimpleNamespace(combo_ref=combo_ref))

    panel = PhenotyperPanelWidget(ctx=ctx)
    studio = None
    try:
        panel.set_data(df=df_raw, markers=markers)
        qapp.processEvents()

        assert panel.combo_hitl_mode.currentText() == "Optuna Bayesian HPO"

        panel.btn_nav_hitl_ensemble.click()
        qapp.processEvents()
        studio = panel.open_ensemble_studio_dialog(stage_index=1)
        qapp.processEvents()

        assert studio.combo_stage2_mode.currentText() == "Optuna Bayesian HPO"
        assert studio.chk_models["xgboost"].isChecked() is True
        assert studio.chk_models["catboost"].isChecked() is True
        assert studio.chk_models["lightgbm"].isChecked() is False
        assert studio.chk_models["random_forest"].isChecked() is False
        assert studio.chk_models["lightgbm"].isEnabled() is True
        assert studio.chk_models["random_forest"].isEnabled() is True
        assert studio._selected_model_names() == ["xgboost", "catboost"]
        assert studio._build_config().model_names == ("xgboost", "catboost")

        # Verify unchecked learners remain selectable and non-Optuna modes remain selectable
        studio.chk_models["lightgbm"].setChecked(True)
        assert "lightgbm" in studio._selected_model_names()
        studio.combo_stage2_mode.setCurrentText("Fast Calibrated Preset")
        assert studio.combo_stage2_mode.currentText() == "Fast Calibrated Preset"
    finally:
        if studio is not None:
            studio.close()
        panel.close()
        qapp.processEvents()


_MARKERS_17_ORDER_A: Tuple[str, ...] = (
    "DAPI",
    "TRITC",
    "Cy5",
    "CD3",
    "FoxP3",
    "CD4",
    "CD8",
    "CD20",
    "CD56",
    "CD11c",
    "CD68",
    "aSMA",
    "PD-L1",
    "CD45",
    "PD-1",
    "CK",
    "Ki67",
)
_MARKERS_17_SET: frozenset[str] = frozenset(_MARKERS_17_ORDER_A)
_MORPH_7_COLS: Tuple[str, ...] = (
    "area",
    "dilated_area",
    "annular_area",
    "circularity",
    "sphericity",
    "eccentricity",
    "elongation",
)
_PRIOR_12_MARKERS: Tuple[str, ...] = (
    "CD45",
    "CD3",
    "CD4",
    "CD8",
    "CD20",
    "CD56",
    "CD11c",
    "CD68",
    "aSMA",
    "CK",
    "PD-L1",
    "PD-1",
)
_PRIOR_12_CELL_TYPES: Tuple[str, ...] = (
    "aSMA+ cells",
    "Epithelial cells",
    "PD-L1+ Tumour cells",
    "B cells",
    "CD56+ cells",
    "CD11c+ cells",
    "Macrophages",
    "CD4+ T cells",
    "CD8+ T cells",
    "PD1+ CD8+ T cells",
    "Other T cells",
    "Other Immune cells",
)
_APPENDED_12_COLS: Tuple[str, ...] = (
    "HITLEnsemble",
    "HITLEnsemble_OpenWorld",
    "HITLEnsemble_PriorOnly",
    "HITLEnsemble_Confidence",
    "MAPS",
    "MAPS_Confidence",
    "STELLAR",
    "STELLAR_Confidence",
    "ASTIR",
    "ASTIR_Confidence",
    "Nimbus",
    "Nimbus_Confidence",
)


def _make_synthetic_41col_df(n_rows: int = 24, seed: int = 20) -> pd.DataFrame:
    """Build a synthetic DataFrame matching the 41-col Round 20 Excel schema."""
    rng = np.random.default_rng(seed)
    data: Dict[str, Any] = {
        "file": [f"A1_r1c{(i % 3) + 1}_ALL_NM" for i in range(n_rows)],
        "voron_x": rng.uniform(10.0, 500.0, size=n_rows),
        "voron_y": rng.uniform(10.0, 500.0, size=n_rows),
        "GROUP": [
            _PRIOR_12_CELL_TYPES[i % len(_PRIOR_12_CELL_TYPES)]
            if i % 5 != 0
            else "Unassigned"
            for i in range(n_rows)
        ],
    }
    for m in _MARKERS_17_ORDER_A:
        data[m] = rng.uniform(0.0, 30.0, size=n_rows)
    data["area"] = rng.uniform(60.0, 140.0, size=n_rows)
    data["dilated_area"] = data["area"] + rng.uniform(15.0, 40.0, size=n_rows)
    data["annular_area"] = data["dilated_area"] - data["area"]
    data["DNA_Amount"] = rng.uniform(100.0, 500.0, size=n_rows)
    data["circularity"] = rng.uniform(0.5, 0.98, size=n_rows)
    data["sphericity"] = rng.uniform(0.6, 0.95, size=n_rows)
    data["eccentricity"] = rng.uniform(0.1, 0.85, size=n_rows)
    data["elongation"] = rng.uniform(1.0, 2.2, size=n_rows)

    phenos = [
        "CD4+ T cells" if i % 2 == 0 else "Epithelial cells" for i in range(n_rows)
    ]
    data["HITLEnsemble"] = phenos
    data["HITLEnsemble_OpenWorld"] = [
        "Unassigned" if i == 3 else p for i, p in enumerate(phenos)
    ]
    data["HITLEnsemble_PriorOnly"] = phenos
    data["HITLEnsemble_Confidence"] = [
        "HIGH" if i % 3 != 0 else "LOW" for i in range(n_rows)
    ]
    data["MAPS"] = phenos
    data["MAPS_Confidence"] = rng.uniform(0.6, 0.99, size=n_rows)
    data["STELLAR"] = phenos
    data["STELLAR_Confidence"] = rng.uniform(0.6, 0.99, size=n_rows)
    data["ASTIR"] = phenos
    data["ASTIR_Confidence"] = rng.uniform(0.5, 0.95, size=n_rows)
    data["Nimbus"] = [
        np.nan if data["file"][i] == "A1_r1c1_ALL_NM" else phenos[i]
        for i in range(n_rows)
    ]
    data["Nimbus_Confidence"] = [
        np.nan if data["file"][i] == "A1_r1c1_ALL_NM" else float(rng.uniform(0.5, 0.95))
        for i in range(n_rows)
    ]
    df = pd.DataFrame(data)
    assert df.shape == (n_rows, 41)
    return df


def _write_synthetic_12x12_prior_xlsx(path: Path) -> Path:
    """Create a 12-class x 12-marker prior Excel workbook (`lineage` sheet)."""
    rows: List[Dict[str, Any]] = []
    # Diagonal + realistic canonical prior matrix across the 12 markers
    spec_map: Dict[str, Dict[str, float]] = {
        "aSMA+ cells": {"aSMA": 1.0, "CD45": 0.0, "CK": 0.0},
        "Epithelial cells": {"CK": 1.0, "CD45": 0.0, "PD-L1": 0.0},
        "PD-L1+ Tumour cells": {"CK": 1.0, "PD-L1": 1.0, "CD45": 0.0},
        "B cells": {"CD45": 1.0, "CD20": 1.0, "CD3": 0.0},
        "CD56+ cells": {"CD45": 1.0, "CD56": 1.0, "CD3": 0.0},
        "CD11c+ cells": {"CD45": 1.0, "CD11c": 1.0, "CD68": 0.0},
        "Macrophages": {"CD45": np.nan, "CD68": 1.0, "CD11c": np.nan},
        "CD4+ T cells": {"CD45": 1.0, "CD3": 1.0, "CD4": 1.0, "CD8": 0.0},
        "CD8+ T cells": {"CD45": 1.0, "CD3": 1.0, "CD8": 1.0, "CD4": 0.0, "PD-1": np.nan},
        "PD1+ CD8+ T cells": {"CD45": 1.0, "CD3": 1.0, "CD8": 1.0, "PD-1": 1.0, "CD4": 0.0},
        "Other T cells": {"CD45": 1.0, "CD3": 1.0, "CD4": 0.0, "CD8": 0.0},
        "Other Immune cells": {"CD45": 1.0, "CD3": 0.0, "CD20": 0.0, "CD68": 0.0},
    }
    for ct in _PRIOR_12_CELL_TYPES:
        row: Dict[str, Any] = {"CellType": ct}
        cfg_ct = spec_map[ct]
        for m in _PRIOR_12_MARKERS:
            row[m] = cfg_ct.get(m, 0.0 if m not in ("PD-1", "PD-L1") else np.nan)
        rows.append(row)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        pd.DataFrame(rows).to_excel(writer, sheet_name="lineage", index=False)
    return path


@pytest.mark.slow_regression
def test_round20_studio_load_prior_file_switches_omitted_markers_to_functional_state(
    qapp: Any,
    tmp_path: Path,
) -> None:
    """Verify load_prior_file switches omitted phenotyping markers (FoxP3, Ki67) cleanly."""
    df_17 = _make_synthetic_41col_df(n_rows=36, seed=2002)
    prior_path = _write_synthetic_12x12_prior_xlsx(tmp_path / "prior_12x12.xlsx")

    studio = HITLEnsembleStudioDialog(df=df_17)
    try:
        qapp.processEvents()
        assert set(studio._available_markers) == _MARKERS_17_SET
        assert studio.channel_roles["FoxP3"] == "phenotyping"
        assert _normalize_role_key(studio.channel_roles["Ki67"]) == "exclude"
        for tech in ("DAPI", "TRITC", "Cy5"):
            assert studio.channel_roles[tech] == "technical"

        studio.load_prior_file(prior_path)
        qapp.processEvents()

        assert studio.channel_roles["FoxP3"] == "functional_state"
        assert _normalize_role_key(studio.channel_roles["FoxP3"]) == "exclude"
        assert _normalize_role_key(studio.channel_roles["Ki67"]) == "exclude"
        assert studio._role_combos["FoxP3"].currentText() == "Exclude"
        assert studio._role_combos["Ki67"].currentText() == "Exclude"
        for m in _PRIOR_12_MARKERS:
            assert studio.channel_roles[m] == "phenotyping"
        for tech in ("DAPI", "TRITC", "Cy5"):
            assert studio.channel_roles[tech] == "technical"

        assert set(studio._active_phenotyping_markers()) == set(_PRIOR_12_MARKERS)
        assert "FoxP3" not in studio._active_phenotyping_markers()
        assert "Ki67" not in studio._active_phenotyping_markers()
        assert studio.prior_df is not None
        assert studio.prior_df.shape == (12, 12)
        assert set(studio.prior_df.columns) == set(_PRIOR_12_MARKERS)

        # If Ki67 was toggled to phenotyping beforehand, loading the 12-marker prior
        # must also switch Ki67 (along with FoxP3) directly to "functional_state".
        studio._role_combos["Ki67"].setCurrentText("Phenotyping")
        studio._role_combos["FoxP3"].setCurrentText("Phenotyping")
        qapp.processEvents()
        assert studio.channel_roles["Ki67"] == "phenotyping"
        assert studio.channel_roles["FoxP3"] == "phenotyping"

        studio.load_prior_file(prior_path)
        qapp.processEvents()
        assert studio.channel_roles["FoxP3"] == "functional_state"
        assert studio.channel_roles["Ki67"] == "functional_state"
        assert studio.prior_df.shape == (12, 12)
    finally:
        studio.close()
        qapp.processEvents()


@pytest.mark.slow_regression
def test_round22_hitl_sample_scope_bar_propagation_and_single_pad_crop_2d(
    qapp: Any,
    repo_root: Path,
) -> None:
    """Verify HITL SampleScopeBar row scoping, single analyzer refresh, and single _pad_crop_2d."""
    import ast
    from unittest.mock import MagicMock

    from qtpy.QtWidgets import QComboBox

    from iris_common.widgets.sample_scope import SCOPE_ACTIVE, SCOPE_ALL, SCOPE_SELECTED
    from iris_viewer.core.context import AppContext
    from iris_viewer.core.state import ViewerAppState
    from iris_viewer.widgets.phenotyping.panel import PhenotyperPanelWidget

    gallery_src = (
        repo_root / "src/iris_viewer/widgets/phenotyping/patch_gallery_widget.py"
    ).read_text(encoding="utf-8")
    tree = ast.parse(gallery_src)
    pad_defs = [
        node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_pad_crop_2d"
    ]
    assert len(pad_defs) == 1

    df = pd.DataFrame(
        {
            "Image": ["Sample_A"] * 5 + ["Sample_B"] * 5,
            "ObjectNumber": list(range(1, 6)) + list(range(1, 6)),
            "Pos_X": np.arange(10, dtype=float),
            "Pos_Y": np.arange(10, dtype=float),
            "CD3": np.linspace(1.0, 10.0, 10),
            "CD8": np.linspace(10.0, 1.0, 10),
            "CellType": ["Unassigned"] * 10,
        }
    )
    df_a = df.iloc[:5].copy()
    df_b = df.iloc[5:].copy()

    state = ViewerAppState()
    state.master_df = df
    state.features_df = df.copy()
    state.current_mapped_df = df.copy()
    state.resolved_dfs = {"Sample_A": df_a, "Sample_B": df_b}
    state.sample_names = ["Sample_A", "Sample_B"]
    state.current_sample_name = "Sample_B"
    state.markers = ["CD3", "CD8"]

    combo_ref = QComboBox()
    combo_ref.addItems(["CellType"])
    analyzer_mock = MagicMock()
    ctx = AppContext(
        viewer=None,
        state=state,
        control_widget=SimpleNamespace(combo_ref=combo_ref),
        analyzer_panel=analyzer_mock,
    )
    panel = PhenotyperPanelWidget(ctx=ctx)
    try:
        panel.sample_scope_bar.set_samples(["Sample_A", "Sample_B"], ["Sample_B"], emit=False)

        panel.sample_scope_bar.set_scope_mode(SCOPE_ALL, emit=False)
        mask_all, scoped_all, _, _ = panel._resolve_scoped_rows_and_df(df)
        assert bool(mask_all.all()) and len(scoped_all) == 10

        panel.sample_scope_bar.set_scope_mode(SCOPE_ACTIVE, emit=False)
        mask_act, scoped_act, _, res_act = panel._resolve_scoped_rows_and_df(df)
        assert res_act == ["Sample_B"]
        assert np.array_equal(mask_act, np.array([False] * 5 + [True] * 5))
        assert set(scoped_act["Image"]) == {"Sample_B"}

        panel.sample_scope_bar.set_scope_mode(SCOPE_SELECTED, emit=False)
        panel.sample_scope_bar.set_checked_samples(["Sample_A"], emit=False)
        mask_sel, scoped_sel, _, res_sel = panel._resolve_scoped_rows_and_df(df)
        assert res_sel == ["Sample_A"]
        assert np.array_equal(mask_sel, np.array([True] * 5 + [False] * 5))
        assert set(scoped_sel["Image"]) == {"Sample_A"}

        panel._assign_scoped_column(
            df,
            mask_sel,
            "HITL_CellType",
            np.array(["CD8_T"] * 5, dtype=object),
            default_value="Unassigned",
        )
        assert set(df.loc[mask_sel, "HITL_CellType"]) == {"CD8_T"}
        assert set(df.loc[~mask_sel, "HITL_CellType"]) == {"Unassigned"}

        analyzer_mock.set_data.reset_mock()
        panel._propagate_prediction_columns(
            df,
            ["HITL_CellType"],
            primary_col="HITL_CellType",
            unique_types=["CD8_T", "Unassigned"],
            markers=["CD3", "CD8"],
        )
        assert analyzer_mock.set_data.call_count == 1
        assert list(state.resolved_dfs["Sample_A"]["HITL_CellType"]) == ["CD8_T"] * 5
        assert list(state.resolved_dfs["Sample_B"]["HITL_CellType"]) == ["Unassigned"] * 5
        assert combo_ref.currentText() == "HITL_CellType"
    finally:
        panel.close()
        qapp.processEvents()
