"""Comprehensive Round 13 test suite for HITL Studio UX, Spatial Patch Gallery, and Micro-Clusters.

Covers:
1. PhenotyperPanelWidget 2x4 navigation bar order & context-aware Pop-up Window routing.
2. Studio naming, Empirical-Bayes/High-Confidence copy, collapsible Advanced Calibration
   Settings, ChannelRolesDialog search/batch two-way sync, PriorMarkerMatrixWidget colors
   (#1565C0 / #8E2424 / #2C313C), and PriorMarkerMatrixDialog filtering + batch apply sync.
3. PublicationPlotStudioDialog interactive heatmap colormap switching (viridis, YlGnBu, RdBu_r,
   Auto) with dynamic luminance text contrast (#111111 vs #FFFFFF) on imshow and QuadMesh.
4. Stage 2 progress callbacks, val_predictions/oof_predictions, 3 Confusion Matrix display modes,
   Held-Out Validation vs 5-Fold OOF titles, and Cell-Type Patch Gallery sampling modes.
5. Disk-backed SpatialPatchGalleryWidget across multi-sample external TIFFs, channel color
   overrides, contour thickness/color styling, IRIS Grid mosaic dialog, IRIS Canvas jump button text,
   and safe unloaded/mismatched canvas jump guard.
6. Stage 3 4-category triage, unanimous 4/4 consensus relief, Pan-Negative auto-unassign toggle,
   Stage 4 micro-cluster compression, 1-click cluster batch adjudication, and QuantitativeProfileDialog.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.colors as mcolors
import napari
import numpy as np
import pandas as pd
import pytest
import tifffile
from matplotlib.figure import Figure
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QApplication, QComboBox, QLabel, QTableWidgetSelectionRange
from sklearn.preprocessing import LabelEncoder

from iris_common.widgets.publication_studio import PlotStyleConfig, PublicationPlotStudioDialog
from iris_phenotyper.hitl_ensemble import (
    HITLEnsembleConfig,
    HITLMicroCluster,
    apply_pan_negative_auto_unassign,
    build_hitl_micro_clusters,
    initialize_review_table,
    predict_ensemble_with_triage,
    run_stage1_seed_selection,
    train_stage2_models,
)
from iris_viewer.core.context import AppContext
from iris_viewer.core.state import ViewerAppState
from iris_viewer.widgets.phenotyping.diagnostics_dialog import PhenotyperDiagnosticDialog
from iris_viewer.widgets.phenotyping.ensemble_inspector_widgets import PriorMarkerMatrixWidget
from iris_viewer.widgets.phenotyping.ensemble_studio_dialog import HITLEnsembleStudioDialog
from iris_viewer.widgets.phenotyping.panel import PhenotyperPanelWidget
from iris_viewer.widgets.phenotyping.patch_gallery_widget import (
    ChannelRolesDialog,
    DiskBackedFOVPatchProvider,
    IRISGridDialog,
    PriorMarkerMatrixDialog,
    QuantitativeProfileDialog,
    SpatialPatchGalleryWidget,
)


@pytest.fixture(scope="session")
def qapp():
    """Ensure a QApplication instance is active for Qt tests."""
    return QApplication.instance() or QApplication([])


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
        self.events = SimpleNamespace(data=_DummySignal(), visible=_DummySignal())


class _FakeLayerList(list):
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

    def add_points(self, data: Any, name: str = "Points", **kwargs: Any) -> _DummyLayer:
        lyr = _DummyLayer(data, name=name, layer_type="points", **kwargs)
        self.layers.append(lyr)
        return lyr


class _MockModel:
    """Deterministic lightweight classifier for controlled Stage 3 unit tests."""

    def __init__(self, probs: np.ndarray, preds: Optional[np.ndarray] = None) -> None:
        self._probs = np.asarray(probs, dtype=float)
        self._preds = (
            np.asarray(preds, dtype=int)
            if preds is not None
            else np.argmax(self._probs, axis=1).astype(int)
        )
        self.classes_ = np.arange(self._probs.shape[1], dtype=int)

    def predict_proba(self, X: Any) -> np.ndarray:
        return self._probs[: len(X)]

    def predict(self, X: Any) -> np.ndarray:
        return self._preds[: len(X)]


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


def _make_multicore_cohort(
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


def _make_panel_ctx(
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


# ---------------------------------------------------------------------------
# 1. 2x4 Nav Bar & Pop-up Routing
# ---------------------------------------------------------------------------


def test_round13_nav_bar_order_and_popup_routing(qapp):
    """Verify Round 13 2x4 nav layout (HITL Ensemble at index 2) and Pop-up routing."""
    df, _ = _make_multicore_cohort(n_cores=2, n_per_core=16, seed=11)
    markers = ["DAPI", "Ki67", "CD3", "CD4", "CD8", "CD20", "CK"]
    ctx = _make_panel_ctx(df, markers)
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


# ---------------------------------------------------------------------------
# 2. Studio Naming, Stage 1 Pop-ups & Matrix Colors
# ---------------------------------------------------------------------------


def test_round13_studio_naming_collapsible_popups_and_matrix_colors(qapp):
    """Verify Studio naming, collapsible settings, ChannelRolesDialog, and Prior Matrix sync."""
    df, prior = _make_multicore_cohort(n_cores=2, n_per_core=20, seed=22)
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


# ---------------------------------------------------------------------------
# 3. Figure Studio Heatmap Colormaps
# ---------------------------------------------------------------------------


def test_round13_figure_studio_heatmap_colormaps_and_contrast(qapp):
    """Verify PublicationPlotStudioDialog cmap switching & cell text contrast on imshow/QuadMesh."""
    data = np.array([[0.05, 0.50], [0.95, 0.10]], dtype=float)

    def _plot_imshow(fig: Figure, _cfg: PlotStyleConfig) -> None:
        ax = fig.add_subplot(111)
        ax.imshow(data, cmap="coolwarm", vmin=0.0, vmax=1.0, aspect="auto")
        for r in range(data.shape[0]):
            for c in range(data.shape[1]):
                ax.text(c, r, f"{data[r, c]:.2f}", ha="center", va="center", color="#CCCCCC")

    studio_im = PublicationPlotStudioDialog(plot_fn=_plot_imshow, summary_df=pd.DataFrame(data))
    try:
        for cmap_name in ("viridis", "YlGnBu", "RdBu_r"):
            studio_im.sidebar.combo_cmap.setCurrentText(cmap_name)
            qapp.processEvents()
            ax = studio_im.figure.axes[0]
            im = ax.images[0]
            assert im.get_cmap().name == cmap_name

            cmap_obj = im.cmap
            for txt in ax.texts:
                x, y = txt.get_position()
                val = data[int(round(y)), int(round(x))]
                r, g, b, _ = cmap_obj(im.norm(val))
                lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
                expected = "#111111" if lum > 0.55 else "#ffffff"
                assert mcolors.to_hex(txt.get_color()).lower() == expected

        # Confirm viridis vs YlGnBu contrast actually flips between low (0.05) and high (0.95)
        studio_im.sidebar.combo_cmap.setCurrentText("viridis")
        qapp.processEvents()
        ax_v = studio_im.figure.axes[0]
        v_colors = {
            (int(round(t.get_position()[1])), int(round(t.get_position()[0]))): (
                mcolors.to_hex(t.get_color()).lower()
            )
            for t in ax_v.texts
        }
        assert v_colors[(0, 0)] == "#ffffff"
        assert v_colors[(1, 0)] == "#111111"

        studio_im.sidebar.combo_cmap.setCurrentText("YlGnBu")
        qapp.processEvents()
        ax_y = studio_im.figure.axes[0]
        y_colors = {
            (int(round(t.get_position()[1])), int(round(t.get_position()[0]))): (
                mcolors.to_hex(t.get_color()).lower()
            )
            for t in ax_y.texts
        }
        assert y_colors[(0, 0)] == "#111111"
        assert y_colors[(1, 0)] == "#ffffff"

        # Returning to Auto restores original plot_fn colormap
        studio_im.sidebar.combo_cmap.setCurrentText("Auto")
        qapp.processEvents()
        assert studio_im.figure.axes[0].images[0].get_cmap().name == "coolwarm"
    finally:
        studio_im.close()
        qapp.processEvents()

    # QuadMesh (pcolormesh) colormap + contrast + Auto restoration
    def _plot_pcolormesh(fig: Figure, _cfg: PlotStyleConfig) -> None:
        ax = fig.add_subplot(111)
        ax.pcolormesh(data, cmap="coolwarm", vmin=0.0, vmax=1.0)
        for r in range(data.shape[0]):
            for c in range(data.shape[1]):
                ax.text(
                    c + 0.5,
                    r + 0.5,
                    f"{data[r, c]:.2f}",
                    ha="center",
                    va="center",
                    color="#CCCCCC",
                )

    studio_qm = PublicationPlotStudioDialog(plot_fn=_plot_pcolormesh, summary_df=pd.DataFrame(data))
    try:
        for cmap_name in ("viridis", "YlGnBu", "RdBu_r"):
            studio_qm.sidebar.combo_cmap.setCurrentText(cmap_name)
            qapp.processEvents()
            ax = studio_qm.figure.axes[0]
            qm = next(c for c in ax.collections if c.__class__.__name__ == "QuadMesh")
            assert qm.get_cmap().name == cmap_name

            cmap_obj = qm.cmap
            for txt in ax.texts:
                x, y = txt.get_position()
                val = data[int(np.floor(y)), int(np.floor(x))]
                r, g, b, _ = cmap_obj(qm.norm(val))
                lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
                expected = "#111111" if lum > 0.55 else "#ffffff"
                assert mcolors.to_hex(txt.get_color()).lower() == expected

        studio_qm.sidebar.combo_cmap.setCurrentText("Auto")
        qapp.processEvents()
        qm_auto = next(
            c
            for c in studio_qm.figure.axes[0].collections
            if c.__class__.__name__ == "QuadMesh"
        )
        assert qm_auto.get_cmap().name == "coolwarm"
    finally:
        studio_qm.close()
        qapp.processEvents()

    # Static figure (plot_fn=None): Auto restores original cmap and cell text color
    studio_static = PublicationPlotStudioDialog(plot_fn=None, summary_df=pd.DataFrame(data))
    try:
        ax_s = studio_static.figure.add_subplot(111)
        ax_s.imshow(data, cmap="coolwarm", vmin=0.0, vmax=1.0)
        t_sample = ax_s.text(0, 0, "0.05", ha="center", va="center", color="#ABCDEF")
        studio_static.render_plot()
        studio_static.sidebar.combo_cmap.setCurrentText("viridis")
        qapp.processEvents()
        assert ax_s.images[0].get_cmap().name == "viridis"
        assert mcolors.to_hex(t_sample.get_color()).lower() == "#ffffff"
        studio_static.sidebar.combo_cmap.setCurrentText("Auto")
        qapp.processEvents()
        assert ax_s.images[0].get_cmap().name == "coolwarm"
        assert mcolors.to_hex(t_sample.get_color()).lower() == "#abcdef"
    finally:
        studio_static.close()
        qapp.processEvents()


# ---------------------------------------------------------------------------
# 4. Stage 2 Progress Callbacks, 3 Confusion Matrix Modes & Patch Gallery
# ---------------------------------------------------------------------------


def test_round13_stage2_callbacks_cm_modes_and_patch_gallery(qapp, tmp_path):
    """Verify Stage 2 progress callbacks, 3 CM modes, OOF/Val titles, and Patch Gallery."""
    df_raw, prior = _make_multicore_cohort(n_cores=5, n_per_core=44, seed=33)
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
        assert all(
            "Done" in pill.text() for pill in studio.stage2_learner_pills.values()
        )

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


# ---------------------------------------------------------------------------
# 5. Disk-Backed SpatialPatchGalleryWidget, Custom Styling & IRIS Grid
# ---------------------------------------------------------------------------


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
    ctx = _make_panel_ctx(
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


# ---------------------------------------------------------------------------
# 6. Stage 3 4-Category Triage, Unanimous Relief & Stage 4 Micro-Clusters
# ---------------------------------------------------------------------------


def test_round13_stage3_triage_relief_and_stage4_microcluster_adjudication(qapp):
    """Verify 4 triage categories, unanimous relief, pan-neg toggle, and batch cluster click."""
    cal_df = pd.DataFrame(
        {
            "marker": ["CD3", "CD4", "CD20"],
            "final_pos_threshold_z": [2.0, 2.0, 2.0],
            "soft_excl_anchor_z": [2.1, 2.1, 2.1],
            "scale_z": [0.5, 0.5, 0.5],
        }
    )

    # Row 0: Ensemble Disagreement (split 2 vs 2)
    # Row 1: Borderline / Subtype Tie (unanimous pred 0, narrow top2 prob margin 0.10 < 0.20)
    # Row 2: Co-Expression Conflict (T_Alpha with high CD20)
    # Row 3: Pan-Negative Unstained (all markers near 0)
    # Row 4: Unanimous 4/4 high-prob T_Alpha where CD3 & CD4 match T_Alpha and T_Beta closely
    #        (tests unanimous_prior_tie_relief=False vs True!)
    df_probe = pd.DataFrame(
        {
            "cell_id": [1, 2, 3, 4, 5],
            "CD3": [np.sinh(3.0), np.sinh(3.0), np.sinh(3.0), 0.1, np.sinh(2.8)],
            "CD4": [np.sinh(3.0), np.sinh(3.0), np.sinh(3.0), 0.1, np.sinh(2.8)],
            "CD20": [0.1, 0.1, np.sinh(3.2), 0.1, 0.1],
        }
    )
    p1 = np.array(
        [
            [0.60, 0.35, 0.05],
            [0.54, 0.44, 0.02],
            [0.92, 0.04, 0.04],
            [0.90, 0.05, 0.05],
            [0.92, 0.04, 0.04],
        ]
    )
    p2 = p1.copy()
    p3 = p1.copy()
    p4 = p1.copy()
    p3[0] = [0.35, 0.60, 0.05]
    p4[0] = [0.35, 0.60, 0.05]

    le = LabelEncoder()
    le.classes_ = np.array(["T_Alpha", "T_Beta", "B cells"], dtype=object)
    models = {
        "xgboost": _MockModel(p1),
        "catboost": _MockModel(p2),
        "lightgbm": _MockModel(p3),
        "random_forest": _MockModel(p4),
    }
    les = {k: le for k in models}
    fmap = {k: ["CD3", "CD4", "CD20"] for k in models}

    # With unanimous_prior_tie_relief=False, row 4 has prior tie between T_Alpha & T_Beta
    # Create exact prior tie between two identical-similarity classes via T_Beta having CD3=1,CD4=1
    prior_tie_df = pd.DataFrame(
        {
            "CD3": [1.0, 1.0, 0.0],
            "CD4": [1.0, 1.0, 0.0],
            "CD20": [0.0, 0.0, 1.0],
        },
        index=pd.Index(["T_Alpha", "T_Beta", "B cells"], name="CellTypes"),
    )

    df_no_relief, _, _ = predict_ensemble_with_triage(
        df_probe,
        models,
        les,
        fmap,
        cal_thresh_df=cal_df,
        prior=prior_tie_df,
        unanimous_prior_tie_relief=False,
    )
    assert df_no_relief.loc[0, "triage_category"] == "Ensemble Disagreement"
    assert df_no_relief.loc[1, "triage_category"] == "Borderline / Subtype Tie"
    assert df_no_relief.loc[2, "triage_category"] == "Co-Expression Conflict"
    assert df_no_relief.loc[3, "triage_category"] == "Pan-Negative Unstained"
    assert df_no_relief.loc[4, "confidence_level"] == "LOW"
    assert "ambiguous_boundary_tie" in df_no_relief.loc[4, "triage_flags"]

    df_relief, _, _ = predict_ensemble_with_triage(
        df_probe,
        models,
        les,
        fmap,
        cal_thresh_df=cal_df,
        prior=prior_tie_df,
        unanimous_prior_tie_relief=True,
    )
    assert df_relief.loc[4, "confidence_level"] == "HIGH"
    assert df_relief.loc[4, "triage_flags"] == "none"
    assert df_relief.loc[4, "triage_category"] == "High-Confidence Consensus"

    # auto_assign_pan_negative & reversible apply_pan_negative_auto_unassign toggle
    rev_auto = initialize_review_table(df_relief, auto_assign_pan_negative=True)
    assert rev_auto.loc[3, "review_status"] == "auto_unassigned"
    assert rev_auto.loc[3, "final_phenotype"] == "Unassigned"
    assert rev_auto.loc[0, "review_status"] == "pending"

    rev_restored = apply_pan_negative_auto_unassign(rev_auto, enabled=False)
    assert rev_restored.loc[3, "review_status"] == "pending"
    rev_re_auto = apply_pan_negative_auto_unassign(rev_restored, enabled=True)
    assert rev_re_auto.loc[3, "review_status"] == "auto_unassigned"

    # Micro-cluster compression on 60 synthetic LOW cells
    rng = np.random.default_rng(19)
    n_low = 60
    cats = [
        "Ensemble Disagreement",
        "Borderline / Subtype Tie",
        "Co-Expression Conflict",
        "Pan-Negative Unstained",
    ]
    cands = ["CD4+ T cells", "CD8+ T cells", "B cells", "Epithelial cells"]
    df_low = pd.DataFrame(
        {
            "cell_id": np.arange(1, n_low + 1),
            "file": [f"Sample_{(i % 3) + 1}" for i in range(n_low)],
            "voron_x": rng.uniform(10.0, 50.0, n_low),
            "voron_y": rng.uniform(10.0, 50.0, n_low),
            "CD3": rng.uniform(1.0, 25.0, n_low),
            "CD4": rng.uniform(1.0, 20.0, n_low),
            "CD20": rng.uniform(0.5, 22.0, n_low),
            "CK": rng.uniform(0.5, 22.0, n_low),
            "confidence_level": ["LOW"] * n_low,
            "review_status": ["pending"] * n_low,
            "triage_category": [cats[i % len(cats)] for i in range(n_low)],
            "candidate_label": [cands[i % len(cands)] for i in range(n_low)],
            "top2_candidates": [
                f"{cands[i % len(cands)]} (52.0%), {cands[(i + 1) % len(cands)]} (42.0%)"
                for i in range(n_low)
            ],
            "ensemble_label": [cands[i % len(cands)] for i in range(n_low)],
            "ensemble_confidence": rng.uniform(0.45, 0.72, n_low),
            "ensemble_agreement": rng.choice([0.50, 0.75], n_low),
            "top2_prob_margin": rng.uniform(0.05, 0.18, n_low),
            "max_conflict_score": rng.uniform(0.1, 1.8, n_low),
        }
    )
    clusters = build_hitl_micro_clusters(
        df_low,
        ["CD3", "CD4", "CD20", "CK"],
        target_total_clusters=16,
        n_prototypes=8,
        status_filter="pending",
    )
    assert 4 <= len(clusters) <= 16
    assert sum(mc.n_cells for mc in clusters) == n_low
    for mc in clusters:
        assert isinstance(mc, HITLMicroCluster)
        assert 1 <= len(mc.prototype_cell_ids) <= 8
        assert set(mc.prototype_cell_ids).issubset(set(mc.member_cell_ids))
        assert "(" in mc.marker_summary and "z)" in mc.marker_summary

    # Stage 4 Studio in Micro-Cluster Batches mode: 1-click Accept Candidate adjudicates
    # ALL member cells of the selected micro-cluster + QuantitativeProfileDialog pop-out
    df_cohort, cohort_prior = _make_multicore_cohort(n_cores=3, n_per_core=36, seed=44)
    studio = HITLEnsembleStudioDialog(df=df_cohort)
    try:
        studio.prior_widget.set_prior(cohort_prior, all_markers=list(cohort_prior.columns))
        studio.spin_min_seeds.setValue(15)
        studio._on_run_stage1_clicked()
        qapp.processEvents()

        studio.chk_outer_cv.setChecked(False)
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
