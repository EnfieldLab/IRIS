"""Consolidated tests for PhenotypingEnsemble, ASTIR/MAPS backends, ManualGatingWidget, GatingStudioDialog, PhenotyperPanelWidget, Diagnostics, and Marker Expression."""
from __future__ import annotations

import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace
from typing import List
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from matplotlib.widgets import RectangleSelector
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QComboBox, QFileDialog, QMessageBox, QPushButton

from iris_viewer.core.context import AppContext
from iris_viewer.core.state import ViewerAppState
from iris_viewer.core.types import CellTypePanel, CellTypeRule
from iris_viewer.engine.feature_extraction import extract_cell_features
from iris_viewer.engine.phenotyping.ensemble import PhenotypingEnsemble
from iris_viewer.widgets.marker_expression import (
    IrisMarkerExpressionWidget,
    MarkerExpressionDialog,
)
from iris_viewer.widgets.phenotyping.diagnostics_dialog import PhenotyperDiagnosticDialog
from iris_viewer.widgets.phenotyping.ensemble_studio_dialog import HITLEnsembleStudioDialog
from iris_viewer.widgets.phenotyping.gating_studio_dialog import GatingStudioDialog
from iris_viewer.widgets.phenotyping.manual_gating import ManualGatingWidget
from iris_viewer.widgets.phenotyping.panel import PhenotyperPanelWidget
from iris_viewer.widgets.phenotyping.thresholding import (
    assess_gating_quality,
    find_sample_column,
)


def _make_predictions(n_cells: int = 10, cell_types: list[str] | None = None) -> dict:
    """Generate synthetic predictions for testing ensemble voting."""
    if cell_types is None:
        cell_types = ["Tumor", "T cell", "Macrophage"]
    rng = np.random.default_rng(42)

    preds_a = {}
    preds_b = {}
    for cid in range(1, n_cells + 1):
        probs_a = rng.dirichlet(np.ones(len(cell_types)))
        probs_b = rng.dirichlet(np.ones(len(cell_types)))
        preds_a[cid] = dict(zip(cell_types, probs_a))
        preds_b[cid] = dict(zip(cell_types, probs_b))

    return {"MethodA": preds_a, "MethodB": preds_b}


class TestPhenotypingEnsemble:
    """Tests for multi-method phenotyping ensemble voting strategies."""

    def _ensemble(self, min_conf: float = 0.0) -> PhenotypingEnsemble:
        return PhenotypingEnsemble(min_probability_threshold=min_conf)

    def test_consensus_phenotyping_soft_vote_returns_all_cells(self):
        preds = _make_predictions(20)
        ens = self._ensemble()
        final, conf, _per_method = ens.vote(preds, strategy="soft_vote")
        assert set(final.keys()) == set(range(1, 21))
        assert set(conf.keys()) == set(range(1, 21))

    def test_consensus_phenotyping_soft_vote_confidence_in_range(self):
        preds = _make_predictions(30)
        ens = self._ensemble()
        _, conf, _ = ens.vote(preds, strategy="soft_vote")
        for c in conf.values():
            assert 0.0 <= c <= 1.0

    def test_consensus_phenotyping_weighted_majority_respects_weights(self):
        """When one method has weight=100x, it should always win."""
        cell_ids = [1, 2, 3]
        preds = {
            "High": {cid: {"Tumor": 0.9, "T cell": 0.1} for cid in cell_ids},
            "Low":  {cid: {"Tumor": 0.1, "T cell": 0.9} for cid in cell_ids},
        }
        ens = PhenotypingEnsemble(method_weights={"High": 100.0, "Low": 1.0})
        final, _, _ = ens.vote(preds, strategy="weighted_majority")
        for cid in cell_ids:
            assert final[cid] == "Tumor"

    def test_consensus_phenotyping_borda_count_returns_all_cells(self):
        preds = _make_predictions(10)
        ens = self._ensemble()
        final, _conf, _ = ens.vote(preds, strategy="borda_count")
        assert len(final) == 10

    def test_consensus_phenotyping_min_probability_threshold_produces_unresolved(self):
        """With threshold=1.0 nothing should pass -> all Unresolved."""
        preds = _make_predictions(5)
        ens = PhenotypingEnsemble(min_probability_threshold=1.0)
        final, _, _ = ens.vote(preds, strategy="soft_vote")
        assert all(v == PhenotypingEnsemble.UNRESOLVED_LABEL for v in final.values())

    def test_consensus_phenotyping_invalid_strategy_raises(self):
        preds = _make_predictions(5)
        ens = self._ensemble()
        with pytest.raises(ValueError, match="Unknown strategy"):
            ens.vote(preds, strategy="magic_vote")

    def test_consensus_phenotyping_empty_predictions_raises(self):
        ens = self._ensemble()
        with pytest.raises(ValueError):
            ens.vote({}, strategy="soft_vote")

    def test_consensus_phenotyping_per_method_breakdown_contains_all_methods(self):
        preds = _make_predictions(5)
        ens = self._ensemble()
        _, _, per_method = ens.vote(preds, strategy="soft_vote")
        for breakdown in per_method.values():
            assert "MethodA" in breakdown
            assert "MethodB" in breakdown


@pytest.mark.external_phenotyper
class TestASTIRBackend:
    """Tests for ASTIR backend integration."""

    def test_astir_backend_availability_reflects_import(self):
        from iris_viewer.engine.phenotyping.astir_backend import ASTIRBackend

        b = ASTIRBackend()
        try:
            import astir  # noqa: F401
            assert b.is_available() is True
        except ImportError:
            assert b.is_available() is False

    def test_astir_backend_predict_without_fit_raises_or_runs(self):
        from iris_viewer.engine.phenotyping.astir_backend import ASTIRBackend

        b = ASTIRBackend()
        if not b.is_available():
            pytest.skip("astir not installed")
        df = pd.DataFrame({
            "Cell_ID": [1, 2],
            "CD3_mean": [1.0, 0.1],
            "CD8_mean": [0.9, 0.05],
        })
        panel = CellTypePanel(rules=[
            CellTypeRule("CD8 T cell", markers_positive=["CD3", "CD8"]),
        ])
        result = b.predict(df, panel)
        assert isinstance(result, dict)
        assert set(result.keys()) == {1, 2}

    def test_astir_backend_multiclass_inference(self):
        from iris_viewer.engine.phenotyping.astir_backend import ASTIRBackend

        b = ASTIRBackend()
        if not b.is_available():
            pytest.skip("astir not installed")
        df = pd.DataFrame({
            "ObjectNumber": [1, 2, 3, 4, 5, 6],
            "CD3_mean": [5.0, 0.1, 4.2, 0.05, 4.8, 0.1],
            "CD8_mean": [4.0, 0.05, 3.8, 0.02, 4.1, 0.08],
            "CD20_mean": [0.1, 4.5, 0.08, 4.2, 0.15, 3.9],
        })
        panel = CellTypePanel(rules=[
            CellTypeRule("CD8_T_cell", markers_positive=["CD3", "CD8"]),
            CellTypeRule("B_cell", markers_positive=["CD20"]),
        ])
        result = b.predict(df, panel, max_epochs=5)
        assert isinstance(result, dict)
        assert len(result) == 6
        for cid in range(1, 7):
            assert "CD8_T_cell" in result[cid]
            assert "B_cell" in result[cid]
            assert sum(result[cid].values()) > 0.0


@pytest.mark.external_phenotyper
class TestMAPSFallback:
    """Tests for MAPS deep learning architecture."""

    def test_maps_backend_attributes(self):
        from iris_viewer.engine.phenotyping.maps_backend import MAPSBackend

        b = MAPSBackend()
        assert b.name == "MAPS"
        assert b.requires_spatial is True
        assert b.requires_training is False

    def test_maps_backend_predict_fallback_without_torch(self):
        """When PyTorch or PyG is missing or basic run, predicts correctly or gracefully falls back."""
        from iris_viewer.engine.phenotyping.maps_backend import MAPSBackend

        b = MAPSBackend()
        df = pd.DataFrame({
            "Cell_ID": [1, 2, 3],
            "X_centroid": [10.0, 20.0, 30.0],
            "Y_centroid": [10.0, 20.0, 30.0],
            "CD3_mean": [5.0, 0.1, 4.5],
            "CD8_mean": [4.0, 0.05, 0.1],
        })
        panel = CellTypePanel(rules=[
            CellTypeRule("T_cell", markers_positive=["CD3"]),
        ])
        preds = b.predict(df, panel)
        assert isinstance(preds, dict)
        assert len(preds) == 3


class TestUnsupervisedClusteringAndMarkerExpression:
    """Tests for cluster marker selection, cluster preservation, and robust expression profiling."""

    def test_marker_expression_widget_technical_marker_detection(self):
        from iris_viewer.widgets.phenotyping_panel import PhenotyperPanelWidget
        assert PhenotyperPanelWidget._is_technical_channel("DAPI") is True
        assert PhenotyperPanelWidget._is_technical_channel("dapi_nuclei") is True
        assert PhenotyperPanelWidget._is_technical_channel("TRITC") is True
        assert PhenotyperPanelWidget._is_technical_channel("Cy5") is True
        assert PhenotyperPanelWidget._is_technical_channel("Hoechst") is True
        assert PhenotyperPanelWidget._is_technical_channel("Area") is True
        assert PhenotyperPanelWidget._is_technical_channel("Eccentricity") is True
        assert PhenotyperPanelWidget._is_technical_channel("CD3") is False
        assert PhenotyperPanelWidget._is_technical_channel("CD8a") is False
        assert PhenotyperPanelWidget._is_technical_channel("CD20") is False
        assert PhenotyperPanelWidget._is_technical_channel("PanCK") is False
        assert PhenotyperPanelWidget._is_technical_channel("FoxP3") is False

    def test_marker_expression_widget_clustering_preservation(self, qapp):
        from iris_viewer.widgets.marker_expression import MarkerExpressionDialog
        # 8 clusters with multiple samples
        df = pd.DataFrame({
            "Cluster": [f"Cluster {i % 8}" for i in range(160)],
            "Sample": ["Sample_1"] * 80 + ["Sample_2"] * 80,
            "CD3": np.random.rand(160),
            "CD8": np.random.rand(160),
            "CD20": np.random.rand(160),
        })
        dialog = MarkerExpressionDialog(
            df=df,
            markers=["CD3", "CD8", "CD20"],
            celltype_col="Cluster",
            current_dataset="All Samples",
        )
        assert dialog.cached_matrix is not None
        assert len(dialog.cached_matrix) == 8
        for i in range(8):
            assert f"Cluster {i}" in dialog.cached_matrix.index
        # Test dataset scope switching
        dialog.set_current_dataset("All Samples")
        assert len(dialog.cached_matrix) == 8
        dialog.close()

    def test_phenotyper_panel_subpanel_navigation_order(self, qapp):
        from iris_viewer.widgets.phenotyping_panel import PhenotyperPanelWidget
        panel = PhenotyperPanelWidget(ctx=None)

        # Row 0: Manual Gating, Clustering, HITL Ensemble, ASTIR
        # Row 1: MAPS, STELLAR, CellSighter, Nimbus
        expected_labels = ["Manual Gating", "Clustering", "HITL Ensemble", "ASTIR"]
        actual_labels = [btn.text() for btn in panel.nav_buttons]
        assert actual_labels == expected_labels
        assert [btn.text() for btn in panel.dl_nav_buttons] == [
            "MAPS",
            "STELLAR",
            "CellSighter",
            "Nimbus",
        ]

        assert panel.stack.widget(0) == panel.manual_gating
        assert panel.stack.widget(1) == panel.cluster_widget
        assert panel.stack.widget(2) == panel.hitl_ensemble_widget
        assert panel.stack.widget(3) == panel.astir_widget
        assert panel.stack.widget(4) == panel.maps_widget
        panel.close()

    def test_phenotyper_panel_interactive_phenotype_assignment_studio(self, qapp):
        from iris_viewer.widgets.marker_expression import MarkerExpressionDialog
        df = pd.DataFrame({
            "Cluster": [f"Cluster {i % 4}" for i in range(80)],
            "Sample": ["Sample_A"] * 80,
            "CD3": np.random.rand(80),
            "CD8": np.random.rand(80),
            "CD20": np.random.rand(80),
        })

        assigned = []

        def on_assigned(clusters, label):
            assigned.append((clusters, label))

        dialog = MarkerExpressionDialog(
            df=df,
            markers=["CD3", "CD8", "CD20"],
            celltype_col="Cluster",
            current_dataset="All Samples",
            assignment_callback=on_assigned,
        )

        # Check cluster dropdown populated
        assert dialog.combo_active_row.count() == 4
        # Defaults to the first cluster
        assert dialog.combo_active_row.currentData() == "Cluster 0"
        assert dialog._active_row == "Cluster 0"
        assert "20 cells" in dialog.lbl_active_cell_count.text()
        assert dialog._active_row_patch is not None

        # Test stepping next and previous
        dialog._select_next_row()
        assert dialog._active_row == "Cluster 1"
        assert dialog.combo_active_row.currentData() == "Cluster 1"

        dialog._select_prev_row()
        assert dialog._active_row == "Cluster 0"

        # Test selecting a specific cluster
        dialog._set_active_row("Cluster 2", sync_combo=True)
        assert dialog.combo_active_row.currentData() == "Cluster 2"
        assert "Cluster 2" in dialog._active_row
        assert dialog._suggested_phenotype != ""

        # Test using suggestion chip
        dialog._use_suggested_label()
        assert dialog.txt_dialog_pheno.text() == dialog._suggested_phenotype

        # Test applying phenotype
        dialog._apply_phenotype_from_dialog()
        assert len(assigned) == 1
        assert assigned[0][0] == ["Cluster 2"]
        assert assigned[0][1] == dialog._suggested_phenotype
        assert "Assigned" in dialog.lbl_dialog_assign_feedback.text()
        assert "\u2713" not in dialog.lbl_dialog_assign_feedback.text()

        # Test click-on-heatmap row selection simulation
        # Simulate click on row 3 (Cluster 3)
        class DummyMouseEvent:
            inaxes = dialog.ax_heatmap
            button = 1
            x = 100
            y = 100
            xdata = 1.0
            ydata = 3.0

        press_evt = DummyMouseEvent()
        dialog._on_mouse_press(press_evt)
        assert dialog._mouse_click_candidate is not None

        release_evt = DummyMouseEvent()
        dialog._on_mouse_release(release_evt)
        assert dialog._active_row == "Cluster 3"
        assert dialog.combo_active_row.currentData() == "Cluster 3"

        dialog.close()



class TestModularPackageArchitecture:
    """Verifies that all modularized subpackages maintain clean, backward-compatible API contracts."""

    def test_phenotyping_modular_imports(self):
        # Direct modular subpackage imports
        from iris_viewer.widgets.phenotyping import (
            GatingHierarchyNode,
            GatingStudioDialog,
            ManualGatingWidget,
            PhenotyperPanelWidget,
            SampleImpactDialog,
            arcsinh_transform,
            assess_gating_quality,
            compute_optimal_threshold,
            find_sample_column,
            log10_transform,
        )
        assert GatingHierarchyNode is not None
        assert PhenotyperPanelWidget is not None
        assert ManualGatingWidget is not None
        assert GatingStudioDialog is not None
        assert SampleImpactDialog is not None
        assert arcsinh_transform is not None
        assert assess_gating_quality is not None
        assert compute_optimal_threshold is not None
        assert find_sample_column is not None
        assert log10_transform is not None

        # Re-export facade backwards compatibility
        from iris_viewer.widgets.phenotyping_panel import (
            GatingStudioDialog as FacadeStudio,
        )
        from iris_viewer.widgets.phenotyping_panel import (
            ManualGatingWidget as FacadeManual,
        )
        from iris_viewer.widgets.phenotyping_panel import (
            PhenotyperPanelWidget as FacadePanel,
        )
        from iris_viewer.widgets.phenotyping_panel import (
            SampleImpactDialog as FacadeImpact,
        )
        assert FacadePanel is PhenotyperPanelWidget
        assert FacadeManual is ManualGatingWidget
        assert FacadeStudio is GatingStudioDialog
        assert FacadeImpact is SampleImpactDialog

    def test_marker_expression_modular_imports(self):
        from iris_viewer.widgets.marker_expression import (
            IrisMarkerExpressionWidget,
            MarkerExpressionDialog,
            SampleSubsetDialog,
        )
        from iris_viewer.widgets.marker_expression.dialog import MarkerExpressionDialog as Dlg
        from iris_viewer.widgets.marker_expression.subset_dialog import SampleSubsetDialog as SubDlg
        from iris_viewer.widgets.marker_expression.widget import IrisMarkerExpressionWidget as Wgt

        assert MarkerExpressionDialog is Dlg
        assert SampleSubsetDialog is SubDlg
        assert IrisMarkerExpressionWidget is Wgt

    def test_phenotyping_thresholding_and_quality_with_nan_edge_cases(self):
        from iris_viewer.widgets.phenotyping.thresholding import (
            arcsinh_transform,
            assess_gating_quality,
            compute_optimal_threshold,
        )

        # Vector with NaNs, Infs, and zero variance
        v_dirty = np.array([np.nan, 1.0, 1.0, 2.0, 2.0, np.inf, 3.0, 3.0, np.nan])
        v_clean = arcsinh_transform(v_dirty)
        assert len(v_clean) == len(v_dirty)

        # Otsu should produce a finite float threshold despite NaNs
        th = compute_optimal_threshold(v_clean, method="otsu")
        assert np.isfinite(th)

        # Quality readout should produce robust finite score
        label, color, score = assess_gating_quality(v_clean, th)
        assert isinstance(label, str)
        assert color.startswith("#")
        assert np.isfinite(score)




def _make_synthetic_cohort():
    """Create a 2-sample single-cell DataFrame plus a (4, 32, 32) image & label mask."""
    rng = np.random.default_rng(7)
    n_per_sample = 12
    n_total = n_per_sample * 2

    # Build 12 distinct cells with clear T / B / Stromal marker profiles per sample
    types_a = ["T cells"] * 4 + ["B cells"] * 4 + ["Stromal"] * 4
    types_b = ["Unassigned"] * n_per_sample

    cd3 = np.concatenate([
        rng.normal(8.0, 0.4, 4), rng.normal(0.2, 0.1, 4), rng.normal(0.2, 0.1, 4),
        rng.normal(8.0, 0.4, 4), rng.normal(0.2, 0.1, 4), rng.normal(0.2, 0.1, 4),
    ]).clip(0.05)
    cd8 = np.concatenate([
        rng.normal(7.5, 0.4, 4), rng.normal(0.2, 0.1, 4), rng.normal(0.2, 0.1, 4),
        rng.normal(7.5, 0.4, 4), rng.normal(0.2, 0.1, 4), rng.normal(0.2, 0.1, 4),
    ]).clip(0.05)
    cd20 = np.concatenate([
        rng.normal(0.2, 0.1, 4), rng.normal(8.5, 0.4, 4), rng.normal(0.2, 0.1, 4),
        rng.normal(0.2, 0.1, 4), rng.normal(8.5, 0.4, 4), rng.normal(0.2, 0.1, 4),
    ]).clip(0.05)
    vim = np.concatenate([
        rng.normal(0.2, 0.1, 4), rng.normal(0.2, 0.1, 4), rng.normal(9.0, 0.4, 4),
        rng.normal(0.2, 0.1, 4), rng.normal(0.2, 0.1, 4), rng.normal(9.0, 0.4, 4),
    ]).clip(0.05)

    # Spatial grids inside 50 um neighborhood radius
    xs = np.tile(np.array([10.0, 20.0, 30.0, 40.0]), 6)
    ys = np.repeat(np.array([10.0, 25.0, 40.0]), 8)

    df = pd.DataFrame({
        "ObjectNumber": np.arange(1, n_total + 1, dtype=int),
        "Image": ["Sample_A"] * n_per_sample + ["Sample_B"] * n_per_sample,
        "Pos_X": xs,
        "Pos_Y": ys,
        "CD3_mean": cd3,
        "CD8_mean": cd8,
        "CD20_mean": cd20,
        "Vimentin_mean": vim,
        "Ref_CellType": types_a + types_b,
        "True_CellType": types_a * 2,
    })

    # Synthetic (4, 64, 64) image + 6-cell label mask (ObjectNumbers 1..6)
    img = rng.uniform(0.0, 1.0, size=(4, 64, 64)).astype(np.float32)
    mask = np.zeros((64, 64), dtype=np.int32)
    for i in range(6):
        r = 6 + (i // 3) * 26
        c = 6 + (i % 3) * 18
        mask[r : r + 12, c : c + 12] = i + 1
        if i < 3:
            img[0, r : r + 12, c : c + 12] = 10.0  # CD3
            img[1, r : r + 12, c : c + 12] = 9.0   # CD8
        else:
            img[2, r : r + 12, c : c + 12] = 11.0  # CD20

    markers = ["CD3", "CD8", "CD20", "Vimentin"]
    return df, markers, img, mask


def _make_ctx(df: pd.DataFrame, markers: list[str], img: np.ndarray, mask: np.ndarray) -> AppContext:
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

    combo_ref = QComboBox()
    combo_ref.addItems(["Ref_CellType", "True_CellType"])
    cw = SimpleNamespace(combo_ref=combo_ref)
    return AppContext(state=state, control_widget=cw)


def test_phenotyper_panel_eight_tabs_and_header_popout(qapp):
    """Verify 4x2 8-tab navigation bar and context-aware header Pop-up Window routing."""
    df, markers, img, mask = _make_synthetic_cohort()
    ctx = _make_ctx(df, markers, img, mask)
    panel = PhenotyperPanelWidget(ctx=ctx)
    panel.set_data(df=df, markers=markers)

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
    assert len(panel.all_nav_buttons) == 8
    for browse_attr in (
        "btn_maps_browse",
        "btn_stellar_browse",
        "btn_cs_browse",
        "btn_nimbus_browse",
        "btn_hitl_browse_bundle",
    ):
        assert getattr(panel, browse_attr).text() == "Browse"
    assert panel.stack.count() == 8
    assert panel.btn_diagnostics_popout.text() == "⤢ Pop-up Window"

    for idx, btn in enumerate(panel.all_nav_buttons):
        btn.click()
        qapp.processEvents()
        assert panel.stack.currentIndex() == idx
        assert btn.isChecked() is True

    # Tabs other than HITL Ensemble route Pop-up Window to PhenotyperDiagnosticDialog
    panel.all_nav_buttons[0].click()
    qapp.processEvents()
    panel.btn_diagnostics_popout.click()
    qapp.processEvents()
    assert panel.diagnostics_dialog is not None
    assert isinstance(panel.diagnostics_dialog, PhenotyperDiagnosticDialog)
    assert bool(panel.diagnostics_dialog.windowFlags() & Qt.Window)

    # Tab 2 (HITL Ensemble) routes Pop-up Window to HITLEnsembleStudioDialog
    panel.all_nav_buttons[2].click()
    qapp.processEvents()
    panel.btn_diagnostics_popout.click()
    qapp.processEvents()
    assert panel.ensemble_studio_dialog is not None
    assert isinstance(panel.ensemble_studio_dialog, HITLEnsembleStudioDialog)
    assert bool(panel.ensemble_studio_dialog.windowFlags() & Qt.Window)

    panel.ensemble_studio_dialog.close()
    panel.diagnostics_dialog.close()
    panel.close()
    qapp.processEvents()


def test_manual_gating_and_clustering_tabs(qapp):
    """Verify Manual Gating (Tab 0) and Clustering (Tab 1) work and sync reference columns."""
    df, markers, img, mask = _make_synthetic_cohort()
    ctx = _make_ctx(df, markers, img, mask)
    panel = PhenotyperPanelWidget(ctx=ctx)
    panel.set_data(df=df, markers=markers)

    # Manual gating
    mg = panel.manual_gating
    mg.combo_x.setCurrentText("CD3")
    mg.combo_y.setCurrentText("CD8")
    mg.combo_scale.setCurrentText("Linear (Raw)")
    mg.spin_tx.setValue(3.0)
    mg.spin_ty.setValue(3.0)
    mg._apply_gate()
    assert "Ref_CellType" in df.columns

    # Clustering
    panel.combo_cluster_method.setCurrentText("KMeans")
    panel.spin_kmeans_k.setValue(3)
    panel._run_clustering()
    assert "Cluster" in df.columns
    assert panel.list_clusters.count() == 3
    assert "Cluster" in [
        panel.combo_maps_ref_col.itemText(i) for i in range(panel.combo_maps_ref_col.count())
    ]

    panel.close()
    qapp.processEvents()


@pytest.mark.external_phenotyper
def test_astir_tab_yaml_load_and_vi_inference(qapp, tmp_path):
    """Verify ASTIR YAML loading (jackson-2020 format), VI bridge, and column propagation."""
    pytest.importorskip("torch")
    df, markers, img, mask = _make_synthetic_cohort()
    ctx = _make_ctx(df, markers, img, mask)
    panel = PhenotyperPanelWidget(ctx=ctx)
    panel.set_data(df=df, markers=markers)

    yaml_file = tmp_path / "test_markers.yml"
    yaml_file.write_text(
        """
cell_states:
  ACTIVATED:
    - CD8
cell_types:
  T cells:
    - CD3
    - CD8
  B cells:
    - CD20
  Stromal:
    - Vimentin
hierarchy:
  Lymphoid:
    - T cells
    - B cells
""".strip(),
        encoding="utf-8",
    )

    assert panel.btn_load_astir_yaml.text() == "Load Marker Config"
    loaded_panel = panel.load_astir_yaml(str(yaml_file))
    assert len(loaded_panel.rules) == 3
    assert "3 cell types" in panel.lbl_astir_yaml_summary.text()

    panel.spin_astir_epochs.setValue(10)
    panel._run_astir()

    assert "ASTIR_CellType" in df.columns
    assert "ASTIR_CellType_Confidence" in df.columns
    assert df["ASTIR_CellType_Confidence"].between(0.0, 1.0).all()
    assert "ASTIR_CellType" in ctx.state.master_df.columns
    assert "ASTIR_CellType" in ctx.state.resolved_dfs["Sample_A"].columns
    assert "ASTIR_CellType" in ctx.state.current_mapped_df.columns
    assert ctx.control_widget.combo_ref.findText("ASTIR_CellType") >= 0

    # Also test direct ASTIRBackend fit/predict bridge & auto-refit
    from iris_viewer.engine.phenotyping.astir_backend import ASTIRBackend

    backend = ASTIRBackend()
    ct_panel = CellTypePanel(
        rules=[
            CellTypeRule("T cells", markers_positive=["CD3", "CD8"]),
            CellTypeRule("B cells", markers_positive=["CD20"]),
        ]
    )
    preds1 = backend.predict(df, cell_type_panel=ct_panel, max_epochs=5)
    assert len(preds1) == len(df)
    df_shifted = df.copy()
    df_shifted["CD3_mean"] = df["CD20_mean"]
    df_shifted["CD20_mean"] = df["CD3_mean"]
    preds2 = backend.predict(df_shifted, cell_type_panel=ct_panel, max_epochs=5)
    assert len(preds2) == len(df_shifted)

    panel.close()
    qapp.processEvents()


@pytest.mark.external_phenotyper
def test_maps_tab_trained_checkpoint_and_fallback(qapp, tmp_path):
    """Verify true MAPS MLP UI controls plus Fallback, Trained, and Checkpoint modes."""
    pytest.importorskip("torch")
    df, markers, img, mask = _make_synthetic_cohort()
    ctx = _make_ctx(df, markers, img, mask)
    panel = PhenotyperPanelWidget(ctx=ctx)
    panel.set_data(df=df, markers=markers)

    # Confirm GAT/GCN/radius inaccurate wording was removed
    maps_texts = " ".join(lbl.text() for lbl in panel.maps_widget.findChildren(type(panel.lbl_maps_status)))
    assert "GAT" not in maps_texts and "GCN" not in maps_texts
    assert [
        panel.combo_maps_mode.itemText(i) for i in range(panel.combo_maps_mode.count())
    ] == ["Train from Reference Column", "Load Checkpoint (.pt)", "Marker-Rule Fallback"]

    # 1. Marker-Rule Fallback
    panel.combo_maps_mode.setCurrentText("Marker-Rule Fallback")
    panel.txt_maps_col.setText("MAPS_Fallback")
    panel._run_maps()
    assert "MAPS_Fallback" in df.columns
    assert "MAPS_Fallback_Confidence" in df.columns

    # 2. Train from Reference Column
    panel.combo_maps_mode.setCurrentText("Train from Reference Column")
    panel.combo_maps_ref_col.setCurrentText("True_CellType")
    panel.spin_maps_hidden.setValue(32)
    panel.spin_maps_epochs.setValue(5)
    panel.txt_maps_col.setText("MAPS_CellType")
    panel._run_maps()
    assert "MAPS_CellType" in df.columns
    assert "MAPS_CellType_Confidence" in df.columns
    assert set(df["MAPS_CellType"].unique()).issubset({"T cells", "B cells", "Stromal"})

    # 3. Load Checkpoint (.pt)
    from iris_phenotyper.maps import MAPSPhenotyper

    ckpt_path = tmp_path / "maps_ckpt.pt"
    maps_model = MAPSPhenotyper(
        hidden_dim=32,
        max_epochs=5,
        min_epochs=2,
        patience=3,
        val_fraction=0.0,
        device="cpu",
    )
    maps_model.fit(
        df,
        label_col="True_CellType",
        feature_cols=["CD3_mean", "CD8_mean", "CD20_mean", "Vimentin_mean"],
    )
    maps_model.save(ckpt_path)

    panel.combo_maps_mode.setCurrentText("Load Checkpoint (.pt)")
    panel.edit_maps_ckpt.setText(str(ckpt_path))
    panel.txt_maps_col.setText("MAPS_Ckpt")
    panel._run_maps()
    assert "MAPS_Ckpt" in df.columns
    assert "MAPS_Ckpt_Confidence" in df.columns

    # Also test MAPSBackend direct fit/predict
    from iris_viewer.engine.phenotyping.maps_backend import MAPSBackend

    mb = MAPSBackend()
    mb.fit(
        df,
        label_col="True_CellType",
        feature_cols=["CD3_mean", "CD8_mean", "CD20_mean", "Vimentin_mean"],
        hidden_dim=32,
        max_epochs=4,
        min_epochs=2,
        val_fraction=0.0,
        device="cpu",
    )
    out = mb.predict(df)
    assert len(out) == len(df)

    panel.close()
    qapp.processEvents()


@pytest.mark.external_phenotyper
def test_stellar_tab_transfer_and_novelty(qapp):
    """Verify STELLAR reference -> target transfer, IsNovel flag, and state propagation."""
    pytest.importorskip("torch")
    df, markers, img, mask = _make_synthetic_cohort()
    ctx = _make_ctx(df, markers, img, mask)
    panel = PhenotyperPanelWidget(ctx=ctx)
    panel.set_data(df=df, markers=markers)

    panel.combo_stellar_ref_col.setCurrentText("Ref_CellType")
    panel.spin_stellar_dist.setValue(50.0)
    panel.spin_stellar_epochs.setValue(3)
    panel.spin_stellar_seed_classes.setValue(2)
    panel.spin_stellar_novel_thresh.setValue(0.80)
    panel._run_stellar()

    assert "STELLAR_CellType" in df.columns
    assert "STELLAR_CellType_Confidence" in df.columns
    assert "STELLAR_CellType_IsNovel" in df.columns
    assert df["STELLAR_CellType_IsNovel"].dtype == bool
    # Target cells (Sample_B) received predictions
    tgt_labels = df.loc[df["Image"] == "Sample_B", "STELLAR_CellType"]
    assert (tgt_labels != "Unassigned").all()
    assert ctx.control_widget.combo_ref.findText("STELLAR_CellType") >= 0
    assert ctx.control_widget.combo_ref.currentText() == "STELLAR_CellType"
    assert "STELLAR_CellType" in ctx.state.master_df.columns
    assert "STELLAR_CellType" in ctx.state.resolved_dfs["Sample_B"].columns
    assert "STELLAR_CellType" in ctx.state.current_mapped_df.columns
    assert "STELLAR_CellType_IsNovel" in ctx.state.master_df.columns

    panel.close()
    qapp.processEvents()


@pytest.mark.external_phenotyper
def test_cellsighter_tab_train_and_predict_fast(qapp, tmp_path):
    """Verify CellSighter tab trains & predicts quickly on active image + mask."""
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    df, markers, img, mask = _make_synthetic_cohort()
    # Align first 6 rows of df to Sample_A mask IDs 1..6
    df_cs = df.iloc[:6].copy()
    df_cs["Image"] = "Sample_A"
    df_cs["ObjectNumber"] = [1, 2, 3, 4, 5, 6]
    df_cs["Ref_CellType"] = ["T cells", "T cells", "T cells", "B cells", "B cells", "B cells"]

    ctx = _make_ctx(df_cs, markers, img, mask)
    ctx.state.get_active_masks = MagicMock(return_value=(mask, None))

    panel = PhenotyperPanelWidget(ctx=ctx)
    panel.set_data(df=df_cs, markers=markers)

    panel.combo_cs_mode.setCurrentText("Train on Reference Column")
    panel.combo_cs_ref_col.setCurrentText("Ref_CellType")
    panel.spin_cs_crop_size.setValue(16)
    panel.spin_cs_crop_input_size.setValue(12)
    panel.combo_cs_norm.setCurrentText("quantile")
    panel.spin_cs_epochs.setValue(1)
    panel.spin_cs_lr.setValue(1e-3)
    panel._run_cellsighter()

    ctx.state.get_active_masks.assert_called()
    assert "CellSighter_CellType" in df_cs.columns
    assert "CellSighter_CellType_Confidence" in df_cs.columns
    assert df_cs["CellSighter_CellType_Confidence"].between(0.0, 1.0).all()
    assert set(df_cs["CellSighter_CellType"].unique()).issubset({"T cells", "B cells"})

    panel.close()
    qapp.processEvents()


@pytest.mark.external_phenotyper
def test_nimbus_tab_positivity_columns_and_default_ckpt(
    qapp, monkeypatch, iris_benchmarks_dir: Path
):
    """Verify Nimbus default V1.pt path, U-Net inference, and positivity columns."""
    torch = pytest.importorskip("torch")

    from iris_phenotyper.nimbus.pipeline import _get_unet_classes

    df, markers, img, mask = _make_synthetic_cohort()
    df_nb = df.iloc[:6].copy()
    df_nb["Image"] = "Sample_A"
    df_nb["ObjectNumber"] = [1, 2, 3, 4, 5, 6]

    ctx = _make_ctx(df_nb, markers, img, mask)
    panel = PhenotyperPanelWidget(ctx=ctx)
    panel.set_data(df=df_nb, markers=markers)

    expected_v1 = next(
        (
            cand
            for cand in (
                iris_benchmarks_dir / "nimbus" / "upstream_repo" / "src" / "nimbus_inference" / "assets" / "V1.pt",
                iris_benchmarks_dir / "nimbus" / "checkpoints" / "V1.pt",
            )
            if cand.is_file()
        ),
        None,
    )
    if expected_v1 is not None and not panel.edit_nimbus_ckpt.text().endswith(".cache/iris/nimbus/checkpoints/V1.pt"):
        assert Path(panel.edit_nimbus_ckpt.text()).is_file()

    # Swap heavy 142MB V1.pt load with a lightweight fresh NimbusUNet for fast unit testing
    tiny_unet = _get_unet_classes()["NimbusUNet"](filters_root=8, padding="reflect").eval()
    monkeypatch.setattr(
        "iris_phenotyper.nimbus.pipeline.load_nimbus_model",
        lambda **_kwargs: (tiny_unet, torch.device("cpu"), None),
    )

    panel.chk_nimbus_tta.setChecked(False)
    panel.spin_nimbus_quantile.setValue(0.999)
    panel.spin_nimbus_pos_thresh.setValue(0.50)
    panel.combo_nimbus_mode.setCurrentText("Panel Marker Rules")
    panel._run_nimbus()

    assert not panel.lbl_nimbus_status.text().startswith("Nimbus error"), panel.lbl_nimbus_status.text()
    assert "Nimbus_CellType" in df_nb.columns
    assert "Nimbus_CellType_Confidence" in df_nb.columns
    for m in markers:
        pos_col = f"{m}_nimbus_positivity"
        assert pos_col in df_nb.columns
        assert df_nb[pos_col].between(0.0, 1.0).all()
        assert pos_col in ctx.state.master_df.columns

    panel.close()
    qapp.processEvents()


@pytest.mark.slow_regression
def test_diagnostics_dialog_all_tabs_and_publication_studio(qapp):
    """Verify PhenotyperDiagnosticDialog tabs, concordance math, and Publication Studio."""
    df, markers, _, _ = _make_synthetic_cohort()
    df["Method_A_CellType"] = ["T cells"] * 8 + ["B cells"] * 8 + ["Stromal"] * 8
    df["Method_B_CellType"] = ["T cells"] * 6 + ["B cells"] * 10 + ["Stromal"] * 8
    df["Method_B_CellType_Confidence"] = np.linspace(0.25, 0.98, len(df))
    df["STELLAR_CellType"] = ["T cells"] * 8 + ["B cells"] * 8 + ["Novel_1"] * 8
    df["STELLAR_CellType_Confidence"] = np.linspace(0.30, 0.95, len(df))
    df["STELLAR_CellType_IsNovel"] = [False] * 16 + [True] * 8
    for m in markers:
        df[f"{m}_nimbus_positivity"] = np.linspace(0.1, 0.9, len(df))

    dlg = PhenotyperDiagnosticDialog(df=df)
    assert bool(dlg.windowFlags() & Qt.Window)

    # Tab 0: Confidence & Novelty
    dlg.tabs.setCurrentIndex(0)
    dlg.combo_conf_col.setCurrentText("STELLAR_CellType_Confidence")
    dlg.combo_novel_col.setCurrentText("STELLAR_CellType_IsNovel")
    dlg._render_confidence_tab()
    assert "8 / 24" in dlg.lbl_conf_summary.text()

    studio0 = dlg.open_publication_studio()
    assert studio0 is not None
    assert bool(studio0.windowFlags() & Qt.Window)
    studio0.close()

    # Tab 1: Nimbus Positivity Heatmap
    dlg.tabs.setCurrentIndex(1)
    dlg.combo_nimbus_group.setCurrentText("Method_A_CellType")
    dlg._render_nimbus_tab()
    assert dlg._cached_nimbus_df is not None
    assert dlg._cached_nimbus_df.shape == (3, len(markers))

    studio1 = dlg.open_publication_studio()
    assert studio1 is not None
    studio1.close()

    # Tab 2: Method Concordance Matrix
    dlg.tabs.setCurrentIndex(2)
    dlg.combo_conc_a.setCurrentText("Method_A_CellType")
    dlg.combo_conc_b.setCurrentText("Method_B_CellType")
    dlg._render_concordance_tab()

    conc = dlg.compute_concordance("Method_A_CellType", "Method_B_CellType")
    assert conc["n_cells"] == 24
    assert conc["accuracy"] == pytest.approx(22.0 / 24.0)
    assert conc["agreement_rate"] == pytest.approx(22.0 / 24.0)
    assert 0.0 < conc["cohens_kappa"] < 1.0
    assert "Cohen's Kappa" in dlg.lbl_conc_metrics.text()

    studio2 = dlg.open_publication_studio()
    assert studio2 is not None
    assert studio2.stats_df is not None
    studio2.close()

    dlg.close()
    qapp.processEvents()


@pytest.mark.slow_regression
def test_marker_expression_dialog_publication_studio(qapp):
    """Verify MarkerExpressionDialog Publication Studio launch & live re-rendering."""
    df, markers, _, _ = _make_synthetic_cohort()
    dlg = MarkerExpressionDialog(
        df=df,
        markers=markers,
        celltype_col="True_CellType",
        current_dataset="All Samples",
    )
    assert dlg.btn_pub_studio.text() == "Figure Studio"
    assert dlg.btn_subset.text() == "Choose Samples"
    assert dlg.btn_save_fig.text() == "Export Figure"
    assert dlg.btn_save_csv.text() == "Export CSV"
    w_expr = IrisMarkerExpressionWidget()
    try:
        assert w_expr.btn_subset.text() == "Subsets"
    finally:
        w_expr.close()

    studio = dlg.open_publication_studio()
    assert studio is not None
    assert bool(studio.windowFlags() & Qt.Window)
    assert studio.summary_df is not None
    assert list(studio.summary_df.columns) == markers
    assert len(studio.figure.axes) >= 1

    # Switch theme and DPI via sidebar to verify plot_fn re-renders cleanly
    studio.sidebar.combo_theme.setCurrentText("Classic White")
    studio.sidebar.combo_dpi.setCurrentText("600")
    qapp.processEvents()
    assert studio.config.theme == "Classic White"
    assert studio.config.dpi == 600

    studio.close()
    dlg.close()
    qapp.processEvents()


def _make_sample_features_df() -> pd.DataFrame:
    """Create synthetic single-cell extracted features using extract_cell_features."""
    mask = np.zeros((40, 40), dtype=np.int32)
    mask[2:10, 2:10] = 1
    mask[12:20, 12:20] = 2
    mask[22:30, 22:30] = 3
    mask[2:10, 22:30] = 4
    mask[22:30, 2:10] = 5
    mask[32:38, 12:20] = 6

    raw = np.zeros((3, 40, 40), dtype=np.float32)
    # Channel 0: DAPI, Channel 1: CD3, Channel 2: CD8
    raw[0] = 50.0
    raw[1, 2:10, 2:10] = 100.0
    raw[1, 12:20, 12:20] = 95.0
    raw[1, 22:30, 22:30] = 5.0
    raw[2, 2:10, 2:10] = 90.0
    raw[2, 12:20, 12:20] = 5.0
    raw[2, 22:30, 22:30] = 85.0

    df = extract_cell_features(mask, raw, markers=["DAPI", "CD3", "CD8"])
    df["Image"] = ["Sample_A", "Sample_A", "Sample_A", "Sample_B", "Sample_B", "Sample_B"]
    return df




def test_ensemble_results_to_dataframe_without_and_with_object_number():
    ens = PhenotypingEnsemble(min_probability_threshold=0.0)
    preds = {
        "ASTIR": {
            10: {"Tumor": 0.9, "T cell": 0.1},
            20: {"Tumor": 0.2, "T cell": 0.8},
            30: {"Tumor": 0.7, "T cell": 0.3},
        }
    }
    final_types, confs, per_method = ens.vote(preds, strategy="soft_vote")

    # Without ObjectNumber, non-contiguous integer index
    df_idx = pd.DataFrame({"CD3": [0.1, 5.0, 0.2]}, index=[10, 20, 30])
    out_idx = ens.results_to_dataframe(df_idx, final_types, confs, per_method)
    assert list(out_idx["cell_type"]) == ["Tumor", "T cell", "Tumor"]
    assert list(out_idx["ASTIR_cell_type"]) == ["Tumor", "T cell", "Tumor"]
    assert list(out_idx["cell_type_confidence"]) == pytest.approx([0.9, 0.8, 0.7])

    # With ObjectNumber
    df_obj = pd.DataFrame({"ObjectNumber": [30, 10, 20], "CD3": [0.2, 0.1, 5.0]})
    out_obj = ens.results_to_dataframe(df_obj, final_types, confs, per_method)
    assert list(out_obj["cell_type"]) == ["Tumor", "Tumor", "T cell"]
    assert list(out_obj["ASTIR_cell_type"]) == ["Tumor", "Tumor", "T cell"]

@pytest.mark.external_phenotyper
def test_astir_backend_refits_when_dataframe_changes(monkeypatch):
    from iris_viewer.engine.phenotyping.astir_backend import ASTIRBackend

    fit_calls = []

    class _FakeAstirModel:
        def __init__(self, expr: pd.DataFrame, type_dict: dict):
            self.expr = expr
            self.type_dict = type_dict

        def fit_type(self, **_kwargs):
            fit_calls.append(self.expr.copy())

        def get_celltype_probabilities(self) -> pd.DataFrame:
            # Return probability proportional to CD3_mean vs CD20_mean of fitted expr
            p_t = np.where(self.expr["CD3"].to_numpy() > self.expr["CD20"].to_numpy(), 0.9, 0.1)
            return pd.DataFrame({"T_cell": p_t, "B_cell": 1.0 - p_t}, index=self.expr.index)

    fake_astir_mod = types.ModuleType("astir")
    fake_astir_mod.Astir = _FakeAstirModel

    panel = CellTypePanel(
        rules=[
            CellTypeRule("T_cell", markers_positive=["CD3"]),
            CellTypeRule("B_cell", markers_positive=["CD20"]),
        ]
    )
    df1 = pd.DataFrame(
        {"ObjectNumber": [1, 2], "CD3_mean": [10.0, 0.1], "CD20_mean": [0.1, 10.0]}
    )
    df2 = pd.DataFrame(
        {"ObjectNumber": [1, 2], "CD3_mean": [0.1, 10.0], "CD20_mean": [10.0, 0.1]}
    )

    monkeypatch.setitem(sys.modules, "astir", fake_astir_mod)
    backend = ASTIRBackend()
    backend.fit(df1, cell_type_panel=panel)
    assert len(fit_calls) == 1

    # Same df -> uses cached model without refitting
    p1 = backend.predict(df1, cell_type_panel=panel)
    assert len(fit_calls) == 1
    assert p1[1]["T_cell"] == pytest.approx(0.9)
    assert p1[2]["B_cell"] == pytest.approx(0.9)

    # Different values on df2 -> automatically refits instead of returning stale probs
    p2 = backend.predict(df2, cell_type_panel=panel)
    assert len(fit_calls) == 2
    assert p2[1]["B_cell"] == pytest.approx(0.9)
    assert p2[2]["T_cell"] == pytest.approx(0.9)




def test_resolve_marker_col_and_transform_values():
    from iris_viewer.widgets.phenotyping.thresholding import (
        resolve_marker_col,
        transform_values,
    )

    df = pd.DataFrame(
        {
            "DAPI": [1.0, 2.0],
            "CD3_mean": [10.0, 20.0],
            "CD8_median": [5.0, 15.0],
            "PanCK_Mean": [3.0, 7.0],
        }
    )
    assert resolve_marker_col(df, "DAPI") == "DAPI"
    assert resolve_marker_col(df, "CD3") == "CD3_mean"
    assert resolve_marker_col(df, "CD8", preferred_stat="median") == "CD8_median"
    assert resolve_marker_col(df, "CD8", preferred_stat="mean") is None
    assert resolve_marker_col(df, "dapi") == "DAPI"
    assert resolve_marker_col(df, "panck") == "PanCK_Mean"
    assert resolve_marker_col(df, "MissingMarker") is None

    arr = np.array([0.0, 5.0, 10.0])
    np.testing.assert_allclose(
        transform_values(arr, "Arcsinh (Cofactor = 5)"),
        np.arcsinh(arr / 5.0),
    )
    np.testing.assert_allclose(
        transform_values(arr, "Log10(1 + x)"),
        np.log10(arr + 1.0),
    )
    np.testing.assert_allclose(transform_values(arr, "Linear (Raw)"), arr)
    np.testing.assert_allclose(
        transform_values(arr, "Min-Max Normalized"),
        np.array([0.0, 0.5, 1.0]),
    )
    # Constant array in Min-Max should not produce NaNs
    np.testing.assert_allclose(
        transform_values(np.array([4.0, 4.0]), "Min-Max Normalized"),
        np.array([0.0, 0.0]),
    )

def test_extracted_features_work_end_to_end_in_gating_phenotyper_expression(qapp):
    from iris_viewer.widgets.marker_expression import (
        IrisMarkerExpressionWidget,
        MarkerExpressionDialog,
    )
    from iris_viewer.widgets.phenotyping.panel import PhenotyperPanelWidget

    df = _make_sample_features_df()
    markers = ["DAPI", "CD3", "CD8"]

    state = ViewerAppState()
    state.features_df = df
    state.markers = markers
    ctx = AppContext(state=state)

    # PhenotyperPanelWidget & ManualGatingWidget
    panel = PhenotyperPanelWidget(ctx=ctx)
    panel.set_data(df=df, markers=markers)
    mg = panel.manual_gating

    mg.combo_x.setCurrentText("CD3")
    mg.combo_y.setCurrentText("CD8")
    mg.combo_scale.setCurrentText("Linear (Raw)")
    mg._auto_threshold("x", "otsu")
    mg.spin_tx.setValue(50.0)
    mg.spin_ty.setValue(50.0)
    mg._apply_gate()
    assert "Manual_Gate" in df.columns
    assert (df["Manual_Gate"] == "CD3+ CD8+").sum() >= 1

    # GatingStudioDialog opens cleanly on extracted features
    mg.open_popup_window(0)
    assert mg.popup_dialog is not None
    mg.popup_dialog._render_plot()
    mg.popup_dialog.close()

    # Clustering
    assert panel.list_cluster_markers.count() == 3
    panel.combo_cluster_method.setCurrentText("KMeans")
    panel.spin_kmeans_k.setValue(2)
    panel._run_clustering()
    assert "Cluster" in df.columns

    # MarkerExpressionWidget & Dialog
    mw = IrisMarkerExpressionWidget()
    mw.set_data(df=df, markers=markers, celltype_col="Cluster")
    dlg = MarkerExpressionDialog(
        df=df,
        markers=markers,
        celltype_col="Cluster",
        current_dataset="All Samples",
    )
    assert dlg.cached_matrix is not None
    assert list(dlg.cached_matrix.columns) == markers

    dlg.close()
    mw.close()
    panel.close()


@pytest.mark.external_phenotyper
def test_extracted_features_in_external_astir_and_maps(qapp):
    pytest.importorskip("torch")
    from iris_viewer.widgets.phenotyping.panel import PhenotyperPanelWidget

    df = _make_sample_features_df()
    markers = ["DAPI", "CD3", "CD8"]

    state = ViewerAppState()
    state.features_df = df
    state.markers = markers
    ctx = AppContext(state=state)

    panel = PhenotyperPanelWidget(ctx=ctx)
    try:
        panel.set_data(df=df, markers=markers)

        panel._run_astir()
        assert "ASTIR_CellType" in df.columns

        panel._run_maps()
        assert "MAPS_CellType" in df.columns
    finally:
        panel.close()

def test_joint_nan_filtering_prevents_misalignment(qapp):
    from iris_viewer.widgets.phenotyping.manual_gating import ManualGatingWidget

    # Row 0: X is NaN, Y is 100. Row 1: X is 100, Y is NaN.
    # Rows 2-5: jointly finite.
    df = pd.DataFrame(
        {
            "CD3": [np.nan, 100.0, 0.0, 0.0, 10.0, 10.0],
            "CD8": [100.0, np.nan, 0.0, 0.0, 10.0, 10.0],
            "DAPI": [1.0, 1.0, 1.0, np.nan, 1.0, 1.0],
        }
    )
    state = ViewerAppState()
    state.features_df = df
    ctx = AppContext(state=state)
    mg = ManualGatingWidget(ctx=ctx)
    mg.set_data(df=df, markers=["CD3", "CD8", "DAPI"])
    mg.combo_scale.setCurrentText("Linear (Raw)")
    mg.spin_tx.setValue(5.0)
    mg.spin_ty.setValue(5.0)

    # In preview, only 4 jointly finite rows (rows 2..5) remain;
    # row 0 and row 1 must NOT be paired into a false (100, 100) cell!
    assert "Q2 (CD3+ CD8+): 2 " in mg.lbl_quad_info.text()

    mg.open_popup_window(0)
    studio = mg.popup_dialog
    studio.combo_scale.setCurrentText("Linear (Raw)")
    studio.spin_tx.setValue(5.0)
    studio.spin_ty.setValue(5.0)
    studio._render_plot()
    # Q2 cell text in quadrant table should show exactly 2 cells (50.0%), NOT 3!
    assert studio.table_quads.item(1, 1).text().startswith("2 (50.0%)")

    # Test 3D mode joint filtering doesn't raise and aligns all 3 axes
    studio.combo_mode.setCurrentText("3D Trivariate Scatter")
    studio._render_plot()
    coll = studio.ax.collections[0]
    assert len(coll.get_offsets()) == 3  # rows 2, 4, 5 have finite DAPI as well

    # Test 1D mode
    studio.combo_mode.setCurrentText("1D Histogram")
    studio._render_plot()

    studio.close()
    mg.close()

def test_manual_gating_respects_combo_scale_and_view_tree_tab(qapp):
    from iris_viewer.widgets.phenotyping.manual_gating import ManualGatingWidget

    df = pd.DataFrame({"CD3": [0.0, 0.0, 100.0, 100.0], "CD8": [0.0, 0.0, 100.0, 100.0]})
    state = ViewerAppState()
    state.features_df = df
    ctx = AppContext(state=state)
    mg = ManualGatingWidget(ctx=ctx)
    mg.set_data(df=df, markers=["CD3", "CD8"])

    mg.combo_scale.setCurrentText("Linear (Raw)")
    assert mg.spin_tx.value() > 10.0  # linear threshold sits near ~50, not arcsinh ~2

    mg.combo_scale.setCurrentText("Min-Max Normalized")
    assert 0.0 <= mg.spin_tx.value() <= 1.0

    # Click Hierarchy Tree button -> opens tab index 1
    mg.btn_view_tree.click()
    assert mg.popup_dialog is not None
    assert mg.popup_dialog.tabs.currentIndex() == 1

    # Click Pop-up Window button -> opens tab index 0
    mg.btn_popout.click()
    assert mg.popup_dialog.tabs.currentIndex() == 0

    mg.popup_dialog.close()
    mg.close()

def test_marker_expression_dialog_export_csv_zscore_vs_raw(qapp, tmp_path):
    from iris_viewer.widgets.marker_expression.dialog import MarkerExpressionDialog

    df = pd.DataFrame(
        {
            "Cluster": ["C0", "C0", "C1", "C1", "C2", "C2"],
            "CD3_mean": [10.0, 10.0, 20.0, 20.0, 30.0, 30.0],
            "CD8_mean": [100.0, 100.0, 200.0, 200.0, 300.0, 300.0],
        }
    )
    dlg = MarkerExpressionDialog(
        df=df,
        markers=["CD3", "CD8"],
        celltype_col="Cluster",
        current_dataset="All Samples",
        current_mode="Z-Score (Per Marker)",
    )

    z_csv = tmp_path / "zscore.csv"
    with (
        patch.object(QFileDialog, "getSaveFileName", return_value=(str(z_csv), "")),
        patch.object(QMessageBox, "information"),
    ):
        dlg.export_csv()

    z_df = pd.read_csv(z_csv, index_col=0)
    assert z_df["CD3"].mean() == pytest.approx(0.0, abs=1e-6)
    assert z_df["CD8"].std(ddof=0) == pytest.approx(1.0, abs=1e-6)

    dlg.combo_mode.setCurrentText("Raw Mean Intensity")
    raw_csv = tmp_path / "raw.csv"
    with (
        patch.object(QFileDialog, "getSaveFileName", return_value=(str(raw_csv), "")),
        patch.object(QMessageBox, "information"),
    ):
        dlg.export_csv()

    raw_df = pd.read_csv(raw_csv, index_col=0)
    np.testing.assert_allclose(raw_df["CD3"].to_numpy(), [10.0, 20.0, 30.0])
    np.testing.assert_allclose(raw_df["CD8"].to_numpy(), [100.0, 200.0, 300.0])
    dlg.close()



def test_sample_impact_dialog_sample_selected_wired(qapp):
    from iris_viewer.widgets.image_control import ImageControlWidget
    from iris_viewer.widgets.phenotyping.manual_gating import ManualGatingWidget

    df = _make_sample_features_df()
    state = ViewerAppState()
    state.features_df = df
    cw = ImageControlWidget(viewer=None)
    cw.update_sample_list(["Sample_A", "Sample_B"])
    assert cw.combo_sample.currentText() == "Sample_A"

    ctx = AppContext(state=state, control_widget=cw)
    mg = ManualGatingWidget(ctx=ctx)
    mg.set_data(df=df, markers=["DAPI", "CD3", "CD8"])

    mg.open_impact_window()
    mg.impact_dialog.sampleSelected.emit("Sample_B")
    assert cw.combo_sample.currentText() == "Sample_B"

    mg.open_popup_window(0)
    mg.popup_dialog._open_impact_window()
    mg.popup_dialog.impact_dialog.sampleSelected.emit("Sample_A")
    assert cw.combo_sample.currentText() == "Sample_A"

    mg.popup_dialog.impact_dialog.close()
    mg.popup_dialog.close()
    mg.impact_dialog.close()
    mg.close()
    cw.close()



def _make_fake_worker_harness():
    """Return tracked worker list, fake thread_worker decorator, and tracker callback."""
    tracked = []

    class _Sig:
        def __init__(self):
            self._cbs = []

        def connect(self, cb):
            self._cbs.append(cb)

        def emit(self, *args):
            for cb in self._cbs:
                cb(*args)

    class _FakeWorker:
        def __init__(self, fn):
            self._fn = fn
            self.returned = _Sig()
            self.finished = _Sig()
            self.errored = _Sig()

        def start(self):
            try:
                res = self._fn()
            except Exception as exc:
                self.errored.emit(exc)
            else:
                self.returned.emit(res)
            finally:
                self.finished.emit()

    def _fake_thread_worker(fn):
        return lambda: _FakeWorker(fn)

    def _track_worker(worker, on_error=None, **_kwargs):
        tracked.append(worker)
        if on_error:
            worker.errored.connect(on_error)
        return worker

    return tracked, _fake_thread_worker, _track_worker


@pytest.mark.slow_regression
def test_phenotyper_panel_async_workers_and_sync_fallback(qapp, monkeypatch):
    import napari.qt

    from iris_viewer.widgets.phenotyping.panel import PhenotyperPanelWidget

    df = _make_sample_features_df()
    markers = ["DAPI", "CD3", "CD8"]

    # 1. Synchronous fallback when ctx is None
    panel_sync = PhenotyperPanelWidget(ctx=None)
    panel_sync.manual_gating.set_data(df=df, markers=markers)
    panel_sync.manual_gating.get_active_dataframe = lambda: df
    panel_sync._sync_clustering_markers()
    panel_sync.combo_cluster_method.setCurrentText("KMeans")
    panel_sync.spin_kmeans_k.setValue(2)
    panel_sync._run_clustering()
    assert panel_sync.btn_run_cluster.isEnabled() is True
    assert "Cluster" in df.columns
    panel_sync.close()

    # 2. Async dispatch via thread_worker when ctx & track_worker are present
    tracked, _fake_thread_worker, _track_worker = _make_fake_worker_harness()

    df_async = _make_sample_features_df()
    state = ViewerAppState()
    state.features_df = df_async
    ctx = AppContext(state=state, track_worker=_track_worker)

    panel_async = PhenotyperPanelWidget(ctx=ctx)
    panel_async.set_data(df=df_async, markers=markers)
    panel_async.combo_cluster_method.setCurrentText("KMeans")
    panel_async.spin_kmeans_k.setValue(2)

    monkeypatch.setattr(napari.qt, "thread_worker", _fake_thread_worker)
    panel_async._run_clustering()

    assert len(tracked) == 1
    assert "Cluster" in df_async.columns
    assert panel_async.btn_run_cluster.isEnabled() is True

    # 3. Verify error callback re-enables buttons on failure
    def _failing_kmeans(*_args, **_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(
        "iris_phenotyper.clustering.run_minibatch_kmeans",
        _failing_kmeans,
    )
    panel_async.combo_cluster_method.setCurrentText("KMeans")
    panel_async._run_clustering()
    assert panel_async.btn_run_cluster.isEnabled() is True
    assert "failed" in panel_async.lbl_cluster_status.text().lower()
    panel_async.close()


@pytest.mark.external_phenotyper
def test_phenotyper_panel_external_astir_maps_workers(qapp, monkeypatch):
    pytest.importorskip("torch")
    import napari.qt

    from iris_viewer.widgets.phenotyping.panel import PhenotyperPanelWidget

    df = _make_sample_features_df()
    markers = ["DAPI", "CD3", "CD8"]

    # 1. Synchronous fallback when ctx is None
    panel_sync = PhenotyperPanelWidget(ctx=None)
    panel_sync.manual_gating.set_data(df=df, markers=markers)
    panel_sync.manual_gating.get_active_dataframe = lambda: df
    panel_sync._run_astir()
    assert panel_sync.btn_run_astir.isEnabled() is True
    assert "ASTIR_CellType" in df.columns

    panel_sync._run_maps()
    assert panel_sync.btn_run_maps.isEnabled() is True
    assert "MAPS_CellType" in df.columns
    panel_sync.close()

    # 2. Async dispatch via thread_worker when ctx & track_worker are present
    tracked, _fake_thread_worker, _track_worker = _make_fake_worker_harness()

    df_async = _make_sample_features_df()
    state = ViewerAppState()
    state.features_df = df_async
    ctx = AppContext(state=state, track_worker=_track_worker)

    panel_async = PhenotyperPanelWidget(ctx=ctx)
    panel_async.set_data(df=df_async, markers=markers)

    monkeypatch.setattr(napari.qt, "thread_worker", _fake_thread_worker)
    panel_async._run_astir()
    panel_async._run_maps()

    assert len(tracked) == 2
    assert "ASTIR_CellType" in df_async.columns
    assert "MAPS_CellType" in df_async.columns
    assert panel_async.btn_run_astir.isEnabled() is True
    assert panel_async.btn_run_maps.isEnabled() is True

    # 3. Verify error callback re-enables buttons on failure
    def _failing_astir(*_args, **_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(
        "iris_viewer.engine.phenotyping.astir_backend.ASTIRBackend.predict",
        _failing_astir,
    )
    panel_async._run_astir()
    assert panel_async.btn_run_astir.isEnabled() is True
    assert "error" in panel_async.lbl_astir_status.text().lower()
    panel_async.close()


def _make_r18_phenotyper_ctx(
    df: pd.DataFrame,
    markers: List[str],
    *,
    img: np.ndarray | None = None,
    mask: np.ndarray | None = None,
    sample_name: str = "Core_01",
    ref_cols: List[str] | None = None,
) -> AppContext:
    """Create a lightweight AppContext matching PhenotyperPanelWidget expectations."""
    state = ViewerAppState()
    state.features_df = df
    state.master_df = df.copy()
    state.current_mapped_df = df.copy()
    state.markers = list(markers)
    state.raw_image = img
    state.current_mask = mask
    state.current_sample_name = sample_name
    if sample_name:
        state.resolved_dfs = {sample_name: df.copy()}

    combo_ref = QComboBox()
    combo_ref.addItems(ref_cols or ["Ref_CellType"])
    cw = SimpleNamespace(combo_ref=combo_ref)
    return AppContext(state=state, control_widget=cw)



@pytest.mark.slow_regression
def test_round18_manual_gating_and_studio_high_throughput_163k(qapp):
    """Verify 2-tab Studio, 'file' detection, 2D Density, Box gate, and < 25 ms updates."""
    # Sample column detection across canonical aliases including 'file'
    assert find_sample_column(pd.DataFrame({"file": ["c1", "c2"], "CD3": [1.0, 2.0]})) == "file"
    assert find_sample_column(pd.DataFrame({"filename": ["a"], "CD3": [1.0]})) == "filename"
    assert find_sample_column(pd.DataFrame({"FOV": ["f1"], "CD3": [1.0]})) == "FOV"
    assert find_sample_column(pd.DataFrame({"Sample_ID": ["s1"], "CD3": [1.0]})) == "Sample_ID"

    # Build synthetic 163,870-row x 60-core dataset mimicking AOneCytoNoOverlap.xlsx
    n_rows = 163_870
    rng = np.random.default_rng(1802)
    cores = np.array([f"Core_{i:02d}" for i in range(1, 61)], dtype=object)
    core_col = cores[np.arange(n_rows) % 60]

    # Bimodal CD3 / CD8 / CD20 / CK expressions
    grp = np.arange(n_rows) % 4
    cd3 = np.where(
        (grp == 0) | (grp == 1),
        rng.normal(80.0, 12.0, n_rows),
        rng.normal(2.0, 0.8, n_rows),
    )
    cd8 = np.where(grp == 0, rng.normal(70.0, 10.0, n_rows), rng.normal(2.0, 0.7, n_rows))
    cd20 = np.where(grp == 2, rng.normal(90.0, 12.0, n_rows), rng.normal(2.0, 0.8, n_rows))
    ck = np.where(grp == 3, rng.normal(110.0, 15.0, n_rows), rng.normal(2.0, 0.8, n_rows))

    df = pd.DataFrame(
        {
            "file": core_col,
            "voron_x": rng.uniform(0.0, 2500.0, n_rows),
            "voron_y": rng.uniform(0.0, 2500.0, n_rows),
            "CD3": np.clip(cd3, 0.0, None),
            "CD8": np.clip(cd8, 0.0, None),
            "CD20": np.clip(cd20, 0.0, None),
            "CK": np.clip(ck, 0.0, None),
            "CellType": "Unassigned",
        }
    )
    markers = ["CD3", "CD8", "CD20", "CK"]

    # assess_gating_quality exact <= 20k vs fast strided subsample > 20k
    t_q0 = time.perf_counter()
    q_lbl, q_hex, q_sep = assess_gating_quality(np.arcsinh(df["CD3"].to_numpy() / 5.0), 1.5)
    t_q_elapsed = time.perf_counter() - t_q0
    assert isinstance(q_lbl, str) and q_hex.startswith("#") and q_sep > 0.0
    assert t_q_elapsed < 0.025

    ctx = _make_r18_phenotyper_ctx(df, markers, sample_name="Core_01", ref_cols=["CellType"])
    mg = ManualGatingWidget(ctx=ctx)
    dlg = None
    try:
        mg.show()
        mg.set_data(df, markers)
        qapp.processEvents()

        # Auto-selects 2D Density (High-Throughput) on > 10,000 rows
        assert mg.combo_mode.currentText() == "2D Density (High-Throughput)"
        assert mg.btn_view_tree.text() == "\u2922 Gating Hierarchy"
        assert "Range:" in mg.lbl_core_hetero.text()
        assert "Mean:" in mg.lbl_core_hetero.text()

        # Open Studio on Tab 1 ("Gating Hierarchy") and verify index clamping
        mg.open_popup_window(99)
        dlg = mg.popup_dialog
        assert isinstance(dlg, GatingStudioDialog)
        assert dlg.tabs.count() == 2
        assert dlg.tabs.tabText(0) == "Gate & Cutoffs"
        assert dlg.tabs.tabText(1) == "Gating Hierarchy"
        assert dlg.tabs.currentIndex() == 1

        mg.open_popup_window(0)
        qapp.processEvents()
        assert dlg.tabs.currentIndex() == 0
        assert dlg.combo_mode.currentText() == "2D Density (High-Throughput)"
        assert dlg.ax is not None and len(dlg.ax.images) == 1
        assert dlg.ax.images[0].get_array().shape == (160, 160)

        # Verify unified 6-column hierarchy tree + hidden synced legacy table_history
        headers = [
            dlg.tree_hierarchy.headerItem().text(i)
            for i in range(dlg.tree_hierarchy.columnCount())
        ]
        assert headers == ["Population", "Cells", "% Parent", "% Total", "Markers", "Criteria"]
        assert dlg.table_history.isHidden() is True
        assert dlg.table_history.columnCount() == 4

        # Verify clean consolidated button labels and zero ellipses
        assert dlg.btn_open_impact.text() == "Cohort Assessment"
        assert dlg.btn_auto_x.text() == "Auto X"
        assert dlg.btn_auto_y.text() == "Auto Y"
        assert [
            dlg.combo_auto_method.itemText(i) for i in range(dlg.combo_auto_method.count())
        ] == ["Otsu", "Bimodal Valley", "Robust MAD", "98th Percentile"]
        assert dlg.btn_draw_poly.text() == "Draw Polygon"
        assert dlg.btn_draw_rect.text() == "Draw Box"
        assert dlg.btn_clear_poly.text() == "Clear Shape"
        assert dlg.btn_gate_on_selected.text() == "Sub-gate Selected"
        assert dlg.btn_delete_gate.text() == "Delete Gate"
        assert dlg.btn_clear_gates.text() == "Reset Tree"
        assert dlg.btn_export_tree.text() == "Export CSV"
        for widget in (mg, dlg):
            for btn in widget.findChildren(QPushButton):
                assert "..." not in btn.text(), btn.text()
                assert "\u2026" not in btn.text(), btn.text()

        # Clickable table_quads: row 1 -> Q2 Double Positive
        dlg.table_quads.cellClicked.emit(1, 0)
        qapp.processEvents()
        assert "Q2" in dlg.combo_target_pop.currentText()
        mx_txt = dlg.combo_x.currentText()
        my_txt = dlg.combo_y.currentText()
        assert dlg.txt_phenotype_name.text() == f"{mx_txt}+ {my_txt}+"

        # RectangleSelector box gate ("Inside Shape")
        dlg._toggle_rect_tool()
        assert isinstance(dlg.rect_selector, RectangleSelector)
        assert dlg.rect_selector.active is True

        x_lo, x_hi = 2.0, 4.5
        y_lo, y_hi = 2.0, 4.5
        dlg.rect_selector.onselect(
            SimpleNamespace(xdata=x_lo, ydata=y_lo),
            SimpleNamespace(xdata=x_hi, ydata=y_hi),
        )
        qapp.processEvents()
        assert dlg._shape_kind == "box"
        assert dlg.polygon_vertices is not None and dlg.polygon_vertices.shape == (4, 2)
        assert "Inside Shape" in dlg.combo_target_pop.currentText()

        dlg.txt_phenotype_name.setText("Box_CD3_CD8")
        dlg._apply_gate()
        qapp.processEvents()

        vx_all = np.arcsinh(df[mx_txt].to_numpy() / 5.0)
        vy_all = np.arcsinh(df[my_txt].to_numpy() / 5.0)
        expected_box_cnt = int(
            np.count_nonzero(
                (vx_all >= x_lo) & (vx_all <= x_hi) & (vy_all >= y_lo) & (vy_all <= y_hi)
            )
        )
        assert expected_box_cnt > 0
        active_df = mg.get_active_dataframe()
        assert active_df is not None
        assert int((active_df["CellType"] == "Box_CD3_CD8").sum()) == expected_box_cnt

        root_item = dlg.tree_hierarchy.topLevelItem(0)
        assert root_item is not None and root_item.childCount() == 1
        child_item = root_item.child(0)
        assert child_item.text(0) == "Box_CD3_CD8"
        assert child_item.text(5) == "Box Gate"
        assert not child_item.icon(0).isNull()
        assert dlg.table_history.rowCount() == 1
        assert dlg.table_history.item(0, 0).text() == "Box_CD3_CD8"

        # Reset Tree clears child gates back to Root
        dlg._clear_applied_gates()
        qapp.processEvents()
        assert dlg.tree_hierarchy.topLevelItem(0).childCount() == 0
        assert dlg.table_history.rowCount() == 0

        # Fast (< 25 ms) live threshold updates on 163,870 rows (warm cache, then measure)
        dlg._render_plot()
        mg._render_preview()
        dlg.spin_tx.setValue(1.1)
        mg.spin_tx.setValue(1.1)
        qapp.processEvents()

        dlg_times: List[float] = []
        mg_times: List[float] = []
        for idx, val in enumerate((1.25, 1.45, 1.65, 1.85, 2.05)):
            t_start = time.perf_counter()
            dlg.spin_tx.setValue(val)
            dlg_times.append(time.perf_counter() - t_start)

            t_m0 = time.perf_counter()
            mg.spin_tx.setValue(val + 0.05)
            mg_times.append(time.perf_counter() - t_m0)

        assert float(np.median(dlg_times)) < 0.025, f"Studio threshold update slow: {dlg_times}"
        assert float(np.median(mg_times)) < 0.025, f"Dock threshold update slow: {mg_times}"
    finally:
        if dlg is not None:
            dlg.close()
        mg.close()
        qapp.processEvents()


def test_round22_hierarchy_path_keyed_duplicate_nodes_and_dock_parent_lookup(qapp):
    """Verify duplicate gate names resolve uniquely by full path in tree and dock combo."""
    from iris_viewer.core.context import AppContext
    from iris_viewer.core.state import ViewerAppState
    from iris_viewer.widgets.phenotyping.hierarchy import GatingHierarchyNode
    from iris_viewer.widgets.phenotyping.manual_gating import ManualGatingWidget

    n = 8
    m_cd4 = np.array([True, True, True, True, False, False, False, False], dtype=bool)
    m_cd8 = ~m_cd4
    m_cd4_pd1 = np.array([True, True, False, False, False, False, False, False], dtype=bool)
    m_cd8_pd1 = np.array([False, False, False, False, True, True, False, False], dtype=bool)

    df = pd.DataFrame(
        {
            "Image": ["S1"] * n,
            "ObjectNumber": list(range(1, n + 1)),
            "Pos_X": np.linspace(5.0, 40.0, n),
            "Pos_Y": np.linspace(5.0, 40.0, n),
            "CD3": np.full(n, 50.0),
            "CD4": np.where(m_cd4, 50.0, 0.0),
            "CD8": np.where(m_cd8, 50.0, 0.0),
            "PD-1": np.where(m_cd4_pd1 | m_cd8_pd1, 50.0, 0.0),
            "CellType": ["Unassigned"] * n,
        }
    )

    state = ViewerAppState()
    state.master_df = df.copy()
    state.current_mapped_df = df.copy()
    state.markers = ["CD3", "CD4", "CD8", "PD-1"]
    ctx = AppContext(viewer=None, state=state)

    mg = ManualGatingWidget(ctx=ctx)
    try:
        root = mg.hierarchy_root
        node_cd4 = GatingHierarchyNode("CD4+", parent=root, cell_mask=m_cd4)
        node_cd8 = GatingHierarchyNode("CD8+", parent=root, cell_mask=m_cd8)
        node_cd4_pd1 = GatingHierarchyNode("PD1+", parent=node_cd4, cell_mask=m_cd4_pd1)
        node_cd8_pd1 = GatingHierarchyNode("PD1+", parent=node_cd8, cell_mask=m_cd8_pd1)

        assert node_cd4_pd1.get_path_string() == "CD4+ / PD1+"
        assert node_cd8_pd1.get_path_string() == "CD8+ / PD1+"
        assert root.find_by_path("CD4+ / PD1+") is node_cd4_pd1
        assert root.find_by_path("CD8+ / PD1+") is node_cd8_pd1
        assert root.find_node("CD4+ / PD1+") is node_cd4_pd1
        assert root.find_node("CD8+ / PD1+") is node_cd8_pd1
        assert root.find_node("PD1+") is None
        assert root.find_node("CD4+") is node_cd4

        mg._refresh_dock_hierarchy_tree()
        idx_cd8_pd1 = mg.combo_parent_pop.findData("CD8+ / PD1+")
        assert idx_cd8_pd1 >= 0
        mg.combo_parent_pop.setCurrentIndex(idx_cd8_pd1)
        mask, resolved_node = mg._parent_row_mask(df)
        assert resolved_node is node_cd8_pd1
        assert np.array_equal(mask, m_cd8_pd1)
    finally:
        mg.close()
        qapp.processEvents()


def test_round22_protected_gt_column_redirection_and_gate_color_persistence(qapp):
    """Verify GROUP/Pathologist_GT columns are never overwritten and gate colors persist."""
    from qtpy.QtWidgets import QComboBox

    from iris_viewer.core.context import AppContext
    from iris_viewer.core.state import ViewerAppState
    from iris_viewer.widgets.legend import ViewerLegendWidget
    from iris_viewer.widgets.phenotyping.manual_gating import ManualGatingWidget

    n = 12
    df = pd.DataFrame(
        {
            "Image": ["S1"] * n,
            "ObjectNumber": list(range(1, n + 1)),
            "Pos_X": np.arange(n, dtype=float),
            "Pos_Y": np.arange(n, dtype=float),
            "GROUP": ["CohortA"] * n,
            "Pathologist_GT": ["OrigGT"] * n,
            "CD3": np.array([100.0] * 6 + [0.5] * 6),
            "CD8": np.array([100.0] * 6 + [0.5] * 6),
            "CellType": ["Unassigned"] * n,
        }
    )

    state = ViewerAppState()
    state.master_df = df.copy()
    state.current_mapped_df = df.copy()
    state.markers = ["CD3", "CD8"]

    combo_ref = QComboBox()
    combo_ref.addItems(["GROUP", "Pathologist_GT", "CellType"])
    combo_ref.setCurrentText("GROUP")
    legend = ViewerLegendWidget(viewer=None)
    ctx = AppContext(
        viewer=None,
        state=state,
        control_widget=SimpleNamespace(combo_ref=combo_ref),
        legend_widget=legend,
    )

    mg = ManualGatingWidget(ctx=ctx)
    dlg = None
    try:
        mg.set_data(df=df, markers=["CD3", "CD8"])
        mg.combo_x.setCurrentText("CD3")
        mg.combo_y.setCurrentText("CD8")
        mg.spin_tx.setValue(1.5)
        mg.spin_ty.setValue(1.5)
        mg.txt_phenotype_name.setText("ProtectedGateCell")
        mg.selected_color = "#12AB34"
        mg._apply_gate()
        qapp.processEvents()

        active_df = mg.get_active_dataframe()
        assert active_df is not None
        assert (active_df["GROUP"] == "CohortA").all()
        assert (active_df["Pathologist_GT"] == "OrigGT").all()
        assert "Manual_Gate" in active_df.columns
        assert int((active_df["Manual_Gate"] == "ProtectedGateCell").sum()) == 6
        assert state.celltype_colors["ProtectedGateCell"] == "#12AB34"
        assert state.celltype_colors["protectedgatecell"] == "#12AB34"

        mg.open_popup_window(0)
        dlg = mg.popup_dialog
        assert dlg is not None
        dlg._sync_from_host()
        if dlg.combo_col.findText("Pathologist_GT") == -1:
            dlg.combo_col.addItem("Pathologist_GT")
        dlg.combo_col.setCurrentText("Pathologist_GT")
        dlg.txt_phenotype_name.setText("StudioColorCell")
        dlg.selected_color = "#FE5511"
        dlg.spin_tx.setValue(1.5)
        dlg.spin_ty.setValue(1.5)
        dlg._apply_gate()
        qapp.processEvents()

        assert (active_df["Pathologist_GT"] == "OrigGT").all()
        assert int((active_df["Manual_Gate"] == "StudioColorCell").sum()) >= 6
        assert state.celltype_colors["StudioColorCell"] == "#FE5511"
        assert state.celltype_colors["studiocolorcell"] == "#FE5511"
    finally:
        if dlg is not None:
            dlg.close()
        legend.close()
        mg.close()
        qapp.processEvents()


def test_round22_gating_studio_3d_mutually_exclusive_subsets(qapp):
    """Verify 3D gating produces mutually exclusive Single+/Double+/Triple+ and All 8 Subsets."""
    from iris_viewer.core.context import AppContext
    from iris_viewer.core.state import ViewerAppState
    from iris_viewer.widgets.phenotyping.gating_studio_dialog import GatingStudioDialog
    from iris_viewer.widgets.phenotyping.manual_gating import ManualGatingWidget

    low_v = float(np.sinh(0.2) * 5.0)
    high_v = float(np.sinh(2.5) * 5.0)
    rows = []
    obj = 1
    for bx in (low_v, high_v):
        for by in (low_v, high_v):
            for bz in (low_v, high_v):
                rows.append(("S1", obj, float(obj), float(obj), bx, by, bz, "Unassigned"))
                obj += 1

    df = pd.DataFrame(
        rows,
        columns=["Image", "ObjectNumber", "Pos_X", "Pos_Y", "CD3", "CD8", "PD-1", "Manual_Gate"],
    )
    state = ViewerAppState()
    state.master_df = df.copy()
    state.current_mapped_df = df.copy()
    state.markers = ["CD3", "CD8", "PD-1"]
    ctx = AppContext(viewer=None, state=state)

    mg = ManualGatingWidget(ctx=ctx)
    mg.set_data(df=df, markers=["CD3", "CD8", "PD-1"])
    dlg = GatingStudioDialog(parent=None, host_widget=mg)
    try:
        dlg._sync_from_host()
        if dlg.combo_col.findText("Manual_Gate") == -1:
            dlg.combo_col.addItem("Manual_Gate")
        dlg.combo_col.setCurrentText("Manual_Gate")
        dlg.combo_mode.setCurrentText("3D Trivariate Scatter")
        dlg.combo_x.setCurrentText("CD3")
        dlg.combo_y.setCurrentText("CD8")
        dlg.combo_z.setCurrentText("PD-1")
        dlg.spin_tx.setValue(1.0)
        dlg.spin_ty.setValue(1.0)
        dlg.spin_tz.setValue(1.0)

        active_df = mg.get_active_dataframe()
        assert active_df is not None

        dlg.combo_target_pop.setCurrentText("Single Positive (CD3+ CD8- PD-1-)")
        dlg.txt_phenotype_name.setText("OnlySingle")
        dlg._apply_gate()
        single_rows = active_df.index[active_df["Manual_Gate"] == "OnlySingle"].tolist()
        assert len(single_rows) == 1
        assert float(active_df.loc[single_rows[0], "CD8"]) < high_v
        assert float(active_df.loc[single_rows[0], "PD-1"]) < high_v

        dlg.combo_target_pop.setCurrentText("Double Positive (CD3+ CD8+ PD-1-)")
        dlg.txt_phenotype_name.setText("OnlyDouble")
        dlg._apply_gate()
        double_rows = active_df.index[active_df["Manual_Gate"] == "OnlyDouble"].tolist()
        assert len(double_rows) == 1
        assert float(active_df.loc[double_rows[0], "CD3"]) == high_v
        assert float(active_df.loc[double_rows[0], "CD8"]) == high_v
        assert float(active_df.loc[double_rows[0], "PD-1"]) == low_v

        dlg.combo_target_pop.setCurrentText("Triple Positive (CD3+ CD8+ PD-1+)")
        dlg.txt_phenotype_name.setText("OnlyTriple")
        dlg._apply_gate()
        triple_rows = active_df.index[active_df["Manual_Gate"] == "OnlyTriple"].tolist()
        assert len(triple_rows) == 1
        assert float(active_df.loc[triple_rows[0], "PD-1"]) == high_v

        assert set(single_rows).isdisjoint(double_rows)
        assert set(double_rows).isdisjoint(triple_rows)

        dlg.combo_target_pop.setCurrentText("All 8 Subsets (Auto-classify CD3/CD8/PD-1)")
        dlg._apply_gate()
        assert active_df["Manual_Gate"].nunique() == 8
    finally:
        dlg.close()
        mg.close()
        qapp.processEvents()


@pytest.mark.external_phenotyper
def test_round22_astir_negative_markers_preserved_and_combo_removed(qapp, tmp_path):
    """Verify Phenotyper ASTIR prior loading preserves markers_negative and drops combo_astir_prior."""
    from iris_viewer.core.context import AppContext
    from iris_viewer.core.state import ViewerAppState
    from iris_viewer.widgets.phenotyping.panel import PhenotyperPanelWidget

    prior_path = tmp_path / "prior_neg.xlsx"
    prior_df = pd.DataFrame(
        [
            {"CellType": "CD8_T", "CD3": 1.0, "CD8": 1.0, "CD4": 0.0, "PanCK": 0.0},
            {"CellType": "Tumor", "CD3": 0.0, "CD8": 0.0, "CD4": 0.0, "PanCK": 1.0},
        ]
    )
    with pd.ExcelWriter(prior_path, engine="openpyxl") as writer:
        prior_df.to_excel(writer, sheet_name="lineage", index=False)

    state = ViewerAppState()
    state.markers = ["CD3", "CD8", "CD4", "PanCK"]
    ctx = AppContext(viewer=None, state=state)
    panel = PhenotyperPanelWidget(ctx=ctx)
    try:
        assert not hasattr(panel, "combo_astir_prior")
        ct_panel = panel.load_astir_yaml(str(prior_path))
        by_name = {r.cell_type: r for r in ct_panel.rules}
        assert by_name["CD8_T"].markers_positive == ["CD3", "CD8"]
        assert set(by_name["CD8_T"].markers_negative) == {"CD4", "PanCK"}
        assert by_name["Tumor"].markers_positive == ["PanCK"]
        assert set(by_name["Tumor"].markers_negative) == {"CD3", "CD8", "CD4"}
    finally:
        panel.close()
        qapp.processEvents()

