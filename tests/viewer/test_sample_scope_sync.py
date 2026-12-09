"""Consolidated tests for SampleScopeBar synchronization across Analyzer, Phenotyper, Marker Expression, Segmentation, and Features."""
from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import tifffile

from iris_analyzer.density import ROISpec
from iris_analyzer.widgets.analyzer_panel import IrisAnalyzerPanelWidget
from iris_common.widgets import (
    SCOPE_ACTIVE,
    SCOPE_ALL,
    SCOPE_SELECTED,
    SampleScopeBar,
)
from iris_viewer.app.controller import ViewerController
from iris_viewer.core.context import AppContext
from iris_viewer.core.state import ViewerAppState
from iris_viewer.engine.pipeline import SegmentationStep
from iris_viewer.widgets.marker_expression import IrisMarkerExpressionWidget
from iris_viewer.widgets.phenotyping.panel import PhenotyperPanelWidget


def _pump_until(qapp, predicate, timeout_s: float = 20.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not predicate():
        qapp.processEvents()
        if time.monotonic() > deadline:
            raise TimeoutError("Timed out waiting for Qt/worker condition")
        time.sleep(0.02)
    qapp.processEvents()


def _close_controller(ctrl: ViewerController, qapp) -> None:
    try:
        sp = getattr(ctrl, "segmentation_panel", None)
        if sp is not None and getattr(sp, "popup_dialog", None) is not None:
            sp.popup_dialog.close()
    except Exception:
        pass
    try:
        ctrl.viewer.close()
    except Exception:
        pass
    qapp.processEvents()


def _make_sample_cohort_df() -> pd.DataFrame:
    rows = []
    specs = [
        ("SampleA", [(20, 20), (20, 60), (60, 20), (60, 60), (40, 40)], "Tumor", 5.0, 0.2),
        ("SampleB", [(22, 22), (22, 62), (62, 22), (62, 62), (42, 42)], "CD8_T", 0.3, 6.0),
        ("SampleC", [(24, 24), (24, 64), (64, 24), (64, 64), (44, 44)], "B_Cell", 1.5, 1.5),
    ]
    cid = 1
    for sample, coords, ctype, cd3_val, cd20_val in specs:
        for idx, (y, x) in enumerate(coords, start=1):
            rows.append(
                {
                    "Image": sample,
                    "ObjectNumber": idx,
                    "Global_ID": cid,
                    "Pos_Y": float(y),
                    "Pos_X": float(x),
                    "cell_type": ctype if idx % 2 == 1 else "Stroma",
                    "Ref_CellType": ctype if idx % 2 == 1 else "Stroma",
                    "CD3_mean": cd3_val + 0.1 * idx,
                    "CD20_mean": cd20_val + 0.1 * idx,
                    "PanCK_mean": 4.0 if ctype == "Tumor" else 0.4,
                    "DAPI_mean": 8.0 + 0.2 * idx,
                }
            )
            cid += 1
    return pd.DataFrame(rows)


def _make_2ch_tissue_and_mask(
    shape: tuple[int, int] = (96, 96),
    centers: list[tuple[int, int]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    h, w = shape
    if centers is None:
        centers = [(28, 28), (28, 68), (68, 48)]
    img = np.zeros((2, h, w), dtype=np.uint16)
    mask = np.zeros((2, h, w), dtype=np.uint16)
    yy, xx = np.ogrid[:h, :w]
    for cid, (cy, cx) in enumerate(centers, start=1):
        dist2 = (yy - cy) ** 2 + (xx - cx) ** 2
        nuc = dist2 <= 8**2
        cyto = dist2 <= 13**2
        ring = cyto & (~nuc)
        img[0][nuc] = 5000
        img[1][ring] = 3500
        mask[0][nuc] = cid
        mask[1][cyto] = cid
    return img, mask



def test_round2_sample_scope_bar_and_analyzer(qapp):
    """Verify SampleScopeBar and IrisAnalyzerPanelWidget sample scoping + ROI preservation."""
    bar = SampleScopeBar(default_mode=SCOPE_ALL, label="Scope:")
    try:
        bar.set_samples(["SampleA", "SampleB", "SampleC"], active_samples=["SampleB"])
        assert bar.resolve_samples() == ["SampleA", "SampleB", "SampleC"]

        bar.set_scope_mode(SCOPE_ACTIVE)
        assert bar.resolve_samples() == ["SampleB"]

        bar.set_scope_mode(SCOPE_SELECTED)
        bar._select_all_samples()
        assert bar.resolve_samples() == ["SampleA", "SampleB", "SampleC"]
        bar._clear_samples()
        assert bar.resolve_samples() == []

        bar.set_checked_samples(["SampleA", "SampleC"])
        df_ext = pd.DataFrame(
            {
                "Image": [
                    "SampleA_image.ome.tiff",
                    "SampleB.tiff",
                    "SampleC_mask.tif",
                ],
                "Val": [1, 2, 3],
            }
        )
        filtered = bar.filter_dataframe(df_ext)
        assert list(filtered["Val"]) == [1, 3]
    finally:
        bar.close()

    # IrisAnalyzerPanelWidget scoping across Density, Proportion, Interactions, Neighborhoods
    df = _make_sample_cohort_df()
    state = ViewerAppState()
    state.master_df = df.copy()
    state.current_sample_name = "SampleB"
    ctx = AppContext(viewer=None, state=state)

    rois = [
        ROISpec(
            name=f"ROI_{sn}",
            sample=sn,
            inclusion_polygons=[np.array([[0.0, 0.0], [0.0, 80.0], [80.0, 80.0], [80.0, 0.0]])],
        )
        for sn in ("SampleA", "SampleB", "SampleC")
    ]
    panel = IrisAnalyzerPanelWidget(ctx=ctx)
    try:
        panel.set_data(df, markers=["CD3", "CD20"], celltype_col="cell_type", ctx=ctx)
        panel.density_widget.set_rois(rois)

        # Scope to Active Sample(s) -> SampleB only
        panel.sample_scope_bar.set_scope_mode(SCOPE_ACTIVE)
        qapp.processEvents()
        assert len(panel.df) == 5
        assert set(panel.df["Image"].unique()) == {"SampleB"}

        res_den_active = panel.density_widget.compute_density()
        res_prop_active = panel.proportion_widget.compute_proportions()
        res_inter_active = panel.interactions_widget.run_analysis()
        res_nb_active = panel.neighborhoods_widget.extract_neighborhoods(sync=True)
        assert set(res_den_active.replicates_df["Image"].unique()) == {"SampleB"}
        assert set(res_prop_active.replicates_df["Image"].unique()) == {"SampleB"}
        assert res_inter_active.metadata["n_cells"] == 5
        assert len(res_nb_active.updated_df) == 5

        # Scope to Selected Samples -> SampleA + SampleC (10 cells)
        panel.sample_scope_bar.set_checked_samples(["SampleA", "SampleC"])
        panel.sample_scope_bar.set_scope_mode(SCOPE_SELECTED)
        qapp.processEvents()
        assert set(panel.df["Image"].unique()) == {"SampleA", "SampleC"}
        assert panel.density_widget.compute_density().replicates_df["Image"].nunique() == 2

        # Switch back to All Samples: all 3 ROIs preserved!
        panel.sample_scope_bar.set_scope_mode(SCOPE_ALL)
        qapp.processEvents()
        assert len(panel.density_widget.rois) == 3
        assert len(panel.df) == 15
        assert panel.density_widget.compute_density().replicates_df["Image"].nunique() == 3
    finally:
        panel.close()
        qapp.processEvents()


def test_round2_phenotyper_and_marker_expression_sample_scope(qapp):
    """Verify Phenotyper (Clustering, Gating) & Marker Expression scope."""
    df = _make_sample_cohort_df()

    state = ViewerAppState()
    state.master_df = df.copy()
    state.markers = ["CD3", "CD20", "PanCK", "DAPI"]
    state.current_sample_name = "SampleB"
    ctx = AppContext(viewer=None, state=state)

    panel = PhenotyperPanelWidget(ctx=ctx)
    expr = IrisMarkerExpressionWidget()
    try:
        panel.set_data(state.master_df, markers=state.markers)
        # Scope strictly to SampleB (rows 5..9)
        panel.sample_scope_bar.set_checked_samples(["SampleB"])
        panel.sample_scope_bar.set_scope_mode(SCOPE_SELECTED)
        qapp.processEvents()

        # Pre-populate non-scoped sample label to ensure no clobbering
        state.master_df["Cluster"] = "PreExisting"
        panel.combo_cluster_method.setCurrentText("KMeans")
        panel.spin_kmeans_k.setValue(2)
        panel._run_clustering()
        is_b = state.master_df["Image"] == "SampleB"
        assert (state.master_df.loc[is_b, "Cluster"] != "PreExisting").all()
        assert (state.master_df.loc[~is_b, "Cluster"] == "PreExisting").all()

        # ManualGating scoped to SampleB
        state.master_df["ManualTest"] = "KeepOther"
        ctx.control_widget = SimpleNamespace(
            combo_ref=SimpleNamespace(
                currentText=lambda: "ManualTest",
                findText=lambda _t: 0,
                addItem=lambda _t: None,
                blockSignals=lambda _b: None,
                setCurrentText=lambda _t: None,
            )
        )
        panel.manual_gating.combo_x.setCurrentText("CD20")
        panel.manual_gating.combo_y.setCurrentText("CD3")
        panel.manual_gating.combo_scale.setCurrentText("Linear (Raw)")
        panel.manual_gating.combo_target_pop.setCurrentText("Q4 (CD20+ CD3-)")
        panel.manual_gating.spin_tx.setValue(2.0)
        panel.manual_gating.spin_ty.setValue(2.0)
        panel.manual_gating.txt_phenotype_name.setText("Scoped_B_Cell")
        panel.manual_gating._apply_gate()
        assert (state.master_df.loc[is_b, "ManualTest"] == "Scoped_B_Cell").all()
        assert (state.master_df.loc[~is_b, "ManualTest"] == "KeepOther").all()

        # IrisMarkerExpressionWidget scope filtering
        expr.combo_mode.setCurrentText("Raw Mean Intensity")
        expr.set_data(
            df=df,
            markers=["CD3", "CD20", "PanCK"],
            celltype_col="cell_type",
            selected_samples=["SampleA"],
        )
        expr.sample_scope_bar.set_scope_mode(SCOPE_ACTIVE)
        qapp.processEvents()
        ax_a = expr.figure.axes[0]
        labels_a = [t.get_text() for t in ax_a.get_yticklabels()]
        assert set(labels_a) == {"Tumor", "Stroma"}
        arr_a = np.asarray(ax_a.images[0].get_array())
        assert arr_a[labels_a.index("Tumor"), 0] > 4.0

        expr.sample_scope_bar.set_checked_samples(["SampleB"])
        expr.sample_scope_bar.set_scope_mode(SCOPE_SELECTED)
        qapp.processEvents()
        ax_b = expr.figure.axes[0]
        labels_b = [t.get_text() for t in ax_b.get_yticklabels()]
        assert set(labels_b) == {"CD8_T", "Stroma"}
        arr_b = np.asarray(ax_b.images[0].get_array())
        assert arr_b[labels_b.index("CD8_T"), 1] > 5.0

        expr.sample_scope_bar.set_scope_mode(SCOPE_ALL)
        qapp.processEvents()
        ax_all = expr.figure.axes[0]
        labels_all = [t.get_text() for t in ax_all.get_yticklabels()]
        assert set(labels_all) == {"Tumor", "CD8_T", "B_Cell", "Stroma"}
    finally:
        expr.close()
        panel.close()
        qapp.processEvents()


@pytest.mark.external_phenotyper
def test_round2_external_phenotyper_sample_scope(qapp, monkeypatch):
    """Verify ASTIR, MAPS, and Nimbus sample scope isolation."""
    torch = pytest.importorskip("torch")

    from iris_phenotyper.nimbus.pipeline import _get_unet_classes

    df = _make_sample_cohort_df()
    img, mask_2ch = _make_2ch_tissue_and_mask(
        (96, 96),
        centers=[(22, 22), (22, 62), (62, 22), (62, 62), (42, 42)],
    )
    nuc_mask = mask_2ch[0].astype(np.uint32)
    img_4ch = np.stack([img[0], img[1], img[0], img[1]], axis=0).astype(np.float32)

    state = ViewerAppState()
    state.master_df = df.copy()
    state.markers = ["CD3", "CD20", "PanCK", "DAPI"]
    state.current_sample_name = "SampleB"
    state.multi_sample_images = {"SampleA": img_4ch, "SampleB": img_4ch, "SampleC": img_4ch}
    state.masks_map = {"SampleA": nuc_mask, "SampleB": nuc_mask, "SampleC": nuc_mask}
    ctx = AppContext(viewer=None, state=state)

    tiny_unet = _get_unet_classes()["NimbusUNet"](filters_root=8, padding="reflect").eval()
    monkeypatch.setattr(
        "iris_phenotyper.nimbus.pipeline.load_nimbus_model",
        lambda **_kwargs: (tiny_unet, torch.device("cpu"), None),
    )

    panel = PhenotyperPanelWidget(ctx=ctx)
    try:
        panel.set_data(state.master_df, markers=state.markers)
        # Scope strictly to SampleB (rows 5..9)
        panel.sample_scope_bar.set_checked_samples(["SampleB"])
        panel.sample_scope_bar.set_scope_mode(SCOPE_SELECTED)
        qapp.processEvents()

        is_b = state.master_df["Image"] == "SampleB"

        # ASTIR scoped to SampleB
        panel.spin_astir_epochs.setValue(2)
        panel._run_astir()
        assert (state.master_df.loc[is_b, "ASTIR_CellType"] != "Unassigned").all()
        assert (state.master_df.loc[~is_b, "ASTIR_CellType"] == "Unassigned").all()

        # MAPS scoped to SampleB
        panel.combo_maps_mode.setCurrentText("Marker-Rule Fallback")
        panel._run_maps()
        assert (state.master_df.loc[is_b, "MAPS_CellType"] != "Unassigned").all()
        assert (state.master_df.loc[~is_b, "MAPS_CellType"] == "Unassigned").all()

        # Nimbus scoped to SampleB
        panel.chk_nimbus_tta.setChecked(False)
        panel.spin_nimbus_pos_thresh.setValue(0.05)
        panel.combo_nimbus_mode.setCurrentText("Consensus Clustering")
        panel.spin_nimbus_clusters.setValue(2)
        panel._run_nimbus()
        assert (state.master_df.loc[is_b, "Nimbus_CellType"] != "Unassigned").all()
        assert (state.master_df.loc[~is_b, "Nimbus_CellType"] == "Unassigned").all()
        assert state.master_df.loc[is_b, "CD3_nimbus_positivity"].notna().all()
        assert state.master_df.loc[~is_b, "CD3_nimbus_positivity"].isna().all()
    finally:
        panel.close()
        qapp.processEvents()


@pytest.mark.slow_regression
def test_round2_viewer_segmentation_and_feature_extraction_scopes(qapp, tmp_path):
    """Verify PipelineBuilder, FeaturePanel, and ViewerController across all 3 sample scopes."""
    img_a, mask_a = _make_2ch_tissue_and_mask((96, 96), centers=[(24, 24), (64, 64)])
    img_b, mask_b = _make_2ch_tissue_and_mask((96, 96), centers=[(30, 60), (70, 30), (50, 50)])
    img_c, mask_c = _make_2ch_tissue_and_mask((96, 96), centers=[(48, 48)])

    path_a = tmp_path / "SampleA_image.tiff"
    path_b = tmp_path / "SampleB_image.tiff"
    path_c = tmp_path / "SampleC_image.tiff"
    tifffile.imwrite(str(path_a), img_a)
    tifffile.imwrite(str(path_b), img_b)
    tifffile.imwrite(str(path_c), img_c)
    tifffile.imwrite(str(tmp_path / "SampleA_mask.tiff"), mask_a)
    tifffile.imwrite(str(tmp_path / "SampleB_mask.tiff"), mask_b)
    tifffile.imwrite(str(tmp_path / "SampleC_mask.tiff"), mask_c)

    ctrl = ViewerController()
    try:
        ctrl.state.markers = ["DAPI", "PanCK"]
        ctrl.state.file_map = {"SampleA": path_a, "SampleB": path_b, "SampleC": path_c}
        ctrl.segmentation_panel.update_channel_dropdowns(ctrl.state.markers)

        pb = ctrl.segmentation_panel.pipeline_builder
        fp = ctrl.feature_panel

        # 1. Single-Sample Active Scope
        ctrl.image_svc.on_sample_selected("SampleA")
        _pump_until(
            qapp,
            lambda: ctrl.state.raw_image is not None and len(ctrl._active_workers) == 0,
        )
        ctrl._sync_sample_scope_bars()
        assert pb.get_target_samples(["SampleA", "SampleB", "SampleC"], ["SampleA"]) == ["SampleA"]
        assert fp.get_target_samples(["SampleA", "SampleB", "SampleC"], ["SampleA"]) == ["SampleA"]

        fp.sample_scope_bar.set_scope_mode(SCOPE_ACTIVE)
        ctrl._run_feature_extraction(["area"], ["mean"])
        _pump_until(
            qapp,
            lambda: ctrl.state.features_df is not None and len(ctrl._active_workers) == 0,
        )
        assert set(ctrl.state.features_df["Image"].unique()) == {"SampleA"}

        # 2. Folder Selected Samples Scope (SampleB + SampleC without loading onto canvas)
        if "StarDist" not in ctrl.pipeline_service.backends:
            def _mock_sd_segment(image, **_kw):
                h, w = image.shape[-2:]
                yy, xx = np.ogrid[:h, :w]
                m = np.zeros((h, w), dtype=np.uint32)
                m[(yy - 30) ** 2 + (xx - 60) ** 2 <= 25] = 1
                m[(yy - 70) ** 2 + (xx - 30) ** 2 <= 25] = 2
                return {"nuclear": m, "cytoplasm": None}

            ctrl.pipeline_service.backends["StarDist"] = SimpleNamespace(
                name="StarDist",
                supports_cytoplasm=False,
                is_available=lambda: True,
                segment=_mock_sd_segment,
            )
        pb.sample_scope_bar.set_checked_samples(["SampleB", "SampleC"])
        pb.sample_scope_bar.set_scope_mode(SCOPE_SELECTED)
        ctrl._run_segmentation_pipeline(
            {"StarPipe": [SegmentationStep("StarDist", {"nuclear_channel": 0}, rule="Nuclear (Base)")]}
        )
        _pump_until(
            qapp,
            lambda: (
                len(ctrl.pipeline_service._active_workers) == 0
                and len(ctrl._active_workers) == 0
                and "SampleB" in ctrl.state.batch_results
                and "SampleC" in ctrl.state.batch_results
            ),
            timeout_s=45.0,
        )
        assert "SampleB" in ctrl.state.masks_map
        assert "SampleC" in ctrl.state.saved_mask_index

        ctrl.state.features_df = None
        fp.sample_scope_bar.set_checked_samples(["SampleB", "SampleC"])
        fp.sample_scope_bar.set_scope_mode(SCOPE_SELECTED)
        ctrl._run_feature_extraction(["area"], ["mean"])
        _pump_until(
            qapp,
            lambda: ctrl.state.features_df is not None and len(ctrl._active_workers) == 0,
        )
        assert set(ctrl.state.features_df["Image"].unique()) == {"SampleB", "SampleC"}

        # 3. Folder All Samples Scope
        ctrl.state.features_df = None
        fp.sample_scope_bar.set_scope_mode(SCOPE_ALL)
        ctrl._run_feature_extraction(["area"], ["mean"])
        _pump_until(
            qapp,
            lambda: ctrl.state.features_df is not None and len(ctrl._active_workers) == 0,
        )
        assert set(ctrl.state.features_df["Image"].unique()) == {"SampleA", "SampleB", "SampleC"}

        # 4. Multi-Sample TMA Canvas Scope (Active Sample(s) covers canvas samples)
        ctrl.multi_sample_svc.add_samples_to_canvas(["SampleA", "SampleB"])
        _pump_until(
            qapp,
            lambda: (
                set(ctrl.state.multi_sample_images.keys()) == {"SampleA", "SampleB"}
                and len(ctrl._active_workers) == 0
            ),
        )
        ctrl.state.features_df = None
        fp.sample_scope_bar.set_scope_mode(SCOPE_ACTIVE)
        ctrl._run_feature_extraction(["area"], ["mean"])
        _pump_until(
            qapp,
            lambda: ctrl.state.features_df is not None and len(ctrl._active_workers) == 0,
        )
        assert set(ctrl.state.features_df["Image"].unique()) == {"SampleA", "SampleB"}
    finally:
        _close_controller(ctrl, qapp)
