"""Consolidated tests for segmentation disagreement, curation, SegmentationStudioDialog, DisagreementPanelWidget, and manual contours."""
from __future__ import annotations

import inspect
import re
import time
import types
from typing import Any, List, Sequence, Tuple
from unittest.mock import MagicMock

import dask.array as da
import numpy as np
import pandas as pd
import pytest
import tifffile
from matplotlib.backend_bases import MouseEvent
from qtpy.QtCore import QEvent, QItemSelectionModel, Qt
from qtpy.QtGui import QColor, QKeyEvent
from qtpy.QtTest import QTest
from qtpy.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QColorDialog,
    QDoubleSpinBox,
    QFrame,
    QLabel,
    QLineEdit,
    QWidget,
)

from iris_common.widgets.publication_studio import PublicationPlotStudioDialog
from iris_viewer.app.controller import ViewerController
from iris_viewer.app.services.multi_sample_service import MultiSampleService
from iris_viewer.core.context import AppContext
from iris_viewer.core.layers import get_layer_base_name
from iris_viewer.core.state import ViewerAppState
from iris_viewer.engine.curation import (
    FINAL_CURATED_MASK_NAME,
    MANUAL_CELL_CHOICE,
    NO_CELL_CHOICE,
    auto_adjudicate_consensus_mask,
    initialize_curated_mask,
    splice_manual_polygons_into_region,
    splice_method_into_regions,
)
from iris_viewer.engine.disagreement import (
    METHOD_QC_COLORS,
    DisagreementItem,
    DisagreementReport,
    compose_multichannel_patch_rgb,
    compute_model_disagreement,
    render_disagreement_contours_rgba,
    render_method_comparison_rgba,
)
from iris_viewer.engine.feature_extraction import extract_cell_features
from iris_viewer.widgets.disagreement_panel import (
    DisagreementPanelWidget,
    resolve_patch_channels_from_ctx,
)
from iris_viewer.widgets.legend import ViewerLegendWidget
from iris_viewer.widgets.phenotyping.diagnostics_dialog import PhenotyperDiagnosticDialog
from iris_viewer.widgets.phenotyping.gating_studio_dialog import GatingStudioDialog
from iris_viewer.widgets.segmentation_panel import SegmentationPanelWidget
from iris_viewer.widgets.segmentation_pipeline_builder import PipelineBuilderWidget
from iris_viewer.widgets.segmentation_studio_dialog import SegmentationStudioDialog


def _pump_until(qapp: QApplication, predicate, timeout_s: float = 20.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        qapp.processEvents()
        if predicate():
            return
        time.sleep(0.02)
    qapp.processEvents()
    assert predicate(), f"Timed out after {timeout_s}s waiting for condition"


def _close_controller(ctrl: ViewerController, qapp: QApplication) -> None:
    sp = getattr(ctrl, "segmentation_panel", None)
    if sp is not None and getattr(sp, "popup_dialog", None) is not None:
        try:
            sp.popup_dialog.close()
        except Exception:
            pass
    try:
        ctrl.viewer.close()
    except Exception:
        pass
    qapp.processEvents()


def _wrap_nuc(mask: np.ndarray) -> dict:
    return {"nuclear": mask.astype(np.uint32), "cytoplasm": None}


class TestModelDisagreement:
    def test_split_detection_and_heatmap_boost(self):
        ref = np.zeros((40, 40), dtype=np.uint32)
        ref[10:30, 10:30] = 1

        peer = np.zeros((40, 40), dtype=np.uint32)
        peer[10:30, 10:20] = 1
        peer[10:30, 20:30] = 2

        report = compute_model_disagreement(
            {"Ref": _wrap_nuc(ref), "Peer": _wrap_nuc(peer)},
            compare_mode="Nuclear Masks",
            reference_method="Ref",
            iou_threshold=0.65,
        )

        assert isinstance(report, DisagreementReport)
        assert report.flagged_regions == 1
        assert report.agreed_cells == 0
        assert report.category_counts["Split"] == 1
        assert len(report.items) == 1

        item = report.items[0]
        assert isinstance(item, DisagreementItem)
        assert item.category == "Split"
        assert item.method_cell_ids == {"Ref": [1], "Peer": [1, 2]}
        assert item.bbox == (10, 10, 30, 30)
        assert 0.0 <= item.severity <= 1.0
        # Split interior heatmap should be boosted despite both predicting foreground
        assert float(report.disagreement_heatmap[20, 15]) >= 0.75
        assert float(report.agreement_map[20, 15]) <= 0.25

        rgba = render_disagreement_contours_rgba(
            {"Ref": _wrap_nuc(ref), "Peer": _wrap_nuc(peer)}, report
        )
        assert rgba.shape == (40, 40, 4)
        assert rgba.dtype == np.float32
        # Red contour on split boundary
        expected_red = np.array([1.0, 59.0 / 255.0, 48.0 / 255.0, 1.0], dtype=np.float32)
        assert np.allclose(rgba[10, 15], expected_red, atol=1e-4)

    def test_merge_detection_and_contour_color(self):
        ref = np.zeros((40, 40), dtype=np.uint32)
        ref[10:30, 10:20] = 1
        ref[10:30, 20:30] = 2

        peer = np.zeros((40, 40), dtype=np.uint32)
        peer[10:30, 10:30] = 1

        report = compute_model_disagreement(
            {"Ref": _wrap_nuc(ref), "Peer": _wrap_nuc(peer)},
            reference_method="Ref",
            iou_threshold=0.65,
        )

        assert report.total_ref_cells == 2
        assert report.agreed_cells == 0
        assert report.flagged_regions == 1
        assert report.category_counts["Merge"] == 1
        item = report.items[0]
        assert item.category == "Merge"
        assert item.method_cell_ids == {"Ref": [1, 2], "Peer": [1]}

        rgba = render_disagreement_contours_rgba(
            {"Ref": _wrap_nuc(ref), "Peer": _wrap_nuc(peer)}, report
        )
        expected_purple = np.array(
            [191.0 / 255.0, 90.0 / 255.0, 242.0 / 255.0, 1.0], dtype=np.float32
        )
        assert np.allclose(rgba[15, 19], expected_purple, atol=1e-4)

    def test_boundary_shift_and_threshold_sensitivity(self):
        ref = np.zeros((40, 40), dtype=np.uint32)
        ref[10:20, 10:20] = 1  # 100 px

        peer = np.zeros((40, 40), dtype=np.uint32)
        peer[10:20, 13:23] = 1  # 100 px, inter = 70, union = 130, IoU = 70/130 ~= 0.5385

        res = {"Ref": _wrap_nuc(ref), "Peer": _wrap_nuc(peer)}
        rep_strict = compute_model_disagreement(res, reference_method="Ref", iou_threshold=0.65)
        assert rep_strict.category_counts["Boundary Shift"] == 1
        assert rep_strict.flagged_regions == 1
        assert rep_strict.items[0].category == "Boundary Shift"
        assert rep_strict.items[0].best_iou == pytest.approx(70.0 / 130.0, abs=1e-4)

        rgba = render_disagreement_contours_rgba(res, rep_strict)
        expected_amber = np.array([1.0, 204.0 / 255.0, 0.0, 1.0], dtype=np.float32)
        assert np.allclose(rgba[10, 15], expected_amber, atol=1e-4)

        rep_relaxed = compute_model_disagreement(res, reference_method="Ref", iou_threshold=0.50)
        assert rep_relaxed.category_counts["Agreed"] == 1
        assert rep_relaxed.flagged_regions == 0
        assert rep_relaxed.agreed_cells == 1

    def test_model_exclusive_ref_and_orphan_peer(self):
        ref = np.zeros((50, 50), dtype=np.uint32)
        ref[5:15, 5:15] = 1  # Exclusive to Ref
        ref[30:40, 30:40] = 2  # Shared

        peer = np.zeros((50, 50), dtype=np.uint32)
        peer[30:40, 30:40] = 1  # Shared
        peer[5:15, 35:45] = 2  # Exclusive orphan to Peer

        res = {"Ref": _wrap_nuc(ref), "Peer": _wrap_nuc(peer)}
        report = compute_model_disagreement(res, reference_method="Ref", iou_threshold=0.65)

        assert report.total_ref_cells == 2
        assert report.agreed_cells == 1
        assert report.category_counts["Agreed"] == 1
        assert report.category_counts["Model-Exclusive"] == 2
        assert report.flagged_regions == 2
        assert all(it.category == "Model-Exclusive" for it in report.items)
        present_methods = [set(it.method_cell_ids.keys()) for it in report.items]
        assert {"Ref"} in present_methods
        assert {"Peer"} in present_methods

        rgba = render_disagreement_contours_rgba(res, report, show_agreed=True)
        expected_cyan = np.array([0.0, 229.0 / 255.0, 1.0, 1.0], dtype=np.float32)
        expected_green = np.array(
            [52.0 / 255.0, 199.0 / 255.0, 89.0 / 255.0, 1.0], dtype=np.float32
        )
        assert np.allclose(rgba[5, 8], expected_cyan, atol=1e-4)
        assert np.allclose(rgba[30, 35], expected_green, atol=1e-4)

    def test_single_model_edge_case_and_pairwise_matrices(self):
        m = np.zeros((32, 32), dtype=np.uint32)
        m[4:12, 4:12] = 1
        m[18:26, 18:26] = 2

        report = compute_model_disagreement({"OnlyModel": _wrap_nuc(m)})
        assert report.methods == ["OnlyModel"]
        assert report.reference_method == "OnlyModel"
        assert report.total_ref_cells == 2
        assert report.agreed_cells == 2
        assert report.flagged_regions == 0
        assert report.items == []
        assert report.category_counts["Agreed"] == 2
        assert report.mean_iou == pytest.approx(1.0)
        assert float(report.disagreement_heatmap.max()) == 0.0
        assert float(report.agreement_map.min()) == 1.0
        assert report.pairwise_dice.shape == (1, 1)
        assert report.pairwise_iou.shape == (1, 1)
        assert float(report.pairwise_dice.iloc[0, 0]) == pytest.approx(1.0)
        assert float(report.pairwise_iou.iloc[0, 0]) == pytest.approx(1.0)
        assert list(report.model_summary.columns) == [
            "Method",
            "Cell_Count",
            "Median_Area_px",
            "Mean_Peer_IoU",
        ]

    def test_compare_modes_cytoplasm_and_both(self):
        nuc_a = np.zeros((32, 32), dtype=np.uint32)
        nuc_a[10:14, 10:14] = 1
        cyto_a = np.zeros((32, 32), dtype=np.uint32)
        cyto_a[8:18, 8:18] = 1

        nuc_b = nuc_a.copy()
        cyto_b = np.zeros((32, 32), dtype=np.uint32)
        cyto_b[8:18, 12:22] = 1  # Shifted cytoplasm only

        res = {
            "A": {"nuclear": nuc_a, "cytoplasm": cyto_a},
            "B": {"nuclear": nuc_b, "cytoplasm": cyto_b},
        }
        rep_nuc = compute_model_disagreement(res, compare_mode="Nuclear Masks")
        rep_cyto = compute_model_disagreement(res, compare_mode="Cytoplasm Masks")
        rep_both = compute_model_disagreement(res, compare_mode="Both")

        assert rep_nuc.agreed_cells == 1
        assert rep_cyto.category_counts["Boundary Shift"] == 1
        assert rep_both.category_counts["Boundary Shift"] == 1
        assert np.allclose(rep_cyto.pairwise_dice.values, rep_cyto.pairwise_dice.values.T)
        assert np.allclose(rep_cyto.pairwise_iou.values, rep_cyto.pairwise_iou.values.T)


def test_segmentation_panel_open_studio_dialog_and_alias(qapp):
    from iris_viewer.widgets.segmentation_studio_dialog import SegmentationStudioDialog

    assert SegmentationStudioDialog._sync_state is SegmentationStudioDialog.refresh_data

    panel = SegmentationPanelWidget()
    panel.open_studio_dialog()
    assert panel.popup_dialog is not None
    # Second call triggers refresh_data() cleanly without AttributeError
    panel.open_studio_dialog()
    panel.popup_dialog.close()
    panel.close()


def test_popup_dialogs_have_qt_window_flag(qapp):
    from iris_viewer.widgets.phenotyping.gating_studio_dialog import GatingStudioDialog
    from iris_viewer.widgets.phenotyping.sample_impact_dialog import SampleImpactDialog
    from iris_viewer.widgets.segmentation_studio_dialog import SegmentationStudioDialog

    for cls in (SegmentationStudioDialog, GatingStudioDialog, SampleImpactDialog):
        dlg = cls()
        assert bool(dlg.windowFlags() & Qt.Window), f"{cls.__name__} missing Qt.Window flag"
        dlg.close()


def test_disagreement_and_studio_signals_wired(qapp):
    from iris_viewer.app.controller import ViewerController
    from iris_viewer.widgets.segmentation_studio_dialog import SegmentationStudioDialog

    dp = DisagreementPanelWidget()
    review_svc = MagicMock()
    state = ViewerAppState()
    state.segmentation_results = {
        "Cellpose": {"nuclear": np.ones((8, 8), dtype=np.uint32), "cytoplasm": None},
        "StarDist": {"nuclear": np.ones((8, 8), dtype=np.uint32), "cytoplasm": None},
    }
    dummy_ctrl = types.SimpleNamespace(
        disagreement_panel=dp,
        review_svc=review_svc,
        legend_widget=MagicMock(),
        _compute_disagreement=MagicMock(),
        _on_active_segmentation_method_changed=MagicMock(),
        _toggle_interactive_review=MagicMock(),
        _select_layer=MagicMock(),
    )
    ViewerController._bind_disagreement_signals(dummy_ctrl)

    dp.btn_compute_disagreement.click()
    dummy_ctrl._compute_disagreement.assert_called_once()

    dp.slider_threshold.setValue(72)
    review_svc.update_disagreement_overlay.assert_called_with(0.72)

    dp.hotspotSelected.emit(1)
    review_svc.jump_to_issue.assert_called_with(1)

    dp.btn_next_issue.click()
    review_svc.next_issue.assert_called_once()

    dp.btn_prev_issue.click()
    review_svc.prev_issue.assert_called_once()

    dp.update_available_methods(["Cellpose", "StarDist"], active_method="Cellpose")
    dp.combo_active_method.setCurrentText("StarDist")
    dummy_ctrl._on_active_segmentation_method_changed.assert_called_with("StarDist")

    assert not hasattr(dp, "btn_flicker")
    dp.btn_use_single_model.click()
    review_svc.use_pipeline_as_final_mask.assert_called_with("StarDist")

    dp.btn_auto_consensus.click()
    review_svc.auto_adjudicate_final_mask.assert_called_once()

    dp.combo_override_method.setCurrentText("Cellpose")
    dp.btn_draw_curation_roi.click()
    review_svc.draw_curation_roi.assert_called_once()

    dp.btn_apply_curation_roi.click()
    review_svc.apply_roi_curation.assert_called_with("Cellpose")

    dp.combo_category_filter.setCurrentText("Split")
    review_svc.set_category_filter.assert_called_with("Split")

    dp.chk_show_heatmap.setChecked(True)
    review_svc.toggle_overlay_visibility.assert_called_with(True, True)
    dp.chk_show_heatmap.setChecked(False)
    review_svc.toggle_overlay_visibility.assert_called_with(False, True)

    dp.chk_enable_review.setChecked(True)
    dummy_ctrl._toggle_interactive_review.assert_called_with(True)

    ctx = AppContext(state=state, review_svc=review_svc)
    studio = SegmentationStudioDialog(ctx=ctx, disagreement_panel=dp)
    studio.btn_next_issue.click()
    assert review_svc.next_issue.call_count == 2
    studio.btn_prev_issue.click()
    assert review_svc.prev_issue.call_count == 2

    assert not hasattr(studio, "btn_flicker")
    assert not hasattr(studio, "combo_flicker_a")
    assert not hasattr(studio, "combo_flicker_b")

    studio.combo_active_method.setCurrentText("StarDist")
    studio.btn_set_active_mask.click()
    review_svc.use_pipeline_as_final_mask.assert_called_with("StarDist")
    assert review_svc.use_pipeline_as_final_mask.call_count == 2

    studio.btn_auto_consensus.click()
    assert review_svc.auto_adjudicate_final_mask.call_count == 2

    studio.btn_draw_curation_roi.click()
    assert review_svc.draw_curation_roi.call_count == 2

    studio.combo_override_method.setCurrentText("Cellpose")
    studio.btn_apply_curation_roi.click()
    review_svc.apply_roi_curation.assert_called_with("Cellpose")
    assert review_svc.apply_roi_curation.call_count == 2

    studio.close()
    dp.close()
    qapp.processEvents()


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


@pytest.mark.slow_regression
def test_round2_mask_visualization_defaults_across_viewer(qapp, tmp_path):
    """Verify contour=0, nuclear opacity=0.8, and cytoplasm opacity=0.5 everywhere."""
    img_2ch, mask_2ch = _make_2ch_tissue_and_mask((96, 96))
    mask_path = tmp_path / "SampleA_mask.tiff"
    tifffile.imwrite(str(mask_path), mask_2ch)

    ctrl = ViewerController()
    try:
        # 1. Single-sample ViewerController segmentation completion & ROI preview
        nuc_m = mask_2ch[0].astype(np.uint32)
        cyto_m = mask_2ch[1].astype(np.uint32)
        ctrl.state.current_sample_name = "SampleA"
        ctrl._on_group_complete("PipeA", {"nuclear": nuc_m, "cytoplasm": cyto_m})
        ctrl._on_roi_preview_complete(
            "PipeA",
            (0, 0, 64, 64),
            {"nuclear": nuc_m[:64, :64], "cytoplasm": cyto_m[:64, :64]},
        )

        for lyr_name in ("PipeA Nuclear Mask", "ROI Preview - Nuclear"):
            lyr = ctrl.viewer.layers[lyr_name]
            assert lyr.contour == 0
            assert lyr.opacity == pytest.approx(0.8)
        for lyr_name in ("PipeA Cyto Mask", "ROI Preview - Cytoplasm"):
            lyr = ctrl.viewer.layers[lyr_name]
            assert lyr.contour == 0
            assert lyr.opacity == pytest.approx(0.5)

        # 2. ImageService.load_and_display_mask (2-ch nuclear + cytoplasm TIFF)
        ctrl.viewer.layers.clear()
        ctrl.added_legend_entries.clear()
        ctrl.image_svc.load_and_display_mask(mask_path, "SampleA", scale_val=1.0)
        nuc_loaded = ctrl.viewer.layers["Nuclear Segmentation"]
        cyto_loaded = ctrl.viewer.layers["Cytoplasm Segmentation"]
        assert nuc_loaded.contour == 0
        assert nuc_loaded.opacity == pytest.approx(0.8)
        assert cyto_loaded.contour == 0
        assert cyto_loaded.opacity == pytest.approx(0.5)

        # 3. ReviewService.set_active_mask_layers & flicker_models
        ctrl.viewer.layers.clear()
        ctrl.state.segmentation_results = {
            "MethodA": {"nuclear": nuc_m, "cytoplasm": cyto_m},
            "MethodB": {"nuclear": nuc_m.copy(), "cytoplasm": cyto_m.copy()},
        }
        shown = ctrl.review_svc.flicker_models("MethodA", "MethodB")
        assert shown == "MethodA"
        for m in ("MethodA", "MethodB"):
            assert ctrl.viewer.layers[f"{m} Nuclear Mask"].contour == 0
            assert ctrl.viewer.layers[f"{m} Nuclear Mask"].opacity == pytest.approx(0.8)
            assert ctrl.viewer.layers[f"{m} Cyto Mask"].contour == 0
            assert ctrl.viewer.layers[f"{m} Cyto Mask"].opacity == pytest.approx(0.5)

        ctrl.review_svc.set_active_mask_layers("MethodB")
        assert ctrl.viewer.layers["MethodB Nuclear Mask"].visible is True
        assert ctrl.viewer.layers["MethodB Nuclear Mask"].contour == 0
        assert ctrl.viewer.layers["MethodB Nuclear Mask"].opacity == pytest.approx(0.8)
        assert ctrl.viewer.layers["MethodB Cyto Mask"].contour == 0
        assert ctrl.viewer.layers["MethodB Cyto Mask"].opacity == pytest.approx(0.5)

        # 4. MultiSampleService._on_samples_loaded
        ctrl.viewer.layers.clear()
        ctrl.state.sample_layers_map.clear()
        ctrl.state.multi_sample_images.clear()
        ms_svc = ctrl.multi_sample_svc
        assert isinstance(ms_svc, MultiSampleService)
        loaded_payload = [
            (
                "Core1",
                [("DAPI", img_2ch[0].astype(np.float32), [0.0, 5000.0])],
                [nuc_m, cyto_m],
                pd.DataFrame(),
                "cell_type",
                img_2ch,
            ),
            (
                "Core2",
                [("DAPI", img_2ch[0].astype(np.float32), [0.0, 5000.0])],
                [nuc_m, cyto_m],
                pd.DataFrame(),
                "cell_type",
                img_2ch,
            ),
        ]
        ms_svc._on_samples_loaded(loaded_payload, ["Core1", "Core2"], scale_val=1.0)
        nuc_layers = [
            lyr for lyr in ctrl.viewer.layers if get_layer_base_name(lyr) == "Nuclear Segmentation"
        ]
        cyto_layers = [
            lyr
            for lyr in ctrl.viewer.layers
            if get_layer_base_name(lyr) == "Cytoplasm Segmentation"
        ]
        assert len(nuc_layers) == 2
        assert len(cyto_layers) == 2
        for lyr in nuc_layers:
            assert lyr.contour == 0
            assert lyr.opacity == pytest.approx(0.8)
        for lyr in cyto_layers:
            assert lyr.contour == 0
            assert lyr.opacity == pytest.approx(0.5)
    finally:
        _close_controller(ctrl, qapp)


@pytest.mark.slow_regression
def test_round2_disagreement_metrics_method_colors_and_hotspot_inspector(qapp, monkeypatch):
    """Verify Dice, Overlap %, method checkboxes/swatches, overlays, legend, & Studio."""
    nuc_a = np.zeros((80, 80), dtype=np.uint32)
    nuc_b = np.zeros((80, 80), dtype=np.uint32)
    nuc_loaded = np.zeros((80, 80), dtype=np.uint32)

    # Cell 1: MethodA is 4x5 (20 px) strictly inside MethodB 10x10 (100 px) -> overlap_coeff=1.0
    nuc_a[10:14, 10:15] = 1
    nuc_b[8:18, 8:18] = 1
    # Cell 2: Split in MethodB
    nuc_a[45:60, 40:60] = 2
    nuc_b[45:60, 40:49] = 2
    nuc_b[45:60, 50:60] = 3
    nuc_loaded[5:10, 5:10] = 1

    seg_results = {
        "Loaded": {"nuclear": nuc_loaded, "cytoplasm": None},
        "PipeA": {"nuclear": nuc_a, "cytoplasm": None},
        "PipeB": {"nuclear": nuc_b, "cytoplasm": None},
    }

    report = compute_model_disagreement(
        seg_results,
        compare_mode="Nuclear Masks",
        reference_method="PipeA",
        iou_threshold=0.65,
        selected_methods=["PipeA", "PipeB"],
    )
    assert report.methods == ["PipeA", "PipeB"]
    assert report.flagged_regions >= 1
    first_item = report.items[0]
    assert 0.0 < first_item.dice <= 1.0
    assert 0.0 < first_item.overlap_coeff <= 1.0
    nested_items = [it for it in report.items if 1 in it.method_cell_ids.get("PipeA", [])]
    assert nested_items
    assert nested_items[0].overlap_coeff == pytest.approx(1.0)

    rgba, resolved_colors = render_method_comparison_rgba(
        seg_results,
        compare_mode="Nuclear Masks",
        selected_methods=["PipeA", "PipeB"],
    )
    assert rgba.shape == (80, 80, 4)
    assert resolved_colors["PipeA"] == METHOD_QC_COLORS[0]
    assert resolved_colors["PipeB"] == METHOD_QC_COLORS[1]
    assert np.any(rgba[..., 3] > 0.9)

    # Wire real Viewer + DisagreementPanelWidget + ViewerLegendWidget + ReviewService + Studio
    ctrl = ViewerController()
    try:
        ctrl.state.raw_image = np.ones((2, 80, 80), dtype=np.float32) * 100.0
        ctrl.state.segmentation_results = seg_results
        ctrl.control_widget.chk_canvas_legend.setChecked(True)
        qapp.processEvents()

        dp = ctrl.disagreement_panel
        assert dp.get_overlay_color_mode() == "Color by Method"
        dp.update_available_methods(
            ["Loaded", "PipeA", "PipeB"],
            active_method="PipeA",
            cell_counts={"Loaded": 1, "PipeA": 2, "PipeB": 3},
        )
        # Auto-unchecked "Loaded" when >= 2 computed pipelines exist
        assert dp.get_selected_methods() == ["PipeA", "PipeB"]

        # Customize PipeB color via mocked QColorDialog
        color_events = []
        dp.methodColorsChanged.connect(color_events.append)
        monkeypatch.setattr(
            QColorDialog, "getColor", staticmethod(lambda *a, **kw: QColor("#12AAFF"))
        )
        dp._method_row_widgets["PipeB"]["swatch"].click()
        qapp.processEvents()
        assert dp.get_method_colors()["PipeB"] == "#12aaff"
        assert color_events

        ctrl.review_svc.render_disagreement_overlays(report)
        assert "Method Comparison Overlay" in ctrl.viewer.layers
        mc_lyr = ctrl.viewer.layers["Method Comparison Overlay"]
        assert mc_lyr.visible is True
        assert mc_lyr.metadata["method_colors"]["PipeB"] == "#12aaff"

        assert isinstance(ctrl.legend_widget, ViewerLegendWidget)
        rows_by_name = {r.name: r for r in ctrl.legend_widget.disagreement_method_rows}
        assert set(rows_by_name.keys()) == {"Loaded", "PipeA", "PipeB"}
        assert rows_by_name["Loaded"].checkbox.isChecked() is False
        assert rows_by_name["PipeA"].checkbox.isChecked() is True
        assert rows_by_name["PipeB"].checkbox.isChecked() is True

        ctrl.review_svc.show_competing_masks(first_item.method_cell_ids)
        assert "Active Disagreement Isolation" in ctrl.viewer.layers
        iso_lyr = ctrl.viewer.layers["Active Disagreement Isolation"]
        assert iso_lyr.metadata["method_colors"]["PipeB"] == "#12aaff"

        # CanvasLegendOverlay displays QC method rows cleanly
        ctrl.control_widget.canvas_legend.show()
        ctrl.control_widget.canvas_legend.refresh()
        canvas_texts = [
            lbl.text() for lbl in ctrl.control_widget.canvas_legend.findChildren(QLabel)
        ]
        assert any("PipeB (QC)" in t for t in canvas_texts)

        # SegmentationStudioDialog: Method Color Key pills + 8-col table + Hotspot Patch Inspector
        studio = SegmentationStudioDialog(
            ctx=ctrl._ctx,
            disagreement_panel=dp,
            feature_panel=ctrl.feature_panel,
        )
        try:
            assert len(studio._pill_widgets) == 3
            headers = [
                studio.table_issues.horizontalHeaderItem(c).text()
                for c in range(studio.table_issues.columnCount())
            ]
            assert headers == [
                "#",
                "Region ID",
                "Category",
                "Best IoU",
                "Dice",
                "Overlap %",
                "Models",
                "Picked",
            ]
            assert studio.table_issues.rowCount() == len(report.items)

            tab_titles = [
                studio.right_tabs.tabText(i) for i in range(studio.right_tabs.count())
            ]
            assert "Hotspot Patch Inspector" in tab_titles
            studio.right_tabs.setCurrentIndex(tab_titles.index("Hotspot Patch Inspector"))
            studio.table_issues.selectRow(0)
            qapp.processEvents()
            assert len(studio.fig_hotspot.axes) >= 1
            hs_ax = studio.fig_hotspot.axes[0]
            assert hs_ax.get_legend() is not None
            assert "Hotspot #" in hs_ax.get_title()
        finally:
            studio.close()
            qapp.processEvents()
    finally:
        _close_controller(ctrl, qapp)


@pytest.mark.slow_regression
def test_round3_tabs_untruncated_and_multichannel_hotspot_inspector(qapp):
    """Verify full untruncated QTabBar text, lazy Dask RGB compositing, & channel UI."""
    # A. Tab bar non-elision across dialogs/widgets
    ctrl = ViewerController()
    pb = PipelineBuilderWidget()
    diag = PhenotyperDiagnosticDialog()
    gating = GatingStudioDialog()
    pub = PublicationPlotStudioDialog(plot_fn=lambda fig, cfg: None)
    try:
        for tab_w in (pb.tab_widget, diag.tabs, gating.tabs, pub.tabs):
            bar = tab_w.tabBar()
            assert bar.elideMode() == Qt.ElideNone
            assert bar.font().bold() is True

        # B. Setup multi-channel image, Napari marker layers, and 2-model disagreement
        h, w = 96, 96
        img_np = np.zeros((3, h, w), dtype=np.float32)
        img_np[0, 15:45, 15:45] = 800.0   # DAPI
        img_np[1, 10:50, 10:50] = 600.0   # PanCK
        img_np[2, 55:80, 55:80] = 700.0   # CD45
        dask_img = da.from_array(img_np, chunks=(1, 48, 48))

        ctrl.state.markers = ["DAPI", "PanCK", "CD45"]
        ctrl.state.raw_image = dask_img
        ctrl.viewer.add_image(img_np[0], name="DAPI", colormap="blue", visible=True)
        ctrl.viewer.add_image(img_np[1], name="PanCK", colormap="green", visible=False)
        ctrl.viewer.add_image(img_np[2], name="CD45", colormap="magenta", visible=True)

        # Headless engine patch composer: lazy Dask slice + custom channel combinations
        rgb_dapi_cd45 = compose_multichannel_patch_rgb(
            dask_img,
            (10, 10, 85, 85),
            channel_indices=[0, 2],
            channel_colors={0: "#4DA6FF", 2: "#FF4081"},
        )
        assert rgb_dapi_cd45.shape == (75, 75, 3)
        assert rgb_dapi_cd45[10, 10, 2] > 0.5  # DAPI blue signal present
        assert rgb_dapi_cd45[55, 55, 0] > 0.5  # CD45 magenta signal present

        rgb_empty = compose_multichannel_patch_rgb(
            dask_img, (10, 10, 50, 50), channel_indices=[]
        )
        assert rgb_empty.shape == (40, 40, 3)
        assert float(np.max(rgb_empty)) == 0.0

        nuc_a = np.zeros((h, w), dtype=np.uint32)
        nuc_b = np.zeros((h, w), dtype=np.uint32)
        nuc_a[20:40, 20:40] = 1
        nuc_b[24:46, 24:46] = 1

        seg_results = {
            "Cellpose": {"nuclear": nuc_a, "cytoplasm": None},
            "InstanSeg": {"nuclear": nuc_b, "cytoplasm": None},
        }
        ctrl.state.segmentation_results = seg_results
        report = compute_model_disagreement(
            seg_results, compare_mode="Nuclear Masks", iou_threshold=0.75
        )
        ctrl.state.disagreement_report = report

        studio = SegmentationStudioDialog(
            ctx=ctrl._ctx,
            disagreement_panel=ctrl.disagreement_panel,
            feature_panel=ctrl.feature_panel,
        )
        try:
            studio.show()
            qapp.processEvents()
            bar = studio.right_tabs.tabBar()
            assert bar.elideMode() == Qt.ElideNone
            fm = bar.fontMetrics()
            for i in range(bar.count()):
                txt_w = fm.horizontalAdvance(bar.tabText(i))
                assert bar.tabRect(i).width() >= txt_w, (
                    f"Tab {bar.tabText(i)!r} clipped: {bar.tabRect(i).width()} < {txt_w}"
                )

            # Streamlined Reference + Final Mask Builder controls (Blink Compare removed)
            assert not hasattr(studio, "btn_flicker")
            assert not hasattr(studio, "combo_flicker_a")
            assert not hasattr(studio, "combo_flicker_b")
            assert not hasattr(ctrl.disagreement_panel, "btn_flicker")
            assert studio.combo_ref_method.count() == 2
            assert hasattr(ctrl.disagreement_panel, "btn_use_single_model")
            assert hasattr(ctrl.disagreement_panel, "btn_auto_consensus")
            assert hasattr(studio, "btn_set_active_mask")
            assert hasattr(studio, "btn_auto_consensus")
            assert hasattr(studio, "btn_accept_selected_rows")
            assert hasattr(studio, "btn_accept_filtered")
            assert hasattr(studio, "btn_draw_curation_roi")
            assert hasattr(studio, "btn_apply_curation_roi")

            # Marker menu syncs active Napari channels (DAPI & CD45 True, PanCK False)
            assert set(studio._hotspot_channel_actions.keys()) == {0, 1, 2}
            assert studio._hotspot_channel_actions[0].isChecked() is True
            assert studio._hotspot_channel_actions[1].isChecked() is False
            assert studio._hotspot_channel_actions[2].isChecked() is True

            # Toggle PanCK on in Hotspot Patch Inspector and switch to Side-by-Side
            studio._hotspot_channel_actions[1].trigger()
            studio.combo_hotspot_view.setCurrentText("Side-by-Side Per Method")
            qapp.processEvents()
            assert len(studio.fig_hotspot.axes) == 2

            # Switch back to Composite Overlay -> 1 axis with legend & marker channels
            studio.combo_hotspot_view.setCurrentText("Composite Overlay")
            qapp.processEvents()
            assert len(studio.fig_hotspot.axes) == 1
        finally:
            studio.close()
            qapp.processEvents()
    finally:
        for wdg in (pb, diag, gating, pub):
            try:
                wdg.close()
            except Exception:
                pass
        _close_controller(ctrl, qapp)


@pytest.mark.slow_regression
def test_round3_hollow_contours_preserve_underlying_channels_on_canvas(qapp):
    """Verify Disagreement QC hides opaque filled masks so fluorescence channels stay visible."""
    h, w = 80, 80
    nuc_a = np.zeros((h, w), dtype=np.uint32)
    nuc_b = np.zeros((h, w), dtype=np.uint32)
    nuc_a[15:35, 15:35] = 1
    nuc_b[20:42, 20:42] = 1

    seg_results = {
        "MethodA": {"nuclear": nuc_a, "cytoplasm": None},
        "MethodB": {"nuclear": nuc_b, "cytoplasm": None},
    }

    # Engine default fill_alpha is 0.0 -> interior pixels are completely transparent
    rgba, _colors = render_method_comparison_rgba(seg_results, compare_mode="Nuclear Masks")
    assert rgba[25, 25, 3] == pytest.approx(0.0)
    assert rgba[15, 25, 3] == pytest.approx(1.0)

    ctrl = ViewerController()
    try:
        dapi = np.ones((h, w), dtype=np.float32) * 500.0
        panck = np.ones((h, w), dtype=np.float32) * 300.0
        img_2ch = np.stack([dapi, panck], axis=0)
        ctrl.state.markers = ["DAPI", "PanCK"]
        ctrl.state.raw_image = img_2ch
        lyr_dapi = ctrl.viewer.add_image(dapi, name="DAPI", colormap="blue", visible=True)
        lyr_panck = ctrl.viewer.add_image(panck, name="PanCK", colormap="green", visible=True)

        # Simulate completed segmentation with filled Labels layers visible
        ctrl.state.segmentation_results = seg_results
        ctrl.state.set_active_segmentation_method("MethodA")
        lbl_a = ctrl.viewer.add_labels(nuc_a, name="MethodA Nuclear Mask", opacity=0.8, visible=True)
        lbl_b = ctrl.viewer.add_labels(nuc_b, name="MethodB Nuclear Mask", opacity=0.8, visible=False)
        lbl_a.contour = 0
        lbl_b.contour = 0

        dp = ctrl.disagreement_panel
        dp.update_available_methods(["MethodA", "MethodB"], active_method="MethodA")
        assert dp.chk_show_heatmap.isChecked() is False
        assert dp.chk_show_contours.isChecked() is True
        assert dp.chk_keep_filled_mask.isChecked() is False

        report: DisagreementReport = compute_model_disagreement(
            seg_results, compare_mode="Nuclear Masks", iou_threshold=0.75
        )
        ctrl.review_svc.render_disagreement_overlays(report)

        # Underlying fluorescence channels stay visible; solid filled Labels masks are hidden!
        assert lyr_dapi.visible is True
        assert lyr_panck.visible is True
        assert lbl_a.visible is False
        assert lbl_b.visible is False
        assert ctrl.viewer.layers["Disagreement Heatmap"].visible is False
        mc_lyr = ctrl.viewer.layers["Method Comparison Overlay"]
        assert mc_lyr.visible is True
        # Interior pixel of overlapped region has alpha=0.0 so fluorescence shines through
        assert mc_lyr.data[26, 26, 3] == pytest.approx(0.0)

        # Navigating to a hotspot renders hollow isolation contours & updates embedded dock preview
        ctrl.review_svc.next_issue()
        iso_lyr = ctrl.viewer.layers["Active Disagreement Isolation"]
        assert iso_lyr.visible is True
        assert iso_lyr.data[26, 26, 3] == pytest.approx(0.0)
        assert isinstance(report.items[0], DisagreementItem)
        assert len(dp.fig_mini_hotspot.axes) == 1
        assert "Hotspot #" in dp.fig_mini_hotspot.axes[0].get_title()

        # Opt-in to Keep Filled Mask keeps MethodA Nuclear Mask visible during QC
        dp.chk_keep_filled_mask.setChecked(True)
        qapp.processEvents()
        assert lbl_a.visible is True

        # Unchecking Show Contours (with Keep Filled Mask off) restores active filled mask
        dp.chk_keep_filled_mask.setChecked(False)
        dp.chk_show_contours.setChecked(False)
        qapp.processEvents()
        assert mc_lyr.visible is False
        assert lbl_a.visible is True
        assert lyr_dapi.visible is True
    finally:
        _close_controller(ctrl, qapp)


def test_round5_curation_consensus_and_region_splicing():
    """3-model consensus fixes Merge error and splicing supports hotspots, batch & polygon ROI."""
    h, w = 80, 80
    # ModelA has a Merge error in top-left (cells 1 & 2 merged into label 1) plus agreed cell 3
    nuc_a = np.zeros((h, w), dtype=np.uint32)
    cyto_a = np.zeros((h, w), dtype=np.uint32)
    nuc_a[10:22, 10:36] = 1
    cyto_a[8:24, 8:38] = 1
    nuc_a[50:62, 50:62] = 2
    cyto_a[48:64, 48:64] = 2

    # ModelB and ModelC both split top-left into two separate touching cells (labels 1 & 2) + cell 3
    nuc_b = np.zeros((h, w), dtype=np.uint32)
    cyto_b = np.zeros((h, w), dtype=np.uint32)
    nuc_b[10:22, 10:22] = 1
    nuc_b[10:22, 23:36] = 2
    cyto_b[8:24, 8:22] = 1
    cyto_b[8:24, 23:38] = 2
    nuc_b[50:62, 50:62] = 3
    cyto_b[48:64, 48:64] = 3

    nuc_c = np.zeros((h, w), dtype=np.uint32)
    cyto_c = np.zeros((h, w), dtype=np.uint32)
    nuc_c[10:22, 10:22] = 1
    nuc_c[10:22, 23:36] = 2
    cyto_c[8:24, 8:22] = 1
    cyto_c[8:24, 23:38] = 2
    nuc_c[50:62, 50:62] = 3
    cyto_c[48:64, 48:64] = 3

    seg_results = {
        "ModelA": {"nuclear": nuc_a, "cytoplasm": cyto_a},
        "ModelB": {"nuclear": nuc_b, "cytoplasm": cyto_b},
        "ModelC": {"nuclear": nuc_c, "cytoplasm": cyto_c},
    }
    report = compute_model_disagreement(
        seg_results,
        compare_mode="Nuclear Masks",
        reference_method="ModelA",
        iou_threshold=0.75,
    )
    consensus = auto_adjudicate_consensus_mask(seg_results, report)
    assert consensus.curated_regions_count >= 1
    # Merge resolved into 2 separate cells + preserved cell 3 -> 3 total cells, N_nuc == N_cyto
    assert set(np.unique(consensus.nuclear).tolist()) - {0} == {1, 2, 3}
    assert set(np.unique(consensus.cytoplasm).tolist()) - {0} == {1, 2, 3}

    # Test initialize + splice_method_into_regions with DisagreementItem & polygon_yx
    base_state = initialize_curated_mask(seg_results, "ModelA")
    assert set(np.unique(base_state.nuclear).tolist()) - {0} == {1, 2}

    item = DisagreementItem(
        region_id=1,
        category="Merge",
        severity=0.6,
        best_iou=0.4,
        bbox=(8, 8, 25, 40),
        centroid_yx=(16.0, 22.0),
        method_cell_ids={"ModelA": [1], "ModelB": [1, 2], "ModelC": [1, 2]},
        dice=0.5,
        overlap_coeff=0.6,
    )
    spliced_item = splice_method_into_regions(
        base_state, seg_results, "ModelB", items=[item]
    )
    assert set(np.unique(spliced_item.nuclear).tolist()) - {0} == {1, 2, 3}
    assert set(np.unique(spliced_item.cytoplasm).tolist()) - {0} == {1, 2, 3}

    # Test polygon ROI splicing from ModelC onto a ModelA base where ModelC has no cytoplasm
    seg_no_cyto = {
        "ModelA": {"nuclear": nuc_a, "cytoplasm": cyto_a},
        "ModelC": {"nuclear": nuc_c, "cytoplasm": None},
    }
    state_a = initialize_curated_mask(seg_no_cyto, "ModelA")
    poly = np.array([[5, 5], [5, 40], [26, 40], [26, 5]], dtype=float)
    spliced_poly = splice_method_into_regions(
        state_a, seg_no_cyto, "ModelC", polygon_yx=poly
    )
    # Spliced cells get missing cytoplasm filled from nuclear footprint -> N_nuc == N_cyto
    assert set(np.unique(spliced_poly.nuclear).tolist()) - {0} == {1, 2, 3}
    assert set(np.unique(spliced_poly.cytoplasm).tolist()) - {0} == {1, 2, 3}


@pytest.mark.slow_regression
def test_round5_end_to_end_final_curated_mask_in_review_service(qapp):
    """Streamlined UI + ReviewService ROI/hotspot/consensus curation updates Final Curated Mask."""
    ctrl = ViewerController()
    try:
        h, w = 80, 80
        img = np.zeros((2, h, w), dtype=np.float32)
        img[0, 10:22, 10:20] = 800.0
        img[0, 10:22, 26:36] = 800.0
        img[0, 50:62, 50:62] = 800.0
        ctrl.state.raw_image = img
        ctrl.state.markers = ["DAPI", "Mem"]
        ctrl.state.current_sample_name = "Sample1"

        nuc_a = np.zeros((h, w), dtype=np.uint32)
        cyto_a = np.zeros((h, w), dtype=np.uint32)
        nuc_a[10:22, 10:36] = 1
        cyto_a[8:24, 8:38] = 1
        nuc_a[50:62, 50:62] = 2
        cyto_a[48:64, 48:64] = 2
        # Add a second disputed cell (Model-Exclusive in ModelB) so multi-row selection has >=2 rows
        nuc_b = np.zeros((h, w), dtype=np.uint32)
        cyto_b = np.zeros((h, w), dtype=np.uint32)
        nuc_b[10:22, 10:22] = 1
        nuc_b[10:22, 23:36] = 2
        cyto_b[8:24, 8:22] = 1
        cyto_b[8:24, 23:38] = 2
        nuc_b[50:62, 50:62] = 3
        cyto_b[48:64, 48:64] = 3
        nuc_b[50:62, 10:22] = 4
        cyto_b[48:64, 8:24] = 4

        nuc_c = nuc_b.copy()
        cyto_c = cyto_b.copy()

        ctrl.state.segmentation_results = {
            "ModelA": {"nuclear": nuc_a, "cytoplasm": cyto_a},
            "ModelB": {"nuclear": nuc_b, "cytoplasm": cyto_b},
            "ModelC": {"nuclear": nuc_c, "cytoplasm": cyto_c},
        }
        ctrl.disagreement_panel.update_available_methods(
            ["ModelA", "ModelB", "ModelC"], active_method="ModelA"
        )
        ctrl.state.disagreement_report = compute_model_disagreement(
            ctrl.state.segmentation_results,
            compare_mode="Nuclear Masks",
            reference_method="ModelA",
            iou_threshold=0.75,
        )
        ctrl.review_svc.render_disagreement_overlays(ctrl.state.disagreement_report)

        studio = SegmentationStudioDialog(
            ctx=ctrl._ctx,
            disagreement_panel=ctrl.disagreement_panel,
            feature_panel=ctrl.feature_panel,
        )
        try:
            # Verify confusing controls are removed & ExtendedSelection enabled
            assert not hasattr(ctrl.disagreement_panel, "btn_flicker")
            assert not hasattr(studio, "btn_flicker")
            assert not hasattr(studio, "combo_flicker_a")
            assert not hasattr(studio, "combo_flicker_b")
            assert studio.table_issues.selectionMode() == QAbstractItemView.ExtendedSelection
            assert FINAL_CURATED_MASK_NAME not in [
                studio.combo_ref_method.itemText(i)
                for i in range(studio.combo_ref_method.count())
            ]

            # 1. Auto-adjudicate via consensus
            curated = ctrl.review_svc.auto_adjudicate_final_mask()
            assert curated is not None
            assert curated.curated_regions_count >= 1
            assert FINAL_CURATED_MASK_NAME in ctrl.state.segmentation_results
            assert ctrl.state.active_segmentation_method == FINAL_CURATED_MASK_NAME
            assert f"{FINAL_CURATED_MASK_NAME} Nuclear Mask" in ctrl.viewer.layers
            assert f"{FINAL_CURATED_MASK_NAME} Cyto Mask" in ctrl.viewer.layers
            assert (
                ctrl.viewer.layers[f"{FINAL_CURATED_MASK_NAME} Nuclear Mask"].opacity
                == pytest.approx(0.8)
            )
            assert (
                ctrl.viewer.layers[f"{FINAL_CURATED_MASK_NAME} Cyto Mask"].opacity
                == pytest.approx(0.5)
            )
            assert ctrl.feature_panel.get_selected_mask_source() == FINAL_CURATED_MASK_NAME

            # 2. Multi-row hotspot acceptance in Studio (ExtendedSelection)
            ctrl.review_svc.use_pipeline_as_final_mask("ModelA")
            studio.refresh_data()
            assert studio.table_issues.rowCount() >= 2
            sel_model = studio.table_issues.selectionModel()
            sel_model.clearSelection()
            for r_idx in range(min(2, studio.table_issues.rowCount())):
                sel_model.select(
                    studio.table_issues.model().index(r_idx, 0),
                    QItemSelectionModel.Select | QItemSelectionModel.Rows,
                )
            studio.combo_override_method.setCurrentText("ModelB")
            studio.btn_accept_selected_rows.click()
            assert set(
                np.unique(
                    ctrl.state.segmentation_results[FINAL_CURATED_MASK_NAME]["nuclear"]
                ).tolist()
            ) - {0} == {1, 2, 3, 4}

            # 3. Category-filtered batch acceptance in Studio
            ctrl.review_svc.use_pipeline_as_final_mask("ModelA")
            first_cat = ctrl.state.disagreement_report.items[0].category
            studio.combo_category_filter.setCurrentText(first_cat)
            studio.combo_override_method.setCurrentText("ModelB")
            studio.btn_accept_filtered.click()
            assert len(
                set(
                    np.unique(
                        ctrl.state.segmentation_results[FINAL_CURATED_MASK_NAME]["nuclear"]
                    ).tolist()
                )
                - {0}
            ) >= 3

            # 4. Reset to ModelA, draw 'Curation Selection ROI', and splice ModelB via ROI
            ctrl.review_svc.use_pipeline_as_final_mask("ModelA")
            assert set(
                np.unique(ctrl.state.segmentation_results[FINAL_CURATED_MASK_NAME]["nuclear"]).tolist()
            ) - {0} == {1, 2}

            roi_lyr = ctrl.review_svc.draw_curation_roi()
            assert roi_lyr is not None
            assert "Curation Selection ROI" in ctrl.viewer.layers
            assert roi_lyr.mode == "select"
            roi_lyr.data = [np.array([[5, 5], [5, 40], [26, 40], [26, 5]], dtype=float)]
            roi_curated = ctrl.review_svc.apply_roi_curation("ModelB")
            assert roi_curated is not None
            assert set(np.unique(roi_curated.nuclear).tolist()) - {0} == {1, 2, 3}
            assert set(np.unique(roi_curated.cytoplasm).tolist()) - {0} == {1, 2, 3}

            # 5. Verify feature extraction runs cleanly on Final Curated Mask
            nuc_final, cyto_final = ctrl.state.get_active_masks()
            df = extract_cell_features(
                mask=nuc_final,
                raw_image=img,
                markers=["DAPI", "Mem"],
                cytoplasm_mask=cyto_final,
            )
            assert len(df) == 3
            assert sorted(df["ObjectNumber"].astype(int).tolist()) == [1, 2, 3]
        finally:
            studio.close()
            qapp.processEvents()
    finally:
        _close_controller(ctrl, qapp)


def _build_three_model_curation_fixture(ctrl: ViewerController) -> None:
    """Populate *ctrl* with a 3-model synthetic dataset containing 1 agreed + 3 disputed hotspots.

    - Agreed cell (shared identically by ModelA, ModelB, ModelC) at y=90:104, x=90:104
    - Hotspot #1 (Split, y=10:24, x=10:36):
        ModelA = 1 merged cell; ModelB = 2 split cells; ModelC = 2 split cells
    - Hotspot #2 (Boundary Shift / Split, y=45:60, x=10:26):
        ModelA = 1 small cell; ModelB = 1 shifted cell; ModelC = 1 shifted cell matching ModelB
    - Hotspot #3 (False-positive Artifact exclusive to ModelA, y=10:24, x=80:94):
        ModelA = 1 artifact cell; ModelB = 0 cells; ModelC = 0 cells
    """
    h, w = 120, 120
    img = np.zeros((2, h, w), dtype=np.float32)
    img[0, 12:22, 12:20] = 900.0
    img[0, 12:22, 26:34] = 900.0
    img[0, 46:58, 12:24] = 850.0
    img[0, 92:102, 92:102] = 950.0
    img[1] = 200.0

    nuc_a = np.zeros((h, w), dtype=np.uint32)
    cyto_a = np.zeros((h, w), dtype=np.uint32)
    # 1: Merged top-left
    nuc_a[10:24, 10:36] = 1
    cyto_a[8:26, 8:38] = 1
    # 2: Mid-left cell
    nuc_a[46:58, 10:20] = 2
    cyto_a[44:60, 8:22] = 2
    # 3: False-positive artifact top-right
    nuc_a[10:24, 80:94] = 3
    cyto_a[8:26, 78:96] = 3
    # 4: Agreed cell bottom-right
    nuc_a[90:104, 90:104] = 4
    cyto_a[88:106, 88:106] = 4

    nuc_b = np.zeros((h, w), dtype=np.uint32)
    cyto_b = np.zeros((h, w), dtype=np.uint32)
    # Split top-left into 2 cells
    nuc_b[10:24, 10:22] = 1
    cyto_b[8:26, 8:22] = 1
    nuc_b[10:24, 24:36] = 2
    cyto_b[8:26, 23:38] = 2
    # Shifted mid-left cell (low IoU with ModelA's cell 2)
    nuc_b[46:58, 16:28] = 3
    cyto_b[44:60, 15:30] = 3
    # Agreed cell bottom-right
    nuc_b[90:104, 90:104] = 4
    cyto_b[88:106, 88:106] = 4

    nuc_c = nuc_b.copy()
    cyto_c = cyto_b.copy()

    ctrl.state.raw_image = img
    ctrl.state.markers = ["DAPI", "Mem"]
    ctrl.state.current_sample_name = "SampleR6"
    ctrl.state.segmentation_results = {
        "ModelA": {"nuclear": nuc_a, "cytoplasm": cyto_a},
        "ModelB": {"nuclear": nuc_b, "cytoplasm": cyto_b},
        "ModelC": {"nuclear": nuc_c, "cytoplasm": cyto_c},
    }
    ctrl.disagreement_panel.update_available_methods(
        ["ModelA", "ModelB", "ModelC"], active_method="ModelA"
    )
    ctrl.disagreement_panel.combo_ref_method.setCurrentText("ModelA")
    report = compute_model_disagreement(
        ctrl.state.segmentation_results,
        compare_mode="Nuclear Masks",
        reference_method="ModelA",
        iou_threshold=0.75,
    )
    ctrl.state.disagreement_report = report
    ctrl.review_svc.render_disagreement_overlays(report)


@pytest.mark.slow_regression
def test_round6_curation_ui_labels_hidden_legacy_and_auto_seed_reference(qapp):
    """Confusing Base/Override labels are gone and agreed cells auto-seed from Reference."""
    ctrl = ViewerController()
    try:
        _build_three_model_curation_fixture(ctrl)
        dp = ctrl.disagreement_panel
        # Set active_segmentation_method != Reference to verify Reference takes precedence
        ctrl.state.set_active_segmentation_method("ModelC")
        dp.combo_ref_method.setCurrentText("ModelB")
        ctrl.state.disagreement_report.reference_method = "ModelB"

        studio = SegmentationStudioDialog(
            ctx=ctrl._ctx,
            disagreement_panel=dp,
            feature_panel=ctrl.feature_panel,
        )
        try:
            dp.show()
            studio.show()
            qapp.processEvents()

            # Legacy confusing labels removed; legacy programmatic attributes kept hidden
            for w in (dp, studio):
                all_label_texts = [lbl.text() for lbl in w.findChildren(QLabel)]
                assert all("Base Pipeline:" not in txt for txt in all_label_texts)
                assert all("Override With:" not in txt for txt in all_label_texts)
                assert any("Batch / ROI Method:" in txt for txt in all_label_texts)
                assert w.combo_active_method.isVisible() is False

            assert dp.btn_use_single_model.isVisible() is False
            assert studio.btn_set_active_mask.isVisible() is False

            # Auto-seed from Reference ('ModelB'), NOT active_segmentation_method ('ModelC')
            seeded = ctrl.review_svc._get_or_init_curated_state()
            assert seeded is not None
            assert seeded.base_method == "ModelB"
        finally:
            studio.close()
            qapp.processEvents()
    finally:
        _close_controller(ctrl, qapp)


@pytest.mark.slow_regression
def test_round6_dynamic_keep_buttons_sync_with_method_color_key(qapp):
    """Dynamic [Keep <Method> (N)] buttons & Batch combo sync live with Method Color Key."""
    ctrl = ViewerController()
    try:
        _build_three_model_curation_fixture(ctrl)
        dp = ctrl.disagreement_panel
        studio = SegmentationStudioDialog(
            ctx=ctrl._ctx,
            disagreement_panel=dp,
            feature_panel=ctrl.feature_panel,
        )
        try:
            ctrl.review_svc.jump_to_issue(0)
            studio.show()
            qapp.processEvents()

            expected = ["ModelA", "ModelB", "ModelC"]
            assert list(studio.hotspot_keep_buttons.keys()) == expected
            assert list(dp.hotspot_keep_buttons.keys()) == expected
            assert studio.hotspot_keep_buttons["ModelA"].text().startswith("[1] Keep ModelA (")
            assert studio.hotspot_keep_buttons["ModelB"].text().startswith("[2] Keep ModelB (")
            assert studio.hotspot_keep_buttons["ModelC"].text().startswith("[3] Keep ModelC (")
            assert studio.btn_keep_no_cell.text() == "[0] No Cell / Artifact"
            assert dp.btn_keep_no_cell.text() == "[0] No Cell / Artifact"

            # Uncheck ModelB in Method Color Key -> button & batch option disappear live
            dp._method_row_widgets["ModelB"]["checkbox"].setChecked(False)
            qapp.processEvents()

            assert list(studio.hotspot_keep_buttons.keys()) == ["ModelA", "ModelC"]
            assert list(dp.hotspot_keep_buttons.keys()) == ["ModelA", "ModelC"]
            assert studio.hotspot_keep_buttons["ModelC"].text().startswith("[2] Keep ModelC (")
            studio_override_items = [
                studio.combo_override_method.itemText(i)
                for i in range(studio.combo_override_method.count())
            ]
            assert "ModelB" not in studio_override_items
            assert NO_CELL_CHOICE in studio_override_items

            # Re-check ModelB -> button & batch option restore live
            dp._method_row_widgets["ModelB"]["checkbox"].setChecked(True)
            qapp.processEvents()

            assert list(studio.hotspot_keep_buttons.keys()) == expected
            assert list(dp.hotspot_keep_buttons.keys()) == expected
            studio_override_items_restored = [
                studio.combo_override_method.itemText(i)
                for i in range(studio.combo_override_method.count())
            ]
            assert "ModelB" in studio_override_items_restored
        finally:
            studio.close()
            qapp.processEvents()
    finally:
        _close_controller(ctrl, qapp)


@pytest.mark.slow_regression
def test_round6_interactive_hotspot_keep_auto_advance_and_revisit(qapp):
    """Keep splices model, updates 'Picked', auto-advances, & replaces cleanly on revisit."""
    ctrl = ViewerController()
    try:
        _build_three_model_curation_fixture(ctrl)
        dp = ctrl.disagreement_panel
        studio = SegmentationStudioDialog(
            ctx=ctrl._ctx,
            disagreement_panel=dp,
            feature_panel=ctrl.feature_panel,
        )
        ctrl.segmentation_panel.popup_dialog = studio
        try:
            studio.show()
            qapp.processEvents()

            assert studio.table_issues.columnCount() == 8
            assert studio.table_issues.horizontalHeaderItem(7).text() == "Picked"
            assert studio.chk_auto_advance.isChecked() is True
            assert len(ctrl._ctx.flagged_cells) == 3

            # Jump to the Split hotspot (ModelA=1 merged cell, ModelB=2 split cells)
            split_idx = next(
                i for i, it in enumerate(ctrl._ctx.flagged_cells) if it.category == "Split"
            )
            ctrl.review_svc.jump_to_issue(split_idx)
            qapp.processEvents()
            assert ctrl._ctx.current_issue_idx == split_idx

            # Click [2] Keep ModelB (...) -> splices ModelB (2 cells), marks Picked='ModelB',
            # and auto-advances current_issue_idx to the next hotspot
            studio.hotspot_keep_buttons["ModelB"].click()
            qapp.processEvents()

            assert FINAL_CURATED_MASK_NAME in ctrl.state.segmentation_results
            assert FINAL_CURATED_MASK_NAME not in studio.hotspot_keep_buttons
            curated = ctrl.state.curated_mask_state
            assert curated is not None
            assert curated.curated_regions_count == 1
            # ModelA had 4 cells (1 merged + 3 others); ModelB split cell 1 into 2 -> 5 cells total
            nuc_ids = set(np.unique(curated.nuclear).tolist()) - {0}
            cyto_ids = set(np.unique(curated.cytoplasm).tolist()) - {0}
            assert nuc_ids == {1, 2, 3, 4, 5}
            assert cyto_ids == nuc_ids
            assert studio.table_issues.item(split_idx, 7).text() == "ModelB"
            expected_next = (split_idx + 1) % len(ctrl._ctx.flagged_cells)
            assert ctrl._ctx.current_issue_idx == expected_next
            assert studio.lbl_curation_progress.text() == "Curated: 1 / 3"

            # Skip -> advances without changing curation counts
            studio.btn_skip_hotspot.click()
            qapp.processEvents()
            assert ctrl._ctx.current_issue_idx == (expected_next + 1) % len(ctrl._ctx.flagged_cells)
            assert ctrl.state.curated_mask_state.curated_regions_count == 1

            # Revisit the Split hotspot, turn off auto-advance, verify [Picked], & switch to ModelA
            ctrl.review_svc.jump_to_issue(split_idx)
            qapp.processEvents()
            assert "[Picked]" in studio.hotspot_keep_buttons["ModelB"].text()
            studio.chk_auto_advance.setChecked(False)
            studio.hotspot_keep_buttons["ModelA"].click()
            qapp.processEvents()

            revisited = ctrl.state.curated_mask_state
            assert revisited.curated_regions_count == 1  # Never inflated on revisit
            nuc_ids_after = set(np.unique(revisited.nuclear).tolist()) - {0}
            cyto_ids_after = set(np.unique(revisited.cytoplasm).tolist()) - {0}
            assert nuc_ids_after == {1, 2, 3, 4}
            assert cyto_ids_after == nuc_ids_after
            assert studio.table_issues.item(split_idx, 7).text() == "ModelA"
            assert ctrl._ctx.current_issue_idx == split_idx  # Stays put when unchecked
            assert "[Picked]" in studio.hotspot_keep_buttons["ModelA"].text()
        finally:
            ctrl.segmentation_panel.popup_dialog = None
            studio.close()
            qapp.processEvents()
    finally:
        _close_controller(ctrl, qapp)


@pytest.mark.slow_regression
def test_round6_no_cell_artifact_removal_and_keyboard_shortcuts(qapp):
    """[0] No Cell / Artifact removes false positives cleanly; keyboard 1..9, 0, Space work."""
    ctrl = ViewerController()
    try:
        _build_three_model_curation_fixture(ctrl)
        dp = ctrl.disagreement_panel
        studio = SegmentationStudioDialog(
            ctx=ctrl._ctx,
            disagreement_panel=dp,
            feature_panel=ctrl.feature_panel,
        )
        ctrl.segmentation_panel.popup_dialog = studio
        try:
            studio.show()
            studio.right_tabs.setCurrentIndex(1)  # Hotspot Patch Inspector tab
            qapp.processEvents()

            # Locate the Model-Exclusive false-positive artifact row (y=10:24, x=80:94)
            art_row = next(
                i
                for i, it in enumerate(ctrl._ctx.flagged_cells)
                if it.category == "Model-Exclusive"
            )
            ctrl.review_svc.jump_to_issue(art_row)
            qapp.processEvents()

            # Press Key_0 -> triggers [0] No Cell / Artifact and removes artifact cell
            studio.chk_auto_advance.setChecked(False)
            QTest.keyClick(studio, Qt.Key_0)
            qapp.processEvents()

            assert FINAL_CURATED_MASK_NAME in ctrl.state.segmentation_results
            assert FINAL_CURATED_MASK_NAME not in studio.hotspot_keep_buttons
            curated = ctrl.state.curated_mask_state
            assert curated is not None
            assert int(np.max(curated.nuclear[10:24, 80:94])) == 0
            assert int(np.max(curated.cytoplasm[8:26, 78:96])) == 0
            # Agreed cell at y=90:104, x=90:104 remains untouched and N_nuc == N_cyto
            assert int(np.max(curated.nuclear[90:104, 90:104])) > 0
            nuc_ids = set(np.unique(curated.nuclear).tolist()) - {0}
            cyto_ids = set(np.unique(curated.cytoplasm).tolist()) - {0}
            assert nuc_ids == {1, 2, 3}
            assert cyto_ids == nuc_ids
            assert studio.table_issues.item(art_row, 7).text() == NO_CELL_CHOICE
            assert "[Picked]" in studio.btn_keep_no_cell.text()

            # Verify Space skips without editing and Key_2 keeps ModelB via dock or dialog
            before_idx = ctrl._ctx.current_issue_idx
            QTest.keyClick(studio, Qt.Key_Space)
            qapp.processEvents()
            assert ctrl._ctx.current_issue_idx == (before_idx + 1) % len(ctrl._ctx.flagged_cells)

            target_idx = ctrl._ctx.current_issue_idx
            QTest.keyClick(studio, Qt.Key_2)
            qapp.processEvents()
            assert studio.table_issues.item(target_idx, 7).text() == "ModelB"

            # Verify dock widget's own Keep button also routes cleanly via hotspotKeepRequested
            dp.chk_auto_advance.setChecked(False)
            dp.hotspot_keep_buttons["ModelC"].click()
            qapp.processEvents()
            cur_idx = ctrl._ctx.current_issue_idx
            assert studio.table_issues.item(cur_idx, 7).text() == "ModelC"
        finally:
            ctrl.segmentation_panel.popup_dialog = None
            studio.close()
            qapp.processEvents()
    finally:
        _close_controller(ctrl, qapp)


@pytest.mark.slow_regression
def test_round6_auto_consensus_preserves_manual_and_batch_roi_reset(qapp):
    """Auto-consensus preserves manual picks; Selected Rows, ROI, & Reset work cleanly."""
    ctrl = ViewerController()
    try:
        _build_three_model_curation_fixture(ctrl)
        dp = ctrl.disagreement_panel
        studio = SegmentationStudioDialog(
            ctx=ctrl._ctx,
            disagreement_panel=dp,
            feature_panel=ctrl.feature_panel,
        )
        ctrl.segmentation_panel.popup_dialog = studio
        try:
            studio.show()
            qapp.processEvents()

            # 1. Headless engine verification: manual pick on Split hotspot preserved on consensus
            report = ctrl.state.disagreement_report
            seg = ctrl.state.segmentation_results
            split_item = next(it for it in report.items if it.category == "Split")
            shift_item = next(it for it in report.items if it.category == "Boundary Shift")

            manual_state = initialize_curated_mask(seg, "ModelA")
            # Manually pick No Cell on Split hotspot (even though consensus would pick ModelB)
            manual_state = splice_method_into_regions(
                manual_state, seg, NO_CELL_CHOICE, items=[split_item]
            )
            cons = auto_adjudicate_consensus_mask(seg, report, existing_curated=manual_state)
            assert cons.region_decisions[split_item.region_id] == NO_CELL_CHOICE
            assert int(np.max(cons.nuclear[10:24, 10:36])) == 0
            # Uncurated Boundary Shift hotspot was resolved by peer consensus (ModelB/ModelC)
            assert cons.region_decisions[shift_item.region_id].startswith("Consensus: ")
            assert int(np.max(cons.nuclear[46:58, 16:28])) > 0

            # 2. UI flow: manual pick on row 0 -> Auto-Resolve Uncurated preserves row 0
            ctrl.review_svc.jump_to_issue(0)
            studio.chk_auto_advance.setChecked(False)
            rid0 = ctrl._ctx.flagged_cells[0].region_id
            studio.btn_keep_no_cell.click()
            qapp.processEvents()
            assert studio.table_issues.item(0, 7).text() == NO_CELL_CHOICE

            studio.btn_auto_consensus.click()
            qapp.processEvents()
            assert ctrl.state.curated_mask_state.region_decisions[rid0] == NO_CELL_CHOICE
            assert studio.table_issues.item(0, 7).text() == NO_CELL_CHOICE
            other_picked = [
                studio.table_issues.item(r, 7).text()
                for r in range(1, studio.table_issues.rowCount())
            ]
            assert any(txt.startswith("Consensus:") for txt in other_picked)

            # 3. Reset to Reference clears decisions back to Reference ('ModelA')
            studio.btn_reset_curation.click()
            qapp.processEvents()
            reset_state = ctrl.state.curated_mask_state
            assert reset_state.base_method == "ModelA"
            assert reset_state.region_decisions == {}
            assert reset_state.curated_regions_count == 0
            assert studio.lbl_curation_progress.text() == "Curated: 0 / 3"
            for r in range(studio.table_issues.rowCount()):
                assert studio.table_issues.item(r, 7).text() == "Ref"

            # 4. Keep in Selected Rows (multi-row selection)
            sel = studio.table_issues.selectionModel()
            sel.clearSelection()
            for r in range(2):
                sel.select(
                    studio.table_issues.model().index(r, 0),
                    QItemSelectionModel.Select | QItemSelectionModel.Rows,
                )
            studio.combo_override_method.setCurrentText("ModelB")
            studio.btn_accept_selected_rows.click()
            qapp.processEvents()
            assert studio.table_issues.item(0, 7).text() == "ModelB"
            assert studio.table_issues.item(1, 7).text() == "ModelB"

            # 5. Draw ROI + Keep in ROI with No Cell clears cells inside drawn ROI
            studio.btn_draw_curation_roi.click()
            roi_lyr = ctrl.viewer.layers["Curation Selection ROI"]
            assert roi_lyr is not None
            # Polygon covering the agreed cell at y=90:104, x=90:104
            roi_lyr.data = [np.array([[85, 85], [85, 110], [110, 110], [110, 85]], dtype=float)]
            studio.combo_override_method.setCurrentText(NO_CELL_CHOICE)
            studio.btn_apply_curation_roi.click()
            qapp.processEvents()
            cur_after_roi = ctrl.state.curated_mask_state
            assert int(np.max(cur_after_roi.nuclear[90:104, 90:104])) == 0
            assert set(np.unique(cur_after_roi.nuclear).tolist()) == set(
                np.unique(cur_after_roi.cytoplasm).tolist()
            )
        finally:
            ctrl.segmentation_panel.popup_dialog = None
            studio.close()
            qapp.processEvents()
    finally:
        _close_controller(ctrl, qapp)


def _populate_three_model_fixture(
    ctrl: ViewerController,
    *,
    markers: List[str] | None = None,
    visible_markers: set[str] | None = None,
) -> None:
    """Populate *ctrl* with channel layers, 3-model masks, and a DisagreementReport."""
    h, w = 120, 120
    markers = markers or ["DAPI", "PanCK", "Ki67"]
    visible_markers = visible_markers if visible_markers is not None else {"DAPI", "PanCK"}
    default_colors = {
        "DAPI": "#4488FF",
        "PanCK": "#FFCC00",
        "Ki67": "#FF3366",
    }

    img = np.zeros((len(markers), h, w), dtype=np.float32)
    img[0, 12:22, 12:20] = 900.0
    img[0, 12:22, 26:34] = 900.0
    img[0, 46:58, 12:24] = 850.0
    img[0, 92:102, 92:102] = 950.0
    if len(markers) > 1:
        img[1, 10:25, 10:36] = 750.0
        img[1, 44:60, 10:30] = 700.0
    if len(markers) > 2:
        img[2, 12:22, 12:34] = 650.0

    nuc_a = np.zeros((h, w), dtype=np.uint32)
    cyto_a = np.zeros((h, w), dtype=np.uint32)
    nuc_a[10:24, 10:36] = 1
    cyto_a[8:26, 8:38] = 1
    nuc_a[46:58, 10:20] = 2
    cyto_a[44:60, 8:22] = 2
    nuc_a[10:24, 80:94] = 3
    cyto_a[8:26, 78:96] = 3
    nuc_a[90:104, 90:104] = 4
    cyto_a[88:106, 88:106] = 4

    nuc_b = np.zeros((h, w), dtype=np.uint32)
    cyto_b = np.zeros((h, w), dtype=np.uint32)
    nuc_b[10:24, 10:22] = 1
    cyto_b[8:26, 8:22] = 1
    nuc_b[10:24, 24:36] = 2
    cyto_b[8:26, 23:38] = 2
    nuc_b[46:58, 16:28] = 3
    cyto_b[44:60, 15:30] = 3
    nuc_b[90:104, 90:104] = 4
    cyto_b[88:106, 88:106] = 4

    nuc_c = nuc_b.copy()
    cyto_c = cyto_b.copy()

    ctrl.state.raw_image = img
    ctrl.state.markers = list(markers)
    ctrl.state.current_sample_name = "SampleR8"

    for idx, m_name in enumerate(markers):
        hex_c = default_colors.get(m_name, "#00E5FF")
        ctrl.state.channel_colors[m_name] = hex_c
        ctrl.state.channel_colors[m_name.lower()] = hex_c
        ctrl.state.channel_colors[m_name.upper()] = hex_c
        lyr = ctrl.viewer.add_image(
            img[idx],
            name=m_name,
            colormap="gray",
            visible=(m_name in visible_markers),
            metadata={"marker": m_name, "layer_type": "channel"},
        )
        ctrl.legend_widget.add_channel_row(lyr, m_name, hex_c)

    ctrl.state.segmentation_results = {
        "ModelA": {"nuclear": nuc_a, "cytoplasm": cyto_a},
        "ModelB": {"nuclear": nuc_b, "cytoplasm": cyto_b},
        "ModelC": {"nuclear": nuc_c, "cytoplasm": cyto_c},
    }
    ctrl.disagreement_panel.update_available_methods(
        ["ModelA", "ModelB", "ModelC"], active_method="ModelA"
    )
    ctrl.disagreement_panel.combo_ref_method.setCurrentText("ModelA")
    report = compute_model_disagreement(
        ctrl.state.segmentation_results,
        compare_mode="Nuclear Masks",
        reference_method="ModelA",
        iou_threshold=0.75,
    )
    ctrl.state.disagreement_report = report
    ctrl.review_svc.render_disagreement_overlays(report)


def _send_shortcut_and_key(
    target: QWidget, key: int, text: str = ""
) -> tuple[QKeyEvent, QKeyEvent]:
    sc_ev = QKeyEvent(QEvent.ShortcutOverride, key, Qt.NoModifier, text)
    QApplication.sendEvent(target, sc_ev)
    kp_ev = QKeyEvent(QEvent.KeyPress, key, Qt.NoModifier, text)
    QApplication.sendEvent(target, kp_ev)
    kr_ev = QKeyEvent(QEvent.KeyRelease, key, Qt.NoModifier, text)
    QApplication.sendEvent(target, kr_ev)
    return sc_ev, kp_ev


def _pill_marker_colors(pill_widgets: List[QWidget]) -> List[tuple[str, str]]:
    out: List[tuple[str, str]] = []
    for pill in pill_widgets:
        lbl = pill.findChild(QLabel)
        swatch = pill.findChild(QFrame)
        name = lbl.text() if lbl is not None else ""
        style = swatch.styleSheet() if swatch is not None else ""
        match = re.search(r"background-color:\s*(#[0-9a-fA-F]{6})", style)
        out.append((name, match.group(1).lower() if match else ""))
    return out


@pytest.mark.slow_regression
def test_round8_hands_free_hotspot_keyboard_shortcuts_studio_and_dock(qapp):
    """Verify [1..9], [0], [Space] work across Studio & Dock while editable inputs stay safe."""
    ctrl = ViewerController()
    try:
        _populate_three_model_fixture(ctrl)
        dp = ctrl.disagreement_panel
        studio = SegmentationStudioDialog(
            ctx=ctrl._ctx,
            disagreement_panel=dp,
            feature_panel=ctrl.feature_panel,
        )
        ctrl.segmentation_panel.popup_dialog = studio
        try:
            studio.show()
            studio.raise_()
            studio.activateWindow()
            studio.right_tabs.setCurrentIndex(1)
            ctrl.review_svc.jump_to_issue(0)
            qapp.processEvents()

            assert len(ctrl._ctx.flagged_cells) == 3
            assert studio.chk_auto_advance.isChecked() is True

            # 1. Focus on table_issues -> Key_2 keeps ModelB and auto-advances
            studio.table_issues.setFocus()
            qapp.processEvents()
            idx0 = ctrl._ctx.current_issue_idx
            sc2, _ = _send_shortcut_and_key(studio.table_issues, Qt.Key_2, "2")
            qapp.processEvents()
            assert sc2.isAccepted() is True
            assert studio.table_issues.item(idx0, 7).text() == "ModelB"
            assert ctrl._ctx.current_issue_idx == (idx0 + 1) % 3

            # 2. Focus on canvas_hotspot -> Key_Space skips without editing
            studio.canvas_hotspot.setFocus()
            qapp.processEvents()
            idx1 = ctrl._ctx.current_issue_idx
            rid1 = ctrl._ctx.flagged_cells[idx1].region_id
            sc_sp, _ = _send_shortcut_and_key(studio.canvas_hotspot, Qt.Key_Space, " ")
            qapp.processEvents()
            assert sc_sp.isAccepted() is True
            assert rid1 not in ctrl.state.curated_mask_state.region_decisions
            assert ctrl._ctx.current_issue_idx == (idx1 + 1) % 3

            # 3. Focus on combo_hotspot_view -> ShortcutOverride blocks QComboBox Space steal
            studio.combo_hotspot_view.setFocus()
            qapp.processEvents()
            idx2 = ctrl._ctx.current_issue_idx
            sc_cb, _ = _send_shortcut_and_key(studio.combo_hotspot_view, Qt.Key_Space, " ")
            qapp.processEvents()
            assert sc_cb.isAccepted() is True
            assert studio.combo_hotspot_view.currentText() == "Composite Overlay"
            assert ctrl._ctx.current_issue_idx == (idx2 + 1) % 3

            # Jump to Model-Exclusive artifact and press Key_0 with focus on combo_hotspot_view
            art_idx = next(
                i
                for i, it in enumerate(ctrl._ctx.flagged_cells)
                if it.category == "Model-Exclusive"
            )
            ctrl.review_svc.jump_to_issue(art_idx)
            studio.chk_auto_advance.setChecked(False)
            studio.combo_hotspot_view.setFocus()
            qapp.processEvents()
            _send_shortcut_and_key(studio.combo_hotspot_view, Qt.Key_0, "0")
            qapp.processEvents()
            assert studio.table_issues.item(art_idx, 7).text() == NO_CELL_CHOICE

            # Key_9 out of range returns False safely without modifying curation
            assert studio.trigger_hotspot_key(Qt.Key_9, "9") is False

            # 4. Focus protection on spin_threshold & QLineEdit inside Studio
            QApplication.setActiveWindow(studio)
            studio.spin_threshold.setFocus()
            qapp.processEvents()
            assert QApplication.focusWidget() is not None
            before_decisions = dict(ctrl.state.curated_mask_state.region_decisions)
            before_idx = ctrl._ctx.current_issue_idx
            QTest.keyClick(QApplication.focusWidget(), Qt.Key_1)
            qapp.processEvents()
            assert ctrl.state.curated_mask_state.region_decisions == before_decisions
            assert ctrl._ctx.current_issue_idx == before_idx
            studio.spin_threshold.editingFinished.emit()
            qapp.processEvents()
            assert not studio.spin_threshold.hasFocus()

            line_edit_studio = QLineEdit(studio)
            line_edit_studio.show()
            line_edit_studio.setFocus()
            qapp.processEvents()
            assert QApplication.focusWidget() is line_edit_studio
            before_decisions = dict(ctrl.state.curated_mask_state.region_decisions)
            QTest.keyClick(line_edit_studio, Qt.Key_1)
            QTest.keyClick(line_edit_studio, Qt.Key_Space)
            qapp.processEvents()
            assert line_edit_studio.text() == "1 "
            assert ctrl.state.curated_mask_state.region_decisions == before_decisions
            line_edit_studio.clearFocus()
            qapp.processEvents()
            line_edit_studio.deleteLater()

            # 5. Docked DisagreementPanelWidget: ShortcutOverride + KeyPress blocking Napari steal
            studio.hide()
            dp.show()
            dp.raise_()
            dp.activateWindow()
            QApplication.setActiveWindow(dp.window())
            dp.chk_auto_advance.setChecked(True)
            ctrl.review_svc.jump_to_issue(0)
            qapp.processEvents()

            dp.canvas_mini_hotspot.setFocus()
            qapp.processEvents()
            dp_idx0 = ctrl._ctx.current_issue_idx
            dp_sc, _ = _send_shortcut_and_key(dp.canvas_mini_hotspot, Qt.Key_1, "1")
            qapp.processEvents()
            assert dp_sc.isAccepted() is True
            assert ctrl.state.curated_mask_state.region_decisions[
                ctrl._ctx.flagged_cells[dp_idx0].region_id
            ] == "ModelA"
            assert ctrl._ctx.current_issue_idx == (dp_idx0 + 1) % 3

            # Space skips via QApplication eventFilter even when dispatched to dock window
            dp_idx1 = ctrl._ctx.current_issue_idx
            dp.setFocus()
            qapp.processEvents()
            assert QApplication.focusWidget() is not None and dp.isAncestorOf(
                QApplication.focusWidget()
            )
            sc_win, _ = _send_shortcut_and_key(dp.window(), Qt.Key_Space, " ")
            qapp.processEvents()
            assert sc_win.isAccepted() is True
            assert ctrl._ctx.current_issue_idx == (dp_idx1 + 1) % 3

            # Key_0 on dp sets No Cell / Artifact
            dp.chk_auto_advance.setChecked(False)
            cur_dp_idx = ctrl._ctx.current_issue_idx
            dp.canvas_mini_hotspot.setFocus()
            qapp.processEvents()
            _send_shortcut_and_key(dp.canvas_mini_hotspot, Qt.Key_0, "0")
            qapp.processEvents()
            assert ctrl.state.curated_mask_state.region_decisions[
                ctrl._ctx.flagged_cells[cur_dp_idx].region_id
            ] == NO_CELL_CHOICE

            # Editable QLineEdit / spin_threshold protection in dock widget
            dp_edit = QLineEdit(dp)
            dp_edit.show()
            dp_edit.setFocus()
            qapp.processEvents()
            assert QApplication.focusWidget() is dp_edit
            before_decisions = dict(ctrl.state.curated_mask_state.region_decisions)
            QTest.keyClick(dp_edit, Qt.Key_2)
            QTest.keyClick(dp_edit, Qt.Key_Space)
            qapp.processEvents()
            assert dp_edit.text() == "2 "
            assert ctrl.state.curated_mask_state.region_decisions == before_decisions
            dp_edit.deleteLater()

            dp.spin_threshold.setFocus()
            qapp.processEvents()
            assert QApplication.focusWidget() is not None
            before_decisions = dict(ctrl.state.curated_mask_state.region_decisions)
            QTest.keyClick(QApplication.focusWidget(), Qt.Key_3)
            qapp.processEvents()
            assert ctrl.state.curated_mask_state.region_decisions == before_decisions
            dp.spin_threshold.editingFinished.emit()
            qapp.processEvents()
            assert not dp.spin_threshold.hasFocus()
        finally:
            ctrl.segmentation_panel.popup_dialog = None
            studio.close()
            qapp.processEvents()
    finally:
        _close_controller(ctrl, qapp)


# Item 2B: Active Marker Row + Side-by-Side Legend + Live Legend Sync


@pytest.mark.slow_regression
def test_round8_active_marker_row_side_by_side_and_live_legend_sync(qapp):
    """Verify color-coded Active Marker row in Composite/Side-by-Side & live Legend sync."""
    ctrl = ViewerController()
    try:
        _populate_three_model_fixture(
            ctrl,
            markers=["DAPI", "PanCK", "Ki67"],
            visible_markers={"DAPI", "PanCK"},
        )
        dp = ctrl.disagreement_panel
        studio = SegmentationStudioDialog(
            ctx=ctrl._ctx,
            disagreement_panel=dp,
            feature_panel=ctrl.feature_panel,
        )
        ctrl.segmentation_panel.popup_dialog = studio
        try:
            dp.show()
            studio.show()
            studio.right_tabs.setCurrentIndex(1)
            ctrl.review_svc.jump_to_issue(0)
            qapp.processEvents()

            # resolve_patch_channels_from_ctx prioritizes state.channel_colors first
            _names, active_idxs, ch_colors, _limits = resolve_patch_channels_from_ctx(ctrl._ctx)
            assert active_idxs == [0, 1]
            assert ch_colors[0].lower() == "#4488ff"
            assert ch_colors[1].lower() == "#ffcc00"

            # Composite Overlay mode: header bar has title + active marker pills + mini row
            assert studio.lbl_hotspot_title.text().startswith("Hotspot #")
            assert studio.hotspot_header_bar.isAncestorOf(studio.lbl_hotspot_title)
            assert studio.hotspot_header_bar.isAncestorOf(studio.hotspot_marker_row)
            assert _pill_marker_colors(studio._hotspot_marker_pill_widgets) == [
                ("DAPI", "#4488ff"),
                ("PanCK", "#ffcc00"),
            ]
            assert _pill_marker_colors(dp._mini_marker_pill_widgets) == [
                ("DAPI", "#4488ff"),
                ("PanCK", "#ffcc00"),
            ]

            # Side-by-Side Per Method keeps header bar + marker pills without duplicate figure suptitle/legend
            studio.combo_hotspot_view.setCurrentText("Side-by-Side Per Method")
            qapp.processEvents()
            assert len(studio.fig_hotspot.axes) == 3
            assert studio.fig_hotspot._suptitle is None
            assert len(studio.fig_hotspot.legends) == 0
            assert studio.lbl_hotspot_title.text().startswith("Hotspot #")
            assert studio.hotspot_header_bar.isAncestorOf(studio.lbl_hotspot_title)
            assert studio.hotspot_header_bar.isAncestorOf(studio.hotspot_marker_row)
            sbs_titles = [ax.get_title() for ax in studio.fig_hotspot.axes]
            assert [t.split(" (")[0] for t in sbs_titles] == ["ModelA", "ModelB", "ModelC"]
            method_colors = dp.get_method_colors()
            for ax, m_name in zip(studio.fig_hotspot.axes, ["ModelA", "ModelB", "ModelC"]):
                assert QColor(ax.title.get_color()).name().lower() == QColor(
                    method_colors[m_name]
                ).name().lower()
            assert _pill_marker_colors(studio._hotspot_marker_pill_widgets) == [
                ("DAPI", "#4488ff"),
                ("PanCK", "#ffcc00"),
            ]

            # Legend channelColorChanged immediately updates both dock and Studio inspectors
            ctrl.legend_widget._apply_channel_color("PanCK", "#00FF88")
            qapp.processEvents()
            assert studio.fig_hotspot._suptitle is None
            assert len(studio.fig_hotspot.legends) == 0
            assert _pill_marker_colors(studio._hotspot_marker_pill_widgets) == [
                ("DAPI", "#4488ff"),
                ("PanCK", "#00ff88"),
            ]
            assert _pill_marker_colors(dp._mini_marker_pill_widgets) == [
                ("DAPI", "#4488ff"),
                ("PanCK", "#00ff88"),
            ]

            # Legend / layer visibility toggle syncs live after 40 ms debounce timer
            ki67_row = next(r for r in ctrl.legend_widget.channel_rows if r.name == "Ki67")
            ki67_row.checkbox.setChecked(True)
            _pump_until(
                qapp,
                lambda: [n for n, _ in _pill_marker_colors(studio._hotspot_marker_pill_widgets)]
                == ["DAPI", "PanCK", "Ki67"],
            )
            assert _pill_marker_colors(dp._mini_marker_pill_widgets) == [
                ("DAPI", "#4488ff"),
                ("PanCK", "#00ff88"),
                ("Ki67", "#ff3366"),
            ]
            assert studio.fig_hotspot._suptitle is None
            assert len(studio.fig_hotspot.legends) == 0

            panck_row = next(r for r in ctrl.legend_widget.channel_rows if r.name == "PanCK")
            panck_row.checkbox.setChecked(False)
            _pump_until(
                qapp,
                lambda: [n for n, _ in _pill_marker_colors(studio._hotspot_marker_pill_widgets)]
                == ["DAPI", "Ki67"],
            )
            assert _pill_marker_colors(dp._mini_marker_pill_widgets) == [
                ("DAPI", "#4488ff"),
                ("Ki67", "#ff3366"),
            ]
        finally:
            ctrl.segmentation_panel.popup_dialog = None
            studio.close()
            qapp.processEvents()
    finally:
        _close_controller(ctrl, qapp)


# Item 2C: Manual 0.00-1.00 spin_threshold, Two-Way Sync & 180 ms Debounce


@pytest.mark.slow_regression
def test_round8_threshold_spinbox_two_way_sync_debounce_and_clamping(qapp):
    """Verify spin_threshold two-way sync, 180ms slider drag debounce, and clamping."""
    ctrl = ViewerController()
    try:
        _populate_three_model_fixture(ctrl)
        dp = ctrl.disagreement_panel
        studio = SegmentationStudioDialog(
            ctx=ctrl._ctx,
            disagreement_panel=dp,
            feature_panel=ctrl.feature_panel,
        )
        ctrl.segmentation_panel.popup_dialog = studio
        try:
            dp.show()
            studio.show()
            qapp.processEvents()

            for w in (dp, studio):
                assert isinstance(w.spin_threshold, QDoubleSpinBox)
                assert w.spin_threshold.minimum() == pytest.approx(0.0)
                assert w.spin_threshold.maximum() == pytest.approx(1.0)
                assert w.spin_threshold.decimals() == 2
                assert w.spin_threshold.singleStep() == pytest.approx(0.05)
                assert w.spin_threshold.focusPolicy() == Qt.ClickFocus
                assert w.spin_threshold.keyboardTracking() is False
            assert dp.lbl_threshold_value.isVisible() is False
            assert studio.lbl_threshold_val.isVisible() is False

            # Two-way sync: dock spinbox -> studio + review_svc
            dp.spin_threshold.setValue(0.82)
            qapp.processEvents()
            assert dp.slider_threshold.value() == 82
            assert studio.spin_threshold.value() == pytest.approx(0.82)
            assert studio.slider_threshold.value() == 82
            assert ctrl.state.disagreement_report.iou_threshold == pytest.approx(0.82)

            # Two-way sync: studio spinbox -> dock + review_svc
            studio.spin_threshold.setValue(0.45)
            qapp.processEvents()
            assert studio.slider_threshold.value() == 45
            assert dp.spin_threshold.value() == pytest.approx(0.45)
            assert dp.slider_threshold.value() == 45
            assert ctrl.state.disagreement_report.iou_threshold == pytest.approx(0.45)

            # set_threshold(emit=False) updates widgets without triggering recompute
            dp_emits: List[float] = []
            dp.thresholdChanged.connect(lambda v: dp_emits.append(v))
            dp.set_threshold(0.55, emit=False)
            assert dp_emits == []
            assert dp.get_threshold() == pytest.approx(0.55)
            assert dp.slider_threshold.value() == 55
            assert dp.lbl_threshold_value.text() == "0.55"

            # Debounced drag on dock slider: no burst emissions during drag, single flush on release
            dp_emits.clear()
            dp.slider_threshold.setSliderDown(True)
            for pos in (30, 40, 52, 72):
                dp.slider_threshold.setValue(pos)
                qapp.processEvents()
            assert dp_emits == []
            assert dp.spin_threshold.value() == pytest.approx(0.72)
            dp.slider_threshold.setSliderDown(False)
            dp.slider_threshold.sliderReleased.emit()
            qapp.processEvents()
            assert dp_emits == [pytest.approx(0.72)]
            assert studio.spin_threshold.value() == pytest.approx(0.72)

            # Debounced drag on dock slider also flushes after 180 ms timer without release
            dp_emits.clear()
            dp.slider_threshold.setSliderDown(True)
            dp.slider_threshold.setValue(61)
            qapp.processEvents()
            assert dp_emits == []
            _pump_until(qapp, lambda: len(dp_emits) == 1, timeout_s=2.0)
            assert dp_emits == [pytest.approx(0.61)]
            dp.slider_threshold.setSliderDown(False)

            # Debounced drag on studio slider -> zero burst emissions during drag, 1 on release
            dp_emits.clear()
            studio.slider_threshold.setSliderDown(True)
            for pos in (25, 48, 86):
                studio.slider_threshold.setValue(pos)
                qapp.processEvents()
            assert dp_emits == []
            assert studio.spin_threshold.value() == pytest.approx(0.86)
            studio.slider_threshold.setSliderDown(False)
            studio.slider_threshold.sliderReleased.emit()
            qapp.processEvents()
            assert dp_emits == [pytest.approx(0.86)]
            assert dp.get_threshold() == pytest.approx(0.86)
            assert ctrl.state.disagreement_report.iou_threshold == pytest.approx(0.86)

            # ReviewService clamping and re-entrancy guard
            ctrl.review_svc.update_disagreement_overlay(1.45)
            assert dp.get_threshold() == pytest.approx(1.00)
            ctrl.review_svc._updating_threshold = True
            try:
                assert ctrl.review_svc.update_disagreement_overlay(0.20) is None
            finally:
                ctrl.review_svc._updating_threshold = False
        finally:
            ctrl.segmentation_panel.popup_dialog = None
            studio.close()
            qapp.processEvents()
    finally:
        _close_controller(ctrl, qapp)


def _populate_three_model_hotspot_fixture(ctrl: ViewerController) -> None:
    """Populate *ctrl* with 3-model masks, channels, and a DisagreementReport."""
    h, w = 120, 120
    markers = ["DAPI", "PanCK", "Ki67"]
    colors = {"DAPI": "#4488FF", "PanCK": "#FFCC00", "Ki67": "#FF3366"}

    img = np.zeros((len(markers), h, w), dtype=np.float32)
    # Hotspot 0 (Split) nuclei at y=12..22, x=12..20 and x=26..34
    img[0, 12:22, 12:20] = 900.0
    img[0, 12:22, 26:34] = 900.0
    # Hotspot 1 (Boundary Shift)
    img[0, 46:58, 12:24] = 850.0
    # Agreed cell bottom-right
    img[0, 92:102, 92:102] = 950.0
    img[1, 10:25, 10:36] = 750.0
    img[1, 44:60, 10:30] = 700.0
    img[2, 12:22, 12:34] = 650.0

    nuc_a = np.zeros((h, w), dtype=np.uint32)
    cyto_a = np.zeros((h, w), dtype=np.uint32)
    nuc_a[10:24, 10:36] = 1
    cyto_a[8:26, 8:38] = 1
    nuc_a[46:58, 10:20] = 2
    cyto_a[44:60, 8:22] = 2
    nuc_a[10:24, 80:94] = 3
    cyto_a[8:26, 78:96] = 3
    nuc_a[90:104, 90:104] = 4
    cyto_a[88:106, 88:106] = 4

    nuc_b = np.zeros((h, w), dtype=np.uint32)
    cyto_b = np.zeros((h, w), dtype=np.uint32)
    nuc_b[10:24, 10:22] = 1
    cyto_b[8:26, 8:22] = 1
    nuc_b[10:24, 24:36] = 2
    cyto_b[8:26, 23:38] = 2
    nuc_b[46:58, 16:28] = 3
    cyto_b[44:60, 15:30] = 3
    nuc_b[90:104, 90:104] = 4
    cyto_b[88:106, 88:106] = 4

    nuc_c = nuc_b.copy()
    cyto_c = cyto_b.copy()

    ctrl.state.raw_image = img
    ctrl.state.markers = list(markers)
    ctrl.state.current_sample_name = "SampleR9"

    for idx, m_name in enumerate(markers):
        hex_c = colors[m_name]
        ctrl.state.channel_colors[m_name] = hex_c
        ctrl.state.channel_colors[m_name.lower()] = hex_c
        ctrl.state.channel_colors[m_name.upper()] = hex_c
        lyr = ctrl.viewer.add_image(
            img[idx],
            name=m_name,
            colormap="gray",
            visible=(m_name in {"DAPI", "PanCK"}),
            metadata={"marker": m_name, "layer_type": "channel"},
        )
        ctrl.legend_widget.add_channel_row(lyr, m_name, hex_c)

    ctrl.state.segmentation_results = {
        "ModelA": {"nuclear": nuc_a, "cytoplasm": cyto_a},
        "ModelB": {"nuclear": nuc_b, "cytoplasm": cyto_b},
        "ModelC": {"nuclear": nuc_c, "cytoplasm": cyto_c},
    }
    ctrl.disagreement_panel.update_available_methods(
        ["ModelA", "ModelB", "ModelC"], active_method="ModelA"
    )
    ctrl.disagreement_panel.combo_ref_method.setCurrentText("ModelA")
    report = compute_model_disagreement(
        ctrl.state.segmentation_results,
        compare_mode="Nuclear Masks",
        reference_method="ModelA",
        iou_threshold=0.75,
    )
    ctrl.state.disagreement_report = report
    ctrl.review_svc.render_disagreement_overlays(report)


def _mpl_drag_polygon(
    canvas: Any,
    ax: Any,
    points_patch_yx: Sequence[Tuple[float, float]],
) -> None:
    """Simulate a freehand mouse press -> drag motions -> release on a Matplotlib canvas."""
    assert len(points_patch_yx) >= 3
    y0, x0 = points_patch_yx[0]
    dx0, dy0 = ax.transData.transform((x0, y0))
    ev_press = MouseEvent(
        "button_press_event", canvas, int(round(dx0)), int(round(dy0)), button=1
    )
    canvas.callbacks.process("button_press_event", ev_press)

    for y, x in points_patch_yx[1:]:
        dx, dy = ax.transData.transform((x, y))
        ev_move = MouseEvent(
            "motion_notify_event", canvas, int(round(dx)), int(round(dy)), button=1
        )
        canvas.callbacks.process("motion_notify_event", ev_move)

    yl, xl = points_patch_yx[-1]
    dxl, dyl = ax.transData.transform((xl, yl))
    ev_rel = MouseEvent(
        "button_release_event", canvas, int(round(dxl)), int(round(dyl)), button=1
    )
    canvas.callbacks.process("button_release_event", ev_rel)


def _mpl_click_polygon(
    canvas: Any,
    ax: Any,
    vertices_patch_yx: Sequence[Tuple[float, float]],
    *,
    close_with: str = "right_click",
) -> None:
    """Simulate click-by-click polygon drawing closed by right-click or double-click."""
    assert len(vertices_patch_yx) >= 3
    for y, x in vertices_patch_yx:
        dx, dy = ax.transData.transform((x, y))
        px, py = int(round(dx)), int(round(dy))
        canvas.callbacks.process(
            "button_press_event",
            MouseEvent("button_press_event", canvas, px, py, button=1),
        )
        canvas.callbacks.process(
            "button_release_event",
            MouseEvent("button_release_event", canvas, px, py, button=1),
        )

    yl, xl = vertices_patch_yx[-1]
    dxl, dyl = ax.transData.transform((xl, yl))
    pxl, pyl = int(round(dxl)), int(round(dyl))
    if close_with == "double_click":
        canvas.callbacks.process(
            "button_press_event",
            MouseEvent("button_press_event", canvas, pxl, pyl, button=1, dblclick=True),
        )
    else:
        canvas.callbacks.process(
            "button_press_event",
            MouseEvent("button_press_event", canvas, pxl, pyl, button=3),
        )


def test_round9_headless_splice_manual_polygons_and_consensus_preservation():
    """Verify headless manual polygon splicing, pairing, provenance, and consensus."""
    assert MANUAL_CELL_CHOICE == "Manual"
    h, w = 120, 120

    nuc_a = np.zeros((h, w), dtype=np.uint32)
    cyto_a = np.zeros((h, w), dtype=np.uint32)
    nuc_a[10:24, 10:36] = 1
    cyto_a[8:26, 8:38] = 1
    nuc_a[46:58, 10:20] = 2
    cyto_a[44:60, 8:22] = 2
    nuc_a[10:24, 80:94] = 3
    cyto_a[8:26, 78:96] = 3
    nuc_a[90:104, 90:104] = 4
    cyto_a[88:106, 88:106] = 4

    nuc_b = np.zeros((h, w), dtype=np.uint32)
    cyto_b = np.zeros((h, w), dtype=np.uint32)
    nuc_b[10:24, 10:22] = 1
    cyto_b[8:26, 8:22] = 1
    nuc_b[10:24, 24:36] = 2
    cyto_b[8:26, 23:38] = 2
    nuc_b[46:58, 16:28] = 3
    cyto_b[44:60, 15:30] = 3
    nuc_b[90:104, 90:104] = 4
    cyto_b[88:106, 88:106] = 4

    seg = {
        "ModelA": {"nuclear": nuc_a, "cytoplasm": cyto_a},
        "ModelB": {"nuclear": nuc_b, "cytoplasm": cyto_b},
        "ModelC": {"nuclear": nuc_b.copy(), "cytoplasm": cyto_b.copy()},
    }
    report = compute_model_disagreement(
        seg, compare_mode="Nuclear Masks", reference_method="ModelA", iou_threshold=0.75
    )
    split_item = next(it for it in report.items if it.category == "Split")
    shift_item = next(it for it in report.items if it.category == "Boundary Shift")
    excl_item = next(it for it in report.items if it.category == "Model-Exclusive")

    curated = initialize_curated_mask(seg, "ModelA")
    with pytest.raises(ValueError, match="At least one valid polygon"):
        splice_manual_polygons_into_region(curated, seg, [], item=split_item)

    # 1. Single polygon splice on Model-Exclusive hotspot
    single_poly = np.array([[12, 82], [12, 92], [22, 92], [22, 82]], dtype=float)
    cur_one = splice_manual_polygons_into_region(
        curated,
        seg,
        [single_poly],
        item=excl_item,
        dilation_radius=4,
    )
    assert cur_one.region_decisions[excl_item.region_id] == "Manual (1)"
    assert excl_item.region_id in cur_one.manual_region_masks
    assert cur_one.manual_region_masks[excl_item.region_id]["cell_count"] == 1
    assert set(np.unique(cur_one.nuclear).tolist()) == set(
        np.unique(cur_one.cytoplasm).tolist()
    )
    manual_ids_one = [
        cid for cid, m in cur_one.cell_source_methods.items() if m == MANUAL_CELL_CHOICE
    ]
    assert len(manual_ids_one) == 1
    assert MANUAL_CELL_CHOICE in cur_one.method_legend

    # 2. Multi-polygon (2 cells) splice on Split hotspot with watershed membrane dilation
    poly_left = np.array([[11, 11], [11, 20], [22, 20], [22, 11]], dtype=float)
    poly_right = np.array([[11, 25], [11, 34], [22, 34], [22, 25]], dtype=float)
    mem_img = np.full((h, w), 100.0, dtype=np.float32)
    mem_img[10:25, 22:24] = 800.0

    cur_two = splice_manual_polygons_into_region(
        cur_one,
        seg,
        [poly_left, poly_right],
        item=split_item,
        dilation_radius=5,
        dilation_mode="watershed",
        membrane_image=mem_img,
    )
    assert cur_two.region_decisions[split_item.region_id] == "Manual (2)"
    assert cur_two.manual_region_masks[split_item.region_id]["cell_count"] == 2
    # Strict N_nuc == N_cyto pairing and contiguous 1..N IDs
    uniq_nuc = sorted(int(v) for v in np.unique(cur_two.nuclear) if v > 0)
    uniq_cyto = sorted(int(v) for v in np.unique(cur_two.cytoplasm) if v > 0)
    assert uniq_nuc == uniq_cyto == list(range(1, len(uniq_nuc) + 1))

    # Neighbor agreed cell at bottom-right is preserved with ModelA provenance
    agreed_cid = int(cur_two.nuclear[96, 96])
    assert agreed_cid > 0
    assert cur_two.cell_source_methods[agreed_cid] == "ModelA"
    assert int(cur_two.cytoplasm[96, 96]) == agreed_cid

    # Both newly inserted cells carry MANUAL_CELL_CHOICE provenance & source_map code
    c_left = int(cur_two.nuclear[16, 15])
    c_right = int(cur_two.nuclear[16, 29])
    assert c_left > 0 and c_right > 0 and c_left != c_right
    assert cur_two.cell_source_methods[c_left] == MANUAL_CELL_CHOICE
    assert cur_two.cell_source_methods[c_right] == MANUAL_CELL_CHOICE
    manual_code = cur_two.method_legend.index(MANUAL_CELL_CHOICE) + 1
    assert int(cur_two.source_map[16, 15]) == manual_code
    assert int(cur_two.source_map[16, 29]) == manual_code

    # 3. auto_adjudicate_consensus_mask preserves Manual picks and replays manual polygons
    cons = auto_adjudicate_consensus_mask(seg, report, existing_curated=cur_two)
    assert cons.region_decisions[split_item.region_id] == "Manual (2)"
    assert cons.region_decisions[excl_item.region_id] == "Manual (1)"
    assert split_item.region_id in cons.manual_region_masks
    assert excl_item.region_id in cons.manual_region_masks
    assert cons.region_decisions[shift_item.region_id].startswith("Consensus: ")
    c_left_cons = int(cons.nuclear[16, 15])
    c_right_cons = int(cons.nuclear[16, 29])
    assert c_left_cons > 0 and c_right_cons > 0 and c_left_cons != c_right_cons
    assert cons.cell_source_methods[c_left_cons] == MANUAL_CELL_CHOICE
    assert cons.cell_source_methods[c_right_cons] == MANUAL_CELL_CHOICE
    assert set(np.unique(cons.nuclear).tolist()) == set(np.unique(cons.cytoplasm).tolist())

    # 4. Overriding a manual hotspot with a model method clears manual_region_masks[rid]
    overridden = splice_method_into_regions(cons, seg, NO_CELL_CHOICE, items=[excl_item])
    assert overridden.region_decisions[excl_item.region_id] == NO_CELL_CHOICE
    assert excl_item.region_id not in overridden.manual_region_masks


@pytest.mark.slow_regression
def test_round9_studio_manual_contours_composite_and_side_by_side_workflow(qapp):
    """Verify interactive [D] Draw Mode, drag/click contours, undo/cancel/commit, and revisit."""
    ctrl = ViewerController()
    try:
        _populate_three_model_hotspot_fixture(ctrl)
        dp = ctrl.disagreement_panel
        studio = SegmentationStudioDialog(
            ctx=ctrl._ctx,
            disagreement_panel=dp,
            feature_panel=ctrl.feature_panel,
        )
        ctrl.segmentation_panel.popup_dialog = studio
        try:
            dp.show()
            studio.show()
            studio.right_tabs.setCurrentIndex(1)
            ctrl.review_svc.jump_to_issue(0)
            qapp.processEvents()

            rid0 = ctrl._ctx.flagged_cells[0].region_id
            assert studio.btn_draw_manual_cell.isChecked() is False
            assert studio.manual_draw_toolbar.isVisible() is False

            # Focus protection on spin_threshold blocks [D]
            studio.spin_threshold.setFocus()
            qapp.processEvents()
            _send_shortcut_and_key(studio.spin_threshold, Qt.Key_D, "d")
            qapp.processEvents()
            assert studio._manual_drawer.active is False
            studio.spin_threshold.clearFocus()
            studio.canvas_hotspot.setFocus()
            qapp.processEvents()

            # Switch to Side-by-Side Per Method and toggle Draw Mode with [D]
            studio.combo_hotspot_view.setCurrentText("Side-by-Side Per Method")
            qapp.processEvents()
            assert len(studio.fig_hotspot.axes) == 3

            _send_shortcut_and_key(studio, Qt.Key_D, "d")
            qapp.processEvents()
            assert studio._manual_drawer.active is True
            assert studio.btn_draw_manual_cell.isChecked() is True
            assert studio.manual_draw_toolbar.isVisible() is True
            assert studio.canvas_hotspot.cursor().shape() == Qt.CrossCursor

            # Focus protection on spin_manual_cyto_radius: [Enter] commits spin & clears focus
            studio.spin_manual_cyto_radius.setFocus()
            qapp.processEvents()
            _send_shortcut_and_key(studio.spin_manual_cyto_radius, Qt.Key_Return, "\r")
            qapp.processEvents()
            assert studio._manual_drawer.active is True
            assert studio.spin_manual_cyto_radius.hasFocus() is False
            studio.canvas_hotspot.setFocus()
            qapp.processEvents()

            # Drag freehand contour #1 on subplot 0 -> mirrored green overlay across all 3 axes
            ax0 = studio.fig_hotspot.axes[0]
            _mpl_drag_polygon(
                studio.canvas_hotspot,
                ax0,
                [(12.0, 12.0), (12.0, 20.0), (22.0, 20.0), (22.0, 12.0)],
            )
            qapp.processEvents()
            assert len(studio._manual_completed_polys) == 1
            assert studio.btn_commit_manual_cells.text() == "Apply Manual (1) [Enter]"
            assert studio.btn_commit_manual_cells.isEnabled() is True
            # Each completed poly adds 2 artists (line + fill) per axis across 3 axes -> 6 artists
            assert len(studio._manual_drawer.overlay_artists) >= 6

            # Click-by-click contour #2 on subplot 1 + [Backspace] undo vertex then polygon
            ax1 = studio.fig_hotspot.axes[1]
            _mpl_click_polygon(
                studio.canvas_hotspot,
                ax1,
                [(12.0, 26.0), (12.0, 34.0), (22.0, 34.0), (22.0, 26.0)],
                close_with="double_click",
            )
            qapp.processEvents()
            assert len(studio._manual_completed_polys) == 2
            assert studio.btn_commit_manual_cells.text() == "Apply Manual (2) [Enter]"

            # Place 1 active vertex, undo vertex with [Backspace], then undo polygon #2
            dx_tmp, dy_tmp = ax0.transData.transform((15.0, 15.0))
            studio.canvas_hotspot.callbacks.process(
                "button_press_event",
                MouseEvent(
                    "button_press_event",
                    studio.canvas_hotspot,
                    int(round(dx_tmp)),
                    int(round(dy_tmp)),
                    button=1,
                ),
            )
            studio.canvas_hotspot.callbacks.process(
                "button_release_event",
                MouseEvent(
                    "button_release_event",
                    studio.canvas_hotspot,
                    int(round(dx_tmp)),
                    int(round(dy_tmp)),
                    button=1,
                ),
            )
            assert len(studio._manual_active_vertices) == 1
            _send_shortcut_and_key(studio, Qt.Key_Backspace)
            qapp.processEvents()
            assert len(studio._manual_active_vertices) == 0
            assert len(studio._manual_completed_polys) == 2

            _send_shortcut_and_key(studio, Qt.Key_Backspace)
            qapp.processEvents()
            assert len(studio._manual_completed_polys) == 1

            # [Esc] cancels Draw Mode and clears draft
            _send_shortcut_and_key(studio, Qt.Key_Escape)
            qapp.processEvents()
            assert studio._manual_drawer.active is False
            assert studio.btn_draw_manual_cell.isChecked() is False
            assert studio.manual_draw_toolbar.isVisible() is False
            assert studio._manual_completed_polys == []

            # Switch to Composite Overlay, re-enable Draw Mode [D], draw 2 cells, commit [Enter]
            studio.combo_hotspot_view.setCurrentText("Composite Overlay")
            qapp.processEvents()
            assert len(studio.fig_hotspot.axes) == 1

            _send_shortcut_and_key(studio, Qt.Key_D, "d")
            qapp.processEvents()
            ax_comp = studio.fig_hotspot.axes[0]
            _mpl_drag_polygon(
                studio.canvas_hotspot,
                ax_comp,
                [(12.0, 12.0), (12.0, 20.0), (22.0, 20.0), (22.0, 12.0)],
            )
            _mpl_click_polygon(
                studio.canvas_hotspot,
                ax_comp,
                [(12.0, 26.0), (12.0, 34.0), (22.0, 34.0), (22.0, 26.0)],
                close_with="right_click",
            )
            studio.spin_manual_cyto_radius.setValue(6)
            studio.chk_auto_advance.setChecked(True)
            qapp.processEvents()
            assert studio.btn_commit_manual_cells.text() == "Apply Manual (2) [Enter]"

            _send_shortcut_and_key(studio, Qt.Key_Return, "\r")
            qapp.processEvents()

            # Auto-advanced to hotspot 1, table row 0 updated to "Manual (2)" in emerald green
            assert ctrl._ctx.current_issue_idx == 1
            assert studio._manual_drawer.active is False
            picked_item = studio.table_issues.item(0, 7)
            assert picked_item.text() == "Manual (2)"
            assert picked_item.foreground().color().name().lower() == "#34c759"
            assert FINAL_CURATED_MASK_NAME in ctrl.state.segmentation_results
            curated = ctrl.state.curated_mask_state
            assert curated is not None
            assert curated.region_decisions[rid0] == "Manual (2)"
            assert MANUAL_CELL_CHOICE in curated.cell_source_methods.values()
            assert set(np.unique(curated.nuclear).tolist()) == set(
                np.unique(curated.cytoplasm).tolist()
            )

            # With Auto-advance unchecked, committing 1 cell stays on hotspot 1
            studio.chk_auto_advance.setChecked(False)
            _send_shortcut_and_key(studio, Qt.Key_D, "d")
            qapp.processEvents()
            _mpl_drag_polygon(
                studio.canvas_hotspot,
                studio.fig_hotspot.axes[0],
                [(18.0, 18.0), (18.0, 26.0), (28.0, 26.0), (28.0, 18.0)],
            )
            _send_shortcut_and_key(studio, Qt.Key_Return, "\r")
            qapp.processEvents()
            assert ctrl._ctx.current_issue_idx == 1
            rid1 = ctrl._ctx.flagged_cells[1].region_id
            assert studio.table_issues.item(1, 7).text() == "Manual (1)"
            assert ctrl.state.curated_mask_state.region_decisions[rid1] == "Manual (1)"

            # Revisiting hotspot 0 displays saved green manual contours on Studio and Dock
            ctrl.review_svc.jump_to_issue(0)
            qapp.processEvents()
            assert studio.btn_draw_manual_cell.text() == "[D] Draw Cell(s) [Picked]"
            assert len(studio._manual_drawer._saved_global_polys) == 2
            assert len(studio._manual_drawer.overlay_artists) >= 4
            assert len(dp._manual_drawer._saved_global_polys) == 2
            assert len(dp._manual_drawer.overlay_artists) >= 4
            assert dp.btn_draw_manual_cell.text() == "[D] Draw Cell(s) [Picked]"
        finally:
            ctrl.segmentation_panel.popup_dialog = None
            studio.close()
            qapp.processEvents()
    finally:
        _close_controller(ctrl, qapp)


@pytest.mark.slow_regression
def test_round9_dock_manual_contours_and_controller_wiring(qapp):
    """Verify docked DisagreementPanelWidget [D] manual drawing and controller wiring."""
    ctrl = ViewerController()
    try:
        _populate_three_model_hotspot_fixture(ctrl)
        dp = ctrl.disagreement_panel
        dp.show()
        ctrl.review_svc.jump_to_issue(0)
        qapp.processEvents()

        rid0 = ctrl._ctx.flagged_cells[0].region_id
        assert dp.btn_draw_manual_cell.isChecked() is False
        assert dp.manual_draw_toolbar.isVisible() is False

        # [D] shortcut activates Draw Mode on docked DisagreementPanelWidget
        dp.canvas_mini_hotspot.setFocus()
        qapp.processEvents()
        _send_shortcut_and_key(dp, Qt.Key_D, "d")
        qapp.processEvents()
        assert dp._manual_drawer.active is True
        assert dp.btn_draw_manual_cell.isChecked() is True
        assert dp.manual_draw_toolbar.isVisible() is True

        ax_mini = dp.fig_mini_hotspot.axes[0]
        _mpl_drag_polygon(
            dp.canvas_mini_hotspot,
            ax_mini,
            [(12.0, 12.0), (12.0, 20.0), (22.0, 20.0), (22.0, 12.0)],
        )
        qapp.processEvents()
        assert len(dp._manual_completed_polys) == 1
        assert dp.btn_commit_manual_cells.text() == "Apply (1) [Enter]"

        # Commit via [Enter] -> hotspotManualPolygonsRequested -> ReviewService -> Final Curated Mask
        dp.chk_auto_advance.setChecked(True)
        _send_shortcut_and_key(dp, Qt.Key_Return, "\r")
        qapp.processEvents()

        assert ctrl._ctx.current_issue_idx == 1
        assert dp._manual_drawer.active is False
        curated = ctrl.state.curated_mask_state
        assert curated is not None
        assert curated.region_decisions[rid0] == "Manual (1)"
        assert MANUAL_CELL_CHOICE in curated.cell_source_methods.values()
        assert FINAL_CURATED_MASK_NAME in ctrl.state.segmentation_results

        # Revisiting hotspot 0 renders saved green manual contours in dock preview
        ctrl.review_svc.jump_to_issue(0)
        qapp.processEvents()
        assert dp.btn_draw_manual_cell.text() == "[D] Draw Cell(s) [Picked]"
        assert len(dp._manual_drawer._saved_global_polys) == 1
        assert len(dp._manual_drawer.overlay_artists) >= 2
    finally:
        _close_controller(ctrl, qapp)


# Item 2: Side-by-Side Header Cleanup + Local Contrast Default & Noise-Floor Guard


@pytest.mark.slow_regression
def test_round9_side_by_side_dedup_local_contrast_default_and_noise_floor_guard(qapp):
    """Verify Side-by-Side header deduplication, Local Contrast OFF default, and noise guard."""
    # 1. Headless compose_multichannel_patch_rgb default and noise-floor guard
    sig = inspect.signature(compose_multichannel_patch_rgb)
    assert sig.parameters["local_autocontrast"].default is False

    rng = np.random.default_rng(19)
    h, w = 48, 48
    img = np.zeros((3, h, w), dtype=np.float32)
    # Ch 0: bright signal cell
    img[0, 10:30, 10:30] = 800.0
    # Ch 1: empty marker channel with read noise (2..18) vs global range (0..1000)
    img[1] = rng.uniform(2.0, 18.0, size=(h, w)).astype(np.float32)
    # Ch 2: true dim marker signal (peak 300) vs global range (0..1000)
    img[2] = 5.0
    img[2, 14:26, 14:26] = 300.0

    limits = {0: (0.0, 1000.0), 1: (0.0, 1000.0), 2: (0.0, 1000.0)}
    colors = {0: "#0000FF", 1: "#FF0000", 2: "#00FF00"}

    # Default local_autocontrast=False matches global contrast limits
    rgb_default = compose_multichannel_patch_rgb(
        img, (0, 0, h, w), channel_indices=[0, 1, 2], channel_colors=colors, contrast_limits=limits
    )
    rgb_global = compose_multichannel_patch_rgb(
        img,
        (0, 0, h, w),
        channel_indices=[0, 1, 2],
        channel_colors=colors,
        contrast_limits=limits,
        local_autocontrast=False,
    )
    assert rgb_default is not None and rgb_global is not None
    np.testing.assert_allclose(rgb_default, rgb_global, atol=1e-6)
    # Noise-only red channel stays near 0 (18 / 1000 = 0.018), dim green at 0.30
    assert float(np.max(rgb_default[:, :, 0])) <= 0.02
    assert float(np.max(rgb_default[:, :, 1])) == pytest.approx(0.30, abs=0.01)

    # local_autocontrast=True with valid global limits prevents noise channel saturation
    # while boosting true dim signal (300 > 0 + 0.25 * 1000)
    rgb_local = compose_multichannel_patch_rgb(
        img,
        (0, 0, h, w),
        channel_indices=[0, 1, 2],
        channel_colors=colors,
        contrast_limits=limits,
        local_autocontrast=True,
    )
    assert rgb_local is not None
    assert float(np.max(rgb_local[:, :, 0])) <= 0.08
    assert float(np.max(rgb_local[:, :, 1])) == pytest.approx(1.0, abs=0.02)

    # 2. UI defaults & Side-by-Side Per Method header deduplication
    ctrl = ViewerController()
    try:
        _populate_three_model_hotspot_fixture(ctrl)
        # Set global contrast limits on PanCK (noise-only in bottom-right) and test Studio
        for lyr in ctrl.viewer.layers:
            if getattr(lyr, "name", "") in {"DAPI", "PanCK", "Ki67"}:
                lyr.contrast_limits = (0.0, 1000.0)

        dp = ctrl.disagreement_panel
        studio = SegmentationStudioDialog(
            ctx=ctrl._ctx,
            disagreement_panel=dp,
            feature_panel=ctrl.feature_panel,
        )
        ctrl.segmentation_panel.popup_dialog = studio
        try:
            dp.show()
            studio.show()
            studio.right_tabs.setCurrentIndex(1)
            ctrl.review_svc.jump_to_issue(0)
            qapp.processEvents()

            assert studio.chk_hotspot_autocontrast.isChecked() is False

            studio.combo_hotspot_view.setCurrentText("Side-by-Side Per Method")
            qapp.processEvents()
            assert studio.fig_hotspot._suptitle is None
            assert len(studio.fig_hotspot.legends) == 0
            assert len(studio.fig_hotspot.axes) == 3
            assert studio.lbl_hotspot_title.text().startswith("Hotspot #")
            assert studio.hotspot_header_bar.isAncestorOf(studio.lbl_hotspot_title)
            assert len(studio._hotspot_marker_pill_widgets) == 2
            assert [ax.get_title().split(" (")[0] for ax in studio.fig_hotspot.axes] == [
                "ModelA",
                "ModelB",
                "ModelC",
            ]
        finally:
            ctrl.segmentation_panel.popup_dialog = None
            studio.close()
            qapp.processEvents()
    finally:
        _close_controller(ctrl, qapp)
