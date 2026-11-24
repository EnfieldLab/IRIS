"""Comprehensive Round 10 regression and end-to-end tests covering:

1. Compact stay-open MultiSelectButton & Random Forest-only Artifact QC panel.
2. Unified translucent white Artifact Exclusion Mask & auto-hiding Artifact QC Annotations.
3. Multi-sample iris_masks auto-loading parity (with and without companion *_mask.tiff).
4. Platform-wide px <-> um scale recognition, calibration, 1.0 calibrated preservation,
   Reset to px, and session save/load round-trip across Viewer, Segmentation,
   Phenotyper, and Spatial Analyzer modules.
5. Static AST headless checks, zero-emoji hygiene, QGroupBox title check, and zero QSS warnings.
"""
from __future__ import annotations

import ast
import pathlib
import re
import types
from typing import Any, Dict, List, Tuple

import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
import pytest
import tifffile
from matplotlib.ticker import FuncFormatter
from qtpy.QtCore import QPoint, QtMsgType, qInstallMessageHandler
from qtpy.QtWidgets import (
    QApplication,
    QFileDialog,
    QGroupBox,
    QLabel,
    QMenu,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QWidgetAction,
)

from iris_analyzer.widgets.analyzer_panel import IrisAnalyzerPanelWidget
from iris_analyzer.widgets.density_widget import (
    CALIBRATED_UNIT_CHOICES,
    UNCALIBRATED_UNIT_CHOICES,
    CellDensityWidget,
)
from iris_analyzer.widgets.interactions_widget import PairwiseInteractionsWidget
from iris_analyzer.widgets.neighborhoods_widget import CellularNeighborhoodsWidget
from iris_viewer.app.controller import ViewerController
from iris_viewer.core.layers import get_layer_base_name, get_layer_sample_name
from iris_viewer.engine.artifact_qc import (
    QC_CLASS_ARTIFACT,
    QC_CLASS_COLORS,
    QC_CLASS_IDS,
    QC_CLASS_NECROSIS,
    QC_CLASS_VALID,
)
from iris_viewer.engine.curation import FINAL_CURATED_MASK_NAME
from iris_viewer.engine.disagreement import compute_model_disagreement
from iris_viewer.engine.feature_extraction import extract_cell_features
from iris_viewer.engine.geometry import (
    compute_tissue_boundary_mask,
    compute_viable_tissue_area,
)
from iris_viewer.io.loaders import discover_image_files
from iris_viewer.io.mask_store import (
    get_default_mask_root,
    save_exclusion_mask_for_sample,
    save_pipeline_mask_for_sample,
)
from iris_viewer.widgets.artifact_qc_panel import ArtifactQCPanelWidget
from iris_viewer.widgets.canvas_scalebar import CanvasScaleBarOverlay
from iris_viewer.widgets.feature_panel import FeaturePanelWidget
from iris_viewer.widgets.image_control import ImageControlWidget
from iris_viewer.widgets.phenotyping.panel import PhenotyperPanelWidget
from iris_viewer.widgets.segmentation_panel import SegmentationPanelWidget
from iris_viewer.widgets.segmentation_pipeline_builder import (
    MultiSelectButton,
    PipelineBuilderWidget,
)
from iris_viewer.widgets.segmentation_studio_dialog import SegmentationStudioDialog

try:
    from napari.utils.colormaps import DirectLabelColormap
except ImportError:
    DirectLabelColormap = None


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _pump_until(qapp: QApplication, predicate, timeout_s: float = 25.0) -> None:
    import time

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


def _make_artifact_qc_sample(
    shape_hw: Tuple[int, int] = (160, 160),
    *,
    seed: int = 17,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Create a 3-channel synthetic tissue image with intact cells, fold, bubble, necrosis."""
    rng = np.random.default_rng(seed)
    h, w = shape_hw
    img = rng.normal(loc=25.0, scale=4.0, size=(3, h, w)).clip(0, 65000).astype(np.float32)
    yy, xx = np.ogrid[:h, :w]

    intact_mask = np.zeros((h, w), dtype=bool)
    intact_mask[8:72, 8:72] = True
    for cy in range(16, 68, 16):
        for cx in range(16, 68, 16):
            d2 = (yy - cy) ** 2 + (xx - cx) ** 2
            img[0, d2 <= 9.0] = 950.0
            img[1, (d2 > 9.0) & (d2 <= 25.0)] = 650.0

    fold_mask = np.zeros((h, w), dtype=bool)
    fold_mask[16:64, 96:144] = True
    for ch in range(3):
        img[ch, fold_mask] = 2200.0 + rng.normal(0, 30, int(np.count_nonzero(fold_mask)))

    r_bubble = np.sqrt((yy - 120.0) ** 2 + (xx - 40.0) ** 2)
    bubble_full = r_bubble <= 20.0
    for ch in range(3):
        img[ch, r_bubble < 12.0] = 2.0
        rim = (r_bubble >= 12.0) & (r_bubble <= 20.0)
        img[ch, rim] = 1750.0 + rng.normal(0, 25, int(np.count_nonzero(rim)))

    necrosis_mask = np.zeros((h, w), dtype=bool)
    necrosis_mask[96:148, 96:148] = True
    n_nec = int(np.count_nonzero(necrosis_mask))
    for ch, base in enumerate((520.0, 620.0, 740.0)):
        img[ch, necrosis_mask] = base + rng.normal(0, 120, n_nec)

    img = np.clip(img, 0.0, 65000.0).astype(np.float32)
    return img, {
        "intact": intact_mask,
        "fold": fold_mask,
        "bubble_full": bubble_full,
        "necrosis": necrosis_mask,
    }


def _collect_canvas_legend_rows(canvas_legend) -> List[Tuple[str, str]]:
    """Extract (label_text, color_hex) entries rendered inside CanvasLegendOverlay."""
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
            m = re.search(r"background-color:\s*(#[0-9a-fA-F]{6})", qss)
            hex_c = m.group(1).upper() if m else ""
            rows.append((name_w.text(), hex_c))
    return rows


# ---------------------------------------------------------------------------
# Item 1: Compact Stay-Open MultiSelectButton & Random Forest-Only Artifact QC
# ---------------------------------------------------------------------------


def test_round10_multiselect_stay_open_and_artifact_qc_rf_only(qapp):
    """Verify MultiSelectButton stay-open UX and RF-only bounded ArtifactQCPanelWidget."""
    long_markers = [f"Marker_Long_Panel_Name_{i:02d}" for i in range(42)]
    btn = MultiSelectButton()
    try:
        btn.addItems(long_markers)
        assert btn.minimumWidth() == 0
        assert btn.sizePolicy().horizontalPolicy() == QSizePolicy.Expanding
        assert btn.text() == "None"
        assert btn.toolTip() == "No channels selected"
        assert isinstance(btn._widget_action, QWidgetAction)
        assert btn._widget_action in QMenu.actions(btn.menu)

        # Compact text modes + full tooltip
        btn.set_checked_items(long_markers)
        assert btn.text() == "All Channels (42)"
        assert long_markers[0] in btn.toolTip() and long_markers[-1] in btn.toolTip()

        five = long_markers[:5]
        btn.set_checked_items(five)
        assert btn.text() == "5 / 42 Channels"
        assert btn.toolTip() == ", ".join(five)

        btn.set_checked_items([])
        assert btn.text() == "None"

        # Short names (<= 2 and <= 24 chars) show inline comma-joined text
        short_btn = MultiSelectButton()
        try:
            short_btn.addItems(["CD3", "CD8", "PanCK", "FOXP3"])
            short_btn.set_checked_items(["CD3", "CD8"])
            assert short_btn.text() == "CD3, CD8"
        finally:
            short_btn.close()

        # Wire Active & Channel Group providers
        active_subset = ["Marker_Long_Panel_Name_01", "Marker_Long_Panel_Name_03"]
        groups_map = {
            "Tumor": ["Marker_Long_Panel_Name_02", "Marker_Long_Panel_Name_04"],
            "Immune": ["Marker_Long_Panel_Name_10", "Marker_Long_Panel_Name_11"],
            "Empty": ["NonExistent_Marker"],
        }
        btn.set_active_items_provider(lambda: active_subset)
        btn.set_channel_groups_provider(lambda: groups_map)

        # Open menu non-blocking and verify stay-open interactions
        btn.menu.popup(QPoint(80, 80))
        qapp.processEvents()
        assert btn.menu.isVisible() is True
        assert btn.btn_select_active.isVisible() is True
        pill_texts = [p.text() for p, _ in btn._group_pill_buttons]
        assert pill_texts == ["Tumor", "Immune"]

        # Case-insensitive live search filter
        btn.search_edit.setText("name_07")
        qapp.processEvents()
        assert btn.menu.isVisible() is True
        visible_cbs = [cb.text() for cb in btn._checkboxes if not cb.isHidden()]
        assert visible_cbs == ["Marker_Long_Panel_Name_07"]
        btn.search_edit.clear()
        qapp.processEvents()
        assert all(not cb.isHidden() for cb in btn._checkboxes)

        # Click multiple checkboxes -> menu stays open
        cb0 = btn._checkbox_by_name["Marker_Long_Panel_Name_00"]
        cb5 = btn._checkbox_by_name["Marker_Long_Panel_Name_05"]
        cb0.click()
        cb5.click()
        qapp.processEvents()
        assert btn.menu.isVisible() is True
        assert btn.get_checked_items() == [
            "Marker_Long_Panel_Name_00",
            "Marker_Long_Panel_Name_05",
        ]

        # Click Active quick button -> stays open and selects active subset
        btn.btn_select_active.click()
        qapp.processEvents()
        assert btn.menu.isVisible() is True
        assert btn.get_checked_items() == active_subset

        # Click Tumor group pill twice (toggle on then off) -> stays open
        tumor_pill = next(p for p, _ in btn._group_pill_buttons if p.text() == "Tumor")
        tumor_pill.click()
        qapp.processEvents()
        assert btn.menu.isVisible() is True
        assert set(btn.get_checked_items()) == set(active_subset) | set(groups_map["Tumor"])

        tumor_pill.click()
        qapp.processEvents()
        assert btn.menu.isVisible() is True
        assert btn.get_checked_items() == active_subset

        # Click All and None -> stays open
        btn.btn_select_all.click()
        qapp.processEvents()
        assert btn.menu.isVisible() is True
        assert len(btn.get_checked_items()) == 42
        assert btn.text() == "All Channels (42)"

        btn.btn_select_none.click()
        qapp.processEvents()
        assert btn.menu.isVisible() is True
        assert btn.get_checked_items() == []
        assert btn.text() == "None"
    finally:
        btn.menu.close()
        btn.close()
        qapp.processEvents()

    # ArtifactQCPanelWidget inside SegmentationPanelWidget with 42 long channels
    sp = SegmentationPanelWidget()
    try:
        sp.resize(360, 640)
        sp.show()
        sp.btn_nav_artifact_qc.click()
        qapp.processEvents()
        initial_sp_width = sp.width()
        initial_ap_width = sp.artifact_qc_panel.width()

        sp.update_channel_dropdowns(long_markers)
        qapp.processEvents()

        ap = sp.artifact_qc_panel
        assert isinstance(ap, ArtifactQCPanelWidget)
        assert ap.minimumWidth() == 0
        assert ap.combo_channels.minimumWidth() == 0
        assert ap.combo_channels.minimumSizeHint().width() < 200
        assert sp.width() == initial_sp_width
        assert ap.width() == initial_ap_width
        assert ap.content_widget.minimumSizeHint().width() <= 380

        # Classifier fixed to Random Forest; Extra Trees & HistGradientBoosting removed
        assert ap.combo_classifier.isVisible() is False
        assert [
            ap.combo_classifier.itemText(i) for i in range(ap.combo_classifier.count())
        ] == ["Random Forest"]
        assert ap.lbl_classifier_model.isVisible() is True
        assert "Random Forest" in ap.lbl_classifier_model.text()
        assert ap.get_training_config()["classifier_type"] == "Random Forest"

        visible_texts = " | ".join(
            lbl.text() for lbl in ap.findChildren(QLabel) if lbl.isVisible()
        )
        assert "Extra Trees" not in visible_texts
        assert "HistGradientBoosting" not in visible_texts

        # Pipelines tab with 42 long channels stays compact as well
        sp.btn_nav_pipelines.click()
        qapp.processEvents()
        pb_step0 = sp.pipeline_builder.tab_widget.widget(0).step_widgets[0]
        assert pb_step0.combo_mem.minimumWidth() == 0
        assert pb_step0.combo_mem.minimumSizeHint().width() < 200
        assert sp.width() == initial_sp_width
    finally:
        sp.close()
        qapp.processEvents()

    # ViewerController channel providers wiring across ArtifactQCPanelWidget & PipelineBuilderWidget
    ctrl = ViewerController()
    try:
        ctrl.state.markers = ["DAPI", "PanCK", "CD8", "Ki67"]
        ctrl.state.channel_groups = {"PanelA": ["DAPI", "PanCK"]}
        for idx, m in enumerate(ctrl.state.markers):
            ctrl.viewer.add_image(
                np.zeros((16, 16), dtype=np.float32),
                name=m,
                visible=(m in {"DAPI", "CD8"}),
                metadata={"marker": m, "layer_type": "channel"},
            )
        ctrl.segmentation_panel.update_channel_dropdowns(ctrl.state.markers)
        pb: PipelineBuilderWidget = ctrl.segmentation_panel.pipeline_builder
        step0 = pb.tab_widget.widget(0).step_widgets[0]
        assert callable(ctrl.artifact_qc_panel.combo_channels._channel_groups_provider)
        assert callable(step0.combo_mem._active_items_provider)
        assert ctrl.artifact_qc_panel.combo_channels._channel_groups_provider() == {
            "PanelA": ["DAPI", "PanCK"]
        }
        assert set(step0.combo_mem._active_items_provider()) == {"DAPI", "CD8"}
    finally:
        _close_controller(ctrl, qapp)


# ---------------------------------------------------------------------------
# Item 2: Unified White Artifact Exclusion Mask & Auto-Hiding Annotations
# ---------------------------------------------------------------------------


def test_round10_unified_white_exclusion_mask_and_auto_hide_annotations(
    qapp, tmp_path, monkeypatch
):
    """Verify #FFFFFF exclusion rendering, legend parity, and annotation visibility automation."""
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *a, **k: QMessageBox.Ok))
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: QMessageBox.Ok))

    img, regions = _make_artifact_qc_sample(seed=31)
    markers = ["DAPI", "PanCK", "Autofluo"]
    colors = {"DAPI": "#4488FF", "PanCK": "#FFCC00", "Autofluo": "#FF3366"}

    ctrl = ViewerController()
    try:
        ctrl.state.image_dir = tmp_path
        ctrl.state.raw_image = img
        ctrl.state.markers = list(markers)
        ctrl.state.current_sample_name = "Sample_QC"
        for idx, m in enumerate(markers):
            lyr = ctrl.viewer.add_image(
                img[idx],
                name=m,
                colormap="gray",
                visible=(m == "DAPI"),
                metadata={"marker": m, "layer_type": "channel"},
            )
            ctrl.legend_widget.add_channel_row(lyr, m, colors[m])

        ctrl.segmentation_panel.update_channel_dropdowns(markers)
        ctrl.control_widget.chk_canvas_legend.setChecked(True)
        ctrl.control_widget.canvas_legend.set_visible(True)
        qapp.processEvents()
        assert ctrl.control_widget.canvas_legend.isVisible() is True

        ap = ctrl.artifact_qc_panel
        ap.class_buttons[QC_CLASS_VALID].click()
        ap.tool_buttons["add_polygon"].click()
        qapp.processEvents()

        assert "Artifact QC Annotations" in ctrl.viewer.layers
        ann_lyr = ctrl.viewer.layers["Artifact QC Annotations"]
        assert ann_lyr.visible is True

        polys = [
            np.array([[10, 10], [10, 70], [70, 70], [70, 10]], dtype=float),
            np.array([[18, 98], [18, 142], [62, 142], [62, 98]], dtype=float),
            np.array([[104, 24], [104, 56], [136, 56], [136, 24]], dtype=float),
            np.array([[98, 98], [98, 146], [146, 146], [146, 98]], dtype=float),
        ]
        classes = [QC_CLASS_VALID, "Artifact / Fold", "Bubble", "Necrosis"]
        ann_lyr.add(polys, shape_type="polygon")
        ann_lyr.properties = {"qc_class": np.array(classes, dtype=object)}
        ctrl._sync_annotations_from_layer(ann_lyr)
        qapp.processEvents()

        # 1. Apply Drawn Exclusions Only
        ap.btn_apply_manual_only.click()
        qapp.processEvents()

        assert "Artifact Exclusion Mask" in ctrl.viewer.layers
        excl_lyr = ctrl.viewer.layers["Artifact Exclusion Mask"]
        assert excl_lyr.opacity == pytest.approx(0.45)
        assert excl_lyr.visible is True
        if DirectLabelColormap is not None:
            assert isinstance(excl_lyr.colormap, DirectLabelColormap)
            cdict = excl_lyr.colormap.color_dict
            np.testing.assert_allclose(cdict[0], [0.0, 0.0, 0.0, 0.0])
            expected_red = list(mcolors.to_rgb(QC_CLASS_COLORS[QC_CLASS_ARTIFACT])) + [1.0]
            expected_amber = list(mcolors.to_rgb(QC_CLASS_COLORS[QC_CLASS_NECROSIS])) + [1.0]
            np.testing.assert_allclose(
                cdict[QC_CLASS_IDS[QC_CLASS_ARTIFACT]], expected_red, atol=1e-4
            )
            np.testing.assert_allclose(
                cdict[QC_CLASS_IDS[QC_CLASS_NECROSIS]], expected_amber, atol=1e-4
            )

        # Legend (Segmentation Masks) uses #888888; CanvasLegendOverlay (Active Legend) uses #FFFFFF
        seg_excl_rows = [
            r for r in ctrl.legend_widget.seg_rows if r.name == "Artifact Exclusion Mask"
        ]
        assert len(seg_excl_rows) == 1
        assert seg_excl_rows[0].hex_color.upper() == "#888888"

        canvas_rows = _collect_canvas_legend_rows(ctrl.control_widget.canvas_legend)
        canvas_excl = [row for row in canvas_rows if row[0] == "Artifact Exclusion Mask"]
        assert canvas_excl == [("Artifact Exclusion Mask", "#FFFFFF")]

        # Artifact QC Annotations excluded from both Legend and Active Legend, and auto-hidden
        all_legend_names = [
            r.name
            for r in (
                ctrl.legend_widget.channel_rows
                + ctrl.legend_widget.seg_rows
                + ctrl.legend_widget.disagreement_rows
                + ctrl.legend_widget.ref_ct_rows
                + ctrl.legend_widget.cn_rows
            )
        ]
        assert "Artifact QC Annotations" not in all_legend_names
        assert all(name != "Artifact QC Annotations" for name, _ in canvas_rows)
        assert ann_lyr.visible is False

        # 2. Each annotation tool button automatically re-shows Artifact QC Annotations
        for tool_btn in (
            ap.btn_tool_polygon,
            ap.btn_tool_lasso,
            ap.btn_tool_rect,
            ap.btn_tool_select,
        ):
            ann_lyr.visible = False
            qapp.processEvents()
            assert ann_lyr.visible is False
            tool_btn.click()
            qapp.processEvents()
            assert ann_lyr.visible is True

        # 3. Train Random Forest & Predict Excluded Regions -> white mask, auto-hide annotations
        ap.btn_train_classifier.click()
        _pump_until(
            qapp,
            lambda: (
                ctrl.state.artifact_classifier is not None and len(ctrl._active_workers) == 0
            ),
        )
        ap.btn_predict_exclusions.click()
        _pump_until(
            qapp,
            lambda: (
                "Sample_QC" in ctrl.state.exclusion_masks
                and len(ctrl._active_workers) == 0
                and ann_lyr.visible is False
            ),
        )
        qapp.processEvents()

        excl_lyr_after = ctrl.viewer.layers["Artifact Exclusion Mask"]
        assert excl_lyr_after.opacity == pytest.approx(0.45)
        if DirectLabelColormap is not None:
            assert isinstance(excl_lyr_after.colormap, DirectLabelColormap)
            expected_red = list(mcolors.to_rgb(QC_CLASS_COLORS[QC_CLASS_ARTIFACT])) + [1.0]
            expected_amber = list(mcolors.to_rgb(QC_CLASS_COLORS[QC_CLASS_NECROSIS])) + [1.0]
            np.testing.assert_allclose(
                excl_lyr_after.colormap.color_dict[QC_CLASS_IDS[QC_CLASS_ARTIFACT]],
                expected_red,
                atol=1e-4,
            )
            np.testing.assert_allclose(
                excl_lyr_after.colormap.color_dict[QC_CLASS_IDS[QC_CLASS_NECROSIS]],
                expected_amber,
                atol=1e-4,
            )

        seg_excl_after = [
            r for r in ctrl.legend_widget.seg_rows if r.name == "Artifact Exclusion Mask"
        ]
        assert len(seg_excl_after) == 1
        assert seg_excl_after[0].hex_color.upper() == "#888888"

        canvas_rows_after = _collect_canvas_legend_rows(ctrl.control_widget.canvas_legend)
        assert [r for r in canvas_rows_after if r[0] == "Artifact Exclusion Mask"] == [
            ("Artifact Exclusion Mask", "#FFFFFF")
        ]
        assert all(name != "Artifact QC Annotations" for name, _ in canvas_rows_after)
        assert ann_lyr.visible is False
        assert np.mean(ctrl.state.exclusion_masks["Sample_QC"][regions["fold"]]) > 0.70
    finally:
        _close_controller(ctrl, qapp)


# ---------------------------------------------------------------------------
# Item 3: Multi-Sample iris_masks Auto-Loading Parity
# ---------------------------------------------------------------------------


def test_round10_multisample_iris_masks_autoload_parity(qapp, tmp_path):
    """Verify multi-sample iris_masks + companion _mask.tiff + exclusion auto-load parity."""
    cohort_dir = tmp_path / "tma_ome_cohort"
    cohort_dir.mkdir()
    mask_root = get_default_mask_root(cohort_dir)

    img_a = np.zeros((3, 80, 80), dtype=np.float32)
    img_a[0, 10:25, 10:25] = 900.0
    img_b = np.zeros((3, 80, 80), dtype=np.float32)
    img_b[0, 30:45, 30:45] = 950.0

    p_a = cohort_dir / "Sample_A.ome.tiff"
    p_b = cohort_dir / "Sample_B.ome.tiff"
    tifffile.imwrite(str(p_a), img_a, photometric="minisblack")
    tifffile.imwrite(str(p_b), img_b, photometric="minisblack")

    # Multi-pipeline masks + exclusion_mask.tiff under iris_masks/<sample>/ for both samples
    for sn, offset in (("Sample_A", 0), ("Sample_B", 20)):
        nuc_cp = np.zeros((80, 80), dtype=np.uint32)
        cyto_cp = np.zeros((80, 80), dtype=np.uint32)
        nuc_cp[10 + offset : 22 + offset, 10 + offset : 22 + offset] = 1
        cyto_cp[8 + offset : 24 + offset, 8 + offset : 24 + offset] = 1
        save_pipeline_mask_for_sample(mask_root, sn, "Cellpose_Pipe", nuc_cp, cyto_cp)

        nuc_sd = np.zeros((80, 80), dtype=np.uint32)
        cyto_sd = np.zeros((80, 80), dtype=np.uint32)
        nuc_sd[12 + offset : 24 + offset, 12 + offset : 24 + offset] = 1
        cyto_sd[10 + offset : 26 + offset, 10 + offset : 26 + offset] = 1
        save_pipeline_mask_for_sample(mask_root, sn, "StarDist_Pipe", nuc_sd, cyto_sd)

        nuc_cur = np.zeros((80, 80), dtype=np.uint32)
        cyto_cur = np.zeros((80, 80), dtype=np.uint32)
        nuc_cur[11 + offset : 23 + offset, 11 + offset : 23 + offset] = 1
        cyto_cur[9 + offset : 25 + offset, 9 + offset : 25 + offset] = 1
        save_pipeline_mask_for_sample(
            mask_root, sn, FINAL_CURATED_MASK_NAME, nuc_cur, cyto_cur
        )

        excl = np.zeros((80, 80), dtype=bool)
        excl[55:75, 55:75] = True
        cls_map = np.zeros((80, 80), dtype=np.uint8)
        cls_map[55:75, 55:75] = QC_CLASS_IDS[QC_CLASS_ARTIFACT]
        save_exclusion_mask_for_sample(mask_root, sn, excl, cls_map)

    # Sample_B ALSO has a distinct companion Sample_B_mask.tiff; Sample_A has NONE
    comp_b = np.zeros((80, 80), dtype=np.uint32)
    comp_b[5:15, 45:55] = 1
    tifffile.imwrite(str(cohort_dir / "Sample_B_mask.tiff"), comp_b, compression="zlib")

    # Verify discover_image_files parses .ome.tiff stems and skips *_mask.tiff
    discovered_imgs = discover_image_files(cohort_dir)
    assert discovered_imgs == {"Sample_A": p_a, "Sample_B": p_b}

    ctrl = ViewerController()
    try:
        ctrl.state.image_dir = cohort_dir
        ctrl.state.saved_masks_dir = mask_root
        ctrl.state.markers = ["DAPI", "PanCK", "CD8"]
        ctrl.state.file_map = {"Sample_A": p_a, "Sample_B": p_b}
        ctrl.segmentation_panel.update_channel_dropdowns(ctrl.state.markers)

        ctrl.multi_sample_svc.add_samples_to_canvas(["Sample_A", "Sample_B"])
        _pump_until(
            qapp,
            lambda: (
                set(ctrl.state.multi_sample_images.keys()) == {"Sample_A", "Sample_B"}
                and len(ctrl._active_workers) == 0
            ),
        )
        qapp.processEvents()

        # Both Sample_A (without companion) and Sample_B (with companion) loaded all iris_masks
        expected_a = {"Cellpose_Pipe", "StarDist_Pipe", FINAL_CURATED_MASK_NAME}
        expected_b = expected_a | {"Saved Mask"}
        assert set(ctrl.state.batch_results["Sample_A"].keys()) == expected_a
        assert set(ctrl.state.batch_results["Sample_B"].keys()) == expected_b
        assert set(ctrl.state.masks_map.keys()) == {"Sample_A", "Sample_B"}
        assert set(ctrl.state.exclusion_masks.keys()) == {"Sample_A", "Sample_B"}
        assert FINAL_CURATED_MASK_NAME in ctrl.state.segmentation_results
        assert "Cellpose_Pipe" in ctrl.state.segmentation_results
        assert "StarDist_Pipe" in ctrl.state.segmentation_results

        # Verify per-pipeline nuclear/cyto layers and translucent white exclusion layers + grid align
        dapi_by_sample = {
            get_layer_sample_name(lyr): lyr
            for lyr in ctrl.viewer.layers
            if get_layer_base_name(lyr) == "DAPI"
        }
        assert set(dapi_by_sample.keys()) == {"Sample_A", "Sample_B"}
        t_a = tuple(float(v) for v in dapi_by_sample["Sample_A"].translate)
        t_b = tuple(float(v) for v in dapi_by_sample["Sample_B"].translate)
        assert any(abs(v) > 0.0 for v in t_b)
        assert t_a != t_b

        layer_by_name = {lyr.name: lyr for lyr in ctrl.viewer.layers}
        for sn, expected_pipes, expected_t in (
            ("Sample_A", expected_a, t_a),
            ("Sample_B", expected_b, t_b),
        ):
            for p_name in expected_pipes:
                nuc_name = f"{p_name} Nuclear Mask - {sn}"
                assert nuc_name in layer_by_name
                nuc_lyr = layer_by_name[nuc_name]
                assert tuple(float(v) for v in nuc_lyr.translate) == pytest.approx(expected_t)
                assert nuc_lyr.visible is (p_name == FINAL_CURATED_MASK_NAME)
                if p_name != "Saved Mask":
                    cyto_name = f"{p_name} Cyto Mask - {sn}"
                    assert cyto_name in layer_by_name
                    cyto_lyr = layer_by_name[cyto_name]
                    assert tuple(float(v) for v in cyto_lyr.translate) == pytest.approx(
                        expected_t
                    )
                    assert cyto_lyr.visible is (p_name == FINAL_CURATED_MASK_NAME)

            excl_name = f"Artifact Exclusion Mask - {sn}"
            assert excl_name in layer_by_name
            excl_lyr = layer_by_name[excl_name]
            assert tuple(float(v) for v in excl_lyr.translate) == pytest.approx(expected_t)
            assert excl_lyr.opacity == pytest.approx(0.45)
            assert excl_lyr.visible is True
            if DirectLabelColormap is not None:
                assert isinstance(excl_lyr.colormap, DirectLabelColormap)
                expected_red = list(mcolors.to_rgb(QC_CLASS_COLORS[QC_CLASS_ARTIFACT])) + [1.0]
                expected_amber = list(mcolors.to_rgb(QC_CLASS_COLORS[QC_CLASS_NECROSIS])) + [1.0]
                np.testing.assert_allclose(
                    excl_lyr.colormap.color_dict[QC_CLASS_IDS[QC_CLASS_ARTIFACT]],
                    expected_red,
                    atol=1e-4,
                )
                np.testing.assert_allclose(
                    excl_lyr.colormap.color_dict[QC_CLASS_IDS[QC_CLASS_NECROSIS]],
                    expected_amber,
                    atol=1e-4,
                )

        # Tier 1 & Tier 2 Legend registration (default #888888 grey swatches in Legend)
        tier1_names = {r.name: r.hex_color.upper() for r in ctrl.legend_widget.seg_rows}
        assert tier1_names.get("Artifact Exclusion Mask") == "#888888"
        assert tier1_names.get(f"{FINAL_CURATED_MASK_NAME} Nuclear Mask") == "#888888"
        assert tier1_names.get("Cellpose_Pipe Nuclear Mask") == "#888888"
        assert tier1_names.get("StarDist_Pipe Nuclear Mask") == "#888888"

        for sn in ("Sample_A", "Sample_B"):
            sg = ctrl.legend_widget.sample_group_widgets[sn]
            assert "Artifact Exclusion Mask" in sg.child_rows
            assert sg.child_rows["Artifact Exclusion Mask"].hex_color.upper() == "#888888"
            assert sg.child_rows[f"{FINAL_CURATED_MASK_NAME} Nuclear Mask"].hex_color.upper() == "#888888"
            assert sg.child_rows["Cellpose_Pipe Nuclear Mask"].hex_color.upper() == "#888888"
            assert sg.child_rows["StarDist_Pipe Nuclear Mask"].hex_color.upper() == "#888888"

        # DisagreementPanelWidget & FeaturePanelWidget populated and ready
        dp = ctrl.disagreement_panel
        qc_samples = [
            dp.combo_qc_sample.itemText(i) for i in range(dp.combo_qc_sample.count())
        ]
        assert set(qc_samples) == {"Sample_A", "Sample_B"}
        assert "Cellpose_Pipe" in dp._methods
        assert "StarDist_Pipe" in dp._methods

        fp = ctrl.feature_panel
        mask_sources = [
            fp.combo_active_mask.itemText(i) for i in range(fp.combo_active_mask.count())
        ]
        assert FINAL_CURATED_MASK_NAME in mask_sources
        assert "Cellpose_Pipe" in mask_sources
        assert "StarDist_Pipe" in mask_sources
    finally:
        _close_controller(ctrl, qapp)


# ---------------------------------------------------------------------------
# Item 4: Platform-Wide px <-> um Scale Recognition & Conversion
# ---------------------------------------------------------------------------


def test_round10_platform_wide_scale_px_to_um_and_reset(qapp, tmp_path, monkeypatch):
    """Verify startup px -> calibrated 0.5 & 1.0 um/px -> Reset to px -> session round-trip."""
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *a, **k: QMessageBox.Ok))
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: QMessageBox.Ok))

    # Standalone CanvasScaleBarOverlay contract preserved (defaults calibrated=True)
    standalone_sb = CanvasScaleBarOverlay(
        types.SimpleNamespace(
            window=types.SimpleNamespace(_qt_viewer=None),
            scene=types.SimpleNamespace(camera=types.SimpleNamespace(zoom=1.0)),
        )
    )
    try:
        assert standalone_sb._calibrated is True
        assert standalone_sb.lbl_text.text().endswith("µm")
    finally:
        standalone_sb.close()

    ctrl = ViewerController()
    try:
        h, w = 120, 120
        markers = ["DAPI", "PanCK", "CD8"]
        img = np.zeros((3, h, w), dtype=np.float32)
        img[0, 10:24, 10:36] = 900.0
        img[0, 46:58, 12:24] = 850.0
        img[1, 10:25, 10:36] = 750.0
        img[2, 10:25, 10:36] = 600.0

        nuc_a = np.zeros((h, w), dtype=np.uint32)
        cyto_a = np.zeros((h, w), dtype=np.uint32)
        nuc_a[10:24, 10:36] = 1
        cyto_a[8:26, 8:38] = 1
        nuc_a[46:58, 10:20] = 2
        cyto_a[44:60, 8:22] = 2
        nuc_a[90:104, 90:104] = 3
        cyto_a[88:106, 88:106] = 3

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

        ctrl.state.raw_image = img
        ctrl.state.markers = list(markers)
        ctrl.state.current_sample_name = "Sample_U"
        for idx, m_name in enumerate(markers):
            ctrl.viewer.add_image(
                img[idx],
                name=m_name,
                visible=(m_name in {"DAPI", "PanCK"}),
                metadata={"marker": m_name, "layer_type": "channel"},
            )
        ctrl.state.segmentation_results = {
            "ModelA": {"nuclear": nuc_a, "cytoplasm": cyto_a},
            "ModelB": {"nuclear": nuc_b, "cytoplasm": cyto_b},
        }
        ctrl.state.masks_map["Sample_U"] = nuc_a
        ctrl.disagreement_panel.update_available_methods(
            ["ModelA", "ModelB"], active_method="ModelA"
        )
        report = compute_model_disagreement(
            ctrl.state.segmentation_results,
            compare_mode="Nuclear Masks",
            reference_method="ModelA",
            iou_threshold=0.75,
        )
        ctrl.state.disagreement_report = report
        ctrl.review_svc.render_disagreement_overlays(report)
        ctrl.review_svc.jump_to_issue(0)

        # Boundary + Exclusion mask for BoundaryService viable area tests
        pts = [[10.0, 10.0], [10.0, 110.0], [110.0, 110.0], [110.0, 10.0]]
        excl = np.zeros((h, w), dtype=bool)
        excl[60:80, 60:80] = True
        ctrl.state.exclusion_masks["Sample_U"] = excl
        verts, _, _, _ = compute_tissue_boundary_mask(
            pd.DataFrame({"Pos_Y": [p[0] for p in pts], "Pos_X": [p[1] for p in pts]}),
            (h, w),
            scale_factor=1.0,
            calibrated=False,
        )
        b_lyr = ctrl.viewer.add_shapes(
            [verts],
            shape_type="polygon",
            name="Boundary - Sample_U",
            metadata={"sample_name": "Sample_U", "layer_type": "tissue_boundary"},
        )
        ctrl.state.sample_layers_map["Sample_U"] = [b_lyr]
        ctrl.boundary_svc.recompute_sample_viable_areas(["Sample_U"])

        # Synthetic 16-cell DataFrame for Phenotyper + Analyzer
        rng = np.random.default_rng(101)
        df_cells = pd.DataFrame(
            {
                "Image": ["Sample_U"] * 16,
                "ObjectNumber": np.arange(1, 17),
                "Pos_X": np.tile([15.0, 35.0, 55.0, 75.0], 4),
                "Pos_Y": np.repeat([15.0, 35.0, 55.0, 75.0], 4),
                "DAPI_mean": rng.uniform(5.0, 10.0, 16),
                "PanCK_mean": rng.uniform(1.0, 9.0, 16),
                "CD8_mean": rng.uniform(1.0, 9.0, 16),
                "cell_type": (["Tumor"] * 8) + (["CD8_T"] * 8),
            }
        )
        ctrl.state.master_df = df_cells.copy()
        ctrl.state.resolved_dfs["Sample_U"] = df_cells.copy()
        ctrl._sync_downstream_panels(df=df_cells, col="cell_type")

        # Open Studio Dialog and bind it to SegmentationPanelWidget
        ctrl.segmentation_panel.open_studio_dialog()
        studio: SegmentationStudioDialog = ctrl.segmentation_panel.popup_dialog
        assert studio is not None
        studio.right_tabs.setCurrentIndex(1)
        ctrl.review_svc.jump_to_issue(0)
        qapp.processEvents()

        cw: ImageControlWidget = ctrl.control_widget
        fp: FeaturePanelWidget = ctrl.feature_panel
        pb: PipelineBuilderWidget = ctrl.segmentation_panel.pipeline_builder
        grp0 = pb.tab_widget.widget(0)
        step0 = grp0.step_widgets[0]
        ap: ArtifactQCPanelWidget = ctrl.artifact_qc_panel
        dp = ctrl.disagreement_panel
        pp: PhenotyperPanelWidget = ctrl.phenotyper_panel
        az: IrisAnalyzerPanelWidget = ctrl.analyzer_panel
        den: CellDensityWidget = az.density_widget
        inter: PairwiseInteractionsWidget = az.interactions_widget
        nb: CellularNeighborhoodsWidget = az.neighborhoods_widget

        # Set recognizable baseline pixel parameters before calibration
        step0.spin_cp_diam.setValue(20)
        step0.spin_min_cell_area.setValue(100)
        step0.spin_expand_radius.setValue(4)
        step0.spin_dilate.setValue(6)
        ap.spin_min_area.setValue(200)
        dp.spin_manual_cyto_radius.setValue(6)
        studio.spin_manual_cyto_radius.setValue(6)
        pp.spin_stellar_dist.setValue(50.0)
        inter.spin_radius.setValue(50.0)
        inter.spin_max_edge.setValue(40.0)
        nb.spin_mw_radius.setValue(50.0)
        nb.spin_lda_radius.setValue(50.0)
        qapp.processEvents()

        # ------------------------------------------------------------------
        # Phase A: Startup Uncalibrated (px / px^2)
        # ------------------------------------------------------------------
        assert ctrl.state.scale_calibrated is False
        assert ctrl.state.length_unit() == "px"
        assert ctrl.state.area_unit() == "px²"
        assert cw.is_scale_calibrated() is False
        assert cw.btn_reset_scale_px.text() == "Reset to px"
        assert cw.btn_reset_scale_px.isEnabled() is False
        assert "..." not in cw.btn_reset_scale_px.text()
        assert cw.lbl_scale_unit_mode.text() == "Unit: px"
        assert cw.custom_scale_bar.lbl_text.text().endswith("px")

        assert fp.morph_checkboxes["area"].text() == "Area (px²)"
        assert fp.morph_checkboxes["perimeter"].text() == "Perimeter (px)"
        assert fp.morph_checkboxes["major_axis_length"].text() == "Major Axis Length (px)"
        assert fp.morph_checkboxes["minor_axis_length"].text() == "Minor Axis Length (px)"
        assert fp.morph_checkboxes["equivalent_diameter_area"].text() == "Equivalent Diameter (px)"

        assert step0.lbl_cp_diam.text() == "Diam (px):"
        assert step0.lbl_dilate.text() == "Radius (px):"
        assert step0.lbl_expand_radius.text() == "Expand (px):"
        assert step0.lbl_min_cell_area.text() == "Min Area (px²):"
        assert step0.lbl_max_cell_area.text() == "Max Area (px²):"
        assert grp0.lbl_fallback_dilate.text() == "Radius (px):"

        assert ap.lbl_min_area.text() == "Min Area (px²):"
        assert dp.spin_manual_cyto_radius.suffix() == " px"
        assert studio.spin_manual_cyto_radius.suffix() == " px"
        assert studio.table_model_summary.horizontalHeaderItem(2).text() == "Median Area (px²)"
        raw_med_px = float(studio.table_model_summary.item(0, 2).text())
        assert raw_med_px > 0.0
        ax_comp_px = studio.fig_hotspot.axes[0]
        assert ax_comp_px.get_xlabel() == "Patch X (px)"
        assert ax_comp_px.get_ylabel() == "Patch Y (px)"

        assert pp.spin_stellar_dist.suffix() == " px"
        assert "Uncalibrated (px)" in az.lbl_summary.text()
        assert [den.combo_unit.itemText(i) for i in range(den.combo_unit.count())] == [
            label for label, _ in UNCALIBRATED_UNIT_CHOICES
        ]
        assert "cells/10^6 px²" in [
            den.combo_unit.itemText(i) for i in range(den.combo_unit.count())
        ]
        assert inter.spin_radius.suffix() == " px"
        assert inter.lbl_radius.text() == "Radius (px):"
        assert inter.lbl_max_edge.text() == "Max Edge (px):"
        assert nb.combo_mw_mode.itemText(1) == "Radius (px)"
        assert nb.lbl_mw_radius.text() == "Radius (px):"
        assert nb.spin_mw_radius.suffix() == " px"
        assert nb.combo_lda_window.itemText(0) == "Radius (px)"
        assert nb.lbl_lda_radius.text() == "Radius (px):"
        assert nb.spin_lda_radius.suffix() == " px"

        # Uncalibrated baseline area & feature extraction
        base_viable_px = float(ctrl.state.areas_map["Sample_U"])
        df_feat_px = extract_cell_features(
            nuc_a,
            img,
            markers,
            scale_factor=1.0,
            cytoplasm_mask=cyto_a,
            calibrated=False,
        )
        assert df_feat_px.attrs["length_unit"] == "px"
        assert df_feat_px.attrs["area_unit"] == "px²"

        # ------------------------------------------------------------------
        # Phase B: Calibrate to 0.5 um/px
        # ------------------------------------------------------------------
        cw.spin_scale.setValue(0.5)
        qapp.processEvents()

        assert ctrl.state.scale_calibrated is True
        assert ctrl.state.scale_factor == pytest.approx(0.5)
        assert ctrl.state.length_unit() == "µm"
        assert ctrl.state.area_unit() == "µm²"
        assert cw.is_scale_calibrated() is True
        assert cw.btn_reset_scale_px.isEnabled() is True
        assert cw.lbl_scale_unit_mode.text() == "Unit: µm"
        assert cw.custom_scale_bar.lbl_text.text().endswith("µm")

        # Pipeline Builder rescales UI while preserving exact integer pixel params
        assert step0.lbl_cp_diam.text() == "Diam (µm):"
        assert step0.lbl_min_cell_area.text() == "Min Area (µm²):"
        assert step0.lbl_expand_radius.text() == "Expand (µm):"
        assert step0.lbl_dilate.text() == "Radius (µm):"
        assert step0.spin_cp_diam.value() == pytest.approx(10.0)
        assert step0.spin_min_cell_area.value() == pytest.approx(25.0)
        assert step0.spin_expand_radius.value() == pytest.approx(2.0)
        assert step0.spin_is_pixel_size.value() == pytest.approx(0.5)
        step0.combo_method.setCurrentText("Cellpose")
        step_cfg = step0.get_step_config(markers)
        assert step_cfg.params["diameter"] == 20
        assert step_cfg.params["min_cell_area"] == 100
        assert step_cfg.params["expand_radius"] == 4

        # ArtifactQCPanelWidget
        assert ap.lbl_min_area.text() == "Min Area (µm²):"
        assert ap.spin_min_area.value() == pytest.approx(50.0)
        assert ap.get_prediction_config()["min_area_px"] == 200

        # DisagreementPanel & SegmentationStudioDialog
        assert dp.spin_manual_cyto_radius.suffix() == " µm"
        assert dp.spin_manual_cyto_radius.value() == pytest.approx(3.0)
        assert studio.spin_manual_cyto_radius.suffix() == " µm"
        assert studio.spin_manual_cyto_radius.value() == pytest.approx(3.0)
        assert studio.table_model_summary.horizontalHeaderItem(2).text() == "Median Area (µm²)"
        med_area_um2 = float(studio.table_model_summary.item(0, 2).text())
        assert med_area_um2 == pytest.approx(raw_med_px * 0.25, abs=0.15)
        ax_comp_um = studio.fig_hotspot.axes[0]
        assert ax_comp_um.get_xlabel() == "Patch X (µm)"
        assert ax_comp_um.get_ylabel() == "Patch Y (µm)"
        assert isinstance(ax_comp_um.xaxis.get_major_formatter(), FuncFormatter)
        assert ax_comp_um.xaxis.get_major_formatter()(20.0, 0) == "10"
        manual_radii: List[int] = []
        dp.hotspotManualPolygonsRequested.connect(
            lambda _polys, rad, _adv: manual_radii.append(int(rad))
        )
        dp._manual_drawer.completed_polys = [
            np.array([[10.0, 10.0], [10.0, 20.0], [20.0, 20.0]], dtype=float)
        ]
        dp._on_commit_manual_cells_clicked()
        assert manual_radii == [6]
        dp._manual_drawer.clear_draft()

        # FeaturePanel & extract_cell_features & BoundaryService
        assert fp.morph_checkboxes["area"].text() == "Area (µm²)"
        assert fp.morph_checkboxes["perimeter"].text() == "Perimeter (µm)"
        df_feat_um = extract_cell_features(
            nuc_a,
            img,
            markers,
            scale_factor=0.5,
            cytoplasm_mask=cyto_a,
            calibrated=True,
        )
        assert df_feat_um.attrs["length_unit"] == "µm"
        assert df_feat_um.attrs["area_unit"] == "µm²"
        assert df_feat_um["area"].iloc[0] == pytest.approx(df_feat_px["area"].iloc[0] * 0.25)
        assert df_feat_um["perimeter"].iloc[0] == pytest.approx(
            df_feat_px["perimeter"].iloc[0] * 0.5
        )
        assert ctrl.state.areas_map["Sample_U"] == pytest.approx(base_viable_px * 0.25)

        # PhenotyperPanelWidget STELLAR distance converts 25.0 um -> 50.0 px on run
        assert pp.spin_stellar_dist.suffix() == " µm"
        assert pp.spin_stellar_dist.value() == pytest.approx(25.0)
        stellar_captured: Dict[str, Any] = {}

        class _FakeSTELLAR:
            def __init__(self, **kwargs):
                stellar_captured.update(kwargs)

            def fit_predict(self, train_df, target_df, **_kwargs):
                n = len(target_df)
                return types.SimpleNamespace(
                    labels=pd.Series(["Tumor"] * n, index=target_df.index),
                    confidence=pd.Series(np.full(n, 0.9), index=target_df.index),
                    is_novel=pd.Series(np.zeros(n, dtype=bool), index=target_df.index),
                )

        fake_stellar_mod = types.ModuleType("iris_phenotyper.stellar")
        fake_stellar_mod.STELLARPhenotyper = _FakeSTELLAR
        monkeypatch.setitem(__import__("sys").modules, "iris_phenotyper.stellar", fake_stellar_mod)
        pp.combo_stellar_ref_col.setCurrentText("cell_type")
        pp._run_stellar()
        _pump_until(
            qapp,
            lambda: (
                "distance_thres" in stellar_captured
                and len(ctrl._active_workers) == 0
                and pp.btn_run_stellar.isEnabled()
            ),
        )
        assert stellar_captured["distance_thres"] == pytest.approx(50.0)

        # Analyzer & sub-widgets
        assert "0.5000 µm/px" in az.lbl_summary.text()
        assert [den.combo_unit.itemText(i) for i in range(den.combo_unit.count())] == [
            label for label, _ in CALIBRATED_UNIT_CHOICES
        ]
        den.set_rois(
            [
                types.SimpleNamespace(
                    name="ROI_U",
                    sample="Sample_U",
                    inclusion_polygons=[np.array([[0.0, 0.0], [0.0, 100.0], [100.0, 100.0], [100.0, 0.0]])],
                    exclusion_polygons=[],
                    microns_per_pixel=0.5,
                )
            ]
        )
        assert "mm²" in den.lbl_roi_status.text()
        den_res = den.compute_density()
        assert den_res is not None
        assert inter.spin_radius.suffix() == " µm"
        assert inter.spin_radius.value() == pytest.approx(25.0)
        assert inter.spin_max_edge.value() == pytest.approx(20.0)
        assert inter.lbl_radius.text() == "Radius (µm):"
        assert inter._current_graph_kwargs()["microns_per_pixel"] == pytest.approx(0.5)
        assert nb.spin_mw_radius.value() == pytest.approx(25.0)
        assert nb.spin_lda_radius.value() == pytest.approx(25.0)
        assert nb.combo_mw_mode.itemText(1) == "Radius (µm)"
        assert nb.combo_lda_window.itemText(0) == "Radius (µm)"

        # ------------------------------------------------------------------
        # Phase C: Setting spin_scale = 1.0000 while calibrated keeps um/um^2!
        # ------------------------------------------------------------------
        cw.spin_scale.setValue(1.0)
        qapp.processEvents()
        assert ctrl.state.scale_calibrated is True
        assert ctrl.state.scale_factor == pytest.approx(1.0)
        assert ctrl.state.length_unit() == "µm"
        assert ctrl.state.area_unit() == "µm²"
        assert cw.is_scale_calibrated() is True
        assert cw.btn_reset_scale_px.isEnabled() is True
        assert cw.custom_scale_bar.lbl_text.text().endswith("µm")
        assert fp.morph_checkboxes["area"].text() == "Area (µm²)"
        assert step0.lbl_cp_diam.text() == "Diam (µm):"
        assert step0.spin_cp_diam.value() == pytest.approx(20.0)
        assert ap.lbl_min_area.text() == "Min Area (µm²):"
        assert ap.spin_min_area.value() == pytest.approx(200.0)
        assert studio.table_model_summary.horizontalHeaderItem(2).text() == "Median Area (µm²)"
        assert studio.fig_hotspot.axes[0].get_xlabel() == "Patch X (µm)"
        assert pp.spin_stellar_dist.suffix() == " µm"
        assert "1.0000 µm/px" in az.lbl_summary.text()
        assert "mm²" in den.lbl_roi_status.text()
        assert ctrl.state.areas_map["Sample_U"] == pytest.approx(base_viable_px)
        _, viable_txt_1um, _ = compute_viable_tissue_area(
            verts, (h, w), exclusion_mask=excl, scale_factor=1.0, calibrated=True
        )
        assert viable_txt_1um.endswith("µm²")
        df_feat_1um = extract_cell_features(
            nuc_a, img, markers, scale_factor=1.0, calibrated=True
        )
        assert df_feat_1um.attrs["area_unit"] == "µm²"

        # Restore to 0.5 before Reset to px check
        cw.spin_scale.setValue(0.5)
        qapp.processEvents()

        # ------------------------------------------------------------------
        # Phase D: Click Reset to px -> entire platform reverts cleanly to px
        # ------------------------------------------------------------------
        cw.btn_reset_scale_px.click()
        qapp.processEvents()

        assert cw.spin_scale.value() == pytest.approx(1.0)
        assert ctrl.state.scale_calibrated is False
        assert cw.is_scale_calibrated() is False
        assert cw.btn_reset_scale_px.isEnabled() is False
        assert cw.lbl_scale_unit_mode.text() == "Unit: px"
        assert cw.custom_scale_bar.lbl_text.text().endswith("px")
        assert fp.morph_checkboxes["area"].text() == "Area (px²)"
        assert fp.morph_checkboxes["perimeter"].text() == "Perimeter (px)"
        assert step0.lbl_cp_diam.text() == "Diam (px):"
        assert step0.spin_cp_diam.value() == pytest.approx(20.0)
        assert step0.spin_min_cell_area.value() == pytest.approx(100.0)
        assert ap.lbl_min_area.text() == "Min Area (px²):"
        assert ap.spin_min_area.value() == pytest.approx(200.0)
        assert dp.spin_manual_cyto_radius.suffix() == " px"
        assert dp.spin_manual_cyto_radius.value() == pytest.approx(6.0)
        assert studio.spin_manual_cyto_radius.suffix() == " px"
        assert studio.spin_manual_cyto_radius.value() == pytest.approx(6.0)
        assert studio.table_model_summary.horizontalHeaderItem(2).text() == "Median Area (px²)"
        assert float(studio.table_model_summary.item(0, 2).text()) == pytest.approx(
            raw_med_px, abs=0.15
        )
        assert studio.fig_hotspot.axes[0].get_xlabel() == "Patch X (px)"
        assert pp.spin_stellar_dist.suffix() == " px"
        assert pp.spin_stellar_dist.value() == pytest.approx(50.0)
        assert "Uncalibrated (px)" in az.lbl_summary.text()
        assert [den.combo_unit.itemText(i) for i in range(den.combo_unit.count())] == [
            label for label, _ in UNCALIBRATED_UNIT_CHOICES
        ]
        assert "px²" in den.lbl_roi_status.text()
        assert inter.spin_radius.suffix() == " px"
        assert inter.spin_radius.value() == pytest.approx(50.0)
        assert inter.spin_max_edge.value() == pytest.approx(40.0)
        assert inter.lbl_radius.text() == "Radius (px):"
        assert inter.lbl_max_edge.text() == "Max Edge (px):"
        assert nb.spin_mw_radius.value() == pytest.approx(50.0)
        assert nb.spin_lda_radius.value() == pytest.approx(50.0)
        assert nb.lbl_mw_radius.text() == "Radius (px):"
        assert nb.lbl_lda_radius.text() == "Radius (px):"
        assert nb.combo_mw_mode.itemText(1) == "Radius (px)"
        assert nb.combo_lda_window.itemText(0) == "Radius (px)"
        assert ctrl.state.areas_map["Sample_U"] == pytest.approx(base_viable_px)

        # ------------------------------------------------------------------
        # Phase E: Session save/load round-trip preserves (scale_factor, scale_calibrated)
        # ------------------------------------------------------------------
        cw.spin_scale.setValue(0.5)
        qapp.processEvents()
        sess_cal = tmp_path / "r10_cal_session.json"
        monkeypatch.setattr(
            QFileDialog,
            "getSaveFileName",
            staticmethod(lambda *a, **k: (str(sess_cal), "JSON (*.json)")),
        )
        ctrl._save_session()

        cw.btn_reset_scale_px.click()
        qapp.processEvents()
        assert ctrl.state.scale_calibrated is False

        ctrl._load_session(sess_cal)
        qapp.processEvents()
        assert ctrl.state.scale_calibrated is True
        assert ctrl.state.scale_factor == pytest.approx(0.5)
        assert cw.is_scale_calibrated() is True
        assert cw.spin_scale.value() == pytest.approx(0.5)
        assert fp.morph_checkboxes["area"].text() == "Area (µm²)"
        assert "0.5000 µm/px" in az.lbl_summary.text()

        # Round-trip uncalibrated state as well
        cw.btn_reset_scale_px.click()
        qapp.processEvents()
        sess_px = tmp_path / "r10_px_session.json"
        monkeypatch.setattr(
            QFileDialog,
            "getSaveFileName",
            staticmethod(lambda *a, **k: (str(sess_px), "JSON (*.json)")),
        )
        ctrl._save_session()

        cw.spin_scale.setValue(0.5)
        qapp.processEvents()
        assert ctrl.state.scale_calibrated is True

        ctrl._load_session(sess_px)
        qapp.processEvents()
        assert ctrl.state.scale_calibrated is False
        assert ctrl.state.scale_factor == pytest.approx(1.0)
        assert cw.is_scale_calibrated() is False
        assert fp.morph_checkboxes["area"].text() == "Area (px²)"
        assert "Uncalibrated (px)" in az.lbl_summary.text()
    finally:
        _close_controller(ctrl, qapp)


# ---------------------------------------------------------------------------
# Item 5: Static AST Headless Purity, Zero Emojis, Zero QGroupBox Titles & QSS
# ---------------------------------------------------------------------------


def test_round10_static_hygiene_ast_emojis_qgroupbox_and_qss(qapp):
    """Verify headless AST purity, zero emojis, zero non-empty QGroupBox titles, and zero QSS errors."""
    repo_root = pathlib.Path(__file__).resolve().parents[1]

    # 1. Headless AST check
    headless_globs = [
        *sorted((repo_root / "src" / "iris_viewer" / "engine").glob("*.py")),
        *sorted((repo_root / "src" / "iris_viewer" / "io").glob("*.py")),
        repo_root / "src" / "iris_viewer" / "core" / "state.py",
        *sorted((repo_root / "src" / "iris_analyzer").glob("*.py")),
    ]
    bad_imports: List[str] = []
    for fpath in headless_globs:
        tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=str(fpath))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if any(tok in alias.name.lower() for tok in ("qtpy", "pyqt", "pyside", "napari")):
                        bad_imports.append(f"{fpath.relative_to(repo_root)}:{alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if any(tok in node.module.lower() for tok in ("qtpy", "pyqt", "pyside", "napari")):
                    bad_imports.append(f"{fpath.relative_to(repo_root)}:{node.module}")
    assert bad_imports == []

    # 2. Zero-emoji scan across src/ and tests/
    emoji_re = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")
    emoji_hits: List[str] = []
    for root_dir in (repo_root / "src", repo_root / "tests"):
        for fpath in sorted(root_dir.rglob("*.py")):
            if emoji_re.search(fpath.read_text(encoding="utf-8")):
                emoji_hits.append(str(fpath.relative_to(repo_root)))
    assert emoji_hits == []

    # 3. Zero QSS warnings + zero non-empty QGroupBox titles on Round 10 widgets
    qss_warnings: List[str] = []

    def _msg_handler(mode, _ctx, message):
        if mode in (QtMsgType.QtWarningMsg, QtMsgType.QtCriticalMsg):
            lower = str(message).lower()
            if "could not parse stylesheet" in lower or "stylesheet" in lower:
                qss_warnings.append(str(message))

    prev_handler = qInstallMessageHandler(_msg_handler)
    created = []
    try:
        for cls in (
            ImageControlWidget,
            SegmentationPanelWidget,
            FeaturePanelWidget,
            ArtifactQCPanelWidget,
            PhenotyperPanelWidget,
            IrisAnalyzerPanelWidget,
        ):
            w = cls()
            created.append(w)
            w.show()
            qapp.processEvents()
            for box in w.findChildren(QGroupBox):
                assert box.title() == "", f"Non-empty QGroupBox title in {cls.__name__}: {box.title()!r}"
            for btn in w.findChildren(QPushButton):
                if isinstance(w, ImageControlWidget):
                    assert "..." not in btn.text() and "\u2026" not in btn.text()
    finally:
        for w in created:
            w.close()
        qapp.processEvents()
        qInstallMessageHandler(prev_handler)

    assert qss_warnings == []
