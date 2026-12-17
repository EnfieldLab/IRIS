"""Tests for Legend layer removal UI, controller state sync, and companion mask deduplication."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, List, Sequence

import napari
import numpy as np
import pandas as pd
import tifffile
from qtpy.QtCore import QPoint, Qt
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QFileDialog, QLabel, QMessageBox, QPushButton

from iris_viewer.app.controller import ViewerController
from iris_viewer.app.services.review_service import FINAL_CURATED_MASK_NAME
from iris_viewer.core.layers import (
    hex_to_rgba_tuple,
    refresh_consolidated_centroid_layer,
    update_phenotype_labels_colormap,
)
from iris_viewer.engine.disagreement import compute_model_disagreement
from iris_viewer.engine.pipeline import SegmentationSequence, SegmentationStep
from iris_viewer.engine.segmentation.base import SegmentationBackend
from iris_viewer.io.mask_store import (
    discover_saved_masks_in_directory,
    get_default_mask_root,
    load_existing_mask,
    save_pipeline_mask_for_sample,
)
from iris_viewer.widgets.canvas_legend import CanvasLegendOverlay
from iris_viewer.widgets.legend import (
    ViewerLegendRow,
    ViewerLegendWidget,
    _ChannelGroupDialog,
    _is_roi_preview_target,
)


def _pump_until(qapp: Any, predicate: Any, timeout_s: float = 20.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        qapp.processEvents()
        if predicate():
            return
        time.sleep(0.02)
    qapp.processEvents()
    assert predicate(), f"Timed out after {timeout_s}s waiting for condition"


def _close_controller(ctrl: ViewerController, qapp: Any) -> None:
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


def _write_ome_sample(
    img_path: Path,
    img: np.ndarray,
    markers: Sequence[str],
    pixel_size_um: float = 0.5,
) -> None:
    tifffile.imwrite(
        str(img_path),
        img,
        ome=True,
        photometric="minisblack",
        metadata={
            "axes": "CYX",
            "Channel": {"Name": list(markers)},
            "Pixels": {
                "PhysicalSizeX": pixel_size_um,
                "PhysicalSizeXUnit": "um",
                "PhysicalSizeY": pixel_size_um,
                "PhysicalSizeYUnit": "um",
            },
        },
    )


def _make_sample_image_and_masks(shape: tuple[int, int] = (64, 64)) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = shape
    rng = np.random.default_rng(7)
    img = rng.integers(5, 25, size=(3, h, w), dtype=np.uint16)
    nuc = np.zeros((h, w), dtype=np.int32)
    cyto = np.zeros((h, w), dtype=np.int32)
    coords = [(12, 12), (12, 36), (36, 12), (36, 36)]
    for cid, (cy, cx) in enumerate(coords, start=1):
        nuc[cy - 3 : cy + 3, cx - 3 : cx + 3] = cid
        cyto[cy - 6 : cy + 6, cx - 6 : cx + 6] = cid
        img[0, cy - 3 : cy + 3, cx - 3 : cx + 3] = 220
        img[1, cy - 6 : cy + 6, cx - 6 : cx + 6] = 180
    return img, nuc, cyto


def _find_tier1_row(legend: ViewerLegendWidget, name: str) -> ViewerLegendRow:
    for r in legend.seg_rows:
        if r.name == name:
            return r
    raise AssertionError(f"Missing Tier 1 seg row: {name}")


def _add_seg_labels(
    viewer: Any,
    data: np.ndarray,
    *,
    name: str,
    base_name: str,
    sample_name: str | None = None,
) -> Any:
    meta: dict[str, Any] = {"base_name": base_name, "layer_type": "segmentation"}
    if sample_name:
        meta["sample_name"] = sample_name
    return viewer.add_labels(data, name=name, metadata=meta)


def test_legend_removal_protections_and_row_button_semantics(qapp: Any) -> None:
    """Verify protected categories disallow removal while trial/overlay rows expose x button & click exclusion."""
    viewer = napari.Viewer(show=False)
    legend = ViewerLegendWidget(viewer)
    try:
        legend.show()
        legend.resize(320, 680)
        qapp.processEvents()

        blank = np.zeros((16, 16), dtype=np.uint8)
        labels = np.zeros((16, 16), dtype=np.int32)
        labels[2:6, 2:6] = 1

        # Protected: Channel
        ch_lyr = viewer.add_image(
            blank,
            name="DAPI",
            metadata={"layer_type": "channel", "marker": "DAPI"},
        )
        legend.add_channel_row(ch_lyr, "DAPI", "#FFFFFF")
        assert len(legend.channel_rows) == 1
        ch_row = legend.channel_rows[0]
        assert ch_row.removable is False
        assert ch_row.btn_remove is None

        # Protected: Sample Bounds (Tier 1 & Tier 2)
        bnd_lyr = viewer.add_shapes(
            [np.array([[0, 0], [0, 15], [15, 15], [15, 0]], dtype=float)],
            name="Bounds - S1",
            metadata={"layer_type": "bounds", "sample_name": "S1", "base_name": "Bounds"},
        )
        legend.add_segmentation_row(bnd_lyr, "Bounds - S1", "#888888", layer_type="bounds")
        bnd_row = _find_tier1_row(legend, "Sample Bounds")
        assert bnd_row.removable is False
        assert bnd_row.btn_remove is None
        sg1 = legend.sample_group_widgets["S1"]
        sg1.set_expanded(True)
        qapp.processEvents()
        bnd_child = sg1.child_rows["Bounds"]
        assert bnd_child.removable is False
        assert bnd_child.btn_remove is None

        # Universal inline x on Phenotypes category sub-rows
        pheno_lyr = viewer.add_points(np.array([[4.0, 4.0]]), name="Phenotypes")
        legend.add_ref_ct_row(pheno_lyr, "CD8+ T", "#00CC66")
        assert legend.ref_ct_rows[0].removable is True
        assert (
            legend.ref_ct_rows[0].btn_remove is not None
            and legend.ref_ct_rows[0].btn_remove.text() == "\u00d7"
        )

        # Universal inline x on Disagreement QC virtual method rows
        hm_lyr = viewer.add_image(
            blank.astype(np.float32),
            name="Disagreement Heatmap",
            metadata={"layer_type": "disagreement"},
        )
        legend.add_disagreement_row(hm_lyr, "Disagreement Heatmap", "#FF4444", layer_type="disagreement")
        legend.sync_disagreement_method_rows(hm_lyr, {"StarDist": "#FFAA00"})
        assert legend.disagreement_rows[0].removable is True
        assert isinstance(legend.disagreement_rows[0].btn_remove, QPushButton)
        assert legend.disagreement_method_rows[0].removable is True
        assert (
            legend.disagreement_method_rows[0].btn_remove is not None
            and legend.disagreement_method_rows[0].btn_remove.text() == "\u00d7"
        )

        # Universal inline x on discrete AND continuous Neighborhoods rows
        cn_lyr = viewer.add_labels(labels, name="Neighborhoods")
        legend.add_cn_row(cn_lyr, "CN-0", "#3366FF", layer_type="niche", cn_id=0)
        lda_lyr = viewer.add_image(blank, name="Spatial-LDA Topic 1", metadata={"_iris_overlay": True})
        legend.add_cn_row(lda_lyr, "Spatial-LDA Topic 1", "#44AAFF", layer_type="spatial_overlay", cn_id=None)
        cn_disc = next(r for r in legend.cn_rows if r.name == "CN-0")
        cn_cont = next(r for r in legend.cn_rows if r.name == "Spatial-LDA Topic 1")
        assert cn_disc.removable is True
        assert cn_disc.btn_remove is not None and cn_disc.btn_remove.text() == "\u00d7"
        assert cn_cont.removable is True
        assert cn_cont.btn_remove is not None and cn_cont.btn_remove.text() == "\u00d7"

        # Removable rows: masks, ROI previews, Final Curated Mask, Boundary, Artifact QC, Density, custom layers, Spatial Overlays
        seg_lyr = _add_seg_labels(
            viewer,
            labels,
            name="StarDist Nuclear Mask - S1",
            base_name="StarDist Nuclear Mask",
            sample_name="S1",
        )
        legend.add_segmentation_row(seg_lyr, "StarDist Nuclear Mask - S1", "#44BBFF", layer_type="labels")

        cyto_lyr = _add_seg_labels(
            viewer,
            labels,
            name="StarDist Cyto Mask - S2",
            base_name="StarDist Cyto Mask",
            sample_name="S2",
        )
        legend.add_segmentation_row(cyto_lyr, "StarDist Cyto Mask - S2", "#FF66AA", layer_type="labels")
        # S2 stays collapsed before materializing -> verify _pending_specs carries removable=True
        assert legend.sample_group_widgets["S2"]._pending_specs["StarDist Cyto Mask"]["removable"] is True
        legend.sample_group_widgets["S2"].set_expanded(True)

        roi_prev_lyr = viewer.add_shapes(
            [np.array([[1, 1], [1, 8], [8, 8], [8, 1]], dtype=float)],
            name="Segmentation Preview ROI",
            metadata={"layer_type": "roi_preview"},
        )
        legend.add_segmentation_row(roi_prev_lyr, "Segmentation Preview ROI", "#FFCC00", layer_type="roi_preview")

        curation_roi_lyr = viewer.add_shapes(
            [np.array([[2, 2], [2, 6], [6, 6], [6, 2]], dtype=float)],
            name="Curation Selection ROI",
        )
        legend.add_segmentation_row(curation_roi_lyr, "Curation Selection ROI", "#FFDD55", layer_type="shapes")

        curated_lyr = _add_seg_labels(
            viewer,
            labels,
            name=f"{FINAL_CURATED_MASK_NAME} Nuclear Mask",
            base_name=f"{FINAL_CURATED_MASK_NAME} Nuclear Mask",
            sample_name="S1",
        )
        legend.add_segmentation_row(curated_lyr, f"{FINAL_CURATED_MASK_NAME} Nuclear Mask", "#22DD88", layer_type="labels")

        tb_lyr = viewer.add_shapes(
            [np.array([[1, 1], [1, 14], [14, 14], [14, 1]], dtype=float)],
            name="Boundary - S1",
            metadata={"layer_type": "tissue_boundary", "sample_name": "S1"},
        )
        legend.add_segmentation_row(tb_lyr, "Boundary - S1", "#33CC77", layer_type="tissue_boundary")

        aqc_lyr = viewer.add_labels(
            labels,
            name="Artifact Exclusion Mask",
            metadata={"layer_type": "artifact_exclusion"},
        )
        legend.add_segmentation_row(aqc_lyr, "Artifact Exclusion Mask", "#FF5544", layer_type="artifact_exclusion")

        dens_lyr = viewer.add_shapes(
            [np.array([[3, 3], [3, 9], [9, 9], [9, 3]], dtype=float)],
            name="Density Inclusion ROIs",
        )
        legend.add_segmentation_row(dens_lyr, "Density Inclusion ROIs", "#55BBFF", layer_type="shapes")

        custom_pts = viewer.add_points(np.array([[5.0, 5.0]]), name="Custom Landmarks")
        legend.add_segmentation_row(custom_pts, "Custom Landmarks", "#AA88FF", layer_type="points")

        spatial_lyr = viewer.add_image(
            blank.astype(np.float32),
            name="CD8 Spatial Density",
            metadata={"_iris_overlay": True, "layer_type": "spatial_overlay"},
        )
        legend.add_spatial_overlay_row(spatial_lyr, "CD8 Spatial Density", "#44AAFF", layer_type="spatial_overlay")

        expected_removable_tier1 = [
            "StarDist Nuclear Mask",
            "StarDist Cyto Mask",
            "Segmentation Preview ROI",
            "Curation Selection ROI",
            f"{FINAL_CURATED_MASK_NAME} Nuclear Mask",
            "Tissue Boundaries",
            "Artifact Exclusion Mask",
            "Density Inclusion ROIs",
            "Custom Landmarks",
        ]
        for rname in expected_removable_tier1:
            row = _find_tier1_row(legend, rname)
            assert row.removable is True, f"Expected {rname} to be removable"
            assert row.btn_remove is not None
            assert row.btn_remove.text() == "\u00d7"
            assert row.btn_remove.toolTip() == "Remove layer"
            assert row.btn_remove.width() == 18
            assert row.btn_remove.height() == 18

        assert legend.spatial_overlay_rows[0].removable is True
        assert legend.spatial_overlay_rows[0].btn_remove is not None

        # Protected rows never enter multi-selection and always clear existing removable selection even with Ctrl/Shift
        star_for_sel = _find_tier1_row(legend, "StarDist Nuclear Mask")
        legend._on_row_selection_clicked(star_for_sel, Qt.NoModifier)
        assert star_for_sel in legend._selected_removable_rows
        legend._on_row_selection_clicked(ch_row, Qt.ControlModifier)
        assert legend._selected_removable_rows == set()
        legend._on_row_selection_clicked(star_for_sel, Qt.NoModifier)
        legend._on_row_selection_clicked(bnd_row, Qt.ShiftModifier)
        assert legend._selected_removable_rows == set()
        assert ch_row not in legend._selected_removable_rows
        assert bnd_row not in legend._selected_removable_rows

        # Density ROIs are guarded from _is_roi_preview_target even if layer_type='roi_preview'
        assert _is_roi_preview_target(dens_lyr, "Density Inclusion ROIs", "roi_preview") is False
        assert _is_roi_preview_target(None, "Density Exclusion Holes", "roi_preview") is False

        # Clicking btn_remove triggers removeRequested / layersRemoveRequested without triggering layerClicked or layerDoubleClicked
        star_row = _find_tier1_row(legend, "StarDist Nuclear Mask")
        clicked_names: List[str] = []
        dbl_names: List[str] = []
        removed_payloads: List[dict] = []
        star_row.layerClicked.connect(clicked_names.append)
        star_row.layerDoubleClicked.connect(dbl_names.append)
        legend.layersRemoveRequested.connect(removed_payloads.append)
        qapp.processEvents()

        btn_center = star_row.btn_remove.geometry().center()
        QTest.mousePress(star_row, Qt.LeftButton, Qt.NoModifier, btn_center)
        QTest.mouseDClick(star_row, Qt.LeftButton, Qt.NoModifier, btn_center)
        assert clicked_names == []
        assert dbl_names == []

        QTest.mouseClick(star_row.btn_remove, Qt.LeftButton)
        qapp.processEvents()
        assert len(removed_payloads) == 1
        assert seg_lyr in removed_payloads[0]["layers"]

        # on_viewer_layer_removed discards deleted row from _selected_removable_rows
        roi_row = _find_tier1_row(legend, "Segmentation Preview ROI")
        legend._on_row_selection_clicked(roi_row, Qt.NoModifier)
        assert roi_row in legend._selected_removable_rows
        viewer.layers.remove(roi_prev_lyr)
        legend.on_viewer_layer_removed(roi_prev_lyr)
        assert roi_row not in legend._selected_removable_rows
    finally:
        viewer.close()
        qapp.processEvents()


def test_legend_multiselect_delete_shortcut_and_context_menu(qapp: Any) -> None:
    """Verify Ctrl/Shift multi-select, Delete/Backspace shortcut, search-box guard, and row context menu."""
    viewer = napari.Viewer(show=False)
    legend = ViewerLegendWidget(viewer)
    try:
        legend.show()
        legend.resize(340, 620)
        qapp.processEvents()

        lbl_data = np.zeros((16, 16), dtype=np.int32)
        lbl_data[2:6, 2:6] = 1
        l1 = _add_seg_labels(viewer, lbl_data, name="StarDist Nuclear Mask", base_name="StarDist Nuclear Mask")
        l2 = _add_seg_labels(viewer, lbl_data, name="StarDist Cyto Mask", base_name="StarDist Cyto Mask")
        l3 = _add_seg_labels(viewer, lbl_data, name="Cellpose Nuclear Mask", base_name="Cellpose Nuclear Mask")
        l3.visible = False
        legend.add_segmentation_row(l1, "StarDist Nuclear Mask", "#44AAFF")
        legend.add_segmentation_row(l2, "StarDist Cyto Mask", "#66CCFF")
        legend.add_segmentation_row(l3, "Cellpose Nuclear Mask", "#FF8844")
        qapp.processEvents()

        r1 = _find_tier1_row(legend, "StarDist Nuclear Mask")
        r2 = _find_tier1_row(legend, "StarDist Cyto Mask")
        r3 = _find_tier1_row(legend, "Cellpose Nuclear Mask")

        # Shift range selection r1 -> r3 selects r1, r2, r3
        legend._on_row_selection_clicked(r1, Qt.NoModifier)
        assert legend._selected_removable_rows == {r1}
        legend._on_row_selection_clicked(r3, Qt.ShiftModifier)
        assert legend._selected_removable_rows == {r1, r2, r3}
        assert all(r._is_selected_row for r in (r1, r2, r3))

        # Ctrl+click deselects r2 -> leaves {r1, r3}
        legend._on_row_selection_clicked(r2, Qt.ControlModifier)
        assert legend._selected_removable_rows == {r1, r3}
        assert r2._is_selected_row is False

        # Search field focus blocks Delete shortcut
        requests: List[dict] = []
        legend.layersRemoveRequested.connect(requests.append)
        legend.txt_channel_search.show()
        legend.txt_channel_search.setFocus()
        qapp.processEvents()
        QTest.keyClick(legend, Qt.Key_Delete)
        assert requests == []

        # Legend focus + Delete emits selected layers
        legend.setFocus()
        qapp.processEvents()
        QTest.keyClick(legend, Qt.Key_Delete)
        assert len(requests) == 1
        assert requests[-1]["mode"] == "selected"
        assert set(requests[-1]["layers"]) == {l1, l3}

        # Backspace works identically when legend has focus
        QTest.keyClick(legend, Qt.Key_Backspace)
        assert len(requests) == 2
        assert requests[-1]["mode"] == "selected"

        # Context menu actions on pipeline row (Clear Hidden Masks & Previews removed)
        menu = legend._build_removable_row_context_menu(r1)
        texts = [a.text() for a in menu.actions() if not a.isSeparator()]
        assert texts == [
            "Remove Layer",
            'Remove Pipeline "StarDist"',
            "Remove Selected (2)",
        ]

        act_pipe = next(a for a in menu.actions() if a.text() == 'Remove Pipeline "StarDist"')
        act_pipe.trigger()
        assert requests[-1]["mode"] == "pipeline"
        assert requests[-1]["pipelines"] == ["StarDist"]
        assert set(requests[-1]["layers"]) == {l1, l2}
    finally:
        viewer.close()
        qapp.processEvents()


def test_legend_header_remove_menus_seg_and_spatial(qapp: Any) -> None:
    """Verify Segmentation Masks and Spatial Overlays header Remove dropdown menus & deferred specs."""
    viewer = napari.Viewer(show=False)
    legend = ViewerLegendWidget(viewer)
    try:
        lbl = np.zeros((16, 16), dtype=np.int32)
        lbl[2:5, 2:5] = 1
        # Active pipeline = StarDist (S1 nuc visible, S2 cyto hidden & unexpanded pending spec)
        sd_nuc = _add_seg_labels(
            viewer, lbl, name="StarDist Nuclear Mask - S1", base_name="StarDist Nuclear Mask", sample_name="S1"
        )
        sd_cyto_hidden = _add_seg_labels(
            viewer, lbl, name="StarDist Cyto Mask - S2", base_name="StarDist Cyto Mask", sample_name="S2"
        )
        sd_cyto_hidden.visible = False

        # Trial pipeline = Cellpose (nuc visible, cyto hidden)
        cp_nuc = _add_seg_labels(
            viewer, lbl, name="Cellpose Nuclear Mask - S1", base_name="Cellpose Nuclear Mask", sample_name="S1"
        )
        cp_cyto_hidden = _add_seg_labels(
            viewer, lbl, name="Cellpose Cyto Mask - S1", base_name="Cellpose Cyto Mask", sample_name="S1"
        )
        cp_cyto_hidden.visible = False

        # ROI preview (hidden), Bounds (hidden), Boundary (hidden), Artifact QC (hidden)
        roi_prev = viewer.add_shapes(
            [np.array([[1, 1], [1, 6], [6, 6], [6, 1]], dtype=float)],
            name="ROI Preview - Cellpose",
            metadata={"layer_type": "roi_preview", "base_name": "ROI Preview - Cellpose"},
        )
        roi_prev.visible = False
        bnd = viewer.add_shapes(
            [np.array([[0, 0], [0, 15], [15, 15], [15, 0]], dtype=float)],
            name="Bounds - S1",
            metadata={"layer_type": "bounds", "sample_name": "S1", "base_name": "Bounds"},
        )
        bnd.visible = False
        tb = viewer.add_shapes(
            [np.array([[1, 1], [1, 14], [14, 14], [14, 1]], dtype=float)],
            name="Boundary - S1",
            metadata={"layer_type": "tissue_boundary", "sample_name": "S1"},
        )
        tb.visible = False
        aqc = viewer.add_labels(lbl, name="Artifact Exclusion Mask", metadata={"layer_type": "artifact_exclusion"})
        aqc.visible = False

        legend.add_segmentation_row(sd_nuc, "StarDist Nuclear Mask - S1", "#44AAFF")
        legend.add_segmentation_row(sd_cyto_hidden, "StarDist Cyto Mask - S2", "#66CCFF")
        legend.add_segmentation_row(cp_nuc, "Cellpose Nuclear Mask - S1", "#FF8844")
        legend.add_segmentation_row(cp_cyto_hidden, "Cellpose Cyto Mask - S1", "#FFAA66")
        legend.add_segmentation_row(roi_prev, "ROI Preview - Cellpose", "#FFCC00", layer_type="roi_preview")
        legend.add_segmentation_row(bnd, "Bounds - S1", "#888888", layer_type="bounds")
        legend.add_segmentation_row(tb, "Boundary - S1", "#22CC77", layer_type="tissue_boundary")
        legend.add_segmentation_row(aqc, "Artifact Exclusion Mask", "#FF4444", layer_type="artifact_exclusion")
        legend.set_active_layer(sd_nuc)

        # Spatial Overlays (one visible, one hidden)
        sp_vis = viewer.add_image(lbl.astype(np.float32), name="Overlay Vis", metadata={"_iris_overlay": True})
        sp_hid = viewer.add_image(lbl.astype(np.float32), name="Overlay Hidden", metadata={"_iris_overlay": True})
        sp_hid.visible = False
        legend.add_spatial_overlay_row(sp_vis, "Overlay Vis", "#44AAFF", layer_type="spatial_overlay")
        legend.add_spatial_overlay_row(sp_hid, "Overlay Hidden", "#FF66AA", layer_type="spatial_overlay")

        # Dead menu helpers must not exist
        assert not hasattr(legend, "_resolve_active_pipeline_name")
        assert not hasattr(legend, "_collect_keep_only_active_targets")
        assert not hasattr(legend, "_collect_hidden_masks_and_previews")

        dens_inc = viewer.add_shapes(
            [np.array([[2, 2], [2, 8], [8, 8], [8, 2]], dtype=float)],
            name="Density Inclusion ROIs",
        )
        dens_exc = viewer.add_shapes(
            [np.array([[3, 3], [3, 6], [6, 6], [6, 3]], dtype=float)],
            name="Density Exclusion Holes",
        )
        legend.add_segmentation_row(dens_inc, "Density Inclusion ROIs", "#55BBFF", layer_type="shapes")
        legend.add_segmentation_row(dens_exc, "Density Exclusion Holes", "#FF6655", layer_type="shapes")

        qc_hm = viewer.add_image(
            lbl.astype(np.float32),
            name="Disagreement Heatmap",
            metadata={"layer_type": "disagreement"},
        )
        legend.add_disagreement_row(qc_hm, "Disagreement Heatmap", "#FF3B30")
        pheno_pts = viewer.add_points(
            np.array([[4.0, 4.0]]),
            name="Phenotypes",
            metadata={"layer_type": "phenotype"},
        )
        legend.add_ref_ct_row(pheno_pts, "CD8+ T", "#00CC66")
        cn_lbl = viewer.add_labels(
            lbl,
            name="CN Labels",
            metadata={"iris_neighborhood_overlay": True, "niche_colors": {"CN 0": "#3366FF"}},
        )
        legend.add_cn_row(cn_lbl, "CN 0", "#3366FF", layer_type="labels", cn_id=0)

        for btn_attr in (
            "btn_seg_remove_menu",
            "btn_disagreement_remove_menu",
            "btn_ref_ct_remove_menu",
            "btn_cn_remove_menu",
            "btn_spatial_remove_menu",
        ):
            btn = getattr(legend, btn_attr)
            assert btn is not None
            assert btn.text() == "Remove \u25be"

        emitted: List[dict] = []
        legend.layersRemoveRequested.connect(emitted.append)

        seg_menu = legend._build_seg_remove_menu()
        seg_texts = [a.text() for a in seg_menu.actions() if not a.isSeparator()]
        assert seg_texts == [
            "Remove Selected (0)",
            "Remove Pipeline",
            "Clear ROI Previews",
            "Remove All Masks",
        ]
        seg_actions = {a.text(): a for a in seg_menu.actions() if not a.isSeparator()}
        assert seg_actions["Remove Selected (0)"].isEnabled() is False

        pipe_sub = seg_actions["Remove Pipeline"].menu()
        sub_labels = [a.text() for a in pipe_sub.actions()]
        assert "StarDist (Nuclear + Cyto)" in sub_labels
        assert "Cellpose (Nuclear + Cyto)" in sub_labels
        next(a for a in pipe_sub.actions() if a.text() == "Cellpose (Nuclear + Cyto)").trigger()
        assert emitted[-1]["mode"] == "pipeline"
        assert emitted[-1]["pipelines"] == ["Cellpose"]
        assert set(emitted[-1]["layers"]) == {cp_nuc, cp_cyto_hidden}

        seg_actions["Clear ROI Previews"].trigger()
        assert emitted[-1]["mode"] == "clear_roi_previews"
        assert emitted[-1]["layers"] == [roi_prev]
        assert dens_inc not in emitted[-1]["layers"] and dens_exc not in emitted[-1]["layers"]

        seg_actions["Remove All Masks"].trigger()
        assert emitted[-1]["mode"] == "remove_all_masks"
        all_set = set(emitted[-1]["layers"])
        assert {sd_nuc, sd_cyto_hidden, cp_nuc, cp_cyto_hidden, roi_prev}.issubset(all_set)
        assert ("S2", "StarDist Cyto Mask") in emitted[-1]["pending_specs"]
        assert bnd not in all_set and tb not in all_set and aqc not in all_set
        assert dens_inc not in all_set and dens_exc not in all_set

        qc_menu = legend._build_disagreement_remove_menu()
        qc_texts = [a.text() for a in qc_menu.actions() if not a.isSeparator()]
        assert qc_texts == ["Remove Selected (0)", "Clear All QC Overlays"]
        next(a for a in qc_menu.actions() if a.text() == "Clear All QC Overlays").trigger()
        assert emitted[-1]["mode"] == "clear_all_qc"
        assert qc_hm in emitted[-1]["layers"]

        pheno_menu = legend._build_ref_ct_remove_menu()
        pheno_texts = [a.text() for a in pheno_menu.actions() if not a.isSeparator()]
        assert pheno_texts == ["Remove Selected (0)", "Clear All Phenotypes"]
        next(a for a in pheno_menu.actions() if a.text() == "Clear All Phenotypes").trigger()
        assert emitted[-1]["mode"] == "clear_all_phenotypes"
        assert pheno_pts in emitted[-1]["layers"]

        cn_menu = legend._build_cn_remove_menu()
        cn_texts = [a.text() for a in cn_menu.actions() if not a.isSeparator()]
        assert cn_texts == ["Remove Selected (0)", "Clear All Neighborhoods"]
        next(a for a in cn_menu.actions() if a.text() == "Clear All Neighborhoods").trigger()
        assert emitted[-1]["mode"] == "clear_all_cn"
        assert cn_lbl in emitted[-1]["layers"]

        sp_menu = legend._build_spatial_remove_menu()
        sp_texts = [a.text() for a in sp_menu.actions() if not a.isSeparator()]
        assert sp_texts == ["Remove Selected (0)", "Clear All Spatial Overlays"]
        next(a for a in sp_menu.actions() if a.text() == "Clear All Spatial Overlays").trigger()
        assert emitted[-1]["mode"] == "clear_all_overlays"
        assert set(emitted[-1]["layers"]) == {sp_vis, sp_hid}
    finally:
        viewer.close()
        qapp.processEvents()


def test_controller_layer_removal_reconciliation_and_protections(
    qapp: Any,
    tmp_path: Path,
) -> None:
    """Verify ViewerController dock/menubar hooks and full state sync after Legend or direct Napari layer deletion."""
    img, nuc, cyto = _make_sample_image_and_masks((64, 64))
    img_dir = tmp_path / "ctrl_reconcile"
    img_dir.mkdir()
    _write_ome_sample(img_dir / "SampleA_image.tiff", img, ["DAPI", "PanCK", "CD8"])

    saved_sd = save_pipeline_mask_for_sample(img_dir, "SampleA", "StarDist", nuc, cyto)
    saved_cp = save_pipeline_mask_for_sample(img_dir, "SampleA", "Cellpose", nuc, cyto)
    assert saved_sd is not None and saved_cp is not None

    ctrl = ViewerController()
    try:
        expected_docks = {
            "Legend",
            "Control",
            "Canvas",
            "Segmentation",
            "Phenotyper",
            "Expression",
            "Analyzer",
        }
        assert set(ctrl._iris_docks.keys()) == expected_docks
        assert hasattr(ctrl, "iris_menubar")

        ctrl.image_svc.on_load_directory(
            str(img_dir),
            markers_override=["DAPI", "PanCK", "CD8"],
        )
        _pump_until(
            qapp,
            lambda: ctrl.state.raw_image is not None and len(ctrl._active_workers) == 0,
        )

        # Ensure StarDist + Cellpose + Final Curated Mask + ROI Preview + Boundary + Disagreement report + CanvasLegendOverlay are active
        ctrl.control_widget.canvas_legend = CanvasLegendOverlay(ctrl.viewer)
        ctrl.control_widget.canvas_legend.set_visible(True)
        ctrl.state.segmentation_results["StarDist"] = {"nuclear": nuc.copy(), "cytoplasm": cyto.copy()}
        ctrl.state.segmentation_results["Cellpose"] = {"nuclear": nuc.copy(), "cytoplasm": cyto.copy()}
        ctrl.state.segmentation_results[FINAL_CURATED_MASK_NAME] = {"nuclear": nuc.copy(), "cytoplasm": None}
        ctrl.state.batch_results["SampleA"] = {
            "StarDist": {"nuclear": nuc.copy(), "cytoplasm": cyto.copy()},
            "Cellpose": {"nuclear": nuc.copy(), "cytoplasm": cyto.copy()},
        }
        ctrl.state.areas_map["SampleA"] = 123.4
        ctrl.state.preview_roi_bbox = (4, 4, 24, 24)
        ctrl.disagreement_panel.set_final_mask_status("Final Mask: Final Curated Mask (4 cells)", active=True)
        ctrl.state.disagreement_report = compute_model_disagreement(
            {
                "StarDist": {"nuclear": nuc.copy(), "cytoplasm": cyto.copy()},
                "Cellpose": {"nuclear": nuc.copy(), "cytoplasm": cyto.copy()},
            },
            compare_mode="Both",
            reference_method="StarDist",
        )
        ctrl.viewer.add_image(
            np.zeros((64, 64), dtype=np.float32),
            name="Disagreement Heatmap",
            metadata={"layer_type": "disagreement"},
        )
        ctrl.viewer.add_shapes(
            [np.array([[4, 4], [4, 24], [24, 24], [24, 4]], dtype=float)],
            name="Segmentation Preview ROI",
            metadata={"layer_type": "roi_preview"},
        )
        ctrl.viewer.add_shapes(
            [np.array([[2, 2], [2, 60], [60, 60], [60, 2]], dtype=float)],
            name="Boundary - SampleA",
            metadata={"layer_type": "tissue_boundary", "sample_name": "SampleA"},
        )
        bounds_lyr = ctrl.viewer.add_shapes(
            [np.array([[0, 0], [0, 63], [63, 63], [63, 0]], dtype=float)],
            name="Bounds - SampleA",
            metadata={"layer_type": "bounds", "sample_name": "SampleA", "base_name": "Bounds"},
        )

        sd_nuc_lyr = _add_seg_labels(
            ctrl.viewer, nuc, name="StarDist Nuclear Mask", base_name="StarDist Nuclear Mask", sample_name="SampleA"
        )
        sd_cyto_lyr = _add_seg_labels(
            ctrl.viewer, cyto, name="StarDist Cyto Mask", base_name="StarDist Cyto Mask", sample_name="SampleA"
        )
        cp_nuc_lyr = _add_seg_labels(
            ctrl.viewer, nuc, name="Cellpose Nuclear Mask", base_name="Cellpose Nuclear Mask", sample_name="SampleA"
        )
        cp_cyto_lyr = _add_seg_labels(
            ctrl.viewer, cyto, name="Cellpose Cyto Mask", base_name="Cellpose Cyto Mask", sample_name="SampleA"
        )
        curated_lyr = _add_seg_labels(
            ctrl.viewer,
            nuc,
            name=f"{FINAL_CURATED_MASK_NAME} Nuclear Mask",
            base_name=f"{FINAL_CURATED_MASK_NAME} Nuclear Mask",
            sample_name="SampleA",
        )
        ctrl._sync_segmentation_sources()
        qapp.processEvents()

        # 1. Hard guard prevents removing channel or bounds layers even if passed explicitly
        dapi_lyr = ctrl.viewer.layers["DAPI"]
        ctrl._remove_layers_and_sync_state(
            {"layers": [dapi_lyr, bounds_lyr, cp_nuc_lyr, cp_cyto_lyr], "pipelines": ["Cellpose"]}
        )
        qapp.processEvents()
        assert dapi_lyr in ctrl.viewer.layers
        assert bounds_lyr in ctrl.viewer.layers
        assert cp_nuc_lyr not in ctrl.viewer.layers and cp_cyto_lyr not in ctrl.viewer.layers
        assert "Cellpose" not in ctrl.state.segmentation_results
        assert "Cellpose" not in ctrl.state.batch_results.get("SampleA", {})
        assert "Cellpose" not in ctrl.state.saved_mask_index.get("SampleA", {})
        # Disk files MUST never be deleted
        assert saved_cp.is_file()
        # Removing Cellpose invalidated active DisagreementReport & heatmap and refreshed CanvasLegendOverlay
        assert ctrl.state.disagreement_report is None
        assert "Disagreement Heatmap" not in ctrl.viewer.layers
        canvas_texts = [
            lbl.text()
            for lbl in ctrl.control_widget.canvas_legend.findChildren(QLabel)
            if lbl.text()
        ]
        assert not any("Cellpose" in t for t in canvas_texts)

        # 2. Direct viewer.layers.remove on StarDist Cyto clears ONLY cytoplasm compartment
        ctrl.viewer.layers.remove(sd_cyto_lyr)
        qapp.processEvents()
        assert "StarDist" in ctrl.state.segmentation_results
        assert ctrl.state.segmentation_results["StarDist"]["cytoplasm"] is None
        assert ctrl.state.segmentation_results["StarDist"]["nuclear"] is not None

        # 3. Removing Final Curated Mask clears curated state and resets status label
        ctrl._remove_layers_and_sync_state({"layers": [curated_lyr], "pipelines": []})
        qapp.processEvents()
        assert FINAL_CURATED_MASK_NAME not in ctrl.state.segmentation_results
        assert ctrl.state.curated_mask_state is None
        assert ctrl.disagreement_panel.lbl_final_mask_status.text() == "Final Mask: None"

        # 4. Removing ROI preview clears preview_roi_bbox; removing Boundary pops areas_map
        roi_lyr = ctrl.viewer.layers["Segmentation Preview ROI"]
        tb_lyr = ctrl.viewer.layers["Boundary - SampleA"]
        ctrl._remove_layers_and_sync_state({"layers": [roi_lyr, tb_lyr], "pipelines": []})
        qapp.processEvents()
        assert ctrl.state.preview_roi_bbox is None
        assert "SampleA" not in ctrl.state.areas_map

        # 5. Removing last pipeline updates Feature Panel combo_active_mask cleanly even when empty
        assert ctrl.feature_panel.combo_active_mask.count() >= 1
        ctrl.legend_widget.layersRemoveRequested.emit(
            {"layers": [sd_nuc_lyr], "pipelines": ["StarDist"], "pending_specs": [], "mode": "pipeline"}
        )
        qapp.processEvents()
        assert ctrl.state.segmentation_results == {}
        assert ctrl.feature_panel.combo_active_mask.count() == 0
        assert ctrl.state.active_segmentation_method is None
        assert saved_sd.is_file()

        # 6. Multi-sample per-sample masks_map & outer contour cleanup when SampleA masks removed while SampleB retains masks
        ctrl.state.multi_sample_images["SampleA"] = img.copy()
        ctrl.state.multi_sample_images["SampleB"] = img.copy()
        ctrl.state.segmentation_results["StarDist"] = {"nuclear": nuc.copy(), "cytoplasm": cyto.copy()}
        ctrl.state.batch_results["SampleA"] = {"StarDist": {"nuclear": nuc.copy(), "cytoplasm": cyto.copy()}}
        ctrl.state.batch_results["SampleB"] = {"StarDist": {"nuclear": nuc.copy(), "cytoplasm": cyto.copy()}}
        ctrl.state.masks_map["SampleA"] = nuc.copy()
        ctrl.state.masks_map["SampleB"] = nuc.copy()
        sa_lyr = _add_seg_labels(
            ctrl.viewer, nuc, name="StarDist Nuclear Mask - SampleA", base_name="StarDist Nuclear Mask", sample_name="SampleA"
        )
        sb_lyr = _add_seg_labels(
            ctrl.viewer, nuc, name="StarDist Nuclear Mask - SampleB", base_name="StarDist Nuclear Mask", sample_name="SampleB"
        )
        ctrl._refresh_outer_contour_layers()
        qapp.processEvents()
        assert "SampleA" in ctrl.state.masks_map and "SampleB" in ctrl.state.masks_map
        ctrl._remove_layers_and_sync_state({"layers": [sa_lyr], "pipelines": []})
        qapp.processEvents()
        assert "SampleA" not in ctrl.state.masks_map
        assert "SampleB" in ctrl.state.masks_map
        assert sb_lyr in ctrl.viewer.layers
        assert not any(
            getattr(lyr, "name", "") == "Cell Outer Contour - SampleA"
            for lyr in ctrl.viewer.layers
        )
    finally:
        _close_controller(ctrl, qapp)


def test_batch_and_companion_mask_deduplication_and_external_compat(
    qapp: Any,
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """Verify BatchService writes iris_masks/ without <sample>_mask.tiff, skips duplicate companion, keeps external compat."""
    img1, nuc1, cyto1 = _make_sample_image_and_masks((64, 64))
    img2, nuc2, _ = _make_sample_image_and_masks((64, 64))

    class _FastSegBackend(SegmentationBackend):
        name = "FastBatchSeg"
        supports_cytoplasm = False

        def is_available(self) -> bool:
            return True

        def get_default_params(self) -> dict:
            return {}

        def segment(
            self,
            image: Any,
            nuclear_channel: int = 0,
            membrane_channel: Any = None,
            diameter: Any = None,
            **kwargs: Any,
        ) -> dict:
            _ = (image, nuclear_channel, membrane_channel, diameter, kwargs)
            return {"nuclear": nuc1.copy()}

    cohort_dir = tmp_path / "batch_dedup"
    cohort_dir.mkdir()
    _write_ome_sample(cohort_dir / "Sample1_image.tiff", img1, ["DAPI", "PanCK", "CD8"])
    _write_ome_sample(cohort_dir / "Sample2_image.tiff", img2, ["DAPI", "PanCK", "CD8"])

    ctrl = ViewerController()
    try:
        ctrl.image_svc.on_load_directory(
            str(cohort_dir),
            markers_override=["DAPI", "PanCK", "CD8"],
        )
        _pump_until(
            qapp,
            lambda: ctrl.state.raw_image is not None and len(ctrl._active_workers) == 0,
        )

        ctrl.pipeline_service.backends["FastBatchSeg"] = _FastSegBackend()
        fast_seq = SegmentationSequence(
            steps=[SegmentationStep("FastBatchSeg", {"nuclear_channel": 0}, rule="Nuclear (Base)")]
        )
        monkeypatch.setattr(QMessageBox, "information", lambda *_a, **_kw: QMessageBox.Ok)
        monkeypatch.setattr(
            ctrl.batch_svc,
            "_get_pipeline_groups",
            lambda: {"FastBatchSeg": fast_seq},
        )
        ctrl.batch_svc.run_batch_processing()
        _pump_until(
            qapp,
            lambda: set(ctrl.state.batch_results.keys()) == {"Sample1", "Sample2"}
            and len(ctrl._active_workers) == 0,
        )
        qapp.processEvents()

        # Batch processing writes iris_masks/<sample>/ without <sample>_mask.tiff
        for sname in ("Sample1", "Sample2"):
            assert not (cohort_dir / f"{sname}_mask.tiff").exists()
            m_path = cohort_dir / "iris_masks" / sname / "manifest.json"
            assert m_path.is_file()
            manifest = json.loads(m_path.read_text(encoding="utf-8"))
            assert "FastBatchSeg" in manifest.get("pipelines", {})
            assert "companion_mask" not in manifest
            assert (cohort_dir / "iris_masks" / sname / "FastBatchSeg_mask.tiff").is_file()
        discovered_batch = discover_saved_masks_in_directory(cohort_dir)
        assert set(discovered_batch.keys()) == {"Sample1", "Sample2"}
        for sname in ("Sample1", "Sample2"):
            assert list(discovered_batch[sname].keys()) == ["FastBatchSeg"]

        # Switching sample or saving curated mask must NOT write unsolicited companion <sample>_mask.tiff
        ctrl.image_svc.on_sample_selected("Sample2")
        _pump_until(
            qapp,
            lambda: ctrl.state.current_sample_name == "Sample2" and len(ctrl._active_workers) == 0,
        )
        assert not (cohort_dir / "Sample1_mask.tiff").exists()
        assert not (cohort_dir / "Sample2_mask.tiff").exists()

        # Explicit Export Segmentation Mask (_export_mask) remains functional
        explicit_out = tmp_path / "explicit_export_Sample2.tiff"
        monkeypatch.setattr(
            QFileDialog,
            "getSaveFileName",
            lambda *_a, **_kw: (str(explicit_out), "TIFF Image (*.tiff *.tif)"),
        )
        ctrl.state.segmentation_results["FastBatchSeg"] = {"nuclear": nuc2.copy(), "cytoplasm": cyto1.copy()}
        ctrl._sync_segmentation_sources()
        ctrl._export_mask(".tiff")
        assert explicit_out.is_file()
        exported_arr = load_existing_mask(explicit_out)
        assert exported_arr is not None
        assert exported_arr.shape == (2, 64, 64)
    finally:
        _close_controller(ctrl, qapp)

    # Pre-existing companion <sample>_mask.tiff alongside iris_masks/<sample>/ must NOT spawn duplicate "Loaded" mask
    legacy_dir = tmp_path / "legacy_both"
    legacy_dir.mkdir()
    _write_ome_sample(legacy_dir / "CoreL_image.tiff", img1, ["DAPI", "PanCK", "CD8"])
    tifffile.imwrite(str(legacy_dir / "CoreL_mask.tiff"), nuc1.astype(np.uint16))
    save_pipeline_mask_for_sample(get_default_mask_root(legacy_dir), "CoreL", "StarDist", nuc1, None)

    ctrl2 = ViewerController()
    try:
        ctrl2.image_svc.on_load_directory(
            str(legacy_dir),
            markers_override=["DAPI", "PanCK", "CD8"],
        )
        _pump_until(
            qapp,
            lambda: ctrl2.state.raw_image is not None and len(ctrl2._active_workers) == 0,
        )
        qapp.processEvents()
        layer_names = [lyr.name for lyr in ctrl2.viewer.layers]
        assert not any("Loaded" in ln or "Nuclear Segmentation" in ln for ln in layer_names)
        assert not any("Saved Mask" in ln for ln in layer_names)
        assert "Loaded" not in ctrl2.state.segmentation_results
        assert "Saved Mask" not in ctrl2.state.segmentation_results
        assert "StarDist" in ctrl2.state.segmentation_results
    finally:
        _close_controller(ctrl2, qapp)

    # External dataset (IRIS_Test style) with ONLY <sample>_mask.tiff and NO iris_masks/ loads normally
    ext_dir = tmp_path / "external_only"
    ext_dir.mkdir()
    _write_ome_sample(ext_dir / "ExtSample_image.tiff", img2, ["DAPI", "PanCK", "CD8"])
    tifffile.imwrite(str(ext_dir / "ExtSample_mask.tiff"), nuc2.astype(np.uint16))

    ctrl3 = ViewerController()
    try:
        ctrl3.image_svc.on_load_directory(
            str(ext_dir),
            markers_override=["DAPI", "PanCK", "CD8"],
        )
        _pump_until(
            qapp,
            lambda: ctrl3.state.raw_image is not None and len(ctrl3._active_workers) == 0,
        )
        qapp.processEvents()
        assert "Loaded" in ctrl3.state.segmentation_results
        loaded_nuc = ctrl3.state.segmentation_results["Loaded"]["nuclear"]
        assert loaded_nuc is not None
        np.testing.assert_array_equal(loaded_nuc, nuc2)
        ext_loaded = load_existing_mask(ext_dir / "ExtSample_mask.tiff")
        assert ext_loaded is not None
    finally:
        _close_controller(ctrl3, qapp)


def test_reset_cohort_dataset_state_clears_stale_qc_before_scale_emit(
    qapp: Any,
    tmp_path: Path,
) -> None:
    """Verify stale QC/areas/batch state is cleared BEFORE set_scale_calibration(..., emit=True) fires."""
    ctrl = ViewerController()
    try:
        # Seed stale (8, 8) state from an earlier cohort
        ctrl.state.batch_results["OldSample"] = {"StarDist": {"nuclear": np.ones((8, 8), dtype=np.int32)}}
        ctrl.state.areas_map["OldSample"] = 999.0
        ctrl.state.exclusion_masks["OldSample"] = np.ones((8, 8), dtype=bool)
        ctrl.state.artifact_class_maps["OldSample"] = np.ones((8, 8), dtype=np.uint8)
        ctrl.state.annotated_region_masks["OldSample"] = np.ones((8, 8), dtype=np.uint8)
        ctrl.state.artifact_annotations["OldSample"] = {"dummy": 1}

        observed_on_scale_emit: List[dict] = []

        def _on_scale_changed(_factor: float, _calibrated: bool) -> None:
            observed_on_scale_emit.append(
                {
                    "batch_len": len(ctrl.state.batch_results),
                    "areas_len": len(ctrl.state.areas_map),
                    "excl_len": len(ctrl.state.exclusion_masks),
                    "cls_len": len(ctrl.state.artifact_class_maps),
                    "ann_len": len(ctrl.state.annotated_region_masks),
                    "ann_notes_len": len(ctrl.state.artifact_annotations),
                }
            )

        ctrl.control_widget.scaleCalibrationChanged.connect(_on_scale_changed)
        ctrl.control_widget.set_scale_calibration(0.5, True, emit=False)

        next_dir = tmp_path / "next_cohort"
        next_dir.mkdir()
        ctrl.image_svc._reset_cohort_dataset_state(next_dir)

        assert len(observed_on_scale_emit) == 1
        snap = observed_on_scale_emit[0]
        assert snap == {
            "batch_len": 0,
            "areas_len": 0,
            "excl_len": 0,
            "cls_len": 0,
            "ann_len": 0,
            "ann_notes_len": 0,
        }
    finally:
        _close_controller(ctrl, qapp)


def test_single_click_checkbox_row_selection_and_channel_group_dialog(
    qapp: Any,
    tmp_path: Path,
) -> None:
    """Verify full-width _TriStateCheckBox hit-box, userToggled activation, highlight persistence, and _ChannelGroupDialog."""
    img, _nuc, _cyto = _make_sample_image_and_masks((48, 48))
    img_dir = tmp_path / "single_click_ux"
    img_dir.mkdir()
    _write_ome_sample(img_dir / "SampleA_image.tiff", img, ["DAPI", "PanCK", "CD8"])

    ctrl = ViewerController()
    try:
        ctrl.image_svc.on_load_directory(
            str(img_dir),
            markers_override=["DAPI", "PanCK", "CD8"],
        )
        _pump_until(
            qapp,
            lambda: ctrl.state.raw_image is not None and len(ctrl._active_workers) == 0,
        )
        lw = ctrl.legend_widget
        lw.show()
        lw.resize(300, 640)
        qapp.processEvents()

        dapi_lyr = ctrl.viewer.layers["DAPI"]
        panck_lyr = ctrl.viewer.layers["PanCK"]
        cd8_lyr = ctrl.viewer.layers["CD8"]
        panck_lyr.visible = False
        cd8_lyr.visible = False
        qapp.processEvents()

        # 1. Full 18x18 hit-box & userToggled(True) single-click channel activation
        panck_row = next(r for r in lw.channel_rows if r.name == "PanCK")
        assert panck_row.checkbox.width() == 18
        assert panck_row.checkbox.height() == 18
        right_edge_pt = QPoint(16, 9)
        assert panck_row.checkbox.hitButton(right_edge_pt) is True
        assert panck_row.label.cursor().shape() == Qt.PointingHandCursor

        seg_lyr = _add_seg_labels(
            ctrl.viewer,
            np.ones((48, 48), dtype=np.int32),
            name="Trial Nuclear Mask",
            base_name="Trial Nuclear Mask",
            sample_name="SampleA",
        )
        lw.add_segmentation_row(seg_lyr, "Trial Nuclear Mask", "#44AAFF")
        trial_row = _find_tier1_row(lw, "Trial Nuclear Mask")
        lw._on_row_selection_clicked(trial_row, Qt.NoModifier)
        assert trial_row in lw._selected_removable_rows

        ctrl.viewer.layers.selection.active = dapi_lyr
        lw.set_active_layer(dapi_lyr)
        qapp.processEvents()

        # Click right edge of PanCK checkbox -> checks ON, clears removable selection, and selects PanCK in 1 click
        QTest.mouseClick(panck_row.checkbox, Qt.LeftButton, Qt.NoModifier, right_edge_pt)
        qapp.processEvents()
        assert panck_lyr.visible is True
        assert lw._selected_removable_rows == set()
        assert ctrl.viewer.layers.selection.active is panck_lyr
        assert panck_row._is_active_row is True
        assert "border: 1px solid rgba(91, 155, 213, 0.65)" in panck_row.styleSheet()

        # Unchecking PanCK via interactive click does NOT switch active layer away if another layer is active
        ctrl.viewer.layers.selection.active = dapi_lyr
        lw.set_active_layer(dapi_lyr)
        QTest.mouseClick(panck_row.checkbox, Qt.LeftButton, Qt.NoModifier, right_edge_pt)
        qapp.processEvents()
        assert panck_lyr.visible is False
        assert ctrl.viewer.layers.selection.active is dapi_lyr

        # Programmatic setChecked / group master / Show All must NOT emit userToggled or steal active layer
        user_toggles: List[bool] = []
        cd8_row = next(r for r in lw.channel_rows if r.name == "CD8")
        cd8_row.checkbox.userToggled.connect(user_toggles.append)
        cd8_row.checkbox.setChecked(True)
        cd8_row.checkbox.setCheckState(Qt.Unchecked)
        lw._toggle_group(lw.channel_rows, True)
        qapp.processEvents()
        assert user_toggles == []
        assert ctrl.viewer.layers.selection.active is dapi_lyr

        # 2. Active highlight persists across add_channel_row() and _rebuild_channel_panel() (custom groups)
        ctrl.viewer.layers.selection.active = cd8_lyr
        lw.set_active_layer(cd8_lyr)
        lw.create_channel_group("Immune", ["CD8", "DAPI"])
        qapp.processEvents()
        cd8_mirrors = lw._channel_row_mirrors["CD8"]
        assert len(cd8_mirrors) == 2
        assert all(r._is_active_row for r in cd8_mirrors)
        lw.add_channel_row(cd8_lyr, "CD8", "#00FFAA")
        assert all(r._is_active_row for r in lw._channel_row_mirrors["CD8"])

        # 3. Unified single-click row selection across non-channel rows & multi-sample active sample preference
        QTest.mouseClick(trial_row.label, Qt.LeftButton)
        qapp.processEvents()
        assert ctrl.viewer.layers.selection.active is seg_lyr
        assert trial_row._is_active_row is True

        dapi_b = ctrl.viewer.add_image(
            np.zeros((48, 48), dtype=np.uint16),
            name="DAPI - SampleB",
            metadata={"layer_type": "channel", "base_name": "DAPI", "sample_name": "SampleB"},
        )
        lw.add_channel_row(dapi_b, "DAPI", "#0088FF")
        ctrl.state.current_sample_name = "SampleB"
        dapi_mirror = lw._channel_row_mirrors["DAPI"][0]
        QTest.mouseClick(dapi_mirror.label, Qt.LeftButton)
        qapp.processEvents()
        assert ctrl.viewer.layers.selection.active is dapi_b

        # 4. _ChannelGroupDialog strips ItemIsSelectable and toggles on full-row text click without double-toggle
        dlg = _ChannelGroupDialog(
            markers=["DAPI", "PanCK", "CD8"],
            initial_name="Tumor",
            selected_markers=["DAPI"],
        )
        try:
            dlg.show()
            dlg.resize(340, 420)
            qapp.processEvents()
            for idx in range(dlg.list_markers.count()):
                it = dlg.list_markers.item(idx)
                assert not bool(it.flags() & Qt.ItemIsSelectable)
            panck_item = dlg.list_markers.item(1)
            assert panck_item.text() == "PanCK"
            assert panck_item.checkState() == Qt.Unchecked
            item_rect = dlg.list_markers.visualItemRect(panck_item)
            # Click on row text well right of indicator box
            QTest.mouseClick(
                dlg.list_markers.viewport(),
                Qt.LeftButton,
                Qt.NoModifier,
                item_rect.center(),
            )
            qapp.processEvents()
            assert panck_item.checkState() == Qt.Checked
            assert panck_item.isSelected() is False
            # Click on indicator box on left -> toggles back once without double-toggling
            QTest.mouseClick(
                dlg.list_markers.viewport(),
                Qt.LeftButton,
                Qt.NoModifier,
                QPoint(item_rect.left() + 8, item_rect.center().y()),
            )
            qapp.processEvents()
            assert panck_item.checkState() == Qt.Unchecked
        finally:
            dlg.close()
    finally:
        _close_controller(ctrl, qapp)


def test_partial_and_full_inline_removal_across_all_overlays(
    qapp: Any,
    tmp_path: Path,
) -> None:
    """Verify partial + full inline x removal and state sync across Phenotypes, CNs, QC, Artifact QC, Density, and HITL."""
    img, nuc, cyto = _make_sample_image_and_masks((64, 64))
    cp_nuc = np.roll(nuc, shift=2, axis=1)
    img_dir = tmp_path / "universal_inline_remove"
    img_dir.mkdir()
    _write_ome_sample(img_dir / "SampleA_image.tiff", img, ["DAPI", "PanCK", "CD8"])

    ctrl = ViewerController()
    try:
        ctrl.image_svc.on_load_directory(
            str(img_dir),
            markers_override=["DAPI", "PanCK", "CD8"],
        )
        _pump_until(
            qapp,
            lambda: ctrl.state.raw_image is not None and len(ctrl._active_workers) == 0,
        )
        lw = ctrl.legend_widget
        lw.show()
        qapp.processEvents()

        # Seed immutable features_df / master_df to confirm phenotype layer removal never mutates DataFrames
        base_df = pd.DataFrame(
            {
                "Image": ["SampleA", "SampleA"],
                "ObjectNumber": [1, 2],
                "Location_Center_X": [12.0, 36.0],
                "Location_Center_Y": [12.0, 12.0],
                "phenotype": ["CD8+ T", "B cells"],
            }
        )
        ctrl.state.features_df = base_df.copy()
        ctrl.state.master_df = base_df.copy()

        # 1. Shared Phenotypes (consolidated Labels + consolidated Centroids) partial -> full removal
        pheno_meta = {
            "layer_kind": "phenotype_labels",
            "layer_type": "phenotype",
            "id_mode": "direct",
            "cell_to_type": {1: "CD8+ T", 2: "B cells"},
            "type_to_rgba": {
                "CD8+ T": hex_to_rgba_tuple("#00CC66"),
                "B cells": hex_to_rgba_tuple("#3388FF"),
            },
            "phenotype_visible": {"CD8+ T": True, "B cells": True},
        }
        pheno_lbl = ctrl.viewer.add_labels(nuc.copy(), name="Phenotypes", metadata=pheno_meta)
        update_phenotype_labels_colormap(pheno_lbl, sync_visibility=True)

        cent_meta = {
            "layer_type": "centroids",
            "cell_phenotypes": np.array(["CD8+ T", "B cells"], dtype=object),
            "_iris_phenotype_legend": {"CD8+ T": "#00CC66", "B cells": "#3388FF"},
            "phenotype_visible": {"CD8+ T": True, "B cells": True},
        }
        cent_pts = ctrl.viewer.add_points(
            np.array([[12.0, 12.0], [12.0, 36.0]], dtype=float),
            name="Centroids",
            metadata=cent_meta,
        )
        refresh_consolidated_centroid_layer(cent_pts, sync_visibility=True)
        ctrl.state.sample_layers_map.setdefault("SampleA", []).extend([pheno_lbl, cent_pts])
        ctrl.multi_sample_svc._sync_centroid_legend_mode()
        assert lw._centroid_mode_active is True

        lw.add_ref_ct_row(pheno_lbl, "CD8+ T", "#00CC66", layers=[pheno_lbl, cent_pts])
        lw.add_ref_ct_row(pheno_lbl, "B cells", "#3388FF", layers=[pheno_lbl, cent_pts])
        assert len(lw.ref_ct_rows) == 2

        # Partial inline x on "CD8+ T" keeps backing layers, makes CD8+ T transparent, preserves DataFrames
        cd8_ct_row = next(r for r in lw.ref_ct_rows if r.name == "CD8+ T")
        QTest.mouseClick(cd8_ct_row.btn_remove, Qt.LeftButton)
        qapp.processEvents()
        assert "Phenotypes" in ctrl.viewer.layers
        assert "Centroids" in ctrl.viewer.layers
        assert [r.name for r in lw.ref_ct_rows] == ["B cells"]
        assert "CD8+ T" not in pheno_lbl.metadata["type_to_rgba"]
        assert pheno_lbl.metadata["phenotype_visible"]["CD8+ T"] is False
        assert "CD8+ T" not in cent_pts.metadata["_iris_phenotype_legend"]
        assert cent_pts.metadata["phenotype_visible"]["CD8+ T"] is False
        assert float(np.asarray(cent_pts.face_color)[0, 3]) == 0.0
        assert float(np.asarray(cent_pts.face_color)[1, 3]) > 0.0
        pd.testing.assert_frame_equal(ctrl.state.features_df, base_df)
        pd.testing.assert_frame_equal(ctrl.state.master_df, base_df)

        # Full inline x on last category ("B cells") deletes backing layers and turns off centroid spinbox
        b_ct_row = lw.ref_ct_rows[0]
        QTest.mouseClick(b_ct_row.btn_remove, Qt.LeftButton)
        qapp.processEvents()
        assert "Phenotypes" not in ctrl.viewer.layers
        assert "Centroids" not in ctrl.viewer.layers
        assert lw.ref_ct_rows == []
        assert lw._centroid_mode_active is False

        # 2. Discrete & Continuous Cellular Neighborhoods partial -> full removal
        nw = ctrl.analyzer_panel.neighborhoods_widget
        nw._hidden_cn_ids.clear()
        cn_lbl_data = np.zeros((64, 64), dtype=np.int32)
        cn_lbl_data[4:10, 4:10] = 1
        cn_lbl_data[20:26, 20:26] = 2
        cn_disc_meta = {
            "iris_neighborhood_overlay": True,
            "overlay_mode": "Discrete CNs (Moving Window / Leiden)",
            "niche_colors": {"CN 0": "#3366FF", "CN 1": "#FF6633"},
        }
        cn_labels_lyr = ctrl.viewer.add_labels(
            cn_lbl_data,
            name="CN Labels - SampleA",
            metadata={**cn_disc_meta, "base_name": "CN Labels"},
        )
        cn_vor_lyr = ctrl.viewer.add_shapes(
            [np.array([[4, 4], [4, 10], [10, 10], [10, 4]], dtype=float)],
            name="CN Voronoi - SampleA",
            metadata={
                **cn_disc_meta,
                "base_name": "CN Voronoi",
                "iris_neighborhood_voronoi": True,
                "cell_cn_ids": np.array([0], dtype=int),
            },
        )
        cn_pts_lyr = ctrl.viewer.add_points(
            np.array([[7.0, 7.0], [23.0, 23.0]], dtype=float),
            name="CN Centroids - SampleA",
            face_color=np.array([[0.2, 0.4, 1.0, 0.9], [1.0, 0.4, 0.2, 0.9]], dtype=np.float32),
            metadata={
                **cn_disc_meta,
                "base_name": "CN Centroids",
                "iris_neighborhood_points": True,
                "cell_cn_ids": np.array([0, 1], dtype=int),
            },
        )
        lda_cont_lyr = ctrl.viewer.add_image(
            np.zeros((64, 64), dtype=np.float32),
            name="Topic 0 Probability",
            metadata={"iris_neighborhood_overlay": True, "overlay_mode": "Topic Probability"},
        )
        shared_cn = [cn_labels_lyr, cn_vor_lyr, cn_pts_lyr]
        lw.add_cn_row(cn_labels_lyr, "CN 0", "#3366FF", layer_type="labels", layers=shared_cn, cn_id=0)
        lw.add_cn_row(cn_labels_lyr, "CN 1", "#FF6633", layer_type="labels", layers=shared_cn, cn_id=1)
        lw.add_cn_row(lda_cont_lyr, "Topic 0 Probability", "#22CCAA", layer_type="image", cn_id=None)
        assert len(lw.cn_rows) == 3

        # Continuous CN inline x deletes only continuous layer
        cont_row = next(r for r in lw.cn_rows if r.name == "Topic 0 Probability")
        QTest.mouseClick(cont_row.btn_remove, Qt.LeftButton)
        qapp.processEvents()
        assert lda_cont_lyr not in ctrl.viewer.layers
        assert cn_labels_lyr in ctrl.viewer.layers

        # Partial discrete CN inline x on CN 0 keeps discrete CN layers, records _hidden_cn_ids={0}, sets transparent RGBA on cid+1
        cn0_row = next(r for r in lw.cn_rows if r.name == "CN 0")
        QTest.mouseClick(cn0_row.btn_remove, Qt.LeftButton)
        qapp.processEvents()
        assert cn_labels_lyr in ctrl.viewer.layers
        assert cn_vor_lyr in ctrl.viewer.layers
        assert cn_pts_lyr in ctrl.viewer.layers
        assert [r.name for r in lw.cn_rows] == ["CN 1"]
        assert 0 in nw._hidden_cn_ids
        assert tuple(float(x) for x in cn_labels_lyr.colormap.color_dict[1]) == (0.0, 0.0, 0.0, 0.0)
        assert float(np.asarray(cn_pts_lyr.face_color)[0, 3]) == 0.0
        assert float(np.asarray(cn_pts_lyr.face_color)[1, 3]) > 0.0

        # Full discrete CN inline x on last discrete row (CN 1) deletes all discrete CN layers and clears _hidden_cn_ids
        cn1_row = lw.cn_rows[0]
        QTest.mouseClick(cn1_row.btn_remove, Qt.LeftButton)
        qapp.processEvents()
        assert cn_labels_lyr not in ctrl.viewer.layers
        assert cn_vor_lyr not in ctrl.viewer.layers
        assert cn_pts_lyr not in ctrl.viewer.layers
        assert lw.cn_rows == []
        assert nw._hidden_cn_ids == set()

        # 3. Disagreement & QC: Review BBox registration + partial/full Method Comparison Overlay + Clear All QC
        ctrl.state.segmentation_results["StarDist"] = {"nuclear": nuc.copy(), "cytoplasm": cyto.copy()}
        ctrl.state.segmentation_results["Cellpose"] = {"nuclear": cp_nuc.copy(), "cytoplasm": cyto.copy()}
        sd_mask_lyr = _add_seg_labels(
            ctrl.viewer, nuc, name="StarDist Nuclear Mask", base_name="StarDist Nuclear Mask", sample_name="SampleA"
        )
        _add_seg_labels(
            ctrl.viewer, cp_nuc, name="Cellpose Nuclear Mask", base_name="Cellpose Nuclear Mask", sample_name="SampleA"
        )
        ctrl._sync_segmentation_sources()
        ctrl.state.active_segmentation_method = "StarDist"
        ctrl.disagreement_panel.chk_show_heatmap.setChecked(True)
        ctrl.disagreement_panel.chk_show_contours.setChecked(True)
        rep = compute_model_disagreement(
            ctrl.state.segmentation_results,
            compare_mode="Nuclear Masks",
            reference_method="StarDist",
        )
        ctrl.review_svc.render_disagreement_overlays(rep, show_heatmap=True, show_contours=True)
        assert len(lw.disagreement_rows) == 2
        assert len(lw.disagreement_method_rows) == 2
        assert sd_mask_lyr.visible is False

        ctrl.review_svc.next_issue()
        qapp.processEvents()
        assert "Review BBox" in ctrl.viewer.layers
        bbox_row = next(r for r in lw.disagreement_rows if r.name == "Review BBox")
        assert bbox_row.removable is True
        QTest.mouseClick(bbox_row.btn_remove, Qt.LeftButton)
        qapp.processEvents()
        assert "Review BBox" not in ctrl.viewer.layers
        assert not any(r.name == "Review BBox" for r in lw.disagreement_rows)

        # Partial inline x on "StarDist" method row keeps Method Comparison Overlay, records _dismissed_qc_methods, unchecks in panel
        sd_qc_row = next(r for r in lw.disagreement_method_rows if r.name == "StarDist")
        QTest.mouseClick(sd_qc_row.btn_remove, Qt.LeftButton)
        qapp.processEvents()
        assert "Method Comparison Overlay" in ctrl.viewer.layers
        assert "StarDist" in ctrl.review_svc._dismissed_qc_methods
        assert [r.name for r in lw.disagreement_method_rows] == ["Cellpose"]
        assert "StarDist" not in ctrl.disagreement_panel.get_selected_methods()
        assert "StarDist" not in ctrl.viewer.layers["Method Comparison Overlay"].metadata["method_colors"]

        # Full inline x on last method row ("Cellpose") deletes Method Comparison Overlay and unchecks chk_show_contours
        cp_qc_row = lw.disagreement_method_rows[0]
        QTest.mouseClick(cp_qc_row.btn_remove, Qt.LeftButton)
        qapp.processEvents()
        assert "Method Comparison Overlay" not in ctrl.viewer.layers
        assert lw.disagreement_method_rows == []
        assert ctrl.disagreement_panel.chk_show_contours.isChecked() is False

        # Clear All QC Overlays removes remaining Heatmap & Contours, unchecks chk_show_heatmap, and restores filled mask visibility
        qc_clear_menu = lw._build_disagreement_remove_menu()
        next(a for a in qc_clear_menu.actions() if a.text() == "Clear All QC Overlays").trigger()
        qapp.processEvents()
        assert "Disagreement Heatmap" not in ctrl.viewer.layers
        assert "Disagreement Contours" not in ctrl.viewer.layers
        assert ctrl.disagreement_panel.chk_show_heatmap.isChecked() is False
        assert sd_mask_lyr.visible is True

        # New _compute_disagreement clears _dismissed_qc_methods
        ctrl.review_svc._dismissed_qc_methods.add("StarDist")
        ctrl.disagreement_panel.set_method_checked("Cellpose", True, emit=False)
        ctrl._compute_disagreement()
        _pump_until(
            qapp,
            lambda: getattr(ctrl, "_disagreement_worker", None) is None,
        )
        assert ctrl.review_svc._dismissed_qc_methods == set()

        # 4. Artifact QC scratchpad (excluded from Legend) + Annotated Regions + Exclusion Mask + Density ROIs + Spatial Overlays + HITL Selected Cell
        ann_lyr = ctrl._get_or_create_artifact_annotations_layer(focus=True)
        ctrl.state.artifact_annotations["SampleA"] = [{"qc_class": "Fold", "polygon_yx": [[2, 2], [2, 10], [10, 10]]}]
        ann_mask = np.ones((64, 64), dtype=np.uint8)
        ctrl.state.annotated_region_masks["SampleA"] = ann_mask
        ctrl._upsert_annotated_regions_layer("SampleA", ann_mask, default_visible=True)
        excl_mask = np.ones((64, 64), dtype=bool)
        cls_map = np.full((64, 64), 2, dtype=np.uint8)
        ctrl.state.exclusion_masks["SampleA"] = excl_mask
        ctrl.state.artifact_class_maps["SampleA"] = cls_map
        ctrl._upsert_artifact_exclusion_layer("SampleA", cls_map, excl_mask, default_visible=True)
        qapp.processEvents()

        all_legend_names = [
            r.name
            for r in (
                lw.channel_rows
                + lw.seg_rows
                + lw.disagreement_rows
                + lw.disagreement_method_rows
                + lw.ref_ct_rows
                + lw.cn_rows
                + lw.spatial_overlay_rows
            )
        ]
        assert "Artifact QC Annotations" not in all_legend_names
        assert "Artifact QC Annotations" not in ctrl.added_legend_entries
        assert id(ann_lyr) in ctrl._bound_artifact_shapes_layers

        for aqc_name in ("Annotated Regions Mask", "Artifact Exclusion Mask"):
            aqc_row = _find_tier1_row(lw, aqc_name)
            assert aqc_row.removable is True
            QTest.mouseClick(aqc_row.btn_remove, Qt.LeftButton)
            qapp.processEvents()

        assert "SampleA" not in ctrl.state.annotated_region_masks
        assert "SampleA" not in ctrl.state.exclusion_masks
        assert "SampleA" not in ctrl.state.artifact_class_maps
        assert "SampleA" in ctrl.state.artifact_annotations

        ctrl.viewer.layers.remove(ann_lyr)
        qapp.processEvents()
        assert id(ann_lyr) not in ctrl._bound_artifact_shapes_layers
        assert "SampleA" not in ctrl.state.artifact_annotations

        # Density Inclusion ROIs sync on removal
        dw = ctrl.analyzer_panel.density_widget
        dens_roi_lyr = dw.draw_inclusion_polygon()
        dens_roi_lyr.add_polygons([np.array([[4.0, 4.0], [4.0, 20.0], [20.0, 20.0], [20.0, 4.0]])])
        lw.add_segmentation_row(dens_roi_lyr, "Density Inclusion ROIs", "#55BBFF", layer_type="shapes")
        qapp.processEvents()
        assert id(dens_roi_lyr) in dw._bound_layers
        assert len(dw.rois) >= 1
        dens_row = _find_tier1_row(lw, "Density Inclusion ROIs")
        QTest.mouseClick(dens_row.btn_remove, Qt.LeftButton)
        qapp.processEvents()
        assert "Density Inclusion ROIs" not in ctrl.viewer.layers
        assert id(dens_roi_lyr) not in dw._bound_layers
        assert dw.rois == []

        # Spatial Overlay + HITL Selected Cell registration and inline x removal
        sp_lyr = ctrl.viewer.add_image(
            np.zeros((64, 64), dtype=np.float32),
            name="CD8 KDE Density",
            metadata={"_iris_overlay": True, "layer_type": "spatial_overlay"},
        )
        lw.add_spatial_overlay_row(sp_lyr, "CD8 KDE Density", "#44AAFF", layer_type="spatial_overlay")
        assert ctrl.phenotyper_panel.jump_to_cell_on_canvas("SampleA", 12.0, 12.0, cell_id=1) is True
        qapp.processEvents()
        assert "HITL Selected Cell" in ctrl.viewer.layers
        sp_names = [r.name for r in lw.spatial_overlay_rows]
        assert "CD8 KDE Density" in sp_names
        assert "HITL Selected Cell" in sp_names

        for sp_row in list(lw.spatial_overlay_rows):
            assert sp_row.removable is True
            QTest.mouseClick(sp_row.btn_remove, Qt.LeftButton)
            qapp.processEvents()
        assert "CD8 KDE Density" not in ctrl.viewer.layers
        assert "HITL Selected Cell" not in ctrl.viewer.layers
        assert lw.spatial_overlay_rows == []
        assert lw.spatial_overlay_group.isHidden() is True
    finally:
        _close_controller(ctrl, qapp)
