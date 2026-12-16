"""Tests for Legend layer removal UI, controller state sync, and companion mask deduplication."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, List, Sequence

import napari
import numpy as np
import tifffile
from qtpy.QtCore import Qt
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QFileDialog, QLabel, QMessageBox, QPushButton

from iris_viewer.app.controller import ViewerController
from iris_viewer.app.services.review_service import FINAL_CURATED_MASK_NAME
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
from iris_viewer.widgets.legend import ViewerLegendRow, ViewerLegendWidget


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

        # Protected: Phenotypes category sub-rows
        pheno_lyr = viewer.add_points(np.array([[4.0, 4.0]]), name="Phenotypes")
        legend.add_ref_ct_row(pheno_lyr, "CD8+ T", "#00CC66")
        assert legend.ref_ct_rows[0].removable is False
        assert legend.ref_ct_rows[0].btn_remove is None

        # Protected: Disagreement QC virtual method rows
        hm_lyr = viewer.add_image(
            blank.astype(np.float32),
            name="Disagreement Heatmap",
            metadata={"layer_type": "disagreement"},
        )
        legend.add_disagreement_row(hm_lyr, "Disagreement Heatmap", "#FF4444", layer_type="disagreement")
        legend.sync_disagreement_method_rows(hm_lyr, {"StarDist": "#FFAA00"})
        assert legend.disagreement_rows[0].removable is True
        assert isinstance(legend.disagreement_rows[0].btn_remove, QPushButton)
        assert legend.disagreement_method_rows[0].removable is False
        assert legend.disagreement_method_rows[0].btn_remove is None

        # Protected discrete Neighborhoods row (cn_id is not None) vs removable continuous row (cn_id is None)
        cn_lyr = viewer.add_labels(labels, name="Neighborhoods")
        legend.add_cn_row(cn_lyr, "CN-0", "#3366FF", layer_type="niche", cn_id=0)
        lda_lyr = viewer.add_image(blank, name="Spatial-LDA Topic 1", metadata={"_iris_overlay": True})
        legend.add_cn_row(lda_lyr, "Spatial-LDA Topic 1", "#44AAFF", layer_type="spatial_overlay", cn_id=None)
        cn_disc = next(r for r in legend.cn_rows if r.name == "CN-0")
        cn_cont = next(r for r in legend.cn_rows if r.name == "Spatial-LDA Topic 1")
        assert cn_disc.removable is False
        assert cn_disc.btn_remove is None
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

        # Protected rows never enter multi-selection even on Ctrl+click
        legend._on_row_selection_clicked(ch_row, Qt.ControlModifier)
        legend._on_row_selection_clicked(bnd_row, Qt.ControlModifier)
        assert ch_row not in legend._selected_removable_rows
        assert bnd_row not in legend._selected_removable_rows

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

        # Context menu actions on pipeline row
        menu = legend._build_removable_row_context_menu(r1)
        texts = [a.text() for a in menu.actions() if not a.isSeparator()]
        assert "Remove Layer" in texts
        assert 'Remove Pipeline "StarDist"' in texts
        assert "Remove Selected (2)" in texts
        assert "Clear Hidden Masks & Previews" in texts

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

        assert legend.btn_seg_remove_menu is not None
        assert legend.btn_seg_remove_menu.text() == "Remove \u25be"
        assert legend.btn_spatial_remove_menu is not None
        assert legend.btn_spatial_remove_menu.text() == "Remove \u25be"

        emitted: List[dict] = []
        legend.layersRemoveRequested.connect(emitted.append)

        seg_menu = legend._build_seg_remove_menu()
        seg_actions = {a.text(): a for a in seg_menu.actions() if not a.isSeparator()}
        assert seg_actions["Remove Selected (0)"].isEnabled() is False

        seg_actions["Clear Hidden Masks & Previews"].trigger()
        assert emitted[-1]["mode"] == "clear_hidden_masks"
        hid_set = set(emitted[-1]["layers"])
        assert sd_cyto_hidden in hid_set
        assert cp_cyto_hidden in hid_set
        assert roi_prev in hid_set
        assert ("S2", "StarDist Cyto Mask") in emitted[-1]["pending_specs"]
        assert bnd not in hid_set
        assert tb not in hid_set
        assert aqc not in hid_set
        assert sd_nuc not in hid_set

        seg_actions["Keep Only Active Mask"].trigger()
        assert emitted[-1]["mode"] == "keep_only_active"
        keep_set = set(emitted[-1]["layers"])
        assert emitted[-1]["pipelines"] == ["Cellpose"]
        assert cp_nuc in keep_set and cp_cyto_hidden in keep_set and roi_prev in keep_set
        assert sd_nuc not in keep_set and sd_cyto_hidden not in keep_set
        assert bnd not in keep_set and tb not in keep_set and aqc not in keep_set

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

        seg_actions["Remove All Masks"].trigger()
        assert emitted[-1]["mode"] == "remove_all_masks"
        all_set = set(emitted[-1]["layers"])
        assert {sd_nuc, sd_cyto_hidden, cp_nuc, cp_cyto_hidden, roi_prev}.issubset(all_set)
        assert bnd not in all_set and tb not in all_set and aqc not in all_set

        sp_menu = legend._build_spatial_remove_menu()
        sp_actions = {a.text(): a for a in sp_menu.actions() if not a.isSeparator()}
        sp_actions["Clear Hidden Overlays"].trigger()
        assert emitted[-1]["mode"] == "clear_hidden_overlays"
        assert emitted[-1]["layers"] == [sp_hid]

        sp_actions["Clear All Spatial Overlays"].trigger()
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
