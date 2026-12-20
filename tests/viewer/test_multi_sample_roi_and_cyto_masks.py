"""Regression tests for multi-sample masks, ROI preview, tissue boundaries and mask save folders."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest
import tifffile

from iris_viewer.app.controller import ViewerController
from iris_viewer.engine.pipeline import SegmentationSequence


def _close_controller(ctrl: ViewerController, qapp: Any) -> None:
    try:
        ctrl.pipeline_service.cancel_all()
    except Exception:
        pass
    ctrl.viewer.close()
    qapp.processEvents()


def test_two_channel_mask_shows_nuclear_and_cytoplasm_layers(qapp, tmp_path):
    """A (nuclear, cytoplasm) mask TIFF displays both compartments by default."""
    mask = np.zeros((2, 64, 64), dtype=np.uint32)
    mask[0, 10:20, 10:20] = 1
    mask[0, 40:50, 40:50] = 2
    mask[1, 5:25, 5:25] = 1
    mask[1, 35:55, 35:55] = 2
    mask_path = tmp_path / "S1_mask.tiff"
    tifffile.imwrite(str(mask_path), mask)

    ctrl = ViewerController(show=False)
    try:
        ctrl.state.current_sample_name = "S1"
        ctrl.image_svc.load_and_display_mask(mask_path, "S1", 1.0)
        ctrl.review_svc.set_active_mask_layers("Loaded")

        nuc = ctrl.viewer.layers["Nuclear Segmentation"]
        cyto = ctrl.viewer.layers["Cytoplasm Segmentation"]
        assert nuc.visible is True
        assert cyto.visible is True
        assert cyto.opacity == pytest.approx(0.5)
        assert int(np.count_nonzero(np.asarray(cyto.data))) > 0
    finally:
        _close_controller(ctrl, qapp)


def test_virtual_mosaic_roi_preview_targets_viewed_and_dragged_sample(qapp, monkeypatch):
    """ROI preview resolves mosaic samples via world coordinates, crop origins and pads."""
    scale = 0.5
    imgs = {sn: np.zeros((2, 256, 256), dtype=np.uint16) for sn in ("S1", "S2", "S3")}
    slots = {
        "S1": {"ty": 0, "tx": 0, "origin_y": 0, "origin_x": 0, "h": 256, "w": 200},
        "S2": {"ty": 0, "tx": 200, "origin_y": 0, "origin_x": 40, "h": 256, "w": 200},
        "S3": {"ty": 300, "tx": 0, "origin_y": 20, "origin_x": 10, "h": 200, "w": 200},
    }

    calls: List[Dict[str, Any]] = []
    ctrl = ViewerController(show=False)
    try:
        ctrl.state.scale_calibrated = True
        ctrl.control_widget.spin_scale.setValue(scale)
        ctrl.state.multi_sample_images = dict(imgs)
        ctrl.state.mosaic_core_slots = slots
        monkeypatch.setattr(ctrl, "_ensure_segmentation_backends_ready", lambda seqs: True)
        monkeypatch.setattr(
            ctrl,
            "_resolve_pipeline_sequences",
            lambda d: {k: SegmentationSequence(steps=list(v)) for k, v in d.items()},
        )
        monkeypatch.setattr(
            ctrl.pipeline_service, "execute_roi_preview", lambda **kw: calls.append(kw)
        )

        # 1) Preview without Draw ROI while the camera sits on S3 (offset 280, -10 px).
        ctrl.viewer.camera.center = (200.0, 50.0)
        ctrl._run_roi_preview("G", [])
        assert calls[-1]["image"] is imgs["S3"]
        assert calls[-1]["roi_bbox"] == (20, 10, 220, 210)
        roi = ctrl.viewer.layers["Segmentation Preview ROI"]
        assert tuple(roi.translate) == pytest.approx((140.0, -5.0))

        # 2) Drag the ROI onto S2 (offset 0, 160 px) with the whole mosaic in view,
        #    then preview the exact dragged box.
        ctrl.viewer.camera.zoom = 0.05
        world = np.array([[25.0, 110.0], [25.0, 142.0], [57.0, 142.0], [57.0, 110.0]])
        roi.data = [world / scale - np.array(roi.translate) / scale]
        ctrl._run_roi_preview("G", [])
        assert calls[-1]["image"] is imgs["S2"]
        assert calls[-1]["roi_bbox"] == (50, 60, 114, 124)
        assert tuple(roi.translate) == pytest.approx((0.0, 80.0))

        # 3) Draw ROI after navigating to S1 places a fresh box, not an edge-clamped sliver.
        ctrl.viewer.camera.center = (64.0, 50.0)
        bbox = ctrl._create_or_focus_preview_roi()
        assert bbox == (0, 0, 256, 200)
        assert tuple(roi.translate) == pytest.approx((0.0, 0.0))
    finally:
        _close_controller(ctrl, qapp)


def test_virtual_mosaic_shows_cyto_mask_with_non_colliding_ids(qapp):
    """Virtual Mosaic exposes a visible 'Cyto Mask' whose IDs never collide across cores."""
    from types import SimpleNamespace

    import napari
    import pandas as pd

    from iris_viewer.app.services.color_service import ColorService
    from iris_viewer.app.services.multi_sample_service import MultiSampleService
    from iris_viewer.core.state import ViewerAppState

    viewer = napari.Viewer(show=False)
    try:
        state = ViewerAppState()
        state.tma_canvas_mode = "auto"
        state.virtual_mosaic_threshold = 2
        names = [f"Core_{i}" for i in range(3)]
        loaded = []
        for sn in names:
            img = np.zeros((2, 32, 32), dtype=np.float32)
            nuc = np.zeros((32, 32), dtype=np.uint16)
            nuc[6:10, 6:10] = 1
            cyto = np.zeros((32, 32), dtype=np.uint16)
            cyto[4:12, 4:12] = 1
            cyto[20:28, 20:28] = 7  # cytoplasm-only ID larger than any nuclear ID
            sub_df = pd.DataFrame(
                {"Image": [sn], "ObjectNumber": [1], "Pos_X": [8.0], "Pos_Y": [8.0],
                 "cell_type": ["T"]}
            )
            img_data = [(ch, img[i], [0.0, 1.0]) for i, ch in enumerate(["DAPI", "CK"])]
            masks = {"Default": {"nuclear": nuc, "cytoplasm": cyto}}
            loaded.append((sn, img_data, [], sub_df, "cell_type", img, masks, None, None, {}))
        state.master_df = pd.concat([r[3] for r in loaded], ignore_index=True)
        ctx = SimpleNamespace(viewer=viewer, state=state)
        ctx.color_service = ColorService(ctx)
        ctx.color_svc = ctx.color_service
        MultiSampleService(ctx)._on_samples_loaded(loaded, names, scale_val=1.0)
        qapp.processEvents()

        assert len(state.mosaic_core_slots) == 3
        assert "Whole-Cell Mask" not in viewer.layers
        cyto_lyr = viewer.layers["Cyto Mask"]
        assert cyto_lyr.visible is True
        assert cyto_lyr.opacity == pytest.approx(0.5)
        assert viewer.layers["Nuclear Mask"].visible is True

        data = cyto_lyr.data[0] if cyto_lyr.multiscale else cyto_lyr.data
        ids = set(np.unique(np.asarray(data)).tolist()) - {0}
        assert len(ids) == 6  # 2 cytoplasm objects x 3 cores, all distinct
    finally:
        viewer.close()
        qapp.processEvents()


def test_virtual_mosaic_loads_saved_tissue_boundaries_hidden_and_aligned(qapp, tmp_path):
    """Saved ``*_boundary.json`` files become hidden, slot-aligned 'Boundary - <sample>' layers."""
    import json
    from types import SimpleNamespace

    import napari
    import pandas as pd

    from iris_viewer.app.services.color_service import ColorService
    from iris_viewer.app.services.multi_sample_service import MultiSampleService
    from iris_viewer.core.state import ViewerAppState

    viewer = napari.Viewer(show=False)
    try:
        state = ViewerAppState()
        state.tma_canvas_mode = "auto"
        state.virtual_mosaic_threshold = 2
        state.image_dir = tmp_path
        names = [f"Core_{i}" for i in range(3)]
        loaded = []
        poly = [[4.0, 4.0], [4.0, 28.0], [28.0, 28.0], [28.0, 4.0]]
        for sn in names:
            (tmp_path / f"{sn}_boundary.json").write_text(
                json.dumps({"sample_name": sn, "vertices": poly, "inclusion_polygons": [poly]}),
                encoding="utf-8",
            )
            img = np.zeros((2, 32, 32), dtype=np.float32)
            nuc = np.zeros((32, 32), dtype=np.uint16)
            nuc[6:10, 6:10] = 1
            sub_df = pd.DataFrame(
                {"Image": [sn], "ObjectNumber": [1], "Pos_X": [8.0], "Pos_Y": [8.0],
                 "cell_type": ["T"]}
            )
            img_data = [(ch, img[i], [0.0, 1.0]) for i, ch in enumerate(["DAPI", "CK"])]
            loaded.append((sn, img_data, [], sub_df, "cell_type", img, {"Default": nuc},
                           None, None, {}))
        state.master_df = pd.concat([r[3] for r in loaded], ignore_index=True)
        ctx = SimpleNamespace(viewer=viewer, state=state)
        ctx.color_service = ColorService(ctx)
        ctx.color_svc = ctx.color_service
        MultiSampleService(ctx)._on_samples_loaded(loaded, names, scale_val=1.0)
        qapp.processEvents()

        assert len(state.mosaic_core_slots) == 3
        for sn in names:
            lyr = viewer.layers[f"Boundary - {sn}"]
            slot = state.mosaic_core_slots[sn]
            assert lyr.visible is False
            assert tuple(lyr.translate) == pytest.approx(
                (slot["ty"] - slot["origin_y"], slot["tx"] - slot["origin_x"])
            )
            assert lyr in state.sample_layers_map[sn]
            assert state.areas_map[sn] == pytest.approx(24.0 * 24.0, rel=0.1)
    finally:
        viewer.close()
        qapp.processEvents()


def test_mask_save_folder_and_mosaic_mask_translate(qapp, tmp_path):
    """Chosen save folder receives pipeline masks; mosaic masks use slot offsets."""
    ctrl = ViewerController(show=False)
    try:
        pb = ctrl.segmentation_panel.pipeline_builder
        assert ctrl._user_mask_save_dir() is None
        out_dir = tmp_path / "run_b"
        pb.set_mask_save_dir(out_dir)
        assert pb.btn_mask_save_dir.text() == "run_b"
        assert ctrl._user_mask_save_dir() == out_dir

        nuc = np.zeros((16, 16), dtype=np.uint32)
        nuc[4:8, 4:8] = 1
        saved = ctrl._persist_pipeline_mask_to_disk("S1", "Pipe A", nuc, nuc.copy())
        assert saved is not None and out_dir in Path(saved).parents

        ctrl.state.scale_calibrated = True
        ctrl.control_widget.spin_scale.setValue(0.5)
        ctrl.state.mosaic_core_slots = {
            "S2": {"ty": 100, "tx": 300, "origin_y": 10, "origin_x": 20, "h": 50, "w": 50}
        }
        assert ctrl._get_sample_world_translate("S2") == pytest.approx((45.0, 140.0))
        assert ctrl._get_sample_world_translate("Missing") == (0.0, 0.0)
    finally:
        _close_controller(ctrl, qapp)


def test_legacy_dilate_remaining_step_maps_to_auto_dilate(qapp):
    """Old presets with an explicit dilation step load into the single auto-dilate control."""
    from iris_viewer.widgets.segmentation_pipeline_builder import PipelineGroupWidget, StepWidget

    assert "Cytoplasm (Dilate Remaining)" not in StepWidget.STEP_TYPES
    markers = ["DAPI", "PanCK"]
    group = PipelineGroupWidget(["Cellpose", "StarDist"], markers)
    try:
        group.chk_auto_complete_cyto.setChecked(False)
        group.apply_config_dict(
            {
                "name": "Legacy",
                "steps": [
                    {"step_type": "Nuclear (Base)", "method_name": "StarDist", "params": {}},
                    {
                        "step_type": "Cytoplasm (Dilate Remaining)",
                        "membrane_channel_names": ["PanCK"],
                        "params": {"dilation_radius": 9, "dilation_mode": "watershed"},
                    },
                ],
            }
        )
        assert len(group.step_widgets) == 1
        seq = group.get_sequence()
        assert seq.auto_complete_cytoplasm is True
        assert seq.fallback_dilation_radius == 9
        assert seq.fallback_dilation_mode == "watershed"
        assert seq.fallback_membrane_channels == [1]
    finally:
        group.close()
        qapp.processEvents()
