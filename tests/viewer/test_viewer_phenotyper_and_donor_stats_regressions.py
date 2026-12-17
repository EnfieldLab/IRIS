"""Viewer, Phenotyper, Analyzer, and donor-level spatial statistics regression tests."""
from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any, Dict, List, Tuple

import dask.array as da
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import tifffile
from matplotlib.container import ErrorbarContainer
from matplotlib.figure import Figure

from iris_common.engine.statistics import run_group_comparison
from iris_common.schema import COL_CELL_TYPE, COL_SAMPLE, COL_X, COL_Y
from iris_viewer.core.state import ViewerAppState


def test_welcome_logo_scalebar_viewbar_legend_opacity_and_napari_two_way_sync(
    qapp: Any,
) -> None:
    """Verify borderless IrisCanvasLogoOverlay, Scale Number toggle, LegendViewQuickBar, translucent CanvasLegendOverlay, and two-way Napari sync."""
    from qtpy.QtCore import Qt
    from qtpy.QtGui import QMovie
    from qtpy.QtWidgets import QFrame, QLabel, QPushButton

    from iris_viewer.app.controller import ViewerController
    from iris_viewer.app.services.image_service import _labels_layer_args
    from iris_viewer.core.layers import get_layer_base_name
    from iris_viewer.engine.disagreement import compute_model_disagreement
    from iris_viewer.widgets.canvas_legend import _ColorbarGradientWidget
    from iris_viewer.widgets.welcome_overlay import (
        IrisCanvasLogoOverlay,
        resolve_iris_welcome_gif_path,
    )

    gif_path = resolve_iris_welcome_gif_path()
    assert gif_path is not None and gif_path.is_file()
    assert gif_path.name == "iris_blink.gif"

    ctrl = ViewerController()
    try:
        qapp.processEvents()
        welcome = ctrl.iris_welcome
        assert isinstance(welcome, IrisCanvasLogoOverlay)
        assert welcome._orig_size.width() == 1800
        assert welcome._orig_size.height() == 1195
        assert welcome.testAttribute(Qt.WA_TransparentForMouseEvents) is True
        assert welcome.findChildren(QPushButton) == []
        assert not hasattr(welcome, "btn_load_single_image")
        assert all(not lbl.text().strip() for lbl in welcome.findChildren(QLabel))
        assert [f.objectName() for f in welcome.findChildren(QFrame)] == ["IrisCanvasLogo"]

        welcome.resize(800, 600)
        welcome._apply_scaled_logo_size()
        scaled = welcome._movie.scaledSize()
        assert 0 < scaled.width() <= int(800 * 0.70)
        assert 0 < scaled.height() <= int(600 * 0.70)
        assert (scaled.width() / float(scaled.height())) == pytest.approx(
            1800.0 / 1195.0, rel=0.02
        )

        running_state = getattr(
            getattr(QMovie, "MovieState", QMovie), "Running", QMovie.Running
        )
        paused_state = getattr(
            getattr(QMovie, "MovieState", QMovie), "Paused", QMovie.Paused
        )

        # Startup: empty canvas plays animation
        assert len(ctrl.viewer.layers) == 0
        assert welcome.isVisible() is True
        assert welcome._movie.state() == running_state

        # Adding a layer hides welcome and pauses QMovie decoding
        probe_lyr = ctrl.viewer.add_image(
            np.zeros((32, 32), dtype=np.uint8),
            name="Probe",
        )
        qapp.processEvents()
        assert len(ctrl.viewer.layers) == 1
        assert welcome.isVisible() is False
        assert welcome._movie.state() == paused_state

        # Clear Canvas restores welcome and resumes QMovie playback
        ctrl.multi_sample_svc.clear_canvas()
        qapp.processEvents()
        assert len(ctrl.viewer.layers) == 0
        assert welcome.isVisible() is True
        assert welcome._movie.state() == running_state
        del probe_lyr

        # ImageControlWidget scale clutter absent + Show Scale Number toggle
        cw = ctrl.control_widget
        lw = ctrl.legend_widget
        assert not hasattr(cw, "lbl_scale_unit_mode")
        assert not hasattr(cw, "lbl_scale_status_badge")
        assert not hasattr(cw, "btn_apply_scale")

        sb = cw.custom_scale_bar
        assert sb is not None
        assert cw.chk_show_scalebar_text.text() == "Show Scale Number"
        assert cw.chk_show_scalebar_text.isChecked() is True
        assert sb.lbl_text.isHidden() is False
        assert sb.lbl_bar.isHidden() is False

        cw.chk_show_scalebar_text.setChecked(False)
        qapp.processEvents()
        assert sb.lbl_text.isHidden() is True
        assert sb.lbl_bar.isHidden() is False

        cw.chk_show_scalebar_text.setChecked(True)
        qapp.processEvents()
        assert sb.lbl_text.isHidden() is False
        assert sb.lbl_bar.isHidden() is False

        # Persistent top LegendViewQuickBar above scroll / Channels
        assert lw.view_quick_bar.objectName() == "LegendViewQuickBar"
        assert lw.main_layout.indexOf(lw.view_quick_bar) == 0
        assert lw.main_layout.indexOf(lw.view_quick_bar) < lw.main_layout.indexOf(lw.scroll)
        assert lw.chk_lock_camera.parentWidget() is lw.view_quick_bar
        assert lw.btn_reset_view.parentWidget() is lw.view_quick_bar
        lw.chk_lock_camera.setChecked(True)
        qapp.processEvents()
        assert ctrl.viewer.camera.mouse_pan is False
        assert ctrl.viewer.camera.mouse_zoom is False
        lw.chk_lock_camera.setChecked(False)
        qapp.processEvents()
        assert ctrl.viewer.camera.mouse_pan is True
        assert ctrl.viewer.camera.mouse_zoom is True
        lw.btn_reset_view.click()
        qapp.processEvents()

        # CanvasLegendOverlay translucent QPainter opacity + live colorbar sync
        cleg = cw.canvas_legend
        assert cleg is not None
        assert cleg.testAttribute(Qt.WA_TranslucentBackground) is True

        cbar_img = np.linspace(0.0, 200.0, 64 * 64, dtype=np.float32).reshape(64, 64)
        cbar_lyr = ctrl.viewer.add_image(
            cbar_img,
            name="Local Density Overlay",
            colormap="viridis",
            contrast_limits=(0.0, 200.0),
            metadata={
                "_iris_colorbar_spec": {
                    "title": "Local Density",
                    "unit": "cells/mm2",
                    "cmap": "viridis",
                    "vmin": 0.0,
                    "vmax": 200.0,
                }
            },
        )
        cleg.set_visible(True)
        cleg.refresh()
        qapp.processEvents()

        cleg.set_opacity(0.0)
        qapp.processEvents()
        img_op0 = cleg.grab().toImage()
        assert img_op0.pixelColor(14, 5).alpha() == 0

        cleg.set_opacity(0.6)
        qapp.processEvents()
        img_op6 = cleg.grab().toImage()
        alpha_6 = img_op6.pixelColor(14, 5).alpha()
        assert 140 <= alpha_6 <= 165

        cleg.set_opacity(1.0)
        qapp.processEvents()
        img_op10 = cleg.grab().toImage()
        assert img_op10.pixelColor(14, 5).alpha() == 255
        cleg.set_opacity(0.0)

        def _live_grads() -> List[Any]:
            return [
                g
                for g in cleg.findChildren(_ColorbarGradientWidget)
                if g.parentWidget() is not None and cleg.layout.indexOf(g.parentWidget()) >= 0
            ]

        def _live_cbar_texts() -> set[str]:
            out: set[str] = set()
            for g in _live_grads():
                card = g.parentWidget()
                if card is not None:
                    out.update(lbl.text() for lbl in card.findChildren(QLabel))
            return out

        grad_before = _live_grads()
        assert len(grad_before) == 1
        stops_before = list(grad_before[0]._stops)
        assert {"0", "200"}.issubset(_live_cbar_texts())

        cbar_lyr.contrast_limits = (15.0, 185.0)
        cbar_lyr.colormap = "magma"
        cleg.flush_pending_refresh()
        qapp.processEvents()
        cleg.flush_pending_refresh()

        grad_after = _live_grads()
        assert len(grad_after) == 1
        assert grad_after[0]._stops != stops_before
        assert {"15", "185"}.issubset(_live_cbar_texts())

        ctrl.viewer.layers.remove(cbar_lyr)
        qapp.processEvents()

        # Full Napari two-way parameter sync & zero-zombie removal
        ctrl.state.markers = ["DAPI"]
        ch_lyr = ctrl.viewer.add_image(
            np.ones((32, 32), dtype=np.uint16),
            name="DAPI",
            colormap="cyan",
            metadata={"marker": "DAPI", "layer_type": "channel", "sample_name": "S1"},
        )
        lw.add_channel_row(ch_lyr, "DAPI", "#00FFFF")

        nuc_arr = np.zeros((32, 32), dtype=np.uint32)
        nuc_arr[4:12, 4:12] = 1
        nuc_lyr = ctrl.viewer.add_labels(
            nuc_arr,
            name="Nuclear Mask",
            opacity=0.8,
            metadata={
                "sample_name": "S1",
                "base_name": "Nuclear Mask",
                "layer_type": "segmentation",
            },
        )
        lw.add_segmentation_row(nuc_lyr, "Nuclear Mask", "#4CC9F0")

        pts_lyr = ctrl.viewer.add_points(
            np.array([[10.0, 10.0], [20.0, 20.0]], dtype=np.float32),
            name="Centroids - S1",
            size=6.0,
            metadata={
                "sample_name": "S1",
                "layer_type": "centroids",
                "base_name": "Centroids",
                "_iris_consolidated_centroids": True,
                "_iris_phenotype_legend": {"Tumor": "#FF3366"},
            },
        )
        lw.set_centroid_mode_active(True)
        ctrl.state.sample_layers_map["S1"] = [ch_lyr, nuc_lyr, pts_lyr]
        qapp.processEvents()

        # 1) Native channel colormap -> Legend swatch
        ch_lyr.colormap = "magenta"
        qapp.processEvents()
        assert lw.channel_rows[0].hex_color.lower() == "#ff00ff"

        # 2) Native layer.name rename -> Legend row & metadata
        ch_lyr.name = "Hoechst"
        qapp.processEvents()
        assert ch_lyr.metadata["marker"] == "Hoechst"
        assert get_layer_base_name(ch_lyr) == "Hoechst"
        assert "Hoechst" in lw._channel_registry
        assert "DAPI" not in lw._channel_registry
        assert ctrl.state.markers == ["Hoechst"]
        assert [r.name for r in lw.channel_rows] == ["Hoechst"]

        # 3) Consolidated Centroids size -> spin_centroid_size
        pts_lyr.current_size = 14.0
        qapp.processEvents()
        assert lw.get_centroid_size_px() == pytest.approx(14.0)
        assert lw.spin_centroid_size.value() == pytest.approx(14.0)

        # 4) Labels opacity/contour -> Legend quick-bar
        nuc_lyr.opacity = 0.42
        qapp.processEvents()
        assert lw.spin_nuc_opacity.value() == pytest.approx(0.42)
        nuc_lyr.contour = 2
        qapp.processEvents()
        assert lw.btn_mask_outline.isChecked() is True
        nuc_lyr.contour = 0
        qapp.processEvents()
        assert lw.btn_mask_filled.isChecked() is True

        # 5) Native viewer.layers.remove prunes Legend rows & sample_layers_map
        for lyr in (pts_lyr, nuc_lyr, ch_lyr):
            ctrl.viewer.layers.remove(lyr)
        qapp.processEvents()
        assert lw.channel_rows == []
        assert lw._channel_registry == {}
        assert lw.seg_rows == []
        assert lw.sample_group_widgets == {}
        assert "S1" not in ctrl.state.sample_layers_map

        # 6) WSI multiscale=True Labels update without ValueError
        wsi_mask_a = np.zeros((2100, 32), dtype=np.uint16)
        wsi_mask_a[10:20, 5:15] = 1
        lbl_data, lbl_kwargs = _labels_layer_args(
            wsi_mask_a, {"name": "WSI Curated Mask", "opacity": 0.8}
        )
        assert lbl_kwargs.get("multiscale") is True
        wsi_lyr = ctrl.viewer.add_labels(lbl_data, **lbl_kwargs)
        assert wsi_lyr.multiscale is True

        wsi_mask_b = np.zeros((2100, 32), dtype=np.uint16)
        wsi_mask_b[40:55, 8:20] = 2
        updated_lyr = ctrl.review_svc._upsert_curated_labels_layer(
            wsi_mask_b,
            "WSI Curated Mask",
            opacity=0.65,
            scale_val=1.0,
            translate=(0.0, 0.0),
            legend_color="#4CC9F0",
        )
        assert updated_lyr is wsi_lyr
        assert wsi_lyr.multiscale is True
        lvl0_arr = np.asarray(wsi_lyr.data[0])
        assert int(lvl0_arr[45, 12]) == 2
        ctrl.viewer.layers.remove(wsi_lyr)

        # 7) Translated crop (r1-r0, c1-c0, 4) in ReviewService.show_competing_masks
        ctrl.state.current_sample_name = "CoreTMA"
        ctrl.state.multi_sample_images = {"CoreTMA": np.zeros((1, 200, 200), dtype=np.uint8)}
        bounds_poly = np.array([[0.0, 0.0], [0.0, 200.0], [200.0, 200.0], [200.0, 0.0]])
        bounds_lyr = ctrl.viewer.add_shapes(
            [bounds_poly],
            shape_type="polygon",
            name="Bounds - CoreTMA",
            translate=(300.0, 500.0),
            metadata={"sample_name": "CoreTMA", "layer_type": "bounds"},
        )
        ctrl.state.sample_layers_map["CoreTMA"] = [bounds_lyr]

        m_a = np.zeros((200, 200), dtype=np.int32)
        m_b = np.zeros((200, 200), dtype=np.int32)
        m_a[50:66, 70:86] = 1
        m_b[54:72, 74:92] = 1
        ctrl.state.segmentation_results = {
            "ModelA": {"nuclear": m_a, "cytoplasm": None},
            "ModelB": {"nuclear": m_b, "cytoplasm": None},
        }
        report_tma = compute_model_disagreement(
            ctrl.state.segmentation_results,
            compare_mode="Nuclear Masks",
            iou_threshold=0.75,
        )
        assert len(report_tma.items) >= 1
        hotspot_item = report_tma.items[0]
        ctrl.review_svc.show_competing_masks(
            hotspot_item.method_cell_ids, bbox=hotspot_item.bbox
        )
        iso_lyr = ctrl.viewer.layers["Active Disagreement Isolation"]
        crop_r0, crop_c0, crop_r1, crop_c1 = iso_lyr.metadata["crop_bbox"]
        assert (crop_r1 - crop_r0) < 200 and (crop_c1 - crop_c0) < 200
        assert iso_lyr.data.shape == (crop_r1 - crop_r0, crop_c1 - crop_c0, 4)
        scale_v = ctrl.review_svc._get_scale()
        assert tuple(float(v) for v in iso_lyr.translate[-2:]) == pytest.approx(
            (300.0 + crop_r0 * scale_v, 500.0 + crop_c0 * scale_v)
        )

        # 8) Wired Cancel / Clear Preview signals
        ctrl._create_or_focus_preview_roi()
        assert "Segmentation Preview ROI" in ctrl.viewer.layers
        ctrl.segmentation_panel.pipeline_builder.btn_clear_preview_roi.click()
        qapp.processEvents()
        assert "Segmentation Preview ROI" not in ctrl.viewer.layers

        d_seq0 = ctrl._disagreement_task_seq
        ctrl.disagreement_panel.cancelComputeRequested.emit()
        assert ctrl._disagreement_task_seq == d_seq0 + 1

        f_seq0 = ctrl._feature_task_seq
        ctrl.feature_panel.set_extracting_state(True)
        ctrl.feature_panel.btn_cancel.click()
        qapp.processEvents()
        assert ctrl._feature_task_seq == f_seq0 + 1
        assert ctrl.feature_panel.btn_extract.isEnabled() is True

        q_seq0 = ctrl._artifact_qc_task_seq
        ctrl.artifact_qc_panel.set_busy(True)
        ctrl.artifact_qc_panel.btn_cancel.click()
        qapp.processEvents()
        assert ctrl._artifact_qc_task_seq == q_seq0 + 1
    finally:
        ctrl.viewer.close()
        qapp.processEvents()


def test_pyramid_single_fd_pipeline_norm_seam_cyto_features_and_tiled_qc(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify single ZarrTiffStore FD, native [128, 2048] chunks, norm_pmin/norm_pmax/normalise=False, WSI seam cytoplasm backfill, nuclear-only NaN membrane & integrated nuclear_fraction, and tiled ArtifactQC foreground quantiles."""
    import iris_viewer.engine.artifact_qc as aqc
    from iris_viewer.engine.artifact_qc import (
        QC_CLASS_ARTIFACT,
        QC_CLASS_VALID,
        ArtifactAnnotation,
        _compute_fg_percentiles,
        predict_artifact_regions,
        train_artifact_classifier,
    )
    from iris_viewer.engine.feature_extraction import extract_cell_features
    from iris_viewer.engine.pipeline import (
        SegmentationSequence,
        SegmentationStep,
        execute_group_sync,
    )
    from iris_viewer.engine.segmentation.base import SegmentationBackend
    from iris_viewer.io.loaders import (
        _resolve_chw_target_chunks,
        load_multichannel_tiff_pyramid,
    )

    # 1. Single ZarrTiffStore FD + native [128, 2048] chunks + .close_stores()
    pyr_path = tmp_path / "tiled_pyr_image.ome.tiff"
    lvl0 = np.arange(2 * 768 * 768, dtype=np.uint16).reshape(2, 768, 768) % 4096
    lvl1 = lvl0[:, ::2, ::2]
    with tifffile.TiffWriter(str(pyr_path), bigtiff=False) as tw:
        tw.write(
            lvl0,
            tile=(256, 256),
            photometric="minisblack",
            subifds=1,
            metadata={"axes": "CYX"},
        )
        tw.write(
            lvl1,
            tile=(256, 256),
            photometric="minisblack",
            subfiletype=1,
        )

    aszarr_calls: List[Tuple[Any, ...]] = []
    orig_imread = tifffile.imread

    def _spy_imread(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("aszarr"):
            aszarr_calls.append((args, dict(kwargs)))
        return orig_imread(*args, **kwargs)

    monkeypatch.setattr(tifffile, "imread", _spy_imread)
    pyr, ch_names = load_multichannel_tiff_pyramid(pyr_path, max_virtual_levels=2)
    assert len(ch_names) == 2
    assert len(aszarr_calls) == 1
    assert len(pyr._zarr_stores) == 1
    assert pyr[0].chunksize == (1, 256, 256)

    small_tile_da = da.zeros((2, 1024, 1024), chunks=(1, 64, 4096), dtype=np.uint16)
    assert _resolve_chw_target_chunks(small_tile_da) == (1, 512, 512)

    closed_raw: List[bool] = []
    store_wrapper = pyr._zarr_stores[0]
    orig_raw_close = getattr(store_wrapper._raw_store, "close", None)

    def _track_close() -> None:
        closed_raw.append(True)
        if callable(orig_raw_close):
            orig_raw_close()

    monkeypatch.setattr(store_wrapper._raw_store, "close", _track_close)
    state = ViewerAppState()
    state.register_open_pyramid(pyr)
    state.close_open_pyramids()
    assert closed_raw == [True]
    assert pyr._zarr_stores == []

    # 2. Pipeline norm_pmin / norm_pmax / normalise=False & WSI seam cytoplasm backfill
    ramp_img = np.zeros((2, 200, 200), dtype=np.float32)
    fg_vals = np.linspace(10.0, 1010.0, 100 * 100, dtype=np.float32).reshape(100, 100)
    ramp_img[0, 50:150, 50:150] = fg_vals
    expected_p10 = float(np.percentile(fg_vals, 10.0))
    expected_p90 = float(np.percentile(fg_vals, 90.0))

    seen_norm_limits: List[Any] = []

    class _NormAndSeamBackend(SegmentationBackend):
        name = "MockSeqBackend"
        supports_cytoplasm = True

        def is_available(self) -> bool:
            return True

        def get_default_params(self) -> Dict[str, Any]:
            return {}

        def segment(
            self,
            image: np.ndarray,
            nuclear_channel: int,
            membrane_channel: Any = None,
            diameter: Any = None,
            device: str = "cpu",
            expand_radius: int = 0,
            **kwargs: Any,
        ) -> Dict[str, Any]:
            seen_norm_limits.append(kwargs.get("norm_limits"))
            th, tw = image.shape[-2:]
            nuc_out = np.zeros((th, tw), dtype=np.uint32)
            cyto_out = np.zeros((th, tw), dtype=np.uint32)
            # Detect synthetic cell marker encoded at value == 7777.0 (nucleus) & >= 3333.0 (cyto)
            nuc_fg = image[nuclear_channel] > 7000.0
            cyto_fg = image[nuclear_channel] > 3000.0
            if np.any(nuc_fg):
                nuc_out[nuc_fg] = np.uint32(1)
                cyto_out[cyto_fg] = np.uint32(1)
            return {"nuclear": nuc_out, "cytoplasm": cyto_out}

    backend = {"MockSeqBackend": _NormAndSeamBackend()}

    seq_custom_p = SegmentationSequence(
        steps=[
            SegmentationStep(
                "MockSeqBackend",
                {
                    "nuclear_channel": 0,
                    "norm_pmin": 10.0,
                    "norm_pmax": 90.0,
                    "pre_normalize_clip": True,
                },
                rule="Nuclear (Base)",
            )
        ]
    )
    execute_group_sync("g_p10_p90", seq_custom_p, ramp_img, backend, device="cpu")
    assert len(seen_norm_limits) == 1
    lim_p10_90 = seen_norm_limits[0][0]
    assert lim_p10_90[0] == pytest.approx(expected_p10, rel=0.05)
    assert lim_p10_90[1] == pytest.approx(expected_p90, rel=0.05)

    seen_norm_limits.clear()
    excl_corner = np.zeros((200, 200), dtype=bool)
    excl_corner[0:10, 0:10] = True
    seq_no_norm = SegmentationSequence(
        steps=[
            SegmentationStep(
                "MockSeqBackend",
                {"nuclear_channel": 0, "normalise": False},
                rule="Nuclear (Base)",
            )
        ]
    )
    execute_group_sync(
        "g_no_norm",
        seq_no_norm,
        ramp_img,
        backend,
        device="cpu",
        exclusion_mask=excl_corner,
        wsi_tile_threshold_px=10_000,
        wsi_tile_size=128,
        wsi_tile_overlap=32,
    )
    assert seen_norm_limits and all(lim is None for lim in seen_norm_limits)

    # WSI seam cytoplasm backfill: nucleus inside Tile 1 [100:110, 50:60] (cy=105 < 112),
    # while cytoplasm [96:136, 46:64] crosses y=128 into Tile 2 [72:200, 0:128].
    seam_img = np.full((1, 200, 200), 10.0, dtype=np.float32)
    seam_img[0, 96:136, 46:64] = 3500.0
    seam_img[0, 100:110, 50:60] = 7777.0
    seq_seam = SegmentationSequence(
        steps=[SegmentationStep("MockSeqBackend", {"nuclear_channel": 0}, rule="Independent")]
    )
    res_seam = execute_group_sync(
        "g_seam_cyto",
        seq_seam,
        seam_img,
        backend,
        device="cpu",
        wsi_tile_threshold_px=10_000,
        wsi_tile_size=128,
        wsi_tile_overlap=32,
    )
    stitched_nuc = res_seam["nuclear"]
    stitched_cyto = res_seam["cytoplasm"]
    assert stitched_nuc is not None and stitched_cyto is not None
    nuc_ids = [int(v) for v in np.unique(stitched_nuc) if int(v) > 0]
    cyto_ids = [int(v) for v in np.unique(stitched_cyto) if int(v) > 0]
    assert nuc_ids == [1]
    assert cyto_ids == [1]
    assert np.all(stitched_cyto[128:136, 46:64] == 1)

    # 3. Nuclear-only <Marker>_mem_mean = NaN & integrated nuclear_fraction = nuc_sum / (nuc_sum + cyto_sum)
    nuc_f = np.zeros((40, 40), dtype=np.int32)
    cyto_f = np.zeros((40, 40), dtype=np.int32)
    # Cell 1: nuclear-only (36 px nucleus, 0 px cytoplasm)
    nuc_f[4:10, 4:10] = 1
    # Cell 2: 4x4=16 px nucleus, 10x10-16=84 px cytoplasm ring, uniform intensity 50.0
    # Mean-based formula would give 0.50; integrated-signal gives 800 / (800 + 4200) = 0.16!
    nuc_f[20:24, 20:24] = 2
    cyto_f[17:27, 17:27] = 2
    cyto_f[20:24, 20:24] = 0

    raw_f = np.zeros((1, 40, 40), dtype=np.float32)
    raw_f[0, 4:10, 4:10] = 90.0
    raw_f[0, 17:27, 17:27] = 50.0

    df_nuc_only = extract_cell_features(
        nuc_f,
        raw_f,
        ["PanCK"],
        scale_factor=1.0,
        cytoplasm_mask=None,
        compartments=["nuclear", "membrane"],
    )
    assert np.all(np.isnan(df_nuc_only["PanCK_mem_mean"].to_numpy(dtype=float)))

    df_feat = extract_cell_features(
        nuc_f,
        raw_f,
        ["PanCK"],
        scale_factor=1.0,
        cytoplasm_mask=cyto_f,
        compartments=["nuclear", "cytoplasm", "membrane", "nc_ratio"],
    )
    row_c1 = df_feat.loc[df_feat["ObjectNumber"] == 1].iloc[0]
    row_c2 = df_feat.loc[df_feat["ObjectNumber"] == 2].iloc[0]
    assert np.isnan(row_c1["PanCK_mem_mean"])
    assert np.isnan(row_c1["PanCK_nuclear_fraction"])
    assert row_c2["PanCK_nuc_mean"] == pytest.approx(50.0)
    assert row_c2["PanCK_cyto_mean"] == pytest.approx(50.0)
    assert row_c2["PanCK_nuclear_fraction"] == pytest.approx(16.0 / 100.0)

    # 4. Tiled ArtifactQC nonzero foreground quantiles
    sparse_canvas = np.zeros((100, 100), dtype=np.float32)
    sparse_canvas[10:30, 10:30] = np.linspace(120.0, 480.0, 400, dtype=np.float32).reshape(20, 20)
    fg_lo, fg_hi = _compute_fg_percentiles(sparse_canvas, p_low=1.0, p_high=99.5)
    assert fg_lo >= 120.0
    assert fg_hi > fg_lo

    monkeypatch.setattr(aqc, "_QC_TILE_SIZE_DS", 24)
    monkeypatch.setattr(aqc, "_QC_TILE_HALO_DS", 8)
    qc_img = np.zeros((2, 64, 64), dtype=np.float32)
    qc_img[0, 8:28, 8:28] = 150.0
    qc_img[1, 8:28, 8:28] = 140.0
    qc_img[0, 36:58, 36:58] = 950.0
    qc_img[1, 36:58, 36:58] = 20.0
    anns = [
        ArtifactAnnotation(
            sample_name="S_QC",
            class_name=QC_CLASS_VALID,
            polygon_yx=np.array([[10.0, 10.0], [10.0, 24.0], [24.0, 24.0], [24.0, 10.0]]),
        ),
        ArtifactAnnotation(
            sample_name="S_QC",
            class_name=QC_CLASS_ARTIFACT,
            polygon_yx=np.array([[38.0, 38.0], [38.0, 54.0], [54.0, 54.0], [54.0, 38.0]]),
        ),
    ]
    qc_model = train_artifact_classifier(
        {"S_QC": qc_img},
        anns,
        downsample=1,
        classifier_type="Random Forest",
    )
    assert all(lo > 0.0 for lo, _hi in qc_model.channel_norm_limits.values())
    qc_pred = predict_artifact_regions(qc_img, qc_model, min_area_px=16)
    assert qc_pred.exclusion_mask.shape == (64, 64)
    assert bool(qc_pred.exclusion_mask[45, 45]) is True
    assert bool(qc_pred.exclusion_mask[16, 16]) is False


def test_hitl_is_arcsinh_dim_subset_agnostic_eb_gating_studio_and_stage4_cache(
    monkeypatch: pytest.MonkeyPatch,
    qapp: Any,
) -> None:
    """Verify HITL is_arcsinh propagation on dim vmax<=5.5 subsets, marker-agnostic EB aligner, GatingStudioDialog GateDefinition & < zero-tie partition, and cached Stage 4 adjudication."""
    import iris_viewer.widgets.phenotyping.ensemble_studio_dialog as esd
    from iris_phenotyper.gating import GateDefinition, GatingHierarchyEngine
    from iris_phenotyper.hitl_ensemble.stage1_seeds import (
        apply_eb_core_aligner,
        apply_prior_calibrator,
        compute_prior_derived_features,
        fit_eb_core_aligner,
        fit_prior_calibrator,
    )
    from iris_phenotyper.hitl_ensemble.stage3_ensemble import Stage3Result
    from iris_viewer.widgets.phenotyping.gating_studio_dialog import GatingStudioDialog
    from iris_viewer.widgets.phenotyping.manual_gating import ManualGatingWidget

    # 1. HITL "is_arcsinh" propagation on dim linear subsets with vmax <= 5.5
    rng = np.random.default_rng(123)
    markers = ["M_EPI", "M_T", "M_CHK"]
    prior = pd.DataFrame(
        [
            [1, 0, 0],
            [1, 0, 1],
            [0, 1, 0],
        ],
        index=["Epi_Neg", "Epi_Chk", "T_Cell"],
        columns=markers,
    )
    fit_rows: List[Dict[str, Any]] = []
    for i in range(240):
        vals = [45.0, 1.0, 1.0] if i % 3 == 0 else ([45.0, 1.0, 35.0] if i % 3 == 1 else [1.0, 42.0, 1.0])
        fit_rows.append(
            {
                "file": "Core_Train",
                "M_EPI": vals[0] + float(rng.uniform(0.0, 2.0)),
                "M_T": vals[1] + float(rng.uniform(0.0, 2.0)),
                "M_CHK": vals[2] + float(rng.uniform(0.0, 2.0)),
                "voron_x": float((i % 16) * 20.0),
                "voron_y": float((i // 16) * 20.0),
            }
        )
    df_fit = pd.DataFrame(fit_rows)
    cal_ref = fit_prior_calibrator(df_fit, prior, cofactor=5.0)
    assert cal_ref["is_arcsinh"] is False
    cal_thresh_df = cal_ref["calibration_df"]
    assert bool(cal_thresh_df["is_arcsinh"].iloc[0]) is False

    # Dim linear subset where max photon intensity <= 5.0 (would be mis-guessed as already_arcsinh without propagation!)
    df_dim = pd.DataFrame(
        {
            "file": ["Core_Dim"] * 12,
            "M_EPI": np.linspace(0.5, 5.0, 12),
            "M_T": np.linspace(0.2, 3.0, 12),
            "M_CHK": np.linspace(0.1, 2.5, 12),
        }
    )
    assert float(df_dim[markers].to_numpy().max()) <= 5.5
    cal_dim_auto = apply_prior_calibrator(df_dim, cal_ref)
    expected_z_epi = np.arcsinh(df_dim["M_EPI"].to_numpy() / 5.0)
    np.testing.assert_allclose(
        cal_dim_auto["Z"]["M_EPI"].to_numpy(), expected_z_epi, atol=1e-6
    )

    feats_auto, _ = compute_prior_derived_features(df_dim, prior, cal_thresh_df)
    feats_explicit, _ = compute_prior_derived_features(
        df_dim, prior, cal_thresh_df, already_arcsinh=False
    )
    for k in feats_auto:
        np.testing.assert_allclose(feats_auto[k], feats_explicit[k], atol=1e-6)

    # 2. Marker-agnostic EB core aligner (zero hardcoded CK/PD-L1 names)
    eb_markers = ["EPCAM", "CD45", "LAG3", "B7H4", "FOXP3"]
    eb_prior = pd.DataFrame(
        [
            [1, 0, 0, 0, 0],
            [1, 0, 0, 1, 0],
            [0, 1, 1, 0, 0],
            [0, 1, 0, 0, 1],
        ],
        index=["Tumor_Base", "Tumor_B7H4", "Exhausted_T", "Treg"],
        columns=eb_markers,
    )
    eb_rows: List[Dict[str, Any]] = []
    for cname, g_mult, b7_bleed in (("RefCore", 1.0, 0.0), ("ShiftedCore", 1.8, 12.0)):
        for i in range(220):
            kind = i % 4
            v = np.array([1.2, 1.2, 1.2, 1.2, 1.2], dtype=float)
            if kind in (0, 1):
                v[0] = 65.0
                if kind == 1 and i % 8 == 1:
                    v[3] = 55.0
                else:
                    v[3] += b7_bleed
            elif kind == 2:
                v[1] = 60.0
                v[2] = 52.0
            else:
                v[1] = 58.0
                v[4] = 50.0
            if cname == "ShiftedCore":
                v = v * g_mult + np.array([3.5, 3.5, 3.5, 0.0, 3.5])
            v = np.clip(v + rng.normal(0.0, 0.25, size=len(eb_markers)), 0.1, None)
            rec = {m: float(val) for m, val in zip(eb_markers, v)}
            rec["file"] = cname
            rec["voron_x"] = float((i % 20) * 30.0)
            rec["voron_y"] = float((i // 20) * 30.0)
            eb_rows.append(rec)
    df_eb_all = pd.DataFrame(eb_rows)
    eb_aligner = fit_eb_core_aligner(
        df_eb_all[df_eb_all["file"] == "RefCore"], eb_prior, cofactor=5.0, already_arcsinh=False
    )
    assert eb_aligner["host_parents_map"]["B7H4"] == ["EPCAM"]
    df_eb_aligned, eb_diag = apply_eb_core_aligner(
        df_eb_all, eb_aligner, already_arcsinh=False
    )
    assert "parent_cond_bg_raw" in eb_diag.columns
    assert "pdl1_ck_bg_raw" not in eb_diag.columns
    shifted_gain = float(eb_diag.loc[eb_diag["file"] == "ShiftedCore", "gain"].iloc[0])
    assert 0.35 <= shifted_gain <= 0.80
    assert len(df_eb_aligned) == len(df_eb_all)

    # 3. GatingStudioDialog GateDefinition + strict `<` zero-tie partition (zero overlap at 0.0)
    df_gate = pd.DataFrame(
        {
            COL_SAMPLE: ["S1"] * 8,
            "ObjectNumber": list(range(1, 9)),
            COL_X: np.linspace(5.0, 40.0, 8),
            COL_Y: np.linspace(5.0, 40.0, 8),
            "CD3": [0.0, 0.0, 0.0, 0.0, 12.0, 15.0, 0.0, 18.0],
            "CD8": [0.0, 0.0, 14.0, 0.0, 0.0, 20.0, 0.0, 22.0],
            "Manual_Gate": ["Unassigned"] * 8,
        }
    )
    mg_widget = ManualGatingWidget()
    mg_widget.set_data(df_gate, markers=["CD3", "CD8"])
    studio_gate = GatingStudioDialog(mg_widget, host_widget=mg_widget)
    try:
        studio_gate.combo_scale.setCurrentText("Linear (Raw)")
        studio_gate.combo_x.setCurrentText("CD3")
        studio_gate.combo_y.setCurrentText("CD8")
        studio_gate.spin_tx.setValue(0.0)
        studio_gate.spin_ty.setValue(0.0)
        idx_all4 = studio_gate.combo_target_pop.findText("All 4 Subsets")
        if idx_all4 < 0:
            idx_all4 = next(
                i
                for i in range(studio_gate.combo_target_pop.count())
                if "All 4 Subsets" in studio_gate.combo_target_pop.itemText(i)
            )
        studio_gate.combo_target_pop.setCurrentIndex(idx_all4)
        studio_gate._apply_gate()
        qapp.processEvents()

        # At tx=0.0, ty=0.0 on non-negative data: (0.0, 0.0) cells belong strictly to CD3+ CD8+ (>= 0.0),
        # never overwritten by `< 0.0` negative quadrants!
        target_gate_col = studio_gate.combo_col.currentText()
        active_gate_df = mg_widget.get_active_dataframe()
        assert active_gate_df is not None
        assert active_gate_df.loc[0, target_gate_col] == "CD3+ CD8+"
        assert (active_gate_df[target_gate_col] == "CD3- CD8-").sum() == 0

        # Non-zero threshold check: verify all 4 child nodes store first-class GateDefinition with `<`
        studio_gate._clear_applied_gates()
        studio_gate.spin_tx.setValue(5.0)
        studio_gate.spin_ty.setValue(5.0)
        studio_gate.combo_target_pop.setCurrentIndex(idx_all4)
        studio_gate._apply_gate()
        qapp.processEvents()

        child_nodes = list(mg_widget.hierarchy_root.children)
        assert len(child_nodes) >= 3
        gate_defs = [n.gate_definition for n in child_nodes]
        assert all(isinstance(gd, GateDefinition) for gd in gate_defs)
        neg_defs = [gd for gd in gate_defs if gd is not None and "-" in gd.name]
        assert neg_defs and all(
            gd.direction == "<" or gd.direction_y == "<" for gd in neg_defs
        )

        # Headless replay via GatingHierarchyEngine reproduces identical assignments
        eng = GatingHierarchyEngine()
        for gd in gate_defs:
            if gd is not None:
                eng.add_gate(gd)
        active_after = mg_widget.get_active_dataframe()
        assert active_after is not None
        replayed = eng.assign_labels(df_gate[[COL_SAMPLE, "CD3", "CD8"]].copy())
        assert replayed.tolist() == active_after[target_gate_col].tolist()
    finally:
        studio_gate.close()
        studio_gate.deleteLater()
        mg_widget.close()
        mg_widget.deleteLater()
        qapp.processEvents()

    # 4. Cached Stage 4 adjudication in HITLEnsembleStudioDialog without micro-cluster rebuild
    n_s4 = 36
    df_s4 = pd.DataFrame(
        {
            "cell_id": np.arange(1, n_s4 + 1),
            "file": ["Core1"] * n_s4,
            "voron_x": np.linspace(10.0, 180.0, n_s4),
            "voron_y": np.linspace(15.0, 185.0, n_s4),
            "CD3": np.concatenate([np.full(18, 25.0), np.full(18, 1.0)]),
            "PanCK": np.concatenate([np.full(18, 1.0), np.full(18, 30.0)]),
            "ensemble_label": ["T_Cell"] * 18 + ["Tumor"] * 18,
            "candidate_label": ["T_Cell"] * 18 + ["Tumor"] * 18,
            "runner_up_label": ["Tumor"] * 18 + ["T_Cell"] * 18,
            "top2_candidates": ["T_Cell vs Tumor"] * 18 + ["Tumor vs T_Cell"] * 18,
            "ensemble_confidence": np.full(n_s4, 0.52),
            "ensemble_agreement": np.full(n_s4, 0.50),
            "top2_prob_margin": np.full(n_s4, 0.08),
            "max_conflict_score": np.full(n_s4, 0.40),
            "confidence_level": ["LOW"] * n_s4,
            "triage_reason": ["low_margin"] * n_s4,
            "triage_category": ["Borderline Margin"] * n_s4,
        }
    )
    probs_s4 = np.tile(np.array([[0.54, 0.46]], dtype=float), (n_s4, 1))
    probs_s4[18:] = np.array([0.46, 0.54])

    build_calls: List[int] = []
    orig_build_mc = esd.build_hitl_micro_clusters

    def _counted_build_mc(*args: Any, **kwargs: Any) -> Any:
        build_calls.append(1)
        return orig_build_mc(*args, **kwargs)

    monkeypatch.setattr(esd, "build_hitl_micro_clusters", _counted_build_mc)
    hitl_dlg = esd.HITLEnsembleStudioDialog(df=df_s4)
    try:
        s3_stub = Stage3Result(
            df_pred=df_s4.copy(),
            class_names=["T_Cell", "Tumor"],
            feature_names=["CD3", "PanCK"],
            ensemble_weights={"logreg": 1.0},
            ensemble_probs=probs_s4,
            triage_summary=pd.DataFrame(
                [{"confidence_level": "LOW", "triage_reason": "low_margin", "Count": n_s4}]
            ),
            pairwise_agreement=pd.DataFrame(
                [[1.0]], index=["logreg"], columns=["logreg"]
            ),
        )
        hitl_dlg._sync_df_working_from_stage3(s3_stub)
        hitl_dlg.stage3_res = s3_stub
        hitl_dlg.combo_queue_mode.setCurrentText("Expression Clusters")
        hitl_dlg._refresh_review_queue()
        qapp.processEvents()

        assert len(build_calls) == 1
        assert len(hitl_dlg._all_clusters) >= 1
        first_mc_cells = hitl_dlg._all_clusters[0].n_cells

        hitl_dlg.table_review_queue.selectRow(0)
        n_adj = hitl_dlg.adjudicate_from_dock("accept")
        qapp.processEvents()
        assert n_adj == first_mc_cells
        # Cache hit: adjudicating a cluster projects remaining clusters in O(K) with zero rebuilds!
        assert len(build_calls) == 1

        # Projecting Reviewed status view also reuses cached pending cluster records with zero rebuilds!
        hitl_dlg.combo_review_status.setCurrentText("Reviewed")
        qapp.processEvents()
        assert len(build_calls) == 1
        assert sum(mc.n_cells for mc in hitl_dlg._all_clusters) == first_mc_cells
    finally:
        hitl_dlg.close()
        hitl_dlg.deleteLater()
        qapp.processEvents()


def test_tma_two_stage_donor_stouffer_donor_summary_sem_omnibus_and_spatial_lda(
    monkeypatch: pytest.MonkeyPatch,
    qapp: Any,
) -> None:
    """Verify two-stage TMA donor Stouffer 1/sqrt(c_d) meta-Z, donor summary_df & Figure Studio SEM parity, multi-group omnibus guard, and Spatial-LDA max_iters=35 + n_cells>25k splu guard."""
    from iris_analyzer.density import compute_cell_density
    from iris_analyzer.interactions import _stouffer_unit_stack, run_cozi_interactions
    from iris_analyzer.neighborhoods import _admm_update_xi, run_spatial_lda
    from iris_analyzer.widgets.density_widget import CellDensityStudioDialog
    from iris_common.widgets.publication_studio import PlotStyleConfig

    # 1. Two-stage TMA donor Stouffer meta-Z: Donor1 has 5 cores, Donor2 has 1 core
    tma_cozi_rows: List[Dict[str, Any]] = []
    core_specs = [
        ("D1_C1", "Donor1", True),
        ("D1_C2", "Donor1", True),
        ("D1_C3", "Donor1", True),
        ("D1_C4", "Donor1", True),
        ("D1_C5", "Donor1", True),
        ("D2_C1", "Donor2", False),
    ]
    for s_idx, (core_name, donor_id, clustered) in enumerate(core_specs):
        local_rng = np.random.default_rng(500 + s_idx)
        for c_i in range(40):
            ct = "Tumor" if c_i < 20 else "CD8_T"
            if clustered:
                # Strong self-segregation (avoidance between Tumor and CD8_T)
                base_x = 20.0 if ct == "Tumor" else 140.0
                px = base_x + float(local_rng.normal(0.0, 8.0))
                py = 50.0 + float(local_rng.normal(0.0, 12.0))
            else:
                # Tight pairing between Tumor and CD8_T (enrichment)
                pair_k = c_i % 20
                px = float((pair_k % 5) * 35.0 + (0.0 if ct == "Tumor" else 1.5))
                py = float((pair_k // 5) * 35.0 + (0.0 if ct == "Tumor" else 1.5))
            tma_cozi_rows.append(
                {
                    COL_SAMPLE: core_name,
                    "donor_id": donor_id,
                    COL_X: px,
                    COL_Y: py,
                    COL_CELL_TYPE: ct,
                }
            )
    df_tma_cozi = pd.DataFrame(tma_cozi_rows)
    res_two_stage = run_cozi_interactions(
        df_tma_cozi,
        donor_col="donor_id",
        mode="knn",
        k=5,
        n_permutations=40,
        random_state=91,
    )
    rep = res_two_stage.replicates_df
    sub_pair = rep[(rep["source_type"] == "Tumor") & (rep["target_type"] == "CD8_T")]
    d1_zs = sub_pair.loc[sub_pair["donor_id"] == "Donor1", "z_score"].to_numpy(dtype=float)
    d2_zs = sub_pair.loc[sub_pair["donor_id"] == "Donor2", "z_score"].to_numpy(dtype=float)
    assert len(d1_zs) == 5 and len(d2_zs) == 1

    z_d1 = float(np.sum(d1_zs) / np.sqrt(5.0))
    z_d2 = float(d2_zs[0])
    expected_two_stage_z = float((z_d1 + z_d2) / np.sqrt(2.0))
    naive_core_pooled_z = float((np.sum(d1_zs) + z_d2) / np.sqrt(6.0))
    actual_meta_z = float(res_two_stage.z_matrix.loc["Tumor", "CD8_T"])
    assert actual_meta_z == pytest.approx(expected_two_stage_z, abs=1e-9)
    assert abs(actual_meta_z - naive_core_pooled_z) > 0.25
    assert _stouffer_unit_stack([np.array([[z_d1]]), np.array([[z_d2]])])[0, 0] == pytest.approx(
        expected_two_stage_z
    )

    # 2. Donor-level summary_df & CellDensityStudioDialog Figure Studio SEM parity
    den_rows: List[Dict[str, Any]] = []
    group_map_den: Dict[str, str] = {}
    image_shapes_den: Dict[str, Tuple[int, int]] = {}
    # Ctrl: 3 donors (DC1 has 5 cores -> unequal core counts), Treat: 3 donors (1 core each)
    donor_core_counts = [
        ("Ctrl", "DC1", 5, 10),
        ("Ctrl", "DC2", 1, 20),
        ("Ctrl", "DC3", 1, 30),
        ("Treat", "DT1", 1, 45),
        ("Treat", "DT2", 1, 55),
        ("Treat", "DT3", 1, 65),
    ]
    for grp, did, n_cores, cell_cnt in donor_core_counts:
        for c_i in range(n_cores):
            sname = f"{did}_Core{c_i + 1}"
            group_map_den[sname] = grp
            image_shapes_den[sname] = (100, 100)
            xs = np.linspace(5.0, 95.0, cell_cnt)
            ys = np.linspace(5.0, 95.0, cell_cnt)
            for k_i in range(cell_cnt):
                den_rows.append(
                    {
                        COL_SAMPLE: sname,
                        "donor_id": did,
                        COL_X: float(xs[k_i]),
                        COL_Y: float(ys[k_i]),
                        COL_CELL_TYPE: "Tumor",
                    }
                )
    df_den = pd.DataFrame(den_rows)
    den_res = compute_cell_density(
        df_den,
        group_map=group_map_den,
        donor_col="donor_id",
        image_shapes=image_shapes_den,
        area_mode="full_image",
        microns_per_pixel=1.0,
    )
    ctrl_sum = den_res.summary_df.loc[
        (den_res.summary_df["Group"] == "Ctrl") & (den_res.summary_df["cell_type"] == "Tumor")
    ].iloc[0]
    assert int(ctrl_sum["N_Samples"]) == 7
    assert int(ctrl_sum["N_Donors"]) == 3
    # Donor densities on 100x100 um^2 = 0.01 mm^2 bbox are 1000, 2000, 3000 cells/mm^2:
    # donor mean = 2000, donor SD = 1000, donor SEM = 1000 / sqrt(3) ~= 577.3503
    expected_donor_sem = 1000.0 / np.sqrt(3.0)
    assert float(ctrl_sum["Mean_Density"]) == pytest.approx(2000.0, rel=1e-3)
    assert float(ctrl_sum["SEM_Density"]) == pytest.approx(expected_donor_sem, rel=1e-3)

    studio_den = CellDensityStudioDialog(den_res)
    try:
        fig = Figure(figsize=(6, 4))
        axes = studio_den._plot_celltype_distribution(fig, PlotStyleConfig())
        ax = axes[0]
        err_containers = [c for c in ax.containers if isinstance(c, ErrorbarContainer)]
        assert len(err_containers) >= 2
        # First bar/errorbar corresponds to Group == "Ctrl" on cell_type == "Tumor"
        seg0 = err_containers[0].lines[2][0].get_segments()[0]
        drawn_half_err = 0.5 * float(abs(seg0[1, 1] - seg0[0, 1]))
        assert drawn_half_err == pytest.approx(float(ctrl_sum["SEM_Density"]), rel=1e-3)
    finally:
        plt.close("all")
        studio_den.close()
        studio_den.deleteLater()
        qapp.processEvents()

    # 3. Multi-group omnibus post-hoc guard (omnibus p >= 0.05 gates any pairwise q < 0.05 to ns/False)
    omn_rows: List[Dict[str, Any]] = []
    for i in range(6):
        omn_rows.append({COL_SAMPLE: f"G1_{i}", "Group": "G1", "Val": 4.8 + 0.05 * i})
        omn_rows.append({COL_SAMPLE: f"G2_{i}", "Group": "G2", "Val": 16.2 + 0.05 * i})
    for g_i in range(3, 12):
        for i, v in enumerate((2.0, 6.0, 10.5, 15.0, 19.0)):
            omn_rows.append({COL_SAMPLE: f"G{g_i}_{i}", "Group": f"G{g_i}", "Val": v + 0.001 * g_i})
    df_multi_grp = pd.DataFrame(omn_rows)
    gated_res = run_group_comparison(
        df_multi_grp,
        value_col="Val",
        group_col="Group",
        sample_col=COL_SAMPLE,
        test="kruskal",
        p_adjust="fdr_bh",
        pairs=[("G1", "G2")],
        _warn_donor=False,
    )
    assert len(gated_res) == 1
    r_g12 = gated_res[0]
    assert r_g12.omnibus_p_value is not None and r_g12.omnibus_p_value >= 0.05
    assert r_g12.q_value < 0.05
    assert r_g12.significant is False
    assert r_g12.significance_label == "ns"
    assert "Omnibus test non-significant" in r_g12.notes

    # 4. Spatial-LDA default max_iters=35 + n_cells > 25_000 splu guard
    sig_lda = inspect.signature(run_spatial_lda)
    assert sig_lda.parameters["max_iters"].default == 35

    n_big = 25_010
    rows_idx = np.arange(n_big - 1, dtype=np.int32)
    diff_big = sp.csr_matrix(
        (
            np.concatenate([np.ones(n_big - 1), -np.ones(n_big - 1)]),
            (
                np.concatenate([rows_idx, rows_idx]),
                np.concatenate([rows_idx, rows_idx + 1]),
            ),
        ),
        shape=(n_big - 1, n_big),
    )
    dtd_big = (diff_big.T @ diff_big).tocsc()
    xi_init = np.zeros((n_big, 2), dtype=np.float64)
    gamma_big = np.vstack(
        [
            np.tile([3.0, 1.0], (n_big // 2, 1)),
            np.tile([1.0, 3.0], (n_big - n_big // 2, 1)),
        ]
    ).astype(np.float64)

    splu_called: List[bool] = []

    def _forbid_splu(*_args: Any, **_kwargs: Any) -> Any:
        splu_called.append(True)
        raise AssertionError("splu must not be invoked when n_cells > 25_000")

    monkeypatch.setattr(spla, "cg", lambda *_a, **_k: (np.zeros(n_big, dtype=np.float64), -1))
    monkeypatch.setattr(spla, "splu", _forbid_splu)

    xi_out = _admm_update_xi(
        xi_init,
        gamma_big,
        diff_big,
        dtd_big,
        difference_penalty=0.25,
        target_conc=5.0,
        admm_rho=0.1,
        max_dirichlet_iters=2,
        max_admm_iters=1,
    )
    assert splu_called == []
    assert xi_out.shape == (n_big, 2)
    assert np.all(np.isfinite(xi_out))


def test_wsi_channel_subset_session_stale_master_phenotype_sync_and_mosaic_recolor(
    qapp: Any, tmp_path: Path
) -> None:
    """Verify virtual channel subsets, stale master_df drop, centralized phenotype writeback, and mosaic recolor."""
    from types import SimpleNamespace

    import napari

    from iris_viewer.app.controller import ViewerController
    from iris_viewer.app.services.batch_service import BatchService
    from iris_viewer.app.services.curation_service import CurationService
    from iris_viewer.app.services.image_service import _labels_layer_args
    from iris_viewer.widgets.phenotyping.gating_studio_dialog import GatingStudioDialog
    from iris_viewer.widgets.phenotyping.manual_gating import ManualGatingWidget

    # 1. Virtual WSI channel subsets survive normalized lookups and session round-trips
    st = ViewerAppState()
    st.selected_channel_indices = [0, 2]
    st.selected_channel_indices_map = {"WSI_A.ome.tiff": [1, 3, 4]}
    assert st.slice_selected_channels("WSI_A", da.zeros((6, 8, 8), chunks=(1, 8, 8))).shape == (3, 8, 8)
    assert st.slice_selected_channels("Small", np.zeros((6, 4, 4))).shape == (2, 4, 4)
    assert st.slice_selected_channels("Small", np.zeros((2, 4, 4))).shape == (2, 4, 4)
    assert st.slice_selected_channels("WSI_A", np.zeros((4, 4, 4))).shape == (4, 4, 4)
    assert st.slice_selected_channels("Small", np.zeros((4, 4))).shape == (4, 4)
    sess_path = tmp_path / "session.json"
    st.save_session(sess_path)
    restored, _raw = ViewerAppState.load_session(sess_path)
    assert restored.selected_channel_indices == [0, 2]
    assert restored.selected_channel_indices_map == {"WSI_A.ome.tiff": [1, 3, 4]}
    assert ViewerAppState().selected_channel_indices is None

    # Labels <= 16384 px stay native 2-D; only larger masks become multiscale
    small_data, small_kw = _labels_layer_args(
        np.zeros((4000, 32), dtype=np.uint16), {"name": "m"}, multiscale_threshold=16384
    )
    assert "multiscale" not in small_kw and isinstance(small_data, np.ndarray)
    _big_data, big_kw = _labels_layer_args(
        np.zeros((16385, 4), dtype=np.uint16), {"name": "m"}, multiscale_threshold=16384
    )
    assert big_kw.get("multiscale") is True

    # 2. A new features_df replaces a stale master_df so every module reads one cohort table
    st2 = ViewerAppState()
    st2.master_df = pd.DataFrame({COL_SAMPLE: ["S1"] * 3, "ObjectNumber": [1, 2, 3], COL_CELL_TYPE: ["T"] * 3})
    st2.master_adata = object()
    st2.resolved_dfs["S1"] = st2.master_df.copy()
    new_feats = pd.DataFrame({COL_SAMPLE: ["S1"] * 5, "ObjectNumber": [1, 2, 3, 4, 5], "CD3": np.arange(5.0)})
    st2.features_df = new_feats
    assert st2.drop_stale_master_table(new_feats) is True
    assert st2.master_df is None and st2.master_adata is None and not st2.resolved_dfs
    assert st2.get_active_df() is new_feats
    st2.master_df = new_feats.iloc[::-1].assign(**{COL_CELL_TYPE: "T"})
    assert st2.drop_stale_master_table(new_feats) is False and st2.master_df is not None
    for fn in (ViewerController._on_features_extracted, BatchService._finalize_live_cohort_state):
        assert "drop_stale_master_table" in inspect.getsource(fn)

    # 3. Gating Studio / Manual Gating writeback reaches suffix-variant resolved_dfs and AnnData
    st4 = ViewerAppState()
    st4.features_df = pd.DataFrame(
        {
            COL_SAMPLE: ["A.ome.tiff", "A.ome.tiff", "B_image.tiff", "B_image.tiff"],
            "ObjectNumber": [1, 2, 1, 2],
            COL_X: [1.0, 2.0, 3.0, 4.0],
            COL_Y: [1.0, 2.0, 3.0, 4.0],
            "Manual_Gate": ["Unassigned"] * 4,
        }
    )
    st4.resolved_dfs = {
        "A": st4.features_df.iloc[:2].assign(**{COL_SAMPLE: "A"}).reset_index(drop=True),
        "B": st4.features_df.iloc[2:].assign(**{COL_SAMPLE: "B"}).reset_index(drop=True),
    }
    st4.features_adata = SimpleNamespace(obs=pd.DataFrame(index=[str(i) for i in range(4)]))
    st4.celltype_colors = {"Tumor": "#FF0000", "tumor": "#FF0000"}
    viewer = napari.Viewer(show=False)
    ctx = SimpleNamespace(state=st4, viewer=viewer)
    mg = ManualGatingWidget(ctx=ctx)
    studio = GatingStudioDialog(host_widget=mg)
    try:
        st4.features_df["Manual_Gate"] = ["T cell", "B cell", "T cell", "Myeloid"]
        studio._sync_state_phenotype_column(st4.features_df, "Manual_Gate")
        assert st4.selected_phenotype_col == "Manual_Gate"
        assert st4.resolved_dfs["A"]["Manual_Gate"].tolist() == ["T cell", "B cell"]
        assert st4.resolved_dfs["B"]["Manual_Gate"].tolist() == ["T cell", "Myeloid"]
        assert list(st4.features_adata.obs["Manual_Gate"]) == ["T cell", "B cell", "T cell", "Myeloid"]
        for src_fn in (ManualGatingWidget._apply_gate, GatingStudioDialog._apply_subset_batch):
            src_txt = inspect.getsource(src_fn)
            assert "sync_phenotype_column" in src_txt or "_sync_state_phenotype_column" in src_txt

        # 4. Right-click curation recolors the Virtual Mosaic Centroids layer in place
        pts = viewer.add_points(
            np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]]),
            name="Centroids",
            metadata={
                "base_name": "Centroids",
                "layer_type": "centroids",
                "mosaic": True,
                "sample_names": ["A.ome.tiff", "A.ome.tiff", "B", "B"],
                "object_ids": [1, 2, 1, 2],
                "cell_phenotypes": ["T cell", "B cell", "T cell", "Myeloid"],
                "_iris_phenotype_legend": {"T cell": "#00FF00", "B cell": "#0000FF", "Myeloid": "#FFFF00"},
                "phenotype_visible": {"T cell": True, "B cell": True, "Myeloid": True},
                "phenotype_alpha": 0.7,
            },
        )
        CurationService(ctx).apply_quick_phenotype_change(2, "Tumor", "Manual_Gate", "B")
        assert st4.features_df["Manual_Gate"].tolist() == ["T cell", "B cell", "T cell", "Tumor"]
        assert st4.resolved_dfs["B"]["Manual_Gate"].tolist() == ["T cell", "Tumor"]
        assert st4.resolved_dfs["A"]["Verified_CellType"].tolist() == ["T cell", "B cell"]
        assert list(st4.features_adata.obs["Verified_CellType"]) == ["T cell", "B cell", "T cell", "Tumor"]
        assert len(viewer.layers) == 1
        assert pts.metadata["cell_phenotypes"] == ["T cell", "B cell", "T cell", "Tumor"]
        np.testing.assert_allclose(np.asarray(pts.face_color)[3, :3], [1.0, 0.0, 0.0])
        np.testing.assert_allclose(np.asarray(pts.face_color)[2, :3], [0.0, 1.0, 0.0])
        from iris_viewer.app.services.review_service import ReviewService

        for reload_fn in (
            ViewerController._on_train_artifact_classifier,
            ViewerController._on_predict_artifact_exclusions,
            ReviewService._reextract_curated_sample_features,
        ):
            assert "slice_selected_channels" in inspect.getsource(reload_fn)
    finally:
        studio.close()
        mg.close()
        viewer.close()
        qapp.processEvents()
