"""Comprehensive tests for subset guards, multi-channel tissue masks, explicit spatial geometries, elided legend, and Figure Studio scoping."""
from __future__ import annotations

import hashlib
import types
from pathlib import Path
from typing import Any, List, Sequence, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import tifffile
from matplotlib.backend_bases import MouseEvent
from matplotlib.figure import Figure
from qtpy.QtCore import Qt
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QDialog, QDockWidget, QMainWindow, QMessageBox, QWidget

from iris_analyzer import (
    compute_cell_density,
    compute_clipped_voronoi_cells,
    compute_local_shannon_diversity,
    generate_intensity_tissue_mask_and_polygons,
    load_tissue_mask_bundle,
    rasterize_roi_polygons_to_mask,
    save_tissue_mask_bundle,
)
from iris_analyzer.density import build_shapely_region
from iris_analyzer.graph import build_spatial_graph
from iris_analyzer.interactions import run_pairwise_interactions
from iris_analyzer.widgets.density_widget import (
    DENSITY_GEOMETRY_CHOICES,
    GEOMETRY_AUTO,
    GEOMETRY_CENTROID,
    GEOMETRY_MASK,
    GEOMETRY_VORONOI,
    RENDER_GEOMETRY_CHOICES,
    CellDensityStudioDialog,
)
from iris_analyzer.widgets.interactions_widget import (
    SHELL_GEOMETRY_CHOICES,
    PairwiseInteractionStudioDialog,
)
from iris_common.widgets.publication_studio import (
    THEME_PRESETS,
    PlotStyleConfig,
    PublicationPlotStudioDialog,
    TabbedPublicationStudioDialog,
    _SafeNavigationToolbar,
    apply_plot_style,
    create_safe_navigation_toolbar,
)
from iris_viewer.app.controller import ViewerController
from iris_viewer.app.services import image_service as image_service_mod
from iris_viewer.app.services.image_service import standardize_directory_samples
from iris_viewer.core.state import ViewerAppState
from iris_viewer.engine.disagreement import compute_model_disagreement
from iris_viewer.io import loaders as loaders_mod
from iris_viewer.io.loaders import (
    discover_sample_sources,
    is_standardized_image_path,
    is_subset_sample_source,
    probe_channel_count,
    probe_ome_channel_names,
    select_reference_sample_name,
    strip_subset_suffix,
    validate_directory_sample_sources,
)
from iris_viewer.widgets.config_dialogs import ViewerPanelConfigDialog
from iris_viewer.widgets.legend import ViewerLegendWidget
from iris_viewer.widgets.marker_expression.dialog import MarkerExpressionDialog
from iris_viewer.widgets.phenotyping.diagnostics_dialog import PhenotyperDiagnosticDialog
from iris_viewer.widgets.phenotyping.ensemble_studio_dialog import HITLEnsembleStudioDialog
from iris_viewer.widgets.phenotyping.gating_studio_dialog import GatingStudioDialog
from iris_viewer.widgets.segmentation_studio_dialog import SegmentationStudioDialog


def _pump_until(qapp, predicate, timeout_s: float = 15.0) -> None:
    """Process Qt events until *predicate()* returns True or timeout expires."""
    import time

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        qapp.processEvents()
        if predicate():
            return
        QTest.qWait(25)
    qapp.processEvents()
    assert predicate(), "Timed out waiting for async Qt condition."


def _close_controller(qapp, ctrl: ViewerController) -> None:
    """Drain active workers, close child popups, and tear down ViewerController."""
    if ctrl is None:
        return
    try:
        sp = getattr(ctrl, "segmentation_panel", None)
        if sp is not None and getattr(sp, "popup_dialog", None) is not None:
            sp.popup_dialog.close()
        pp = getattr(ctrl, "phenotyper_panel", None)
        if pp is not None:
            for attr in ("ensemble_studio_dialog", "iris_grid_dialog"):
                dlg = getattr(pp, attr, None)
                if dlg is not None:
                    dlg.close()
        ap = getattr(ctrl, "analyzer_panel", None)
        if ap is not None:
            for attr in (
                "density_widget",
                "proportion_widget",
                "interactions_widget",
                "neighborhoods_widget",
            ):
                sub = getattr(ap, attr, None)
                pop = getattr(sub, "popup_dialog", None) if sub is not None else None
                if pop is not None:
                    pop.close()
    except Exception:
        pass
    try:
        QTest.qWait(260)
        qapp.processEvents()
    except Exception:
        pass
    try:
        _pump_until(qapp, lambda: len(getattr(ctrl, "_active_workers", [])) == 0, timeout_s=8.0)
    except AssertionError:
        pass
    try:
        ctrl.viewer.close()
    finally:
        qapp.processEvents()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_standardized_ome_tiff(
    path: Path,
    markers: Sequence[str],
    *,
    shape: Tuple[int, int] = (24, 24),
    seed: int = 1,
) -> Path:
    """Write a deterministic CYX OME-TIFF at *path*."""
    h, w = int(shape[0]), int(shape[1])
    arr = np.zeros((len(markers), h, w), dtype=np.uint16)
    yy, xx = np.mgrid[0:h, 0:w]
    for c_idx in range(len(markers)):
        arr[c_idx] = (100 * seed + 25 * (c_idx + 1) + (xx * 3 + yy * 5) % 200).astype(
            np.uint16
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(
        str(path),
        arr,
        ome=True,
        photometric="minisblack",
        metadata={"axes": "CYX", "Channel": {"Name": list(markers)}},
    )
    return path


def _make_complementary_bilobe_image(
    shape: Tuple[int, int] = (120, 160),
) -> np.ndarray:
    """Build 3-channel synthetic image with Ch0 left lobe + hole, dim Ch1, Ch2 right lobe."""
    h, w = int(shape[0]), int(shape[1])
    img = np.full((3, h, w), 8.0, dtype=np.float32)

    # Ch 0: left lobe with interior unstained lumen hole and soft periphery halo
    img[0, 16:104, 12:76] = 280.0
    img[0, 20:100, 16:72] = 1200.0
    # Interior unstained lumen hole across all channels (20 x 20 = 400 px)
    img[0, 48:68, 34:54] = 0.0
    img[1, 48:68, 34:54] = 0.0
    img[2, 48:68, 34:54] = 0.0

    # Small isolated 8x10 = 80 px island on Ch 0 for min_area_px testing
    img[0, 6:14, 10:20] = 1100.0

    # Ch 2: right lobe (completely absent in Ch 0)
    img[2, 16:104, 84:148] = 280.0
    img[2, 20:100, 88:144] = 1250.0
    return img


def test_zero_rewrite_loading_subset_reuse_and_conflict_guard(
    qapp: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify zero-rewrite standardized loading, clean *_subset_image reuse, and mismatch warning guard."""
    markers_17 = [f"M{i:02d}" for i in range(1, 18)]
    markers_15 = markers_17[:15]

    full_dir = tmp_path / "cohort_17ch"
    p1 = _write_standardized_ome_tiff(
        full_dir / "A1_r1c3_ALL_NM_image.tiff", markers_17, shape=(20, 20), seed=1
    )
    p2 = _write_standardized_ome_tiff(
        full_dir / "A1_r1c4_ALL_NM_image.tiff", markers_17, shape=(20, 20), seed=2
    )
    orig_mtimes = {p1: p1.stat().st_mtime_ns, p2: p2.stat().st_mtime_ns}
    orig_hashes = {p1: _sha256(p1), p2: _sha256(p2)}

    write_calls: List[Tuple[str, str]] = []
    real_writer_loaders = loaders_mod.write_standardized_image_tiff
    real_writer_svc = image_service_mod.write_standardized_image_tiff

    def _spy_writer(*args: Any, **kwargs: Any) -> Path:
        out_p = Path(args[1]) if len(args) > 1 else Path(kwargs["out_path"])
        write_calls.append((str(args[0]), str(out_p)))
        return real_writer_loaders(*args, **kwargs)

    monkeypatch.setattr(loaders_mod, "write_standardized_image_tiff", _spy_writer)
    monkeypatch.setattr(image_service_mod, "write_standardized_image_tiff", _spy_writer)

    # 1. Headless standardize_directory_samples with None or full 17 indices writes ZERO bytes
    sources_17 = discover_sample_sources(full_dir)
    out_none = standardize_directory_samples(sources_17, None, markers_17)
    out_full = standardize_directory_samples(sources_17, list(range(17)), markers_17)
    assert out_none["A1_r1c3_ALL_NM"] == p1
    assert out_full["A1_r1c4_ALL_NM"] == p2
    assert write_calls == []
    assert p1.stat().st_mtime_ns == orig_mtimes[p1]
    assert p2.stat().st_mtime_ns == orig_mtimes[p2]

    # 2. ImageService.on_load_directory accepting all 17 channels writes ZERO bytes
    def _accept_all_17(dlg_self: ViewerPanelConfigDialog) -> Any:
        dlg_self._validate_and_accept()
        return QDialog.Accepted

    monkeypatch.setattr(ViewerPanelConfigDialog, "exec", _accept_all_17)

    ctrl = ViewerController(show=False)
    try:
        ctrl.image_svc.on_load_directory(str(full_dir))
        _pump_until(
            qapp,
            lambda: ctrl.state.raw_image is not None and len(ctrl._active_workers) == 0,
        )
        assert write_calls == []
        assert p1.stat().st_mtime_ns == orig_mtimes[p1]
        assert p2.stat().st_mtime_ns == orig_mtimes[p2]
        assert _sha256(p1) == orig_hashes[p1]
        assert _sha256(p2) == orig_hashes[p2]
        assert ctrl.state.file_map["A1_r1c3_ALL_NM"] == p1
        assert ctrl.state.file_map["A1_r1c4_ALL_NM"] == p2
        assert ctrl.state.raw_image.shape[0] == 17

        # 3. Subsetting 17 -> 15 channels writes <sample>_subset_image.tiff once
        def _accept_subset_15(dlg_self: ViewerPanelConfigDialog) -> Any:
            for ch_idx in (15, 16):
                item = dlg_self.table.item(ch_idx, 0)
                if item is not None:
                    item.setCheckState(Qt.Unchecked)
            dlg_self._validate_and_accept()
            return QDialog.Accepted

        monkeypatch.setattr(ViewerPanelConfigDialog, "exec", _accept_subset_15)
        ctrl.state.markers = []
        ctrl.state._directory_loaded_once = False
        ctrl.image_svc.on_load_directory(str(full_dir))
        _pump_until(
            qapp,
            lambda: len(ctrl._active_workers) == 0
            and ctrl.state.raw_image is not None
            and ctrl.state.raw_image.shape[0] == 15,
        )

        sub1 = full_dir / "A1_r1c3_ALL_NM_subset_image.tiff"
        sub2 = full_dir / "A1_r1c4_ALL_NM_subset_image.tiff"
        assert sub1.is_file() and sub2.is_file()
        assert len(write_calls) == 2
        assert probe_channel_count(sub1) == 15
        assert probe_ome_channel_names(sub1) == markers_15
        assert _sha256(p1) == orig_hashes[p1]
        assert _sha256(p2) == orig_hashes[p2]
        assert list(full_dir.glob("*_subset_subset*")) == []

        # Repeat identical 15-marker subset -> reuses *_subset_image.tiff with ZERO rewriting
        sub1_mtime = sub1.stat().st_mtime_ns
        sub2_mtime = sub2.stat().st_mtime_ns
        sub1_hash = _sha256(sub1)
        write_calls.clear()

        reused_map = standardize_directory_samples(sources_17, list(range(15)), markers_17)
        assert reused_map["A1_r1c3_ALL_NM"] == sub1
        assert reused_map["A1_r1c4_ALL_NM"] == sub2
        assert write_calls == []
        assert sub1.stat().st_mtime_ns == sub1_mtime
        assert sub2.stat().st_mtime_ns == sub2_mtime
        assert _sha256(sub1) == sub1_hash
        assert list(full_dir.glob("*_subset_subset*")) == []

        # 4. Separate folder containing only *_subset_image.tiff loads cleanly with zero rewrites
        sep_subset_dir = tmp_path / "subset_only_15ch"
        sep_subset_dir.mkdir(parents=True, exist_ok=True)
        sep_sub1 = sep_subset_dir / sub1.name
        sep_sub2 = sep_subset_dir / sub2.name
        sep_sub1.write_bytes(sub1.read_bytes())
        sep_sub2.write_bytes(sub2.read_bytes())
        assert is_standardized_image_path(sep_sub1)
        assert is_subset_sample_source("A1_r1c3_ALL_NM_subset")
        assert strip_subset_suffix("A1_r1c3_ALL_NM_subset") == "A1_r1c3_ALL_NM"

        monkeypatch.setattr(ViewerPanelConfigDialog, "exec", _accept_all_17)
        ctrl.state.markers = []
        ctrl.state._directory_loaded_once = False
        ctrl.image_svc.on_load_directory(str(sep_subset_dir))
        _pump_until(
            qapp,
            lambda: len(ctrl._active_workers) == 0 and ctrl.state.raw_image is not None,
        )
        assert write_calls == []
        assert list(sep_subset_dir.glob("*_subset_subset*")) == []

        # Protected-input fallback on a subset file never produces *_subset_subset_image.tiff
        monkeypatch.setattr(loaders_mod, "write_standardized_image_tiff", real_writer_loaders)
        fallback_out = real_writer_svc(
            sep_sub1,
            sep_sub1,
            selected_indices=list(range(12)),
            channel_names=markers_15[:12],
        )
        assert "_subset_subset" not in fallback_out.name
        assert fallback_out.name == "A1_r1c3_ALL_NM_subset_2_image.tiff"

        # 5. Mixed folder (A1_r1c3_ALL_NM_subset_image.tiff 15ch + A1_r1c3_ALL_NM_image.tiff 17ch)
        #    pops QMessageBox.warning mentioning the subset file and advising removal/separate folder
        mixed_sources = discover_sample_sources(full_dir)
        assert select_reference_sample_name(mixed_sources) == "A1_r1c3_ALL_NM"
        conflict = validate_directory_sample_sources(mixed_sources)
        assert conflict is not None
        assert conflict["kind"] == "subset_conflict"
        assert "A1_r1c3_ALL_NM_subset_image.tiff" in conflict["message"]

        warnings_seen: List[Tuple[str, str]] = []
        monkeypatch.setattr(
            QMessageBox,
            "warning",
            staticmethod(
                lambda _parent, title, text, *_args, **_kw: warnings_seen.append(
                    (str(title), str(text))
                )
                or QMessageBox.Ok
            ),
        )

        prev_file_map = dict(ctrl.state.file_map)
        prev_markers = list(ctrl.state.markers)
        ctrl.state.markers = []
        ctrl.state._directory_loaded_once = False
        ctrl.image_svc.on_load_directory(str(full_dir))
        qapp.processEvents()

        assert len(warnings_seen) == 1
        warn_title, warn_text = warnings_seen[0]
        assert "A1_r1c3_ALL_NM_subset_image.tiff" in warn_text
        assert "remove" in warn_text.lower() or "separate" in warn_text.lower()
        assert "separate" in warn_text.lower()
        assert ctrl.state.file_map == prev_file_map
        assert prev_markers

        # Also guard MultiSampleService.add_samples_to_canvas against mixed channel counts
        ctrl.state.sample_sources = mixed_sources
        ctrl.state.file_map = {k: v.primary_path for k, v in mixed_sources.items()}
        ctrl.multi_sample_svc.add_samples_to_canvas(
            ["A1_r1c3_ALL_NM", "A1_r1c3_ALL_NM_subset"]
        )
        qapp.processEvents()
        assert len(warnings_seen) == 2
        assert "A1_r1c3_ALL_NM_subset_image.tiff" in warnings_seen[1][1]
    finally:
        _close_controller(qapp, ctrl)


def test_multichannel_intensity_tissue_mask_parameters_headless(tmp_path: Path) -> None:
    """Verify multi-channel max-projection tissue masking across methods, params, and bundle I/O."""
    img = _make_complementary_bilobe_image((120, 160))

    # Multi-channel [0, 2] captures BOTH lobes & interior lumen across otsu, triangle, li
    for method in ("otsu", "triangle", "li"):
        mask_both, incl_both, excl_both = generate_intensity_tissue_mask_and_polygons(
            img,
            channel_indices=[0, 2],
            method=method,
            threshold_scale=1.0,
            gaussian_sigma=1.5,
            min_area_px=200,
            min_hole_area_px=100,
        )
        assert mask_both.shape == (120, 160)
        assert int(mask_both[58, 25]) == 1, f"{method}: left lobe missing"
        assert int(mask_both[58, 120]) == 1, f"{method}: right lobe missing"
        assert int(mask_both[58, 44]) == 0, f"{method}: interior lumen hole not excluded"
        assert len(incl_both) >= 2
        assert len(excl_both) >= 1

        # Single-channel [0] misses right lobe; [2] misses left lobe
        mask_ch0, _, _ = generate_intensity_tissue_mask_and_polygons(
            img,
            channel_indices=[0],
            method=method,
            threshold_scale=1.0,
            gaussian_sigma=1.5,
            min_area_px=200,
            min_hole_area_px=100,
        )
        mask_ch2, _, _ = generate_intensity_tissue_mask_and_polygons(
            img,
            channel_indices=[2],
            method=method,
            threshold_scale=1.0,
            gaussian_sigma=1.5,
            min_area_px=200,
            min_hole_area_px=100,
        )
        assert int(mask_ch0[58, 25]) == 1 and int(mask_ch0[58, 120]) == 0
        assert int(mask_ch2[58, 120]) == 1 and int(mask_ch2[58, 25]) == 0
        assert int(mask_both.sum()) > int(mask_ch0.sum())

    # threshold_scale measurably alters tissue area (soft halo captured at 0.35x, rejected at 1.6x)
    mask_low_t, _, _ = generate_intensity_tissue_mask_and_polygons(
        img,
        channel_indices=[0, 2],
        method="otsu",
        threshold_scale=0.35,
        gaussian_sigma=1.0,
        min_area_px=200,
        min_hole_area_px=100,
    )
    mask_high_t, _, _ = generate_intensity_tissue_mask_and_polygons(
        img,
        channel_indices=[0, 2],
        method="otsu",
        threshold_scale=1.60,
        gaussian_sigma=1.0,
        min_area_px=200,
        min_hole_area_px=100,
    )
    assert int(mask_low_t.sum()) > int(mask_high_t.sum())

    # gaussian_sigma alters tissue area & hole edge smoothing
    mask_s0, _, _ = generate_intensity_tissue_mask_and_polygons(
        img,
        channel_indices=[0, 2],
        method="otsu",
        threshold_scale=1.0,
        gaussian_sigma=0.0,
        min_area_px=200,
        min_hole_area_px=100,
    )
    mask_s6, _, _ = generate_intensity_tissue_mask_and_polygons(
        img,
        channel_indices=[0, 2],
        method="otsu",
        threshold_scale=1.0,
        gaussian_sigma=6.0,
        min_area_px=200,
        min_hole_area_px=100,
    )
    assert int(mask_s0.sum()) != int(mask_s6.sum())

    # min_area_px retains vs removes the 80 px isolated island
    mask_keep_isl, _, _ = generate_intensity_tissue_mask_and_polygons(
        img,
        channel_indices=[0, 2],
        method="otsu",
        threshold_scale=1.0,
        gaussian_sigma=0.5,
        min_area_px=30,
        min_hole_area_px=100,
    )
    mask_drop_isl, _, _ = generate_intensity_tissue_mask_and_polygons(
        img,
        channel_indices=[0, 2],
        method="otsu",
        threshold_scale=1.0,
        gaussian_sigma=0.5,
        min_area_px=300,
        min_hole_area_px=100,
    )
    assert int(mask_keep_isl[10, 15]) == 1
    assert int(mask_drop_isl[10, 15]) == 0
    assert int(mask_keep_isl.sum()) > int(mask_drop_isl.sum())

    # min_hole_area_px preserves vs fills the 400 px lumen hole
    mask_keep_hole, incl_h, excl_h = generate_intensity_tissue_mask_and_polygons(
        img,
        channel_indices=[0, 2],
        method="otsu",
        threshold_scale=1.0,
        gaussian_sigma=0.5,
        min_area_px=300,
        min_hole_area_px=100,
    )
    mask_fill_hole, _, excl_none = generate_intensity_tissue_mask_and_polygons(
        img,
        channel_indices=[0, 2],
        method="otsu",
        threshold_scale=1.0,
        gaussian_sigma=0.5,
        min_area_px=300,
        min_hole_area_px=1000,
    )
    assert len(excl_h) >= 1 and int(mask_keep_hole[58, 44]) == 0
    assert excl_none == [] and int(mask_fill_hole[58, 44]) == 1
    assert int(mask_fill_hole.sum()) > int(mask_keep_hole.sum())

    # Bundle save/load & rasterizer round-trip
    raster = rasterize_roi_polygons_to_mask((120, 160), incl_h, excl_h)
    assert raster.dtype == np.uint8 and int(raster[58, 44]) == 0 and int(raster[58, 25]) == 1
    tiff_p, json_p = save_tissue_mask_bundle(
        tmp_path / "lobe_bundle.tiff",
        incl_h,
        excl_h,
        shape_hw=(120, 160),
        sample_name="S1",
        microns_per_pixel=0.5,
    )
    assert tiff_p.is_file() and json_p.is_file()
    loaded_json = load_tissue_mask_bundle(json_p)
    assert len(loaded_json["rois"]) == 1
    assert len(loaded_json["rois"][0].inclusion_polygons) == len(incl_h)
    assert len(loaded_json["rois"][0].exclusion_polygons) == len(excl_h)


@pytest.mark.slow_regression
def test_density_tissue_mask_legend_editing_and_persistence_e2e(
    qapp: Any,
    tmp_path: Path,
) -> None:
    """E2E GUI test for multi-channel tissue mask controls, units, Legend editing, live Shapes sync, and persistence."""
    markers = ["ChA", "ChB", "ChC"]
    img = _make_complementary_bilobe_image((120, 160))
    img_u16 = np.clip(img, 0, 65535).astype(np.uint16)

    img_dir = tmp_path / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(
        str(img_dir / "S1.ome.tif"),
        img_u16,
        photometric="minisblack",
        metadata={"axes": "CYX", "Channel": {"Name": markers}},
    )

    cell_rows = [
        {"Image": "S1", "ObjectNumber": 1, "Pos_X": 24.0, "Pos_Y": 32.0, "cell_type": "Tumor"},
        {"Image": "S1", "ObjectNumber": 2, "Pos_X": 62.0, "Pos_Y": 85.0, "cell_type": "Tumor"},
        {"Image": "S1", "ObjectNumber": 3, "Pos_X": 100.0, "Pos_Y": 35.0, "cell_type": "CD8_T"},
        {"Image": "S1", "ObjectNumber": 4, "Pos_X": 130.0, "Pos_Y": 80.0, "cell_type": "CD8_T"},
    ]
    anno_csv = tmp_path / "cells.csv"
    pd.DataFrame(cell_rows).to_csv(anno_csv, index=False)

    ctrl = ViewerController(show=False)
    try:
        QTest.qWait(240)
        qapp.processEvents()
        sources = discover_sample_sources(img_dir)
        ctrl.state.image_dir = img_dir
        ctrl.state.sample_sources = sources
        ctrl.state.markers = list(markers)
        ctrl.state.file_map = standardize_directory_samples(sources, None, markers)
        ctrl.state._directory_loaded_once = True
        ctrl.control_widget.update_sample_list(["S1"])
        ctrl.comparison_widget.update_sample_list(["S1"])
        ctrl.image_svc.on_sample_selected("S1")
        _pump_until(
            qapp,
            lambda: len(ctrl._active_workers) == 0 and ctrl.state.raw_image is not None,
        )
        ctrl.annotation_svc.load_annotation_file(str(anno_csv), show_dialog=False)
        qapp.processEvents()

        panel = ctrl.analyzer_panel
        panel.switch_tab(0)
        dw = panel.density_widget
        dw.combo_area_mode.setCurrentText("Auto Intensity Mask")
        qapp.processEvents()

        # Multi-channel selection via QMenu / API
        dw.set_selected_tissue_channels([0, 2])
        assert dw.get_selected_tissue_channels() == [0, 2]
        checked_data = [
            int(act.data()) for act in dw._tissue_channel_actions if act.isChecked()
        ]
        assert checked_data == [0, 2]
        assert "ChA" in dw.btn_tissue_channels.text() and "ChC" in dw.btn_tissue_channels.text()

        # px / px^2 <-> um / um^2 unit calibration conversion
        dw.spin_tissue_sigma.setValue(2.0)
        dw.spin_min_tissue_area.setValue(300.0)
        dw.spin_min_hole_area.setValue(100.0)
        assert dw.spin_tissue_sigma.suffix() == " px"
        assert dw.spin_min_tissue_area.suffix() == " px\u00b2"
        assert dw.spin_min_hole_area.suffix() == " px\u00b2"

        ctrl.control_widget.spin_scale.setValue(0.5)
        ctrl.control_widget.activate_um_calibration()
        qapp.processEvents()
        assert dw.spin_tissue_sigma.suffix() == " \u00b5m"
        assert dw.spin_tissue_sigma.value() == pytest.approx(1.0)
        assert dw.spin_min_tissue_area.suffix() == " \u00b5m\u00b2"
        assert dw.spin_min_tissue_area.value() == pytest.approx(75.0)
        assert dw.spin_min_hole_area.suffix() == " \u00b5m\u00b2"
        assert dw.spin_min_hole_area.value() == pytest.approx(25.0)

        ctrl.control_widget.reset_scale_to_px()
        qapp.processEvents()
        assert dw.spin_tissue_sigma.suffix() == " px"
        assert dw.spin_tissue_sigma.value() == pytest.approx(2.0)
        assert dw.spin_min_tissue_area.value() == pytest.approx(300.0)
        assert dw.spin_min_hole_area.value() == pytest.approx(100.0)

        # Tune parameters & click Generate Mask
        dw.combo_thresh.setCurrentText("otsu")
        dw.spin_thresh_scale.setValue(1.0)
        dw.spin_tissue_sigma.setValue(0.5)
        dw.btn_auto_tissue.click()
        qapp.processEvents()

        assert len(dw.rois) == 1
        assert len(dw.rois[0].inclusion_polygons) >= 2
        assert len(dw.rois[0].exclusion_polygons) >= 1

        # Verify BOTH inclusion & exclusion layers in Napari & Legend -> Segmentation Masks
        incl_lyr = ctrl.viewer.layers["Density Inclusion ROIs"]
        excl_lyr = ctrl.viewer.layers["Density Exclusion Holes"]
        seg_names = {r.name: r for r in ctrl.legend_widget.seg_rows}
        assert "Density Inclusion ROIs" in seg_names
        assert "Density Exclusion Holes" in seg_names

        # Clicking either Legend row selects and activates its Shapes layer in select mode
        excl_row = seg_names["Density Exclusion Holes"]
        incl_row = seg_names["Density Inclusion ROIs"]
        excl_lyr.visible = False
        excl_lyr.mode = "pan_zoom"
        QTest.mouseClick(excl_row.label, Qt.LeftButton)
        qapp.processEvents()
        assert ctrl.viewer.layers.selection.active is excl_lyr
        assert excl_lyr.visible is True
        assert excl_lyr.mode == "select"

        QTest.mouseClick(incl_row.label, Qt.LeftButton)
        qapp.processEvents()
        assert ctrl.viewer.layers.selection.active is incl_lyr
        assert incl_lyr.visible is True
        assert incl_lyr.mode == "select"

        # Compute density with hole, then delete exclusion hole directly on Napari Shapes layer
        res_with_hole = dw.compute_density()
        assert res_with_hole is not None
        area_with_hole = float(res_with_hole.roi_areas_df["Pixel_Area"].sum())

        excl_lyr.data = []
        qapp.processEvents()
        assert len(dw.rois) == 1
        assert dw.rois[0].exclusion_polygons == []

        res_no_hole = dw.compute_density()
        assert res_no_hole is not None
        area_no_hole = float(res_no_hole.roi_areas_df["Pixel_Area"].sum())
        assert area_no_hole > area_with_hole + 100.0

        # Regenerate with hole -> Save Mask (.tiff + .json) -> Clear -> Load Mask round-trip
        dw.btn_auto_tissue.click()
        qapp.processEvents()
        expected_incl_count = len(dw.rois[0].inclusion_polygons)
        expected_excl_count = len(dw.rois[0].exclusion_polygons)
        assert expected_excl_count >= 1

        save_target = tmp_path / "saved_masks" / "s1_tissue.tiff"
        saved_pairs = dw.save_tissue_mask_to_path(save_target)
        assert len(saved_pairs) == 1
        saved_tiff, saved_json = saved_pairs[0]
        assert saved_tiff.is_file() and saved_json.is_file()

        saved_arr = tifffile.imread(str(saved_tiff))
        assert saved_arr.shape == (120, 160)
        assert int(saved_arr[58, 44]) == 0
        assert int(saved_arr[58, 25]) == 1

        dw.clear_rois()
        qapp.processEvents()
        assert dw.rois == []
        assert len(excl_lyr.data) == 0

        loaded_from_json = dw.load_tissue_mask_from_path(saved_json)
        qapp.processEvents()
        assert len(loaded_from_json) == 1
        assert len(dw.rois[0].inclusion_polygons) == expected_incl_count
        assert len(dw.rois[0].exclusion_polygons) == expected_excl_count
        assert len(excl_lyr.data) == expected_excl_count

        # Verify TIFF path also resolves sibling JSON bundle cleanly
        dw.clear_rois()
        loaded_from_tiff = dw.load_tissue_mask_from_path(saved_tiff)
        assert len(loaded_from_tiff) == 1
        assert len(dw.rois[0].exclusion_polygons) == expected_excl_count
    finally:
        _close_controller(qapp, ctrl)


@pytest.mark.slow_regression
def test_explicit_geometry_modes_voronoi_radius_and_shannon_diversity_e2e(
    qapp: Any,
    tmp_path: Path,
) -> None:
    """Verify 3 explicit geometries, spin_voronoi_radius effects, streamlined overlays, and Shannon diversity."""
    # 1. Headless local Shannon diversity: mixed region (H > 0.5) vs pure region (H == 0.0)
    mixed_rows = [
        {"Image": "S1", "ObjectNumber": 1, "Pos_X": 30.0, "Pos_Y": 30.0, "cell_type": "Tumor"},
        {"Image": "S1", "ObjectNumber": 2, "Pos_X": 40.0, "Pos_Y": 30.0, "cell_type": "CD8_T"},
        {"Image": "S1", "ObjectNumber": 3, "Pos_X": 30.0, "Pos_Y": 40.0, "cell_type": "Macrophage"},
        {"Image": "S1", "ObjectNumber": 4, "Pos_X": 40.0, "Pos_Y": 40.0, "cell_type": "Tumor"},
        {"Image": "S1", "ObjectNumber": 5, "Pos_X": 35.0, "Pos_Y": 35.0, "cell_type": "CD8_T"},
        {"Image": "S1", "ObjectNumber": 6, "Pos_X": 45.0, "Pos_Y": 35.0, "cell_type": "Macrophage"},
    ]
    pure_rows = [
        {"Image": "S1", "ObjectNumber": 7, "Pos_X": 220.0, "Pos_Y": 220.0, "cell_type": "Tumor"},
        {"Image": "S1", "ObjectNumber": 8, "Pos_X": 235.0, "Pos_Y": 220.0, "cell_type": "Tumor"},
        {"Image": "S1", "ObjectNumber": 9, "Pos_X": 220.0, "Pos_Y": 235.0, "cell_type": "Tumor"},
        {"Image": "S1", "ObjectNumber": 10, "Pos_X": 235.0, "Pos_Y": 235.0, "cell_type": "Tumor"},
    ]
    df_shannon = pd.DataFrame(mixed_rows + pure_rows)
    h_series = compute_local_shannon_diversity(df_shannon, k_neighbors=15, max_radius_px=60.0)
    assert len(h_series) == len(df_shannon)
    assert float(h_series.iloc[:6].min()) > 0.5
    assert np.allclose(h_series.iloc[6:].to_numpy(dtype=float), 0.0)

    # Sparse coordinates for Voronoi radius clipping test (110 px separation)
    sparse_rows = [
        {"Image": "S1", "ObjectNumber": 1, "Pos_X": 90.0, "Pos_Y": 90.0, "cell_type": "Tumor"},
        {"Image": "S1", "ObjectNumber": 2, "Pos_X": 200.0, "Pos_Y": 90.0, "cell_type": "CD8_T"},
        {"Image": "S1", "ObjectNumber": 3, "Pos_X": 90.0, "Pos_Y": 200.0, "cell_type": "Macrophage"},
        {"Image": "S1", "ObjectNumber": 4, "Pos_X": 200.0, "Pos_Y": 200.0, "cell_type": "Tumor"},
    ]
    df_sparse = pd.DataFrame(sparse_rows)
    vor_20 = compute_clipped_voronoi_cells(
        df_sparse,
        calibrated=False,
        max_cell_radius_um=20.0,
        image_shapes_by_sample={"S1": (290, 290)},
    )
    vor_80 = compute_clipped_voronoi_cells(
        df_sparse,
        calibrated=False,
        max_cell_radius_um=80.0,
        image_shapes_by_sample={"S1": (290, 290)},
    )
    assert float(np.mean(vor_80.areas_px2)) > float(np.mean(vor_20.areas_px2)) * 4.0
    assert float(np.mean(vor_20.local_density)) > float(np.mean(vor_80.local_density)) * 4.0

    # 2. Full ViewerController GUI checks (Mask -> Voronoi -> Centroid, spin_voronoi_radius, Local Diversity)
    h, w = 280, 280
    markers = ["CD3", "CD8"]
    img_dir = tmp_path / "images"
    _write_standardized_ome_tiff(img_dir / "S1.ome.tif", markers, shape=(h, w), seed=1)

    mask_2d = np.zeros((h, w), dtype=np.uint16)
    yy, xx = np.mgrid[0:h, 0:w]
    for row in mixed_rows + pure_rows:
        dist2 = (yy - row["Pos_Y"]) ** 2 + (xx - row["Pos_X"]) ** 2
        mask_2d[dist2 <= 4.0**2] = int(row["ObjectNumber"])
    mask_dir = img_dir / "iris_masks" / "S1"
    mask_dir.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(str(mask_dir / "S1_mask.tiff"), mask_2d)

    anno_csv = tmp_path / "cells_shannon.csv"
    df_shannon.to_csv(anno_csv, index=False)

    ctrl = ViewerController(show=False)
    try:
        QTest.qWait(240)
        qapp.processEvents()
        sources = discover_sample_sources(img_dir)
        ctrl.state.image_dir = img_dir
        ctrl.state.sample_sources = sources
        ctrl.state.markers = markers
        ctrl.state.file_map = standardize_directory_samples(sources, None, markers)
        ctrl.state._directory_loaded_once = True
        ctrl.control_widget.update_sample_list(["S1"])
        ctrl.comparison_widget.update_sample_list(["S1"])
        ctrl.image_svc.on_sample_selected("S1")
        _pump_until(
            qapp,
            lambda: len(ctrl._active_workers) == 0 and ctrl.state.raw_image is not None,
        )
        ctrl.annotation_svc.load_annotation_file(str(anno_csv), show_dialog=False)
        qapp.processEvents()

        panel = ctrl.analyzer_panel
        dw = panel.density_widget
        pw = panel.proportion_widget
        iw = panel.interactions_widget
        nw = panel.neighborhoods_widget

        # Explicit 2-choice Density dropdown and 3-choice Proportions/Neighborhoods dropdowns, zero "Auto..." entries
        assert len(DENSITY_GEOMETRY_CHOICES) == 2
        assert list(DENSITY_GEOMETRY_CHOICES) == [GEOMETRY_MASK, GEOMETRY_VORONOI]
        assert len(RENDER_GEOMETRY_CHOICES) == 3
        assert len(SHELL_GEOMETRY_CHOICES) == 3
        dw_items = [
            dw.combo_render_geometry.itemText(i)
            for i in range(dw.combo_render_geometry.count())
        ]
        assert dw_items == list(DENSITY_GEOMETRY_CHOICES)
        assert GEOMETRY_CENTROID not in dw_items
        assert all("Auto" not in txt for txt in dw_items)
        for combo in (pw.combo_render_geometry, nw.combo_render_geometry):
            items = [combo.itemText(i) for i in range(combo.count())]
            assert items == list(RENDER_GEOMETRY_CHOICES)
            assert all("Auto" not in txt for txt in items)
        shell_items = [
            iw.combo_shell_geometry.itemText(i) for i in range(iw.combo_shell_geometry.count())
        ]
        assert shell_items == list(SHELL_GEOMETRY_CHOICES)
        assert all("Auto" not in txt for txt in shell_items)

        # Streamlined Density & Proportions overlay combos
        assert [
            dw.combo_canvas_overlay.itemText(i) for i in range(dw.combo_canvas_overlay.count())
        ] == ["Local Cell Density"]
        assert [
            pw.combo_canvas_overlay.itemText(i) for i in range(pw.combo_canvas_overlay.count())
        ] == ["Local Diversity (Shannon)"]

        # Nuclear masks exist -> all 4 tabs auto-select Mask, and GEOMETRY_AUTO resolves to Mask
        panel.switch_tab(0)
        assert dw.combo_render_geometry.currentText() == GEOMETRY_MASK
        dw.combo_render_geometry.setCurrentText(GEOMETRY_AUTO)
        assert dw.combo_render_geometry.currentText() == GEOMETRY_MASK
        panel.switch_tab(1)
        assert pw.combo_render_geometry.currentText() == GEOMETRY_MASK
        panel.switch_tab(2)
        assert iw.combo_shell_geometry.currentText() == SHELL_GEOMETRY_CHOICES[0]
        panel.switch_tab(3)
        assert nw.combo_render_geometry.currentText() == GEOMETRY_MASK

        # Render Local Diversity (Shannon) across all 3 geometries with Mask loaded
        panel.switch_tab(1)
        pw.spin_voronoi_radius.setValue(60.0)
        pw.compute_proportions()

        # Geometry 1: Mask -> Image layer with distinct mixed vs pure cell colors
        pw.combo_render_geometry.setCurrentText(GEOMETRY_MASK)
        sh_mask = pw.show_overlay_on_canvas()
        assert len(sh_mask) == 1 and sh_mask[0].__class__.__name__ == "Image"
        assert sh_mask[0].name == "Local Diversity (Shannon)"
        mask_cmap = sh_mask[0].colormap.colors
        mixed_bin = int(sh_mask[0].data[30, 30])
        pure_bin = int(sh_mask[0].data[220, 220])
        assert mixed_bin > 0 and pure_bin > 0 and mixed_bin != pure_bin
        assert not np.allclose(mask_cmap[mixed_bin], mask_cmap[pure_bin])

        # Geometry 2: Voronoi -> Shapes layer
        pw.combo_render_geometry.setCurrentText(GEOMETRY_VORONOI)
        sh_vor = pw.show_overlay_on_canvas()
        assert len(sh_vor) == 1 and sh_vor[0].__class__.__name__ == "Shapes"
        assert not np.allclose(sh_vor[0].face_color[0], sh_vor[0].face_color[6])

        # Geometry 3: Centroids -> Points layer
        pw.combo_render_geometry.setCurrentText(GEOMETRY_CENTROID)
        sh_pts = pw.show_overlay_on_canvas()
        assert len(sh_pts) == 1 and sh_pts[0].__class__.__name__ == "Points"
        assert not np.allclose(sh_pts[0].face_color[0], sh_pts[0].face_color[6])

        # Reset user override flag and remove nuclear masks -> auto-switches to Voronoi
        pw._user_selected_geometry = False
        dw._user_selected_geometry = False
        iw._user_selected_geometry = False
        nw._user_selected_geometry = False
        ctrl.state.masks_map.clear()
        ctrl.state.current_mask = None
        ctrl.state.cytoplasm_mask = None
        ctrl.state.segmentation_results.clear()
        for lyr in list(ctrl.viewer.layers):
            if lyr.__class__.__name__ == "Labels":
                ctrl.viewer.layers.remove(lyr)
        qapp.processEvents()

        panel.switch_tab(0)
        assert dw.combo_render_geometry.currentText() == GEOMETRY_VORONOI
        panel.switch_tab(1)
        assert pw.combo_render_geometry.currentText() == GEOMETRY_VORONOI
        panel.switch_tab(2)
        assert iw.combo_shell_geometry.currentText() == SHELL_GEOMETRY_CHOICES[1]
        panel.switch_tab(3)
        assert nw.combo_render_geometry.currentText() == GEOMETRY_VORONOI

        # Verify spin_voronoi_radius px <-> um rescaling across all 4 spatial widgets
        for w_sp in (dw, pw, iw, nw):
            w_sp.spin_voronoi_radius.setValue(50.0)
            assert w_sp.spin_voronoi_radius.suffix() == " px"

        ctrl.control_widget.spin_scale.setValue(0.5)
        ctrl.control_widget.activate_um_calibration()
        qapp.processEvents()
        for w_sp in (dw, pw, iw, nw):
            assert w_sp.spin_voronoi_radius.suffix() == " \u00b5m"
            assert w_sp.spin_voronoi_radius.value() == pytest.approx(25.0)

        ctrl.control_widget.reset_scale_to_px()
        qapp.processEvents()
        for w_sp in (dw, pw, iw, nw):
            assert w_sp.spin_voronoi_radius.suffix() == " px"
            assert w_sp.spin_voronoi_radius.value() == pytest.approx(50.0)

        # Verify changing dw.spin_voronoi_radius (20 vs 80 px) alters Voronoi cell area & Density values
        panel.switch_tab(0)
        dw.set_data(df_sparse, markers=markers, ctx=ctrl._ctx)
        dw.combo_render_geometry.setCurrentText(GEOMETRY_VORONOI)

        dw.spin_voronoi_radius.setValue(20.0)
        dens_layers_20 = dw.show_overlay_on_canvas()
        assert len(dens_layers_20) == 1
        polys_20 = [np.asarray(p, dtype=float) for p in dens_layers_20[0].data]
        areas_20 = [build_shapely_region([p])[1] for p in polys_20]

        dw.spin_voronoi_radius.setValue(80.0)
        dens_layers_80 = dw.show_overlay_on_canvas()
        assert len(dens_layers_80) == 1
        polys_80 = [np.asarray(p, dtype=float) for p in dens_layers_80[0].data]
        areas_80 = [build_shapely_region([p])[1] for p in polys_80]

        assert float(np.mean(areas_80)) > float(np.mean(areas_20)) * 4.0
        local_dens_20 = [1.0 / a for a in areas_20]
        local_dens_80 = [1.0 / a for a in areas_80]
        assert float(np.mean(local_dens_20)) > float(np.mean(local_dens_80)) * 4.0
    finally:
        _close_controller(qapp, ctrl)


def test_compact_elided_legend_dock_and_widths(qapp: Any) -> None:
    """Verify 85+ char Interactions/Neighborhoods rows elide cleanly inside a narrow Legend dock."""
    win = QMainWindow()
    win.resize(1100, 700)
    win.setCentralWidget(QWidget())
    legend = ViewerLegendWidget(viewer=None)
    dock = QDockWidget("Legend", win)
    dock.setWidget(legend)
    win.addDockWidget(Qt.LeftDockWidgetArea, dock)
    win.resizeDocks([dock], [240], Qt.Horizontal)
    win.show()
    qapp.processEvents()

    long_interaction_name = (
        "Interactions_Layer_1_Hop_Shell_Very_Long_Tumor_Infiltrating_Lymphocyte_Neighborhood_Boundary_88chars"
    )
    long_cn_name = (
        "CN_04_Tertiary_Lymphoid_Structure_Epithelial_Stromal_Interface_Rich_B_Cell_Follicle_Domain_Name"
    )
    assert len(long_interaction_name) >= 85
    assert len(long_cn_name) >= 85

    try:
        legend.add_segmentation_row(None, long_interaction_name, "#FFB300", layer_type="image")
        legend.add_cn_row(None, long_cn_name, "#00E5FF", layer_type="shapes")
        qapp.processEvents()
        win.resizeDocks([dock], [240], Qt.Horizontal)
        qapp.processEvents()

        assert legend.minimumSizeHint().width() <= 210
        assert legend.scroll.horizontalScrollBarPolicy() == Qt.ScrollBarAlwaysOff

        inter_row = next(r for r in legend.seg_rows if r.name == long_interaction_name)
        cn_row = next(r for r in legend.cn_rows if r.name == long_cn_name)

        assert inter_row.label.text() == long_interaction_name
        assert inter_row.label.toolTip() == long_interaction_name
        inter_disp = inter_row.label.displayed_text()
        assert len(inter_disp) < len(long_interaction_name)
        assert inter_disp.endswith(("\u2026", "..."))

        assert cn_row.label.text() == long_cn_name
        assert long_cn_name in cn_row.label.toolTip()
        cn_disp = cn_row.label.displayed_text()
        assert len(cn_disp) < len(long_cn_name)
        assert cn_disp.endswith(("\u2026", "..."))

        assert dock.width() <= 250
    finally:
        win.close()
        qapp.processEvents()


@pytest.mark.slow_regression
def test_figure_studio_defaults_per_tab_subplot_scoping_and_safe_cursors(
    qapp: Any,
    tmp_path: Path,
) -> None:
    """Verify grid_mode='None' defaults, per-(tab, subplot) label scoping, and OverflowError cursor safety."""
    # 1. Default grid_mode == "None"
    assert THEME_PRESETS["IRIS Dark"]["grid_mode"] == "None"
    assert THEME_PRESETS["Minimal Grid"]["grid_mode"] == "None"
    assert PlotStyleConfig().grid_mode == "None"

    # 2. TabbedPublicationStudioDialog: single-panel Tab 0 + dual-panel Tab 1 isolation & export
    def _render_tab0(fig: Figure, _cfg: PlotStyleConfig) -> List[Any]:
        ax = fig.add_subplot(111)
        ax.bar(["Tumor", "CD8_T"], [12.0, 8.0])
        ax.set_title("Default Tab0 Title")
        ax.set_xlabel("Default Tab0 X")
        ax.set_ylabel("Default Tab0 Y")
        return [ax]

    def _render_tab1(fig: Figure, _cfg: PlotStyleConfig) -> List[Any]:
        ax1 = fig.add_subplot(121)
        ax1.plot([0, 1], [1, 2], label="Group A")
        ax1.set_title("Default Tab1 P1")
        ax1.set_xlabel("Default P1 X")
        ax1.set_ylabel("Default P1 Y")
        ax1.legend(title="Default Leg1")

        ax2 = fig.add_subplot(122)
        ax2.plot([0, 1], [3, 1])
        ax2.set_title("Default Tab1 P2")
        ax2.set_xlabel("Default P2 X")
        ax2.set_ylabel("Default P2 Y")
        fig.suptitle("Default Tab1 Super")
        return [ax1, ax2]

    tab_studio = TabbedPublicationStudioDialog("Test Tabbed Studio")
    tab_studio.add_plot_tab("Single Panel", _render_tab0)
    tab_studio.add_plot_tab("Dual Panel", _render_tab1)
    tab_studio.render_all_tabs()
    tab_studio.show()
    qapp.processEvents()

    try:
        # Edit Tab 0 -> Tab 1 remains completely untouched
        assert tab_studio.tabs.currentIndex() == 0
        assert tab_studio.sidebar.combo_target_plot.isVisible() is False
        tab_studio.sidebar.edit_title.setText("Tab0 Custom Title")
        tab_studio.sidebar.edit_xlabel.setText("Tab0 Custom X")
        tab_studio.sidebar.edit_ylabel.setText("Tab0 Custom Y")
        qapp.processEvents()

        fig0 = tab_studio._plot_tabs[0]["figure"]
        fig1 = tab_studio._plot_tabs[1]["figure"]
        assert fig0.axes[0].get_title() == "Tab0 Custom Title"
        assert fig0.axes[0].get_xlabel() == "Tab0 Custom X"
        assert fig1.axes[0].get_title() == "Default Tab1 P1"
        assert fig1.axes[1].get_title() == "Default Tab1 P2"
        assert fig1.get_suptitle() == "Default Tab1 Super"

        # Switch to Tab 1 -> sidebar swaps to Tab 1's clean state and shows target plot selector
        tab_studio.tabs.setCurrentIndex(1)
        qapp.processEvents()
        assert tab_studio.sidebar.edit_title.text() == ""
        assert tab_studio.sidebar.edit_xlabel.text() == ""
        assert tab_studio.sidebar.combo_target_plot.isVisible() is True
        target_keys = [
            tab_studio.sidebar.combo_target_plot.itemData(i)
            for i in range(tab_studio.sidebar.combo_target_plot.count())
        ]
        assert target_keys == ["0", "1", "suptitle"]

        # Customize Panel 1 independently
        tab_studio.sidebar.combo_target_plot.setCurrentIndex(0)
        tab_studio.sidebar.edit_title.setText("Tab1 Panel 1 Custom")
        tab_studio.sidebar.edit_xlabel.setText("Panel 1 Custom X")
        tab_studio.sidebar.edit_legend_title.setText("Panel 1 Custom Leg")
        qapp.processEvents()

        # Customize Panel 2 independently
        tab_studio.sidebar.combo_target_plot.setCurrentIndex(1)
        assert tab_studio.sidebar.edit_title.text() == ""
        tab_studio.sidebar.edit_title.setText("Tab1 Panel 2 Custom")
        tab_studio.sidebar.edit_ylabel.setText("Panel 2 Custom Y")
        qapp.processEvents()

        # Customize Figure Super-Title independently
        tab_studio.sidebar.combo_target_plot.setCurrentIndex(2)
        assert tab_studio.sidebar.edit_xlabel.isEnabled() is False
        assert tab_studio.sidebar.edit_ylabel.isEnabled() is False
        assert tab_studio.sidebar.edit_legend_title.isEnabled() is False
        tab_studio.sidebar.edit_title.setText("Tab1 Custom Super")
        qapp.processEvents()

        assert fig1.axes[0].get_title() == "Tab1 Panel 1 Custom"
        assert fig1.axes[0].get_xlabel() == "Panel 1 Custom X"
        assert fig1.axes[0].get_legend().get_title().get_text() == "Panel 1 Custom Leg"
        assert fig1.axes[1].get_title() == "Tab1 Panel 2 Custom"
        assert fig1.axes[1].get_ylabel() == "Panel 2 Custom Y"
        assert fig1.get_suptitle() == "Tab1 Custom Super"
        assert fig0.axes[0].get_title() == "Tab0 Custom Title"

        # Export active Tab 1 figure & verify Tab 1 config scoping
        export_tab1 = tab_studio.export_figure_to_path(tmp_path / "tab1_scoped.png")
        assert export_tab1.is_file() and export_tab1.stat().st_size > 0
        eff_cfg_1 = tab_studio._effective_config_for_tab(1)
        assert eff_cfg_1.panel_labels["0"]["title"] == "Tab1 Panel 1 Custom"
        assert eff_cfg_1.panel_labels["1"]["title"] == "Tab1 Panel 2 Custom"
        assert eff_cfg_1.panel_labels["suptitle"]["title"] == "Tab1 Custom Super"

        # Switching back to Tab 0 restores Tab 0 sidebar edits
        tab_studio.tabs.setCurrentIndex(0)
        qapp.processEvents()
        assert tab_studio.sidebar.edit_title.text() == "Tab0 Custom Title"

        # Switch back to Tab 1 and click Reset Labels -> restores Tab 1 defaults, keeps Tab 0
        tab_studio.tabs.setCurrentIndex(1)
        qapp.processEvents()
        tab_studio.sidebar.btn_reset_labels.click()
        qapp.processEvents()
        assert fig1.axes[0].get_title() == "Default Tab1 P1"
        assert fig1.axes[1].get_title() == "Default Tab1 P2"
        assert fig1.get_suptitle() == "Default Tab1 Super"
        assert fig0.axes[0].get_title() == "Tab0 Custom Title"
    finally:
        tab_studio.close()

    # 3. Real CellDensityStudioDialog & PairwiseInteractionStudioDialog cross-tab scoping
    df_cohort = pd.DataFrame(
        [
            {"Image": "S1", "ObjectNumber": 1, "Pos_X": 20.0, "Pos_Y": 20.0, "cell_type": "Tumor"},
            {"Image": "S1", "ObjectNumber": 2, "Pos_X": 30.0, "Pos_Y": 20.0, "cell_type": "CD8_T"},
            {"Image": "S1", "ObjectNumber": 3, "Pos_X": 25.0, "Pos_Y": 32.0, "cell_type": "Tumor"},
            {"Image": "S2", "ObjectNumber": 1, "Pos_X": 20.0, "Pos_Y": 20.0, "cell_type": "Tumor"},
            {"Image": "S2", "ObjectNumber": 2, "Pos_X": 30.0, "Pos_Y": 20.0, "cell_type": "CD8_T"},
            {"Image": "S2", "ObjectNumber": 3, "Pos_X": 25.0, "Pos_Y": 32.0, "cell_type": "CD8_T"},
        ]
    )
    dens_res = compute_cell_density(df_cohort, scale_factor=1.0, unit="1e4_px2")
    dens_studio = CellDensityStudioDialog(dens_res)
    dens_studio.show()
    try:
        dens_studio.sidebar.edit_title.setText("Density Tab0 Override")
        qapp.processEvents()
        assert dens_studio._plot_tabs[0]["figure"].axes[0].get_title() == "Density Tab0 Override"
        dens_studio.tabs.setCurrentIndex(1)
        qapp.processEvents()
        assert dens_studio.sidebar.edit_title.text() == ""
        assert dens_studio._plot_tabs[1]["figure"].axes[0].get_title() != "Density Tab0 Override"
    finally:
        dens_studio.close()

    graph_res = build_spatial_graph(
        df_cohort, mode="knn", k=2, microns_per_pixel=1.0, sample_col="Image"
    )
    inter_res = run_pairwise_interactions(
        df_cohort, graph_result=graph_res, n_permutations=10, random_state=42
    )
    inter_studio = PairwiseInteractionStudioDialog(inter_res, df=df_cohort)
    inter_studio.show()
    try:
        inter_studio.sidebar.edit_title.setText("Interaction Tab0 Override")
        qapp.processEvents()
        inter_studio.tabs.setCurrentIndex(3)
        qapp.processEvents()
        assert inter_studio.sidebar.combo_target_plot.isVisible() is True
        assert inter_studio.sidebar.edit_title.text() == ""
        shell_fig = inter_studio._plot_tabs[3]["figure"]
        assert len(shell_fig.axes) >= 2
        assert shell_fig.axes[0].get_title() != "Interaction Tab0 Override"
    finally:
        inter_studio.close()

    # 4. Dual-panel PublicationPlotStudioDialog + real SegmentationStudioDialog studio
    def _dual_pub_plot(fig: Figure, _cfg: PlotStyleConfig) -> List[Any]:
        a1 = fig.add_subplot(121)
        a1.bar(["A", "B"], [1.0, 2.0])
        a1.set_title("Dual Left")
        a2 = fig.add_subplot(122)
        a2.imshow(np.zeros((4, 4), dtype=float), cmap="viridis", vmin=0.0, vmax=0.0)
        a2.set_title("Dual Right")
        fig.suptitle("Dual Super")
        return [a1, a2]

    dual_pub = PublicationPlotStudioDialog(plot_fn=_dual_pub_plot)
    dual_pub.show()
    try:
        assert dual_pub.sidebar.combo_target_plot.isVisible() is True
        dual_pub.sidebar.combo_target_plot.setCurrentIndex(0)
        dual_pub.sidebar.edit_title.setText("Left Only")
        dual_pub.sidebar.combo_target_plot.setCurrentIndex(1)
        dual_pub.sidebar.edit_title.setText("Right Only")
        dual_pub.sidebar.combo_target_plot.setCurrentIndex(2)
        dual_pub.sidebar.edit_title.setText("Super Only")
        qapp.processEvents()

        assert dual_pub.figure.axes[0].get_title() == "Left Only"
        assert dual_pub.figure.axes[1].get_title() == "Right Only"
        assert dual_pub.figure.get_suptitle() == "Super Only"

        dual_pub.sidebar.btn_reset_labels.click()
        qapp.processEvents()
        assert dual_pub.figure.axes[0].get_title() == "Dual Left"
        assert dual_pub.figure.axes[1].get_title() == "Dual Right"
        assert dual_pub.figure.get_suptitle() == "Dual Super"
    finally:
        dual_pub.close()

    # Real SegmentationStudioDialog dual-panel PublicationPlotStudioDialog
    m_a = np.zeros((32, 32), dtype=np.uint32)
    m_a[4:14, 4:14] = 1
    m_b = m_a.copy()
    seg_results = {
        "ModelA": {"nuclear": m_a, "cytoplasm": None},
        "ModelB": {"nuclear": m_b, "cytoplasm": None},
    }
    dis_report = compute_model_disagreement(
        seg_results, compare_mode="Nuclear Masks", reference_method="ModelA", iou_threshold=0.5
    )
    seg_state = ViewerAppState()
    seg_state.disagreement_report = dis_report
    seg_state.segmentation_results = seg_results
    seg_state.active_segmentation_method = "ModelA"
    seg_ctx = types.SimpleNamespace(state=seg_state)
    seg_studio = SegmentationStudioDialog(ctx=seg_ctx)
    try:
        seg_studio.open_publication_studio()
        pub_seg = seg_studio.publication_dialog
        assert pub_seg is not None
        assert pub_seg.sidebar.combo_target_plot.isVisible() is True
        pub_seg.sidebar.combo_target_plot.setCurrentIndex(1)
        pub_seg.sidebar.edit_title.setText("IoU Matrix Custom")
        qapp.processEvents()
        assert pub_seg.figure.axes[1].get_title() == "IoU Matrix Custom"
    finally:
        if seg_studio.publication_dialog is not None:
            seg_studio.publication_dialog.close()
        seg_studio.close()

    # 5. OverflowError immunity on AxesImage, QuadMesh, and PathCollection with vmin == vmax == 0.0
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas

    fig_zero = Figure(figsize=(6, 4), dpi=100)
    canvas_zero = FigureCanvas(fig_zero)
    toolbar_zero = create_safe_navigation_toolbar(canvas_zero, None)
    assert toolbar_zero is not None and isinstance(toolbar_zero, _SafeNavigationToolbar)

    ax_img = fig_zero.add_subplot(131)
    im_artist = ax_img.imshow(np.zeros((4, 4), dtype=float), cmap="viridis", vmin=0.0, vmax=0.0)
    ax_mesh = fig_zero.add_subplot(132)
    mesh_artist = ax_mesh.pcolormesh(
        np.zeros((4, 4), dtype=float), cmap="viridis", vmin=0.0, vmax=0.0
    )
    ax_pts = fig_zero.add_subplot(133)
    pts_artist = ax_pts.scatter(
        [0.0, 1.0, 2.0], [0.0, 1.0, 2.0], c=[0.0, 0.0, 0.0], cmap="viridis", vmin=0.0, vmax=0.0
    )
    apply_plot_style(fig_zero, [ax_img, ax_mesh, ax_pts], PlotStyleConfig())
    canvas_zero.draw()

    for artist in (im_artist, mesh_artist, pts_artist):
        assert getattr(artist, "_iris_safe_cursor_wrapped", False) is True
        formatted = artist.format_cursor_data(0.0)
        assert isinstance(formatted, str)

    for ax_cur in (ax_img, ax_mesh, ax_pts):
        pt_px = ax_cur.transData.transform((1.0, 1.0))
        ev = MouseEvent("motion_notify_event", canvas_zero, int(pt_px[0]), int(pt_px[1]))
        ev.inaxes = ax_cur
        ev.xdata = 1.0
        ev.ydata = 1.0
        msg = toolbar_zero._mouse_event_to_message(ev)
        assert isinstance(msg, str)
        toolbar_zero.mouse_move(ev)

    # Confirm _SafeNavigationToolbar catches explicit OverflowError from base class
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            matplotlib.backends.backend_qt.NavigationToolbar2QT,
            "_mouse_event_to_message",
            lambda _self, _ev: (_ for _ in ()).throw(OverflowError("cannot convert float infinity")),
        )
        mp.setattr(
            matplotlib.backends.backend_qt.NavigationToolbar2QT,
            "mouse_move",
            lambda _self, _ev: (_ for _ in ()).throw(OverflowError("cannot convert float infinity")),
        )
        ev_err = MouseEvent("motion_notify_event", canvas_zero, 50, 50)
        assert toolbar_zero._mouse_event_to_message(ev_err) == ""
        toolbar_zero.mouse_move(ev_err)

    # Real viewer dialogs with constant-zero data & safe toolbars
    df_zeros = pd.DataFrame(
        [
            {
                "Image": "S1",
                "ObjectNumber": i,
                "Pos_X": 10.0 * i,
                "Pos_Y": 10.0 * i,
                "cell_type": "Tumor" if i % 2 else "CD8_T",
                "CD3": 0.0,
                "CD8": 0.0,
                "pheno_conf": 0.0,
            }
            for i in range(1, 7)
        ]
    )

    dlg_expr = MarkerExpressionDialog(df_zeros, markers=["CD3", "CD8"], celltype_col="cell_type")
    dlg_diag = PhenotyperDiagnosticDialog(df_zeros)
    dlg_gate = GatingStudioDialog()
    dlg_hitl = HITLEnsembleStudioDialog()
    try:
        for dlg in (dlg_expr, dlg_diag, dlg_gate, dlg_hitl):
            safe_bars = dlg.findChildren(_SafeNavigationToolbar)
            assert len(safe_bars) >= 1, f"{type(dlg).__name__} missing _SafeNavigationToolbar"
            for bar in safe_bars:
                c = bar.canvas
                c.draw()
                for ax_cur in c.figure.axes:
                    pt_px = ax_cur.transData.transform((0.5, 0.5))
                    ev = MouseEvent("motion_notify_event", c, int(pt_px[0]), int(pt_px[1]))
                    ev.inaxes = ax_cur
                    ev.xdata = 0.5
                    ev.ydata = 0.5
                    assert isinstance(bar._mouse_event_to_message(ev), str)
                    bar.mouse_move(ev)
    finally:
        for dlg in (dlg_expr, dlg_diag, dlg_gate, dlg_hitl):
            dlg.close()
        plt.close(fig_zero)
