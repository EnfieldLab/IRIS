"""Regression suite for laptop UI geometry, TMA units, boundaries, tooltips, Legend groups, studio math, and wiring."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import dask.array as da
import matplotlib.colors as mcolors
import napari
import numpy as np
import pandas as pd
import pytest
import tifffile
from qtpy.QtCore import QEvent, QRect, QSize, Qt
from qtpy.QtGui import QImage, QPalette
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QDialog, QFileDialog, QMessageBox, QSizePolicy, QToolTip, QWidget
from sklearn.preprocessing import LabelEncoder

from iris_analyzer import (
    ROISpec,
    compute_cell_density,
    compute_cell_proportions,
    run_cozi_neighborhood_cn,
    run_pairwise_interactions,
)
from iris_analyzer.widgets.density_widget import (
    _collect_viewer_sample_bounds,
    resolve_spatial_canvas_context,
)
from iris_common.anndata_io import read_spatial_anndata, write_spatial_anndata
from iris_common.widgets.theme import apply_dark_tooltip_theme, configure_independent_window
from iris_phenotyper.gating import GateDefinition
from iris_phenotyper.hitl_ensemble import (
    HITLEnsembleConfig,
    apply_eb_core_aligner,
    compute_sample_weights_for_fit,
    fit_eb_core_aligner,
    fit_prior_calibrator,
    predict_ensemble_with_triage,
    run_stage1_seed_selection,
)
from iris_phenotyper.hitl_ensemble.stage1_seeds import _to_arcsinh_frame
from iris_viewer.app.controller import ViewerController
from iris_viewer.app.services.image_service import standardize_directory_samples
from iris_viewer.app.services.multi_sample_service import (
    _compute_sample_content_bounds,
    _fast_mask_nonzero_bounds,
    _rebase_maskless_core_df_and_shape,
)
from iris_viewer.core.context import AppContext
from iris_viewer.core.state import ViewerAppState
from iris_viewer.engine.artifact_qc import coerce_region_classes
from iris_viewer.engine.geometry import compute_viable_tissue_area
from iris_viewer.engine.pipeline import SegmentationSequence, SegmentationStep
from iris_viewer.engine.segmentation.base import SegmentationBackend
from iris_viewer.io.data_adapter import IrisDataAdapter
from iris_viewer.io.loaders import discover_sample_sources
from iris_viewer.io.mask_store import (
    get_default_mask_root,
    load_annotated_regions_mask_for_sample,
    save_annotated_regions_mask_for_sample,
)
from iris_viewer.widgets.legend import ViewerLegendWidget
from iris_viewer.widgets.phenotyping.gating_studio_dialog import GatingStudioDialog
from iris_viewer.widgets.phenotyping.manual_gating import ManualGatingWidget
from iris_viewer.widgets.segmentation_studio_dialog import SegmentationStudioDialog
from iris_viewer.widgets.welcome_overlay import IrisCanvasLogoOverlay, IrisWelcomeLaunchpad


def _pump_until(qapp: Any, predicate: Any, timeout_s: float = 15.0) -> None:
    """Process Qt events until *predicate()* returns True or timeout expires."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        qapp.processEvents()
        if predicate():
            return
        QTest.qWait(8)
    qapp.processEvents()
    assert predicate(), "Timed out waiting for asynchronous Qt condition."


def _close_controller(qapp: Any, ctrl: ViewerController) -> None:
    """Drain active workers, close child dialogs, and tear down ViewerController."""
    if ctrl is None:
        return
    try:
        qapp.processEvents()
        _pump_until(
            qapp,
            lambda: len(getattr(ctrl, "_active_workers", [])) == 0,
            timeout_s=8.0,
        )
    except Exception:
        pass
    try:
        ctrl.viewer.close()
    finally:
        qapp.processEvents()


def _write_calibrated_ome_tiffs(
    img_dir: Path,
    sample_names: Sequence[str],
    *,
    markers: Sequence[str] = ("CD3", "CD8"),
    shape: Tuple[int, int] = (100, 120),
    pixel_size_um: float = 0.5,
) -> Path:
    """Write deterministic OME-TIFFs carrying explicit physical pixel calibration."""
    img_dir.mkdir(parents=True, exist_ok=True)
    h, w = int(shape[0]), int(shape[1])
    yy, xx = np.mgrid[0:h, 0:w]
    for idx, sname in enumerate(sample_names):
        arr = np.zeros((len(markers), h, w), dtype=np.uint16)
        for ch_idx in range(len(markers)):
            arr[ch_idx] = (80 + 40 * (idx + 1) + ((xx * 3 + yy * 5 + ch_idx * 25) % 400)).astype(
                np.uint16
            )
            arr[ch_idx, 12:82, 14:98] += 600
        tifffile.imwrite(
            img_dir / f"{sname}.ome.tif",
            arr,
            photometric="minisblack",
            metadata={
                "axes": "CYX",
                "Channel": {"Name": list(markers)},
                "PhysicalSizeX": float(pixel_size_um),
                "PhysicalSizeXUnit": "\u00b5m",
                "PhysicalSizeY": float(pixel_size_um),
                "PhysicalSizeYUnit": "\u00b5m",
            },
        )
    return img_dir


def _bind_directory(
    ctrl: ViewerController,
    img_dir: Path,
    markers: Sequence[str],
) -> List[str]:
    """Register *img_dir* sources into *ctrl* without interactive modal prompts."""
    sources = discover_sample_sources(img_dir)
    sample_names = sorted(sources.keys())
    ctrl.state.image_dir = img_dir
    ctrl.state.sample_sources = sources
    ctrl.state.markers = list(markers)
    ctrl.state.file_map = standardize_directory_samples(sources, None, list(markers))
    ctrl.state._directory_loaded_once = True
    ctrl.control_widget.lbl_dir_path.setText(str(img_dir))
    ctrl.control_widget.update_sample_list(sample_names)
    ctrl.comparison_widget.update_sample_list(sample_names)
    ctrl.segmentation_panel.update_channel_dropdowns(list(markers))
    return sample_names


class _FixedProbModel:
    """Lightweight deterministic probability stub for M-model JSD verification."""

    def __init__(self, probs: np.ndarray) -> None:
        self._probs = np.asarray(probs, dtype=np.float64)

    def predict_proba(self, x_df: Any) -> np.ndarray:
        return self._probs[: len(x_df)]

    def predict(self, x_df: Any) -> np.ndarray:
        return np.argmax(self._probs[: len(x_df)], axis=1).astype(int)


class _SyntheticMaskBackend(SegmentationBackend):
    """Deterministic fast segmentation backend for BatchService region-import tests."""

    name = "SyntheticFastSeg"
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
        _ = (nuclear_channel, membrane_channel, diameter, kwargs)
        h, w = int(image.shape[-2]), int(image.shape[-1])
        nuc = np.zeros((h, w), dtype=np.uint32)
        nuc[14:24, 14:24] = 1
        nuc[32:42, 32:42] = 2
        return {"nuclear": nuc, "cytoplasm": None}


def _count_nonblack_grab_pixels(widget: QWidget, threshold: int = 10) -> int:
    """Grab *widget* into an RGB32 buffer and count non-black rendered pixels (Qt5 & Qt6 safe)."""
    fmt = getattr(QImage, "Format_RGB32", None) or QImage.Format.Format_RGB32
    img = widget.grab().toImage().convertToFormat(fmt)
    w, h = int(img.width()), int(img.height())
    if w <= 0 or h <= 0:
        return 0
    nbytes = img.sizeInBytes() if hasattr(img, "sizeInBytes") else img.byteCount()
    bpl = int(img.bytesPerLine())
    ptr = img.bits()
    ptr.setsize(nbytes)
    arr = np.frombuffer(ptr, dtype=np.uint8).reshape(h, bpl)[:, : w * 4].reshape(h, w, 4)
    return int(np.any(arr[:, :, :3] > threshold, axis=-1).sum())


def test_laptop_welcome_eye_and_studio_window_geometry(qapp: Any, monkeypatch: Any) -> None:
    """Verify welcome eye non-empty geometry/rendered pixels on launch & Clear Canvas, plus 92% laptop clamping."""
    assert IrisWelcomeLaunchpad is IrisCanvasLogoOverlay
    for dead_signal in (
        "loadSingleImageRequested",
        "loadDirectoryRequested",
        "loadAnnotationRequested",
        "loadSessionRequested",
    ):
        assert not hasattr(IrisCanvasLogoOverlay, dead_signal)

    large_canvas = QWidget()
    large_canvas.resize(1920, 1200)
    overlay = IrisCanvasLogoOverlay(large_canvas, target_canvas=large_canvas)
    try:
        large_canvas.show()
        qapp.processEvents()
        assert overlay.minimumSizeHint() == QSize(0, 0)
        assert overlay.sizePolicy().horizontalPolicy() == QSizePolicy.Ignored
        assert overlay.sizePolicy().verticalPolicy() == QSizePolicy.Ignored
        assert overlay.lbl_logo.sizePolicy().horizontalPolicy() == QSizePolicy.Ignored
        assert overlay.lbl_logo.sizePolicy().verticalPolicy() == QSizePolicy.Ignored
        assert not overlay.lbl_logo.geometry().isEmpty()
        assert _count_nonblack_grab_pixels(overlay) > 0

        assert overlay._movie.isValid()
        scaled_0 = overlay._movie.scaledSize()
        assert 96 < scaled_0.width() <= 560
        assert 64 < scaled_0.height() <= 372

        large_canvas.resize(800, 480)
        overlay.sync_geometry_to_canvas()
        qapp.processEvents()
        scaled_laptop = overlay._movie.scaledSize()
        assert 0 < scaled_laptop.width() <= int(800 * 0.58)
        assert 0 < scaled_laptop.height() <= int(480 * 0.58)
        assert not overlay.lbl_logo.geometry().isEmpty()
        assert _count_nonblack_grab_pixels(overlay) > 0
    finally:
        overlay.close()
        large_canvas.close()

    ctrl_welcome = ViewerController()
    try:
        qapp.processEvents()
        welcome = ctrl_welcome.iris_welcome
        assert welcome.isVisible() is True
        assert not welcome.lbl_logo.geometry().isEmpty()
        assert _count_nonblack_grab_pixels(welcome) > 0

        ctrl_welcome.viewer.add_image(np.zeros((24, 24), dtype=np.uint8), name="TmpProbe")
        qapp.processEvents()
        assert welcome.isVisible() is False

        ctrl_welcome.multi_sample_svc.clear_canvas()
        qapp.processEvents()
        assert welcome.isVisible() is True
        assert not welcome.lbl_logo.geometry().isEmpty()
        assert _count_nonblack_grab_pixels(welcome) > 0
    finally:
        _close_controller(qapp, ctrl_welcome)

    class _LaptopScreenStub:
        def availableGeometry(self) -> QRect:  # noqa: N802
            return QRect(10, 30, 1280, 700)

    max_w = int(1280 * 0.92)
    max_h = int(700 * 0.92)
    dlg = QDialog()
    dlg.setMinimumSize(1400, 820)
    dlg.resize(1600, 960)
    monkeypatch.setattr(dlg, "screen", lambda: _LaptopScreenStub())
    try:
        configure_independent_window(dlg)
        assert dlg.minimumWidth() <= max_w
        assert dlg.minimumHeight() <= max_h
        assert dlg.width() == max_w
        assert dlg.height() == max_h

        dlg.resize(1500, 900)
        qapp.sendEvent(dlg, QEvent(QEvent.Show))
        assert dlg.width() <= max_w
        assert dlg.height() <= max_h
    finally:
        dlg.close()

    seg_dlg = SegmentationStudioDialog()
    try:
        assert seg_dlg.right_tabs.minimumWidth() == 520
    finally:
        seg_dlg.close()


def test_tma_coord_units_reconciliation_bounds_rebasing_and_multiblock_anndata(
    qapp: Any, tmp_path: Path, viewer_ctrl: ViewerController
) -> None:
    """Verify table-first um reconciliation, live unit/scale updates, full TMA bounds, maskless rebasing, and multi-block h5ad."""
    # 1. Multi-block .h5ad pixel conversion via voron_x_px and block_pixel_size_um
    df_multiblock = pd.DataFrame(
        {
            "Image": ["A_r1c1", "A_r1c1", "B_r1c2", "B_r1c2"],
            "ObjectNumber": [1, 2, 1, 2],
            "block": ["A", "A", "B", "B"],
            "Pos_X": [28.0, 56.0, 69.0, 92.0],
            "Pos_Y": [14.0, 42.0, 23.0, 46.0],
            "voron_x_px": [100.0, 200.0, 300.0, 400.0],
            "voron_y_px": [50.0, 150.0, 100.0, 200.0],
            "cell_type": ["Tumor", "CD8_T", "Tumor", "CD8_T"],
            "CD3": [10.0, 90.0, 12.0, 85.0],
            "CD8": [8.0, 88.0, 11.0, 84.0],
        }
    )
    df_multiblock.attrs["coordinate_units"] = "um"
    df_multiblock.attrs["block_pixel_size_um"] = {"A": 0.28, "B": 0.23}
    h5_voron = tmp_path / "multiblock_voron.h5ad"
    write_spatial_anndata(df_multiblock, h5_voron)

    ad_um = read_spatial_anndata(h5_voron)
    assert ad_um.uns["iris"]["coordinate_units"] == "um"
    np.testing.assert_allclose(ad_um.obs["Pos_X"].to_numpy(dtype=float), [28.0, 56.0, 69.0, 92.0])
    np.testing.assert_allclose(ad_um.obs["Pos_Y"].to_numpy(dtype=float), [14.0, 42.0, 23.0, 46.0])

    ad_px = read_spatial_anndata(h5_voron, coordinate_units="um", microns_per_pixel=0.5)
    np.testing.assert_allclose(
        ad_px.obs["Pos_X"].to_numpy(dtype=float), [100.0, 200.0, 300.0, 400.0]
    )
    np.testing.assert_allclose(
        ad_px.obs["Pos_Y"].to_numpy(dtype=float), [50.0, 150.0, 100.0, 200.0]
    )
    adapted_voron = IrisDataAdapter.from_file(h5_voron)
    assert adapted_voron.normalised.attrs.get("coordinate_units") == "um"
    adapted_voron.reconcile_coordinates(allow_row_mpp_without_scalar=True)
    np.testing.assert_allclose(
        adapted_voron.normalised["Pos_X"].to_numpy(dtype=float), [100.0, 200.0, 300.0, 400.0]
    )
    np.testing.assert_allclose(
        adapted_voron.normalised["Pos_Y"].to_numpy(dtype=float), [50.0, 150.0, 100.0, 200.0]
    )

    df_block_only = df_multiblock.drop(columns=["voron_x_px", "voron_y_px"]).copy()
    df_block_only.attrs["coordinate_units"] = "um"
    df_block_only.attrs["block_pixel_size_um"] = {"A": 0.28, "B": 0.23}
    h5_bmap = tmp_path / "multiblock_bmap.h5ad"
    write_spatial_anndata(df_block_only, h5_bmap)
    ad_bmap_px = read_spatial_anndata(h5_bmap, coordinate_units="um", microns_per_pixel=0.5)
    np.testing.assert_allclose(
        ad_bmap_px.obs["Pos_X"].to_numpy(dtype=float),
        [100.0, 200.0, 300.0, 400.0],
        rtol=1e-6,
    )
    adapted_bmap = IrisDataAdapter.from_file(h5_bmap)
    adapted_bmap.reconcile_coordinates(allow_row_mpp_without_scalar=True)
    np.testing.assert_allclose(
        adapted_bmap.normalised["Pos_X"].to_numpy(dtype=float),
        [100.0, 200.0, 300.0, 400.0],
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        adapted_bmap.normalised["Pos_Y"].to_numpy(dtype=float),
        [50.0, 150.0, 100.0, 200.0],
        rtol=1e-6,
    )

    # 2. Centered disjoint slide-global rebasing, partial-punch preservation, table-only native bounds, and strided Dask mask bounds
    slide_df = pd.DataFrame(
        {
            "Image": ["CoreSlide", "CoreSlide"],
            "Pos_X": [14500.0, 14560.0],
            "Pos_Y": [9200.0, 9250.0],
            "cell_type": ["Tumor", "CD8_T"],
        }
    )
    reb_with_img, th_img, tw_img, off_y, off_x = _rebase_maskless_core_df_and_shape(
        slide_df, has_image=True, has_mask=False, img_h=100, img_w=120, pad=40
    )
    assert reb_with_img is not None
    assert (th_img, tw_img) == (100, 120)
    assert (off_y, off_x) == pytest.approx((9175.0, 14470.0))
    np.testing.assert_allclose(reb_with_img["Pos_X"].to_numpy(dtype=float), [30.0, 90.0])
    np.testing.assert_allclose(reb_with_img["Pos_Y"].to_numpy(dtype=float), [25.0, 75.0])

    partial_punch_df = pd.DataFrame(
        {
            "Image": ["PunchCore", "PunchCore"],
            "Pos_X": [320.0, 460.0],
            "Pos_Y": [280.0, 420.0],
            "cell_type": ["Tumor", "CD8_T"],
        }
    )
    reb_partial, _, _, off_yp, off_xp = _rebase_maskless_core_df_and_shape(
        partial_punch_df, has_image=True, has_mask=False, img_h=500, img_w=500, pad=40
    )
    assert (off_yp, off_xp) == (0.0, 0.0)
    np.testing.assert_allclose(reb_partial["Pos_X"].to_numpy(dtype=float), [320.0, 460.0])

    reb_no_img, th_no, tw_no, off_yn, off_xn = _rebase_maskless_core_df_and_shape(
        slide_df, has_image=False, has_mask=False, pad=40
    )
    assert reb_no_img is not None
    assert (th_no, tw_no) == (130, 140)
    assert (off_yn, off_xn) == (0.0, 0.0)
    np.testing.assert_allclose(reb_no_img["Pos_X"].to_numpy(dtype=float), [14500.0, 14560.0])
    np.testing.assert_allclose(reb_no_img["Pos_Y"].to_numpy(dtype=float), [9200.0, 9250.0])
    assert _compute_sample_content_bounds(
        reb_no_img, None, has_raster=False, raster_h=th_no, raster_w=tw_no, pad=40
    ) == pytest.approx((9160.0, 14460.0, 9290.0, 14600.0))

    big_mask = np.zeros((3072, 3072), dtype=np.uint16)
    big_mask[1200:1400, 1800:2100] = 7
    dask_big_mask = da.from_array(big_mask, chunks=(1024, 1024))
    by0, bx0, by1, bx1 = _fast_mask_nonzero_bounds(dask_big_mask, pad=40)
    assert 1150 <= by0 <= 1160
    assert 1750 <= bx0 <= 1760
    assert 1438 <= by1 <= 1445
    assert 2138 <= bx1 <= 2145

    # 3. Table-first um load -> 0.5 um/px OME-TIFF TMA load -> live Coord units & Scale updates -> full (0, 0, H, W) bounds
    sample_names = ["Core1", "Core2"]
    img_dir = _write_calibrated_ome_tiffs(
        tmp_path / "tma_ome",
        sample_names,
        markers=("CD3", "CD8"),
        shape=(100, 120),
        pixel_size_um=0.5,
    )
    # Companion masks cover only a small sub-corner [8:28, 10:30] so full (0, 0, 100, 120) bounds are tested
    for sname in sample_names:
        m_arr = np.zeros((100, 120), dtype=np.uint16)
        m_arr[16:24, 36:44] = 1
        m_arr[56:64, 76:84] = 2
        s_mask_dir = img_dir / "iris_masks" / sname
        s_mask_dir.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(s_mask_dir / f"{sname}_mask.tiff", m_arr)

    table_um = pd.DataFrame(
        {
            "Image": ["Core1", "Core1", "Core2", "Core2"],
            "ObjectNumber": [1, 2, 1, 2],
            "Centroid X \u00b5m": [20.0, 40.0, 20.0, 40.0],
            "Centroid Y \u00b5m": [10.0, 30.0, 10.0, 30.0],
            "cell_type": ["Tumor", "CD8_T", "Tumor", "CD8_T"],
            "CD3": [15.0, 110.0, 18.0, 115.0],
            "CD8": [12.0, 95.0, 14.0, 98.0],
        }
    )
    csv_um = tmp_path / "table_first_um.csv"
    table_um.to_csv(csv_um, index=False, encoding="utf-8")

    ctrl = viewer_ctrl
    if True:
        qapp.processEvents()
        # Load um table BEFORE any image directory
        ctrl.annotation_svc.load_annotation_file(str(csv_um), show_dialog=False)
        qapp.processEvents()

        assert ctrl.state.scale_calibrated is True
        assert ctrl.state.scale_placeholder_from_table is True
        assert ctrl.state.scale_factor == pytest.approx(1.0)
        assert ctrl.state.master_df is not None
        assert ctrl.state.master_df.attrs.get("coordinate_units") == "um"
        np.testing.assert_allclose(
            ctrl.state.master_df["Pos_X"].to_numpy(dtype=float), [20.0, 40.0, 20.0, 40.0]
        )

        # Now bind and load 0.5 um/px OME-TIFF TMA cores with companion masks
        _bind_directory(ctrl, img_dir, ("CD3", "CD8"))
        ctrl.multi_sample_svc.add_samples_to_canvas(sample_names)
        _pump_until(
            qapp,
            lambda: len(ctrl._active_workers) == 0
            and set(sample_names).issubset(ctrl.state.multi_sample_images.keys()),
        )
        qapp.processEvents()

        assert ctrl.state.scale_placeholder_from_table is False
        assert ctrl.state.scale_calibrated is True
        assert ctrl.state.scale_factor == pytest.approx(0.5)
        assert ctrl.state.master_df.attrs.get("coordinate_units") == "px"
        assert ctrl.state.master_df.attrs.get("coordinates_converted_from_um") is True
        np.testing.assert_allclose(
            ctrl.state.master_df["Pos_X"].to_numpy(dtype=float), [40.0, 80.0, 40.0, 80.0]
        )
        np.testing.assert_allclose(
            ctrl.state.master_df["Pos_Y"].to_numpy(dtype=float), [20.0, 60.0, 20.0, 60.0]
        )

        # Verify (image + mask) TMA cores use full (0, 0, H, W) Bounds - {sample} without overlap
        b1 = ctrl.viewer.layers["Bounds - Core1"]
        b2 = ctrl.viewer.layers["Bounds - Core2"]
        expected_box = np.array([[0.0, 0.0], [0.0, 120.0], [100.0, 120.0], [100.0, 0.0]])
        np.testing.assert_allclose(np.asarray(b1.data[0], dtype=float), expected_box)
        np.testing.assert_allclose(np.asarray(b2.data[0], dtype=float), expected_box)

        sc1 = np.asarray(b1.scale[-2:], dtype=float)
        sc2 = np.asarray(b2.scale[-2:], dtype=float)
        tr1 = np.asarray(b1.translate[-2:], dtype=float)
        tr2 = np.asarray(b2.translate[-2:], dtype=float)
        w1_min = tr1
        w1_max = tr1 + np.array([100.0, 120.0]) * sc1
        w2_min = tr2
        w2_max = tr2 + np.array([100.0, 120.0]) * sc2
        sep_y = (w1_max[0] <= w2_min[0]) or (w2_max[0] <= w1_min[0])
        sep_x = (w1_max[1] <= w2_min[1]) or (w2_max[1] <= w1_min[1])
        assert sep_y or sep_x

        # Live Scale update (0.5 -> 0.25 um/px) reconciles coordinates proportionally
        ctrl.control_widget.spin_scale.setValue(0.25)
        qapp.processEvents()
        np.testing.assert_allclose(
            ctrl.state.master_df["Pos_X"].to_numpy(dtype=float), [80.0, 160.0, 80.0, 160.0]
        )

        # Live Coord units toggle ("px" <-> "um") reconciles coordinates cleanly
        ctrl._on_coordinate_units_changed("px")
        qapp.processEvents()
        assert ctrl.state.master_df.attrs.get("coordinates_converted_from_um") is False
        np.testing.assert_allclose(
            ctrl.state.master_df["Pos_X"].to_numpy(dtype=float), [20.0, 40.0, 20.0, 40.0]
        )

        ctrl.control_widget.spin_scale.setValue(0.5)
        ctrl._on_coordinate_units_changed("um")
        qapp.processEvents()
        assert ctrl.state.master_df.attrs.get("coordinates_converted_from_um") is True
        np.testing.assert_allclose(
            ctrl.state.master_df["Pos_X"].to_numpy(dtype=float), [40.0, 80.0, 40.0, 80.0]
        )


def test_default_hidden_loaded_tissue_boundaries_and_hole_island_fidelity(
    qapp: Any, tmp_path: Path, monkeypatch: Any, viewer_ctrl: ViewerController
) -> None:
    """Verify loaded *_boundary.json layers default to visible=False with island+hole net area, and auto_segment_boundary reveals them."""
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *a, **k: QMessageBox.Ok))
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: QMessageBox.Ok))

    sample_names = ["CoreA", "CoreB"]
    img_dir = _write_calibrated_ome_tiffs(
        tmp_path / "bnd_samples",
        sample_names,
        markers=("CD3", "CD8"),
        shape=(100, 100),
        pixel_size_um=1.0,
    )

    island_1 = [[10.0, 10.0], [10.0, 60.0], [60.0, 60.0], [60.0, 10.0]]
    island_2 = [[70.0, 70.0], [70.0, 92.0], [92.0, 92.0], [92.0, 70.0]]
    lumen_hole = [[24.0, 24.0], [24.0, 46.0], [46.0, 46.0], [46.0, 24.0]]
    incl_arrs = [np.asarray(island_1, dtype=float), np.asarray(island_2, dtype=float)]
    excl_arrs = [np.asarray(lumen_hole, dtype=float)]

    outer_only_area, _, _ = compute_viable_tissue_area(
        incl_arrs, (100, 100), None, 1.0, calibrated=True, exclusion_polygons=None
    )
    expected_net_area, _, _ = compute_viable_tissue_area(
        incl_arrs, (100, 100), None, 1.0, calibrated=True, exclusion_polygons=excl_arrs
    )
    assert expected_net_area < outer_only_area - 200.0

    for sname in sample_names:
        payload = {
            "sample_name": sname,
            "vertices": island_1,
            "inclusion_polygons": [island_1, island_2],
            "exclusion_polygons": [lumen_hole],
            "scale": 1.0,
        }
        (img_dir / f"{sname}_boundary.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )

    ctrl = viewer_ctrl
    if True:
        qapp.processEvents()
        _bind_directory(ctrl, img_dir, ("CD3", "CD8"))

        # Single-sample load: Boundary - CoreA is hidden by default while areas_map has net hole-subtracted area
        ctrl.image_svc.on_sample_selected("CoreA")
        _pump_until(
            qapp,
            lambda: len(ctrl._active_workers) == 0 and ctrl.state.raw_image is not None,
        )
        qapp.processEvents()

        b_single = ctrl.viewer.layers["Boundary - CoreA"]
        assert b_single.visible is False
        assert len(b_single.data) == 2
        assert len(b_single.metadata.get("exclusion_polygons") or []) == 1
        assert ctrl.state.areas_map["CoreA"] == pytest.approx(expected_net_area, rel=1e-4)

        # Multi-sample TMA load: both Boundary layers hidden by default, areas_map populated
        ctrl.multi_sample_svc.add_samples_to_canvas(sample_names)
        _pump_until(
            qapp,
            lambda: len(ctrl._active_workers) == 0
            and set(sample_names).issubset(ctrl.state.multi_sample_images.keys()),
        )
        qapp.processEvents()

        for sname in sample_names:
            b_lyr = ctrl.viewer.layers[f"Boundary - {sname}"]
            assert b_lyr.visible is False
            assert len(b_lyr.data) == 2
            assert len(b_lyr.metadata.get("exclusion_polygons") or []) == 1
            assert ctrl.state.areas_map[sname] == pytest.approx(expected_net_area, rel=1e-4)

        tb_row = next(r for r in ctrl.legend_widget.seg_rows if r.name == "Tissue Boundaries")
        assert tb_row.checkbox.isChecked() is False

        # Explicit Auto-Segment Boundary reveals Tissue Boundary layers (visible == True)
        ctrl.boundary_svc.auto_segment_boundary()
        qapp.processEvents()

        for sname in sample_names:
            b_lyr = ctrl.viewer.layers[f"Boundary - {sname}"]
            assert b_lyr.visible is True
            assert ctrl.state.areas_map[sname] > 0.0
        assert tb_row.checkbox.isChecked() is True


def test_global_dark_qtooltip_and_elided_only_channel_tooltips(qapp: Any) -> None:
    """Verify dark QToolTip palette/QSS and elided-only channel tooltips while keeping custom ROI tooltips."""
    apply_dark_tooltip_theme(qapp)
    qss_first = str(qapp.styleSheet() or "")
    apply_dark_tooltip_theme(qapp)
    qss_second = str(qapp.styleSheet() or "")
    assert qss_first == qss_second
    assert "QToolTip" in qss_first
    assert "#161b22" in qss_first.lower()
    assert "#e6edf3" in qss_first.lower()

    pal = QToolTip.palette()
    role_base = getattr(QPalette, "ToolTipBase", QPalette.ColorRole.ToolTipBase)
    role_text = getattr(QPalette, "ToolTipText", QPalette.ColorRole.ToolTipText)
    assert pal.color(role_base).name().lower() == "#161b22"
    assert pal.color(role_text).name().lower() == "#e6edf3"

    viewer = napari.Viewer(show=False)
    legend = ViewerLegendWidget(viewer)
    try:
        long_marker = "Phospho_STAT3_Tyr705_Nuclear_Functional_Signal_Channel"
        for marker_name in ("CD3", "DAPI", long_marker):
            lyr = viewer.add_image(
                np.zeros((24, 24), dtype=np.uint8),
                name=marker_name,
                metadata={"marker": marker_name, "layer_type": "channel"},
            )
            legend.add_channel_row(lyr, marker_name, "#44AAFF")

        roi_lyr = viewer.add_shapes(
            [np.array([[2.0, 2.0], [2.0, 16.0], [16.0, 16.0], [16.0, 2.0]])],
            shape_type="polygon",
            name="Segmentation Preview ROI",
            metadata={"layer_type": "roi_preview"},
        )
        legend.add_ref_row(roi_lyr, "Segmentation Preview ROI", "#00FFAA", layer_type="shapes")

        legend.resize(280, 420)
        legend.show()
        qapp.processEvents()

        for short_name in ("CD3", "DAPI"):
            row = next(r for r in legend.channel_rows if r.name == short_name)
            row.label.resize(160, 20)
            qapp.processEvents()
            assert row.label.displayed_text() == short_name
            assert row.label.toolTip() == ""

        long_row = next(r for r in legend.channel_rows if r.name == long_marker)
        long_row.label.resize(58, 20)
        qapp.processEvents()
        assert long_row.label.displayed_text() != long_marker
        assert long_row.label.toolTip() == long_marker

        long_row.label.resize(460, 20)
        qapp.processEvents()
        assert long_row.label.displayed_text() == long_marker
        assert long_row.label.toolTip() == ""

        roi_row = next(r for r in legend.seg_rows if r.name == "Segmentation Preview ROI")
        roi_row.label.resize(340, 20)
        qapp.processEvents()
        assert "Click to select and edit ROI on canvas" in roi_row.label.toolTip()
    finally:
        legend.close()
        viewer.close()
        qapp.processEvents()


def test_grouped_channels_retained_in_main_channels_with_two_way_sync(qapp: Any) -> None:
    """Verify grouped markers stay visible in main Channels section with recursion-free two-way visibility and color sync."""
    viewer = napari.Viewer(show=False)
    legend = ViewerLegendWidget(viewer)
    try:
        markers = ["DAPI", "CD3", "CD8", "PanCK"]
        for m_name in markers:
            lyr = viewer.add_image(
                np.zeros((16, 16), dtype=np.uint8),
                name=m_name,
                colormap="gray",
                visible=True,
                metadata={"marker": m_name, "layer_type": "channel"},
            )
            legend.add_channel_row(lyr, m_name, "#FFFFFF")

        legend.create_channel_group("T Cells", ["CD3", "CD8"])
        legend.show()
        qapp.processEvents()

        main_sec = legend._ungrouped_section
        t_sec = legend._channel_group_widgets["T Cells"]
        assert main_sec is not None
        assert [r.name for r in main_sec.rows] == markers
        assert [r.name for r in t_sec.rows] == ["CD3", "CD8"]
        for m_row in main_sec.rows:
            assert not m_row.isHidden()

        grp_cd3 = next(r for r in t_sec.rows if r.name == "CD3")
        main_cd3 = next(r for r in main_sec.rows if r.name == "CD3")
        grp_cd8 = next(r for r in t_sec.rows if r.name == "CD8")
        main_cd8 = next(r for r in main_sec.rows if r.name == "CD8")

        grp_vis_events: List[Tuple[str, bool]] = []
        main_vis_events: List[Tuple[str, bool]] = []
        color_events: List[Tuple[str, str]] = []
        grp_cd3.visibilityChanged.connect(lambda n, v: grp_vis_events.append((n, v)))
        grp_cd8.visibilityChanged.connect(lambda n, v: grp_vis_events.append((n, v)))
        main_cd3.visibilityChanged.connect(lambda n, v: main_vis_events.append((n, v)))
        main_cd8.visibilityChanged.connect(lambda n, v: main_vis_events.append((n, v)))
        legend.channelColorChanged.connect(lambda n, c: color_events.append((n, c.lower())))

        # Toggle CD3 off from group row -> syncs main row silently, group tristate header, main header, and Napari layer
        grp_cd3.checkbox.setChecked(False)
        qapp.processEvents()
        assert viewer.layers["CD3"].visible is False
        assert main_cd3.checkbox.isChecked() is False
        assert t_sec.checkbox.checkState() == Qt.PartiallyChecked
        assert main_sec.checkbox.checkState() == Qt.PartiallyChecked
        assert grp_vis_events == [("CD3", False)]
        assert main_vis_events == []

        # Toggle CD8 off from main Channels row -> syncs group row silently, group header -> Unchecked, and Napari layer
        main_cd8.checkbox.setChecked(False)
        qapp.processEvents()
        assert viewer.layers["CD8"].visible is False
        assert grp_cd8.checkbox.isChecked() is False
        assert t_sec.checkbox.checkState() == Qt.Unchecked
        assert "(0/2)" in t_sec.lbl_title.text()
        assert "(2/4)" in main_sec.lbl_title.text()
        assert grp_vis_events == [("CD3", False)]
        assert main_vis_events == [("CD8", False)]

        # Group header Checked restores both CD3 and CD8 in both sections
        t_sec.checkbox.setCheckState(Qt.Checked)
        qapp.processEvents()
        assert viewer.layers["CD3"].visible is True
        assert viewer.layers["CD8"].visible is True
        assert main_cd3.checkbox.isChecked() is True
        assert main_cd8.checkbox.isChecked() is True
        assert main_sec.checkbox.checkState() == Qt.Checked

        # Color edits from group row and main row update mirrors + Napari colormaps without recursion
        grp_cd3.update_swatch_display("#00FFCC")
        grp_cd3.colorChanged.emit("CD3", "#00FFCC")
        qapp.processEvents()
        assert main_cd3.hex_color.lower() == "#00ffcc"
        assert mcolors.to_hex(viewer.layers["CD3"].colormap.colors[-1][:3]).lower() == "#00ffcc"

        main_cd8.update_swatch_display("#FF55AA")
        main_cd8.colorChanged.emit("CD8", "#FF55AA")
        qapp.processEvents()
        assert grp_cd8.hex_color.lower() == "#ff55aa"
        assert mcolors.to_hex(viewer.layers["CD8"].colormap.colors[-1][:3]).lower() == "#ff55aa"
        assert color_events == [("CD3", "#00ffcc"), ("CD8", "#ff55aa")]
    finally:
        legend.close()
        viewer.close()
        qapp.processEvents()


def test_hitl_and_gating_statistical_invariants(qapp: Any) -> None:
    """Verify 4-model JSD [0, 1] normalization, unit-mean sample weights, HITL defaults/scale guard, and scale-aware gating + delete/reset."""
    # 1. Generalized 4-model JSD normalized by min(H(w), ln K)
    le4 = LabelEncoder().fit(["C0", "C1", "C2", "C3"])
    df_jsd = pd.DataFrame({"f0": [1.0, 2.0, 3.0]})
    p_m1 = np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
    p_m2 = np.array([[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
    p_m3 = np.array([[0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
    p_m4 = np.array([[0.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
    models_4 = {
        "m1": _FixedProbModel(p_m1),
        "m2": _FixedProbModel(p_m2),
        "m3": _FixedProbModel(p_m3),
        "m4": _FixedProbModel(p_m4),
    }
    les_4 = {k: le4 for k in models_4}
    feats_4 = {k: ["f0"] for k in models_4}
    pred_df, _, _ = predict_ensemble_with_triage(df_jsd, models_4, les_4, feats_4)
    jsd_vals = pred_df["epistemic_jsd"].to_numpy(dtype=float)
    assert np.all((jsd_vals >= 0.0) & (jsd_vals <= 1.0))
    assert jsd_vals[0] == pytest.approx(1.0, abs=1e-6)
    assert jsd_vals[1] == pytest.approx(0.5, abs=1e-6)
    assert jsd_vals[2] == pytest.approx(0.0, abs=1e-9)

    le2 = LabelEncoder().fit(["C0", "C1"])
    models_k2 = {
        "m1": _FixedProbModel(np.array([[1.0, 0.0]])),
        "m2": _FixedProbModel(np.array([[1.0, 0.0]])),
        "m3": _FixedProbModel(np.array([[0.0, 1.0]])),
        "m4": _FixedProbModel(np.array([[0.0, 1.0]])),
    }
    pred_k2, _, _ = predict_ensemble_with_triage(
        pd.DataFrame({"f0": [1.0]}),
        models_k2,
        {k: le2 for k in models_k2},
        {k: ["f0"] for k in models_k2},
    )
    assert float(pred_k2["epistemic_jsd"].iloc[0]) == pytest.approx(1.0, abs=1e-6)

    # 2. Unit-mean training sample weights
    y_imb = np.array([0] * 50 + [1] * 12 + [2] * 3, dtype=int)
    sw_plain, _ = compute_sample_weights_for_fit(y_imb)
    assert float(np.mean(sw_plain)) == pytest.approx(1.0, abs=1e-12)
    base_decay = np.linspace(0.25, 2.0, len(y_imb))
    sw_decayed, _ = compute_sample_weights_for_fit(y_imb, base_sample_weight=base_decay)
    assert float(np.mean(sw_decayed)) == pytest.approx(1.0, abs=1e-12)

    # 3. HITLEnsembleConfig defaults & explicit intensity_scale="arcsinh" preventing double-arcsinh at vmax=10.2
    cfg_default = HITLEnsembleConfig()
    assert cfg_default.arcsinh_cofactor == pytest.approx(5.0)
    assert cfg_default.enable_em_prior_shift is False

    rng = np.random.default_rng(7)
    n_pre = 80
    cd3_asinh = np.concatenate([rng.uniform(0.1, 0.6, 40), rng.uniform(4.5, 10.2, 40)])
    cd3_asinh[-1] = 10.2
    ck_asinh = np.concatenate([rng.uniform(4.2, 9.8, 40), rng.uniform(0.1, 0.5, 40)])
    df_pre = pd.DataFrame(
        {
            "Image": ["Core1"] * n_pre,
            "ObjectNumber": np.arange(1, n_pre + 1),
            "CD3": cd3_asinh,
            "PanCK": ck_asinh,
        }
    )
    prior_2 = pd.DataFrame(
        {"CD3": [1, 0], "PanCK": [0, 1]},
        index=["T_Cell", "Tumor"],
    )
    cfg_asinh = HITLEnsembleConfig(
        intensity_scale="arcsinh",
        enable_eb_alignment=False,
        min_cells_per_type=5,
    )
    z_frame, detected_asinh = _to_arcsinh_frame(
        df_pre, ["CD3", "PanCK"], cofactor=1.0, config=cfg_asinh
    )
    assert detected_asinh is True
    assert float(z_frame["CD3"].max()) == pytest.approx(10.2)

    cal_ref = fit_prior_calibrator(df_pre, prior_2, config=cfg_asinh)
    assert cal_ref["is_arcsinh"] is True
    cal_cd3 = cal_ref["calibration_df"].set_index("marker").loc["CD3"]
    assert bool(cal_cd3["is_arcsinh"]) is True
    assert float(cal_cd3["final_pos_threshold_z"]) > float(np.arcsinh(10.2))
    s1_res = run_stage1_seed_selection(
        df_pre, prior_2, config=cfg_asinh, enable_eb_alignment=False
    )
    assert bool(s1_res.cal_thresh_df["is_arcsinh"].all()) is True

    # 3b. Simplex compositional invariance vs global 2.0x over-illumination in EB core aligner
    eb_markers = ["CK", "CD3", "CD8", "CD20"]
    eb_prior = pd.DataFrame(
        [
            [1, 0, 0, 0],
            [0, 1, 1, 0],
            [0, 0, 0, 1],
        ],
        index=["Tumor", "CD8_T", "B_Cell"],
        columns=eb_markers,
    )
    eb_rows: List[Dict[str, Any]] = []
    core_specs = (
        ("Core_Ref", 1.0, (40, 30, 30)),
        ("Core_Lymphoid", 1.0, (0, 85, 15)),
        ("Core_2x", 2.0, (40, 30, 30)),
    )
    for cname, g_mult, (n_tum, n_t8, n_b) in core_specs:
        ct_groups = (("Tumor", n_tum), ("CD8_T", n_t8), ("B_Cell", n_b))
        idx = 0
        for ct_name, n_ct in ct_groups:
            for k in range(n_ct):
                frac = float(k) / float(max(n_ct - 1, 1))
                vals = np.full(len(eb_markers), 1.5, dtype=float)
                if ct_name == "Tumor":
                    vals[0] = 50.0 + 20.0 * frac
                elif ct_name == "CD8_T":
                    vals[1] = 48.0 + 20.0 * frac
                    vals[2] = 44.0 + 18.0 * frac
                else:
                    vals[3] = 46.0 + 20.0 * frac
                vals = np.clip(vals * g_mult + rng.normal(0.0, 0.15, size=len(eb_markers)), 0.1, None)
                rec = {m: float(v) for m, v in zip(eb_markers, vals)}
                rec["file"] = cname
                rec["voron_x"] = float((idx % 10) * 15.0)
                rec["voron_y"] = float((idx // 10) * 15.0)
                eb_rows.append(rec)
                idx += 1
    df_eb_simplex = pd.DataFrame(eb_rows)
    eb_aligner = fit_eb_core_aligner(
        df_eb_simplex[df_eb_simplex["file"] == "Core_Ref"],
        eb_prior,
        already_arcsinh=False,
    )
    _, eb_diag = apply_eb_core_aligner(df_eb_simplex, eb_aligner, already_arcsinh=False)
    gain_lymphoid = float(eb_diag.loc[eb_diag["file"] == "Core_Lymphoid", "gain"].iloc[0])
    gain_2x = float(eb_diag.loc[eb_diag["file"] == "Core_2x", "gain"].iloc[0])
    assert gain_lymphoid == 1.0
    assert 0.40 <= gain_2x <= 0.65
    df_eb_nan = df_eb_simplex[df_eb_simplex["file"] == "Core_Ref"].copy()
    df_eb_nan.iloc[0, df_eb_nan.columns.get_loc("voron_x")] = np.nan
    df_eb_nan.iloc[1, df_eb_nan.columns.get_loc("voron_y")] = np.nan
    assert all(np.isfinite(v) for v in fit_prior_calibrator(df_eb_nan, eb_prior, already_arcsinh=False)["tau_z"].values())
    assert fit_eb_core_aligner(df_eb_nan, eb_prior, already_arcsinh=False) is not None

    # 4. Native GateDefinition.evaluate(raw_df) with Arcsinh and fixed-bounds Min-Max + Delete Gate / Reset Tree
    raw_gate_df = pd.DataFrame(
        {
            "Image": ["S1"] * 6,
            "ObjectNumber": [1, 2, 3, 4, 5, 6],
            "Pos_X": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            "Pos_Y": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            "CD3": [2.0, 10.0, 48.0, 55.0, 120.0, 200.0],
            "CD8": [0.0, 20.0, 40.0, 130.0, 180.0, 20.0],
            "PanCK": [150.0, 140.0, 10.0, 8.0, 5.0, 6.0],
        }
    )
    asinh_thr = float(np.arcsinh(50.0 / 5.0))
    gate_asinh = GateDefinition(
        name="CD3_Pos",
        marker="CD3",
        threshold=asinh_thr,
        direction="above",
        metadata={"scale_mode": "Arcsinh", "cofactor": 5.0},
    )
    assert gate_asinh.evaluate(raw_gate_df).tolist() == [False, False, False, True, True, True]

    gate_minmax = GateDefinition(
        name="CD3_CD8_DP",
        marker="CD3",
        threshold=0.25,
        direction="above",
        metadata={
            "scale_mode": "Min-Max Normalized",
            "norm_bounds": {"CD3": [0.0, 200.0]},
            "extra_rules": [
                {
                    "marker": "CD8",
                    "threshold": 0.5,
                    "direction": "above",
                    "norm_min": 0.0,
                    "norm_max": 200.0,
                }
            ],
        },
    )
    single_row_sub = raw_gate_df.iloc[[3]].copy()
    assert gate_minmax.evaluate(single_row_sub).tolist() == [True]
    assert gate_minmax.evaluate(raw_gate_df).tolist() == [False, False, False, True, True, False]

    st = ViewerAppState()
    st.master_df = raw_gate_df.copy()
    st.markers = ["CD3", "CD8", "PanCK"]
    ctx = AppContext(viewer=None, state=st)
    mg = ManualGatingWidget(ctx=ctx)
    studio = GatingStudioDialog(host_widget=mg)
    try:
        mg.set_data(st.master_df, markers=st.markers)
        idx_lin = next(
            i
            for i in range(mg.combo_scale.count())
            if "linear" in mg.combo_scale.itemText(i).lower()
        )
        mg.combo_scale.setCurrentIndex(idx_lin)
        idx_1d = next(
            i
            for i in range(mg.combo_mode.count())
            if mg.combo_mode.itemText(i).startswith("1D")
        )
        mg.combo_mode.setCurrentIndex(idx_1d)

        mg.combo_x.setCurrentText("PanCK")
        mg.spin_tx.setValue(100.0)
        mg.combo_target_pop.setCurrentIndex(0)
        mg.txt_phenotype_name.setText("Epithelial")
        mg._apply_gate()

        mg.combo_x.setCurrentText("CD3")
        mg.spin_tx.setValue(50.0)
        mg.combo_target_pop.setCurrentIndex(0)
        mg.txt_phenotype_name.setText("T_Lineage")
        mg._apply_gate()

        assert st.master_df["Manual_Gate"].tolist() == [
            "Epithelial",
            "Epithelial",
            "Unassigned",
            "T_Lineage",
            "T_Lineage",
            "T_Lineage",
        ]

        studio._sync_from_host()
        studio.combo_col.setCurrentText("Manual_Gate")
        root_item = studio.tree_hierarchy.topLevelItem(0)
        assert root_item is not None
        t_item = next(
            root_item.child(i)
            for i in range(root_item.childCount())
            if "T_Lineage" in root_item.child(i).text(0)
        )
        studio.tree_hierarchy.setCurrentItem(t_item)
        t_item.setSelected(True)
        studio._delete_selected_tree_gate()
        qapp.processEvents()

        assert st.master_df["Manual_Gate"].tolist() == [
            "Epithelial",
            "Epithelial",
            "Unassigned",
            "Unassigned",
            "Unassigned",
            "Unassigned",
        ]

        studio._clear_applied_gates()
        qapp.processEvents()
        assert st.master_df["Manual_Gate"].tolist() == ["Unassigned"] * 6
    finally:
        studio.close()
        mg.close()
        qapp.processEvents()


def test_spatial_analyzer_midp_stouffer_roi_frames_cozi_and_clr() -> None:
    """Verify mid-p empirical probit Stouffer Type-I control, px/um ROISpec alignment, COZI Unassigned handling, and categorical CLR."""
    # 1. Lancaster mid-p empirical probit two-stage Stouffer: null Type-I control on rare n=2 pairs + true enrichment detection
    rows: List[Dict[str, Any]] = []
    for core_idx in range(10):
        sname = f"Core_{core_idx + 1}"
        # 6x6 ambient stroma grid (spacing 20 px)
        for gy in range(6):
            for gx in range(6):
                rows.append(
                    {
                        "Image": sname,
                        "Pos_X": float(10 + gx * 20),
                        "Pos_Y": float(10 + gy * 20),
                        "cell_type": "Stroma",
                    }
                )
        # Rare n=2 pair: 1 edge in Core_1 only, 0 edges in Cores 2..10
        if core_idx == 0:
            rare_coords = [(14.0, 14.0), (95.0, 95.0), (16.0, 16.0), (95.0, 15.0)]
        else:
            rare_coords = [(12.0, 12.0), (12.0, 108.0), (108.0, 12.0), (108.0, 108.0)]
        for r_ct, (rx, ry) in zip(("RareA", "RareA", "RareB", "RareB"), rare_coords):
            rows.append({"Image": sname, "Pos_X": rx, "Pos_Y": ry, "cell_type": r_ct})

        # True enriched pair co-localized tightly across every core
        for pair_k in range(4):
            bx = float(25 + pair_k * 22)
            by = 55.0
            rows.append({"Image": sname, "Pos_X": bx, "Pos_Y": by, "cell_type": "EnrA"})
            rows.append({"Image": sname, "Pos_X": bx + 1.5, "Pos_Y": by + 1.0, "cell_type": "EnrB"})

    df_inter = pd.DataFrame(rows)
    res_inter = run_pairwise_interactions(
        df_inter,
        cell_type_col="cell_type",
        sample_col="Image",
        mode="radius",
        radius_um=8.0,
        n_permutations=199,
        seed=42,
    )
    summary = res_inter.pairwise_df
    rare_row = summary[
        (summary["source_type"] == "RareA") & (summary["target_type"] == "RareB")
    ].iloc[0]
    assert float(rare_row["p_two_sided"]) > 0.05

    enr_row = summary[
        (summary["source_type"] == "EnrA") & (summary["target_type"] == "EnrB")
    ].iloc[0]
    assert float(enr_row["z_score"]) > 2.5
    assert float(enr_row["p_enrich"]) < 0.01

    # 2. ROISpec px vs um coordinate frame alignment in compute_cell_density & compute_cell_proportions
    df_px = pd.DataFrame(
        {
            "Image": ["S1", "S1", "S1"],
            "Pos_X": [40.0, 80.0, 180.0],
            "Pos_Y": [40.0, 80.0, 180.0],
            "cell_type": ["Tumor", "CD8_T", "Tumor"],
        }
    )
    df_um = pd.DataFrame(
        {
            "Image": ["S1", "S1", "S1"],
            "Pos_X": [20.0, 40.0, 90.0],
            "Pos_Y": [20.0, 40.0, 90.0],
            "cell_type": ["Tumor", "CD8_T", "Tumor"],
        }
    )
    df_um.attrs["coordinate_units"] = "um"
    df_um.attrs["microns_per_pixel"] = 0.5

    poly_px = np.array([[0.0, 0.0], [0.0, 100.0], [100.0, 100.0], [100.0, 0.0]])
    poly_um = np.array([[0.0, 0.0], [0.0, 50.0], [50.0, 50.0], [50.0, 0.0]])
    roi_px = ROISpec(
        name="R1",
        sample="S1",
        inclusion_polygons=[poly_px],
        microns_per_pixel=0.5,
        coordinate_unit="px",
    )
    roi_um = ROISpec(
        name="R1",
        sample="S1",
        inclusion_polygons=[poly_um],
        coordinate_unit="um",
    )

    dens_totals: List[float] = []
    prop_tumors: List[float] = []
    for frame_df in (df_px, df_um):
        for roi_spec in (roi_px, roi_um):
            d_res = compute_cell_density(
                frame_df,
                cell_type_col="cell_type",
                sample_col="Image",
                rois=[roi_spec],
                scale_factor=0.5,
            )
            assert float(d_res.roi_areas_df["Area_um2"].iloc[0]) == pytest.approx(2500.0, rel=1e-6)
            rep_s1 = d_res.replicates_df[d_res.replicates_df["cell_type"] != "All Cells"]
            assert int(rep_s1["Count"].sum()) == 2
            dens_totals.append(float(rep_s1["Density"].sum()))

            p_res = compute_cell_proportions(
                frame_df,
                cell_type_col="cell_type",
                sample_col="Image",
                denominator_mode="roi_compartment",
                rois=[roi_spec],
                scale_factor=0.5,
            )
            tum_prop = float(
                p_res.replicates_df.loc[
                    p_res.replicates_df["cell_type"] == "Tumor", "proportion"
                ].iloc[0]
            )
            prop_tumors.append(tum_prop)

    np.testing.assert_allclose(dens_totals, [800.0, 800.0, 800.0, 800.0], rtol=1e-6)
    np.testing.assert_allclose(prop_tumors, [0.5, 0.5, 0.5, 0.5], rtol=1e-6)

    # 3. COZI unannotated cell exclusion (-> "Unassigned", ID == -1) + NaN on 0-typed-cell core
    cozi_rows: List[Dict[str, Any]] = []
    for idx in range(12):
        cozi_rows.append(
            {
                "Image": "TypedCore",
                "Pos_X": float(10 + (idx % 4) * 12),
                "Pos_Y": float(10 + (idx // 4) * 12),
                "cell_type": "Tumor" if idx < 5 else ("CD8_T" if idx < 9 else None),
            }
        )
    for idx in range(6):
        cozi_rows.append(
            {
                "Image": "EmptyTypedCore",
                "Pos_X": float(10 + idx * 10),
                "Pos_Y": 20.0,
                "cell_type": "",
            }
        )
    df_cozi = pd.DataFrame(cozi_rows)
    cn_res = run_cozi_neighborhood_cn(
        df_cozi,
        cell_type_col="cell_type",
        sample_col="Image",
        n_niches=2,
        k_neighbors=4,
        n_permutations=49,
        seed=11,
    )
    unannotated_mask = df_cozi["cell_type"].isna() | (df_cozi["cell_type"] == "")
    typed_mask = ~unannotated_mask
    assert np.all(
        cn_res.updated_df.loc[unannotated_mask, "Cellular_Neighborhood_ID"].to_numpy() == -1
    )
    assert (
        cn_res.updated_df.loc[unannotated_mask, "Cellular_Neighborhood"] == "Unassigned"
    ).all()
    assert np.all(
        cn_res.updated_df.loc[typed_mask, "Cellular_Neighborhood_ID"].to_numpy() >= 0
    )
    empty_core_rep = cn_res.replicates_df[cn_res.replicates_df["Image"] == "EmptyTypedCore"]
    assert not empty_core_rep.empty
    assert bool(empty_core_rep["proportion"].isna().all()) is True
    assert bool(empty_core_rep["percentage"].isna().all()) is True

    # 4. Zero-count pd.Categorical retention in compute_cell_proportions CLR
    df_cat = pd.DataFrame(
        {
            "Image": ["S1", "S1", "S1", "S2", "S2", "S2"],
            "Pos_X": [10.0, 20.0, 30.0, 10.0, 20.0, 30.0],
            "Pos_Y": [10.0, 20.0, 30.0, 10.0, 20.0, 30.0],
            "cell_type": pd.Categorical(
                ["Tumor", "Tumor", "CD8_T", "Tumor", "CD8_T", "CD8_T"],
                categories=["Tumor", "CD8_T", "Absent_B_Cell"],
            ),
        }
    )
    prop_cat = compute_cell_proportions(df_cat, cell_type_col="cell_type", sample_col="Image")
    assert "Absent_B_Cell" in prop_cat.cell_types
    absent_rep = prop_cat.replicates_df[prop_cat.replicates_df["cell_type"] == "Absent_B_Cell"]
    assert len(absent_rep) == 2
    assert np.all(absent_rep["count"].to_numpy(dtype=int) == 0)
    assert np.allclose(absent_rep["proportion"].to_numpy(dtype=float), 0.0)

    assert "Absent_B_Cell" in prop_cat.clr_df.columns
    assert np.all(np.isfinite(prop_cat.clr_df["Absent_B_Cell"].to_numpy(dtype=float)))
    clr_row_sums = prop_cat.clr_df[prop_cat.cell_types].sum(axis=1).to_numpy(dtype=float)
    np.testing.assert_allclose(clr_row_sums, [0.0, 0.0], atol=1e-9)


def test_image_first_features_df_wiring_export_guard_cluster_and_batch_regions(
    qapp: Any, tmp_path: Path, monkeypatch: Any, viewer_ctrl: ViewerController
) -> None:
    """Verify image-first features_df canvas rendering, export Verified_CellType protection, Cluster propagation, and BatchService regions."""
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *a, **k: QMessageBox.Ok))
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: QMessageBox.Ok))

    img_dir = _write_calibrated_ome_tiffs(
        tmp_path / "img_first",
        ["Core1"],
        markers=("CD3", "CD8"),
        shape=(64, 64),
        pixel_size_um=1.0,
    )
    mask_2d = np.zeros((64, 64), dtype=np.uint16)
    coords = [(12, 12), (12, 36), (36, 12), (36, 36), (24, 24), (48, 48)]
    yy, xx = np.mgrid[0:64, 0:64]
    for obj_id, (cy, cx) in enumerate(coords, start=1):
        mask_2d[((yy - cy) ** 2 + (xx - cx) ** 2) <= 16] = obj_id
    mask_sub = img_dir / "iris_masks" / "Core1"
    mask_sub.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(mask_sub / "Core1_mask.tiff", mask_2d)

    ctrl = viewer_ctrl
    if True:
        qapp.processEvents()
        _bind_directory(ctrl, img_dir, ("CD3", "CD8"))
        ctrl.multi_sample_svc.add_samples_to_canvas(["Core1"])
        _pump_until(
            qapp,
            lambda: len(ctrl._active_workers) == 0
            and "Core1" in ctrl.state.multi_sample_images,
        )
        qapp.processEvents()

        # Image-first workflow: state.master_df remains None while state.features_df holds extracted cells
        assert ctrl.state.master_df is None
        feat_df = pd.DataFrame(
            {
                "Image": ["Core1"] * 6,
                "ObjectNumber": [1, 2, 3, 4, 5, 6],
                "Pos_Y": [float(c[0]) for c in coords],
                "Pos_X": [float(c[1]) for c in coords],
                "CD3_mean": [120.0, 115.0, 10.0, 12.0, 130.0, 8.0],
                "CD8_mean": [95.0, 90.0, 8.0, 9.0, 100.0, 7.0],
                "cell_type": ["LegacyType"] * 6,
                "Verified_CellType": ["StaleVerified"] * 6,
                "HITL_Ensemble_CellType": [
                    "CD8_T",
                    "CD8_T",
                    "Tumor",
                    "Tumor",
                    "CD8_T",
                    "Tumor",
                ],
            }
        )
        ctrl.state.features_df = feat_df
        ctrl.state.verified_celltype_source_col = "cell_type"
        pp = ctrl.phenotyper_panel
        pp.set_data(feat_df, markers=["CD3", "CD8"])
        pp._propagate_prediction_columns(
            feat_df,
            ["HITL_Ensemble_CellType"],
            primary_col="HITL_Ensemble_CellType",
            unique_types=["CD8_T", "Tumor"],
            markers=["CD3", "CD8"],
        )
        qapp.processEvents()
        idx_hitl = ctrl.control_widget.combo_ref.findText("HITL_Ensemble_CellType")
        assert idx_hitl >= 0
        assert "HITL_Ensemble_CellType" in ctrl.state._replaced_phenotype_cols

        assert ctrl.state.master_df is None
        pheno_layers = [
            lyr
            for lyr in ctrl.viewer.layers
            if isinstance(getattr(lyr, "metadata", None), dict)
            and lyr.metadata.get("layer_kind") == "phenotype_labels"
        ]
        assert len(pheno_layers) == 1
        assert set((pheno_layers[0].metadata.get("type_to_rgba") or {}).keys()) == {
            "CD8_T",
            "Tumor",
        }

        # Export protects active HITL_Ensemble_CellType from stale Verified_CellType overwrite
        export_csv = tmp_path / "exported_hitl.csv"
        monkeypatch.setattr(
            QFileDialog,
            "getSaveFileName",
            staticmethod(lambda *a, **k: (str(export_csv), "CSV Files (*.csv)")),
        )
        ctrl._export_updated_phenotypes("csv")
        exported_df = pd.read_csv(export_csv, encoding="utf-8")
        assert exported_df["HITL_Ensemble_CellType"].tolist() == [
            "CD8_T",
            "CD8_T",
            "Tumor",
            "Tumor",
            "CD8_T",
            "Tumor",
        ]

        # Unsupervised clustering on image-first features_df propagates "Cluster" downstream
        idx_km = pp.combo_cluster_method.findText("KMeans")
        assert idx_km >= 0
        pp.combo_cluster_method.setCurrentIndex(idx_km)
        pp.spin_kmeans_k.setValue(2)
        pp._run_clustering()
        _pump_until(
            qapp,
            lambda: pp.btn_run_cluster.isEnabled() and "Cluster" in ctrl.state.features_df.columns,
        )
        qapp.processEvents()

        assert "Cluster" in ctrl.state.features_df.columns
        assert set(ctrl.state.features_df["Cluster"].unique()) != {"Unassigned"}
        assert "Cluster" in ctrl.state.resolved_dfs["Core1"].columns
        assert ctrl.control_widget.combo_ref.findText("Cluster") >= 0
        assert ctrl.analyzer_panel.df is not None
        assert "Cluster" in ctrl.analyzer_panel.df.columns

        # BatchService resolves custom Annotated_Region names via coerce_region_classes & load_annotated_regions_mask_for_sample
        batch_dir = _write_calibrated_ome_tiffs(
            tmp_path / "batch_custom_regions",
            ["BatchCore"],
            markers=("CD3", "CD8"),
            shape=(48, 48),
            pixel_size_um=1.0,
        )
        batch_mask_root = get_default_mask_root(batch_dir)
        custom_specs = coerce_region_classes(
            [{"name": "Germinal_Center", "color": "#AF52DE", "is_excluded": False}]
        )
        gc_id = next(s.class_id for s in custom_specs if s.name == "Germinal_Center")
        ann_arr = np.zeros((48, 48), dtype=np.uint8)
        ann_arr[10:28, 10:28] = gc_id
        ann_arr[30:45, 30:45] = 1
        save_annotated_regions_mask_for_sample(
            batch_mask_root, "BatchCore", ann_arr, region_classes=custom_specs
        )
        loaded_mask, loaded_cls = load_annotated_regions_mask_for_sample(
            batch_dir, "BatchCore", mask_root=batch_mask_root
        )
        assert loaded_mask is not None
        assert any(
            (rc.get("name") if isinstance(rc, dict) else getattr(rc, "name", None))
            == "Germinal_Center"
            for rc in (loaded_cls or [])
        )

        ctrl.multi_sample_svc.clear_canvas()
        ctrl.state.saved_masks_dir = batch_mask_root
        ctrl.state.annotated_region_masks = {}
        ctrl.state.region_classes = [
            {"name": "Germinal_Center", "color": "#AF52DE", "is_excluded": False}
        ]
        _bind_directory(ctrl, batch_dir, ("CD3", "CD8"))

        ctrl.pipeline_service.backends["SyntheticFastSeg"] = _SyntheticMaskBackend()
        fast_seq = SegmentationSequence(
            steps=[
                SegmentationStep(
                    "SyntheticFastSeg", {"nuclear_channel": 0}, rule="Nuclear (Base)"
                )
            ]
        )
        monkeypatch.setattr(
            ctrl.batch_svc,
            "_get_pipeline_groups",
            lambda: {"SyntheticFastSeg": fast_seq},
        )
        ctrl.batch_svc.run_batch_processing()
        _pump_until(
            qapp,
            lambda: "BatchCore" in ctrl.state.batch_results and len(ctrl._active_workers) == 0,
        )
        qapp.processEvents()

        batch_feat_candidates = list(batch_dir.rglob("BatchCore_features.csv"))
        assert len(batch_feat_candidates) == 1
        batch_feat_df = pd.read_csv(batch_feat_candidates[0], encoding="utf-8")
        assert "Annotated_Region" in batch_feat_df.columns
        assert batch_feat_df["Annotated_Region"].tolist() == ["Germinal_Center", "Valid Tissue"]


def test_outer_edge_tma_alignment_disjoint_sync_and_virtual_mosaic(
    qapp: Any, tmp_path: Path, viewer_ctrl: ViewerController
) -> None:
    """Verify off-center TMA outer-edge cell alignment (table-first, image-first, scale change), disjoint master_df sync, and >16-core Virtual Mosaic spatial registration."""
    # 1. Off-center partial TMA punches: table-first, live um/px scale update, and image-first
    punch_names = ["Punch_r1c1", "Punch_r1c2"]
    punch_dir = _write_calibrated_ome_tiffs(
        tmp_path / "partial_punches",
        punch_names,
        markers=("CD3", "CD8"),
        shape=(240, 300),
        pixel_size_um=0.5,
    )
    # At 0.5 um/px: Punch_r1c1 cells occupy [60..140, 20..90] px -> outer bounds (20, 0, 180, 130)
    # Punch_r1c2 cells occupy [60..140, 190..260] px -> outer bounds (20, 150, 180, 300)
    punch_um_df = pd.DataFrame(
        {
            "Image": ["Punch_r1c1", "Punch_r1c1", "Punch_r1c2", "Punch_r1c2"],
            "ObjectNumber": [1, 2, 1, 2],
            "Centroid X \u00b5m": [10.0, 45.0, 95.0, 130.0],
            "Centroid Y \u00b5m": [30.0, 70.0, 30.0, 70.0],
            "cell_type": ["Tumor", "CD8_T", "Tumor", "CD8_T"],
            "CD3": [20.0, 110.0, 22.0, 115.0],
            "CD8": [12.0, 95.0, 14.0, 98.0],
        }
    )
    punch_csv = tmp_path / "partial_punches_um.csv"
    punch_um_df.to_csv(punch_csv, index=False, encoding="utf-8")

    ctrl = viewer_ctrl
    if True:
        qapp.processEvents()
        ctrl.comparison_widget.spin_gap.setValue(10)

        # Table-first load
        ctrl.annotation_svc.load_annotation_file(str(punch_csv), show_dialog=False)
        qapp.processEvents()
        _bind_directory(ctrl, punch_dir, ("CD3", "CD8"))
        ctrl.multi_sample_svc.add_samples_to_canvas(punch_names)
        _pump_until(
            qapp,
            lambda: len(ctrl._active_workers) == 0
            and set(punch_names).issubset(ctrl.state.multi_sample_images.keys()),
        )
        qapp.processEvents()

        b_p1 = ctrl.viewer.layers["Bounds - Punch_r1c1"]
        b_p2 = ctrl.viewer.layers["Bounds - Punch_r1c2"]
        np.testing.assert_allclose(
            np.asarray(b_p1.data[0], dtype=float),
            np.array([[20.0, 0.0], [20.0, 130.0], [180.0, 130.0], [180.0, 0.0]]),
        )
        np.testing.assert_allclose(
            np.asarray(b_p2.data[0], dtype=float),
            np.array([[20.0, 150.0], [20.0, 300.0], [180.0, 300.0], [180.0, 150.0]]),
        )
        w1_right = float(np.max(b_p1.data[0][:, 1]) * b_p1.scale[-1] + b_p1.translate[-1])
        w2_left = float(np.min(b_p2.data[0][:, 1]) * b_p2.scale[-1] + b_p2.translate[-1])
        assert (w2_left - w1_right) == pytest.approx(10.0 * 0.5)

        # Live scale change (0.5 -> 1.0 um/px) refreshes raster core outer-edge bounds & grid
        ctrl.control_widget.spin_scale.setValue(1.0)
        qapp.processEvents()
        # At 1.0 um/px: Punch_r1c2 Pos_X = [95, 130] -> outer X bounds [55, 170]
        np.testing.assert_allclose(
            np.asarray(b_p2.data[0], dtype=float),
            np.array([[0.0, 55.0], [0.0, 170.0], [110.0, 170.0], [110.0, 55.0]]),
        )
        w1_right_1x = float(np.max(b_p1.data[0][:, 1]) * b_p1.scale[-1] + b_p1.translate[-1])
        w2_left_1x = float(np.min(b_p2.data[0][:, 1]) * b_p2.scale[-1] + b_p2.translate[-1])
        assert (w2_left_1x - w1_right_1x) == pytest.approx(10.0 * 1.0)

        # Image-first load: start empty without table, load cores, then attach table
        ctrl.multi_sample_svc.clear_canvas()
        ctrl.state.master_df = None
        ctrl.state.master_adapter = None
        ctrl.state.scale_calibrated = False
        ctrl.state.scale_factor = 1.0
        _bind_directory(ctrl, punch_dir, ("CD3", "CD8"))
        ctrl.multi_sample_svc.add_samples_to_canvas(punch_names)
        _pump_until(
            qapp,
            lambda: len(ctrl._active_workers) == 0
            and set(punch_names).issubset(ctrl.state.multi_sample_images.keys()),
        )
        qapp.processEvents()
        np.testing.assert_allclose(
            np.asarray(ctrl.viewer.layers["Bounds - Punch_r1c2"].data[0], dtype=float),
            np.array([[0.0, 0.0], [0.0, 300.0], [240.0, 300.0], [240.0, 0.0]]),
        )

        ctrl.annotation_svc.load_annotation_file(str(punch_csv), show_dialog=False)
        qapp.processEvents()
        b_if1 = ctrl.viewer.layers["Bounds - Punch_r1c1"]
        b_if2 = ctrl.viewer.layers["Bounds - Punch_r1c2"]
        np.testing.assert_allclose(
            np.asarray(b_if2.data[0], dtype=float),
            np.array([[20.0, 150.0], [20.0, 300.0], [180.0, 300.0], [180.0, 150.0]]),
        )
        assert float(
            np.min(b_if2.data[0][:, 1]) * b_if2.scale[-1]
            + b_if2.translate[-1]
            - (np.max(b_if1.data[0][:, 1]) * b_if1.scale[-1] + b_if1.translate[-1])
        ) == pytest.approx(10.0 * 0.5)

        # >4 non-rXcY cohort preserves 2D grid when Grid gap changes
        ctrl.multi_sample_svc.clear_canvas()
        ctrl.state.master_df = None
        ctrl.state.master_adapter = None
        non_tma_names = [f"CohortSample_{idx}" for idx in range(6)]
        non_tma_dir = _write_calibrated_ome_tiffs(
            tmp_path / "non_tma_6",
            non_tma_names,
            markers=("CD3", "CD8"),
            shape=(60, 80),
            pixel_size_um=1.0,
        )
        _bind_directory(ctrl, non_tma_dir, ("CD3", "CD8"))
        ctrl.multi_sample_svc.add_samples_to_canvas(non_tma_names)
        _pump_until(
            qapp,
            lambda: len(ctrl._active_workers) == 0
            and set(non_tma_names).issubset(ctrl.state.multi_sample_images.keys()),
        )
        qapp.processEvents()
        ctrl.multi_sample_svc.align_samples_on_canvas(non_tma_names, gap=24)
        unique_tx = {
            round(float(ctrl.viewer.layers[f"Bounds - {sn}"].translate[-1]), 3)
            for sn in non_tma_names
        }
        assert len(unique_tx) == 3

        # 2. Disjoint slide-global rebasing centers cell cloud & syncs master_df for Spatial Analyzer
        ctrl.multi_sample_svc.clear_canvas()
        disjoint_dir = _write_calibrated_ome_tiffs(
            tmp_path / "disjoint_core",
            ["DisjointCore"],
            markers=("CD3", "CD8"),
            shape=(100, 120),
            pixel_size_um=1.0,
        )
        disjoint_csv = tmp_path / "disjoint_cells.csv"
        pd.DataFrame(
            {
                "Image": ["DisjointCore", "DisjointCore"],
                "ObjectNumber": [1, 2],
                "Pos_X": [14500.0, 14560.0],
                "Pos_Y": [9200.0, 9250.0],
                "cell_type": ["Tumor", "CD8_T"],
                "CD3": [15.0, 120.0],
                "CD8": [10.0, 105.0],
            }
        ).to_csv(disjoint_csv, index=False, encoding="utf-8")

        _bind_directory(ctrl, disjoint_dir, ("CD3", "CD8"))
        ctrl.annotation_svc.load_annotation_file(str(disjoint_csv), show_dialog=False)
        ctrl.multi_sample_svc.add_samples_to_canvas(["DisjointCore"])
        _pump_until(
            qapp,
            lambda: len(ctrl._active_workers) == 0
            and "DisjointCore" in ctrl.state.multi_sample_images,
        )
        qapp.processEvents()
        np.testing.assert_allclose(
            ctrl.state.master_df["Pos_X"].to_numpy(dtype=float), [30.0, 90.0]
        )
        np.testing.assert_allclose(
            ctrl.state.master_df["Pos_Y"].to_numpy(dtype=float), [25.0, 75.0]
        )
        np.testing.assert_allclose(
            ctrl.state.resolved_dfs["DisjointCore"]["Pos_X"].to_numpy(dtype=float),
            [30.0, 90.0],
        )

        # 3. >16-core Virtual Dask Mosaic outer-edge bounds, rebuild after image-only load, and Spatial Analyzer context
        ctrl.multi_sample_svc.clear_canvas()
        ctrl.state.master_df = None
        ctrl.state.master_adapter = None
        mosaic_names = [f"Mos_r{(i // 6) + 1}c{(i % 6) + 1}" for i in range(18)]
        mosaic_dir = _write_calibrated_ome_tiffs(
            tmp_path / "mosaic_18",
            mosaic_names,
            markers=("CD3", "CD8"),
            shape=(240, 300),
            pixel_size_um=0.5,
        )
        _bind_directory(ctrl, mosaic_dir, ("CD3", "CD8"))
        ctrl.multi_sample_svc.add_samples_to_canvas(mosaic_names)
        _pump_until(
            qapp,
            lambda: len(ctrl._active_workers) == 0
            and len(ctrl.state.mosaic_core_slots) == 18,
        )
        qapp.processEvents()
        assert ctrl.state.mosaic_core_slots["Mos_r1c1"]["w"] == pytest.approx(300.0)
        assert ctrl.state.mosaic_core_slots["Mos_r1c1"]["origin_x"] == pytest.approx(0.0)

        # Attach off-center cell table ([70..130, 170..230] px at 0.5 um/px -> outer bounds (30, 130, 170, 270))
        mos_rows: List[Dict[str, Any]] = []
        for sname in mosaic_names:
            mos_rows.append(
                {
                    "Image": sname,
                    "ObjectNumber": 1,
                    "Pos_X": 170.0,
                    "Pos_Y": 70.0,
                    "cell_type": "Tumor",
                    "CD3": 15.0,
                    "CD8": 10.0,
                }
            )
            mos_rows.append(
                {
                    "Image": sname,
                    "ObjectNumber": 2,
                    "Pos_X": 230.0,
                    "Pos_Y": 130.0,
                    "cell_type": "CD8_T",
                    "CD3": 115.0,
                    "CD8": 98.0,
                }
            )
        mos_csv = tmp_path / "mosaic_18_cells.csv"
        pd.DataFrame(mos_rows).to_csv(mos_csv, index=False, encoding="utf-8")
        ctrl.annotation_svc.load_annotation_file(str(mos_csv), show_dialog=False)
        qapp.processEvents()

        slot_target = ctrl.state.mosaic_core_slots["Mos_r2c3"]
        assert slot_target["origin_y"] == pytest.approx(30.0)
        assert slot_target["origin_x"] == pytest.approx(130.0)
        assert slot_target["h"] == pytest.approx(140.0)
        assert slot_target["w"] == pytest.approx(140.0)

        eff_sc = ctrl.multi_sample_svc._get_effective_scale()
        wy_probe = (float(slot_target["ty"]) + (100.0 - float(slot_target["origin_y"]))) * eff_sc
        wx_probe = (float(slot_target["tx"]) + (200.0 - float(slot_target["origin_x"]))) * eff_sc
        hit_mos = ctrl.multi_sample_svc.resolve_mosaic_point(wy_probe, wx_probe)
        assert hit_mos is not None
        assert hit_mos[0] == "Mos_r2c3"
        assert hit_mos[1] == pytest.approx(100.0)
        assert hit_mos[2] == pytest.approx(200.0)

        sp_ctx = resolve_spatial_canvas_context(ctrl._ctx, df=ctrl.state.master_df)
        expected_tr = (
            (float(slot_target["ty"]) - float(slot_target["origin_y"])) * eff_sc,
            (float(slot_target["tx"]) - float(slot_target["origin_x"])) * eff_sc,
        )
        assert sp_ctx.translation_for("Mos_r2c3") == pytest.approx(expected_tr)

        v_bounds = _collect_viewer_sample_bounds(ctrl.viewer, default_scale=eff_sc)
        assert "Mos_r2c3" in v_bounds
        assert v_bounds["Mos_r2c3"]["translate"] == pytest.approx(expected_tr)

        assert ctrl.phenotyper_panel.jump_to_cell_on_canvas(
            "Mos_r2c3", 200.0, 100.0, cell_id=1
        )
        assert "HITL Selected Cell" in ctrl.viewer.layers
        assert tuple(ctrl.viewer.layers["HITL Selected Cell"].translate) == pytest.approx(
            expected_tr
        )

        ctrl.state.current_sample_name = "Mos_r2c3"
        assert ctrl.review_svc._get_sample_translate() == pytest.approx(expected_tr)

        ctrl.boundary_svc.auto_segment_boundary()
        assert "Boundary - Mos_r2c3" in ctrl.viewer.layers
        assert tuple(ctrl.viewer.layers["Boundary - Mos_r2c3"].translate) == pytest.approx(
            expected_tr
        )
