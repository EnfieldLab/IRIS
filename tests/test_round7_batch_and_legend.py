"""Comprehensive Round 7 verification suite for batch IO, lazy Dask streaming,
session/preset persistence, non-exclusive channel grouping, and 2-tier 25+ sample
segmentation mask legends.
"""
from __future__ import annotations

import ast
import csv
import importlib.util
import json
import pathlib
import re
import sys
import time
from typing import List, Optional

import dask
import dask.array as da
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
import pytest
import tifffile
from dask.callbacks import Callback
from napari.utils.colormaps import Colormap
from qtpy.QtCore import Qt, QtMsgType, qInstallMessageHandler
from qtpy.QtWidgets import (
    QApplication,
    QFileDialog,
    QGroupBox,
    QLabel,
    QMessageBox,
)

from iris_common.widgets.sample_scope import SCOPE_ACTIVE, SCOPE_ALL, SCOPE_SELECTED
from iris_viewer.app.controller import ViewerController
from iris_viewer.core.state import ViewerAppState
from iris_viewer.engine.feature_extraction import extract_cell_features
from iris_viewer.engine.pipeline import SegmentationStep
from iris_viewer.engine.segmentation.base import SegmentationBackend
from iris_viewer.io.mask_store import (
    DEFAULT_MASK_SUBDIR,
    discover_saved_masks_in_directory,
    get_default_mask_root,
    load_saved_sample_masks,
    sanitize_pipeline_filename,
    save_pipeline_mask_for_sample,
    write_batch_segmentation_summary,
)
from iris_viewer.widgets.legend import ViewerLegendWidget
from iris_viewer.widgets.segmentation_panel import SegmentationPanelWidget
from iris_viewer.widgets.segmentation_pipeline_builder import PipelineBuilderWidget

ROUND7_SRC_FILES = [
    "src/iris_viewer/io/mask_store.py",
    "src/iris_viewer/core/state.py",
    "src/iris_viewer/engine/feature_extraction.py",
    "src/iris_viewer/widgets/segmentation_pipeline_builder.py",
    "src/iris_viewer/widgets/segmentation_panel.py",
    "src/iris_viewer/widgets/legend.py",
    "src/iris_viewer/widgets/canvas_legend.py",
    "src/iris_viewer/app/services/multi_sample_service.py",
    "src/iris_viewer/app/services/boundary_service.py",
    "src/iris_viewer/app/services/image_service.py",
    "src/iris_viewer/app/services/batch_service.py",
    "src/iris_viewer/app/controller.py",
]


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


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


def _make_synthetic_tissue(
    shape: tuple[int, int] = (80, 80),
    centers: Optional[List[tuple[int, int]]] = None,
) -> np.ndarray:
    h, w = shape
    img = np.zeros((2, h, w), dtype=np.uint16)
    img[0] = 40
    img[1] = 80
    for cy, cx in centers or [(20, 20), (52, 52)]:
        y0, y1 = max(0, cy - 5), min(h, cy + 5)
        x0, x1 = max(0, cx - 5), min(w, cx + 5)
        img[0, y0:y1, x0:x1] = 1800
        img[1, max(0, y0 - 2) : min(h, y1 + 2), max(0, x0 - 2) : min(w, x1 + 2)] = 1200
    return img


class _SyntheticDualBackend(SegmentationBackend):
    """Deterministic fast segmentation backend producing nuclear + cytoplasm masks."""

    def __init__(self, name: str, shift_x: int = 0) -> None:
        self.name = name
        self.supports_cytoplasm = True
        self._shift_x = shift_x

    def is_available(self) -> bool:
        return True

    def get_default_params(self) -> dict:
        return {}

    def segment(
        self,
        image,
        nuclear_channel,
        membrane_channel=None,
        diameter=None,
        device="cpu",
        expand_radius=0,
        **kwargs,
    ) -> dict:
        h, w = int(image.shape[-2]), int(image.shape[-1])
        nuc = np.zeros((h, w), dtype=np.uint32)
        cyto = np.zeros((h, w), dtype=np.uint32)
        # Cell 1 (fixed across both backends)
        nuc[15:25, 15:25] = 1
        cyto[13:27, 13:27] = 1
        # Cell 2 (shifted when shift_x != 0 to create a deterministic disagreement item)
        x0 = min(w - 14, 46 + self._shift_x)
        nuc[46:56, x0 : x0 + 10] = 2
        cyto[44:58, x0 - 2 : x0 + 12] = 2
        return {"nuclear": nuc, "cytoplasm": cyto}


# ---------------------------------------------------------------------------
# 1. Headless mask_store.py
# ---------------------------------------------------------------------------


def test_round7_mask_store_headless_and_roundtrip(tmp_path, monkeypatch):
    """Verify mask_store.py is Qt/Napari-free and supports save/discover/load/summary."""
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    mask_store_path = repo_root / "src" / "iris_viewer" / "io" / "mask_store.py"
    tree = ast.parse(mask_store_path.read_text(encoding="utf-8"), filename=str(mask_store_path))

    bad_imports: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if any(tok in alias.name.lower() for tok in ("qtpy", "pyqt", "pyside", "napari")):
                    bad_imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            if any(tok in node.module.lower() for tok in ("qtpy", "pyqt", "pyside", "napari")):
                bad_imports.append(node.module)
    assert bad_imports == []

    saved_modules = {k: sys.modules.get(k) for k in ("qtpy", "napari") if k in sys.modules}
    sys.modules["qtpy"] = None  # type: ignore[assignment]
    sys.modules["napari"] = None  # type: ignore[assignment]
    try:
        spec = importlib.util.spec_from_file_location("_headless_mask_store", mask_store_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        assert mod.DEFAULT_MASK_SUBDIR == "iris_masks"
        sys.modules.pop(spec.name, None)
    finally:
        for k in ("qtpy", "napari"):
            if k in saved_modules:
                sys.modules[k] = saved_modules[k]
            else:
                sys.modules.pop(k, None)

    assert sanitize_pipeline_filename("Cellpose (Cyto 2)") == "Cellpose_Cyto_2"
    assert sanitize_pipeline_filename("StarDist / v1.0") == "StarDist_v1.0"
    assert sanitize_pipeline_filename("   ___  ") == "pipeline"

    image_dir = tmp_path / "cohort"
    image_dir.mkdir()
    mask_root = get_default_mask_root(image_dir)
    assert mask_root == image_dir / DEFAULT_MASK_SUBDIR

    nuc = np.zeros((32, 32), dtype=np.uint32)
    nuc[4:10, 4:10] = 1
    nuc[16:22, 16:22] = 2
    cyto = np.zeros((32, 32), dtype=np.uint32)
    cyto[2:12, 2:12] = 1
    cyto[14:24, 14:24] = 2
    cyto[25:30, 25:30] = 3

    p_both = save_pipeline_mask_for_sample(
        mask_root, "Sample_01", "Cellpose (Cyto 2)", nuc, cyto
    )
    assert p_both is not None and p_both.is_file()
    both_raw = tifffile.imread(str(p_both))
    assert both_raw.shape == (2, 32, 32)
    assert both_raw.dtype == np.uint32

    p_nuc_only = save_pipeline_mask_for_sample(
        mask_root, "Sample_01", "StarDist Nuc", nuc, None
    )
    assert p_nuc_only is not None and p_nuc_only.is_file()
    assert tifffile.imread(str(p_nuc_only)).shape == (32, 32)

    p_cyto_only = save_pipeline_mask_for_sample(
        mask_root, "Sample_02", "Cyto Only", None, cyto
    )
    assert p_cyto_only is not None and p_cyto_only.is_file()
    assert tifffile.imread(str(p_cyto_only)).shape == (32, 32)

    # Verify manifest.json structure and absence of leftover temp files
    manifest_01 = json.loads((mask_root / "Sample_01" / "manifest.json").read_text("utf-8"))
    assert manifest_01["sample_name"] == "Sample_01"
    assert manifest_01["pipelines"]["Cellpose (Cyto 2)"]["has_nuclear"] is True
    assert manifest_01["pipelines"]["Cellpose (Cyto 2)"]["has_cytoplasm"] is True
    assert manifest_01["pipelines"]["Cellpose (Cyto 2)"]["nuclear_cells"] == 2
    assert manifest_01["pipelines"]["Cellpose (Cyto 2)"]["cytoplasm_cells"] == 3
    assert manifest_01["pipelines"]["StarDist Nuc"]["has_cytoplasm"] is False

    manifest_02 = json.loads((mask_root / "Sample_02" / "manifest.json").read_text("utf-8"))
    assert manifest_02["pipelines"]["Cyto Only"]["has_nuclear"] is False
    assert manifest_02["pipelines"]["Cyto Only"]["has_cytoplasm"] is True
    assert not list((mask_root / "Sample_01").glob(".*.tmp"))

    # Add companion TIFF in image_dir and verify metadata-only discovery performs ZERO pixel reads
    comp_mask = np.zeros((32, 32), dtype=np.uint32)
    comp_mask[5:12, 5:12] = 1
    tifffile.imwrite(str(image_dir / "Sample_03_mask.tiff"), comp_mask, compression="zlib")
    tifffile.imwrite(
        str(image_dir / "Sample_04_segmentation_mask.tiff"), comp_mask, compression="zlib"
    )

    def _forbid_pixel_read(*_args, **_kwargs):
        raise AssertionError("discover_saved_masks_in_directory must not read TIFF pixels")

    monkeypatch.setattr(tifffile, "imread", _forbid_pixel_read)
    discovered = discover_saved_masks_in_directory(image_dir)
    monkeypatch.undo()

    assert set(discovered.keys()) == {"Sample_01", "Sample_02", "Sample_03", "Sample_04"}
    assert set(discovered["Sample_01"].keys()) == {"Cellpose (Cyto 2)", "StarDist Nuc"}
    assert discovered["Sample_02"] == {"Cyto Only": p_cyto_only}
    assert "Saved Mask" in discovered["Sample_03"]
    assert "Saved Mask" in discovered["Sample_04"]

    loaded_01 = load_saved_sample_masks(image_dir, "Sample_01")
    assert set(loaded_01.keys()) == {"Cellpose (Cyto 2)", "StarDist Nuc"}
    assert np.array_equal(loaded_01["Cellpose (Cyto 2)"]["nuclear"], nuc)
    assert np.array_equal(loaded_01["Cellpose (Cyto 2)"]["cytoplasm"], cyto)
    assert np.array_equal(loaded_01["StarDist Nuc"]["nuclear"], nuc)
    assert loaded_01["StarDist Nuc"]["cytoplasm"] is None

    loaded_01_filtered = load_saved_sample_masks(
        image_dir, "Sample_01", pipeline_names=["StarDist Nuc"]
    )
    assert list(loaded_01_filtered.keys()) == ["StarDist Nuc"]

    loaded_02 = load_saved_sample_masks(image_dir, "Sample_02")
    assert loaded_02["Cyto Only"]["nuclear"] is None
    assert np.array_equal(loaded_02["Cyto Only"]["cytoplasm"], cyto)

    loaded_03 = load_saved_sample_masks(image_dir, "Sample_03")
    assert np.array_equal(loaded_03["Saved Mask"]["nuclear"], comp_mask)

    summary_csv = write_batch_segmentation_summary(
        mask_root,
        [
            {
                "sample_name": "Sample_01",
                "pipeline_name": "Cellpose (Cyto 2)",
                "mask_path": str(p_both),
                "nuclear_cells": 2,
                "cytoplasm_cells": 3,
            },
            {
                "sample_name": "Sample_02",
                "pipeline_name": "Cyto Only",
                "mask_path": str(p_cyto_only),
                "nuclear_cells": 0,
                "cytoplasm_cells": 3,
            },
        ],
    )
    assert summary_csv.is_file()
    with open(summary_csv, "r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2
    assert rows[0]["sample_name"] == "Sample_01"
    assert rows[0]["pipeline_name"] == "Cellpose (Cyto 2)"


# ---------------------------------------------------------------------------
# 2. Lazy Dask Feature Extraction & MultiSampleService.add_samples_to_canvas
# ---------------------------------------------------------------------------


def test_round7_lazy_dask_feature_extraction_and_multisample_canvas(qapp, tmp_path):
    """Verify channel-by-channel Dask feature extraction and lazy Dask TMA canvas loading."""
    rng = np.random.default_rng(7)
    eager_img = rng.integers(10, 2000, size=(4, 64, 64), dtype=np.uint16)
    markers = ["DAPI", "PanCK", "CD3", "Ki67"]

    nuc_mask = np.zeros((64, 64), dtype=np.uint32)
    cyto_mask = np.zeros((64, 64), dtype=np.uint32)
    nuc_mask[10:20, 10:20] = 1
    cyto_mask[8:22, 8:22] = 1
    nuc_mask[35:45, 35:45] = 2
    cyto_mask[33:47, 33:47] = 2

    plane_computes: List[int] = []
    max_planes_per_compute = [0]
    compute_start_count = [0]

    class _PerPlaneTracker(Callback):
        def _start(self, dsk):
            compute_start_count[0] = len(plane_computes)

        def _finish(self, dsk, state, errored):
            delta = len(plane_computes) - compute_start_count[0]
            max_planes_per_compute[0] = max(max_planes_per_compute[0], delta)

    def _make_plane(ch_idx: int) -> np.ndarray:
        plane_computes.append(ch_idx)
        return eager_img[ch_idx]

    dask_stack = da.stack(
        [
            da.from_delayed(dask.delayed(_make_plane)(i), shape=(64, 64), dtype=eager_img.dtype)
            for i in range(4)
        ],
        axis=0,
    )

    class _NoFullComputeDaskProxy:
        """Custom Dask array proxy raising if full 3D (C, H, W) .compute() is ever invoked."""

        def __init__(self, arr: da.Array) -> None:
            self._arr = arr
            self.shape = arr.shape
            self.ndim = arr.ndim
            self.dtype = arr.dtype

        def __getitem__(self, item):
            return self._arr[item]

        def compute(self, *args, **kwargs):
            raise AssertionError("Full (C, H, W) .compute() must never be invoked")

        def __array__(self, *args, **kwargs):
            raise AssertionError("Full (C, H, W) np.asarray() must never be invoked")

    expected_df = extract_cell_features(
        mask=nuc_mask,
        raw_image=eager_img,
        markers=markers,
        scale_factor=0.5,
        selected_morphology=["area", "perimeter", "eccentricity"],
        selected_intensity=["mean", "median", "min", "max", "sum"],
        cytoplasm_mask=cyto_mask,
        compartments=["whole_cell", "nuclear", "cytoplasm", "membrane", "nc_ratio"],
    )

    with _PerPlaneTracker():
        lazy_df = extract_cell_features(
            mask=nuc_mask,
            raw_image=_NoFullComputeDaskProxy(dask_stack),
            markers=markers,
            scale_factor=0.5,
            selected_morphology=["area", "perimeter", "eccentricity"],
            selected_intensity=["mean", "median", "min", "max", "sum"],
            cytoplasm_mask=cyto_mask,
            compartments=["whole_cell", "nuclear", "cytoplasm", "membrane", "nc_ratio"],
        )

    assert len(plane_computes) > 0
    assert max_planes_per_compute[0] == 1
    pd.testing.assert_frame_equal(lazy_df, expected_df)

    # Also verify MultiSampleService.add_samples_to_canvas stays lazy Dask + subsampled clims
    img_dir = tmp_path / "tma"
    img_dir.mkdir()
    big_a = np.zeros((3, 1000, 1000), dtype=np.uint16)
    big_a[0, 100:180, 100:180] = 1500
    big_a[1, 100:180, 100:180] = 900
    big_b = np.zeros((3, 1000, 1000), dtype=np.uint16)
    big_b[0, 200:280, 200:280] = 2200
    big_b[2, 200:280, 200:280] = 750

    path_a = img_dir / "CoreA_r1c1_image.tiff"
    path_b = img_dir / "CoreB_r1c2_image.tiff"
    tifffile.imwrite(str(path_a), big_a, compression="zlib")
    tifffile.imwrite(str(path_b), big_b, compression="zlib")

    mask_a = np.zeros((1000, 1000), dtype=np.uint32)
    mask_a[110:150, 110:150] = 1
    tifffile.imwrite(str(img_dir / "CoreA_r1c1_mask.tiff"), mask_a, compression="zlib")

    # CoreB has no companion _mask.tiff, only a saved mask in iris_masks/
    mask_b = np.zeros((1000, 1000), dtype=np.uint32)
    mask_b[210:250, 210:250] = 1
    save_pipeline_mask_for_sample(
        get_default_mask_root(img_dir), "CoreB_r1c2", "SavedPipe", mask_b, None
    )

    ctrl = ViewerController()
    try:
        ctrl.state.image_dir = img_dir
        ctrl.state.markers = ["DAPI", "PanCK", "CD45"]
        ctrl.state.file_map = {"CoreA_r1c1": path_a, "CoreB_r1c2": path_b}
        ctrl.multi_sample_svc.add_samples_to_canvas(["CoreA_r1c1", "CoreB_r1c2"])
        _pump_until(
            qapp,
            lambda: (
                set(ctrl.state.multi_sample_images.keys()) == {"CoreA_r1c1", "CoreB_r1c2"}
                and len(ctrl._active_workers) == 0
            ),
        )
        for sn in ("CoreA_r1c1", "CoreB_r1c2"):
            raw = ctrl.state.multi_sample_images[sn]
            assert isinstance(raw, da.Array)
            assert sn in ctrl.state.masks_map
        dapi_layers = [lyr for lyr in ctrl.viewer.layers if lyr.name.startswith("DAPI")]
        assert len(dapi_layers) == 2
        for lyr in dapi_layers:
            lo, hi = lyr.contrast_limits
            assert hi > lo
    finally:
        _close_controller(ctrl, qapp)


# ---------------------------------------------------------------------------
# 3. Session JSON & Pipeline Preset Persistence
# ---------------------------------------------------------------------------


def test_round7_session_json_and_pipeline_preset_persistence(qapp, tmp_path, monkeypatch):
    """Verify state, PipelineBuilderWidget presets, and ViewerController session save/load."""
    markers = ["DAPI", "PanCK", "CD45", "Ki67"]

    # A. PipelineBuilderWidget preset export/import
    pb1 = PipelineBuilderWidget()
    pb2 = PipelineBuilderWidget()
    try:
        pb1.update_channel_dropdowns(markers)
        pb2.update_channel_dropdowns(markers)

        grp1 = pb1.tab_widget.widget(0)
        grp1.txt_name.setText("Dual Cellpose InstanSeg")
        sw_nuc = grp1.step_widgets[0]
        sw_nuc.combo_type.setCurrentText("Nuclear (Base)")
        sw_nuc.combo_method.setCurrentText("Cellpose")
        sw_nuc.combo_nuc.setCurrentText("DAPI")
        sw_nuc.spin_cp_diam.setValue(26)
        sw_nuc.spin_cp_flow.setValue(0.55)
        sw_nuc.spin_cp_cellprob.setValue(-0.5)
        sw_nuc.spin_min_cell_area.setValue(25)

        sw_cyto = grp1._add_step()
        sw_cyto.combo_type.setCurrentText("Cytoplasm (Sequential)")
        sw_cyto.combo_method.setCurrentText("InstanSeg")
        sw_cyto.combo_nuc.setCurrentText("DAPI")
        sw_cyto.combo_mem.set_checked_items(["PanCK", "CD45"])
        sw_cyto.spin_is_pixel_size.setValue(0.32)
        sw_cyto.combo_is_target.setCurrentText("cells")

        grp1.chk_auto_complete_cyto.setChecked(True)
        grp1.spin_fallback_dilate.setValue(9)
        grp1.combo_fallback_mode.setCurrentText("watershed")
        grp1.combo_fallback_mem.set_checked_items(["PanCK"])

        pb1._add_group()
        grp2 = pb1.tab_widget.widget(1)
        grp2.txt_name.setText("StarDist Alt")
        sw_sd = grp2.step_widgets[0]
        sw_sd.combo_method.setCurrentText("StarDist")
        sw_sd.combo_nuc.setCurrentText("DAPI")
        sw_sd.chk_sd_model_defaults.setChecked(False)
        sw_sd.spin_sd_prob.setValue(0.62)
        sw_sd.spin_sd_nms.setValue(0.35)
        sw_sd.spin_sd_scale.setValue(1.5)

        exported = pb1.export_pipelines_config()
        assert len(exported) == 2

        preset_path = tmp_path / "preset.json"
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **kw: (str(preset_path), ""))
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **kw: (str(preset_path), ""))
        pb1._on_save_preset()
        assert preset_path.is_file()

        pb2._on_load_preset()
        reexported = pb2.export_pipelines_config()
        assert reexported == exported

        restored_grp1 = pb2.tab_widget.widget(0)
        assert restored_grp1.combo_fallback_mode.currentText() == "watershed"
        assert restored_grp1.spin_fallback_dilate.value() == 9
        assert restored_grp1.combo_fallback_mem.get_checked_items() == ["PanCK"]
        assert restored_grp1.step_widgets[1].combo_mem.get_checked_items() == ["PanCK", "CD45"]
    finally:
        pb1.close()
        pb2.close()
        qapp.processEvents()

    # B. ViewerAppState session dict backward compatibility + roundtrip
    legacy_payload = {
        "version": 2,
        "markers": ["DAPI", "CD3"],
        "channel_colors": {"DAPI": "#0000ff"},
    }
    legacy_state = ViewerAppState.from_session_dict(legacy_payload)
    assert legacy_state.channel_groups == {}
    assert legacy_state.pipeline_configs == []

    state = ViewerAppState()
    state.markers = markers
    state.channel_groups = {"Panel A": ["DAPI", "PanCK"], "Panel B": ["DAPI", "Ki67"]}
    state.pipeline_configs = exported
    sess_path = tmp_path / "direct_session.json"
    state.save_session(sess_path, disagreement_threshold=0.72)
    restored_state, raw_data = ViewerAppState.load_session(sess_path)
    assert restored_state.channel_groups == state.channel_groups
    assert restored_state.pipeline_configs == exported
    assert raw_data["disagreement_threshold"] == pytest.approx(0.72)

    # C. ViewerController._save_session / _load_session end-to-end
    img_dir = tmp_path / "session_imgs"
    img_dir.mkdir()
    img_p = img_dir / "Core1_image.tiff"
    tifffile.imwrite(str(img_p), np.zeros((4, 32, 32), dtype=np.uint16))

    ctrl1 = ViewerController()
    ctrl2 = ViewerController()
    ctrl_session_path = tmp_path / "ctrl_session.json"
    try:
        monkeypatch.setattr(QMessageBox, "information", lambda *a, **kw: QMessageBox.Ok)
        monkeypatch.setattr(
            QFileDialog, "getSaveFileName", lambda *a, **kw: (str(ctrl_session_path), "")
        )

        ctrl1.state.image_dir = img_dir
        ctrl1.state.file_map = {"Core1": img_p}
        ctrl1.state.markers = markers
        ctrl1.segmentation_panel.update_channel_dropdowns(markers)
        ctrl1.segmentation_panel.pipeline_builder.import_pipelines_config(exported)
        ctrl1.legend_widget.set_channel_groups(
            {"Epithelial": ["DAPI", "PanCK"], "Prolif": ["DAPI", "Ki67"]},
            emit=False,
        )
        # Include a real Napari Colormap in persistent_settings to verify JSON sanitization
        ctrl1.state.persistent_settings["DAPI"] = {
            "visible": True,
            "colormap": Colormap(np.array([[0, 0, 0, 0], [0, 0, 1, 1]]), name="custom_dapi"),
        }
        ctrl1.disagreement_panel.slider_threshold.setValue(78)

        ctrl1._save_session()
        assert ctrl_session_path.is_file()

        ctrl2._load_session(ctrl_session_path)
        _pump_until(
            qapp,
            lambda: ctrl2.state.raw_image is not None and len(ctrl2._active_workers) == 0,
        )
        assert ctrl2.state.channel_groups == {
            "Epithelial": ["DAPI", "PanCK"],
            "Prolif": ["DAPI", "Ki67"],
        }
        assert ctrl2.legend_widget.get_channel_groups() == ctrl2.state.channel_groups
        assert ctrl2.state.pipeline_configs == exported
        assert ctrl2.segmentation_panel.pipeline_builder.export_pipelines_config() == exported
        assert ctrl2.disagreement_panel.get_threshold() == pytest.approx(0.78)
    finally:
        _close_controller(ctrl2, qapp)
        _close_controller(ctrl1, qapp)


# ---------------------------------------------------------------------------
# 4. Background Disk-Streaming Batch Segmentation, Lazy QC, Features, Load Masks
# ---------------------------------------------------------------------------


def test_round7_disk_streaming_batch_qc_extraction_and_load_saved_masks(
    qapp, tmp_path, monkeypatch
):
    """Verify low-RAM batch segmentation, lazy QC, feature extraction, and mask reload."""
    img_dir = tmp_path / "batch_cohort"
    img_dir.mkdir()
    for name, c_pos in (("S1", (20, 20)), ("S2", (20, 20)), ("S3", (20, 20))):
        arr = _make_synthetic_tissue((80, 80), centers=[c_pos, (50, 50)])
        tifffile.imwrite(str(img_dir / f"{name}_image.tiff"), arr)

    ctrl = ViewerController()
    try:
        ctrl.state.image_dir = img_dir
        ctrl.state.markers = ["DAPI", "PanCK"]
        ctrl.state.file_map = {
            "S1": img_dir / "S1_image.tiff",
            "S2": img_dir / "S2_image.tiff",
            "S3": img_dir / "S3_image.tiff",
        }
        ctrl.segmentation_panel.update_channel_dropdowns(ctrl.state.markers)
        ctrl.pipeline_service.backends["Cellpose"] = _SyntheticDualBackend("Cellpose", shift_x=0)
        ctrl.pipeline_service.backends["StarDist"] = _SyntheticDualBackend("StarDist", shift_x=5)

        pb = ctrl.segmentation_panel.pipeline_builder
        fp = ctrl.feature_panel

        # Verify chk_save_masks_to_disk auto-check & explicit-uncheck override rules
        assert pb.chk_save_masks_to_disk.isChecked() is False
        pb.sample_scope_bar.set_checked_samples(["S1", "S2", "S3"])
        pb.sample_scope_bar.set_scope_mode(SCOPE_SELECTED)
        assert pb.chk_save_masks_to_disk.isChecked() is True
        pb.sample_scope_bar.set_scope_mode(SCOPE_ACTIVE)
        assert pb.chk_save_masks_to_disk.isChecked() is False
        pb.sample_scope_bar.set_scope_mode(SCOPE_ALL)
        assert pb.chk_save_masks_to_disk.isChecked() is True

        # User explicit override sticks across scope changes
        pb.chk_save_masks_to_disk.setChecked(False)
        pb.sample_scope_bar.set_scope_mode(SCOPE_SELECTED)
        assert pb.chk_save_masks_to_disk.isChecked() is False
        pb.chk_save_masks_to_disk.setChecked(True)
        pb.sample_scope_bar.set_scope_mode(SCOPE_ALL)
        assert pb.should_save_masks_to_disk() is True

        # Load S1 onto canvas so S2 and S3 are non-displayed & non-representative
        ctrl.image_svc.on_sample_selected("S1")
        _pump_until(
            qapp,
            lambda: ctrl.state.raw_image is not None and len(ctrl._active_workers) == 0,
        )
        ctrl._sync_sample_scope_bars()
        pb.sample_scope_bar.set_scope_mode(SCOPE_ALL)

        groups = {
            "PipeA": [
                SegmentationStep(
                    "Cellpose",
                    {"nuclear_channel": 0, "membrane_channels": [1]},
                    rule="Nuclear (Base)",
                )
            ],
            "PipeB": [
                SegmentationStep(
                    "StarDist",
                    {"nuclear_channel": 0, "membrane_channels": [1]},
                    rule="Nuclear (Base)",
                )
            ],
        }
        ctrl._run_segmentation_pipeline(groups)
        _pump_until(
            qapp,
            lambda: (
                len(ctrl.pipeline_service._active_workers) == 0
                and len(ctrl._active_workers) == 0
                and all(s in ctrl.state.batch_results for s in ("S1", "S2", "S3"))
            ),
            timeout_s=30.0,
        )

        mask_root = get_default_mask_root(img_dir)
        assert (mask_root / "batch_segmentation_summary.csv").is_file()
        for sn in ("S1", "S2", "S3"):
            assert (mask_root / sn / "manifest.json").is_file()
            assert sn in ctrl.state.saved_mask_index
            assert set(ctrl.state.saved_mask_index[sn].keys()) == {"PipeA", "PipeB"}

        # Low-RAM contract: non-displayed non-representative S2 & S3 are NOT in masks_map
        assert "S1" in ctrl.state.masks_map
        assert "S2" not in ctrl.state.masks_map
        assert "S3" not in ctrl.state.masks_map
        for sn in ("S2", "S3"):
            for grp in ("PipeA", "PipeB"):
                meta = ctrl.state.batch_results[sn][grp]
                assert meta["nuclear"] is None
                assert meta["cytoplasm"] is None
                assert meta["saved_path"] is not None
                assert meta["nuclear_cells"] == 2

        # Lazy-load S2 on demand in _on_qc_sample_changed for Disagreement QC
        ctrl._on_qc_sample_changed("S2")
        assert ctrl.state.current_sample_name == "S2"
        assert set(ctrl.state.segmentation_results.keys()) == {"PipeA", "PipeB"}
        assert ctrl.state.segmentation_results["PipeA"]["nuclear"] is not None
        assert ctrl.state.segmentation_results["PipeB"]["nuclear"] is not None

        ctrl._compute_disagreement()
        _pump_until(
            qapp,
            lambda: (
                ctrl.state.disagreement_report is not None and len(ctrl._active_workers) == 0
            ),
        )
        assert ctrl.state.disagreement_report.flagged_regions >= 1

        # Feature extraction across All Samples reads S3 directly from disk
        ctrl.state.features_df = None
        fp.sample_scope_bar.set_scope_mode(SCOPE_ALL)
        ctrl._run_feature_extraction(["area"], ["mean"])
        _pump_until(
            qapp,
            lambda: ctrl.state.features_df is not None and len(ctrl._active_workers) == 0,
        )
        assert set(ctrl.state.features_df["Image"].unique()) == {"S1", "S2", "S3"}
        assert len(ctrl.state.features_df) == 6
    finally:
        _close_controller(ctrl, qapp)

    # Fresh controller: Load Saved Masks... discovers disk masks and extracts features
    ctrl2 = ViewerController()
    try:
        ctrl2.state.image_dir = img_dir
        ctrl2.state.markers = ["DAPI", "PanCK"]
        ctrl2.state.file_map = {
            "S1": img_dir / "S1_image.tiff",
            "S2": img_dir / "S2_image.tiff",
            "S3": img_dir / "S3_image.tiff",
        }
        ctrl2._sync_sample_scope_bars()

        monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **kw: str(img_dir))
        ctrl2.segmentation_panel.pipeline_builder.btn_load_saved_masks.click()
        qapp.processEvents()

        assert set(ctrl2.state.saved_mask_index.keys()) == {"S1", "S2", "S3"}
        qc_items = [
            ctrl2.disagreement_panel.combo_qc_sample.itemText(i)
            for i in range(ctrl2.disagreement_panel.combo_qc_sample.count())
        ]
        assert set(qc_items) == {"S1", "S2", "S3"}
        src_items = [
            ctrl2.feature_panel.combo_active_mask.itemText(i)
            for i in range(ctrl2.feature_panel.combo_active_mask.count())
        ]
        assert "PipeA" in src_items and "PipeB" in src_items

        ctrl2.feature_panel.combo_active_mask.setCurrentText("PipeA")
        ctrl2.feature_panel.sample_scope_bar.set_scope_mode(SCOPE_ALL)
        ctrl2._run_feature_extraction(["area"], ["mean"])
        _pump_until(
            qapp,
            lambda: ctrl2.state.features_df is not None and len(ctrl2._active_workers) == 0,
        )
        assert set(ctrl2.state.features_df["Image"].unique()) == {"S1", "S2", "S3"}
    finally:
        _close_controller(ctrl2, qapp)


# ---------------------------------------------------------------------------
# 5. Non-Exclusive User-Defined Channel Groups (45 Markers)
# ---------------------------------------------------------------------------


def test_round7_legend_non_exclusive_channel_groups_45_markers(qapp):
    """Verify overlapping channel groups, mirror sync, context menu, tri-state, solo, search."""
    import napari

    viewer = napari.Viewer(show=False)
    legend = ViewerLegendWidget(viewer)
    try:
        extra_markers = [f"Marker_{i:02d}" for i in range(6, 46)]
        markers = ["DAPI", "PanCK", "Ki67", "CD3", "CD8"] + extra_markers
        assert len(markers) == 45

        dummy = np.zeros((16, 16), dtype=np.uint8)
        for m in markers:
            vis = m in {"DAPI", "PanCK"}
            lyr = viewer.add_image(
                dummy,
                name=m,
                colormap="gray",
                visible=vis,
                metadata={"marker": m, "layer_type": "channel"},
            )
            legend.add_channel_row(lyr, m, "#FFFFFF")

        assert len(legend.channel_rows) == 45

        groups_emitted: List[dict] = []
        legend.channelGroupsChanged.connect(lambda g: groups_emitted.append(g))

        legend.create_channel_group("Nuclear & Tumor", ["DAPI", "PanCK", "Ki67", "Marker_06"])
        legend.create_channel_group("Immune & Prolif", ["DAPI", "CD3", "CD8", "Ki67", "Marker_07"])
        legend.create_channel_group("Epithelial Check", ["PanCK", "Ki67", "Marker_08"])

        # Canonical channel_rows stays at 45 while shared markers mirror in multiple groups
        assert len(legend.channel_rows) == 45
        assert len(legend._channel_row_mirrors["DAPI"]) == 2
        assert len(legend._channel_row_mirrors["PanCK"]) == 2
        assert len(legend._channel_row_mirrors["Ki67"]) == 3
        assert len(groups_emitted) == 3

        # Synchronized checkboxes across mirrored copies of DAPI
        dapi_mirrors = legend._channel_row_mirrors["DAPI"]
        assert all(r.checkbox.isChecked() is True for r in dapi_mirrors)
        dapi_mirrors[0].checkbox.setChecked(False)
        assert viewer.layers["DAPI"].visible is False
        assert dapi_mirrors[1].checkbox.isChecked() is False

        # Synchronized color swatches across mirrored copies of Ki67
        ki67_mirrors = legend._channel_row_mirrors["Ki67"]
        color_events: List[tuple[str, str]] = []
        legend.channelColorChanged.connect(lambda n, hx: color_events.append((n, hx)))
        ki67_mirrors[0].update_swatch_display("#00FFAA")
        ki67_mirrors[0].colorChanged.emit("Ki67", "#00FFAA")
        assert all(r.hex_color.lower() == "#00ffaa" for r in ki67_mirrors)
        assert color_events[-1][0] == "Ki67"
        assert color_events[-1][1].lower() == "#00ffaa"
        mapped_rgba = viewer.layers["Ki67"].colormap.colors[-1][:3]
        assert mcolors.to_hex(mapped_rgba).lower() == "#00ffaa"

        # Right-click context menu on Ki67 inside "Nuclear & Tumor"
        menu = legend._build_channel_context_menu("Ki67", current_group="Nuclear & Tumor")
        top_texts = [act.text() for act in menu.actions() if not act.isSeparator()]
        assert "+ Add to New Group..." in top_texts
        assert "Assign to Groups" in top_texts
        assert 'Remove from "Nuclear & Tumor"' in top_texts
        assert "Remove from All Groups" in top_texts
        assert "Solo Channel" not in top_texts
        assert "Change Channel Color..." not in top_texts

        assign_action = next(a for a in menu.actions() if a.text() == "Assign to Groups")
        sub_menu = assign_action.menu()
        sub_actions = {a.text(): a for a in sub_menu.actions()}
        assert sub_actions["Nuclear & Tumor"].isChecked() is True
        assert sub_actions["Immune & Prolif"].isChecked() is True
        assert sub_actions["Epithelial Check"].isChecked() is True

        # Remove Ki67 from "Nuclear & Tumor" via menu action
        rem_act = next(a for a in menu.actions() if a.text() == 'Remove from "Nuclear & Tumor"')
        rem_act.trigger()
        assert "Ki67" not in legend.channel_groups["Nuclear & Tumor"]
        assert "Ki67" in legend.channel_groups["Immune & Prolif"]
        assert len(legend._channel_row_mirrors["Ki67"]) == 2

        # Solo Channel API preserved (menu action removed in Round 8)
        legend.solo_single_channel("Ki67")
        assert viewer.layers["Ki67"].visible is True
        assert sum(1 for m in markers if viewer.layers[m].visible) == 1

        # Tri-state group header checkbox (PartiallyChecked -> Checked -> Unchecked)
        sec_immune = legend._channel_group_widgets["Immune & Prolif"]
        # Ki67 is visible, DAPI/CD3/CD8/Marker_07 are hidden -> PartiallyChecked
        assert sec_immune.checkbox.checkState() == Qt.PartiallyChecked
        assert "(1/5)" in sec_immune.lbl_title.text()

        sec_immune.checkbox.setCheckState(Qt.Checked)
        for m in legend.channel_groups["Immune & Prolif"]:
            assert viewer.layers[m].visible is True
        assert sec_immune.checkbox.checkState() == Qt.Checked
        assert "(5/5)" in sec_immune.lbl_title.text()

        sec_immune.checkbox.setCheckState(Qt.Unchecked)
        for m in legend.channel_groups["Immune & Prolif"]:
            assert viewer.layers[m].visible is False
        assert sec_immune.checkbox.checkState() == Qt.Unchecked
        assert "(0/5)" in sec_immune.lbl_title.text()

        # Group header Solo button removed in Round 8; solo_channel_group API preserved
        sec_epi = legend._channel_group_widgets["Epithelial Check"]
        assert sec_epi.btn_solo is None
        legend.solo_channel_group("Epithelial Check")
        epi_set = set(legend.channel_groups["Epithelial Check"])
        for m in markers:
            assert viewer.layers[m].visible is (m in epi_set)

        # Ungrouped remainder section uses "Channels" label
        assert legend._ungrouped_section is not None
        assert legend._ungrouped_section.lbl_title.text().startswith("Channels (")

        # Search & Active filter
        legend.txt_channel_search.setText("Marker_08")
        assert not sec_epi.isHidden()
        assert legend._channel_group_widgets["Immune & Prolif"].isHidden()
        legend.txt_channel_search.clear()

        legend.btn_filter_active_channels.setChecked(True)
        for row in sec_epi.rows:
            assert not row.isHidden()
        for row in legend._channel_group_widgets["Immune & Prolif"].rows:
            if row.name in epi_set:
                assert not row.isHidden()
            else:
                assert row.isHidden()
        legend.btn_filter_active_channels.setChecked(False)

        # Preservation across clear()
        expected_groups = legend.get_channel_groups()
        legend.clear()
        assert legend.channel_rows == []
        assert legend.get_channel_groups() == expected_groups

        for m in markers:
            legend.add_channel_row(viewer.layers[m], m, "#FFFFFF")
        assert len(legend.channel_rows) == 45
        assert len(legend._channel_row_mirrors["Ki67"]) == 2
    finally:
        viewer.close()
        qapp.processEvents()


# ---------------------------------------------------------------------------
# 6. 2-Tier Global + Collapsible Per-Sample Segmentation Masks (25 TMA Samples)
# ---------------------------------------------------------------------------


def test_round7_legend_two_tier_25_tma_samples_and_zoom(qapp):
    """Verify 25 TMA sample accordions, consolidated Tier 1, opacity/contour, override, and zoom."""
    ctrl = ViewerController()
    try:
        samples = [f"TMA_r{r}c{c}" for r in range(1, 6) for c in range(1, 6)]
        assert len(samples) == 25

        mask_arr = np.zeros((16, 16), dtype=np.uint32)
        mask_arr[4:12, 4:12] = 1
        bounds_poly = np.array([[0.0, 0.0], [0.0, 16.0], [16.0, 16.0], [16.0, 0.0]])
        bound_poly = np.array([[2.0, 2.0], [2.0, 14.0], [14.0, 14.0], [14.0, 2.0]])

        nuc_layers = {}
        cyto_layers = {}
        for idx, sn in enumerate(samples):
            row_i, col_i = divmod(idx, 5)
            ty, tx = float(row_i * 40), float(col_i * 40)

            nuc_lyr = ctrl.viewer.add_labels(
                mask_arr,
                name="Nuclear Mask",
                opacity=0.8,
                visible=True,
                translate=(ty, tx),
                metadata={
                    "sample_name": sn,
                    "base_name": "Nuclear Mask",
                    "layer_type": "segmentation",
                },
            )
            nuc_lyr.contour = 0
            ctrl.multi_sample_svc._register_layer(nuc_lyr, "Nuclear Mask")
            ctrl.legend_widget.add_segmentation_row(nuc_lyr, "Nuclear Mask", "#4CC9F0")
            nuc_layers[sn] = nuc_lyr

            cyto_lyr = ctrl.viewer.add_labels(
                mask_arr,
                name="Cyto Mask",
                opacity=0.5,
                visible=True,
                translate=(ty, tx),
                metadata={
                    "sample_name": sn,
                    "base_name": "Cyto Mask",
                    "layer_type": "segmentation",
                },
            )
            cyto_lyr.contour = 0
            ctrl.multi_sample_svc._register_layer(cyto_lyr, "Cyto Mask")
            ctrl.legend_widget.add_segmentation_row(cyto_lyr, "Cyto Mask", "#F72585")
            cyto_layers[sn] = cyto_lyr

            b_lyr = ctrl.viewer.add_shapes(
                [bounds_poly],
                shape_type="polygon",
                name=f"Bounds - {sn}",
                edge_color="yellow",
                face_color="transparent",
                translate=(ty, tx),
                metadata={"sample_name": sn, "layer_type": "bounds", "base_name": "Sample Bounds"},
            )
            ctrl.multi_sample_svc._register_layer(b_lyr, "Sample Bounds")
            ctrl.legend_widget.add_ref_row(b_lyr, f"Bounds - {sn}", "yellow", layer_type="shapes")

            t_lyr = ctrl.viewer.add_shapes(
                [bound_poly],
                shape_type="polygon",
                name=f"Boundary - {sn}",
                edge_color="white",
                face_color="white",
                opacity=0.5,
                translate=(ty, tx),
                metadata={
                    "sample_name": sn,
                    "layer_type": "tissue_boundary",
                    "base_name": "Tissue Boundaries",
                },
            )
            ctrl.multi_sample_svc._register_layer(t_lyr, "Tissue Boundaries")
            ctrl.legend_widget.add_ref_row(
                t_lyr, f"Boundary - {sn}", "#FFFFFF", layer_type="shapes"
            )
            ctrl.state.sample_layers_map[sn] = [nuc_lyr, cyto_lyr, b_lyr, t_lyr]

        lw = ctrl.legend_widget
        # All 25 sample accordions start collapsed by default
        assert len(lw.sample_group_widgets) == 25
        assert lw.lbl_samples_header.text() == "Samples (25)"
        for sg in lw.sample_group_widgets.values():
            assert sg.expanded is False
            assert sg.body_widget.isHidden()

        # Bounds - <sample> and Boundary - <sample> consolidate into Tier 1 rows
        tier1_names = [r.name for r in lw.seg_rows]
        assert tier1_names == ["Nuclear Mask", "Cyto Mask", "Sample Bounds", "Tissue Boundaries"]

        # CanvasLegendOverlay skips Boundary - and Bounds - utility layers
        ctrl.control_widget.canvas_legend.show()
        ctrl.control_widget.canvas_legend.refresh()
        overlay_labels = [
            lbl.text() for lbl in ctrl.control_widget.canvas_legend.findChildren(QLabel)
        ]
        assert not any("Boundary -" in t for t in overlay_labels)
        assert not any("Bounds -" in t for t in overlay_labels)

        # Tier 1 Filled vs Outline + Nuc / Cyto opacity quick-bar
        assert lw.spin_nuc_opacity.value() == pytest.approx(0.8)
        assert lw.spin_cyto_opacity.value() == pytest.approx(0.5)
        lw.btn_mask_outline.click()
        assert all(lyr.contour == 2 for lyr in nuc_layers.values())
        assert all(lyr.contour == 2 for lyr in cyto_layers.values())
        lw.btn_mask_filled.click()
        assert all(lyr.contour == 0 for lyr in nuc_layers.values())
        assert all(lyr.contour == 0 for lyr in cyto_layers.values())

        lw.spin_nuc_opacity.setValue(0.35)
        assert all(lyr.opacity == pytest.approx(0.35) for lyr in nuc_layers.values())
        assert all(lyr.opacity == pytest.approx(0.50) for lyr in cyto_layers.values())
        lw.spin_cyto_opacity.setValue(0.20)
        assert all(lyr.opacity == pytest.approx(0.20) for lyr in cyto_layers.values())
        assert all(lyr.opacity == pytest.approx(0.35) for lyr in nuc_layers.values())

        # Independent per-sample visibility override without hiding the other 24
        target_sample = "TMA_r3c4"
        sg_target = lw.sample_group_widgets[target_sample]
        sg_target.child_rows["Nuclear Mask"].checkbox.setChecked(False)
        assert nuc_layers[target_sample].visible is False
        for sn in samples:
            if sn != target_sample:
                assert nuc_layers[sn].visible is True
        tier1_nuc_row = next(r for r in lw.seg_rows if r.name == "Nuclear Mask")
        assert tier1_nuc_row.checkbox.checkState() == Qt.PartiallyChecked

        # Tier 1 global toggle updates all 25 samples
        tier1_nuc_row.checkbox.setCheckState(Qt.Unchecked)
        assert all(lyr.visible is False for lyr in nuc_layers.values())
        tier1_nuc_row.checkbox.setCheckState(Qt.Checked)
        assert all(lyr.visible is True for lyr in nuc_layers.values())
        assert all(
            sg.child_rows["Nuclear Mask"].checkbox.isChecked() is True
            for sg in lw.sample_group_widgets.values()
        )

        # Sample search, Show All / Hide All, and _collapse_all_samples()
        sg_target.set_expanded(True)
        assert sg_target.expanded is True
        lw.txt_sample_search.setText("TMA_r3c4")
        assert not sg_target.isHidden()
        assert lw.sample_group_widgets["TMA_r1c1"].isHidden()
        lw.txt_sample_search.clear()
        assert not hasattr(lw, "btn_collapse_all_samples")
        assert lw.btn_show_all_samples.text() == "Show All"
        assert lw.btn_hide_all_samples.text() == "Hide All"
        lw.btn_hide_all_samples.click()
        assert all(not lyr.visible for lyr in nuc_layers.values())
        assert all(not lyr.visible for lyr in cyto_layers.values())
        lw.btn_show_all_samples.click()
        assert all(lyr.visible for lyr in nuc_layers.values())
        assert all(lyr.visible for lyr in cyto_layers.values())
        lw._collapse_all_samples()
        assert all(not sg.expanded for sg in lw.sample_group_widgets.values())

        # Zoom button -> sampleZoomRequested -> MultiSampleService.zoom_to_sample
        sg_target.btn_zoom.click()
        qapp.processEvents()
        # TMA_r3c4 is index 13 -> row=2, col=3 -> translate=(80, 120), center=(88, 128)
        cam_center = tuple(float(v) for v in ctrl.viewer.camera.center[-2:])
        assert cam_center[0] == pytest.approx(88.0, abs=1.0)
        assert cam_center[1] == pytest.approx(128.0, abs=1.0)
    finally:
        _close_controller(ctrl, qapp)


# ---------------------------------------------------------------------------
# 7. Regression Guards: QSS Warnings, QGroupBox Titles, Emojis, Headless AST
# ---------------------------------------------------------------------------


def test_round7_regression_guards_qss_qgroupbox_emojis_and_headless_ast(qapp):
    """Verify zero Qt QSS parse warnings, zero QGroupBox titles, zero emojis, headless AST."""
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    emoji_re = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")

    emoji_hits: List[str] = []
    for rel in ROUND7_SRC_FILES:
        text = (repo_root / rel).read_text(encoding="utf-8")
        if emoji_re.search(text):
            emoji_hits.append(rel)
    assert emoji_hits == []

    # Headless AST check on mask_store.py and feature_extraction.py
    for rel in ("src/iris_viewer/io/mask_store.py", "src/iris_viewer/engine/feature_extraction.py"):
        fpath = repo_root / rel
        tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=str(fpath))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not any(
                        tok in alias.name.lower() for tok in ("qtpy", "pyqt", "pyside", "napari")
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not any(
                    tok in node.module.lower() for tok in ("qtpy", "pyqt", "pyside", "napari")
                )

    qss_warnings: List[str] = []

    def _msg_handler(mode, _ctx, message):
        if mode in (QtMsgType.QtWarningMsg, QtMsgType.QtCriticalMsg):
            lower = str(message).lower()
            if "could not parse stylesheet" in lower or "stylesheet" in lower:
                qss_warnings.append(str(message))

    import napari

    prev_handler = qInstallMessageHandler(_msg_handler)
    viewer = napari.Viewer(show=False)
    widgets_to_close = []
    try:
        legend = ViewerLegendWidget(viewer)
        pb = PipelineBuilderWidget()
        sp = SegmentationPanelWidget()
        widgets_to_close.extend([legend, pb, sp])

        legend.create_channel_group("Tumor", ["DAPI"])
        pb.update_channel_dropdowns(["DAPI", "PanCK"])
        sp.update_channel_dropdowns(["DAPI", "PanCK"])
        for w in widgets_to_close:
            w.show()
            for box in w.findChildren(QGroupBox):
                assert box.title() == "", f"{type(w).__name__} has QGroupBox title {box.title()!r}"
        qapp.processEvents()
    finally:
        for w in reversed(widgets_to_close):
            w.close()
        viewer.close()
        qapp.processEvents()
        qInstallMessageHandler(prev_handler)

    assert qss_warnings == []
