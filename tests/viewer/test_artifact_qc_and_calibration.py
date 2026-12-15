"""Consolidated tests for Artifact QC filter bank, RF classifier, custom compartments, mask_store, disk streaming, MultiSelectButton, px<->um calibration, and #888888 exclusion legend."""
from __future__ import annotations

import ast
import csv
import importlib.util
import json
import pathlib
import re
import sys
import time
import types
from typing import Any, Dict, List, Optional, Tuple

import dask
import dask.array as da
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
import pytest
import tifffile
from dask.callbacks import Callback
from matplotlib.ticker import FuncFormatter
from qtpy.QtCore import QPoint, QtMsgType, qInstallMessageHandler
from qtpy.QtGui import QColor
from qtpy.QtWidgets import (
    QApplication,
    QColorDialog,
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
from iris_common.widgets.sample_scope import SCOPE_ACTIVE, SCOPE_ALL, SCOPE_SELECTED
from iris_viewer.app.controller import ViewerController
from iris_viewer.core.layers import get_layer_base_name, get_layer_sample_name
from iris_viewer.core.state import ViewerAppState
from iris_viewer.engine.artifact_qc import (
    CUSTOM_COMPARTMENT_PALETTE,
    QC_CLASS_ARTIFACT,
    QC_CLASS_COLORS,
    QC_CLASS_IDS,
    QC_CLASS_NECROSIS,
    QC_CLASS_VALID,
    QC_CLASSES,
    QC_EXCLUDED_CLASSES,
    QC_ID_TO_CLASS,
    SUPPORTED_CLASSIFIERS,
    ArtifactAnnotation,
    RegionClassSpec,
    coerce_region_classes,
    default_region_classes,
    extract_multiscale_qc_features,
    filter_masks_by_exclusion,
    load_artifact_classifier,
    normalize_qc_class_name,
    predict_artifact_regions,
    rasterize_manual_exclusion_annotations,
    save_artifact_classifier,
    train_artifact_classifier,
)
from iris_viewer.engine.disagreement import compute_model_disagreement
from iris_viewer.engine.feature_extraction import extract_cell_features
from iris_viewer.engine.geometry import (
    compute_tissue_boundary_mask,
    compute_viable_tissue_area,
    recompute_area_from_vertices,
)
from iris_viewer.engine.pipeline import (
    SegmentationSequence,
    SegmentationStep,
    crop_roi_and_segment_sync,
    iter_execute_sequence,
)
from iris_viewer.engine.segmentation.base import SegmentationBackend
from iris_viewer.io.loaders import discover_image_files
from iris_viewer.io.mask_store import (
    ANNOTATED_REGIONS_MASK_FILENAME,
    DEFAULT_MASK_SUBDIR,
    EXCLUSION_MASK_FILENAME,
    REGION_ANNOTATIONS_FILENAME,
    discover_saved_masks_in_directory,
    get_default_mask_root,
    load_annotated_regions_mask_for_sample,
    load_exclusion_mask_for_sample,
    load_region_annotations_for_sample,
    load_saved_sample_masks,
    sanitize_pipeline_filename,
    save_annotated_regions_mask_for_sample,
    save_exclusion_mask_for_sample,
    save_pipeline_mask_for_sample,
    write_batch_segmentation_summary,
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


def test_round7_mask_store_headless_and_roundtrip(tmp_path, monkeypatch):
    """Verify mask_store.py is Qt/Napari-free and supports save/discover/load/summary."""
    repo_root = pathlib.Path(__file__).resolve().parents[2]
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
    manifest_01 = json.loads((mask_root / "Sample_01" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest_01["sample_name"] == "Sample_01"
    assert manifest_01["pipelines"]["Cellpose (Cyto 2)"]["has_nuclear"] is True
    assert manifest_01["pipelines"]["Cellpose (Cyto 2)"]["has_cytoplasm"] is True
    assert manifest_01["pipelines"]["Cellpose (Cyto 2)"]["nuclear_cells"] == 2
    assert manifest_01["pipelines"]["Cellpose (Cyto 2)"]["cytoplasm_cells"] == 3
    assert manifest_01["pipelines"]["StarDist Nuc"]["has_cytoplasm"] is False

    manifest_02 = json.loads((mask_root / "Sample_02" / "manifest.json").read_text(encoding="utf-8"))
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


# 2. Lazy Dask Feature Extraction & MultiSampleService.add_samples_to_canvas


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


@pytest.mark.slow_regression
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


def _make_r9_artifact_qc_sample(
    shape_hw: Tuple[int, int] = (192, 192),
    *,
    seed: int = 7,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Build a synthetic 3-channel tissue image with intact cells + bubble/fold/necrosis."""
    rng = np.random.default_rng(seed)
    h, w = shape_hw
    img = rng.normal(loc=25.0, scale=4.0, size=(3, h, w)).clip(0, 65000).astype(np.float32)

    yy, xx = np.ogrid[:h, :w]

    # Quadrant 1 (top-left, y=10..84, x=10..84): intact cells (nuclear in ch0 + membrane in ch1)
    intact_mask = np.zeros((h, w), dtype=bool)
    intact_mask[8:88, 8:88] = True
    for cy in range(18, 82, 16):
        for cx in range(18, 82, 16):
            dist2 = (yy - cy) ** 2 + (xx - cx) ** 2
            nuc = dist2 <= 9.0
            mem = (dist2 > 9.0) & (dist2 <= 25.0)
            img[0, nuc] = 950.0 + rng.normal(0, 15, int(np.count_nonzero(nuc)))
            img[1, mem] = 650.0 + rng.normal(0, 15, int(np.count_nonzero(mem)))

    # Quadrant 2 (top-right, y=18..74, x=116..172): bright multi-channel autofluorescent fold
    fold_mask = np.zeros((h, w), dtype=bool)
    fold_mask[20:72, 118:170] = True
    for ch in range(3):
        img[ch, fold_mask] = 2200.0 + rng.normal(0, 40, int(np.count_nonzero(fold_mask)))

    # Quadrant 3 (bottom-left, center=(140, 46)): bubble with hollow dark interior + bright rim
    r_bubble = np.sqrt((yy - 140.0) ** 2 + (xx - 46.0) ** 2)
    bubble_interior = r_bubble < 14.0
    bubble_rim = (r_bubble >= 14.0) & (r_bubble <= 24.0)
    bubble_full = r_bubble <= 24.0
    for ch in range(3):
        img[ch, bubble_interior] = 2.0
        img[ch, bubble_rim] = 1750.0 + rng.normal(0, 30, int(np.count_nonzero(bubble_rim)))

    # Quadrant 4 (bottom-right, y=114..176, x=114..176): diffuse amorphous necrosis
    necrosis_mask = np.zeros((h, w), dtype=bool)
    necrosis_mask[116:174, 116:174] = True
    n_nec = int(np.count_nonzero(necrosis_mask))
    img[0, necrosis_mask] = 520.0 + rng.normal(0, 140, n_nec)
    img[1, necrosis_mask] = 620.0 + rng.normal(0, 160, n_nec)
    img[2, necrosis_mask] = 740.0 + rng.normal(0, 180, n_nec)

    img = np.clip(img, 0.0, 65000.0).astype(np.float32)
    regions = {
        "intact": intact_mask,
        "fold": fold_mask,
        "bubble_interior": bubble_interior,
        "bubble_rim": bubble_rim,
        "bubble_full": bubble_full,
        "necrosis": necrosis_mask,
    }
    return img, regions


class _RegionAwareDummyBackend(SegmentationBackend):
    """Fast deterministic backend segmenting bright ch0 nuclei (> 300) via connected labels."""

    def __init__(self, name: str = "DummyCell", shift_x: int = 0) -> None:
        self.name = name
        self.supports_cytoplasm = True
        self._shift_x = shift_x

    def is_available(self) -> bool:
        return True

    def get_default_params(self) -> dict:
        return {"nuclear_channel": 0, "membrane_channels": [1]}

    def segment(
        self,
        image: np.ndarray,
        nuclear_channel: int = 0,
        membrane_channel: Optional[int] = None,
        diameter: Optional[float] = None,
        device: str = "cpu",
        expand_radius: int = 0,
        **kwargs: Any,
    ) -> dict:
        from scipy.ndimage import binary_dilation
        from scipy.ndimage import label as cc_label

        arr = np.asarray(image)
        plane = arr if arr.ndim == 2 else arr[int(nuclear_channel)]
        fg = plane > 300.0
        nuc, _ = cc_label(fg)
        nuc = nuc.astype(np.uint32)
        if self._shift_x != 0 and np.any(nuc > 0):
            shifted = np.zeros_like(nuc)
            if self._shift_x > 0:
                shifted[:, self._shift_x :] = nuc[:, : -self._shift_x]
            nuc = shifted
        cyto = np.zeros_like(nuc)
        for cid in [int(v) for v in np.unique(nuc) if v > 0]:
            dil = binary_dilation(nuc == cid, iterations=2)
            cyto[(dil) & (cyto == 0)] = cid
            cyto[nuc == cid] = cid
        return {"nuclear": nuc, "cytoplasm": cyto}


@pytest.mark.slow_regression
def test_round9_artifact_qc_engine_headless_dask_and_classifiers(tmp_path):
    """Verify headless artifact_qc.py, Dask lazy slicing, RF/ET/HGB, and filtering."""
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    qc_path = repo_root / "src" / "iris_viewer" / "engine" / "artifact_qc.py"
    tree = ast.parse(qc_path.read_text(encoding="utf-8"), filename=str(qc_path))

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
        spec = importlib.util.spec_from_file_location("_headless_artifact_qc", qc_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        assert mod.QC_CLASS_VALID == "Valid Tissue"
        sys.modules.pop(spec.name, None)
    finally:
        for k in ("qtpy", "napari"):
            if k in saved_modules:
                sys.modules[k] = saved_modules[k]
            else:
                sys.modules.pop(k, None)

    train_img, train_regions = _make_r9_artifact_qc_sample(seed=11)
    test_img, test_regions = _make_r9_artifact_qc_sample(seed=29)

    # 1. Lazy Dask feature extraction matches dense NumPy without computing full volume
    feats_np, full_hw, ds_hw, f_names, res_ch = extract_multiscale_qc_features(
        train_img, channel_indices=[0, 1, 2], downsample=4
    )
    assert full_hw == (192, 192)
    assert ds_hw == (48, 48)
    assert res_ch == [0, 1, 2]
    assert feats_np.shape == (48, 48, 17 * 3 + 4)
    assert "pan_coactivation" in f_names
    assert "ch0_st_lam1_s1.0" in f_names and "ch0_st_lam2_s2.5" in f_names

    dask_img = da.from_array(train_img, chunks=(1, 64, 64))
    computed_shapes: List[tuple] = []

    class _TrackCompute(Callback):
        def _posttask(self, key, result, dsk, state, worker_id):
            if isinstance(result, np.ndarray):
                computed_shapes.append(result.shape)

    with _TrackCompute():
        feats_da, _, _, _, _ = extract_multiscale_qc_features(
            dask_img, channel_indices=[0, 1], downsample=4
        )
    feats_np_2ch, _, _, f_names_2ch, _ = extract_multiscale_qc_features(
        train_img, channel_indices=[0, 1], downsample=4
    )
    np.testing.assert_allclose(feats_da, feats_np_2ch, atol=1e-6)
    assert len(f_names_2ch) == 17 * 2 + 4
    assert all(s != train_img.shape for s in computed_shapes)

    # 2D image support
    feats_2d, hw_2d, ds_2d, f_names_2d, ch_2d = extract_multiscale_qc_features(
        train_img[0], downsample=4
    )
    assert hw_2d == (192, 192) and ds_2d == (48, 48) and ch_2d == [0]
    assert len(f_names_2d) == 17 and feats_2d.shape == (48, 48, 17)

    # 2. Validation checks on train_artifact_classifier & legacy alias normalization
    assert QC_CLASSES == ("Valid Tissue", "Artifact/Fold/Bubble", "Necrosis")
    assert normalize_qc_class_name("Artifact / Fold") == QC_CLASS_ARTIFACT
    assert normalize_qc_class_name("Bubble") == QC_CLASS_ARTIFACT

    ann_valid = ArtifactAnnotation(
        "S_train",
        QC_CLASS_VALID,
        np.array([[12, 12], [12, 80], [80, 80], [80, 12]], dtype=float),
    )
    ann_fold = ArtifactAnnotation(
        "S_train",
        "Artifact / Fold",
        np.array([[22, 120], [22, 168], [70, 168], [70, 120]], dtype=float),
    )
    ann_bubble = ArtifactAnnotation(
        "S_train",
        "Bubble",
        np.array([[118, 24], [118, 68], [162, 68], [162, 24]], dtype=float),
    )
    ann_necrosis = ArtifactAnnotation(
        "S_train",
        "Necrosis",
        np.array([[118, 118], [118, 172], [172, 172], [172, 118]], dtype=float),
    )

    with pytest.raises(ValueError, match="At least one sample image"):
        train_artifact_classifier({}, [ann_valid, ann_fold])
    with pytest.raises(ValueError, match="at least 2 distinct region classes"):
        train_artifact_classifier({"S_train": train_img}, [ann_valid])
    with pytest.raises(ValueError, match="at least 2 distinct region classes"):
        train_artifact_classifier({"S_train": train_img}, [ann_fold])
    with pytest.raises(ValueError, match="Unsupported classifier_type"):
        train_artifact_classifier(
            {"S_train": train_img}, [ann_valid, ann_fold], classifier_type="UnknownModel"
        )

    # 3. Fit all 3 classifiers (RF, Extra Trees, HistGradientBoosting)
    all_anns = [ann_valid, ann_fold, ann_bubble, ann_necrosis]
    models: Dict[str, Any] = {}
    for clf_name in SUPPORTED_CLASSIFIERS:
        mdl = train_artifact_classifier(
            {"S_train": train_img},
            all_anns,
            classifier_type=clf_name,
            channel_indices=[0, 1, 2],
            channel_names=["DAPI", "PanCK", "Autofluo"],
            downsample=4,
            random_state=42,
        )
        assert mdl.classifier_type == clf_name
        assert mdl.validation_score is not None and 0.70 <= mdl.validation_score <= 1.0
        if clf_name in ("Random Forest", "Extra Trees"):
            assert mdl.validation_metric == "OOB Accuracy"
        else:
            assert "Accuracy" in mdl.validation_metric
        assert mdl.class_pixel_counts[QC_CLASS_VALID] > 0
        assert mdl.class_pixel_counts[QC_CLASS_ARTIFACT] > 0
        models[clf_name] = mdl

    # 4. Predict on unseen test image: intact cells kept vs fold, bubble (filled), necrosis excluded
    rf_model = models["Random Forest"]
    pred = predict_artifact_regions(
        test_img, rf_model, prob_threshold=0.55, min_area_px=200, fill_holes=True
    )
    assert pred.exclusion_mask.shape == (192, 192)
    assert pred.exclusion_mask.dtype == bool
    assert pred.class_map.shape == (192, 192)
    assert pred.probability_map.shape == (192, 192)

    intact_excl_rate = float(np.mean(pred.exclusion_mask[test_regions["intact"]]))
    fold_excl_rate = float(np.mean(pred.exclusion_mask[test_regions["fold"]]))
    bubble_interior_rate = float(np.mean(pred.exclusion_mask[test_regions["bubble_interior"]]))
    necrosis_excl_rate = float(np.mean(pred.exclusion_mask[test_regions["necrosis"]]))

    assert intact_excl_rate < 0.15
    assert fold_excl_rate > 0.75
    assert bubble_interior_rate > 0.75
    assert necrosis_excl_rate > 0.75

    # Joblib save / load roundtrip produces identical exclusion_mask and class_map
    mdl_path = tmp_path / "models" / "artifact_rf.joblib"
    save_artifact_classifier(rf_model, mdl_path)
    loaded_mdl = load_artifact_classifier(mdl_path)
    pred_loaded = predict_artifact_regions(
        test_img, loaded_mdl, prob_threshold=0.55, min_area_px=200, fill_holes=True
    )
    np.testing.assert_array_equal(pred.exclusion_mask, pred_loaded.exclusion_mask)
    np.testing.assert_array_equal(pred.class_map, pred_loaded.class_map)

    # Hole-filling & min_area_px filtering verification on subset-class model (rim-only Bubble)
    rim_only_anns = [
        ann_valid,
        ArtifactAnnotation(
            "S_train",
            "Bubble",
            np.array([[116, 36], [116, 56], [126, 56], [126, 36]], dtype=float),
        ),
    ]
    bubble_mdl = train_artifact_classifier(
        {"S_train": train_img},
        rim_only_anns,
        classifier_type="Random Forest",
        channel_indices=[0, 1, 2],
        downsample=4,
    )
    pred_filled = predict_artifact_regions(
        test_img, bubble_mdl, prob_threshold=0.55, min_area_px=100, fill_holes=True
    )
    pred_unfilled = predict_artifact_regions(
        test_img, bubble_mdl, prob_threshold=0.55, min_area_px=100, fill_holes=False
    )
    assert np.mean(pred_filled.exclusion_mask[test_regions["bubble_interior"]]) >= np.mean(
        pred_unfilled.exclusion_mask[test_regions["bubble_interior"]]
    )
    pred_huge_min = predict_artifact_regions(
        test_img, rf_model, prob_threshold=0.55, min_area_px=50000, fill_holes=True
    )
    assert not np.any(pred_huge_min.exclusion_mask)

    # 5. rasterize_manual_exclusion_annotations with Valid Tissue clearing
    manual_res = rasterize_manual_exclusion_annotations(
        [
            {
                "sample_name": "S1",
                "class_name": "Artifact / Fold",
                "polygon_yx": [[10, 10], [10, 40], [40, 40], [40, 10]],
            },
            {
                "sample_name": "S1",
                "class_name": QC_CLASS_VALID,
                "polygon_yx": [[15, 15], [15, 30], [30, 30], [30, 15]],
            },
            ArtifactAnnotation(
                "S2",
                "Necrosis",
                np.array([[0, 0], [0, 50], [50, 50], [50, 0]], dtype=float),
            ),
        ],
        (64, 64),
        sample_name="S1",
    )
    assert bool(manual_res.exclusion_mask[12, 12]) is True
    assert int(manual_res.class_map[12, 12]) == QC_CLASS_IDS[QC_CLASS_ARTIFACT]
    assert bool(manual_res.exclusion_mask[22, 22]) is False
    assert int(manual_res.class_map[22, 22]) == 0
    assert int(manual_res.annotated_mask[22, 22]) == QC_CLASS_IDS[QC_CLASS_VALID]
    assert bool(manual_res.exclusion_mask[5, 5]) is False

    # 6. filter_masks_by_exclusion keeps strict N_nuc == N_cyto
    nuc_m = np.zeros((60, 60), dtype=np.uint32)
    cyto_m = np.zeros((60, 60), dtype=np.uint32)
    nuc_m[5:15, 5:15] = 1
    cyto_m[3:17, 3:17] = 1
    nuc_m[25:35, 25:35] = 2
    cyto_m[23:37, 23:37] = 2
    nuc_m[45:55, 45:55] = 3
    cyto_m[43:57, 43:57] = 3
    excl = np.zeros((60, 60), dtype=bool)
    excl[22:38, 22:38] = True
    f_nuc, f_cyto = filter_masks_by_exclusion(nuc_m, cyto_m, excl)
    assert f_nuc is not None and f_cyto is not None
    assert sorted(int(v) for v in np.unique(f_nuc) if v > 0) == [1, 2]
    assert sorted(int(v) for v in np.unique(f_cyto) if v > 0) == [1, 2]
    assert int(np.max(f_nuc[25:35, 25:35])) == 0
    assert int(np.max(f_cyto[23:37, 23:37])) == 0


def test_round9_artifact_qc_persistence_geometry_and_pipeline(tmp_path):
    """Verify mask_store exclusion TIFF persistence, viable area, and pipeline exclusion."""
    image_dir = tmp_path / "cohort_r9"
    image_dir.mkdir()
    mask_root = get_default_mask_root(image_dir)

    excl = np.zeros((100, 100), dtype=bool)
    excl[50:90, 50:90] = True
    cls_map = np.zeros((100, 100), dtype=np.uint8)
    cls_map[50:90, 50:90] = QC_CLASS_IDS[QC_CLASS_ARTIFACT]

    out_p = save_exclusion_mask_for_sample(mask_root, "Sample_01", excl, cls_map)
    assert out_p is not None and out_p.name == EXCLUSION_MASK_FILENAME and out_p.is_file()

    loaded_excl, loaded_cls = load_exclusion_mask_for_sample(image_dir, "Sample_01")
    assert loaded_excl is not None and loaded_cls is not None
    np.testing.assert_array_equal(loaded_excl, excl)
    np.testing.assert_array_equal(loaded_cls, cls_map)

    # Save a real pipeline mask alongside exclusion_mask.tiff and verify discovery ignores exclusion
    dummy_nuc = np.zeros((100, 100), dtype=np.uint32)
    dummy_nuc[10:20, 10:20] = 1
    save_pipeline_mask_for_sample(mask_root, "Sample_01", "PipeA", dummy_nuc, dummy_nuc)
    discovered = discover_saved_masks_in_directory(image_dir, mask_root=mask_root)
    assert "Sample_01" in discovered
    assert set(discovered["Sample_01"].keys()) == {"PipeA"}

    # Sample_02 with ONLY exclusion_mask.tiff must NOT be discovered as a segmentation pipeline
    save_exclusion_mask_for_sample(mask_root, "Sample_02", excl, None)
    discovered_after = discover_saved_masks_in_directory(image_dir, mask_root=mask_root)
    assert "Sample_02" not in discovered_after
    loaded_2 = load_saved_sample_masks(image_dir, "Sample_02", mask_root=mask_root)
    assert loaded_2 == {}

    # Geometry: compute_viable_tissue_area
    verts = np.array([[10.0, 10.0], [10.0, 90.0], [90.0, 90.0], [90.0, 10.0]])
    raw_area, _ = recompute_area_from_vertices(verts, (100, 100), scale_factor=1.0)
    viable_no_excl, txt_no_excl, zero_excl = compute_viable_tissue_area(
        verts, (100, 100), exclusion_mask=None, scale_factor=1.0
    )
    assert viable_no_excl == pytest.approx(raw_area)
    assert txt_no_excl.endswith("px²")
    assert zero_excl == 0.0

    viable_area, viable_txt, excluded_area = compute_viable_tissue_area(
        verts, (100, 100), exclusion_mask=excl, scale_factor=0.5
    )
    assert excluded_area > 0.0
    assert viable_area < raw_area * 0.25
    assert viable_txt.endswith("µm²")

    # Pipeline: iter_execute_sequence and crop_roi_and_segment_sync yield zero cells in excluded
    img = np.zeros((2, 100, 100), dtype=np.float32)
    img[0, 15:25, 15:25] = 800.0
    img[0, 60:70, 60:70] = 800.0
    img_orig = img.copy()

    seq = SegmentationSequence(
        steps=[
            SegmentationStep(
                method_name="DummyCell",
                params={"nuclear_channel": 0, "membrane_channels": [1]},
                rule="Independent",
            )
        ]
    )
    backends = {"DummyCell": _RegionAwareDummyBackend()}
    events = list(
        iter_execute_sequence(
            "Group1", seq, img, backends=backends, device="cpu", exclusion_mask=excl
        )
    )
    # Input array is never mutated
    np.testing.assert_array_equal(img, img_orig)
    final_ev = next(ev for ev in events if ev[0] == "group_done")
    nuc_res = final_ev[2]["nuclear"]
    cyto_res = final_ev[2]["cytoplasm"]
    assert nuc_res is not None and cyto_res is not None
    assert int(np.max(nuc_res[excl])) == 0
    assert int(np.max(cyto_res[excl])) == 0
    assert int(np.max(nuc_res[15:25, 15:25])) == 1
    assert set(np.unique(nuc_res).tolist()) == set(np.unique(cyto_res).tolist())

    # crop_roi_and_segment_sync crops exclusion_mask cleanly to ROI
    roi_res = crop_roi_and_segment_sync(
        seq,
        img,
        roi_bbox=(45, 45, 95, 95),
        backends=backends,
        device="cpu",
        exclusion_mask=excl,
    )
    assert roi_res["nuclear"] is not None
    assert roi_res["nuclear"].shape == (50, 50)
    assert int(np.max(roi_res["nuclear"])) == 0


# Item 3: GUI / Controller / BoundaryService / BatchService E2E + Hygiene


@pytest.mark.slow_regression
def test_round9_artifact_qc_gui_controller_boundary_and_batch_e2e(qapp, tmp_path, monkeypatch):
    """Verify SegmentationPanel 4-tab nav, QC layer sync, RF train/predict, boundary, batch."""
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *a, **k: QMessageBox.Ok))
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: QMessageBox.Ok))

    # 1. Static hygiene across all Artifact QC src/ files (zero emojis, QSS, QGroupBox, ellipses)
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    emoji_re = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")
    for rel in (
        "src/iris_viewer/engine/artifact_qc.py",
        "src/iris_viewer/io/mask_store.py",
        "src/iris_viewer/widgets/artifact_qc_panel.py",
        "src/iris_viewer/app/services/boundary_service.py",
        "src/iris_viewer/app/services/batch_service.py",
    ):
        text = (repo_root / rel).read_text(encoding="utf-8")
        assert not emoji_re.search(text), f"Emoji found in {rel}"

    # 2. SegmentationPanelWidget 4-step nav & default index 1 + ArtifactQCPanelWidget controls
    qss_warnings: List[str] = []

    def _msg_handler(mode, _ctx, message):
        if mode in (QtMsgType.QtWarningMsg, QtMsgType.QtCriticalMsg):
            lower = str(message).lower()
            if "could not parse stylesheet" in lower or "stylesheet" in lower:
                qss_warnings.append(str(message))

    prev_handler = qInstallMessageHandler(_msg_handler)
    sp = SegmentationPanelWidget()
    try:
        sp.show()
        qapp.processEvents()
        assert [b.text() for b in sp.nav_buttons] == [
            "1. Tissue QC",
            "2. Segment",
            "3. Review",
            "4. Features",
        ]
        assert sp.stack.currentIndex() == 1
        assert sp.btn_nav_pipelines.isChecked() is True
        assert isinstance(sp.artifact_qc_panel, ArtifactQCPanelWidget)

        sp.btn_nav_artifact_qc.click()
        qapp.processEvents()
        assert sp.stack.currentIndex() == 0

        ap = sp.artifact_qc_panel
        assert ap.chk_apply_exclusion.isChecked() is True
        for btn in ap.findChildren(QPushButton):
            assert not btn.text().endswith("..."), f"Unexpected ellipsis on {btn.text()!r}"
        for box in ap.findChildren(QGroupBox):
            assert box.title() == ""

        # >16 markers capped to 16 default checked channels
        markers_20 = [f"M{i:02d}" for i in range(20)]
        sp.update_channel_dropdowns(markers_20)
        assert len(ap.get_selected_channel_names()) == 16

        # Two-way slider <-> spinbox sync on prob threshold
        ap.slider_prob_threshold.setValue(72)
        qapp.processEvents()
        assert ap.spin_prob_threshold.value() == pytest.approx(0.72)
        ap.spin_prob_threshold.setValue(0.40)
        qapp.processEvents()
        assert ap.slider_prob_threshold.value() == 40
    finally:
        sp.close()
        qapp.processEvents()
        qInstallMessageHandler(prev_handler)
    assert qss_warnings == []

    # 3. Full ViewerController E2E: annotations -> train RF -> save/load -> multi-sample predict
    #    -> BoundaryService viable area -> single/ROI/BatchService exclusion -> session/reset
    cohort_dir = tmp_path / "cohort_e2e"
    cohort_dir.mkdir()
    img1, reg1 = _make_r9_artifact_qc_sample(seed=41)
    img2, reg2 = _make_r9_artifact_qc_sample(seed=53)
    p1 = cohort_dir / "SampleA_image.tiff"
    p2 = cohort_dir / "SampleB_image.tiff"
    tifffile.imwrite(str(p1), img1, photometric="minisblack")
    tifffile.imwrite(str(p2), img2, photometric="minisblack")

    ctrl = ViewerController()
    try:
        ctrl.pipeline_service.backends["DummyCell"] = _RegionAwareDummyBackend("DummyCell")
        ctrl.segmentation_panel.update_available_methods(["DummyCell"])

        ctrl.state.image_dir = cohort_dir
        ctrl.state.markers = ["DAPI", "PanCK", "Autofluo"]
        ctrl.state.file_map = {"SampleA": p1, "SampleB": p2}
        ctrl.segmentation_panel.update_channel_dropdowns(ctrl.state.markers)
        ctrl.control_widget.update_sample_list(["SampleA", "SampleB"])
        ctrl.comparison_widget.update_sample_list(["SampleA", "SampleB"])
        ctrl.segmentation_panel.sync_sample_scope(["SampleA", "SampleB"], active_samples=["SampleA"])

        # Add both samples onto multi-sample canvas
        ctrl.multi_sample_svc.add_samples_to_canvas(["SampleA", "SampleB"])
        _pump_until(
            qapp,
            lambda: (
                set(ctrl.state.multi_sample_images.keys()) == {"SampleA", "SampleB"}
                and len(ctrl._active_workers) == 0
            ),
        )
        qapp.processEvents()

        ap = ctrl.artifact_qc_panel
        # Request lasso tool -> safely creates "Artifact QC Annotations" layer with fallback if needed
        ap.class_buttons[QC_CLASS_VALID].click()
        ap.tool_buttons["add_polygon_lasso"].click()
        qapp.processEvents()
        assert "Artifact QC Annotations" in ctrl.viewer.layers
        ann_lyr = ctrl.viewer.layers["Artifact QC Annotations"]

        ty_a, tx_a = ctrl._get_sample_offset_px("SampleA")
        polys_local = [
            (QC_CLASS_VALID, np.array([[12, 12], [12, 80], [80, 80], [80, 12]], dtype=float)),
            (
                "Artifact / Fold",
                np.array([[22, 120], [22, 168], [70, 168], [70, 120]], dtype=float),
            ),
            ("Bubble", np.array([[118, 24], [118, 68], [162, 68], [162, 24]], dtype=float)),
            ("Necrosis", np.array([[118, 118], [118, 172], [172, 172], [172, 118]], dtype=float)),
        ]
        shifted_polys = []
        classes = []
        for cls_name, p_loc in polys_local:
            p_sh = p_loc.copy()
            p_sh[:, 0] += ty_a
            p_sh[:, 1] += tx_a
            shifted_polys.append(p_sh)
            classes.append(cls_name)
        ann_lyr.add(shifted_polys, shape_type="polygon")
        ann_lyr.properties = {"qc_class": np.array(classes, dtype=object)}
        ctrl._sync_annotations_from_layer(ann_lyr)
        qapp.processEvents()

        assert len(ctrl.state.artifact_annotations.get("SampleA", [])) == 4
        assert "4 region(s)" in ap.lbl_annotation_summary.text()
        assert list(QC_CLASSES) == ["Valid Tissue", "Artifact/Fold/Bubble", "Necrosis"]
        assert len(ann_lyr.edge_color) == 4
        assert set(QC_CLASS_COLORS.keys()) == set(QC_CLASSES)

        # Apply manual exclusions -> "Artifact Exclusion Mask" Labels layer + legend entry
        ap.btn_apply_manual_only.click()
        qapp.processEvents()
        assert "SampleA" in ctrl.state.exclusion_masks
        excl_layers = [
            lyr
            for lyr in ctrl.viewer.layers
            if lyr.name == "Artifact Exclusion Mask"
            or lyr.name.startswith("Artifact Exclusion Mask - ")
        ]
        assert len(excl_layers) >= 1
        if DirectLabelColormap is not None:
            assert isinstance(excl_layers[0].colormap, DirectLabelColormap)
        assert "Artifact Exclusion Mask" in ctrl.added_legend_entries

        # Train Random Forest via worker
        ap.combo_classifier.setCurrentText("Random Forest")
        ap.combo_downsample.setCurrentText("4x (Balanced)")
        ap.btn_train_classifier.click()
        _pump_until(
            qapp,
            lambda: (
                ctrl.state.artifact_classifier is not None and len(ctrl._active_workers) == 0
            ),
        )
        assert "OOB Accuracy" in ap.lbl_classifier_status.text()

        # Save & Load classifier roundtrip via controller
        clf_file = tmp_path / "rf_qc_model.joblib"
        ctrl._on_save_artifact_classifier(clf_file)
        assert clf_file.is_file()
        ctrl.state.artifact_classifier = None
        ctrl._on_load_artifact_classifier(clf_file)
        assert ctrl.state.artifact_classifier is not None

        # Predict exclusions across All Samples (SampleA + SampleB) -> saves exclusion_mask.tiff
        ap.sample_scope_bar.set_scope_mode(SCOPE_ALL)
        ap.spin_min_area.setValue(200)
        ap.btn_predict_exclusions.click()
        _pump_until(
            qapp,
            lambda: (
                {"SampleA", "SampleB"}.issubset(ctrl.state.exclusion_masks.keys())
                and len(ctrl._active_workers) == 0
            ),
        )
        mask_root = get_default_mask_root(cohort_dir)
        assert (mask_root / "SampleA" / EXCLUSION_MASK_FILENAME).is_file()
        assert (mask_root / "SampleB" / EXCLUSION_MASK_FILENAME).is_file()
        assert np.mean(ctrl.state.exclusion_masks["SampleB"][reg2["fold"]]) > 0.75
        assert np.mean(ctrl.state.exclusion_masks["SampleB"][reg2["intact"]]) < 0.15

        # BoundaryService viable tissue area calculation & applyExclusionToggled sync
        for sn in ("SampleA", "SampleB"):
            pts = [[10.0, 10.0], [10.0, 180.0], [180.0, 180.0], [180.0, 10.0]]
            ctrl.state.resolved_dfs[sn] = pd.DataFrame(
                {"Pos_Y": [p[0] for p in pts], "Pos_X": [p[1] for p in pts]}
            )
            ctrl.state.masks_map[sn] = np.zeros((192, 192), dtype=np.uint32)
            verts, _, _, _ = compute_tissue_boundary_mask(ctrl.state.resolved_dfs[sn], (192, 192))
            t_lyr = ctrl.viewer.add_shapes(
                [verts],
                shape_type="polygon",
                name=f"Boundary - {sn}",
                metadata={"sample_name": sn, "layer_type": "tissue_boundary"},
            )
            ctrl.state.sample_layers_map.setdefault(sn, []).append(t_lyr)

        updated_viable = ctrl.boundary_svc.recompute_sample_viable_areas(["SampleA", "SampleB"])
        assert updated_viable["SampleA"] < 170.0 * 170.0
        assert ctrl.state.areas_map["SampleA"] == pytest.approx(updated_viable["SampleA"])

        # Toggling apply_artifact_exclusion OFF restores full area; toggling ON reduces again
        ap.chk_apply_exclusion.setChecked(False)
        qapp.processEvents()
        assert ctrl.state.apply_artifact_exclusion is False
        assert ctrl.state.areas_map["SampleA"] > updated_viable["SampleA"]
        assert ctrl._resolve_sample_exclusion_mask("SampleA") is None

        ap.chk_apply_exclusion.setChecked(True)
        qapp.processEvents()
        assert ctrl.state.apply_artifact_exclusion is True
        assert ctrl.state.areas_map["SampleA"] == pytest.approx(updated_viable["SampleA"])

        # BatchService respects exclusion_mask from snapshot (SampleA), disk (SampleB),
        # and on-the-fly prediction (SampleC)
        img3, reg3 = _make_r9_artifact_qc_sample(seed=67)
        p3 = cohort_dir / "SampleC_image.tiff"
        tifffile.imwrite(str(p3), img3, photometric="minisblack")
        ctrl.state.file_map["SampleC"] = p3
        ctrl.state.exclusion_masks.pop("SampleB", None)
        ctrl.state.active_segmentation_method = "DummyCell"
        pb = ctrl.segmentation_panel.pipeline_builder
        grp0 = pb.tab_widget.widget(0)
        pb.tab_widget.setTabText(0, "DummyCell")
        grp0.step_widgets[0].combo_method.setCurrentText("DummyCell")
        ctrl.batch_svc.run_batch_processing()
        _pump_until(
            qapp,
            lambda: (
                set(ctrl.state.batch_results.keys()) == {"SampleA", "SampleB", "SampleC"}
                and ctrl.control_widget.btn_batch.isEnabled()
                and len(ctrl._active_workers) == 0
            ),
        )
        for sn, reg in (("SampleA", reg1), ("SampleB", reg2), ("SampleC", reg3)):
            saved_masks = load_saved_sample_masks(cohort_dir, sn, mask_root=mask_root)
            assert "DummyCell" in saved_masks
            nuc_saved = saved_masks["DummyCell"]["nuclear"]
            assert nuc_saved is not None
            excl_loaded, _ = load_exclusion_mask_for_sample(cohort_dir, sn, mask_root=mask_root)
            assert excl_loaded is not None
            assert int(np.max(nuc_saved[excl_loaded])) == 0
            assert int(np.max(nuc_saved[reg["intact"]])) > 0

        # State reset & session persistence checks (controller._save_session -> _load_session)
        ctrl.state.reset_sample_state()
        assert ctrl.state.artifact_classifier is not None
        assert ctrl.state.apply_artifact_exclusion is True

        sess_dict = ctrl.state.to_session_dict()
        assert sess_dict["apply_artifact_exclusion"] is True
        restored_state = ViewerAppState.from_session_dict(
            {**sess_dict, "apply_artifact_exclusion": False}
        )
        assert restored_state.apply_artifact_exclusion is False

        sess_path = tmp_path / "r9_session.json"
        ctrl.state.apply_artifact_exclusion = False
        monkeypatch.setattr(
            QFileDialog,
            "getSaveFileName",
            staticmethod(lambda *a, **k: (str(sess_path), "JSON (*.json)")),
        )
        ctrl._save_session()
        ctrl.state.apply_artifact_exclusion = True
        ap.chk_apply_exclusion.setChecked(True)
        ctrl._load_session(sess_path)
        assert ctrl.state.apply_artifact_exclusion is False
        assert ap.chk_apply_exclusion.isChecked() is False

        # Directory load clears per-cohort annotations and exclusion masks
        ctrl._on_directory_loaded_artifact_qc(cohort_dir)
        assert ctrl.state.artifact_annotations == {}
        assert ctrl.state.exclusion_masks == {}
        assert ctrl.state.artifact_class_maps == {}
    finally:
        _close_controller(ctrl, qapp)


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


@pytest.mark.slow_regression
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


@pytest.mark.slow_regression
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


@pytest.mark.slow_regression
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
        if "Cellpose" not in pb.available_methods:
            ctrl.segmentation_panel.update_available_methods(
                ["Cellpose", "StarDist", "InstanSeg"]
            )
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

        # Phase A: Startup Uncalibrated (px / px^2)
        assert ctrl.state.scale_calibrated is False
        assert ctrl.state.length_unit() == "px"
        assert ctrl.state.area_unit() == "px²"
        assert cw.is_scale_calibrated() is False
        assert cw.btn_reset_scale_px.text() == "Reset to px"
        assert cw.btn_reset_scale_px.isEnabled() is False
        assert "..." not in cw.btn_reset_scale_px.text()
        assert not hasattr(cw, "lbl_scale_unit_mode")
        assert not hasattr(cw, "lbl_scale_status_badge")
        assert cw.custom_scale_bar._unit == "px"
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

        # Phase B: Calibrate to 0.5 um/px
        cw.spin_scale.setValue(0.5)
        qapp.processEvents()

        assert ctrl.state.scale_calibrated is True
        assert ctrl.state.scale_factor == pytest.approx(0.5)
        assert ctrl.state.length_unit() == "µm"
        assert ctrl.state.area_unit() == "µm²"
        assert cw.is_scale_calibrated() is True
        assert cw.btn_reset_scale_px.isEnabled() is True
        assert cw.custom_scale_bar._unit == "µm"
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

        # Phase C: Setting spin_scale = 1.0000 while calibrated keeps um/um^2!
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

        # Phase D: Click Reset to px -> entire platform reverts cleanly to px
        cw.btn_reset_scale_px.click()
        qapp.processEvents()

        assert cw.spin_scale.value() == pytest.approx(1.0)
        assert ctrl.state.scale_calibrated is False
        assert cw.is_scale_calibrated() is False
        assert cw.btn_reset_scale_px.isEnabled() is False
        assert cw.custom_scale_bar._unit == "px"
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

        # Phase E: Session save/load round-trip preserves (scale_factor, scale_calibrated)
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


def _make_compartment_and_artifact_image(
    shape_hw: Tuple[int, int] = (160, 160),
    *,
    seed: int = 11,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Build a 3-channel synthetic image with Tumor, Stroma, Fold/Bubble, and Necrosis."""
    rng = np.random.default_rng(seed)
    h, w = shape_hw
    img = rng.normal(loc=20.0, scale=3.0, size=(3, h, w)).clip(0, 65000).astype(np.float32)

    # Top-left (10..70, 10..70): Tumor compartment (strong ch0 nuclear + strong ch1 PanCK)
    tumor_mask = np.zeros((h, w), dtype=bool)
    tumor_mask[10:70, 10:70] = True
    n_tum = int(np.count_nonzero(tumor_mask))
    img[0, tumor_mask] = 750.0 + rng.normal(0, 20, n_tum)
    img[1, tumor_mask] = 1400.0 + rng.normal(0, 30, n_tum)
    img[2, tumor_mask] = 40.0 + rng.normal(0, 5, n_tum)

    # Bottom-left (90..150, 10..70): Stroma compartment (moderate ch0 + strong ch2 SMA)
    stroma_mask = np.zeros((h, w), dtype=bool)
    stroma_mask[90:150, 10:70] = True
    n_str = int(np.count_nonzero(stroma_mask))
    img[0, stroma_mask] = 350.0 + rng.normal(0, 15, n_str)
    img[1, stroma_mask] = 50.0 + rng.normal(0, 5, n_str)
    img[2, stroma_mask] = 1350.0 + rng.normal(0, 30, n_str)

    # Top-right (15..65, 95..145): Artifact/Fold/Bubble (saturated across all channels)
    artifact_mask = np.zeros((h, w), dtype=bool)
    artifact_mask[15:65, 95:145] = True
    n_art = int(np.count_nonzero(artifact_mask))
    for ch in range(3):
        img[ch, artifact_mask] = 3200.0 + rng.normal(0, 45, n_art)

    # Bottom-right (95..145, 95..145): Necrosis (broad noisy multi-channel diffuse debris)
    necrosis_mask = np.zeros((h, w), dtype=bool)
    necrosis_mask[95:145, 95:145] = True
    n_nec = int(np.count_nonzero(necrosis_mask))
    img[0, necrosis_mask] = 540.0 + rng.normal(0, 130, n_nec)
    img[1, necrosis_mask] = 680.0 + rng.normal(0, 140, n_nec)
    img[2, necrosis_mask] = 760.0 + rng.normal(0, 150, n_nec)

    img = np.clip(img, 0.0, 65000.0).astype(np.float32)
    return img, {
        "tumor": tumor_mask,
        "stroma": stroma_mask,
        "artifact": artifact_mask,
        "necrosis": necrosis_mask,
    }


def _assert_rgba_close(actual: Any, hex_color: str) -> None:
    expected = list(mcolors.to_rgb(hex_color)) + [1.0]
    np.testing.assert_allclose(actual, expected, atol=1e-4)


def test_round11_merged_class_filter_bank_custom_compartments_and_dual_prediction():
    """Verify merged Artifact/Fold/Bubble, 17*C+4 filter bank, pure/mixed RF, and rasterization."""
    # 1. Built-in class constants & legacy alias normalization
    assert QC_CLASSES == ("Valid Tissue", "Artifact/Fold/Bubble", "Necrosis")
    assert QC_EXCLUDED_CLASSES == ("Artifact/Fold/Bubble", "Necrosis")
    assert QC_CLASS_ARTIFACT == "Artifact/Fold/Bubble"
    assert QC_CLASS_IDS == {
        "Valid Tissue": 1,
        "Artifact/Fold/Bubble": 2,
        "Necrosis": 3,
    }
    assert QC_ID_TO_CLASS == {
        1: "Valid Tissue",
        2: "Artifact/Fold/Bubble",
        3: "Necrosis",
    }
    assert QC_CLASS_COLORS == {
        "Valid Tissue": "#34C759",
        "Artifact/Fold/Bubble": "#FF3B30",
        "Necrosis": "#FF9F0A",
    }

    assert normalize_qc_class_name("Artifact / Fold") == "Artifact/Fold/Bubble"
    assert normalize_qc_class_name("Bubble") == "Artifact/Fold/Bubble"
    assert normalize_qc_class_name("Artifact / Fold / Bubble") == "Artifact/Fold/Bubble"
    assert normalize_qc_class_name("Bubble / Detachment") == "Artifact/Fold/Bubble"
    assert normalize_qc_class_name("Necrosis / Debris") == "Necrosis"

    # 2. coerce_region_classes assigns unique positive IDs >= 4 for custom compartments/exclusions
    defaults = default_region_classes()
    assert [s.class_id for s in defaults] == [1, 2, 3]
    coerced = coerce_region_classes(
        [
            {"name": "Tumor", "color": "#AF52DE", "is_excluded": False, "class_id": 2},
            RegionClassSpec(class_id=4, name="Stroma", color="#00E5FF", is_excluded=False),
            {"name": "Debris", "color": "#FF2D55", "is_excluded": True},
        ]
    )
    by_name = {s.name: s for s in coerced}
    assert list(by_name.keys())[:3] == list(QC_CLASSES)
    assert by_name["Tumor"].is_excluded is False
    assert by_name["Stroma"].class_id == 4
    assert by_name["Debris"].is_excluded is True
    custom_ids = [by_name[n].class_id for n in ("Tumor", "Stroma", "Debris")]
    assert all(cid >= 4 for cid in custom_ids)
    assert len(set(custom_ids)) == 3

    # 3. ilastik/QuPath multi-scale filter bank on NumPy vs lazy Dask without full .compute()
    img_train, reg_train = _make_compartment_and_artifact_image(seed=13)
    img_test, reg_test = _make_compartment_and_artifact_image(seed=29)

    feats_np, full_hw, ds_hw, f_names, res_ch = extract_multiscale_qc_features(
        img_train, channel_indices=[0, 1, 2], downsample=4
    )
    assert full_hw == (160, 160)
    assert ds_hw == (40, 40)
    assert res_ch == [0, 1, 2]
    assert feats_np.shape == (40, 40, 17 * 3 + 4)
    assert len(f_names) == 17 * 3 + 4
    for expected_tok in (
        "ch0_norm",
        "ch0_gauss_s0.7",
        "ch0_grad_s1.6",
        "ch0_log_s3.5",
        "ch0_gauss_s5.0",
        "ch0_st_lam1_s1.0",
        "ch0_st_lam2_s1.0",
        "ch0_st_lam1_s2.5",
        "ch0_st_lam2_s2.5",
        "cross_mean",
        "cross_max",
        "cross_std",
        "pan_coactivation",
    ):
        assert expected_tok in f_names

    dask_img = da.from_array(img_train, chunks=(1, 40, 40))
    computed_shapes: List[tuple] = []

    class _NoFullComputeTracker(Callback):
        def _posttask(self, key, result, dsk, state, worker_id):
            if isinstance(result, np.ndarray):
                computed_shapes.append(result.shape)

    with _NoFullComputeTracker():
        feats_da, _, _, f_names_da, _ = extract_multiscale_qc_features(
            dask_img, channel_indices=[0, 1, 2], downsample=4
        )
    np.testing.assert_allclose(feats_da, feats_np, atol=1e-6)
    assert f_names_da == f_names
    assert all(shape != img_train.shape for shape in computed_shapes)

    # Single-channel omits cross-channel summaries (17 features)
    feats_1ch, _, _, f_names_1ch, _ = extract_multiscale_qc_features(
        img_train[0], downsample=4
    )
    assert feats_1ch.shape == (40, 40, 17)
    assert len(f_names_1ch) == 17

    # 4. Pure tissue compartment RF training (Tumor vs Stroma, zero excluded classes)
    ann_tumor = ArtifactAnnotation(
        "S1", "Tumor", np.array([[12, 12], [12, 68], [68, 68], [68, 12]], dtype=float)
    )
    ann_stroma = ArtifactAnnotation(
        "S1", "Stroma", np.array([[92, 12], [92, 68], [148, 68], [148, 12]], dtype=float)
    )
    pure_model = train_artifact_classifier(
        {"S1": img_train},
        [ann_tumor, ann_stroma],
        classifier_type="Random Forest",
        channel_indices=[0, 1, 2],
        downsample=4,
        region_classes=coerced,
    )
    assert pure_model.class_pixel_counts["Tumor"] > 0
    assert pure_model.class_pixel_counts["Stroma"] > 0

    pred_pure = predict_artifact_regions(
        img_test,
        pure_model,
        prob_threshold=0.55,
        min_area_px=100,
        region_classes=coerced,
    )
    tumor_id = by_name["Tumor"].class_id
    stroma_id = by_name["Stroma"].class_id
    assert not np.any(pred_pure.exclusion_mask)
    assert not np.any(pred_pure.class_map > 0)
    assert pred_pure.excluded_fraction == 0.0
    assert np.mean(pred_pure.annotated_mask[reg_test["tumor"]] == tumor_id) > 0.85
    assert np.mean(pred_pure.annotated_mask[reg_test["stroma"]] == stroma_id) > 0.85
    assert pred_pure.annotated_fractions["Tumor"] > 0.1
    assert pred_pure.annotated_fractions["Stroma"] > 0.1

    # 5. Mixed compartments + excluded classes (Tumor, Stroma, Artifact/Fold/Bubble, Necrosis)
    ann_art = ArtifactAnnotation(
        "S1",
        QC_CLASS_ARTIFACT,
        np.array([[18, 98], [18, 142], [62, 142], [62, 98]], dtype=float),
    )
    ann_nec = ArtifactAnnotation(
        "S1",
        QC_CLASS_NECROSIS,
        np.array([[98, 98], [98, 142], [142, 142], [142, 98]], dtype=float),
    )
    mixed_model = train_artifact_classifier(
        {"S1": img_train},
        [ann_tumor, ann_stroma, ann_art, ann_nec],
        classifier_type="Random Forest",
        channel_indices=[0, 1, 2],
        downsample=4,
        region_classes=coerced,
    )
    pred_mixed = predict_artifact_regions(
        img_test,
        mixed_model,
        prob_threshold=0.50,
        min_area_px=150,
        region_classes=coerced,
    )
    assert np.mean(pred_mixed.annotated_mask[reg_test["tumor"]] == tumor_id) > 0.80
    assert np.mean(pred_mixed.annotated_mask[reg_test["stroma"]] == stroma_id) > 0.80
    assert np.mean(pred_mixed.annotated_mask[reg_test["artifact"]] == QC_CLASS_IDS[QC_CLASS_ARTIFACT]) > 0.80
    assert np.mean(pred_mixed.annotated_mask[reg_test["necrosis"]] == QC_CLASS_IDS[QC_CLASS_NECROSIS]) > 0.80
    # class_map & exclusion_mask cover ONLY is_excluded=True classes
    assert np.mean(pred_mixed.exclusion_mask[reg_test["artifact"]]) > 0.80
    assert np.mean(pred_mixed.exclusion_mask[reg_test["necrosis"]]) > 0.80
    assert np.mean(pred_mixed.exclusion_mask[reg_test["tumor"]]) < 0.05
    assert np.mean(pred_mixed.exclusion_mask[reg_test["stroma"]]) < 0.05
    assert set(np.unique(pred_mixed.class_map).tolist()) - {0} <= {
        QC_CLASS_IDS[QC_CLASS_ARTIFACT],
        QC_CLASS_IDS[QC_CLASS_NECROSIS],
        by_name["Debris"].class_id,
    }

    # 6. Manual rasterization: compartments + excluded classes + overwrite clearing
    manual = rasterize_manual_exclusion_annotations(
        [
            {
                "sample_name": "S1",
                "class_name": "Artifact / Fold",
                "polygon_yx": [[10, 10], [10, 50], [50, 50], [50, 10]],
            },
            {
                "sample_name": "S1",
                "class_name": "Debris",
                "polygon_yx": [[60, 10], [60, 80], [80, 80], [80, 10]],
            },
            {
                "sample_name": "S1",
                "class_name": "Tumor",
                "polygon_yx": [[20, 20], [20, 40], [40, 40], [40, 20]],
            },
            {
                "sample_name": "S1",
                "class_name": QC_CLASS_VALID,
                "polygon_yx": [[65, 25], [65, 55], [75, 55], [75, 25]],
            },
            {
                "sample_name": "S1",
                "class_name": "Stroma",
                "polygon_yx": [[85, 85], [85, 110], [110, 110], [110, 85]],
            },
        ],
        (120, 120),
        sample_name="S1",
        region_classes=coerced,
    )
    # Outer artifact frame remains excluded in both masks
    assert int(manual.annotated_mask[14, 14]) == QC_CLASS_IDS[QC_CLASS_ARTIFACT]
    assert int(manual.class_map[14, 14]) == QC_CLASS_IDS[QC_CLASS_ARTIFACT]
    assert bool(manual.exclusion_mask[14, 14]) is True
    # Tumor painted over Artifact/Fold clears exclusion_mask & class_map while keeping Tumor ID
    assert int(manual.annotated_mask[30, 30]) == tumor_id
    assert int(manual.class_map[30, 30]) == 0
    assert bool(manual.exclusion_mask[30, 30]) is False
    # Valid Tissue painted over excluded Debris clears exclusion_mask & class_map
    assert int(manual.annotated_mask[65, 15]) == by_name["Debris"].class_id
    assert bool(manual.exclusion_mask[65, 15]) is True
    assert int(manual.annotated_mask[70, 35]) == QC_CLASS_IDS[QC_CLASS_VALID]
    assert int(manual.class_map[70, 35]) == 0
    assert bool(manual.exclusion_mask[70, 35]) is False
    # Stroma is non-excluded in annotated_mask only
    assert int(manual.annotated_mask[95, 95]) == stroma_id
    assert int(manual.class_map[95, 95]) == 0
    # Unannotated corner stays 0
    assert int(manual.annotated_mask[5, 5]) == 0

    # 7. Headless ViewerAppState lifecycle & session serialization
    st = ViewerAppState()
    st.region_classes = [s.to_dict() for s in coerced]
    st.annotated_region_masks["S1"] = manual.annotated_mask.copy()
    st.reset_sample_state()
    assert st.annotated_region_masks == {}
    assert any(c["name"] == "Tumor" for c in st.region_classes)
    restored = ViewerAppState.from_session_dict(st.to_session_dict())
    assert [c["name"] for c in restored.region_classes] == [s.name for s in coerced]


@pytest.mark.slow_regression
def test_round11_qc_panel_ui_grey_legend_dual_colormaps_and_active_legend_consolidation(
    qapp, tmp_path, monkeypatch
):
    """Verify ArtifactQCPanelWidget custom class UI, #888888 Legend, dual colormaps, and Active Legend."""
    # Part A: ArtifactQCPanelWidget custom class CRUD, color/exclude, signals, and hygiene
    qss_warnings: List[str] = []

    def _msg_handler(mode, _ctx, message):
        if mode in (QtMsgType.QtWarningMsg, QtMsgType.QtCriticalMsg):
            lower = str(message).lower()
            if "could not parse stylesheet" in lower or "stylesheet" in lower:
                qss_warnings.append(str(message))

    prev_handler = qInstallMessageHandler(_msg_handler)
    sp = SegmentationPanelWidget()
    try:
        sp.resize(360, 720)
        sp.show()
        sp.btn_nav_artifact_qc.click()
        qapp.processEvents()

        ap: ArtifactQCPanelWidget = sp.artifact_qc_panel
        assert ap.get_active_qc_class() == QC_CLASS_ARTIFACT
        assert list(ap.class_buttons.keys()) == list(QC_CLASSES)
        assert ap.class_excl_checkboxes == {}
        assert ap.class_delete_buttons == {}

        emitted_classes: List[List[Dict[str, Any]]] = []
        save_hits: List[bool] = []
        load_hits: List[bool] = []
        ap.regionClassesChanged.connect(lambda lst: emitted_classes.append(list(lst)))
        ap.saveAnnotationsRequested.connect(lambda: save_hits.append(True))
        ap.loadAnnotationsRequested.connect(lambda: load_hits.append(True))

        # Add custom compartment (Tumor, Exclude unchecked)
        ap.txt_new_class_name.setText("Tumor")
        ap.chk_new_class_excluded.setChecked(False)
        ap.btn_add_class.click()
        qapp.processEvents()
        assert "Tumor" in ap.class_buttons
        assert "Tumor" in ap.class_excl_checkboxes
        assert ap.class_excl_checkboxes["Tumor"].isChecked() is False
        assert "Tumor" in ap.class_delete_buttons

        # Add custom excluded class (Debris, Exclude checked)
        ap.txt_new_class_name.setText("Debris")
        ap.chk_new_class_excluded.setChecked(True)
        ap.btn_add_class.click()
        qapp.processEvents()
        assert "Debris" in ap.class_buttons
        assert ap.class_excl_checkboxes["Debris"].isChecked() is True
        assert ap.chk_new_class_excluded.isChecked() is False

        # Customize color via swatch dialog
        monkeypatch.setattr(
            QColorDialog,
            "getColor",
            staticmethod(lambda *a, **k: QColor("#00E5FF")),
        )
        ap.class_color_buttons["Tumor"].click()
        qapp.processEvents()
        tumor_spec = next(c for c in ap.get_region_classes() if c["name"] == "Tumor")
        assert tumor_spec["color"].upper() == "#00E5FF"
        assert "#00E5FF" in ap.class_color_buttons["Tumor"].styleSheet().upper()

        # Toggle Exclude checkbox on Tumor
        ap.class_excl_checkboxes["Tumor"].setChecked(True)
        qapp.processEvents()
        assert next(c for c in ap.get_region_classes() if c["name"] == "Tumor")["is_excluded"] is True
        ap.class_excl_checkboxes["Tumor"].setChecked(False)
        qapp.processEvents()
        assert next(c for c in ap.get_region_classes() if c["name"] == "Tumor")["is_excluded"] is False

        # Remove custom class Debris; built-ins stay protected
        ap.class_delete_buttons["Debris"].click()
        qapp.processEvents()
        assert "Debris" not in ap.class_buttons
        assert ap.remove_custom_class(QC_CLASS_VALID) is False
        assert len(emitted_classes) >= 5

        # Save / Load Annotations signals
        ap.btn_save_annotations.click()
        ap.btn_load_annotations.click()
        qapp.processEvents()
        assert save_hits == [True]
        assert load_hits == [True]

        # Compact width, zero ellipses, zero QGroupBox titles
        assert ap.minimumWidth() == 0
        assert ap.content_widget.minimumSizeHint().width() <= 380
        for btn in ap.findChildren(QPushButton):
            assert "..." not in btn.text() and "\u2026" not in btn.text()
        for box in ap.findChildren(QGroupBox):
            assert box.title() == ""
    finally:
        sp.close()
        qapp.processEvents()
        qInstallMessageHandler(prev_handler)
    assert qss_warnings == []

    # Part B: 2-sample TMA ViewerController (Legend #888888, dual colormaps, Active Legend)
    cohort_dir = tmp_path / "tma_r11"
    cohort_dir.mkdir()
    mask_root = get_default_mask_root(cohort_dir)

    custom_classes = coerce_region_classes(
        [{"name": "Tumor", "color": "#AF52DE", "is_excluded": False}]
    )
    tumor_id = next(s.class_id for s in custom_classes if s.name == "Tumor")

    file_map = {}
    for sn, offset in (("Sample_A", 0), ("Sample_B", 10)):
        img = np.zeros((3, 80, 80), dtype=np.float32)
        img[0, 12:24, 12:24] = 800.0
        img_p = cohort_dir / f"{sn}.ome.tiff"
        tifffile.imwrite(str(img_p), img, photometric="minisblack")
        file_map[sn] = img_p

        nuc_cp = np.zeros((80, 80), dtype=np.uint32)
        cyto_cp = np.zeros((80, 80), dtype=np.uint32)
        nuc_cp[12 + offset : 22 + offset, 12 + offset : 22 + offset] = 1
        cyto_cp[10 + offset : 24 + offset, 10 + offset : 24 + offset] = 1
        save_pipeline_mask_for_sample(mask_root, sn, "Cellpose", nuc_cp, cyto_cp)

        nuc_sd = np.zeros((80, 80), dtype=np.uint32)
        cyto_sd = np.zeros((80, 80), dtype=np.uint32)
        nuc_sd[30 + offset : 40 + offset, 30 + offset : 40 + offset] = 1
        cyto_sd[28 + offset : 42 + offset, 28 + offset : 42 + offset] = 1
        save_pipeline_mask_for_sample(mask_root, sn, "StarDist", nuc_sd, cyto_sd)

        ann_mask = np.zeros((80, 80), dtype=np.uint8)
        ann_mask[5:25, 5:25] = QC_CLASS_IDS[QC_CLASS_VALID]
        ann_mask[5:25, 50:75] = QC_CLASS_IDS[QC_CLASS_ARTIFACT]
        ann_mask[50:75, 5:25] = QC_CLASS_IDS[QC_CLASS_NECROSIS]
        ann_mask[50:75, 50:75] = tumor_id
        save_annotated_regions_mask_for_sample(
            mask_root, sn, ann_mask, region_classes=custom_classes
        )

        excl = np.zeros((80, 80), dtype=bool)
        excl[5:25, 50:75] = True
        excl[50:75, 5:25] = True
        cls_map = np.zeros((80, 80), dtype=np.uint8)
        cls_map[5:25, 50:75] = QC_CLASS_IDS[QC_CLASS_ARTIFACT]
        cls_map[50:75, 5:25] = QC_CLASS_IDS[QC_CLASS_NECROSIS]
        save_exclusion_mask_for_sample(
            mask_root, sn, excl, cls_map, region_classes=custom_classes
        )

    ctrl = ViewerController()
    try:
        ctrl.state.image_dir = cohort_dir
        ctrl.state.saved_masks_dir = mask_root
        ctrl.state.markers = ["DAPI", "PanCK", "SMA"]
        ctrl.state.file_map = file_map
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

        lw = ctrl.legend_widget
        expected_seg_bases = [
            "Cellpose Nuclear Mask",
            "Cellpose Cyto Mask",
            "StarDist Nuclear Mask",
            "StarDist Cyto Mask",
            "Annotated Regions Mask",
            "Artifact Exclusion Mask",
        ]
        tier1_colors = {r.name: r.hex_color.upper() for r in lw.seg_rows}
        for bname in expected_seg_bases:
            assert tier1_colors.get(bname) == "#888888", f"Tier 1 {bname} expected #888888"

        for sn in ("Sample_A", "Sample_B"):
            sg = lw.sample_group_widgets[sn]
            for bname in expected_seg_bases:
                assert bname in sg.child_rows
                assert sg.child_rows[bname].hex_color.upper() == "#888888"

        layer_map = {lyr.name: lyr for lyr in ctrl.viewer.layers}
        for sn in ("Sample_A", "Sample_B"):
            ann_lyr = layer_map[f"Annotated Regions Mask - {sn}"]
            excl_lyr = layer_map[f"Artifact Exclusion Mask - {sn}"]
            assert get_layer_base_name(ann_lyr) == "Annotated Regions Mask"
            assert get_layer_sample_name(ann_lyr) == sn
            assert get_layer_base_name(excl_lyr) == "Artifact Exclusion Mask"
            assert get_layer_sample_name(excl_lyr) == sn
            assert ann_lyr.visible is False
            assert excl_lyr.visible is True
            if DirectLabelColormap is not None:
                assert isinstance(ann_lyr.colormap, DirectLabelColormap)
                _assert_rgba_close(ann_lyr.colormap.color_dict[1], QC_CLASS_COLORS[QC_CLASS_VALID])
                _assert_rgba_close(
                    ann_lyr.colormap.color_dict[2], QC_CLASS_COLORS[QC_CLASS_ARTIFACT]
                )
                _assert_rgba_close(
                    ann_lyr.colormap.color_dict[3], QC_CLASS_COLORS[QC_CLASS_NECROSIS]
                )
                _assert_rgba_close(
                    ann_lyr.colormap.color_dict[tumor_id],
                    CUSTOM_COMPARTMENT_PALETTE[0],
                )
                assert isinstance(excl_lyr.colormap, DirectLabelColormap)
        assert layer_map is not None
    finally:
        _close_controller(ctrl, qapp)


@pytest.mark.slow_regression
def test_round11_persistence_geojson_json_reload_and_annotated_region_extraction(
    qapp, tmp_path, monkeypatch
):
    """Verify GeoJSON/JSON round-trip, dual disk persistence, discovery skip, reload & cell tagging."""
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *a, **k: QMessageBox.Ok))
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: QMessageBox.Ok))

    cohort_dir = tmp_path / "cohort_r11_e2e"
    cohort_dir.mkdir()
    mask_root = get_default_mask_root(cohort_dir)

    img1, _ = _make_compartment_and_artifact_image(shape_hw=(160, 160), seed=51)
    img2, _ = _make_compartment_and_artifact_image(shape_hw=(160, 160), seed=73)
    p1 = cohort_dir / "Core1_image.tiff"
    p2 = cohort_dir / "Core2_image.tiff"
    tifffile.imwrite(str(p1), img1, photometric="minisblack")
    tifffile.imwrite(str(p2), img2, photometric="minisblack")

    # Save deterministic cell masks (4 cells in distinct compartments + Unannotated)
    nuc = np.zeros((160, 160), dtype=np.uint32)
    cyto = np.zeros((160, 160), dtype=np.uint32)
    cell_boxes = {
        1: (25, 35, 25, 35),     # Inside Tumor (10..70, 10..70)
        2: (105, 115, 25, 35),   # Inside Stroma (90..150, 10..70)
        3: (15, 25, 76, 86),     # Inside Valid Tissue (10..40, 72..92)
        4: (130, 140, 146, 156), # Unannotated (outside drawn polygons)
    }
    for cid, (y0, y1, x0, x1) in cell_boxes.items():
        nuc[y0:y1, x0:x1] = cid
        cyto[max(0, y0 - 2) : min(160, y1 + 2), max(0, x0 - 2) : min(160, x1 + 2)] = cid

    for sn in ("Core1", "Core2"):
        save_pipeline_mask_for_sample(mask_root, sn, "CellSeg", nuc, cyto)

    # Phase A: Draw annotations, export GeoJSON + JSON, clear, re-import, apply manual & predict RF
    ctrl = ViewerController()
    try:
        ctrl.state.image_dir = cohort_dir
        ctrl.state.saved_masks_dir = mask_root
        ctrl.state.markers = ["DAPI", "PanCK", "SMA"]
        ctrl.state.file_map = {"Core1": p1, "Core2": p2}
        ctrl.segmentation_panel.update_channel_dropdowns(ctrl.state.markers)

        ctrl.image_svc.on_sample_selected("Core1")
        _pump_until(
            qapp,
            lambda: ctrl.state.raw_image is not None and len(ctrl._active_workers) == 0,
        )
        qapp.processEvents()

        ap = ctrl.artifact_qc_panel
        ap.add_custom_class("Tumor", color="#AF52DE", is_excluded=False, emit=True)
        ap.add_custom_class("Stroma", color="#00E5FF", is_excluded=False, emit=True)
        qapp.processEvents()

        ap.tool_buttons["add_polygon"].click()
        qapp.processEvents()
        ann_lyr = ctrl.viewer.layers["Artifact QC Annotations"]

        polys = [
            np.array([[10, 10], [10, 70], [70, 70], [70, 10]], dtype=float),      # Tumor
            np.array([[90, 10], [90, 70], [150, 70], [150, 10]], dtype=float),    # Stroma
            np.array([[10, 72], [10, 92], [40, 92], [40, 72]], dtype=float),      # Valid Tissue
            np.array([[15, 95], [15, 145], [65, 145], [65, 95]], dtype=float),    # Artifact/Fold/Bubble
            np.array([[95, 95], [95, 142], [142, 142], [142, 95]], dtype=float),  # Necrosis
        ]
        classes = ["Tumor", "Stroma", QC_CLASS_VALID, QC_CLASS_ARTIFACT, QC_CLASS_NECROSIS]
        ann_lyr.add(polys, shape_type="polygon")
        ann_lyr.properties = {"qc_class": np.array(classes, dtype=object)}
        ctrl._sync_annotations_from_layer(ann_lyr)
        qapp.processEvents()

        # Export to both .geojson (QuPath FeatureCollection schema) and .json
        geojson_path = tmp_path / "exported_regions.geojson"
        json_path = tmp_path / "exported_regions.json"
        out_geo = ctrl._on_save_region_annotations(geojson_path)
        out_json = ctrl._on_save_region_annotations(json_path)
        assert out_geo == geojson_path and geojson_path.is_file()
        assert out_json == json_path and json_path.is_file()

        geo_payload = json.loads(geojson_path.read_text(encoding="utf-8"))
        assert geo_payload["type"] == "FeatureCollection"
        assert len(geo_payload["features"]) == 5
        feat0 = geo_payload["features"][0]
        assert feat0["type"] == "Feature"
        assert feat0["geometry"]["type"] == "Polygon"
        ring0 = feat0["geometry"]["coordinates"][0]
        assert ring0[0] == ring0[-1]
        assert feat0["properties"]["objectType"] == "annotation"
        assert feat0["properties"]["classification"]["name"] == "Tumor"
        assert feat0["properties"]["classification"]["isExcluded"] is False
        assert isinstance(feat0["properties"]["classification"]["color"], list)

        # Clear annotations & custom classes, then import GeoJSON -> identical restoration
        ctrl._on_clear_artifact_annotations()
        ap.remove_custom_class("Tumor", emit=True)
        ap.remove_custom_class("Stroma", emit=True)
        qapp.processEvents()
        assert ctrl.state.artifact_annotations.get("Core1", []) == []
        assert "Tumor" not in ap.class_buttons and "Stroma" not in ap.class_buttons

        ctrl._on_load_region_annotations(geojson_path)
        qapp.processEvents()
        assert "Tumor" in ap.class_buttons and "Stroma" in ap.class_buttons
        restored_geo_classes = [a["class_name"] for a in ctrl.state.artifact_annotations["Core1"]]
        assert restored_geo_classes == classes
        assert np.allclose(ctrl.state.artifact_annotations["Core1"][0]["polygon_yx"], polys[0])

        # Clear again, then import IRIS JSON -> identical restoration
        ctrl._on_clear_artifact_annotations()
        ap.remove_custom_class("Tumor", emit=True)
        ap.remove_custom_class("Stroma", emit=True)
        qapp.processEvents()
        ctrl._on_load_region_annotations(json_path)
        qapp.processEvents()
        assert "Tumor" in ap.class_buttons and "Stroma" in ap.class_buttons
        assert [a["class_name"] for a in ctrl.state.artifact_annotations["Core1"]] == classes
        assert np.allclose(ctrl.state.artifact_annotations["Core1"][1]["polygon_yx"], polys[1])

        # Apply manual exclusions -> saves all 3 files under iris_masks/Core1/
        ctrl._on_apply_manual_exclusions()
        qapp.processEvents()

        core1_dir = mask_root / "Core1"
        assert (core1_dir / REGION_ANNOTATIONS_FILENAME).is_file()
        assert (core1_dir / ANNOTATED_REGIONS_MASK_FILENAME).is_file()
        assert (core1_dir / EXCLUSION_MASK_FILENAME).is_file()

        # Train RF & predict across All Samples -> also verify persistence on Core2
        ap.combo_downsample.setCurrentText("4x (Balanced)")
        ctrl._on_train_artifact_classifier()
        _pump_until(
            qapp,
            lambda: (
                ctrl.state.artifact_classifier is not None and len(ctrl._active_workers) == 0
            ),
        )
        ap.sample_scope_bar.set_scope_mode(SCOPE_ALL)
        ctrl._on_predict_artifact_exclusions()
        _pump_until(
            qapp,
            lambda: (
                {"Core1", "Core2"}.issubset(ctrl.state.annotated_region_masks.keys())
                and len(ctrl._active_workers) == 0
            ),
        )
        core2_dir = mask_root / "Core2"
        assert (core2_dir / ANNOTATED_REGIONS_MASK_FILENAME).is_file()
        assert (core2_dir / EXCLUSION_MASK_FILENAME).is_file()

        # Verify loaders & mask_store omit annotated_regions_mask.tiff and exclusion_mask.tiff
        assert discover_image_files(cohort_dir) == {"Core1": p1, "Core2": p2}
        assert discover_image_files(core1_dir) == {}
        discovered_masks = discover_saved_masks_in_directory(cohort_dir, mask_root=mask_root)
        assert set(discovered_masks["Core1"].keys()) == {"CellSeg"}
        assert set(discovered_masks["Core2"].keys()) == {"CellSeg"}

        # Write crisp manual-rasterized masks (containing 0 Unannotated pixels) back to disk
        # so single-sample & multi-sample reload + feature extraction verify exact cell tagging.
        custom_specs = ctrl._get_region_class_specs()
        for sn in ("Core1", "Core2"):
            manual_res = rasterize_manual_exclusion_annotations(
                [
                    ArtifactAnnotation(sn, cls_name, poly)
                    for cls_name, poly in zip(classes, polys)
                ],
                (160, 160),
                sample_name=sn,
                region_classes=custom_specs,
            )
            save_annotated_regions_mask_for_sample(
                mask_root, sn, manual_res.annotated_mask, region_classes=custom_specs
            )
            save_exclusion_mask_for_sample(
                mask_root,
                sn,
                manual_res.exclusion_mask,
                manual_res.class_map,
                region_classes=custom_specs,
            )

        loaded_ann, loaded_cls = load_annotated_regions_mask_for_sample(
            cohort_dir, "Core1", mask_root=mask_root
        )
        loaded_excl, loaded_cmap = load_exclusion_mask_for_sample(
            cohort_dir, "Core1", mask_root=mask_root
        )
        loaded_vec, _ = load_region_annotations_for_sample(
            cohort_dir, "Core1", mask_root=mask_root
        )
        assert loaded_ann is not None and loaded_excl is not None and loaded_cmap is not None
        assert len(loaded_vec) == 5
        assert any(c["name"] == "Tumor" for c in loaded_cls)
    finally:
        _close_controller(ctrl, qapp)

    # Direct headless extract_cell_features verification (majority vote + unknown ID fallback)
    direct_ann = np.zeros((160, 160), dtype=np.uint8)
    direct_ann[20:40, 20:40] = 4  # Tumor
    direct_ann[100:120, 20:40] = 5  # Stroma
    direct_ann[12:28, 74:88] = 1  # Valid Tissue
    direct_ann[128:142, 144:158] = 99  # Unknown ID -> Region_99 fallback
    df_direct = extract_cell_features(
        nuc,
        img1,
        ["DAPI", "PanCK", "SMA"],
        cytoplasm_mask=cyto,
        annotated_region_mask=direct_ann,
        region_id_to_name={1: QC_CLASS_VALID, 4: "Tumor", 5: "Stroma"},
    )
    assert df_direct.set_index("ObjectNumber")["Annotated_Region"].to_dict() == {
        1: "Tumor",
        2: "Stroma",
        3: QC_CLASS_VALID,
        4: "Region_99",
    }

    # Phase B: Single-sample reload (ImageService) & Annotated_Region feature extraction
    ctrl_single = ViewerController()
    try:
        ctrl_single.state.markers = ["DAPI", "PanCK", "SMA"]
        ctrl_single.image_svc.on_load_directory(str(cohort_dir))
        _pump_until(
            qapp,
            lambda: (
                ctrl_single.state.raw_image is not None
                and len(ctrl_single._active_workers) == 0
                and "Core1" in ctrl_single.state.annotated_region_masks
            ),
        )
        qapp.processEvents()

        assert "Tumor" in ctrl_single.artifact_qc_panel.class_buttons
        assert "Stroma" in ctrl_single.artifact_qc_panel.class_buttons
        assert len(ctrl_single.state.artifact_annotations.get("Core1", [])) == 5

        ann_shapes_lyr = ctrl_single.viewer.layers["Artifact QC Annotations"]
        ann_reg_lyr = ctrl_single.viewer.layers["Annotated Regions Mask"]
        excl_lyr = ctrl_single.viewer.layers["Artifact Exclusion Mask"]
        assert ann_shapes_lyr.visible is False
        assert ann_reg_lyr.visible is False
        assert excl_lyr.visible is True

        # Clicking draw tool re-shows Artifact QC Annotations
        ctrl_single.artifact_qc_panel.btn_tool_polygon.click()
        qapp.processEvents()
        assert ann_shapes_lyr.visible is True

        ctrl_single.feature_panel.combo_active_mask.setCurrentText("CellSeg")
        ctrl_single._run_feature_extraction(["area"], ["mean"])
        _pump_until(
            qapp,
            lambda: (
                ctrl_single.state.features_df is not None
                and len(ctrl_single._active_workers) == 0
            ),
        )
        df_single = ctrl_single.state.features_df
        assert "Annotated_Region" in df_single.columns
        by_cid = df_single.set_index("ObjectNumber")["Annotated_Region"].to_dict()
        assert by_cid == {
            1: "Tumor",
            2: "Stroma",
            3: QC_CLASS_VALID,
            4: "Unannotated",
        }
    finally:
        _close_controller(ctrl_single, qapp)

    # Phase C: Multi-sample reload (MultiSampleService) & Annotated_Region cohort extraction
    ctrl_multi = ViewerController()
    try:
        ctrl_multi.state.image_dir = cohort_dir
        ctrl_multi.state.saved_masks_dir = mask_root
        ctrl_multi.state.markers = ["DAPI", "PanCK", "SMA"]
        ctrl_multi.state.file_map = {"Core1": p1, "Core2": p2}
        ctrl_multi.segmentation_panel.update_channel_dropdowns(ctrl_multi.state.markers)

        ctrl_multi.multi_sample_svc.add_samples_to_canvas(["Core1", "Core2"])
        _pump_until(
            qapp,
            lambda: (
                set(ctrl_multi.state.multi_sample_images.keys()) == {"Core1", "Core2"}
                and len(ctrl_multi._active_workers) == 0
            ),
        )
        qapp.processEvents()

        assert "Tumor" in ctrl_multi.artifact_qc_panel.class_buttons
        assert "Stroma" in ctrl_multi.artifact_qc_panel.class_buttons
        ann_shapes_multi = ctrl_multi.viewer.layers["Artifact QC Annotations"]
        assert ann_shapes_multi.visible is False
        for sn in ("Core1", "Core2"):
            assert ctrl_multi.viewer.layers[f"Annotated Regions Mask - {sn}"].visible is False
            assert ctrl_multi.viewer.layers[f"Artifact Exclusion Mask - {sn}"].visible is True

        ctrl_multi.artifact_qc_panel.btn_tool_lasso.click()
        qapp.processEvents()
        assert ann_shapes_multi.visible is True

        ctrl_multi.feature_panel.combo_active_mask.setCurrentText("CellSeg")
        ctrl_multi.feature_panel.sample_scope_bar.set_scope_mode(SCOPE_ALL)
        ctrl_multi._run_feature_extraction(["area"], ["mean"])
        _pump_until(
            qapp,
            lambda: (
                ctrl_multi.state.features_df is not None
                and len(ctrl_multi._active_workers) == 0
            ),
        )
        df_multi = ctrl_multi.state.features_df
        assert set(df_multi["Image"].unique()) == {"Core1", "Core2"}
        assert "Annotated_Region" in df_multi.columns
        for sn in ("Core1", "Core2"):
            sub = df_multi[df_multi["Image"] == sn].set_index("ObjectNumber")[
                "Annotated_Region"
            ].to_dict()
            assert sub == {
                1: "Tumor",
                2: "Stroma",
                3: QC_CLASS_VALID,
                4: "Unannotated",
            }
    finally:
        _close_controller(ctrl_multi, qapp)
