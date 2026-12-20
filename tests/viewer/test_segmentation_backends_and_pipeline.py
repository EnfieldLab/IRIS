"""Consolidated segmentation backends, pipeline execution, 3-mode StepWidget, Dask/ROI preview, and native parity tests."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import types
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import dask.array as da
import matplotlib.colors as mcolors
import numpy as np
import pytest
import tifffile
from qtpy.QtCore import QEventLoop, QTimer
from qtpy.QtWidgets import QMessageBox, QWidget
from scipy.ndimage import gaussian_filter

from iris_viewer.app.controller import ViewerController
from iris_viewer.app.services.batch_service import _detect_device
from iris_viewer.app.services.review_service import ReviewService
from iris_viewer.core.context import AppContext
from iris_viewer.core.layers import get_layer_base_name, get_layer_sample_name
from iris_viewer.core.state import ViewerAppState
from iris_viewer.engine.disagreement import compute_model_disagreement
from iris_viewer.engine.feature_extraction import extract_cell_features
from iris_viewer.engine.pipeline import (
    PipelineService,
    SegmentationSequence,
    SegmentationStep,
    _dilate_remaining_cytoplasm,
    _prepare_sequential_cytoplasm_inputs,
    crop_roi_and_segment_sync,
    execute_group_sync,
    iter_execute_sequence,
)
from iris_viewer.engine.segmentation import (
    _find_instanseg_cached_weights,
    diagnose_segmentation_backends,
    setup_segmentation_models,
)
from iris_viewer.engine.segmentation.base import (
    SegmentationBackend,
    configure_segmentation_env,
    reconcile_nuclear_and_cytoplasm_masks,
    resolve_segmentation_device,
)
from iris_viewer.engine.segmentation.cellpose_backend import (
    CellposeBackend,
    _select_v4_model,
)
from iris_viewer.engine.segmentation.cellsam_backend import CellSAMBackend
from iris_viewer.engine.segmentation.instanseg_backend import (
    _QUANTILE_LOCK,
    InstanSegBackend,
    _resolve_instanseg_model_and_target,
)
from iris_viewer.engine.segmentation.stardist_backend import (
    StardistBackend,
    _has_stardist_cext,
    _load_stardist_pretrained_safe,
    _prepare_tensorflow_and_keras_env,
)
from iris_viewer.io.exporters import export_disagreement_map, export_segmentation_mask
from iris_viewer.io.loaders import load_multichannel_tiff
from iris_viewer.widgets.image_control import ImageControlWidget
from iris_viewer.widgets.legend import ViewerLegendWidget
from iris_viewer.widgets.segmentation_panel import SegmentationPanelWidget
from iris_viewer.widgets.segmentation_pipeline_builder import (
    PipelineBuilderWidget,
    PipelineGroupWidget,
    StepWidget,
    get_supported_cellpose_models,
)
from iris_viewer.widgets.segmentation_studio_dialog import SegmentationStudioDialog

# Fixtures

def _make_image(c=2, h=64, w=64) -> np.ndarray:
    """Return a minimal (C, H, W) uint16 image."""
    return (np.random.rand(c, h, w) * 1000).astype(np.uint16)


def _nuclear_backend(n_cells: int = 5) -> MagicMock:
    """Mock backend that returns a nuclear mask with n_cells distinct labels."""
    mask = np.zeros((64, 64), dtype=np.int32)
    for i in range(n_cells):
        r, c = 5 + i * 10, 5 + i * 10
        mask[r:r + 8, c:c + 8] = i + 1
    backend = MagicMock()
    backend.name = "MockNuclear"
    backend.is_available.return_value = True
    backend.segment.return_value = {'nuclear': mask, 'cytoplasm': None}
    return backend


def _cytoplasm_backend(nuc_mask: np.ndarray) -> MagicMock:
    """Mock backend that returns a cytoplasm mask matching the nuclear one."""
    cyto = nuc_mask.copy()
    # Expand each cell label one pixel in each direction
    from scipy.ndimage import binary_dilation
    for lbl in np.unique(nuc_mask)[1:]:
        dil = binary_dilation(nuc_mask == lbl, iterations=2)
        cyto[dil & (cyto == 0)] = lbl
    backend = MagicMock()
    backend.name = "MockCyto"
    backend.is_available.return_value = True
    backend.segment.return_value = {'nuclear': cyto, 'cytoplasm': cyto}
    return backend


# execute_group_sync

class TestExecuteGroupSync:

    def test_execute_group_sync_nuclear_only_step(self):
        image = _make_image()
        nuc_b = _nuclear_backend(3)
        backends = {"MockNuclear": nuc_b}

        sequence = SegmentationSequence(steps=[
            SegmentationStep("MockNuclear", {"nuclear_channel": 0}, rule="Nuclear (Base)"),
        ])

        result = execute_group_sync("test", sequence, image, backends, device="cpu")

        assert result["nuclear"] is not None
        nuc_b.segment.assert_called_once()
        assert result["nuclear"].max() == 3

    def test_execute_group_sync_two_nuclear_steps_merge_labels(self):
        """Two Nuclear (Base) steps should merge masks without label collision."""
        image = _make_image()
        b1 = _nuclear_backend(3)
        b2 = _nuclear_backend(2)
        # Give b2 non-overlapping spatial positions
        mask2 = np.zeros((64, 64), dtype=np.int32)
        mask2[30:38, 30:38] = 1
        mask2[30:38, 50:58] = 2
        b2.segment.return_value = {'nuclear': mask2, 'cytoplasm': None}
        backends = {"Method1": b1, "Method2": b2}

        sequence = SegmentationSequence(steps=[
            SegmentationStep("Method1", {"nuclear_channel": 0}, rule="Nuclear (Base)"),
            SegmentationStep("Method2", {"nuclear_channel": 0}, rule="Nuclear (Base)"),
        ])

        result = execute_group_sync("merge_test", sequence, image, backends, device="cpu")

        nuc = result["nuclear"]
        unique_labels = set(np.unique(nuc)) - {0}
        assert len(unique_labels) == 5   # 3 from b1 + 2 from b2, no collision

    def test_execute_group_sync_cytoplasm_sequential_step(self):
        image = _make_image()
        nuc_b = _nuclear_backend(4)
        nuc_mask = nuc_b.segment.return_value['nuclear'].copy()
        cyto_b = _cytoplasm_backend(nuc_mask)
        backends = {"MockNuclear": nuc_b, "MockCyto": cyto_b}

        sequence = SegmentationSequence(steps=[
            SegmentationStep("MockNuclear", {"nuclear_channel": 0}, rule="Nuclear (Base)"),
            SegmentationStep("MockCyto", {"nuclear_channel": 0, "membrane_channels": [1]}, rule="Cytoplasm (Sequential)"),
        ])

        result = execute_group_sync("cyto_test", sequence, image, backends, device="cpu")

        assert result["nuclear"] is not None
        assert result["cytoplasm"] is not None

    def test_execute_group_sync_dilation_step(self):
        image = _make_image()
        nuc_b = _nuclear_backend(2)
        backends = {"MockNuclear": nuc_b}

        sequence = SegmentationSequence(steps=[
            SegmentationStep("MockNuclear", {"nuclear_channel": 0}, rule="Nuclear (Base)"),
            SegmentationStep("Dilation",    {"dilation_radius": 3},  rule="Cytoplasm (Dilate Remaining)"),
        ])

        result = execute_group_sync("dilate_test", sequence, image, backends, device="cpu")

        assert result["nuclear"] is not None
        cyto = result["cytoplasm"]
        assert cyto is not None
        # All nuclear-labelled pixels should appear in cytoplasm (or at least some)
        assert np.any(cyto > 0)

    def test_execute_group_sync_missing_backend_skips_step_gracefully(self):
        image = _make_image()

        sequence = SegmentationSequence(steps=[
            SegmentationStep("NonExistentBackend", {"nuclear_channel": 0}, rule="Nuclear (Base)"),
        ])

        # Must not raise
        result = execute_group_sync("skip_test", sequence, image, {}, device="cpu")
        assert result["nuclear"] is None

    def test_execute_group_sync_cytoplasm_without_nuclear_skips_gracefully(self):
        """Sequential cytoplasm step should be skipped when no nuclear base exists."""
        image = _make_image()
        cyto_b = _cytoplasm_backend(np.zeros((64, 64), dtype=np.int32))
        backends = {"MockCyto": cyto_b}

        sequence = SegmentationSequence(steps=[
            SegmentationStep("MockCyto", {"nuclear_channel": 0, "membrane_channels": []}, rule="Cytoplasm (Sequential)"),
        ])

        result = execute_group_sync("no_nuc_test", sequence, image, backends, device="cpu")
        assert result["cytoplasm"] is None

    def test_execute_group_sync_gpu_lock_is_acquired_and_released(self):
        """Verify execute_group_sync respects the provided threading.Lock."""
        image = _make_image()
        nuc_b = _nuclear_backend(1)
        backends = {"MockNuclear": nuc_b}

        lock = threading.Lock()
        acquired = []

        def segment_with_spy(*args, **kwargs):
            # Lock must be held during segment() when gpu_lock is provided
            acquired.append(not lock.acquire(blocking=False))  # True = lock was already held
            if not acquired[-1]:
                lock.release()  # We got it, release it
            return {'nuclear': np.zeros((64, 64), dtype=np.int32), 'cytoplasm': None}

        nuc_b.segment.side_effect = segment_with_spy

        sequence = SegmentationSequence(steps=[
            SegmentationStep("MockNuclear", {"nuclear_channel": 0}, rule="Nuclear (Base)"),
        ])
        execute_group_sync("lock_test", sequence, image, backends, device="cpu", gpu_lock=lock)
        # acquired[0] == True means the lock was HELD when segment() tried to acquire it
        # (which is what we want — execute_group_sync held it before calling segment)
        assert acquired == [True]
        assert lock.acquire(blocking=False) is True
        lock.release()


# PipelineService

class TestPipelineService:

    @patch("iris_viewer.engine.pipeline.get_available_backends")
    def test_pipeline_service_get_available_methods(self, mock_get):
        mock_backend = MagicMock()
        mock_backend.name = "Cellpose"
        mock_backend.is_available.return_value = True
        mock_get.return_value = [mock_backend]

        svc = PipelineService()
        methods = svc.get_available_methods()

        assert "Cellpose" in methods

    @patch("iris_viewer.engine.pipeline.get_available_backends")
    def test_pipeline_service_unavailable_backend_not_listed(self, mock_get):
        mock_backend = MagicMock()
        mock_backend.name = "StarDist"
        mock_backend.is_available.return_value = False
        mock_get.return_value = [mock_backend]

        svc = PipelineService()
        assert "StarDist" not in svc.get_available_methods()

    @patch("iris_viewer.engine.pipeline.get_available_backends")
    def test_pipeline_service_cancel_all_clears_workers(self, mock_get):
        mock_get.return_value = []
        svc = PipelineService()

        fake_worker = MagicMock()
        svc._active_workers.append(fake_worker)
        svc.cancel_all()

        fake_worker.quit.assert_called_once()
        assert svc._active_workers == []


class _DummyBackend(SegmentationBackend):
    name = "Dummy"
    supports_cytoplasm = False

    def is_available(self) -> bool:
        return True

    def get_default_params(self):
        return {}

    def segment(self, image, nuclear_channel, membrane_channel, diameter, device, expand_radius=0, **kwargs):
        return {"nuclear": np.zeros(image.shape[-2:], dtype=np.uint32), "cytoplasm": None}


def _wrap_nuc(mask: np.ndarray) -> dict:
    return {"nuclear": mask.astype(np.uint32), "cytoplasm": None}


class TestSegmentationBaseAndBackends:
    def test_preprocess_channel_smoothing_and_percentile_norm(self):
        backend = _DummyBackend()
        img = np.zeros((32, 32), dtype=np.uint16)
        img[16, 16] = 1000
        img[5:10, 5:10] = 500

        proc = backend._preprocess_channel(
            img, gaussian_sigma=1.0, norm_pmin=1.0, norm_pmax=99.0
        )
        assert proc.dtype == np.float32
        assert float(proc.min()) >= 0.0
        assert float(proc.max()) <= 1.0
        # Smoothing spreads peak into immediate neighbors
        assert proc[16, 17] > 0.0

        unnorm = backend._preprocess_channel(
            img, gaussian_sigma=0.0, norm_pmin=None, norm_pmax=None
        )
        assert unnorm.dtype == np.float32
        assert float(unnorm.max()) == pytest.approx(1000.0)

    def test_filter_mask_by_area_relabels_sequentially(self):
        backend = _DummyBackend()
        mask = np.zeros((30, 30), dtype=np.uint32)
        mask[1:3, 1:3] = 1  # 4 px (too small)
        mask[5:10, 5:10] = 4  # 25 px (keep -> 1)
        mask[12:18, 12:18] = 7  # 36 px (keep -> 2)
        mask[18:30, 18:30] = 9  # 144 px (too large)

        filtered = backend._filter_mask_by_area(mask, min_area=10, max_area=50)
        assert filtered is not None
        assert filtered.dtype == np.uint32
        assert set(np.unique(filtered).tolist()) == {0, 1, 2}
        assert np.count_nonzero(filtered == 1) == 25
        assert np.count_nonzero(filtered == 2) == 36
        assert backend._filter_mask_by_area(None, min_area=10) is None

    def test_watershed_vs_distance_cytoplasm_expansion(self):
        backend = _DummyBackend()
        nuc = np.zeros((40, 60), dtype=np.uint32)
        nuc[18:22, 13:17] = 1
        nuc[18:22, 43:47] = 2  # Midpoint x = 30

        dist_mask = backend._expand_nuclear_to_cytoplasm(nuc, expand_radius=20, mode="distance")
        # Boundary under Euclidean distance sits symmetrically at x=30
        assert dist_mask[20, 28] == 1
        assert dist_mask[20, 31] == 2

        # Fallback to distance when membrane_image is None
        ws_fallback = backend._expand_nuclear_to_cytoplasm(
            nuc, expand_radius=20, mode="watershed", membrane_image=None
        )
        np.testing.assert_array_equal(dist_mask, ws_fallback)

        # Membrane/cytoplasm channel with dark cleft at x=23..25 shifts watershed boundary
        mem_img = np.zeros((40, 60), dtype=np.float32)
        mem_img[10:30, 8:23] = 100.0  # Cell 1 domain
        mem_img[10:30, 25:52] = 100.0  # Cell 2 domain extending left of x=30

        ws_mask = backend._expand_nuclear_to_cytoplasm(
            nuc, expand_radius=20, mode="watershed", membrane_image=mem_img
        )
        assert not np.array_equal(ws_mask, dist_mask)
        # Pixel at (20, 28) is inside cell 2's bright domain so watershed assigns it to label 2
        assert ws_mask[20, 28] == 2

    def test_backend_default_params_and_mocked_wiring(self, monkeypatch):
        cp = CellposeBackend()
        cp_defaults = cp.get_default_params()
        for key in (
            "model_type",
            "diameter",
            "flow_threshold",
            "cellprob_threshold",
            "tile_overlap",
            "gaussian_sigma",
            "norm_pmin",
            "norm_pmax",
            "min_cell_area",
            "max_cell_area",
            "expand_radius",
            "expansion_mode",
        ):
            assert key in cp_defaults

        sd = StardistBackend()
        sd_defaults = sd.get_default_params()
        for key in (
            "model_name",
            "prob_thresh",
            "nms_thresh",
            "normalize_input",
            "norm_pmin",
            "norm_pmax",
            "gaussian_sigma",
            "min_cell_area",
            "max_cell_area",
            "expand_radius",
            "expansion_mode",
        ):
            assert key in sd_defaults

        ins = InstanSegBackend()
        ins_defaults = ins.get_default_params()
        for key in (
            "model_name",
            "pixel_size",
            "resolve_cell_and_nucleus",
            "cleanup_fragments",
            "gaussian_sigma",
            "norm_pmin",
            "norm_pmax",
            "min_cell_area",
            "max_cell_area",
            "expand_radius",
            "expansion_mode",
        ):
            assert key in ins_defaults

        cs = CellSAMBackend()
        cs_defaults = cs.get_default_params()
        for key in (
            "token",
            "bbox_threshold",
            "use_all_channels",
            "gaussian_sigma",
            "norm_pmin",
            "norm_pmax",
            "min_cell_area",
            "max_cell_area",
            "expand_radius",
            "expansion_mode",
        ):
            assert key in cs_defaults

        # Mocked Cellpose nuclei + expansion + area filter execution
        fake_cp_masks = np.zeros((32, 32), dtype=np.int32)
        fake_cp_masks[2:4, 2:4] = 1  # 4px filtered out
        fake_cp_masks[10:20, 10:20] = 2  # 100px kept -> 1

        mock_cp_model = MagicMock()
        mock_cp_model.eval.return_value = (fake_cp_masks, None, None, None)

        def _fake_eval(self, x, channel_axis=None, **kw):
            return None

        fake_models_mod = types.ModuleType("cellpose.models")
        fake_models_mod.CellposeModel = MagicMock(return_value=mock_cp_model)
        fake_models_mod.CellposeModel.eval = _fake_eval
        fake_cp_pkg = types.ModuleType("cellpose")
        fake_cp_pkg.models = fake_models_mod
        fake_torch = types.ModuleType("torch")
        fake_torch.device = lambda name: name

        img = np.random.randint(0, 255, (2, 32, 32), dtype=np.uint8)
        with monkeypatch.context() as mp:
            mp.setitem(sys.modules, "torch", fake_torch)
            mp.setitem(sys.modules, "cellpose", fake_cp_pkg)
            mp.setitem(sys.modules, "cellpose.models", fake_models_mod)
            res_cp = cp.segment(
                img,
                nuclear_channel=0,
                membrane_channel=1,
                diameter=20.0,
                device="cpu",
                expand_radius=3,
                model_type="nuclei",
                flow_threshold=0.6,
                cellprob_threshold=0.2,
                tile_overlap=0.25,
                min_cell_area=10,
                expansion_mode="distance",
            )
        assert set(np.unique(res_cp["nuclear"]).tolist()) == {0, 1}
        assert res_cp["cytoplasm"] is not None
        assert np.count_nonzero(res_cp["cytoplasm"] == 1) > 100
        _, eval_kw = mock_cp_model.eval.call_args
        assert eval_kw["flow_threshold"] == pytest.approx(0.6)
        assert eval_kw["cellprob_threshold"] == pytest.approx(0.2)
        assert eval_kw["tile_overlap"] == pytest.approx(0.25)

        # Mocked StarDist parameter & watershed wiring
        mock_sd_model = MagicMock()
        mock_sd_model.predict_instances.return_value = (fake_cp_masks, {})
        fake_sd_models = types.ModuleType("stardist.models")
        fake_sd_models.StarDist2D = MagicMock()
        fake_sd_models.StarDist2D.from_pretrained.return_value = mock_sd_model
        fake_sd_pkg = types.ModuleType("stardist")
        fake_sd_pkg.models = fake_sd_models

        with monkeypatch.context() as mp:
            mp.setitem(sys.modules, "stardist", fake_sd_pkg)
            mp.setitem(sys.modules, "stardist.models", fake_sd_models)
            res_sd = sd.segment(
                img,
                nuclear_channel=0,
                membrane_channel=1,
                diameter=None,
                device="cpu",
                expand_radius=3,
                prob_thresh=0.65,
                nms_thresh=0.35,
                normalize_input=False,
                gaussian_sigma=1.0,
                min_cell_area=10,
                expansion_mode="watershed",
            )
        assert set(np.unique(res_sd["nuclear"]).tolist()) == {0, 1}
        assert res_sd["cytoplasm"] is not None
        _, sd_kw = mock_sd_model.predict_instances.call_args
        assert sd_kw["prob_thresh"] == pytest.approx(0.65)
        assert sd_kw["nms_thresh"] == pytest.approx(0.35)

        # Mocked InstanSeg parameter wiring
        fake_is_out = np.stack([fake_cp_masks, fake_cp_masks], axis=0)
        mock_is_instance = MagicMock()
        mock_is_instance.eval_medium_image.return_value = (fake_is_out,)
        fake_is_pkg = types.ModuleType("instanseg")
        fake_is_pkg.InstanSeg = MagicMock(return_value=mock_is_instance)

        fake_torch_is = types.ModuleType("torch")
        fake_torch_is.quantile = MagicMock()
        fake_torch_is.Tensor = type("FakeTensor", (), {})
        fake_torch_is.from_numpy = lambda arr: MagicMock(
            unsqueeze=lambda dim: arr[np.newaxis, ...]
        )

        with monkeypatch.context() as mp:
            mp.setitem(sys.modules, "torch", fake_torch_is)
            mp.setitem(sys.modules, "instanseg", fake_is_pkg)
            res_is = ins.segment(
                img,
                nuclear_channel=0,
                membrane_channel=1,
                diameter=None,
                device="cpu",
                pixel_size=0.4,
                resolve_cell_and_nucleus=False,
                cleanup_fragments=False,
                min_cell_area=10,
            )
        assert set(np.unique(res_is["nuclear"]).tolist()) == {0, 1}
        assert set(np.unique(res_is["cytoplasm"]).tolist()) == {0, 1}
        _, is_kw = mock_is_instance.eval_medium_image.call_args
        assert is_kw["pixel_size"] == pytest.approx(0.4)
        assert is_kw["resolve_cell_and_nucleus"] is False
        assert is_kw["cleanup_fragments"] is False

        # Mocked CellSAM bbox_threshold & use_all_channels wiring
        mock_cellsam_mod = types.ModuleType("cellSAM")
        mock_model_obj = MagicMock()
        mock_model_obj.to.return_value = mock_model_obj
        mock_cellsam_mod.get_model = MagicMock(return_value=mock_model_obj)
        mock_cellsam_mod.segment_cellular_image = MagicMock(
            return_value=(fake_cp_masks, None, None)
        )
        with monkeypatch.context() as mp:
            mp.setitem(sys.modules, "cellSAM", mock_cellsam_mod)
            res_cs = cs.segment(
                img,
                nuclear_channel=0,
                membrane_channel=None,
                diameter=None,
                device="cpu",
                bbox_threshold=0.55,
                use_all_channels=True,
                min_cell_area=10,
            )
        assert set(np.unique(res_cs["nuclear"]).tolist()) == {0, 1}
        _, cs_kw = mock_cellsam_mod.segment_cellular_image.call_args
        assert cs_kw["bbox_threshold"] == pytest.approx(0.55)


class TestROIPreviewAndMultiCompartmentFeatures:
    def test_crop_roi_and_segment_sync_clamping_and_2d(self):
        image_3d = np.arange(2 * 40 * 50, dtype=np.float32).reshape(2, 40, 50)
        image_2d = image_3d[0]

        def _seg_fn(image, **kwargs):
            h, w = image.shape[-2:]
            m = np.zeros((h, w), dtype=np.uint32)
            m[1:h - 1, 1:w - 1] = 1
            return {"nuclear": m, "cytoplasm": None}

        mock_backend = MagicMock()
        mock_backend.segment.side_effect = _seg_fn
        backends = {"MockSeg": mock_backend}
        seq = SegmentationSequence(
            steps=[SegmentationStep("MockSeg", {"nuclear_channel": 0}, rule="Nuclear (Base)")]
        )

        # Negative and out-of-bounds bbox should clamp cleanly to (0, 10, 25, 50) -> 25x40
        res_3d = crop_roi_and_segment_sync(
            seq, image_3d, (-5, 10, 25, 999), backends, device="cpu"
        )
        assert res_3d["nuclear"].shape == (25, 40)

        res_2d = crop_roi_and_segment_sync(
            seq, image_2d, (5, 5, 20, 30), backends, device="cpu"
        )
        assert res_2d["nuclear"].shape == (15, 25)

        empty_res = crop_roi_and_segment_sync(
            seq, image_2d, (100, 100, 120, 120), backends, device="cpu"
        )
        assert empty_res == {"nuclear": None, "cytoplasm": None}

    def test_pipeline_service_execute_roi_preview_lazy_worker(self):
        class _FakeSig:
            def __init__(self):
                self._fns = []

            def connect(self, fn):
                self._fns.append(fn)

            def emit(self, *args):
                for fn in self._fns:
                    fn(*args)

        class _FakeWorker:
            def __init__(self, fn):
                self._fn = fn
                self.returned = _FakeSig()
                self.finished = _FakeSig()
                self.errored = _FakeSig()

            def start(self):
                try:
                    out = self._fn()
                    self.returned.emit(out)
                except Exception as exc:
                    self.errored.emit(exc)
                finally:
                    self.finished.emit()

        def _fake_thread_worker(fn=None, **kwargs):
            def _wrap(f):
                return lambda: _FakeWorker(f)

            return _wrap(fn) if fn is not None else _wrap

        mock_backend = MagicMock()
        mock_backend.name = "MockSeg"
        mock_backend.is_available.return_value = True
        mock_backend.segment.side_effect = lambda image, **kw: {
            "nuclear": np.ones(image.shape[-2:], dtype=np.uint32),
            "cytoplasm": None,
        }

        with patch("iris_viewer.engine.pipeline.get_available_backends", return_value=[mock_backend]):
            svc = PipelineService()

        seq = SegmentationSequence(
            steps=[SegmentationStep("MockSeg", {"nuclear_channel": 0}, rule="Nuclear (Base)")]
        )
        img = np.zeros((2, 30, 30), dtype=np.float32)
        captured = []
        errors = []

        with patch("napari.qt.thread_worker", _fake_thread_worker):
            svc.execute_roi_preview(
                "Pipeline 1",
                seq,
                img,
                (-2, 5, 18, 25),
                on_complete=lambda grp, bbox, res: captured.append((grp, bbox, res)),
                on_error=lambda grp, msg: errors.append((grp, msg)),
            )

        assert errors == []
        assert len(captured) == 1
        grp, bbox, res = captured[0]
        assert grp == "Pipeline 1"
        assert bbox == (0, 5, 18, 25)
        assert res["nuclear"].shape == (18, 20)
        assert svc._active_workers == []

    def test_extract_cell_features_backward_compat_and_compartments(self):
        nuc = np.zeros((32, 32), dtype=np.uint32)
        nuc[12:16, 12:16] = 1  # 4x4 = 16 px

        cyto = np.zeros((32, 32), dtype=np.uint32)
        cyto[10:18, 10:18] = 1  # 8x8 = 64 px -> cyto ring = 48 px

        raw = np.zeros((2, 32, 32), dtype=np.float32)
        raw[0, 10:18, 10:18] = 20.0
        raw[0, 12:16, 12:16] = 100.0  # DAPI high in nucleus
        raw[1, 10:18, 10:18] = 50.0  # Membrane marker on whole cell

        # 1. Backward compatible mode (no extra compartment columns)
        df_legacy = extract_cell_features(nuc, raw, markers=["DAPI", "CD3"])
        assert "cyto_area" not in df_legacy.columns
        assert "DAPI_nuc_mean" not in df_legacy.columns
        assert float(df_legacy.loc[0, "DAPI_mean"]) == pytest.approx(100.0)

        # 2. Full multi-compartment extraction
        df_comp = extract_cell_features(
            nuc,
            raw,
            markers=["DAPI", "CD3"],
            cytoplasm_mask=cyto,
            compartments=["whole_cell", "nuclear", "cytoplasm", "membrane", "nc_ratio"],
        )
        assert float(df_comp.loc[0, "area"]) == pytest.approx(64.0)
        assert float(df_comp.loc[0, "cyto_area"]) == pytest.approx(48.0)
        assert float(df_comp.loc[0, "nc_area_ratio"]) == pytest.approx(16.0 / (48.0 + 1e-6))
        assert float(df_comp.loc[0, "DAPI_nuc_mean"]) == pytest.approx(100.0)
        assert float(df_comp.loc[0, "DAPI_cyto_mean"]) == pytest.approx(20.0)
        assert float(df_comp.loc[0, "DAPI_mem_mean"]) == pytest.approx(20.0)
        assert float(df_comp.loc[0, "CD3_mem_mean"]) == pytest.approx(50.0)
        assert float(df_comp.loc[0, "DAPI_nc_ratio"]) == pytest.approx(100.0 / (20.0 + 1e-6))

        # 3. Omitting whole_cell suppresses duplicate base {marker}_{stat} columns
        df_no_whole = extract_cell_features(
            nuc,
            raw,
            markers=["DAPI"],
            cytoplasm_mask=cyto,
            compartments=["nuclear", "cytoplasm"],
        )
        assert "DAPI_mean" not in df_no_whole.columns
        assert float(df_no_whole.loc[0, "DAPI_nuc_mean"]) == pytest.approx(100.0)
        assert float(df_no_whole.loc[0, "DAPI_cyto_mean"]) == pytest.approx(20.0)

        # 4. Empty compartments=[] disables multi_compartment and emits base stats only
        df_empty_comp = extract_cell_features(
            nuc,
            raw,
            markers=["DAPI"],
            cytoplasm_mask=cyto,
            compartments=[],
        )
        assert "cyto_area" not in df_empty_comp.columns
        assert "DAPI_nuc_mean" not in df_empty_comp.columns
        assert float(df_empty_comp.loc[0, "DAPI_mean"]) == pytest.approx(100.0)

        # 5. Whole-cell-only (nuclear all zero + populated cytoplasm) returns non-empty features
        empty_nuc = np.zeros_like(nuc)
        df_wc_only = extract_cell_features(
            empty_nuc,
            raw,
            markers=["DAPI", "CD3"],
            cytoplasm_mask=cyto,
            compartments=["whole_cell", "nuclear", "cytoplasm"],
        )
        assert len(df_wc_only) == 1
        assert float(df_wc_only.loc[0, "area"]) == pytest.approx(64.0)
        assert float(df_wc_only.loc[0, "CD3_mean"]) == pytest.approx(50.0)


class TestHeadlessAndExporters:
    def test_headless_engine_import_without_napari(self):
        import iris_viewer.engine as eng
        import iris_viewer.engine.disagreement as dis
        import iris_viewer.engine.feature_extraction as fe
        import iris_viewer.engine.pipeline as pip
        import iris_viewer.engine.segmentation as seg
        import iris_viewer.io as io_mod

        assert hasattr(eng, "compute_model_disagreement")
        assert hasattr(eng, "crop_roi_and_segment_sync")
        assert hasattr(io_mod, "export_segmentation_mask")
        assert hasattr(io_mod, "export_disagreement_map")
        assert not hasattr(io_mod, "export_consensus_mask")
        assert hasattr(dis, "DisagreementReport")
        assert hasattr(pip, "PipelineService")
        assert hasattr(fe, "extract_cell_features")
        assert hasattr(seg, "SegmentationBackend")

    def test_exporters_segmentation_and_disagreement_maps(self, tmp_path: Path):
        nuc = np.array([[0, 1], [2, 0]], dtype=np.uint32)
        cyto = np.array([[1, 1], [2, 2]], dtype=np.uint32)
        dmap = np.array([[0.0, 0.5], [0.9, 0.2]], dtype=np.float32)

        seg_tiff = tmp_path / "mask.tiff"
        export_segmentation_mask(seg_tiff, nuc, cyto)
        loaded_seg = tifffile.imread(str(seg_tiff))
        assert loaded_seg.shape == (2, 2, 2)
        np.testing.assert_array_equal(loaded_seg[0], nuc)
        np.testing.assert_array_equal(loaded_seg[1], cyto)

        seg_npy = tmp_path / "mask.npy"
        export_segmentation_mask(seg_npy, nuc)
        np.testing.assert_array_equal(np.load(str(seg_npy)), nuc)

        dis_tiff = tmp_path / "disagreement.tiff"
        export_disagreement_map(dis_tiff, dmap)
        loaded_dis = tifffile.imread(str(dis_tiff))
        np.testing.assert_allclose(loaded_dis, dmap, atol=1e-6)

        dis_npz = tmp_path / "disagreement.npz"
        export_disagreement_map(dis_npz, dmap)
        loaded_npz = np.load(str(dis_npz))
        np.testing.assert_allclose(loaded_npz["disagreement"], dmap, atol=1e-6)

        with pytest.raises(ValueError, match="mismatch"):
            export_segmentation_mask(tmp_path / "bad.tiff", nuc, np.zeros((3, 3), dtype=np.uint32))


def _load_real_or_synthetic_crop(real_image_path: Path) -> np.ndarray:
    """Load a 2x256x256 (DAPI, CK) read-only crop when present, else synthetic."""
    if real_image_path.is_file():
        with tifffile.TiffFile(str(real_image_path)) as tif:
            nuc = np.asarray(tif.pages[0].asarray()[4352:4608, 2176:2432])
            mem = np.asarray(tif.pages[15].asarray()[4352:4608, 2176:2432])
        return np.stack([nuc, mem], axis=0)

    h, w = 192, 192
    rng = np.random.default_rng(42)
    nuc_disks = np.zeros((h, w), dtype=np.float32)
    nuc_peaks = np.zeros((h, w), dtype=np.float32)
    mem_rings = np.zeros((h, w), dtype=np.float32)
    yy, xx = np.ogrid[:h, :w]
    centers = [(cy, cx) for cy in (40, 96, 152) for cx in (40, 96, 152)]
    for idx, (cy, cx) in enumerate(centers):
        d2 = (yy - cy) ** 2 + (xx - cx) ** 2
        nuc_disks[d2 <= 64] = 1900.0 + 90.0 * (idx % 3)
        if idx in (1, 4):
            # Realistic bright sub-nuclear peaks (<0.2% of pixels) so p99.8 < max
            nuc_peaks += 1100.0 * np.exp(-d2 / (2.0 * 1.4**2))
        mem_rings += 1600.0 * np.exp(-((np.sqrt(d2) - 10.5) ** 2) / (2.0 * 2.4**2))

    nuc_f = rng.normal(18.0, 4.0, size=(h, w)).clip(4.0, 40.0)
    nuc_f += gaussian_filter(nuc_disks, sigma=1.8) + nuc_peaks
    mem_f = rng.normal(16.0, 4.0, size=(h, w)).clip(4.0, 40.0) + mem_rings
    return np.stack(
        [
            np.clip(np.rint(nuc_f), 0, 65535).astype(np.uint16),
            np.clip(np.rint(mem_f), 0, 65535).astype(np.uint16),
        ],
        axis=0,
    )


@pytest.fixture
def dummy_image():
    # Create a small dummy image: 3 channels, 128x128
    # Using uint8 for broad compatibility
    return np.random.randint(0, 255, (3, 128, 128), dtype=np.uint8)


@pytest.fixture(scope="module")
def parity_crop(iris_test_dir: Path):
    real_image_path = iris_test_dir / "A1_OnetoManyCytoNooverlap" / "A1_r1c3_ALL_NM_image.tiff"
    return _load_real_or_synthetic_crop(real_image_path)


@pytest.mark.slow_regression
def test_cellpose_backend(dummy_image):
    backend = CellposeBackend()
    if not backend.is_available():
        pytest.skip("Cellpose not installed")

    res = backend.segment(
        image=dummy_image,
        nuclear_channel=0,
        membrane_channel=1,
        diameter=30.0,
        device="cpu",
        model_type="cpsam_v2",
    )
    assert "nuclear" in res
    assert res["nuclear"].shape == (128, 128)


@pytest.mark.slow_regression
def test_stardist_backend(dummy_image):
    backend = StardistBackend()
    if not backend.is_available():
        pytest.skip("StarDist not installed")

    res = backend.segment(
        image=dummy_image,
        nuclear_channel=0,
        membrane_channel=None,
        diameter=None,
        device="cpu",
        model_name="2D_versatile_fluo",
    )
    assert "nuclear" in res
    assert res["nuclear"].shape == (128, 128)


@pytest.mark.slow_regression
def test_instanseg_backend(dummy_image):
    backend = InstanSegBackend()
    if not backend.is_available():
        pytest.skip("InstanSeg not installed")

    res = backend.segment(
        image=dummy_image,
        nuclear_channel=0,
        membrane_channel=1,
        diameter=None,
        device="cpu",
        model_name="fluorescence_nuclei_and_cells",
    )
    assert "nuclear" in res
    assert res["nuclear"].shape == (128, 128)


@pytest.mark.slow_regression
def test_cellsam_backend(dummy_image):
    backend = CellSAMBackend()
    if not backend.is_available():
        pytest.skip("CellSAM not installed")

    try:
        res = backend.segment(
            image=dummy_image,
            nuclear_channel=0,
            membrane_channel=None,
            diameter=None,
            device="cpu",
        )
        assert "nuclear" in res
        assert res["nuclear"].shape == (128, 128)
    except ValueError as e:
        if "DEEPCELL_ACCESS_TOKEN" in str(e):
            pytest.skip("Skipped CellSAM test: DEEPCELL_ACCESS_TOKEN not set.")
        else:
            raise


@pytest.mark.slow_regression
def test_cellpose_native_upstream_parity(parity_crop):
    """CellposeBackend matches direct CellposeModel.eval bit-for-bit on default params."""
    backend = CellposeBackend()
    if not backend.is_available():
        pytest.skip("Cellpose not installed")

    defaults = backend.get_default_params()
    assert defaults["min_size"] == 15
    assert defaults["pre_normalize_clip"] is False

    import torch
    from cellpose import models as cp_models

    model_dir = getattr(cp_models, "MODEL_DIR", None)
    resolved_model_dir = (
        Path(os.path.expanduser(str(model_dir))).resolve()
        if model_dir is not None
        else None
    )
    candidate_dirs: List[Path] = []
    seen_dirs: set[Path] = set()
    for raw_dir in (
        os.environ.get("CELLPOSE_LOCAL_MODELS_PATH"),
        model_dir,
        Path.home() / ".cellpose" / "models",
    ):
        if raw_dir:
            cand_dir = Path(os.path.expanduser(str(raw_dir)))
            resolved_cand = cand_dir.resolve()
            if resolved_cand not in seen_dirs:
                seen_dirs.add(resolved_cand)
                candidate_dirs.append(cand_dir)

    model_name: str | None = None
    for candidate in ("cpsam_v2", "cpsam"):
        for cand_dir in candidate_dirs:
            cand_path = cand_dir / candidate
            if cand_path.exists():
                if (
                    resolved_model_dir is not None
                    and cand_dir.resolve() == resolved_model_dir
                ):
                    model_name = candidate
                else:
                    model_name = str(cand_path)
                break
        if model_name is not None:
            break
    if model_name is None:
        model_name = "cpsam_v2"

    dev_str = resolve_segmentation_device()
    use_gpu = dev_str in ("cuda", "mps")
    t_dev = torch.device(dev_str)

    native_model = cp_models.CellposeModel(
        gpu=use_gpu, device=t_dev, pretrained_model=model_name
    )
    nat_nuc, _, _ = native_model.eval(parity_crop[0], min_size=15)
    nat_wc, _, _ = native_model.eval(
        np.stack([parity_crop[1], parity_crop[0]], axis=0),
        channel_axis=0,
        min_size=15,
    )

    be_nuc = backend.segment(
        parity_crop,
        nuclear_channel=0,
        membrane_channel=None,
        device=dev_str,
        model_type=model_name,
    )
    be_wc = backend.segment(
        parity_crop,
        nuclear_channel=0,
        membrane_channel=1,
        device=dev_str,
        model_type=model_name,
        skip_nuclear=True,
    )
    be_dual = backend.segment(
        parity_crop,
        nuclear_channel=0,
        membrane_channel=1,
        device=dev_str,
        model_type=model_name,
    )

    np.testing.assert_array_equal(nat_nuc.astype(np.uint32), be_nuc["nuclear"])
    np.testing.assert_array_equal(nat_wc.astype(np.uint32), be_wc["cytoplasm"])
    nuc_ids = set(np.unique(be_dual["nuclear"]).tolist()) - {0}
    cyto_ids = set(np.unique(be_dual["cytoplasm"]).tolist()) - {0}
    assert len(nuc_ids) > 0
    assert cyto_ids <= nuc_ids


@pytest.mark.slow_regression
def test_stardist_native_upstream_parity(parity_crop, tmp_path):
    """StardistBackend matches csbdeep.normalize(clip=False) + StarDist2D defaults."""
    backend = StardistBackend()
    if not backend.is_available():
        pytest.skip("StarDist not installed")

    defaults = backend.get_default_params()
    assert defaults["use_model_default_thresholds"] is True
    assert defaults["pre_normalize_clip"] is False

    configure_segmentation_env()
    input_path = tmp_path / "parity_nuc.npy"
    norm_path = tmp_path / "nat_norm.npy"
    labels_path = tmp_path / "nat_labels.npy"
    np.save(input_path, np.asarray(parity_crop[0]), allow_pickle=False)

    upstream_script = "\n".join(
        [
            "import os, shutil, sys",
            "from pathlib import Path",
            "import numpy as np",
            "os.environ.setdefault('TF_FORCE_GPU_ALLOW_GROWTH', 'true')",
            "os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')",
            "if os.environ.get('KERAS_BACKEND', '').strip().lower() in ('torch', 'jax'):",
            "    os.environ['KERAS_BACKEND'] = 'tensorflow'",
            "from csbdeep.utils import normalize as csb_normalize",
            "from stardist.models import StarDist2D",
            "img = np.load(sys.argv[1], allow_pickle=False)",
            "nat_norm = csb_normalize(img, 1.0, 99.8, clip=False)",
            "try:",
            "    native_model = StarDist2D.from_pretrained('2D_versatile_fluo')",
            "except OSError:",
            "    kh = Path(os.path.expanduser(os.environ.get('KERAS_HOME', '').strip() or str(Path.home() / '.keras')))",
            "    base_dir = kh / 'models' / 'StarDist2D' / '2D_versatile_fluo'",
            "    extracted = base_dir / '2D_versatile_fluo_extracted'",
            "    target = base_dir / '2D_versatile_fluo'",
            "    if extracted.is_dir() and (extracted / 'config.json').is_file():",
            "        shutil.copytree(extracted, target, dirs_exist_ok=True)",
            "        native_model = StarDist2D(None, name=target.name, basedir=str(target.parent))",
            "    else:",
            "        raise",
            "nat_labels, _ = native_model.predict_instances(nat_norm, show_tile_progress=False)",
            "np.save(sys.argv[2], np.asarray(nat_norm), allow_pickle=False)",
            "np.save(sys.argv[3], np.asarray(nat_labels), allow_pickle=False)",
        ]
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            upstream_script,
            str(input_path),
            str(norm_path),
            str(labels_path),
        ],
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    nat_norm = np.load(norm_path, allow_pickle=False)
    nat_labels = np.load(labels_path, allow_pickle=False)

    be_norm = backend._preprocess_channel(
        parity_crop[0],
        gaussian_sigma=0.0,
        norm_pmin=1.0,
        norm_pmax=99.8,
        clip=False,
    )
    np.testing.assert_allclose(be_norm, nat_norm, atol=1e-6)
    assert float(be_norm.max()) > 1.0

    be_res = backend.segment(
        parity_crop,
        nuclear_channel=0,
        membrane_channel=None,
        device="cpu",
    )
    assert int(be_res["nuclear"].max()) > 0
    np.testing.assert_array_equal(nat_labels.astype(np.uint32), be_res["nuclear"])
    assert "tensorflow" not in sys.modules
    assert "stardist" not in sys.modules


@pytest.mark.slow_regression
def test_instanseg_native_upstream_parity(parity_crop):
    """InstanSegBackend matches native InstanSeg.eval_small_image with pixel_size=None."""
    backend = InstanSegBackend()
    if not backend.is_available():
        pytest.skip("InstanSeg not installed")

    defaults = backend.get_default_params()
    assert defaults["pixel_size"] is None
    assert defaults["pre_normalize_clip"] is False
    assert defaults["norm_pmin"] == pytest.approx(0.1)
    assert defaults["norm_pmax"] == pytest.approx(99.9)

    import torch
    from instanseg import InstanSeg

    native_model = InstanSeg("fluorescence_nuclei_and_cells", device="cpu", verbosity=0)
    nat_nuc = (
        native_model.eval_small_image(
            torch.from_numpy(parity_crop[:1].astype(np.float32)).unsqueeze(0),
            pixel_size=None,
            normalise=True,
            target="nuclei",
        )[0]
        .cpu()
        .numpy()[0, 0]
    )
    nat_all = (
        native_model.eval_small_image(
            torch.from_numpy(parity_crop.astype(np.float32)).unsqueeze(0),
            pixel_size=None,
            normalise=True,
            target="all_outputs",
        )[0]
        .cpu()
        .numpy()[0]
    )

    be_nuc = backend.segment(
        parity_crop[:1],
        nuclear_channel=0,
        membrane_channel=None,
        device="cpu",
        model_name="fluorescence_nuclei",
    )
    be_dual = backend.segment(
        parity_crop,
        nuclear_channel=0,
        membrane_channel=1,
        device="cpu",
    )

    assert int(be_nuc["nuclear"].max()) > 0
    np.testing.assert_array_equal(nat_nuc.astype(np.uint32), be_nuc["nuclear"])

    rec_nuc, rec_cyto = reconcile_nuclear_and_cytoplasm_masks(nat_all[0], nat_all[1])
    np.testing.assert_array_equal(rec_nuc, be_dual["nuclear"])
    np.testing.assert_array_equal(rec_cyto, be_dual["cytoplasm"])
    assert (set(np.unique(be_dual["cytoplasm"]).tolist()) - {0}) <= (
        set(np.unique(be_dual["nuclear"]).tolist()) - {0}
    )


@pytest.mark.slow_regression
def test_sequential_nuclear_to_cytoplasm_reconciliation_real_backends(parity_crop):
    """Sequential StarDist (Nuclear) -> InstanSeg (Cytoplasm) enforces nuclear reconciliation."""
    sd = StardistBackend()
    ins = InstanSegBackend()
    if not (sd.is_available() and ins.is_available()):
        pytest.skip("StarDist and InstanSeg are required for sequential reconciliation test")

    backends = {"StarDist": sd, "InstanSeg": ins}
    steps = [
        SegmentationStep(
            "StarDist",
            {"nuclear_channel": 0, **sd.get_default_params()},
            rule="Nuclear (Base)",
        ),
        SegmentationStep(
            "InstanSeg",
            {"nuclear_channel": 0, "membrane_channels": [1], **ins.get_default_params()},
            rule="Cytoplasm (Sequential)",
        ),
    ]

    res_partial = execute_group_sync(
        "SeqPartial",
        SegmentationSequence(steps=steps, auto_complete_cytoplasm=False),
        parity_crop,
        backends,
        device="cpu",
    )
    p_nuc_ids = set(np.unique(res_partial["nuclear"]).tolist()) - {0}
    p_cyto_ids = set(np.unique(res_partial["cytoplasm"]).tolist()) - {0}
    assert len(p_nuc_ids) > 0
    assert len(p_cyto_ids) > 0
    assert p_cyto_ids <= p_nuc_ids

    res_complete = execute_group_sync(
        "SeqComplete",
        SegmentationSequence(
            steps=steps,
            auto_complete_cytoplasm=True,
            fallback_dilation_radius=6,
            fallback_dilation_mode="watershed",
            fallback_membrane_channels=[1],
        ),
        parity_crop,
        backends,
        device="cpu",
    )
    c_nuc = res_complete["nuclear"]
    c_cyto = res_complete["cytoplasm"]
    assert c_nuc is not None and c_cyto is not None
    assert c_nuc.dtype == np.uint32 and c_cyto.dtype == np.uint32
    c_nuc_ids = set(np.unique(c_nuc).tolist()) - {0}
    c_cyto_ids = set(np.unique(c_cyto).tolist()) - {0}
    assert c_nuc_ids == p_nuc_ids
    assert c_cyto_ids == c_nuc_ids
    assert np.all(c_cyto[c_nuc > 0] == c_nuc[c_nuc > 0])


def test_cellsam_pre_normalize_clip_and_low_contrast_float_parity(monkeypatch):
    """Default pre_normalize_clip=False avoids 99.8% truncation and logs WSI fallback."""
    backend = CellSAMBackend()
    defaults = backend.get_default_params()
    assert defaults["pre_normalize_clip"] is False

    img = np.zeros((2, 64, 64), dtype=np.float32)
    img[0, 10:30, 10:30] = 500.0
    img[0, 15, 15] = 4000.0  # Above 99.8th percentile
    img[1, 8:32, 8:32] = 600.0

    captured_comps = []

    class _FakeModel:
        def to(self, _dev):
            return self

    def _fake_segment_cellular_image(comp, model, **_kw):
        captured_comps.append(comp.copy())
        m = np.zeros(comp.shape[:2], dtype=np.uint32)
        m[10:30, 10:30] = 1
        return m, None, None

    def _fake_enhance_low_contrast(comp_f):
        assert comp_f.dtype == np.float32
        assert float(comp_f.min()) >= 0.0
        assert float(comp_f.max()) <= 1.0
        return comp_f

    def _failing_wsi(*_a, **_kw):
        raise RuntimeError("synthetic wsi error")

    fake_cs = types.ModuleType("cellSAM")
    fake_cs.get_model = lambda: _FakeModel()
    fake_cs.segment_cellular_image = _fake_segment_cellular_image
    fake_cs_utils = types.ModuleType("cellSAM.utils")
    fake_cs_utils.enhance_low_contrast = _fake_enhance_low_contrast
    fake_cs_wsi = types.ModuleType("cellSAM.wsi")
    fake_cs_wsi.segment_wsi = _failing_wsi
    fake_dask = types.ModuleType("dask")
    fake_dask_arr = types.ModuleType("dask.array")
    fake_dask.array = fake_dask_arr

    monkeypatch.setitem(sys.modules, "cellSAM", fake_cs)
    monkeypatch.setitem(sys.modules, "cellSAM.utils", fake_cs_utils)
    monkeypatch.setitem(sys.modules, "cellSAM.wsi", fake_cs_wsi)
    monkeypatch.setitem(sys.modules, "dask", fake_dask)
    monkeypatch.setitem(sys.modules, "dask.array", fake_dask_arr)

    # 1. Default pre_normalize_clip=False preserves full 4000.0 peak (no 99.8% clip)
    captured_comps.clear()
    backend.segment(img, nuclear_channel=0, membrane_channel=None, device="cpu", use_wsi="false")
    assert len(captured_comps) == 1
    assert captured_comps[0].dtype == np.float32
    assert float(captured_comps[0][15, 15, 1]) == pytest.approx(4000.0)

    # 2. low_contrast_enhancement=True scales float32 safely to [0, 1] for enhance_low_contrast
    captured_comps.clear()
    backend.segment(
        img,
        nuclear_channel=0,
        membrane_channel=1,
        device="cpu",
        use_wsi="false",
        low_contrast_enhancement=True,
    )
    assert len(captured_comps) == 2
    assert captured_comps[0].dtype == np.float32
    assert float(captured_comps[0].max()) <= 1.0

    # 3. pre_normalize_clip=True clips to [norm_pmin, norm_pmax] uint8 and WSI failure warns
    captured_comps.clear()
    with patch("iris_viewer.engine.segmentation.cellsam_backend.log_warn") as mock_warn:
        backend.segment(
            img,
            nuclear_channel=0,
            membrane_channel=None,
            device="cpu",
            use_wsi="true",
            pre_normalize_clip=True,
        )
    assert len(captured_comps) == 1
    assert captured_comps[0].dtype == np.uint8
    assert int(captured_comps[0][15, 15, 1]) == 255
    assert mock_warn.call_count >= 1


class TestHeadlessEngineDecoupling:
    def test_get_available_backends_only_available_flag(self):
        import iris_viewer.engine.segmentation as seg_mod

        class _Avail:
            name = "Avail"

            def is_available(self) -> bool:
                return True

        class _Missing:
            name = "Missing"

            def is_available(self) -> bool:
                return False

        with patch.object(seg_mod, "AVAILABLE_BACKENDS", [_Avail, _Missing]):
            avail_only = seg_mod.get_available_backends()
            assert [b.name for b in avail_only] == ["Avail"]
            all_backends = seg_mod.get_available_backends(only_available=False)
            assert [b.name for b in all_backends] == ["Avail", "Missing"]

    def test_pipeline_independent_rule_sync_membrane_max_projection(self):
        img = np.zeros((3, 16, 16), dtype=np.float32)
        img[0] = 10.0
        img[1, 0:4, 0:4] = 30.0
        img[2, 4:8, 4:8] = 70.0

        nuc_mask = np.ones((16, 16), dtype=np.uint32)
        cyto_mask = np.full((16, 16), 2, dtype=np.uint32)
        captured: dict = {}

        backend = MagicMock()
        backend.name = "MockWholeCell"

        def _seg(image, nuclear_channel, membrane_channel, diameter, device, **kwargs):
            captured["image"] = image.copy()
            captured["nuc_ch"] = nuclear_channel
            captured["mem_ch"] = membrane_channel
            return {"nuclear": nuc_mask, "cytoplasm": cyto_mask}

        backend.segment.side_effect = _seg
        seq = SegmentationSequence(
            steps=[
                SegmentationStep(
                    "MockWholeCell",
                    {"nuclear_channel": 0, "membrane_channels": [1, 2]},
                    rule="Independent",
                )
            ]
        )
        res = execute_group_sync("grp1", seq, img, {"MockWholeCell": backend}, device="cpu")
        assert captured["nuc_ch"] == 0
        assert captured["mem_ch"] == 1
        assert captured["image"].shape == (2, 16, 16)
        assert captured["image"][1, 2, 2] == pytest.approx(1.0)
        assert captured["image"][1, 5, 5] == pytest.approx(1.0)
        np.testing.assert_array_equal(res["nuclear"], nuc_mask)
        # Nuclear-anchored pairing reconciles cyto label 2 to overlapping nuclear ID 1
        np.testing.assert_array_equal(res["cytoplasm"], nuc_mask)

        # Single membrane channel (len == 1) remains raw and untouched
        seq_single = SegmentationSequence(
            steps=[
                SegmentationStep(
                    "MockWholeCell",
                    {"nuclear_channel": 0, "membrane_channels": [1]},
                    rule="Independent",
                )
            ]
        )
        execute_group_sync("grp1_single", seq_single, img, {"MockWholeCell": backend}, device="cpu")
        assert captured["image"][1, 2, 2] == pytest.approx(30.0)

    def test_pipeline_independent_rule_sync_no_membrane(self):
        img = np.zeros((2, 12, 12), dtype=np.float32)
        nuc_mask = np.ones((12, 12), dtype=np.uint32)
        captured: dict = {}

        backend = MagicMock()

        def _seg(image, nuclear_channel, membrane_channel, diameter, device, **kwargs):
            captured["shape"] = image.shape
            captured["mem_ch"] = membrane_channel
            return {"nuclear": nuc_mask, "cytoplasm": None}

        backend.segment.side_effect = _seg
        seq = SegmentationSequence(
            steps=[SegmentationStep("B", {"nuclear_channel": 0}, rule="Independent")]
        )
        res = execute_group_sync("grp", seq, img, {"B": backend}, device="cpu")
        assert captured["shape"] == (2, 12, 12)
        assert captured["mem_ch"] is None
        np.testing.assert_array_equal(res["nuclear"], nuc_mask)
        assert res["cytoplasm"] is None

    def test_pipeline_independent_rule_async(self, monkeypatch):
        import napari.qt

        img = np.zeros((3, 10, 10), dtype=np.float32)
        img[1, 1, 1] = 12.0
        img[2, 2, 2] = 44.0
        nuc = np.ones((10, 10), dtype=np.uint32)
        cyto = np.full((10, 10), 2, dtype=np.uint32)

        backend = MagicMock()
        backend.name = "MockInd"
        backend.is_available.return_value = True
        backend.segment.return_value = {"nuclear": nuc, "cytoplasm": cyto}

        class _Sig:
            def __init__(self):
                self._cbs = []

            def connect(self, cb):
                self._cbs.append(cb)

            def emit(self, *args):
                for cb in self._cbs:
                    cb(*args)

        class _SyncWorker:
            def __init__(self, gen_fn):
                self._gen_fn = gen_fn
                self.yielded = _Sig()
                self.finished = _Sig()
                self.errored = _Sig()

            def start(self):
                try:
                    for item in self._gen_fn():
                        self.yielded.emit(item)
                except Exception as exc:
                    self.errored.emit(exc)
                else:
                    self.finished.emit()

        def _fake_thread_worker(*_args, **_kwargs):
            def _dec(fn):
                return lambda: _SyncWorker(fn)
            return _dec

        monkeypatch.setattr(napari.qt, "thread_worker", _fake_thread_worker)

        step_calls = []
        group_calls = []
        done_calls = []
        err_calls = []

        with patch("iris_viewer.engine.pipeline.get_available_backends", return_value=[backend]):
            svc = PipelineService()
            svc.execute_pipeline_groups(
                groups={
                    "G1": SegmentationSequence(
                        steps=[
                            SegmentationStep(
                                "MockInd",
                                {"nuclear_channel": 0, "membrane_channels": [1, 2]},
                                rule="Independent",
                            )
                        ]
                    )
                },
                image=img,
                on_step_complete=lambda g, idx, name, res: step_calls.append(
                    (g, idx, name, res)
                ),
                on_group_complete=lambda g, res: group_calls.append((g, res)),
                on_all_complete=lambda: done_calls.append(True),
                on_error=lambda *a: err_calls.append(a),
            )

        assert not err_calls
        assert len(step_calls) == 1
        np.testing.assert_array_equal(step_calls[0][3]["nuclear"], nuc)
        np.testing.assert_array_equal(step_calls[0][3]["cytoplasm"], nuc)
        assert len(group_calls) == 1
        np.testing.assert_array_equal(group_calls[0][1]["nuclear"], nuc)
        np.testing.assert_array_equal(group_calls[0][1]["cytoplasm"], nuc)
        assert done_calls == [True]


def test_batch_service_get_pipeline_groups(qapp):
    from iris_viewer.app.services.batch_service import BatchService
    from iris_viewer.widgets.segmentation_panel import SegmentationPanelWidget

    seg_panel = SegmentationPanelWidget()
    ctx = AppContext(segmentation_panel=seg_panel)
    svc = BatchService(ctx)
    groups = svc._get_pipeline_groups()
    assert len(groups) >= 1
    assert "Pipeline 1" in groups

    # Legacy mock panel exposing tab_widget directly
    legacy_panel = MagicMock(spec=["tab_widget"])
    legacy_panel.tab_widget = seg_panel.pipeline_builder.tab_widget
    ctx_legacy = AppContext(segmentation_panel=legacy_panel)
    svc_legacy = BatchService(ctx_legacy)
    assert "Pipeline 1" in svc_legacy._get_pipeline_groups()
    seg_panel.close()


def test_segmentation_modular_imports():
    from iris_viewer.widgets.segmentation_panel import (
        IrisSegmentationWidget,
        MultiSelectButton,
        PipelineBuilderWidget,
        PipelineGroupWidget,
        SegmentationPanelWidget,
        SegmentationStudioDialog,
        StepWidget,
    )
    from iris_viewer.widgets.segmentation_pipeline_builder import (
        MultiSelectButton as MSB,
    )
    from iris_viewer.widgets.segmentation_pipeline_builder import (
        PipelineBuilderWidget as PBW,
    )
    from iris_viewer.widgets.segmentation_pipeline_builder import (
        PipelineGroupWidget as PGW,
    )
    from iris_viewer.widgets.segmentation_pipeline_builder import (
        StepWidget as SW,
    )
    from iris_viewer.widgets.segmentation_studio_dialog import (
        SegmentationStudioDialog as SSD,
    )

    assert MultiSelectButton is MSB
    assert StepWidget is SW
    assert PipelineGroupWidget is PGW
    assert PipelineBuilderWidget is PBW
    assert SegmentationStudioDialog is SSD
    assert IrisSegmentationWidget is SegmentationPanelWidget


def _make_synthetic_tissue(
    shape_hw: tuple[int, int] = (128, 128),
    centers: list[tuple[int, int]] | None = None,
) -> np.ndarray:
    """Create a (2, H, W) uint16 array with bright circular nuclei and membrane rings."""
    h, w = shape_hw
    if centers is None:
        centers = [(32, 32), (32, 92), (92, 62)]

    img = np.zeros((2, h, w), dtype=np.float32)
    yy, xx = np.ogrid[:h, :w]
    for cy, cx in centers:
        r2 = (yy - cy) ** 2 + (xx - cx) ** 2
        img[0][r2 <= 10**2] = 4000.0
        img[1][(r2 >= 9**2) & (r2 <= 14**2)] = 3500.0

    img[0] = gaussian_filter(img[0], sigma=2.0) + 50.0
    img[1] = gaussian_filter(img[1], sigma=1.5) + 40.0
    return np.clip(img, 0, 65535).astype(np.uint16)


def _pump_until(qapp, predicate, timeout_s: float = 60.0) -> None:
    """Pump Qt events until *predicate()* is True or raise TimeoutError."""
    deadline = time.monotonic() + timeout_s
    while not predicate():
        qapp.processEvents()
        if time.monotonic() > deadline:
            raise TimeoutError(f"Timed out after {timeout_s:.1f}s waiting for Qt condition.")
        time.sleep(0.02)
    qapp.processEvents()


def _close_controller(ctrl: ViewerController, qapp) -> None:
    """Shut down workers and close the Napari viewer cleanly on macOS PyQt5."""
    try:
        ctrl.pipeline_service.cancel_all()
    except Exception:
        pass
    ctrl.viewer.close()
    qapp.processEvents()


@pytest.mark.slow_regression
def test_single_sample_segmentation_dask_tiff_progress_and_contours(qapp, tmp_path, capsys):
    """Test 2: Live single-sample segmentation on lazy Dask TIFF with StarDist & Cellpose."""
    tiff_path = tmp_path / "Sample_single_image.tiff"
    syn = _make_synthetic_tissue((128, 128))
    tifffile.imwrite(str(tiff_path), syn)

    raw_dask, n_ch = load_multichannel_tiff(tiff_path)
    assert n_ch == 2
    assert hasattr(raw_dask, "compute")

    ctrl = ViewerController()
    try:
        assert "StarDist" in ctrl.pipeline_service.backends
        assert "Cellpose" in ctrl.pipeline_service.backends

        ctrl.state.markers = ["DAPI", "PanCK"]
        ctrl.state.file_map = {"Sample_single": tiff_path}
        ctrl.segmentation_panel.update_channel_dropdowns(ctrl.state.markers)
        ctrl.image_svc.on_sample_selected("Sample_single")
        _pump_until(
            qapp,
            lambda: ctrl.state.raw_image is not None and len(ctrl._active_workers) == 0,
            timeout_s=20.0,
        )
        assert hasattr(ctrl.state.raw_image, "compute")

        capsys.readouterr()

        steps = [
            SegmentationStep("StarDist", {"nuclear_channel": 0}, rule="Nuclear (Base)"),
        ]
        ctrl._run_segmentation_pipeline({"Pipeline 1": steps})
        _pump_until(
            qapp,
            lambda: (
                "Pipeline 1" in ctrl.state.segmentation_results
                and len(ctrl.pipeline_service._active_workers) == 0
                and not ctrl.segmentation_panel.pipeline_builder.btn_cancel.isVisible()
            ),
            timeout_s=45.0,
        )

        out = capsys.readouterr().out
        assert "[IRIS-Viewer] [" in out and "[Segmentation]" in out
        assert ctrl.state.segmentation_status["Pipeline 1_0"] == "Done"
        sw0 = ctrl.segmentation_panel.pipeline_builder.tab_widget.widget(0).step_widgets[0]
        assert sw0.lbl_status.text() == "Done"

        seg_res = ctrl.state.segmentation_results["Pipeline 1"]
        nuc_mask = seg_res["nuclear"]
        assert nuc_mask is not None
        assert nuc_mask.dtype == np.uint32
        assert int(nuc_mask.max()) >= 2

        assert ctrl.state.current_mask is nuc_mask
        assert ctrl.state.masks_map["Sample_single"] is nuc_mask

        lyr = ctrl.viewer.layers["Pipeline 1 Nuclear Mask"]
        assert lyr.visible is True
        assert lyr.contour == 0
        assert lyr.opacity == pytest.approx(0.8)

        # Also exercise PipelineService.execute_pipeline_groups directly with on_step_start +
        # on_step_complete using the real Cellpose ('cpsam_v2') backend.
        events_log: list[tuple] = []
        all_done = [False]
        cp_results: dict = {}

        ctrl.pipeline_service.execute_pipeline_groups(
            groups={
                "CellposeGrp": SegmentationSequence(
                    steps=[
                        SegmentationStep(
                            "Cellpose",
                            {
                                "nuclear_channel": 0,
                                "membrane_channels": [1],
                                "model_type": "cpsam_v2",
                                "diameter": 22.0,
                            },
                            rule="Independent",
                        )
                    ]
                )
            },
            image=raw_dask,
            on_step_start=lambda g, idx, name: events_log.append(("start", g, idx, name)),
            on_step_complete=lambda g, idx, name, res: events_log.append(
                ("complete", g, idx, name, res)
            ),
            on_group_complete=lambda g, res: cp_results.update({g: res}),
            on_all_complete=lambda: all_done.__setitem__(0, True),
            on_error=lambda g, idx, name, err: events_log.append(("error", g, idx, name, err)),
        )
        _pump_until(
            qapp,
            lambda: all_done[0] and len(ctrl.pipeline_service._active_workers) == 0,
            timeout_s=240.0,
        )

        cp_out = capsys.readouterr().out
        assert "[IRIS-Viewer] [" in cp_out and "[Segmentation]" in cp_out
        assert [ev[0] for ev in events_log] == ["start", "complete"]
        assert events_log[0][:4] == ("start", "CellposeGrp", 0, "Cellpose")
        cp_nuc = cp_results["CellposeGrp"]["nuclear"]
        assert cp_nuc is not None
        assert cp_nuc.dtype == np.uint32
        assert int(cp_nuc.max()) >= 2
    finally:
        _close_controller(ctrl, qapp)


@pytest.mark.slow_regression
def test_single_to_multi_sample_transition_and_live_tma_segmentation(qapp, tmp_path):
    """Test 3: Transition from single-sample to multi-sample TMA and run StarDist on both."""
    path_a = tmp_path / "SampleA_image.tiff"
    path_b = tmp_path / "SampleB_image.tiff"
    tifffile.imwrite(str(path_a), _make_synthetic_tissue((128, 128)))
    tifffile.imwrite(
        str(path_b),
        _make_synthetic_tissue((128, 128), centers=[(28, 40), (64, 80), (96, 44)]),
    )

    ctrl = ViewerController()
    try:
        ctrl.state.markers = ["DAPI", "PanCK"]
        ctrl.state.file_map = {"SampleA": path_a, "SampleB": path_b}
        ctrl.segmentation_panel.update_channel_dropdowns(ctrl.state.markers)

        # Start in single-sample mode with SampleA loaded in raw_image & sample_layers_map
        ctrl.image_svc.on_sample_selected("SampleA")
        _pump_until(
            qapp,
            lambda: (
                ctrl.state.raw_image is not None
                and "SampleA" in ctrl.state.sample_layers_map
                and len(ctrl._active_workers) == 0
            ),
            timeout_s=20.0,
        )
        assert ctrl.state.raw_image is not None

        # Transition into Multi-Sample TMA mode containing both SampleA and SampleB
        ctrl.multi_sample_svc.add_samples_to_canvas(["SampleA", "SampleB"])
        _pump_until(
            qapp,
            lambda: (
                set(ctrl.state.multi_sample_images.keys()) == {"SampleA", "SampleB"}
                and len(ctrl._active_workers) == 0
            ),
            timeout_s=25.0,
        )

        assert "SampleA" in ctrl.state.multi_sample_images
        assert "SampleB" in ctrl.state.multi_sample_images
        assert ctrl.state.raw_image is None
        assert "Bounds - SampleA" in ctrl.viewer.layers
        assert "Bounds - SampleB" in ctrl.viewer.layers
        t_a = tuple(ctrl.viewer.layers["Bounds - SampleA"].translate)
        t_b = tuple(ctrl.viewer.layers["Bounds - SampleB"].translate)
        assert t_a != t_b

        ctrl._run_segmentation_pipeline(
            {"SegA": [SegmentationStep("StarDist", {"nuclear_channel": 0}, rule="Nuclear (Base)")]}
        )
        _pump_until(
            qapp,
            lambda: (
                len(ctrl.pipeline_service._active_workers) == 0
                and len(ctrl._active_workers) == 0
                and "SampleA" in ctrl.state.masks_map
                and "SampleB" in ctrl.state.masks_map
                and "SegA" in ctrl.state.segmentation_results
                and ctrl.segmentation_panel.disagreement_panel.get_active_method() == "SegA"
            ),
            timeout_s=45.0,
        )

        for sn in ("SampleA", "SampleB"):
            mask = ctrl.state.masks_map[sn]
            assert mask.dtype == np.uint32
            assert int(mask.max()) >= 2

        assert "SegA" in ctrl.state.segmentation_results
        assert ctrl.state.segmentation_results["SegA"]["nuclear"] is not None

        seg_layers = [
            lyr
            for lyr in ctrl.viewer.layers
            if get_layer_base_name(lyr) == "SegA Nuclear Mask"
        ]
        assert len(seg_layers) == 2
        by_sample = {get_layer_sample_name(lyr): lyr for lyr in seg_layers}
        assert set(by_sample.keys()) == {"SampleA", "SampleB"}
        assert tuple(by_sample["SampleA"].translate) == pytest.approx(t_a)
        assert tuple(by_sample["SampleB"].translate) == pytest.approx(t_b)
        for lyr in seg_layers:
            assert lyr.visible is True
            assert lyr.contour == 0
            assert lyr.opacity == pytest.approx(0.8)
    finally:
        _close_controller(ctrl, qapp)


@pytest.mark.slow_regression
def test_live_roi_preview_lazy_dask_and_multi_sample_offset(qapp, monkeypatch):
    """Test 4: ROI preview computes only cropped ROI region and honors TMA Bounds offset."""
    centers = [(96, 96), (96, 156), (156, 128)]
    np_img = _make_synthetic_tissue((256, 256), centers=centers)
    dask_img = da.from_array(np_img, chunks=(1, 64, 64))

    computed_shapes: list[tuple[int, ...]] = []
    orig_compute = da.Array.compute

    def _spy_compute(self, *args, **kwargs):
        computed_shapes.append(tuple(self.shape))
        return orig_compute(self, *args, **kwargs)

    monkeypatch.setattr(da.Array, "compute", _spy_compute)

    ctrl = ViewerController()
    try:
        ctrl.state.markers = ["DAPI", "PanCK"]
        ctrl.state.raw_image = dask_img
        ctrl.state.current_sample_name = "DaskSample"

        ctrl._create_or_focus_preview_roi()
        assert "Segmentation Preview ROI" in ctrl.viewer.layers

        # Resize ROI to a strict sub-region [64:192, 64:192] so full (2, 256, 256)
        # materialization is distinguishable from the 128x128 ROI crop.
        roi_lyr = ctrl.viewer.layers["Segmentation Preview ROI"]
        roi_lyr.data = [np.array([[64, 64], [64, 192], [192, 192], [192, 64]], dtype=float)]
        assert ctrl.state.preview_roi_bbox == (64, 64, 192, 192)

        computed_shapes.clear()
        ctrl._run_roi_preview(
            "PreviewGrp",
            [SegmentationStep("StarDist", {"nuclear_channel": 0}, rule="Nuclear (Base)")],
        )
        _pump_until(
            qapp,
            lambda: (
                "ROI Preview - Nuclear" in ctrl.viewer.layers
                and len(ctrl.pipeline_service._active_workers) == 0
                and not ctrl.segmentation_panel.pipeline_builder.progress_bar.isVisible()
            ),
            timeout_s=30.0,
        )

        assert len(computed_shapes) >= 1
        assert all(s in {(64, 64), (128, 128)} for s in computed_shapes)
        assert (2, 256, 256) not in computed_shapes
        assert (256, 256) not in computed_shapes

        preview_lyr = ctrl.viewer.layers["ROI Preview - Nuclear"]
        assert preview_lyr.visible is True
        assert preview_lyr.contour == 0
        assert preview_lyr.opacity == pytest.approx(0.8)
        assert preview_lyr.data.shape == (128, 128)
        assert int(np.max(preview_lyr.data)) >= 1
        assert tuple(preview_lyr.translate) == pytest.approx((64.0, 64.0))

        # Verify multi-sample TMA Bounds offset calculation with physical scale = 0.5 um/px
        ctrl.viewer.layers.clear()
        ctrl.state.raw_image = None
        ctrl.state.preview_roi_bbox = None
        ctrl.control_widget.spin_scale.setValue(0.5)
        scale_val = 0.5

        dask_a = da.from_array(_make_synthetic_tissue((256, 256), centers=centers), chunks=(1, 64, 64))
        dask_b = da.from_array(_make_synthetic_tissue((256, 256), centers=centers), chunks=(1, 64, 64))
        ctrl.state.multi_sample_images = {"SampleA": dask_a, "SampleB": dask_b}
        ctrl.state.current_sample_name = "SampleA"

        bounds_rect = np.array([[0, 0], [0, 256], [256, 256], [256, 0]], dtype=float)
        ctrl.viewer.add_shapes(
            [bounds_rect],
            shape_type="polygon",
            name="Bounds - SampleA",
            scale=(scale_val, scale_val),
            translate=(0.0, 0.0),
            metadata={"sample_name": "SampleA", "layer_type": "bounds"},
        )
        ctrl.viewer.add_shapes(
            [bounds_rect],
            shape_type="polygon",
            name="Bounds - SampleB",
            scale=(scale_val, scale_val),
            translate=(150.0, 200.0),  # (300 px, 400 px) in world coordinates at 0.5 um/px
            metadata={"sample_name": "SampleB", "layer_type": "bounds"},
        )
        # Focus camera inside SampleB's bounding box
        ctrl.viewer.camera.center = (150.0 + 64.0, 200.0 + 64.0)

        active_img, active_sn, offset_px = ctrl._get_active_sample_and_offset_for_roi()
        assert active_sn == "SampleB"
        assert active_img is dask_b
        assert offset_px == pytest.approx((300.0, 400.0))

        ctrl._create_or_focus_preview_roi()
        tma_roi_lyr = ctrl.viewer.layers["Segmentation Preview ROI"]
        assert tuple(tma_roi_lyr.translate) == pytest.approx((150.0, 200.0))
        tma_roi_lyr.data = [np.array([[64, 64], [64, 192], [192, 192], [192, 64]], dtype=float)]

        computed_shapes.clear()
        ctrl._run_roi_preview(
            "PreviewGrp",
            [SegmentationStep("StarDist", {"nuclear_channel": 0}, rule="Nuclear (Base)")],
        )
        _pump_until(
            qapp,
            lambda: (
                "ROI Preview - Nuclear" in ctrl.viewer.layers
                and len(ctrl.pipeline_service._active_workers) == 0
                and not ctrl.segmentation_panel.pipeline_builder.progress_bar.isVisible()
            ),
            timeout_s=30.0,
        )

        assert len(computed_shapes) >= 1
        assert all(s in {(64, 64), (128, 128)} for s in computed_shapes)
        assert (2, 256, 256) not in computed_shapes
        assert (256, 256) not in computed_shapes
        tma_preview_lyr = ctrl.viewer.layers["ROI Preview - Nuclear"]
        assert tma_preview_lyr.visible is True
        assert tma_preview_lyr.contour == 0
        assert tma_preview_lyr.opacity == pytest.approx(0.8)
        assert int(np.max(tma_preview_lyr.data)) >= 1
        assert tuple(tma_preview_lyr.translate) == pytest.approx((150.0 + 32.0, 200.0 + 32.0))
    finally:
        _close_controller(ctrl, qapp)


def test_simplified_step_widget_ui_and_watershed_dilation(qapp):
    """Test 5: 2-mode StepWidget UI, watershed completion bar, and engine dilation."""
    markers = ["DAPI", "PanCK", "CD3"]
    sw = StepWidget(["Cellpose", "StarDist", "InstanSeg", "CellSAM"], markers)
    group = PipelineGroupWidget(["Cellpose", "StarDist", "InstanSeg", "CellSAM"], markers)
    try:
        sw.show()
        group.show()
        qapp.processEvents()

        assert not hasattr(sw, "btn_toggle_prepost")
        assert not hasattr(sw, "prepost_container")
        assert hasattr(sw, "spin_min_cell_area")
        assert sw.btn_toggle_advanced.text() == "More Native Parameters"
        assert [sw.combo_type.itemText(i) for i in range(sw.combo_type.count())] == [
            "Nuclear (Base)",
            "Cytoplasm (Sequential)",
            "Independent (Whole-Cell / Dual)",
        ]

        cp_models = [sw.combo_cp_model.itemText(i) for i in range(sw.combo_cp_model.count())]
        assert "cpsam" in cp_models

        assert sw.lbl_mem.isVisible() is False
        assert sw.combo_mem.isVisible() is False

        sw.combo_type.setCurrentText("Cytoplasm (Sequential)")
        qapp.processEvents()
        assert sw.lbl_mem.isVisible() is True
        assert sw.combo_mem.isVisible() is True

        # Completion bar watershed Auto-dilate unmatched nuclei with combo_fallback_mem
        assert group.chk_auto_complete_cyto.text() == "Auto-dilate unmatched nuclei"
        dilate_modes = [
            group.combo_fallback_mode.itemText(i)
            for i in range(group.combo_fallback_mode.count())
        ]
        assert dilate_modes == ["distance", "watershed"]

        group.combo_fallback_mode.setCurrentText("distance")
        qapp.processEvents()
        assert group.lbl_fallback_mem.isVisible() is False
        assert group.combo_fallback_mem.isVisible() is False

        group.combo_fallback_mode.setCurrentText("watershed")
        qapp.processEvents()
        assert group.lbl_fallback_mem.isVisible() is True
        assert group.combo_fallback_mem.isVisible() is True

        group.spin_fallback_dilate.setValue(18)
        group.combo_fallback_mem.set_checked_items(["PanCK"])
        seq_from_ui = group.get_sequence()
        assert seq_from_ui.auto_complete_cytoplasm is True
        assert seq_from_ui.fallback_dilation_mode == "watershed"
        assert seq_from_ui.fallback_dilation_radius == 18
        assert seq_from_ui.fallback_membrane_channels == [1]

        # Execute programmatic Cytoplasm (Dilate Remaining) in watershed mode
        nuc_mask = np.zeros((40, 60), dtype=np.uint32)
        nuc_mask[18:22, 13:17] = 1
        nuc_mask[18:22, 43:47] = 2

        mem_img = np.zeros((40, 60), dtype=np.float32)
        mem_img[10:30, 8:23] = 500.0
        mem_img[10:30, 25:52] = 500.0  # Dark cleft at x=23..25 shifts watershed left of x=30

        image = np.stack([(nuc_mask > 0).astype(np.float32) * 500.0, mem_img], axis=0)

        class _FixedNuclearBackend:
            name = "FixedNuc"

            def segment(self, **_kwargs):
                return {"nuclear": nuc_mask.copy(), "cytoplasm": None}

        dilate_step = SegmentationStep(
            "Dilation",
            {
                "nuclear_channel": 0,
                "membrane_channels": [1],
                "dilation_radius": 18,
                "dilation_mode": "watershed",
            },
            rule="Cytoplasm (Dilate Remaining)",
        )
        seq_ws = SegmentationSequence(
            steps=[
                SegmentationStep("FixedNuc", {"nuclear_channel": 0}, rule="Nuclear (Base)"),
                dilate_step,
            ]
        )
        res_ws = execute_group_sync(
            "ws_dilate", seq_ws, image, {"FixedNuc": _FixedNuclearBackend()}, device="cpu"
        )
        cyto_ws = res_ws["cytoplasm"]
        assert cyto_ws is not None
        assert int(cyto_ws.max()) == 2
        assert cyto_ws[20, 28] == 2  # Assigned across dark cleft by watershed signal

        # Also execute auto_complete watershed fallback driven by fallback_membrane_channels
        seq_auto = SegmentationSequence(
            steps=[
                SegmentationStep("FixedNuc", {"nuclear_channel": 0}, rule="Nuclear (Base)"),
            ],
            auto_complete_cytoplasm=True,
            fallback_dilation_radius=18,
            fallback_dilation_mode="watershed",
            fallback_membrane_channels=seq_from_ui.fallback_membrane_channels,
        )
        res_auto = execute_group_sync(
            "ws_auto", seq_auto, image, {"FixedNuc": _FixedNuclearBackend()}, device="cpu"
        )
        cyto_auto = res_auto["cytoplasm"]
        assert cyto_auto is not None
        assert int(cyto_auto.max()) == 2
        assert cyto_auto[20, 28] == 2
    finally:
        sw.close()
        group.close()
        qapp.processEvents()


def test_cellpose_tile_overlap_clamping_and_sequential_single_pass(qapp, monkeypatch):
    """Prevent `cannot reshape array` when tile_overlap < 0.05 & skip redundant nuclear pass."""
    # A. StepWidget UI enforces >= 0.05 minimum
    step = StepWidget(["Cellpose", "StarDist", "InstanSeg"], ["DAPI", "PanCK"])
    try:
        assert step.spin_cp_tile_overlap.minimum() == pytest.approx(0.05)
        assert step.spin_cp_tile_overlap.maximum() == pytest.approx(0.50)
        assert step.spin_cp_tile_overlap.value() == pytest.approx(0.10)
    finally:
        step.close()
        qapp.processEvents()

    # B. Backend clamps programmatic tile_overlap=0.0 -> 0.05 and honors skip_nuclear=True
    eval_calls = []

    class FakeCellposeModel:
        def __init__(self, gpu=False, device=None, pretrained_model=None, model_type=None):
            pass

        def eval(self, img, channel_axis=None, **kwargs):
            eval_calls.append((tuple(img.shape), dict(kwargs)))
            h, w = img.shape[-2], img.shape[-1]
            mask = np.zeros((h, w), dtype=np.uint32)
            mask[5:25, 5:25] = 1
            return mask, None, None

    fake_models_mod = types.ModuleType("cellpose.models")
    fake_models_mod.CellposeModel = FakeCellposeModel
    fake_models_mod.MODEL_NAMES = ["cpsam", "cyto3", "nuclei"]
    fake_models_mod.MODEL_DIR = None
    fake_cp_mod = types.ModuleType("cellpose")
    fake_cp_mod.models = fake_models_mod

    monkeypatch.setitem(sys.modules, "cellpose", fake_cp_mod)
    monkeypatch.setitem(sys.modules, "cellpose.models", fake_models_mod)

    backend = CellposeBackend()
    img = np.random.randint(0, 500, (2, 80, 96), dtype=np.uint16)

    # Independent run with programmatic tile_overlap=0.0 clamps to 0.05
    res_ind = backend.segment(
        img, nuclear_channel=0, membrane_channel=1, tile_overlap=0.0, device="cpu"
    )
    assert res_ind["nuclear"] is not None and res_ind["cytoplasm"] is not None
    assert len(eval_calls) == 2
    assert eval_calls[0][1]["tile_overlap"] == pytest.approx(0.05)
    assert eval_calls[1][1]["tile_overlap"] == pytest.approx(0.05)

    # Sequential cytoplasm step skips the redundant nuclear pass when membrane is present
    eval_calls.clear()
    synth_img, kw = _prepare_sequential_cytoplasm_inputs(
        img,
        {"nuclear_channel": 0, "membrane_channels": [1], "tile_overlap": 0.0},
    )
    assert kw.get("skip_nuclear") is True
    res_seq = backend.segment(synth_img, device="cpu", **kw)
    assert len(eval_calls) == 1
    assert eval_calls[0][0] == (2, 80, 96)
    assert eval_calls[0][1]["tile_overlap"] == pytest.approx(0.05)
    assert res_seq["cytoplasm"] is not None


@pytest.mark.slow_regression
def test_cellpose_real_multi_tile_with_clamped_zero_overlap():
    """Verify real Cellpose tiling math and end-to-end execution with tile_overlap=0.0."""
    backend = CellposeBackend()
    if not backend.is_available():
        pytest.skip("Cellpose not installed")

    from cellpose import transforms

    # Ly=480, bsize=256 triggers ny=2 (unclamped 0.0) vs ny=3 (clamped 0.05) mismatch
    bsize = 256
    tile_grid = np.zeros((1, 480, 480), dtype=np.float32)
    img_tiles, *_ = transforms.make_tiles(tile_grid, bsize=bsize, tile_overlap=0.0)
    clamped_overlap = 0.05
    ny = int(np.ceil((1.0 + 2 * clamped_overlap) * 480 / bsize))
    nx = int(np.ceil((1.0 + 2 * clamped_overlap) * 480 / bsize))
    assert img_tiles.size == ny * nx * 1 * bsize * bsize

    rng = np.random.default_rng(7)
    img = rng.integers(0, 255, size=(2, 280, 280), dtype=np.uint8)
    img[:, 50:70, 50:70] = 240
    res = backend.segment(
        img,
        nuclear_channel=0,
        membrane_channel=1,
        diameter=30.0,
        tile_overlap=0.0,
        device="cpu",
        model_type="cpsam_v2",
        skip_nuclear=True,
    )
    assert res["cytoplasm"] is not None
    assert res["cytoplasm"].shape == (280, 280)


def test_stardist_backend_contiguity_and_gc(monkeypatch):
    """Verify StarDist preprocesses to contiguous float32 and returns uint32 mask."""
    calls = []

    class FakeStarDist2D:
        @classmethod
        def from_pretrained(cls, name):
            return cls()

        def predict_instances(self, img, **kwargs):
            calls.append((img.dtype, img.flags["C_CONTIGUOUS"], dict(kwargs)))
            lbl = np.zeros(img.shape, dtype=np.int32)
            lbl[10:25, 10:25] = 1
            return lbl, {}

    fake_sd_models = types.ModuleType("stardist.models")
    fake_sd_models.StarDist2D = FakeStarDist2D
    fake_sd_mod = types.ModuleType("stardist")
    fake_sd_mod.models = fake_sd_models
    monkeypatch.setitem(sys.modules, "stardist", fake_sd_mod)
    monkeypatch.setitem(sys.modules, "stardist.models", fake_sd_models)

    backend = StardistBackend()
    img = np.random.randint(0, 500, (2, 70, 90), dtype=np.uint16)[:, ::-1, ::-1]
    res = backend.segment(img, nuclear_channel=0, membrane_channel=1, min_cell_area=15)
    assert calls[0][0] == np.float32
    assert calls[0][1] is True
    assert res["nuclear"].shape == (70, 90)
    assert res["nuclear"].dtype == np.uint32


# Test 2: Variable-Shape Multi-Sample Segmentation & TMA QC Sample Translation


@pytest.mark.slow_regression
def test_multisample_variable_shapes_and_tma_qc_sample_switching(qapp):
    """Verify variable-size TMA cores never mix shapes and QC overlays follow sample translate."""
    ctrl = ViewerController()
    try:
        # Core1 = (64, 80) at (0, 0); Core2 = (96, 72) at (0, 200)
        core1_nuc_a = np.zeros((64, 80), dtype=np.uint32)
        core1_nuc_b = np.zeros((64, 80), dtype=np.uint32)
        core1_nuc_a[10:25, 10:25] = 1
        core1_nuc_b[14:30, 14:30] = 1

        core2_nuc_a = np.zeros((96, 72), dtype=np.uint32)
        core2_nuc_b = np.zeros((96, 72), dtype=np.uint32)
        core2_nuc_a[20:40, 15:35] = 1
        core2_nuc_b[25:48, 20:42] = 1

        ctrl.state.multi_sample_images = {
            "Core1": np.ones((2, 64, 80), dtype=np.float32),
            "Core2": np.ones((2, 96, 72), dtype=np.float32),
        }
        ctrl.state.batch_results = {
            "Core1": {
                "Cellpose": {"nuclear": core1_nuc_a, "cytoplasm": None},
                "StarDist": {"nuclear": core1_nuc_b, "cytoplasm": None},
            },
            "Core2": {
                "Cellpose": {"nuclear": core2_nuc_a, "cytoplasm": None},
                "StarDist": {"nuclear": core2_nuc_b, "cytoplasm": None},
            },
        }

        b1 = ctrl.viewer.add_shapes(
            [np.array([[0, 0], [0, 80], [64, 80], [64, 0]], dtype=float)],
            shape_type="polygon",
            name="Bounds - Core1",
            translate=(0.0, 0.0),
        )
        b2 = ctrl.viewer.add_shapes(
            [np.array([[0, 0], [0, 72], [96, 72], [96, 0]], dtype=float)],
            shape_type="polygon",
            name="Bounds - Core2",
            translate=(0.0, 200.0),
        )
        ctrl.state.sample_layers_map = {"Core1": [b1], "Core2": [b2]}

        # Start inspecting Core2 (96x72 at translate=(0, 200))
        ctrl.state.current_sample_name = "Core2"
        ctrl.state.segmentation_results = dict(ctrl.state.batch_results["Core2"])
        ctrl._sync_segmentation_sources()
        dp = ctrl.disagreement_panel
        dp.update_available_samples(["Core1", "Core2"], active_sample="Core2")
        assert dp.qc_sample_row_widget.isHidden() is False
        assert dp.get_qc_sample() == "Core2"

        report_core2 = compute_model_disagreement(
            ctrl.state.segmentation_results,
            compare_mode="Nuclear Masks",
            iou_threshold=0.75,
        )
        ctrl.review_svc.render_disagreement_overlays(report_core2)
        ctrl.review_svc.next_issue()

        for lname in (
            "Method Comparison Overlay",
            "Disagreement Heatmap",
            "Review BBox",
            "Active Disagreement Isolation",
        ):
            t = tuple(ctrl.viewer.layers[lname].translate)
            assert (float(t[-2]), float(t[-1])) == pytest.approx((0.0, 200.0)), lname

        assert ctrl.viewer.layers["Method Comparison Overlay"].data.shape[:2] == (96, 72)

        # Open Studio dialog and switch QC sample from Core2 -> Core1 (64x80 at translate=(0, 0))
        studio = SegmentationStudioDialog(
            ctx=ctrl._ctx,
            disagreement_panel=dp,
            feature_panel=ctrl.feature_panel,
        )
        try:
            studio.show()
            qapp.processEvents()
            assert studio.combo_qc_sample.isVisible() is True
            assert studio.combo_qc_sample.currentText() == "Core2"

            studio.combo_qc_sample.setCurrentText("Core1")
            qapp.processEvents()

            assert ctrl.state.current_sample_name == "Core1"
            assert ctrl.viewer.layers["Method Comparison Overlay"].data.shape[:2] == (64, 80)
            for lname in ("Method Comparison Overlay", "Disagreement Heatmap"):
                t = tuple(ctrl.viewer.layers[lname].translate)
                assert (float(t[-2]), float(t[-1])) == pytest.approx((0.0, 0.0)), lname
        finally:
            studio.close()
            qapp.processEvents()
    finally:
        _close_controller(ctrl, qapp)


def test_instanseg_fluorescence_nuclei_and_cells_target_presets():
    """Map fluorescence_nuclei / fluorescence_cells presets to dual-head InstanSeg."""
    assert _resolve_instanseg_model_and_target("fluorescence_nuclei") == (
        "fluorescence_nuclei_and_cells",
        "nuclei",
    )
    assert _resolve_instanseg_model_and_target("fluorescence_cells") == (
        "fluorescence_nuclei_and_cells",
        "cells",
    )
    assert _resolve_instanseg_model_and_target(
        "fluorescence_nuclei_and_cells", skip_nuclear=True
    ) == ("fluorescence_nuclei_and_cells", "cells")
    assert _resolve_instanseg_model_and_target("brightfield_nuclei") == (
        "brightfield_nuclei",
        "all_outputs",
    )

    # Error propagation check on crop_roi_and_segment_sync
    from unittest.mock import MagicMock

    failing_backend = MagicMock()
    failing_backend.segment.side_effect = RuntimeError("synthetic model error")
    errs: list[str] = []
    img_dummy = np.ones((2, 64, 64), dtype=np.uint16)
    res_err = crop_roi_and_segment_sync(
        sequence=SegmentationSequence(
            steps=[SegmentationStep("InstanSeg", {"nuclear_channel": 0}, rule="Nuclear (Base)")]
        ),
        image=img_dummy,
        roi_bbox=(0, 0, 64, 64),
        backends={"InstanSeg": failing_backend},
        device="cpu",
        errors_out=errs,
    )
    assert res_err == {"nuclear": None, "cytoplasm": None}
    assert len(errs) == 1
    assert "synthetic model error" in errs[0]

    backend = InstanSegBackend()
    if not backend.is_available():
        pytest.skip("InstanSeg not installed")

    rng = np.random.default_rng(11)
    live_img = rng.integers(0, 120, size=(2, 128, 128), dtype=np.uint8)
    live_img[0, 30:50, 30:50] = 240
    live_img[1, 25:55, 25:55] = 220

    roi_errs_nuc: list[str] = []
    res_nuc = crop_roi_and_segment_sync(
        sequence=SegmentationSequence(
            steps=[
                SegmentationStep(
                    "InstanSeg",
                    {
                        "nuclear_channel": 0,
                        "model_name": "fluorescence_nuclei",
                        "min_cell_area": 15,
                    },
                    rule="Nuclear (Base)",
                )
            ]
        ),
        image=live_img,
        roi_bbox=(0, 0, 128, 128),
        backends={"InstanSeg": backend},
        device="cpu",
        errors_out=roi_errs_nuc,
    )
    assert roi_errs_nuc == []
    assert res_nuc["nuclear"] is not None
    assert res_nuc["nuclear"].shape == (128, 128)
    assert backend._cached_model_name == "fluorescence_nuclei_and_cells"

    roi_errs_cell: list[str] = []
    res_cell = crop_roi_and_segment_sync(
        sequence=SegmentationSequence(
            steps=[
                SegmentationStep(
                    "InstanSeg",
                    {
                        "nuclear_channel": 0,
                        "membrane_channels": [1],
                        "model_name": "fluorescence_cells",
                        "min_cell_area": 15,
                    },
                    rule="Independent",
                )
            ]
        ),
        image=live_img,
        roi_bbox=(0, 0, 128, 128),
        backends={"InstanSeg": backend},
        device="cpu",
        errors_out=roi_errs_cell,
    )
    assert roi_errs_cell == []
    assert res_cell["cytoplasm"] is not None
    assert res_cell["cytoplasm"].shape == (128, 128)
    assert backend._cached_model_name == "fluorescence_nuclei_and_cells"


def test_round2_cellpose_two_pass_and_both_mode_iou_fix(monkeypatch):
    """Verify Cellpose two-pass separation and Compare='Both' nuclear consistency."""
    # Case A: Mocked CellposeBackend with has_membrane=False vs has_membrane=True
    nuc_expected = np.zeros((64, 64), dtype=np.uint32)
    nuc_expected[10:20, 10:20] = 1
    wc_expected = np.zeros((64, 64), dtype=np.uint32)
    wc_expected[5:25, 5:25] = 1

    calls: list[tuple[tuple[int, ...], dict]] = []

    class FakeCellposeModel:
        def __init__(self, gpu=False, device=None, pretrained_model=None, model_type=None):
            self.pretrained_model = pretrained_model
            self.model_type = model_type

        def eval(self, img, channel_axis=None, **kwargs):
            calls.append((tuple(img.shape), dict(kwargs)))
            if img.ndim == 2:
                return nuc_expected.copy(), None, None
            return wc_expected.copy(), None, None

    fake_models_mod = types.ModuleType("cellpose.models")
    fake_models_mod.CellposeModel = FakeCellposeModel
    fake_models_mod.MODEL_NAMES = ["cpsam", "cyto3", "nuclei"]
    fake_models_mod.MODEL_DIR = None
    fake_cp_mod = types.ModuleType("cellpose")
    fake_cp_mod.models = fake_models_mod

    monkeypatch.setitem(sys.modules, "cellpose", fake_cp_mod)
    monkeypatch.setitem(sys.modules, "cellpose.models", fake_models_mod)

    backend = CellposeBackend()
    img = np.ones((2, 64, 64), dtype=np.float32)

    res_nuc_only = backend.segment(
        img, nuclear_channel=0, membrane_channel=None, model_type="cyto3", device="cpu"
    )
    assert res_nuc_only["nuclear"] is not None
    assert res_nuc_only["cytoplasm"] is None
    assert np.array_equal(res_nuc_only["nuclear"], nuc_expected)

    calls.clear()
    res_two_pass = backend.segment(
        img, nuclear_channel=0, membrane_channel=1, model_type="cyto3", device="cpu"
    )
    assert len(calls) == 2
    assert calls[0][0] == (64, 64)
    assert calls[1][0] == (2, 64, 64)
    assert res_two_pass["nuclear"] is not None
    assert res_two_pass["cytoplasm"] is not None
    assert np.array_equal(res_two_pass["nuclear"], nuc_expected)
    assert np.array_equal(res_two_pass["cytoplasm"], wc_expected)
    assert not np.array_equal(res_two_pass["nuclear"], res_two_pass["cytoplasm"])

    # Case B: Compare="Both" when MethodA has 75 px nuclear + 300 px cytoplasm and
    # MethodB has identical 75 px nuclear + cytoplasm=None -> IoU=1.0, 0 flagged!
    nuc_75 = np.zeros((64, 64), dtype=np.uint32)
    nuc_75[20:25, 20:35] = 1  # 5 * 15 = 75 px
    cyto_300 = np.zeros((64, 64), dtype=np.uint32)
    cyto_300[15:30, 15:35] = 1  # 15 * 20 = 300 px

    report_both = compute_model_disagreement(
        {
            "MethodA": {"nuclear": nuc_75, "cytoplasm": cyto_300},
            "MethodB": {"nuclear": nuc_75.copy(), "cytoplasm": None},
        },
        compare_mode="Both",
        iou_threshold=0.65,
    )
    assert report_both.mean_iou == pytest.approx(1.0)
    assert report_both.flagged_regions == 0
    assert report_both.agreed_cells == 1


class _Round3DummyBackend(SegmentationBackend):
    name = "Dummy"

    def is_available(self) -> bool:
        return True

    def get_default_params(self) -> dict:
        return {}

    def segment(self, image, nuclear_channel, membrane_channel, diameter=None, **kwargs):
        return {"nuclear": None, "cytoplasm": None}


def test_round3_filter_mask_by_area_float_and_instanseg(monkeypatch):
    """Verify _filter_mask_by_area & InstanSegBackend handle float32 masks cleanly."""
    dummy = _Round3DummyBackend()

    # Reproduce exact float32 / float64 / NaN edge cases when min_area=15 > 0
    float_mask = np.zeros((100, 100), dtype=np.float32)
    float_mask[10:20, 10:20] = 1.0  # 100 px -> keep -> relabel 1
    float_mask[30:33, 30:33] = 2.0  # 9 px < 15 -> drop
    float_mask[50:60, 50:60] = 5.0  # 100 px -> keep -> relabel 2
    float_mask[0, 0] = np.nan
    float_mask[0, 1] = -3.0

    filtered = dummy._filter_mask_by_area(float_mask, min_area=15, max_area=5000)
    assert filtered.dtype == np.uint32
    assert set(np.unique(filtered).tolist()) == {0, 1, 2}
    assert filtered[15, 15] == 1
    assert filtered[55, 55] == 2
    assert filtered[31, 31] == 0

    # Reproduce full InstanSegBackend -> _filter_mask_by_area -> crop_roi_and_segment_sync
    import torch

    out_tensor = torch.zeros((1, 2, 128, 128), dtype=torch.float32)
    out_tensor[0, 0, 20:30, 20:30] = 1.0  # 100 px nucleus
    out_tensor[0, 0, 2:4, 2:4] = 2.0      # 4 px fragment (filtered out by min_cell_area=15)
    out_tensor[0, 1, 15:35, 15:35] = 1.0  # 400 px cell

    class FakeInstanSeg:
        def __init__(self, model_name, device="cpu", verbosity=0):
            self.model_name = model_name
            self.device = device

        def eval_medium_image(self, input_tensor, **_kwargs):
            return out_tensor.clone(), None

    fake_instanseg_mod = types.ModuleType("instanseg")
    fake_instanseg_mod.InstanSeg = FakeInstanSeg
    monkeypatch.setitem(sys.modules, "instanseg", fake_instanseg_mod)

    backend = InstanSegBackend()
    img = np.random.randint(0, 200, (2, 200, 200), dtype=np.uint16)
    seq = SegmentationSequence(
        steps=[
            SegmentationStep(
                method_name="InstanSeg",
                params={
                    "nuclear_channel": 0,
                    "membrane_channels": [1],
                    "model_name": "fluorescence_nuclei_and_cells",
                    "min_cell_area": 15,
                    "max_cell_area": 5000,
                },
                rule="Independent",
            )
        ]
    )
    res = crop_roi_and_segment_sync(
        sequence=seq,
        image=img,
        roi_bbox=(10, 10, 138, 138),
        backends={"InstanSeg": backend},
        device="cpu",
    )
    assert res["nuclear"] is not None
    assert res["cytoplasm"] is not None
    assert res["nuclear"].dtype == np.uint32
    assert res["cytoplasm"].dtype == np.uint32
    assert res["nuclear"].shape == (128, 128)
    assert set(np.unique(res["nuclear"]).tolist()) == {0, 1}


@pytest.mark.slow_regression
def test_round5_roi_preview_layers_registered_and_interactive_in_legend(qapp):
    """ROI preview layers appear in Legend, support swatch color -> edge_color, and select mode."""
    ctrl = ViewerController()
    try:
        img = np.zeros((2, 96, 96), dtype=np.uint16)
        img[0, 20:40, 20:40] = 1000
        img[1, 15:45, 15:45] = 800
        ctrl.state.raw_image = img
        ctrl.state.markers = ["DAPI", "Mem"]
        ctrl.viewer.add_image(img[0], name="DAPI", colormap="blue", visible=True)

        bbox = ctrl._create_or_focus_preview_roi()
        assert bbox is not None
        roi_name = "Segmentation Preview ROI"
        assert roi_name in ctrl.viewer.layers
        roi_layer = ctrl.viewer.layers[roi_name]

        seg_rows = {row.name: row for row in ctrl.legend_widget.seg_rows}
        assert roi_name in seg_rows
        roi_row = seg_rows[roi_name]
        assert roi_row._layer_type == "shapes"

        # Swatch color change updates Shapes edge_color & translucent face_color
        roi_row.update_swatch_display("#FF00AA")
        roi_row.colorChanged.emit(roi_name, "#FF00AA")
        expected_rgba = np.asarray(mcolors.to_rgba("#FF00AA"), dtype=float)
        edge_arr = np.asarray(roi_layer.edge_color, dtype=float)
        if edge_arr.ndim == 2:
            edge_arr = edge_arr[0]
        assert np.allclose(edge_arr[:3], expected_rgba[:3], atol=1e-2)
        face_arr = np.asarray(roi_layer.face_color, dtype=float)
        if face_arr.ndim == 2:
            face_arr = face_arr[0]
        assert np.allclose(face_arr[:3], expected_rgba[:3], atol=1e-2)
        assert face_arr[3] == pytest.approx(0.08, abs=1e-2)

        # Reset mode & visibility, then verify single-click triggers _select_layer -> mode='select'
        roi_layer.mode = "pan_zoom"
        roi_layer.visible = False
        roi_row.layerClicked.emit(roi_name)
        qapp.processEvents()
        assert roi_layer.visible is True
        assert roi_layer.mode == "select"
        assert roi_layer in ctrl.viewer.layers.selection

        # ROI Preview Nuclear & Cytoplasm completion registers both rows in Legend
        h = max(1, bbox[2] - bbox[0])
        w = max(1, bbox[3] - bbox[1])
        nuc_mask = np.zeros((h, w), dtype=np.uint32)
        cyto_mask = np.zeros((h, w), dtype=np.uint32)
        nuc_mask[2:6, 2:6] = 1
        cyto_mask[1:8, 1:8] = 1
        ctrl._on_roi_preview_complete("Pipeline 1", bbox, {"nuclear": nuc_mask, "cytoplasm": cyto_mask})

        seg_row_names = {r.name for r in ctrl.legend_widget.seg_rows}
        assert "ROI Preview - Nuclear" in seg_row_names
        assert "ROI Preview - Cytoplasm" in seg_row_names
    finally:
        _close_controller(ctrl, qapp)


# Items 2 & 4: Pipeline Builder Terminology & Completion Bar & Advanced UI


def test_round5_pipeline_builder_terminology_and_controls(qapp):
    """Verify updated Pipeline Builder labels, completion bar, editable combos & advanced UI."""
    pb = PipelineBuilderWidget()
    try:
        pb.show()
        qapp.processEvents()

        labels_text = [lbl.text() for lbl in pb.findChildren(type(pb.lbl_disagreement_status))]
        assert "Methods / Pipelines" in labels_text
        assert pb.btn_add_group.text() == "+ New Pipeline"
        assert pb.btn_run_active.text() == "Run Active Pipeline"
        assert pb.btn_run.text() == "Run All Pipelines"
        assert pb.chk_auto_preview.text() == "Auto-Preview on parameter change"
        assert "(400 ms)" not in pb.chk_auto_preview.text()

        group = pb.tab_widget.widget(0)
        assert group.chk_auto_complete_cyto.text() == "Auto-dilate unmatched nuclei"
        assert group.chk_auto_complete_cyto.isChecked() is True
        assert group.spin_fallback_dilate.value() == 5
        assert [
            group.combo_fallback_mode.itemText(i)
            for i in range(group.combo_fallback_mode.count())
        ] == ["distance", "watershed"]
        assert group.combo_fallback_mem.isVisible() is False

        group.spin_fallback_dilate.setValue(12)
        group.combo_fallback_mode.setCurrentText("watershed")
        qapp.processEvents()
        assert group.combo_fallback_mem.isVisible() is True
        seq = pb.get_active_sequence()
        assert seq is not None
        assert seq.auto_complete_cytoplasm is True
        assert seq.fallback_dilation_radius == 12
        assert seq.fallback_dilation_mode == "watershed"

        group.chk_auto_complete_cyto.setChecked(False)
        assert group.spin_fallback_dilate.isEnabled() is False
        assert group.combo_fallback_mode.isEnabled() is False
        assert group.combo_fallback_mem.isEnabled() is False
        seq2 = pb.get_all_sequences()[pb.tab_widget.tabText(0)]
        assert seq2.auto_complete_cytoplasm is False

        sw: StepWidget = group.step_widgets[0]
        assert sw.combo_cp_model.isEditable() is True
        assert sw.combo_sd_model.isEditable() is True
        assert sw.combo_is_model.isEditable() is True
        assert [sw.combo_type.itemText(i) for i in range(sw.combo_type.count())] == [
            "Nuclear (Base)",
            "Cytoplasm (Sequential)",
            "Independent (Whole-Cell / Dual)",
        ]
        cp_items = [sw.combo_cp_model.itemText(i) for i in range(sw.combo_cp_model.count())]
        assert cp_items == get_supported_cellpose_models()
        assert sw.combo_cp_model.currentText() == "cpsam_v2"
        assert sw.spin_cp_bsize.value() == 256
        assert sw.spin_cp_bsize.isEnabled() is False
        assert [sw.combo_sd_model.itemText(i) for i in range(sw.combo_sd_model.count())] == [
            "2D_versatile_fluo",
            "2D_paper_dsb2018",
        ]
        assert group.chk_require_nuclear_match.isChecked() is True
        assert [sw.combo_is_model.itemText(i) for i in range(sw.combo_is_model.count())] == [
            "fluorescence_nuclei_and_cells",
            "fluorescence_nuclei",
        ]
        assert [sw.combo_cs_model.itemText(i) for i in range(sw.combo_cs_model.count())] == [
            "cellsam_general",
            "cellsam_extra",
        ]
        assert not hasattr(sw, "chk_cs_fast")
        assert hasattr(sw, "lbl_cs_status")

        # More Native Parameters collapsed by default, toggles and stays synced across both modes
        assert sw.btn_toggle_advanced.text() == "More Native Parameters"
        assert sw.advanced_container.isVisible() is False
        sw.btn_toggle_advanced.setChecked(True)
        qapp.processEvents()
        assert sw.advanced_container.isVisible() is True

        sw.combo_type.setCurrentText("Cytoplasm (Sequential)")
        qapp.processEvents()
        assert sw.btn_toggle_advanced.isHidden() is False
        assert sw.advanced_container.isVisible() is True
        sw.btn_toggle_advanced.setChecked(False)
        qapp.processEvents()
        assert sw.advanced_container.isVisible() is False
    finally:
        pb.close()
        qapp.processEvents()


# Item 3a: All Native Parameters & Extra Kwargs Across All 4 Backends


def test_round5_stepwidget_serializes_native_params_and_extra_kwargs(qapp, tmp_path):
    """StepWidget serializes all native parameters + extra_kwargs JSON for all 4 methods."""
    markers = ["DAPI", "PanCK", "CD45"]
    sw = StepWidget(["Cellpose", "StarDist", "InstanSeg", "CellSAM"], markers)
    try:
        # Cellpose
        sw.combo_type.setCurrentText("Cytoplasm (Sequential)")
        sw.combo_method.setCurrentText("Cellpose")
        sw.combo_cp_model.setEditText("cpsam_v2")
        sw.spin_cp_diam.setValue(24)
        sw.spin_cp_flow.setValue(0.65)
        sw.spin_cp_cellprob.setValue(-1.2)
        sw.spin_cp_tile_overlap.setValue(0.25)
        sw.chk_cp_resample.setChecked(False)
        sw.chk_cp_augment.setChecked(True)
        sw.chk_cp_normalize.setChecked(False)
        sw.spin_cp_niter.setValue(300)
        sw.spin_cp_max_size_frac.setValue(0.6)
        sw.spin_cp_batch_size.setValue(16)
        sw.spin_cp_bsize.setValue(256)
        sw.spin_cp_stitch.setValue(0.35)
        sw.spin_max_cell_area.setValue(5000)
        sw.spin_gaussian_sigma.setValue(1.5)
        sw.spin_norm_pmin.setValue(2.0)
        sw.spin_norm_pmax.setValue(99.5)
        sw.spin_expand_radius.setValue(4)
        sw.combo_expansion_mode.setCurrentText("watershed")
        sw.txt_extra_kwargs.setText('{"anisotropy": 1.25}')

        cp_step = sw.get_step_config(markers)
        assert cp_step.rule == "Cytoplasm (Sequential)"
        assert cp_step.params["model_type"] == "cpsam_v2"
        assert cp_step.params["diameter"] == 24
        assert cp_step.params["resample"] is False
        assert cp_step.params["augment"] is True
        assert cp_step.params["cellpose_normalize"] is False
        assert cp_step.params["niter"] == 300
        assert cp_step.params["max_size_fraction"] == pytest.approx(0.6)
        assert cp_step.params["batch_size"] == 16
        assert cp_step.params["bsize"] == 256
        assert cp_step.params["stitch_threshold"] == pytest.approx(0.35)
        assert cp_step.params["extra_kwargs"] == {"anisotropy": 1.25}

        # StarDist with use_model_default_thresholds=True -> None
        sd_custom_dir = str(tmp_path / "custom_stardist")
        sw.combo_type.setCurrentText("Nuclear (Base)")
        sw.combo_method.setCurrentText("StarDist")
        sw.combo_sd_model.setEditText(sd_custom_dir)
        sw.chk_sd_model_defaults.setChecked(True)
        sw.spin_sd_scale.setValue(1.5)
        sw.chk_sd_sparse.setChecked(False)
        sw.spin_sd_n_tiles.setValue(4)
        sd_step = sw.get_step_config(markers)
        assert sd_step.params["model_name"] == sd_custom_dir
        assert sd_step.params["use_model_default_thresholds"] is True
        assert sd_step.params["prob_thresh"] is None
        assert sd_step.params["nms_thresh"] is None
        assert sd_step.params["scale"] == pytest.approx(1.5)
        assert sd_step.params["sparse"] is False
        assert sd_step.params["n_tiles_grid"] == 4

        # InstanSeg
        sw.combo_type.setCurrentText("Cytoplasm (Sequential)")
        sw.combo_method.setCurrentText("InstanSeg")
        assert sw.combo_is_target.isEnabled() is False
        assert sw.get_step_config(markers).params["target"] == "cells"
        sw.combo_type.setCurrentText("Independent (Whole-Cell / Dual)")
        assert sw.combo_is_target.isEnabled() is True
        sw.combo_is_target.setCurrentText("all_outputs")
        sw.chk_is_normalise.setChecked(False)
        sw.chk_is_rescale_output.setChecked(False)
        sw.spin_is_tile_size.setValue(640)
        sw.spin_is_batch_size.setValue(2)
        sw.spin_is_seed_thresh.setValue(0.45)
        sw.spin_is_mask_thresh.setValue(0.55)
        sw.spin_is_peak_dist.setValue(5)
        sw.spin_is_overlap_thresh.setValue(0.30)
        sw.spin_is_window_size.setValue(128)
        is_step = sw.get_step_config(markers)
        assert is_step.params["target"] == "all_outputs"
        assert is_step.params["normalise"] is False
        assert is_step.params["rescale_output"] is False
        assert is_step.params["tile_size"] == 640
        assert is_step.params["batch_size"] == 2
        assert is_step.params["seed_threshold"] == pytest.approx(0.45)
        assert is_step.params["mask_threshold"] == pytest.approx(0.55)
        assert is_step.params["peak_distance"] == 5
        assert is_step.params["overlap_threshold"] == pytest.approx(0.30)
        assert is_step.params["window_size"] == 128

        # CellSAM + invalid extra_kwargs fallback
        cs_custom_ckpt = str(tmp_path / "cellsam.pt")
        sw.combo_method.setCurrentText("CellSAM")
        sw.combo_cs_model.setCurrentText("cellsam_extra")
        sw.txt_cs_model_path.setText(cs_custom_ckpt)
        sw.combo_cs_use_wsi.setCurrentText("true")
        sw.chk_cs_low_contrast.setChecked(True)
        sw.spin_cs_block_size.setValue(512)
        sw.spin_cs_overlap.setValue(64)
        sw.spin_cs_iou_depth.setValue(64)
        sw.spin_cs_iou_thresh.setValue(0.60)
        sw.chk_cs_gauge_size.setChecked(True)
        sw.chk_cs_postprocess.setChecked(True)
        sw.chk_cs_remove_bounds.setChecked(True)
        sw.chk_cs_all_channels.setChecked(True)
        sw.txt_extra_kwargs.setText("{not-json")
        cs_step = sw.get_step_config(markers)
        assert cs_step.params["model_name"] == "cellsam_extra"
        assert cs_step.params["model_path"] == cs_custom_ckpt
        assert cs_step.params["use_wsi"] == "true"
        assert cs_step.params["low_contrast_enhancement"] is True
        assert cs_step.params["block_size"] == 512
        assert cs_step.params["overlap"] == 64
        assert cs_step.params["iou_depth"] == 64
        assert cs_step.params["iou_threshold"] == pytest.approx(0.60)
        assert cs_step.params["gauge_cell_size"] is True
        assert cs_step.params["postprocess"] is True
        assert cs_step.params["remove_boundaries"] is True
        assert "fast" not in cs_step.params
        assert cs_step.params["use_all_channels"] is True
        assert cs_step.params["extra_kwargs"] == {}
    finally:
        sw.close()


def test_round5_backends_forward_native_params_and_cellsam_channel_order(monkeypatch, tmp_path):
    """Verify parameter forwarding, signature filtering, & CellSAM (blank, nuc, mem) order."""
    img = np.zeros((2, 64, 64), dtype=np.float32)
    img[0, 10:25, 10:25] = 100.0
    img[1, 8:28, 8:28] = 200.0

    # 1. CellposeBackend
    cp_calls = []
    cp_ckpt = tmp_path / "custom_cp.pt"
    cp_ckpt.write_text("weights", encoding="utf-8")

    class FakeCellposeModel:
        MODEL_NAMES = ["cpsam", "cpsam_v2", "cpdino", "cyto3"]

        def __init__(self, **kwargs):
            self.init_kwargs = kwargs

        def eval(
            self,
            eval_img,
            diameter=None,
            flow_threshold=0.4,
            cellprob_threshold=0.0,
            batch_size=8,
            tile_overlap=0.1,
            resample=True,
            augment=False,
            niter=None,
            max_size_fraction=0.4,
            bsize=None,
            stitch_threshold=0.0,
            normalize=True,
            channel_axis=None,
        ):
            # Strict signature (no **kwargs) verifies unsupported extra_kwargs are filtered!
            cp_calls.append(
                {
                    "shape": eval_img.shape,
                    "diameter": diameter,
                    "flow_threshold": flow_threshold,
                    "cellprob_threshold": cellprob_threshold,
                    "batch_size": batch_size,
                    "tile_overlap": tile_overlap,
                    "resample": resample,
                    "augment": augment,
                    "niter": niter,
                    "max_size_fraction": max_size_fraction,
                    "bsize": bsize,
                    "stitch_threshold": stitch_threshold,
                    "normalize": normalize,
                    "channel_axis": channel_axis,
                }
            )
            m = np.zeros((64, 64), dtype=np.uint32)
            if eval_img.ndim == 2:
                m[10:25, 10:25] = 1
            else:
                m[8:28, 8:28] = 5  # whole-cell gets reconciled to nuclear ID 1
            return m, None, None

    fake_cp_models = types.ModuleType("cellpose.models")
    fake_cp_models.CellposeModel = FakeCellposeModel
    fake_cp_models.MODEL_NAMES = FakeCellposeModel.MODEL_NAMES
    fake_cp_models.MODEL_DIR = str(tmp_path)
    fake_cp = types.ModuleType("cellpose")
    fake_cp.models = fake_cp_models
    monkeypatch.setitem(sys.modules, "cellpose", fake_cp)
    monkeypatch.setitem(sys.modules, "cellpose.models", fake_cp_models)

    cp = CellposeBackend()
    cp_res = cp.segment(
        image=img,
        nuclear_channel=0,
        membrane_channel=1,
        diameter=22.0,
        device="cpu",
        model_type=str(cp_ckpt),
        resample=False,
        augment=True,
        niter=250,
        max_size_fraction=0.55,
        batch_size=4,
        bsize=128,
        stitch_threshold=0.2,
        cellpose_normalize=False,
        extra_kwargs=json.dumps({"unsupported_kwarg": 999, "flow_threshold": 0.77}),
    )
    assert len(cp_calls) == 2
    assert cp_calls[0]["resample"] is False
    assert cp_calls[0]["augment"] is True
    assert cp_calls[0]["niter"] == 250
    assert cp_calls[0]["bsize"] == 128
    assert cp_calls[0]["normalize"] is False
    assert cp_calls[0]["flow_threshold"] == pytest.approx(0.77)
    assert cp._cached_model_cyto.init_kwargs["pretrained_model"] == str(cp_ckpt)
    assert set(np.unique(cp_res["nuclear"]).tolist()) == {0, 1}
    assert set(np.unique(cp_res["cytoplasm"]).tolist()) == {0, 1}

    # 2. StardistBackend
    sd_calls = []
    sd_dir = tmp_path / "custom_sd_model"
    sd_dir.mkdir()

    class FakeStarDist2D:
        def __init__(self, config, name=None, basedir=None):
            self.init_args = (config, name, basedir)

        @classmethod
        def from_pretrained(cls, name):
            return cls(None, name=name, basedir=None)

        def predict_instances(
            self, img_in, prob_thresh=0.5, nms_thresh=0.4, n_tiles=None, sparse=True, scale=None
        ):
            sd_calls.append(
                {
                    "prob_thresh": prob_thresh,
                    "nms_thresh": nms_thresh,
                    "n_tiles": n_tiles,
                    "sparse": sparse,
                    "scale": scale,
                }
            )
            m = np.zeros(img_in.shape, dtype=np.uint32)
            m[10:25, 10:25] = 1
            return m, {}

    fake_sd_models = types.ModuleType("stardist.models")
    fake_sd_models.StarDist2D = FakeStarDist2D
    fake_sd = types.ModuleType("stardist")
    fake_sd.models = fake_sd_models
    monkeypatch.setitem(sys.modules, "stardist", fake_sd)
    monkeypatch.setitem(sys.modules, "stardist.models", fake_sd_models)

    sd = StardistBackend()
    sd.segment(
        image=img,
        nuclear_channel=0,
        membrane_channel=None,
        device="cpu",
        model_name=str(sd_dir),
        use_model_default_thresholds=True,
        prob_thresh=0.8,
        nms_thresh=0.2,
        scale=1.25,
        sparse=False,
        n_tiles_grid=3,
        extra_kwargs={"ignored_extra": 123},
    )
    assert sd._cached_model.init_args == (None, "custom_sd_model", str(tmp_path))
    assert sd_calls[0]["prob_thresh"] is None
    assert sd_calls[0]["nms_thresh"] is None
    assert sd_calls[0]["n_tiles"] == (3, 3)
    assert sd_calls[0]["sparse"] is False
    assert sd_calls[0]["scale"] == pytest.approx(1.25)

    # 3. InstanSegBackend
    assert _resolve_instanseg_model_and_target("fluorescence_nuclei", "auto") == (
        "fluorescence_nuclei_and_cells",
        "nuclei",
    )
    assert _resolve_instanseg_model_and_target("fluorescence_cells", "") == (
        "fluorescence_nuclei_and_cells",
        "cells",
    )

    import torch

    is_calls = []

    class FakeInstanSeg:
        def __init__(self, model_name, device="cpu", verbosity=0):
            self.model_name = model_name

        def eval_medium_image(self, inp, **kw):
            is_calls.append(kw)
            out = torch.zeros((1, 2, 64, 64), dtype=torch.int32)
            out[0, 0, 10:25, 10:25] = 1
            out[0, 1, 8:28, 8:28] = 4
            return out, None

    fake_is = types.ModuleType("instanseg")
    fake_is.InstanSeg = FakeInstanSeg
    monkeypatch.setitem(sys.modules, "instanseg", fake_is)

    inst = InstanSegBackend()
    is_res = inst.segment(
        image=img,
        nuclear_channel=0,
        membrane_channel=1,
        device="cpu",
        target="all_outputs",
        normalise=False,
        rescale_output=False,
        tile_size=384,
        batch_size=2,
        seed_threshold=0.55,
        mask_threshold=0.65,
        peak_distance=4,
        overlap_threshold=0.25,
        window_size=96,
        extra_kwargs={"custom_flag": True},
    )
    assert is_calls[0]["normalise"] is False
    assert is_calls[0]["rescale_output"] is False
    assert is_calls[0]["tile_size"] == 384
    assert is_calls[0]["batch_size"] == 2
    assert is_calls[0]["seed_threshold"] == pytest.approx(0.55)
    assert is_calls[0]["mask_threshold"] == pytest.approx(0.65)
    assert is_calls[0]["peak_distance"] == 4
    assert is_calls[0]["overlap_threshold"] == pytest.approx(0.25)
    assert is_calls[0]["window_size"] == 96
    assert is_calls[0]["custom_flag"] is True
    assert set(np.unique(is_res["cytoplasm"]).tolist()) == {0, 1}

    # 4. CellSAMBackend: (blank, nuclear, whole-cell) channel order & local model + WSI
    cs_passes = []
    cs_local_calls = []
    cs_wsi_calls = []
    cs_ckpt = tmp_path / "cellsam_local.pt"
    cs_ckpt.write_text("ckpt", encoding="utf-8")

    class FakeSamModel:
        def to(self, _dev):
            return self

    def fake_seg_cellular(
        comp,
        model,
        bbox_threshold=0.4,
        normalize=True,
        postprocess=False,
        remove_boundaries=False,
        fast=False,
        device="cpu",
    ):
        cs_passes.append(
            {
                "comp": comp.copy(),
                "bbox_threshold": bbox_threshold,
                "normalize": normalize,
                "postprocess": postprocess,
                "remove_boundaries": remove_boundaries,
                "fast": fast,
            }
        )
        m = np.zeros(comp.shape[:2], dtype=np.uint32)
        if np.max(comp[..., 2]) == 0:
            m[10:25, 10:25] = 1
        else:
            m[8:28, 8:28] = 9
        return m, None, None

    def fake_segment_wsi(comp, block_size, overlap, iou_depth, iou_threshold, **kw):
        cs_wsi_calls.append(
            {
                "comp": comp.copy(),
                "block_size": block_size,
                "overlap": overlap,
                "iou_depth": iou_depth,
                "iou_threshold": iou_threshold,
                "kw": dict(kw),
            }
        )
        m = np.zeros(comp.shape[:2], dtype=np.uint32)
        if np.max(comp[..., 2]) == 0:
            m[10:25, 10:25] = 1
        else:
            m[8:28, 8:28] = 7
        return m

    fake_cs = types.ModuleType("cellSAM")
    fake_cs.get_model = lambda: FakeSamModel()
    fake_cs.get_local_model = lambda p: (cs_local_calls.append(p) or FakeSamModel())
    fake_cs.segment_cellular_image = fake_seg_cellular
    fake_cs_wsi = types.ModuleType("cellSAM.wsi")
    fake_cs_wsi.segment_wsi = fake_segment_wsi
    monkeypatch.setitem(sys.modules, "cellSAM", fake_cs)
    monkeypatch.setitem(sys.modules, "cellSAM.wsi", fake_cs_wsi)

    cs = CellSAMBackend()
    cs_res = cs.segment(
        image=img,
        nuclear_channel=0,
        membrane_channel=1,
        device="cpu",
        model_path=str(cs_ckpt),
        use_wsi="false",
        normalize=False,
        postprocess=True,
        remove_boundaries=True,
        fast=True,
        bbox_threshold=0.55,
    )
    assert cs_local_calls == [str(cs_ckpt)]
    assert len(cs_passes) == 2
    # Channel 0 is ALWAYS blank, Channel 1 is nuclear, Channel 2 is whole-cell
    nuc_pass_comp = cs_passes[0]["comp"]
    assert int(np.max(nuc_pass_comp[..., 0])) == 0
    assert int(np.max(nuc_pass_comp[..., 1])) > 0
    assert int(np.max(nuc_pass_comp[..., 2])) == 0

    wc_pass_comp = cs_passes[1]["comp"]
    assert int(np.max(wc_pass_comp[..., 0])) == 0
    assert int(np.max(wc_pass_comp[..., 1])) > 0
    assert int(np.max(wc_pass_comp[..., 2])) > 0
    assert cs_passes[0]["postprocess"] is True
    assert cs_passes[0]["remove_boundaries"] is True
    assert cs_passes[0]["fast"] is True
    assert set(np.unique(cs_res["nuclear"]).tolist()) == {0, 1}
    assert set(np.unique(cs_res["cytoplasm"]).tolist()) == {0, 1}

    # Verify WSI path forwards block_size, overlap, iou_depth, iou_threshold
    cs.segment(
        image=img,
        nuclear_channel=0,
        membrane_channel=1,
        device="cpu",
        use_wsi="true",
        block_size=256,
        overlap=32,
        iou_depth=48,
        iou_threshold=0.65,
    )
    assert len(cs_wsi_calls) == 2
    assert cs_wsi_calls[0]["block_size"] == 256
    assert cs_wsi_calls[0]["overlap"] == 32
    assert cs_wsi_calls[0]["iou_depth"] == 32  # clamped to <= overlap
    assert cs_wsi_calls[0]["iou_threshold"] == pytest.approx(0.65)


# Item 3b: Strict Nuclear-Anchored Pairing & Feature Extraction


def test_round5_reconcile_nuclear_anchored_pairing_invariants():
    """Verify anucleate debris discarded, binucleate split, & neighbor nuclei protected."""
    nuc = np.zeros((80, 80), dtype=np.uint32)
    cyto = np.zeros((80, 80), dtype=np.uint32)

    # Nuclei 1 and 2 enclosed in one merged binucleate cytoplasm blob (ID 10)
    nuc[10:20, 10:20] = 1
    nuc[10:20, 30:40] = 2
    cyto[5:25, 5:45] = 10

    # Unmatched nucleus 3 adjacent to cell 4's sprawling cytoplasm blob (ID 20)
    nuc[50:60, 10:20] = 3
    nuc[50:60, 22:32] = 4
    cyto[45:65, 18:40] = 20  # overlaps part of nucleus 3 (2 px wide) and all of nucleus 4 (100 px)

    # Anucleate debris blob (ID 99) with no nuclear overlap
    cyto[65:75, 60:75] = 99

    out_nuc, out_cyto = reconcile_nuclear_and_cytoplasm_masks(nuc, cyto)
    assert out_nuc.dtype == np.uint32
    assert out_cyto is not None and out_cyto.dtype == np.uint32

    nuc_ids = set(np.unique(out_nuc).tolist()) - {0}
    cyto_ids = set(np.unique(out_cyto).tolist()) - {0}
    assert nuc_ids == {1, 2, 3, 4}
    # Debris discarded; binucleate blob 10 split into 1 and 2; blob 20 assigned to 4 only
    assert cyto_ids == {1, 2, 4}
    assert len(nuc_ids) >= len(cyto_ids)
    assert cyto_ids <= nuc_ids
    assert int(np.max(out_cyto[65:75, 60:75])) == 0
    # Neighbor unmatched nucleus 3 is protected (not overwritten by cytoplasm 4)
    assert np.all(out_cyto[nuc == 3] == 0)
    # Matched nuclei belong to their own IDs in cytoplasm
    assert np.all(out_cyto[nuc == 1] == 1)
    assert np.all(out_cyto[nuc == 2] == 2)
    assert np.all(out_cyto[nuc == 4] == 4)


def test_round5_pipeline_completion_and_feature_extraction_matching():
    """Pipeline enforces N_nuc >= N_cyto at each step, N_nuc == N_cyto on completion,
    and extract_cell_features preserves all nucleated ObjectNumbers when N_nuc > N_cyto."""
    img = np.zeros((2, 64, 64), dtype=np.float32)
    img[0, 8:16, 8:16] = 500.0
    img[0, 36:44, 36:44] = 500.0
    img[1, 5:20, 5:20] = 300.0

    class MockNucBackend:
        def segment(self, image, **_kw):
            m = np.zeros((64, 64), dtype=np.uint32)
            m[8:16, 8:16] = 1
            m[36:44, 36:44] = 2
            return {"nuclear": m, "cytoplasm": None}

    class MockCytoBackend:
        def segment(self, image, **_kw):
            c = np.zeros((64, 64), dtype=np.uint32)
            c[5:20, 5:20] = 77      # covers nucleus 1
            c[45:55, 5:15] = 88     # anucleate debris -> discarded
            return {"nuclear": None, "cytoplasm": c}

    backends = {"MockNuc": MockNucBackend(), "MockCyto": MockCytoBackend()}

    # 1. Partial cytoplasm (auto_complete_cytoplasm=False): N_nuc=2, N_cyto=1 -> no dropped cells!
    seq_partial = SegmentationSequence(
        steps=[
            SegmentationStep("MockNuc", {"nuclear_channel": 0}, rule="Nuclear (Base)"),
            SegmentationStep(
                "MockCyto", {"nuclear_channel": 0, "membrane_channels": [1]}, rule="Cytoplasm (Sequential)"
            ),
        ],
        auto_complete_cytoplasm=False,
    )
    events_partial = list(iter_execute_sequence("PartialPipe", seq_partial, img, backends, "cpu"))
    final_partial = [e[2] for e in events_partial if e[0] == "group_done"][0]
    p_nuc = final_partial["nuclear"]
    p_cyto = final_partial["cytoplasm"]
    assert set(np.unique(p_nuc).tolist()) - {0} == {1, 2}
    assert set(np.unique(p_cyto).tolist()) - {0} == {1}

    df_partial = extract_cell_features(
        mask=p_nuc,
        raw_image=img,
        markers=["DAPI", "Mem"],
        cytoplasm_mask=p_cyto,
    )
    assert sorted(df_partial["ObjectNumber"].astype(int).tolist()) == [1, 2]
    row1 = df_partial[df_partial["ObjectNumber"] == 1].iloc[0]
    row2 = df_partial[df_partial["ObjectNumber"] == 2].iloc[0]
    assert row1["cyto_area"] > 0
    assert row2["cyto_area"] == pytest.approx(0.0)

    # 2. Completed cytoplasm (auto_complete_cytoplasm=True): N_nuc == N_cyto == 2
    seq_complete = SegmentationSequence(
        steps=seq_partial.steps,
        auto_complete_cytoplasm=True,
        fallback_dilation_radius=4,
        fallback_dilation_mode="distance",
    )
    events_complete = list(
        iter_execute_sequence("CompletePipe", seq_complete, img, backends, "cpu")
    )
    final_complete = [e[2] for e in events_complete if e[0] == "group_done"][0]
    c_nuc = final_complete["nuclear"]
    c_cyto = final_complete["cytoplasm"]
    assert (set(np.unique(c_nuc).tolist()) - {0}) == {1, 2}
    assert (set(np.unique(c_cyto).tolist()) - {0}) == {1, 2}


def test_round6_step_widget_four_modes_and_more_native_parameters(qapp):
    """Verify 3-mode StepWidget dropdown, defaults, 'More Native Parameters', & UI visibility."""
    expected_types = [
        "Nuclear (Base)",
        "Cytoplasm (Sequential)",
        "Independent (Whole-Cell / Dual)",
    ]
    assert StepWidget.STEP_TYPES == expected_types
    markers = ["DAPI", "PanCK", "CD45"]
    sw = StepWidget(["Cellpose", "StarDist", "InstanSeg", "CellSAM"], markers)
    try:
        sw.show()
        qapp.processEvents()

        assert [sw.combo_type.itemText(i) for i in range(sw.combo_type.count())] == expected_types
        assert sw.btn_toggle_advanced.text() == "More Native Parameters"
        assert sw.btn_toggle_advanced.isChecked() is False
        assert sw.advanced_container.isVisible() is False

        # Native parity defaults on StepWidget
        assert sw.spin_min_cell_area.value() == 0.0
        assert sw.spin_cp_min_size.value() == 15
        assert sw.chk_sd_model_defaults.isChecked() is True
        assert sw.spin_sd_prob.isEnabled() is False
        assert sw.spin_sd_nms.isEnabled() is False
        assert sw.spin_is_pixel_size.value() == 0.0
        assert sw.spin_is_pixel_size.specialValueText() == "Auto"
        assert sw.chk_pre_normalize_clip.isChecked() is False

        # Nuclear (Base) hides membrane controls across all backends
        for method in ("Cellpose", "StarDist", "InstanSeg", "CellSAM"):
            sw.combo_method.setCurrentText(method)
            qapp.processEvents()
            assert sw.lbl_mem.isVisible() is False
            assert sw.combo_mem.isVisible() is False

        # Toggling 'More Native Parameters' opens advanced_container in Nuclear (Base)
        sw.btn_toggle_advanced.click()
        qapp.processEvents()
        assert sw.btn_toggle_advanced.isChecked() is True
        assert sw.advanced_container.isVisible() is True

        # Cytoplasm (Sequential) filters StarDist out and keeps advanced controls synced
        sw.combo_method.setCurrentText("StarDist")
        qapp.processEvents()
        sw.combo_type.setCurrentText("Cytoplasm (Sequential)")
        qapp.processEvents()
        assert sw.btn_toggle_advanced.isHidden() is False
        assert sw.advanced_container.isVisible() is True
        seq_methods = [sw.combo_method.itemText(i) for i in range(sw.combo_method.count())]
        assert "StarDist" not in seq_methods
        assert seq_methods == ["Cellpose", "InstanSeg", "CellSAM"]

        for method in ("Cellpose", "InstanSeg", "CellSAM"):
            sw.combo_method.setCurrentText(method)
            qapp.processEvents()
            assert sw.lbl_mem.isVisible() is True
            assert sw.combo_mem.isVisible() is True

        # Independent (Whole-Cell / Dual) excludes nuclear-only StarDist & maps rule -> 'Independent'
        sw.combo_type.setCurrentText("Independent (Whole-Cell / Dual)")
        qapp.processEvents()
        assert sw.btn_toggle_advanced.isHidden() is False
        assert sw.advanced_container.isVisible() is True
        ind_methods = [sw.combo_method.itemText(i) for i in range(sw.combo_method.count())]
        assert "StarDist" not in ind_methods
        assert ind_methods == ["Cellpose", "InstanSeg", "CellSAM"]
        for method in ("Cellpose", "InstanSeg", "CellSAM"):
            sw.combo_method.setCurrentText(method)
            qapp.processEvents()
            assert sw.lbl_mem.isVisible() is True
            assert sw.combo_mem.isVisible() is True
        sw.combo_method.setCurrentText("Cellpose")
        qapp.processEvents()
        ind_cfg = sw.get_step_config(markers)
        assert ind_cfg.rule == "Independent"
        assert ind_cfg.params["min_size"] == 15
        assert ind_cfg.params["pre_normalize_clip"] is False
        assert ind_cfg.params["min_cell_area"] == 0

        # Legacy StarDist + Independent config coerces cleanly to Nuclear (Base)
        sw.apply_config_dict(
            {
                "step_type": "Independent",
                "rule": "Independent",
                "method_name": "StarDist",
                "params": {"nuclear_channel": 0},
            },
            markers,
        )
        assert sw.combo_type.currentText() == "Nuclear (Base)"
        assert sw.combo_method.currentText() == "StarDist"
        assert sw.lbl_mem.isVisible() is False
        assert sw.combo_mem.isVisible() is False

        # Returning to Nuclear (Base) restores StarDist and model/advanced controls
        sw.combo_type.setCurrentText("Nuclear (Base)")
        qapp.processEvents()
        nuc_methods = [sw.combo_method.itemText(i) for i in range(sw.combo_method.count())]
        assert "StarDist" in nuc_methods
        assert nuc_methods == ["Cellpose", "StarDist", "InstanSeg", "CellSAM"]
        assert sw.combo_method.isVisible() is True
        assert sw.lbl_algorithm.isVisible() is True
        assert sw.stack.isVisible() is True
        assert sw.row_min_area_widget.isVisible() is True
        assert sw.btn_toggle_advanced.isVisible() is True
        assert sw.advanced_container.isVisible() is True
        sw.btn_toggle_advanced.click()
        qapp.processEvents()
        assert sw.btn_toggle_advanced.isChecked() is False
        assert sw.advanced_container.isVisible() is False
    finally:
        sw.close()
        qapp.processEvents()


def test_round6_pipeline_group_watershed_fallback_membrane_end_to_end(qapp):
    """Verify 'Auto-dilate unmatched nuclei', combo_fallback_mem, & watershed engine flow."""
    pb = PipelineBuilderWidget()
    try:
        pb.update_channel_dropdowns(["DAPI", "PanCK", "CD45"])
        pb.show()
        qapp.processEvents()

        group: PipelineGroupWidget = pb.tab_widget.widget(0)
        assert group.chk_auto_complete_cyto.text() == "Auto-dilate unmatched nuclei"
        assert "(N_nuc" not in group.chk_auto_complete_cyto.text()

        # Default mode is distance -> fallback membrane selector hidden
        assert group.combo_fallback_mode.currentText() == "distance"
        assert group.lbl_fallback_mem.isVisible() is False
        assert group.combo_fallback_mem.isVisible() is False

        # Switching to watershed reveals lbl_fallback_mem and combo_fallback_mem
        group.combo_fallback_mode.setCurrentText("watershed")
        qapp.processEvents()
        assert group.lbl_fallback_mem.isVisible() is True
        assert group.combo_fallback_mem.isVisible() is True

        # Toggling Auto-dilate unmatched nuclei enables/disables all completion controls
        group.chk_auto_complete_cyto.setChecked(False)
        qapp.processEvents()
        assert group.spin_fallback_dilate.isEnabled() is False
        assert group.combo_fallback_mode.isEnabled() is False
        assert group.lbl_fallback_mem.isEnabled() is False
        assert group.combo_fallback_mem.isEnabled() is False
        group.chk_auto_complete_cyto.setChecked(True)
        qapp.processEvents()
        assert group.combo_fallback_mem.isEnabled() is True

        # Select CD45 (channel 2), emit groupParamsChanged, and preserve on update_markers
        changed_count = []
        group.groupParamsChanged.connect(lambda: changed_count.append(1))
        act_cd45 = next(
            act for act in group.combo_fallback_mem.menu.actions() if act.text() == "CD45"
        )
        act_cd45.trigger()
        qapp.processEvents()
        assert len(changed_count) >= 1
        assert group.combo_fallback_mem.get_checked_items() == ["CD45"]

        pb.update_channel_dropdowns(["DAPI", "PanCK", "CD45", "CD3"])
        assert group.combo_fallback_mem.get_checked_items() == ["CD45"]
        assert [a.text() for a in group.combo_fallback_mem.menu.actions()] == [
            "DAPI",
            "PanCK",
            "CD45",
            "CD3",
        ]

        group.spin_fallback_dilate.setValue(20)
        steps = group.get_steps()
        assert steps[0].params["fallback_membrane_channels"] == [2]
        seq_ui = group.get_sequence()
        assert seq_ui.fallback_dilation_mode == "watershed"
        assert seq_ui.fallback_dilation_radius == 20
        assert seq_ui.fallback_membrane_channels == [2]

        # Engine verification: channel 1 has cleft at x=36..38, channel 2 has cleft at x=22..24
        # Point (20, 28) is assigned to cell 1 under ch1 watershed vs cell 2 under ch2 watershed!
        nuc_mask = np.zeros((40, 60), dtype=np.uint32)
        nuc_mask[18:22, 13:17] = 1
        nuc_mask[18:22, 43:47] = 2

        mem_ch1 = np.zeros((40, 60), dtype=np.float32)
        mem_ch1[10:30, 8:36] = 500.0
        mem_ch1[10:30, 38:52] = 500.0

        mem_ch2 = np.zeros((40, 60), dtype=np.float32)
        mem_ch2[10:30, 8:22] = 500.0
        mem_ch2[10:30, 24:52] = 500.0

        img = np.stack([(nuc_mask > 0).astype(np.float32) * 500.0, mem_ch1, mem_ch2], axis=0)

        class _FixedNuc:
            def segment(self, **_kw):
                return {"nuclear": nuc_mask.copy(), "cytoplasm": None}

        class _EmptyCyto:
            def segment(self, **_kw):
                return {"nuclear": None, "cytoplasm": np.zeros((40, 60), dtype=np.uint32)}

        backends = {"FixedNuc": _FixedNuc(), "EmptyCyto": _EmptyCyto()}

        # Explicit fallback_membrane_channels=[2] overrides step's membrane_channels=[1]
        seq_ch2 = SegmentationSequence(
            steps=[
                SegmentationStep("FixedNuc", {"nuclear_channel": 0}, rule="Nuclear (Base)"),
                SegmentationStep(
                    "EmptyCyto",
                    {"nuclear_channel": 0, "membrane_channels": [1]},
                    rule="Cytoplasm (Sequential)",
                ),
            ],
            auto_complete_cytoplasm=True,
            fallback_dilation_radius=20,
            fallback_dilation_mode="watershed",
            fallback_membrane_channels=seq_ui.fallback_membrane_channels,
        )
        res_ch2 = execute_group_sync("fb_ch2", seq_ch2, img, backends, device="cpu")
        assert res_ch2["cytoplasm"][20, 28] == 2
        assert (set(np.unique(res_ch2["nuclear"]).tolist()) - {0}) == {1, 2}
        assert (set(np.unique(res_ch2["cytoplasm"]).tolist()) - {0}) == {1, 2}

        # Empty fallback_membrane_channels=[] falls back to step's membrane_channels=[1]
        seq_fallback = SegmentationSequence(
            steps=seq_ch2.steps,
            auto_complete_cytoplasm=True,
            fallback_dilation_radius=20,
            fallback_dilation_mode="watershed",
            fallback_membrane_channels=[],
        )
        res_ch1 = execute_group_sync("fb_ch1", seq_fallback, img, backends, device="cpu")
        assert res_ch1["cytoplasm"][20, 28] == 1
    finally:
        pb.close()
        qapp.processEvents()


def test_round18_segmentation_native_upstream_parity_and_step_widget(
    qapp, monkeypatch
):
    """Verify unclipped native upstream parity across backends and 3-mode StepWidget."""
    # Base _preprocess_channel clip=True vs clip=False (csbdeep.utils.normalize parity)
    cp_backend = CellposeBackend()
    raw_ch = np.full((32, 32), 25.0, dtype=np.float32)
    raw_ch[:16, :] = 2.0
    raw_ch[4:10, 4:10] = 200.0
    raw_ch[6, 6] = 1500.0  # Extreme outlier above 99.8th percentile

    clipped = cp_backend._preprocess_channel(
        raw_ch, gaussian_sigma=0.0, norm_pmin=1.0, norm_pmax=99.8, clip=True
    )
    unclipped = cp_backend._preprocess_channel(
        raw_ch, gaussian_sigma=0.0, norm_pmin=1.0, norm_pmax=99.8, clip=False
    )
    assert float(clipped.max()) == pytest.approx(1.0)
    assert float(clipped.min()) == pytest.approx(0.0)
    assert float(unclipped.max()) > 1.0

    p_low, p_high = np.percentile(raw_ch, [1.0, 99.8])
    expected_unclipped = (
        (raw_ch - np.float32(p_low))
        / (np.float32(p_high) - np.float32(p_low) + np.float32(1e-20))
    ).astype(np.float32)
    np.testing.assert_allclose(unclipped, expected_unclipped, atol=1e-6)

    try:
        from csbdeep.utils import normalize as csb_normalize

        np.testing.assert_allclose(
            unclipped, csb_normalize(raw_ch, 1.0, 99.8, clip=False), atol=1e-6
        )
    except ImportError:
        pass

    # Cellpose parity: min_size=15, pre_normalize_clip=False passes raw unclipped float32
    cp_defaults = cp_backend.get_default_params()
    assert cp_defaults["min_size"] == 15
    assert cp_defaults["pre_normalize_clip"] is False
    assert cp_defaults["norm_pmin"] == 1.0
    assert cp_defaults["norm_pmax"] == 99.8

    cp_calls: List[Dict[str, Any]] = []

    class _FakeCellposeModel:
        def __init__(self, **_kw):
            pass

        def eval(
            self,
            img,
            diameter=None,
            channels=None,
            channel_axis=None,
            flow_threshold=0.4,
            cellprob_threshold=0.0,
            do_3D=False,
            normalize=True,
            resample=True,
            augment=False,
            niter=None,
            min_size=15,
            max_size_fraction=0.4,
            bsize=None,
            stitch_threshold=0.0,
        ):
            cp_calls.append(
                {
                    "img": np.array(img, copy=True),
                    "min_size": min_size,
                    "normalize": normalize,
                }
            )
            hw = img.shape[-2:] if img.ndim == 3 and channel_axis == 0 else img.shape[:2]
            m = np.zeros(hw, dtype=np.int32)
            m[2:12, 2:12] = 1
            return m, [], []

    fake_cp = types.ModuleType("cellpose")
    fake_cp.__version__ = "4.0.1"
    fake_cp_models = types.ModuleType("cellpose.models")
    fake_cp_models.CellposeModel = _FakeCellposeModel
    fake_cp.models = fake_cp_models
    monkeypatch.setitem(sys.modules, "cellpose", fake_cp)
    monkeypatch.setitem(sys.modules, "cellpose.models", fake_cp_models)

    img_2ch = np.stack([raw_ch, raw_ch * 0.5], axis=0)
    cp_backend.segment(img_2ch, nuclear_channel=0, membrane_channel=None, device="cpu")
    assert len(cp_calls) == 1
    assert cp_calls[0]["min_size"] == 15
    assert cp_calls[0]["normalize"] is True
    assert float(cp_calls[0]["img"][6, 6]) == pytest.approx(1500.0)

    cp_backend.segment(
        img_2ch,
        nuclear_channel=0,
        membrane_channel=None,
        device="cpu",
        min_size=0,
        pre_normalize_clip=True,
    )
    assert cp_calls[1]["min_size"] == 0
    assert float(cp_calls[1]["img"].max()) == pytest.approx(1.0)

    # StarDist parity: use_model_default_thresholds=True, clip=False, show_tile_progress=False
    sd_backend = StardistBackend()
    sd_defaults = sd_backend.get_default_params()
    assert sd_defaults["use_model_default_thresholds"] is True
    assert sd_defaults["pre_normalize_clip"] is False

    sd_calls: List[Dict[str, Any]] = []

    class _FakeStarDist2D:
        @classmethod
        def from_pretrained(cls, _name):
            return cls()

        def predict_instances(
            self,
            img,
            prob_thresh=None,
            nms_thresh=None,
            n_tiles=None,
            sparse=True,
            scale=1.0,
            show_tile_progress=False,
        ):
            sd_calls.append(
                {
                    "img": np.array(img, copy=True),
                    "prob_thresh": prob_thresh,
                    "nms_thresh": nms_thresh,
                    "show_tile_progress": show_tile_progress,
                }
            )
            m = np.zeros(img.shape[:2], dtype=np.int32)
            m[2:12, 2:12] = 1
            return m, {}

    fake_sd = types.ModuleType("stardist")
    fake_sd_models = types.ModuleType("stardist.models")
    fake_sd_models.StarDist2D = _FakeStarDist2D
    fake_sd.models = fake_sd_models
    monkeypatch.setitem(sys.modules, "stardist", fake_sd)
    monkeypatch.setitem(sys.modules, "stardist.models", fake_sd_models)

    sd_backend.segment(img_2ch, nuclear_channel=0, membrane_channel=None, device="cpu")
    assert len(sd_calls) == 1
    assert sd_calls[0]["prob_thresh"] is None
    assert sd_calls[0]["nms_thresh"] is None
    assert sd_calls[0]["show_tile_progress"] is False
    assert float(sd_calls[0]["img"].max()) > 1.0

    sd_backend.segment(
        img_2ch,
        nuclear_channel=0,
        membrane_channel=None,
        device="cpu",
        use_model_default_thresholds=False,
        prob_thresh=0.62,
        nms_thresh=0.33,
    )
    assert sd_calls[1]["prob_thresh"] == pytest.approx(0.62)
    assert sd_calls[1]["nms_thresh"] == pytest.approx(0.33)

    # InstanSeg parity: pixel_size=None, pre_normalize_clip=False
    is_backend = InstanSegBackend()
    is_defaults = is_backend.get_default_params()
    assert is_defaults["pixel_size"] is None
    assert is_defaults["pre_normalize_clip"] is False

    import torch

    is_calls: List[Dict[str, Any]] = []

    class _FakeInstanSeg:
        def __init__(self, *_a, **_kw):
            pass

        def eval_medium_image(
            self,
            img_tensor,
            pixel_size=None,
            normalise=True,
            target="auto",
            **_extra,
        ):
            is_calls.append(
                {
                    "img": img_tensor.detach().cpu().numpy().copy(),
                    "pixel_size": pixel_size,
                    "normalise": normalise,
                    "target": target,
                }
            )
            h_i, w_i = img_tensor.shape[-2:]
            out = torch.zeros((1, 2, h_i, w_i), dtype=torch.int32)
            out[0, 0, 4:10, 4:10] = 1
            out[0, 1, 2:12, 2:12] = 1
            return (out,)

    fake_is = types.ModuleType("instanseg")
    fake_is.InstanSeg = _FakeInstanSeg
    monkeypatch.setitem(sys.modules, "instanseg", fake_is)

    is_backend.segment(img_2ch, nuclear_channel=0, membrane_channel=1, device="cpu")
    assert len(is_calls) == 1
    assert is_calls[0]["pixel_size"] is None
    assert is_calls[0]["normalise"] is False
    assert is_calls[0]["img"].dtype == np.float32
    p_lo_is, p_hi_is = np.percentile(raw_ch, [0.1, 99.9])
    denom_is = np.float32(max(1e-3, float(p_hi_is) - float(p_lo_is)))
    expected_is_peak = float((np.float32(1500.0) - np.float32(p_lo_is)) / denom_is)
    assert float(is_calls[0]["img"][0, 0, 6, 6]) == pytest.approx(expected_is_peak, rel=1e-5)

    is_backend.segment(
        img_2ch,
        nuclear_channel=0,
        membrane_channel=1,
        device="cpu",
        pixel_size=0.0,
        normalise=False,
    )
    assert is_calls[1]["pixel_size"] is None
    assert is_calls[1]["normalise"] is False
    assert float(is_calls[1]["img"][0, 0, 6, 6]) == pytest.approx(1500.0)

    # CellSAM parity default
    assert CellSAMBackend().get_default_params()["pre_normalize_clip"] is False

    # StepWidget 3-mode STEP_TYPES + native parity defaults + PipelineBuilderWidget button text
    expected_types = [
        "Nuclear (Base)",
        "Cytoplasm (Sequential)",
        "Independent (Whole-Cell / Dual)",
    ]
    assert StepWidget.STEP_TYPES == expected_types

    markers = ["DAPI", "PanCK", "CD45"]
    sw = StepWidget(["Cellpose", "StarDist", "InstanSeg", "CellSAM"], markers)
    pb = PipelineBuilderWidget()
    try:
        sw.show()
        qapp.processEvents()

        assert [sw.combo_type.itemText(i) for i in range(sw.combo_type.count())] == expected_types
        assert sw.spin_min_cell_area.value() == 0.0
        assert sw.spin_min_cell_area.specialValueText() == "Off"
        assert sw.spin_cp_min_size.value() == 15
        assert sw.chk_sd_model_defaults.isChecked() is True
        assert sw.spin_is_pixel_size.value() == 0.0
        assert sw.spin_is_pixel_size.specialValueText() == "Auto"
        assert sw.chk_pre_normalize_clip.isChecked() is False

        sw.combo_method.setCurrentText("InstanSeg")
        sw.combo_type.setCurrentText("Independent (Whole-Cell / Dual)")
        qapp.processEvents()
        cfg_ind = sw.get_step_config(markers)
        assert cfg_ind.rule == "Independent"
        assert cfg_ind.params["pixel_size"] is None
        assert cfg_ind.params["pre_normalize_clip"] is False
        assert sw.lbl_mem.isVisible() is True

        assert pb.btn_load_saved_masks.text() == "Load Saved Masks"
        assert "..." not in pb.btn_load_saved_masks.text()
        assert "\u2026" not in pb.btn_load_saved_masks.text()
    finally:
        sw.close()
        pb.close()
        qapp.processEvents()


class _DummySignal:
    def __init__(self) -> None:
        self._callbacks = []

    def connect(self, fn) -> None:
        self._callbacks.append(fn)

    def emit(self, event=None) -> None:
        for cb in list(self._callbacks):
            cb(event)


class _DummyLayer:
    def __init__(self, data, name: str, layer_type: str = "image", **kwargs) -> None:
        self.data = data
        self.name = name
        self.layer_type = layer_type
        self.visible = bool(kwargs.get("visible", True))
        self.opacity = float(kwargs.get("opacity", 1.0))
        self.scale = kwargs.get("scale", (1.0, 1.0))
        self.translate = kwargs.get("translate", (0.0, 0.0))
        self.metadata = dict(kwargs.get("metadata", {}))
        self.mode = "pan_zoom"
        self.events = SimpleNamespace(
            data=_DummySignal(),
            visible=_DummySignal(),
            opacity=_DummySignal(),
            contrast_limits=_DummySignal(),
        )


class _FakeLayerList(list):
    def __init__(self) -> None:
        super().__init__()
        self.selection = set()

    def __contains__(self, item) -> bool:
        if isinstance(item, str):
            return any(lyr.name == item for lyr in self)
        return super().__contains__(item)

    def __getitem__(self, item):
        if isinstance(item, str):
            for lyr in self:
                if lyr.name == item:
                    return lyr
            raise KeyError(item)
        return super().__getitem__(item)

    def remove(self, item) -> None:
        if isinstance(item, str):
            item = self[item]
        super().remove(item)


class _FakeViewer:
    def __init__(self) -> None:
        self.layers = _FakeLayerList()
        self.camera = SimpleNamespace(
            center=(48.0, 48.0), zoom=1.0, mouse_pan=True, mouse_zoom=True
        )
        self.mouse_drag_callbacks = []
        self.mouse_double_click_callbacks = []

    def add_image(self, data, name: str = "Image", **kwargs) -> _DummyLayer:
        lyr = _DummyLayer(data, name=name, layer_type="image", **kwargs)
        self.layers.append(lyr)
        return lyr

    def add_labels(self, data, name: str = "Labels", **kwargs) -> _DummyLayer:
        lyr = _DummyLayer(data, name=name, layer_type="labels", **kwargs)
        self.layers.append(lyr)
        return lyr

    def add_shapes(self, data, name: str = "Shapes", **kwargs) -> _DummyLayer:
        lyr = _DummyLayer(list(data), name=name, layer_type="shapes", **kwargs)
        self.layers.append(lyr)
        return lyr

    def add_points(self, data, name: str = "Points", **kwargs) -> _DummyLayer:
        lyr = _DummyLayer(data, name=name, layer_type="points", **kwargs)
        self.layers.append(lyr)
        return lyr


def _build_segmentation_test_scene():
    """Create (4, 96, 96) synthetic image and Cellpose vs StarDist masks covering all QC classes."""
    rng = np.random.default_rng(101)
    img = rng.uniform(1.0, 3.0, size=(4, 96, 96)).astype(np.float32)

    nuc_cp = np.zeros((96, 96), dtype=np.uint32)
    cyto_cp = np.zeros((96, 96), dtype=np.uint32)
    nuc_sd = np.zeros((96, 96), dtype=np.uint32)

    # 1. Agreed cell
    nuc_cp[6:16, 6:16] = 1
    cyto_cp[4:18, 4:18] = 1
    nuc_sd[6:16, 6:16] = 1

    # 2. Split cell (1 in Cellpose -> 2 in StarDist)
    nuc_cp[6:20, 26:46] = 2
    cyto_cp[4:22, 24:48] = 2
    nuc_sd[6:20, 26:36] = 2
    nuc_sd[6:20, 36:46] = 3

    # 3. Merge cell (2 in Cellpose -> 1 in StarDist)
    nuc_cp[30:44, 6:16] = 3
    nuc_cp[30:44, 16:26] = 4
    cyto_cp[28:46, 5:16] = 3
    cyto_cp[28:46, 16:27] = 4
    nuc_sd[30:44, 6:26] = 4

    # 4. Boundary Shift cell (10x10 shifted by 3 px -> IoU = 70/130 ~= 0.538)
    nuc_cp[56:66, 10:20] = 5
    cyto_cp[54:68, 8:22] = 5
    nuc_sd[56:66, 13:23] = 5

    # 5. Model-Exclusive in Cellpose + Orphan exclusive in StarDist
    nuc_cp[74:84, 10:20] = 6
    cyto_cp[72:86, 8:22] = 6
    nuc_sd[74:84, 70:80] = 6

    # Populate marker fluorescence signals (DAPI, PanCK, CD3, CD8)
    img[0, nuc_cp > 0] = 25.0
    img[1, (cyto_cp == 1) | (cyto_cp == 2)] = 30.0
    img[2, (cyto_cp >= 3) & (cyto_cp <= 5)] = 28.0
    img[3, cyto_cp == 6] = 32.0

    markers = ["DAPI", "PanCK", "CD3", "CD8"]
    seg_results = {
        "Cellpose": {"nuclear": nuc_cp, "cytoplasm": cyto_cp},
        "StarDist": {"nuclear": nuc_sd, "cytoplasm": None},
    }
    return img, markers, seg_results


@pytest.mark.slow_regression
def test_controller_sync_segmentation_sources_and_auto_preview(qapp):
    """Verify active mask visibility sync, sampleSelected clearing, and 400ms auto-preview."""
    img, markers, seg_results = _build_segmentation_test_scene()
    viewer = _FakeViewer()
    state = ViewerAppState()
    state.raw_image = img
    state.markers = markers
    state.current_sample_name = "Core_A1"

    cw = ImageControlWidget(viewer=None)
    seg_panel = SegmentationPanelWidget()
    seg_panel.update_channel_dropdowns(markers)
    dp = seg_panel.disagreement_panel
    fp = seg_panel.feature_panel
    legend = ViewerLegendWidget(viewer)

    ctx = AppContext(
        viewer=viewer,
        state=state,
        control_widget=cw,
        segmentation_panel=seg_panel,
        disagreement_panel=dp,
        feature_panel=fp,
        legend_widget=legend,
        added_legend_entries=set(),
        flagged_cells=[],
        current_issue_idx=-1,
    )
    review_svc = ReviewService(ctx)
    ctx.review_svc = review_svc
    seg_panel.ctx = ctx

    class _ControllerHarness(ViewerController):
        def __init__(self) -> None:
            pass

    ctrl = _ControllerHarness()
    ctrl.viewer = viewer
    ctrl.state = state
    ctrl.control_widget = cw
    ctrl.comparison_widget = cw.comparison_widget
    ctrl.segmentation_panel = seg_panel
    ctrl.disagreement_panel = dp
    ctrl.feature_panel = fp
    ctrl.legend_widget = legend
    ctrl.added_legend_entries = ctx.added_legend_entries
    ctrl.phenotyper_panel = MagicMock()
    ctrl.marker_widget = MagicMock()
    ctrl.analyzer_panel = None
    ctrl.review_svc = review_svc
    ctrl._ctx = ctx
    ctrl.image_svc = MagicMock()
    ctrl.image_svc.on_sample_selected.side_effect = lambda _s: state.reset_sample_state()
    ctrl.color_svc = MagicMock()
    ctrl.annotation_svc = MagicMock()
    ctrl.boundary_svc = MagicMock()
    ctrl.batch_svc = MagicMock()
    ctrl.multi_sample_svc = MagicMock()

    ctrl._bind_control_signals()
    ctrl._bind_disagreement_signals()
    ctrl._bind_feature_signals()

    # Run group completions: _on_group_complete adds layers with visible=False, then
    # _sync_segmentation_sources() routes through review_svc.set_active_mask_layers().
    ctrl._on_group_complete("Cellpose", seg_results["Cellpose"])
    assert state.active_segmentation_method == "Cellpose"
    assert viewer.layers["Cellpose Nuclear Mask"].visible is True
    assert viewer.layers["Cellpose Cyto Mask"].visible is True

    ctrl._on_group_complete("StarDist", seg_results["StarDist"])
    ctrl._on_all_segmentations_complete()
    assert viewer.layers["Cellpose Nuclear Mask"].visible is True
    assert viewer.layers["Cellpose Cyto Mask"].visible is True
    assert viewer.layers["StarDist Nuclear Mask"].visible is False
    assert dp.get_active_method() == "Cellpose"
    assert fp.get_selected_mask_source() == "Cellpose"

    # Switching active method via DisagreementPanel updates viewer layer visibility
    dp.combo_active_method.setCurrentText("StarDist")
    assert state.active_segmentation_method == "StarDist"
    assert viewer.layers["StarDist Nuclear Mask"].visible is True
    assert viewer.layers["Cellpose Nuclear Mask"].visible is False
    assert viewer.layers["Cellpose Cyto Mask"].visible is False

    # Selecting a new sample clears stale mask source combos via _sync_segmentation_sources()
    cw.sampleSelected.emit("Core_B2")
    assert state.active_segmentation_method is None
    assert dp.combo_active_method.count() == 0
    assert dp.combo_ref_method.count() == 0
    assert fp.combo_active_mask.count() == 0

    # Verify PipelineBuilderWidget 400 ms chk_auto_preview debounce & coalescing
    pb = seg_panel.pipeline_builder
    emitted_previews = []
    pb.previewRoiRequested.connect(lambda g, s: emitted_previews.append((g, s)))

    step0 = pb.tab_widget.widget(0).step_widgets[0]
    pb.chk_auto_preview.setChecked(False)
    step0.spin_cp_diam.setValue(30)
    assert pb._preview_timer.interval() == 400
    assert not pb._preview_timer.isActive()
    assert len(emitted_previews) == 0

    pb.chk_auto_preview.setChecked(True)
    step0.spin_cp_diam.setValue(32)
    step0.spin_cp_diam.setValue(38)
    assert pb._preview_timer.isActive()
    assert len(emitted_previews) == 0

    loop = QEventLoop()
    pb.previewRoiRequested.connect(lambda *_args: loop.quit())
    QTimer.singleShot(1500, loop.quit)
    loop.exec()
    assert len(emitted_previews) == 1
    assert emitted_previews[0][0] == pb.tab_widget.tabText(0)
    assert emitted_previews[0][1][0].params["diameter"] == 38.0

    pb.chk_auto_preview.setChecked(False)
    pb._preview_timer.stop()
    seg_panel.close()
    cw.close()
    legend.close()
    qapp.processEvents()


def test_round22_segmentation_backend_guards_and_models(monkeypatch):
    """Verify Round 22 Cellpose v4/v3 model discovery, StarDist scale/channel guards, and CellSAM blank ROI."""
    # 1. get_supported_cellpose_models on mocked v4 (no dinov3 vs dinov3) and mocked v3
    class _FakeV4Model:
        def eval(self, img, channel_axis=None):
            return None

    class _FakeV3Model:
        def eval(self, img, channels=None):
            return None

    fake_models_v4 = types.ModuleType("cellpose.models")
    fake_models_v4.CellposeModel = _FakeV4Model
    fake_models_v4.MODEL_NAMES = ["cpsam_v2", "cpsam"]
    fake_models_v4.MODEL_DIR = None
    fake_cp_v4 = types.ModuleType("cellpose")
    fake_cp_v4.models = fake_models_v4
    monkeypatch.setitem(sys.modules, "cellpose", fake_cp_v4)
    monkeypatch.setitem(sys.modules, "cellpose.models", fake_models_v4)
    monkeypatch.setitem(sys.modules, "dinov3", None)
    assert get_supported_cellpose_models() == ["cpsam_v2", "cpsam"]

    monkeypatch.setitem(sys.modules, "dinov3", types.ModuleType("dinov3"))
    assert get_supported_cellpose_models() == ["cpsam_v2", "cpsam", "cpdino", "cpdino-vitb"]

    fake_models_v3 = types.ModuleType("cellpose.models")
    fake_models_v3.CellposeModel = _FakeV3Model
    monkeypatch.setitem(sys.modules, "cellpose.models", fake_models_v3)
    fake_cp_v4.models = fake_models_v3
    assert get_supported_cellpose_models() == ["cyto3", "nuclei"]

    # Restore v4 mock and check CellposeBackend bsize=256 clamp + explicit cpsam retention
    fake_cp_v4.models = fake_models_v4
    monkeypatch.setitem(sys.modules, "cellpose.models", fake_models_v4)
    cp_init = []
    cp_eval = []

    class _RecordingV4Model:
        def __init__(self, gpu=False, device=None, pretrained_model=None):
            cp_init.append(pretrained_model)

        def eval(self, img, channel_axis=None, bsize=None, **_kw):
            cp_eval.append(bsize)
            return np.zeros(img.shape[-2:], dtype=np.uint32), None, None

    fake_models_v4.CellposeModel = _RecordingV4Model
    cp = CellposeBackend()
    img2d = np.ones((2, 32, 32), dtype=np.float32)
    cp.segment(img2d, 0, None, model_type="cpsam", bsize=512, device="cpu")
    assert cp_init[-1] == "cpsam"
    assert cp_eval[-1] == 256

    # 2. StarDist scale=None when scale==1.0 and error for n_channel_in > 1 on 2D plane
    sd_kw = []

    class _FakeStarDist2D:
        def __init__(self, n_ch):
            self.config = SimpleNamespace(n_channel_in=n_ch)

        @classmethod
        def from_pretrained(cls, name):
            return cls(3 if "he" in name else 1)

        def predict_instances(self, img, **kwargs):
            sd_kw.append(dict(kwargs))
            return np.zeros(img.shape, dtype=np.int32), {}

    fake_sd_models = types.ModuleType("stardist.models")
    fake_sd_models.StarDist2D = _FakeStarDist2D
    fake_sd = types.ModuleType("stardist")
    fake_sd.models = fake_sd_models
    monkeypatch.setitem(sys.modules, "stardist", fake_sd)
    monkeypatch.setitem(sys.modules, "stardist.models", fake_sd_models)

    sd = StardistBackend()
    sd.segment(img2d, 0, None, model_name="2D_versatile_fluo", scale=1.0)
    assert sd_kw[-1]["scale"] is None
    with pytest.raises(ValueError, match="requires 3 input channels"):
        sd.segment(img2d, 0, None, model_name="2D_versatile_he", scale=1.0)

    # 3. CellSAM model_name forwarding, mps->cpu coercion, and blank-ROI None return guard
    cs_models = []

    class _FakeSam:
        def to(self, _dev):
            return self

    fake_cs = types.ModuleType("cellSAM")
    fake_cs.get_model = lambda model="cellsam_general": (cs_models.append(model) or _FakeSam())
    fake_cs.segment_cellular_image = lambda *a, **kw: (None, None, None)
    monkeypatch.setitem(sys.modules, "cellSAM", fake_cs)

    cs = CellSAMBackend()
    out_blank = cs.segment(
        img2d,
        0,
        None,
        device="mps",
        model_name="cellsam_extra",
        use_wsi="false",
    )
    assert cs_models == ["cellsam_extra"]
    assert out_blank["nuclear"].shape == (32, 32)
    assert out_blank["nuclear"].dtype == np.uint32
    assert int(np.max(out_blank["nuclear"])) == 0


@pytest.mark.slow_regression
def test_round29_headless_openmp_subprocess_and_cache_env(
    repo_root: Path, tmp_path: Path, monkeypatch
):
    """Verify subprocess scipy.ndimage + segmentation + torch import and writable cache env."""
    stripped_keys = (
        "KMP_DUPLICATE_LIB_OK",
        "OMP_NUM_THREADS",
        "IRIS_DATA_DIR",
        "KERAS_HOME",
        "CELLPOSE_LOCAL_MODELS_PATH",
        "INSTANSEG_MODEL_PATH",
        "INSTANSEG_BIOIMAGEIO_PATH",
        "TORCH_HOME",
        "HF_HOME",
    )

    home_default = tmp_path / "home_default"
    home_default.mkdir(parents=True, exist_ok=True)
    env_default = os.environ.copy()
    for key in stripped_keys:
        env_default.pop(key, None)
    env_default["HOME"] = str(home_default)
    if "LOCALAPPDATA" in env_default:
        local_app = tmp_path / "local_appdata"
        local_app.mkdir(parents=True, exist_ok=True)
        env_default["LOCALAPPDATA"] = str(local_app)
    env_default["PYTHONPATH"] = (
        str(repo_root / "src") + os.pathsep + env_default.get("PYTHONPATH", "")
    )

    probe_default = "\n".join(
        [
            "import os, sys, scipy.ndimage, iris_viewer.engine.segmentation as seg, torch",
            "assert 'torch' in sys.modules and scipy.ndimage is not None",
            "if sys.platform in ('darwin', 'win32'):",
            "    assert os.environ.get('KMP_DUPLICATE_LIB_OK') == 'TRUE'",
            "    assert os.environ.get('OMP_NUM_THREADS') == '1'",
            "cfg = seg.configure_segmentation_env()",
            "assert 'KERAS_HOME' not in os.environ",
            "assert 'KERAS_HOME' not in cfg",
            (
                "for k in ('CELLPOSE_LOCAL_MODELS_PATH', 'INSTANSEG_MODEL_PATH', "
                "'INSTANSEG_BIOIMAGEIO_PATH', 'TORCH_HOME', 'HF_HOME'):"
            ),
            "    val = os.environ.get(k, '')",
            "    assert val and os.path.isdir(val) and os.access(val, os.W_OK), (k, val)",
            "print('SUBPROC_DEFAULT_ENV_OK')",
        ]
    )
    proc_default = subprocess.run(
        [sys.executable, "-c", probe_default],
        cwd=str(repo_root),
        env=env_default,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_default.returncode == 0, (
        f"STDOUT:\n{proc_default.stdout}\nSTDERR:\n{proc_default.stderr}"
    )
    assert "SUBPROC_DEFAULT_ENV_OK" in proc_default.stdout

    iris_data_dir = tmp_path / "iris_data"
    env_data_dir = dict(env_default)
    env_data_dir["IRIS_DATA_DIR"] = str(iris_data_dir)
    probe_data_dir = (
        "import os, scipy.ndimage, iris_viewer.engine.segmentation as seg, torch; "
        "cfg = seg.configure_segmentation_env(); "
        f"expected_keras = {str(iris_data_dir / 'keras')!r}; "
        "assert os.environ.get('KERAS_HOME') == expected_keras; "
        "assert cfg.get('KERAS_HOME') == expected_keras; "
        "assert os.path.isdir(expected_keras) and os.access(expected_keras, os.W_OK); "
        "print('SUBPROC_IRIS_DATA_DIR_OK')"
    )
    proc_data_dir = subprocess.run(
        [sys.executable, "-c", probe_data_dir],
        cwd=str(repo_root),
        env=env_data_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_data_dir.returncode == 0, (
        f"STDOUT:\n{proc_data_dir.stdout}\nSTDERR:\n{proc_data_dir.stderr}"
    )
    assert "SUBPROC_IRIS_DATA_DIR_OK" in proc_data_dir.stdout

    custom_keras = tmp_path / "explicit_keras"
    monkeypatch.setenv("IRIS_DATA_DIR", str(tmp_path / "iris_data_2"))
    monkeypatch.setenv("KERAS_HOME", str(custom_keras))
    for k in (
        "CELLPOSE_LOCAL_MODELS_PATH",
        "INSTANSEG_MODEL_PATH",
        "INSTANSEG_BIOIMAGEIO_PATH",
        "TORCH_HOME",
        "HF_HOME",
    ):
        monkeypatch.delenv(k, raising=False)
    resolved = configure_segmentation_env()
    assert os.environ["KERAS_HOME"] == str(custom_keras)
    assert resolved["KERAS_HOME"] == str(custom_keras)


def test_round29_cellpose_cpdino_guard_and_mps_fallback(monkeypatch):
    """Verify cpdino raises clear RuntimeError without CPU retry when dinov3 is absent."""
    init_devices: List[str] = []
    eval_devices: List[str] = []
    mode = {"behavior": "ok"}

    class _FakeCellposeModel:
        def __init__(self, gpu=False, device=None, pretrained_model=None, model_type=None):
            dev_str = str(device)
            init_devices.append(dev_str)
            self._dev_str = dev_str
            if mode["behavior"] == "mps_init_fail" and dev_str == "mps":
                raise RuntimeError("MPS device initialization failed")

        def eval(self, img, channel_axis=None, **_kw):
            eval_devices.append(self._dev_str)
            if mode["behavior"] == "mps_eval_fail" and self._dev_str == "mps":
                raise RuntimeError("MPS kernel unsupported")
            if mode["behavior"] == "dinov3_eval_fail":
                raise ModuleNotFoundError("No module named 'dinov3'")
            mask = np.zeros(img.shape[-2:], dtype=np.uint32)
            mask[4:12, 4:12] = 1
            return mask, None, None

    fake_cp_models = types.ModuleType("cellpose.models")
    fake_cp_models.CellposeModel = _FakeCellposeModel
    fake_cp_models.MODEL_NAMES = ["cpsam_v2", "cpsam", "cpdino", "cpdino-vitb"]
    fake_cp_models.MODEL_DIR = None
    fake_cp = types.ModuleType("cellpose")
    fake_cp.models = fake_cp_models

    fake_torch = types.ModuleType("torch")
    fake_torch.device = lambda name: name
    fake_torch.backends = SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True))
    fake_torch.cuda = SimpleNamespace(is_available=lambda: False)
    fake_torch.mps = SimpleNamespace(empty_cache=lambda: None)

    monkeypatch.setitem(sys.modules, "cellpose", fake_cp)
    monkeypatch.setitem(sys.modules, "cellpose.models", fake_cp_models)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "dinov3", None)

    assert _select_v4_model(["cpdino", "cpsam_v2", "cpsam"]) == "cpsam_v2"

    img = np.ones((2, 24, 24), dtype=np.float32)
    backend = CellposeBackend()
    with pytest.raises(RuntimeError, match="dinov3"):
        backend.segment(img, 0, None, model_type="cpdino", device="mps")
    assert init_devices == []

    monkeypatch.setitem(sys.modules, "dinov3", types.ModuleType("dinov3"))
    mode["behavior"] = "dinov3_eval_fail"
    backend_eval_guard = CellposeBackend()
    with pytest.raises(RuntimeError, match="dinov3"):
        backend_eval_guard.segment(img, 0, None, model_type="cpdino-vitb", device="mps")
    assert init_devices == ["mps"]

    init_devices.clear()
    eval_devices.clear()
    mode["behavior"] = "mps_init_fail"
    backend_init_fb = CellposeBackend()
    res_init = backend_init_fb.segment(img, 0, None, model_type="cpsam_v2", device="mps")
    assert init_devices == ["mps", "cpu"]
    assert eval_devices == ["cpu"]
    assert backend_init_fb._cached_device == "cpu"
    assert res_init["nuclear"].dtype == np.uint32
    assert int(res_init["nuclear"].max()) == 1

    init_devices.clear()
    eval_devices.clear()
    mode["behavior"] = "mps_eval_fail"
    backend_eval_fb = CellposeBackend()
    res_eval = backend_eval_fb.segment(img, 0, None, model_type="cpsam_v2", device="mps")
    assert init_devices == ["mps", "cpu"]
    assert eval_devices == ["mps", "cpu"]
    assert backend_eval_fb._cached_device == "cpu"
    assert res_eval["nuclear"].dtype == np.uint32
    assert int(res_eval["nuclear"].max()) == 1


def test_round29_instanseg_lock_resolution_and_stepwidget_pixel_size(
    qapp, monkeypatch, tmp_path
):
    """Verify _QUANTILE_LOCK + torch.quantile restore, BioImage.IO/local .pt, and StepWidget."""
    bio_root = tmp_path / "bioimageio"
    ver_dir = bio_root / "fluorescence_nuclei_and_cells" / "0.1.0"
    ver_dir.mkdir(parents=True)
    bio_ckpt = ver_dir / "instanseg.pt"
    bio_ckpt.write_bytes(b"bioimageio_jit")

    other_ver_dir = bio_root / "brightfield_nuclei" / "0.2.1"
    other_ver_dir.mkdir(parents=True)
    (other_ver_dir / "instanseg.pt").write_bytes(b"bf_jit")

    monkeypatch.setenv("INSTANSEG_BIOIMAGEIO_PATH", str(bio_root))
    assert _resolve_instanseg_model_and_target(
        "fluorescence_nuclei_and_cells", skip_nuclear=False
    ) == ("fluorescence_nuclei_and_cells", "all_outputs")
    assert _resolve_instanseg_model_and_target(
        "fluorescence_nuclei_and_cells", skip_nuclear=True
    ) == ("fluorescence_nuclei_and_cells", "cells")
    assert _resolve_instanseg_model_and_target("brightfield_nuclei", skip_nuclear=True) == (
        "brightfield_nuclei",
        "cells",
    )
    assert _find_instanseg_cached_weights("fluorescence_nuclei_and_cells") == str(bio_ckpt)

    local_pt = tmp_path / "custom_instanseg.pt"
    local_pt.write_bytes(b"local_pt")
    local_dir = tmp_path / "instanseg_dir_model"
    local_dir.mkdir()
    local_dir_pt = local_dir / "instanseg.pt"
    local_dir_pt.write_bytes(b"dir_pt")
    assert _resolve_instanseg_model_and_target(str(local_pt), skip_nuclear=False) == (
        str(local_pt),
        "all_outputs",
    )
    assert _resolve_instanseg_model_and_target(str(local_dir), skip_nuclear=True) == (
        str(local_dir),
        "cells",
    )

    jit_calls: List[tuple[str, Any]] = []
    instanseg_inits: List[Any] = []
    lock_states_in_eval: List[bool] = []
    quantile_replaced_in_eval: List[bool] = []
    eval_normalise_flags: List[Any] = []
    eval_input_dtypes: List[np.dtype] = []
    raise_in_eval = {"flag": False}
    sentinel_jit = object()

    def _orig_quantile(inp, q, **_kw):
        return inp

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def unsqueeze(self, dim: int):
            return _FakeTensor(np.expand_dims(self._arr, axis=dim))

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = "float32"
    fake_torch.float64 = "float64"
    fake_torch.Tensor = _FakeTensor
    fake_torch.from_numpy = lambda arr: _FakeTensor(np.asarray(arr))
    fake_torch.quantile = _orig_quantile
    fake_torch.backends = SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False))
    fake_torch.cuda = SimpleNamespace(is_available=lambda: False)
    fake_torch.jit = SimpleNamespace(
        load=lambda path, map_location="cpu": (
            jit_calls.append((path, map_location)) or sentinel_jit
        )
    )

    class _FakeInstanSeg:
        def __init__(self, model_arg, device="cpu", verbosity=0):
            instanseg_inits.append((model_arg, device, verbosity))

        def eval_medium_image(self, inp, **kw):
            other_thread_acquired: List[bool] = []

            def _probe() -> None:
                got = _QUANTILE_LOCK.acquire(blocking=False)
                other_thread_acquired.append(got)
                if got:
                    _QUANTILE_LOCK.release()

            probe_t = threading.Thread(target=_probe)
            probe_t.start()
            probe_t.join(timeout=5.0)
            lock_states_in_eval.append(not other_thread_acquired[0])
            quantile_replaced_in_eval.append(fake_torch.quantile is not _orig_quantile)
            eval_normalise_flags.append(kw.get("normalise"))
            eval_input_dtypes.append(inp.numpy().dtype)
            if raise_in_eval["flag"]:
                raise ValueError("synthetic eval failure")
            h, w = inp.numpy().shape[-2:]
            out = np.zeros((1, 2, h, w), dtype=np.int32)
            out[0, 0, 5:15, 5:15] = 1
            out[0, 1, 3:18, 3:18] = 1
            return (_FakeTensor(out),)

    fake_is = types.ModuleType("instanseg")
    fake_is.InstanSeg = _FakeInstanSeg

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "instanseg", fake_is)

    img = np.ones((2, 32, 32), dtype=np.uint16) * 50
    be_pt = InstanSegBackend()
    res = be_pt.segment(img, 0, 1, device="cpu", model_name=str(local_pt))
    assert jit_calls == [(str(local_pt), "cpu")]
    assert instanseg_inits == [(sentinel_jit, "cpu", 0)]
    assert lock_states_in_eval == [False]
    assert quantile_replaced_in_eval == [False]
    assert eval_normalise_flags == [False]
    assert eval_input_dtypes == [np.float32]
    assert fake_torch.quantile is _orig_quantile
    assert set(np.unique(res["nuclear"]).tolist()) == {0, 1}
    assert set(np.unique(res["cytoplasm"]).tolist()) == {0, 1}

    got_lock = _QUANTILE_LOCK.acquire(blocking=False)
    assert got_lock is True
    _QUANTILE_LOCK.release()

    raise_in_eval["flag"] = True
    be_dir = InstanSegBackend()
    with pytest.raises(ValueError, match="synthetic eval failure"):
        be_dir.segment(img, 0, 1, device="cpu", model_name=str(local_dir))
    assert jit_calls[-1] == (str(local_dir_pt), "cpu")
    assert fake_torch.quantile is _orig_quantile

    sw = StepWidget(["InstanSeg", "Cellpose"], ["DAPI", "PanCK"])
    try:
        sw.combo_type.setCurrentText("Independent (Whole-Cell / Dual)")
        sw.combo_method.setCurrentText("InstanSeg")
        qapp.processEvents()

        assert sw.spin_is_pixel_size.value() == pytest.approx(0.0)
        assert sw.get_step_config(["DAPI", "PanCK"]).params["pixel_size"] is None

        sw.set_scale_calibration(0.65, True)
        assert sw.spin_is_pixel_size.value() == pytest.approx(0.65)
        assert sw.get_step_config(["DAPI", "PanCK"]).params["pixel_size"] == pytest.approx(0.65)

        sw.spin_is_pixel_size.setValue(0.0)
        assert sw.get_step_config(["DAPI", "PanCK"]).params["pixel_size"] == pytest.approx(0.65)

        sw.spin_is_pixel_size.setValue(0.325)
        assert sw.get_step_config(["DAPI", "PanCK"]).params["pixel_size"] == pytest.approx(0.325)

        sw.spin_is_pixel_size.setValue(0.0)
        sw.set_scale_calibration(0.65, False)
        assert sw.get_step_config(["DAPI", "PanCK"]).params["pixel_size"] is None
    finally:
        sw.close()
        qapp.processEvents()


def test_round29_stardist_availability_env_guards_and_symlink_fallback(
    monkeypatch, tmp_path
):
    """Verify StarDist availability checks, TF/Keras env guards, and WinError 1314 recovery."""
    sd_pkg_dir = tmp_path / "fake_stardist_pkg"
    sd_pkg_dir.mkdir()
    (sd_pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    fake_sd_no_cext = types.ModuleType("stardist")
    fake_sd_no_cext.__file__ = str(sd_pkg_dir / "__init__.py")
    fake_csbdeep = types.ModuleType("csbdeep")
    growth_calls: List[tuple[Any, bool]] = []
    fake_tf = types.ModuleType("tensorflow")
    fake_tf.config = SimpleNamespace(
        list_physical_devices=lambda dev: ["GPU:0"] if dev == "GPU" else [],
        experimental=SimpleNamespace(
            set_memory_growth=lambda gpu, val: growth_calls.append((gpu, val))
        ),
    )

    monkeypatch.setitem(sys.modules, "stardist", fake_sd_no_cext)
    monkeypatch.setitem(sys.modules, "csbdeep", fake_csbdeep)
    monkeypatch.setitem(sys.modules, "tensorflow", fake_tf)
    monkeypatch.delitem(sys.modules, "stardist.lib.stardist2d", raising=False)
    assert _has_stardist_cext() is False
    assert StardistBackend().is_available() is False

    monkeypatch.setitem(
        sys.modules, "stardist.lib.stardist2d", types.ModuleType("stardist.lib.stardist2d")
    )
    assert _has_stardist_cext() is True
    assert StardistBackend().is_available() is True

    monkeypatch.setitem(sys.modules, "csbdeep", None)
    assert StardistBackend().is_available() is False

    monkeypatch.setitem(sys.modules, "csbdeep", fake_csbdeep)
    monkeypatch.setitem(sys.modules, "stardist.lib.stardist2d", None)
    assert StardistBackend().is_available() is False

    monkeypatch.setenv("KERAS_BACKEND", "torch")
    monkeypatch.setenv("TF_USE_LEGACY_KERAS", "1")
    monkeypatch.setitem(sys.modules, "tf_keras", None)
    _prepare_tensorflow_and_keras_env()
    assert os.environ["KERAS_BACKEND"] == "tensorflow"
    assert os.environ["TF_USE_LEGACY_KERAS"] == "0"
    assert growth_calls == [("GPU:0", True)]

    monkeypatch.setenv("TF_USE_LEGACY_KERAS", "1")
    monkeypatch.setitem(sys.modules, "tf_keras", types.ModuleType("tf_keras"))
    _prepare_tensorflow_and_keras_env()
    assert os.environ["TF_USE_LEGACY_KERAS"] == "1"

    keras_home = tmp_path / "keras_home"
    monkeypatch.setenv("KERAS_HOME", str(keras_home))
    base_dir = keras_home / "models" / "StarDist2D" / "2D_versatile_fluo"
    extracted = base_dir / "2D_versatile_fluo_extracted"
    extracted.mkdir(parents=True)
    (extracted / "config.json").write_text('{"n_channel_in": 1}', encoding="utf-8")
    (extracted / "weights_best.h5").write_bytes(b"sd_weights")

    class _FakeStarDist2D:
        def __init__(self, config, name=None, basedir=None):
            self.init_args = (config, name, basedir)

        @classmethod
        def from_pretrained(cls, _name):
            raise OSError("WinError 1314: A required privilege is not held by the client")

    recovered = _load_stardist_pretrained_safe(_FakeStarDist2D, "2D_versatile_fluo")
    target_dir = base_dir / "2D_versatile_fluo"
    assert (target_dir / "config.json").is_file()
    assert (target_dir / "weights_best.h5").read_bytes() == b"sd_weights"
    assert recovered.init_args == (None, "2D_versatile_fluo", str(base_dir))

    with pytest.raises(OSError, match="WinError 1314"):
        _load_stardist_pretrained_safe(_FakeStarDist2D, "2D_missing_model")


def test_round29_watershed_nan_inf_and_all_zero_sanitization():
    """Verify NaN/Inf/all-zero membrane sanitization in backend and pipeline watershed."""
    backend = _DummyBackend()
    nuc = np.zeros((48, 48), dtype=np.uint32)
    nuc[10:16, 10:16] = 1
    nuc[30:36, 30:36] = 2

    mem_zeros = np.zeros((48, 48), dtype=np.float32)
    mem_const = np.full((48, 48), 5.0, dtype=np.float32)
    mem_all_nan = np.full((48, 48), np.nan, dtype=np.float32)
    mem_mixed_nonfinite = np.full((48, 48), np.nan, dtype=np.float32)
    mem_mixed_nonfinite[6:22, 6:22] = 120.0
    mem_mixed_nonfinite[24:42, 24:42] = 180.0
    mem_mixed_nonfinite[0:4, 0:4] = np.inf
    mem_mixed_nonfinite[44:48, 44:48] = -np.inf

    for mem in (mem_zeros, mem_const, mem_all_nan, mem_mixed_nonfinite):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            cyto_be = backend._expand_nuclear_to_cytoplasm(
                nuc, expand_radius=6, mode="watershed", membrane_image=mem
            )
            new_cyto, global_cyto = _dilate_remaining_cytoplasm(
                nuc,
                None,
                radius=6,
                mode="watershed",
                membrane_image=mem,
            )
        runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
        assert runtime_warns == []

        assert cyto_be.dtype == np.uint32
        assert cyto_be.shape == nuc.shape
        assert set(np.unique(cyto_be).tolist()) == {0, 1, 2}
        assert np.count_nonzero(cyto_be > 0) > np.count_nonzero(nuc > 0)

        assert new_cyto is not None
        assert global_cyto.dtype == np.uint32
        assert global_cyto.shape == nuc.shape
        assert set(np.unique(global_cyto).tolist()) == {0, 1, 2}
        assert np.all(global_cyto[nuc == 1] == 1)
        assert np.all(global_cyto[nuc == 2] == 2)
        assert np.count_nonzero(global_cyto > 0) > np.count_nonzero(nuc > 0)


def test_round29_device_resolution_empty_methods_and_controller_guard(qapp, monkeypatch):
    """Verify compute device resolution, empty methods clearing, and controller empty-backend guard."""
    dev_flags = {"cuda": True, "mps": True}
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = SimpleNamespace(is_available=lambda: dev_flags["cuda"])
    fake_torch.backends = SimpleNamespace(
        mps=SimpleNamespace(is_available=lambda: dev_flags["mps"])
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    for env_val, expected in (
        ("cpu", "cpu"),
        ("mps", "mps"),
        ("cuda", "cuda"),
        ("auto", "cuda"),
    ):
        monkeypatch.setenv("IRIS_COMPUTE_DEVICE", env_val)
        assert resolve_segmentation_device() == expected
        assert PipelineService._get_device() == expected
        assert _detect_device() == expected

    dev_flags["cuda"] = False
    for env_val, expected in (
        ("cpu", "cpu"),
        ("mps", "mps"),
        ("cuda", "cpu"),
        ("auto", "mps"),
    ):
        monkeypatch.setenv("IRIS_COMPUTE_DEVICE", env_val)
        assert resolve_segmentation_device() == expected
        assert PipelineService._get_device() == expected
        assert _detect_device() == expected

    dev_flags["mps"] = False
    for env_val in ("cpu", "mps", "cuda", "auto"):
        monkeypatch.setenv("IRIS_COMPUTE_DEVICE", env_val)
        assert resolve_segmentation_device() == "cpu"
        assert PipelineService._get_device() == "cpu"
        assert _detect_device() == "cpu"

    assert resolve_segmentation_device("cpu") == "cpu"
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setenv("IRIS_COMPUTE_DEVICE", "auto")
    assert resolve_segmentation_device() == "cpu"
    assert PipelineService._get_device() == "cpu"
    assert _detect_device() == "cpu"

    sw = StepWidget(["Cellpose", "StarDist", "InstanSeg"], ["DAPI", "PanCK"])
    pb = PipelineBuilderWidget()
    try:
        assert sw.combo_method.count() == 3
        sw.update_available_methods([])
        qapp.processEvents()
        assert sw.available_methods == []
        assert sw.combo_method.count() == 0
        assert sw.combo_method.currentText() == ""
        assert sw.stack.currentWidget() is sw.page_empty
        assert sw.adv_stack.currentWidget() is sw.adv_page_empty
        assert "iris setup-segmentation" in sw.combo_method.toolTip()

        assert pb.tab_widget.widget(0).step_widgets[0].combo_method.count() > 0
        pb.update_available_methods([])
        qapp.processEvents()
        for i in range(pb.tab_widget.count()):
            grp = pb.tab_widget.widget(i)
            for step_w in grp.step_widgets:
                assert step_w.available_methods == []
                assert step_w.combo_method.count() == 0
                assert step_w.stack.currentWidget() is step_w.page_empty
                assert step_w.adv_stack.currentWidget() is step_w.adv_page_empty

        pb.update_available_methods(["Cellpose"])
        qapp.processEvents()
        restored_sw = pb.tab_widget.widget(0).step_widgets[0]
        assert [
            restored_sw.combo_method.itemText(i)
            for i in range(restored_sw.combo_method.count())
        ] == ["Cellpose"]
    finally:
        sw.close()
        pb.close()
        qapp.processEvents()

    seg_panel = SegmentationPanelWidget()
    ctrl_widget = QWidget()
    warnings_shown: List[tuple[str, str]] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        staticmethod(lambda _parent, title, msg: warnings_shown.append((title, msg))),
    )

    class _EmptyBackendCtrlHarness(ViewerController):
        def __init__(self) -> None:
            pass

    ctrl = _EmptyBackendCtrlHarness()
    ctrl.state = ViewerAppState()
    ctrl.state.raw_image = np.zeros((2, 32, 32), dtype=np.uint16)
    ctrl.state.current_sample_name = "S1"
    ctrl.control_widget = ctrl_widget
    ctrl.segmentation_panel = seg_panel
    ctrl.pipeline_service = SimpleNamespace(
        backends={},
        execute_pipeline_groups=MagicMock(),
        execute_roi_preview=MagicMock(),
    )
    ctrl._get_active_sample_and_offset_for_roi = lambda: (
        ctrl.state.raw_image,
        "S1",
        (0, 0),
    )

    try:
        model_seq = SegmentationSequence(
            steps=[SegmentationStep("Cellpose", {"nuclear_channel": 0}, rule="Nuclear (Base)")]
        )
        dilate_seq = SegmentationSequence(
            steps=[
                SegmentationStep(
                    "Dilation", {"dilation_radius": 3}, rule="Cytoplasm (Dilate Remaining)"
                )
            ]
        )

        assert ctrl._ensure_segmentation_backends_ready([dilate_seq]) is True
        assert warnings_shown == []

        seg_panel.pipeline_builder.btn_preview_roi.setEnabled(False)
        assert ctrl._ensure_segmentation_backends_ready([model_seq]) is False
        assert seg_panel.pipeline_builder.btn_preview_roi.isEnabled() is True
        assert len(warnings_shown) == 1
        assert ".[segmentation]" in warnings_shown[0][1]
        assert "iris setup-segmentation --download-weights" in warnings_shown[0][1]

        ctrl._run_segmentation_pipeline({"Pipeline 1": model_seq.steps})
        assert len(warnings_shown) == 2
        ctrl.pipeline_service.execute_pipeline_groups.assert_not_called()

        seg_panel.pipeline_builder.btn_preview_roi.setEnabled(False)
        ctrl._run_roi_preview("Pipeline 1", model_seq.steps)
        assert len(warnings_shown) == 3
        assert seg_panel.pipeline_builder.btn_preview_roi.isEnabled() is True
        ctrl.pipeline_service.execute_roi_preview.assert_not_called()
    finally:
        seg_panel.close()
        ctrl_widget.close()
        qapp.processEvents()


def test_paravirtual_mps_gpu_detection_and_real_torch_guard(monkeypatch, tmp_path):
    """Verify Apple Paravirtual GPU detection and CPU downgrade only on real torch."""
    import iris_viewer.engine.segmentation.base as seg_base
    from iris_viewer.engine.segmentation.base import _is_paravirtual_mps_gpu
    from iris_viewer.engine.segmentation.cellpose_backend import _resolve_torch_device

    _is_paravirtual_mps_gpu.cache_clear()
    try:
        # 1. Non-darwin skips subprocess probes
        monkeypatch.setattr(seg_base.sys, "platform", "linux")
        monkeypatch.setattr(
            seg_base.subprocess,
            "run",
            lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("unexpected probe")),
        )
        assert _is_paravirtual_mps_gpu() is False

        # 2. darwin + ioreg reporting Apple Paravirtual -> True
        _is_paravirtual_mps_gpu.cache_clear()
        monkeypatch.setattr(seg_base.sys, "platform", "darwin")
        monkeypatch.setattr(
            seg_base.subprocess,
            "run",
            lambda cmd, **_kw: subprocess.CompletedProcess(
                cmd, 0, stdout='"model" = "Apple Paravirtual device"\n', stderr=""
            ),
        )
        assert _is_paravirtual_mps_gpu() is True

        # 3. darwin + ioreg error -> fallback to system_profiler SPDisplaysDataType
        _is_paravirtual_mps_gpu.cache_clear()
        seen_cmds: List[List[str]] = []

        def _fallback_probe(cmd, **_kw):
            seen_cmds.append(list(cmd))
            if cmd[0] == "ioreg":
                raise FileNotFoundError("ioreg missing")
            return subprocess.CompletedProcess(
                cmd, 0, stdout="Chipset Model: Apple Paravirtual\n", stderr=""
            )

        monkeypatch.setattr(seg_base.subprocess, "run", _fallback_probe)
        assert _is_paravirtual_mps_gpu() is True
        assert [c[0] for c in seen_cmds] == ["ioreg", "system_profiler"]

        # 4. Physical Apple Silicon (AGXAccelerator) -> False
        _is_paravirtual_mps_gpu.cache_clear()
        monkeypatch.setattr(
            seg_base.subprocess,
            "run",
            lambda cmd, **_kw: subprocess.CompletedProcess(
                cmd,
                0,
                stdout='+-o AGXAcceleratorG16X\n"model" = "Apple M4 Pro"\n',
                stderr="",
            ),
        )
        assert _is_paravirtual_mps_gpu() is False

        # 5. Subprocess timeout -> caught -> False
        _is_paravirtual_mps_gpu.cache_clear()
        monkeypatch.setattr(
            seg_base.subprocess,
            "run",
            lambda cmd, **_kw: (_ for _ in ()).throw(subprocess.TimeoutExpired(cmd, 2)),
        )
        assert _is_paravirtual_mps_gpu() is False

        # 6. Mock torch (__file__=None) preserves mps even when _is_paravirtual_mps_gpu is True,
        #    while real torch (__file__ set) downgrades auto/mps -> cpu unless opt-out env is set.
        monkeypatch.setattr(seg_base, "_is_paravirtual_mps_gpu", lambda: True)
        monkeypatch.delenv("IRIS_ALLOW_PARAVIRTUAL_MPS", raising=False)
        monkeypatch.setenv("IRIS_COMPUTE_DEVICE", "auto")

        mock_torch = types.ModuleType("torch")
        mock_torch.device = lambda name: name
        mock_torch.cuda = SimpleNamespace(is_available=lambda: False)
        mock_torch.backends = SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True))
        monkeypatch.setitem(sys.modules, "torch", mock_torch)
        assert resolve_segmentation_device("auto") == "mps"
        assert resolve_segmentation_device("mps") == "mps"
        assert _resolve_torch_device(mock_torch, "mps") == ("mps", True, "mps")

        fake_real_torch = types.ModuleType("torch")
        fake_real_torch.__file__ = str(tmp_path / "torch" / "__init__.py")
        fake_real_torch.device = lambda name: name
        fake_real_torch.cuda = SimpleNamespace(is_available=lambda: False)
        fake_real_torch.backends = SimpleNamespace(
            mps=SimpleNamespace(is_available=lambda: True)
        )
        fake_real_torch.Tensor = type("FakeTensor", (), {})
        fake_real_torch.from_numpy = lambda arr: MagicMock(
            unsqueeze=lambda _d: arr[np.newaxis, ...]
        )
        fake_real_torch.quantile = lambda inp, _q, **_kw: inp
        monkeypatch.setitem(sys.modules, "torch", fake_real_torch)

        assert resolve_segmentation_device("auto") == "cpu"
        assert resolve_segmentation_device("mps") == "cpu"
        assert _resolve_torch_device(fake_real_torch, "auto") == ("cpu", False, "cpu")
        assert _resolve_torch_device(fake_real_torch, "mps") == ("cpu", False, "cpu")

        seen_ins_dev: List[str] = []

        class _RecordingInstanSeg:
            def __init__(self, _model_arg, device="cpu", verbosity=0):
                seen_ins_dev.append(device)

            def eval_medium_image(self, inp, **_kw):
                h, w = inp.shape[-2:]
                out = np.zeros((1, 2, h, w), dtype=np.int32)
                out[0, 0, 4:14, 4:14] = 1
                out[0, 1, 2:16, 2:16] = 1
                return (out,)

        fake_is = types.ModuleType("instanseg")
        fake_is.InstanSeg = _RecordingInstanSeg
        monkeypatch.setitem(sys.modules, "instanseg", fake_is)
        InstanSegBackend().segment(
            np.ones((2, 24, 24), dtype=np.uint16), 0, 1, device="mps"
        )
        assert seen_ins_dev == ["cpu"]

        monkeypatch.setenv("IRIS_ALLOW_PARAVIRTUAL_MPS", "1")
        assert resolve_segmentation_device("auto") == "mps"
        assert resolve_segmentation_device("mps") == "mps"
        assert _resolve_torch_device(fake_real_torch, "mps") == ("mps", True, "mps")
    finally:
        _is_paravirtual_mps_gpu.cache_clear()


@pytest.mark.slow_regression
def test_round29_diagnostics_setup_and_live_three_model_odd_thread_integration():
    """Verify diagnostics/setup APIs and live 3-model worker thread on odd (2, 127, 131) image."""
    diag = diagnose_segmentation_backends()
    assert set(diag.keys()) == {"cellpose", "instanseg", "stardist"}
    assert "cellsam" not in diag
    for key in ("cellpose", "instanseg", "stardist"):
        entry = diag[key]
        for field in (
            "name",
            "available",
            "version",
            "default_model",
            "weights_cached",
            "weights_path",
            "install_hint",
            "notes",
        ):
            assert field in entry

    diag_with_cs = diagnose_segmentation_backends(include_cellsam=True)
    assert set(diag_with_cs.keys()) == {"cellpose", "instanseg", "stardist", "cellsam"}

    with pytest.raises(ValueError, match="Unsupported segmentation model"):
        setup_segmentation_models(models=["unknown"])
    with pytest.raises(ValueError, match="Unsupported segmentation model"):
        setup_segmentation_models(models="cellpose,unknown")

    setup_res = setup_segmentation_models(
        models=["cellpose", "instanseg", "stardist"],
        download_weights=False,
        verify_inference=False,
    )
    assert set(setup_res.keys()) == {"cellpose", "instanseg", "stardist"}
    assert "tensorflow" not in sys.modules

    sd = StardistBackend()
    ins = InstanSegBackend()
    cp = CellposeBackend()
    if not (sd.is_available() and ins.is_available() and cp.is_available()):
        pytest.skip("Cellpose, InstanSeg, and StarDist are all required for live integration test")

    h, w = 127, 131
    yy, xx = np.ogrid[:h, :w]
    rng = np.random.default_rng(29)
    synth_img = rng.integers(10, 30, size=(2, h, w), dtype=np.uint16)
    for cy, cx in ((32, 32), (32, 98), (94, 32), (94, 98)):
        d2 = (yy - cy) ** 2 + (xx - cx) ** 2
        nuc_sig = (1800.0 * np.exp(-d2 / (2.0 * 4.5**2))).astype(np.uint16)
        synth_img[0] = np.maximum(synth_img[0], nuc_sig)
        ring = np.exp(-((np.sqrt(d2) - 9.0) ** 2) / (2.0 * 2.2**2))
        mem_sig = (1600.0 * ring).astype(np.uint16)
        synth_img[1] = np.maximum(synth_img[1], mem_sig)

    backends = {"StarDist": sd, "InstanSeg": ins, "Cellpose": cp}
    sequence = SegmentationSequence(
        steps=[
            SegmentationStep(
                "StarDist",
                {"nuclear_channel": 0, **sd.get_default_params()},
                rule="Nuclear (Base)",
            ),
            SegmentationStep(
                "InstanSeg",
                {"nuclear_channel": 0, "membrane_channels": [1], **ins.get_default_params()},
                rule="Cytoplasm (Sequential)",
            ),
            SegmentationStep(
                "Cellpose",
                {"nuclear_channel": 0, "membrane_channels": [1], **cp.get_default_params()},
                rule="Cytoplasm (Sequential)",
            ),
        ],
        auto_complete_cytoplasm=False,
    )

    device = resolve_segmentation_device("auto")
    events_holder: List[tuple] = []
    errors_holder: List[BaseException] = []

    def _worker() -> None:
        try:
            events_holder.extend(
                iter_execute_sequence("ThreeModelOdd", sequence, synth_img, backends, device)
            )
        except BaseException as exc:
            errors_holder.append(exc)

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()
    thread.join(timeout=240.0)
    assert not thread.is_alive(), "3-model worker thread timed out"
    assert errors_holder == []

    step_errors = [ev for ev in events_holder if ev[0] == "error"]
    assert step_errors == []
    step_names = [ev[3] for ev in events_holder if ev[0] == "step"]
    assert step_names == ["StarDist", "InstanSeg", "Cellpose"]

    group_done = [ev[2] for ev in events_holder if ev[0] == "group_done"]
    assert len(group_done) == 1
    out_nuc = group_done[0]["nuclear"]
    out_cyto = group_done[0]["cytoplasm"]

    assert isinstance(out_nuc, np.ndarray) and out_nuc.dtype == np.uint32
    assert isinstance(out_cyto, np.ndarray) and out_cyto.dtype == np.uint32
    assert out_nuc.shape == (127, 131)
    assert out_cyto.shape == (127, 131)

    nuc_ids = set(np.unique(out_nuc).tolist()) - {0}
    cyto_ids = set(np.unique(out_cyto).tolist()) - {0}
    assert len(nuc_ids) > 0
    assert len(cyto_ids) > 0
    assert cyto_ids <= nuc_ids
    for cid in cyto_ids:
        assert np.all(out_cyto[out_nuc == cid] == cid)
    assert "tensorflow" not in sys.modules


def test_round32_segmentation_subprocess_isolation_and_keras_env(
    monkeypatch, tmp_path: Path
):
    """Verify setup isolation, persistent StarDist worker protocol, and KERAS_HOME config."""
    import io

    import iris_viewer.engine.segmentation as seg_mod
    import iris_viewer.engine.segmentation.stardist_backend as sd_mod
    from iris_viewer.main import _configure_runtime_env, collect_runtime_info

    # 1. main._configure_runtime_env & collect_runtime_info KERAS_HOME behavior
    for var in ("IRIS_DATA_DIR", "KERAS_HOME"):
        monkeypatch.delenv(var, raising=False)
    for var in (
        "CELLPOSE_LOCAL_MODELS_PATH",
        "INSTANSEG_MODEL_PATH",
        "INSTANSEG_BIOIMAGEIO_PATH",
        "TORCH_HOME",
        "HF_HOME",
    ):
        monkeypatch.delenv(var, raising=False)

    _configure_runtime_env()
    assert "KERAS_HOME" not in os.environ
    info_default = collect_runtime_info()
    assert info_default["cache_dirs"]["KERAS_HOME"] == str(Path.home() / ".keras")

    iris_dir = tmp_path / "iris_data"
    monkeypatch.setenv("IRIS_DATA_DIR", str(iris_dir))
    monkeypatch.delenv("KERAS_HOME", raising=False)
    for var in (
        "CELLPOSE_LOCAL_MODELS_PATH",
        "INSTANSEG_MODEL_PATH",
        "INSTANSEG_BIOIMAGEIO_PATH",
        "TORCH_HOME",
        "HF_HOME",
    ):
        monkeypatch.delenv(var, raising=False)

    _configure_runtime_env()
    expected_keras = str(iris_dir / "keras")
    assert os.environ.get("KERAS_HOME") == expected_keras
    assert Path(expected_keras).is_dir()
    info_data_dir = collect_runtime_info()
    assert info_data_dir["cache_dirs"]["KERAS_HOME"] == expected_keras

    # 2. setup_segmentation_models runs sequentially per backend without torch in parent
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setattr(
        seg_mod,
        "resolve_segmentation_device",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("resolve_segmentation_device must not run in parent")
        ),
    )
    fake_baseline = {
        "cellpose": {
            "name": "Cellpose",
            "available": True,
            "version": "4.0.0",
            "default_model": "cpsam_v2",
            "weights_cached": False,
            "weights_path": None,
            "install_hint": "",
            "notes": [],
        },
        "instanseg": {
            "name": "InstanSeg",
            "available": True,
            "version": "0.1.0",
            "default_model": "fluorescence_nuclei_and_cells",
            "weights_cached": False,
            "weights_path": None,
            "install_hint": "",
            "notes": [],
        },
        "stardist": {
            "name": "StarDist",
            "available": True,
            "version": "0.9.2",
            "default_model": "2D_versatile_fluo",
            "weights_cached": False,
            "weights_path": None,
            "install_hint": "",
            "notes": [],
        },
    }
    monkeypatch.setattr(
        seg_mod, "diagnose_segmentation_backends", lambda include_cellsam=False: fake_baseline
    )

    seen_backends: List[str] = []

    def _fake_subproc_run(cmd, **_kwargs):
        assert cmd[1:4] == ["-X", "faulthandler", "-c"]
        cfg = json.loads(cmd[5])
        out_json_path = Path(cmd[6])
        bkey = cfg["backend"]
        seen_backends.append(bkey)
        if bkey == "cellpose":
            payload = {
                "status": "ok",
                "backend": "cellpose",
                "version": "4.0.0",
                "device": "cpu",
                "available": True,
                "downloaded": True,
                "verified": True,
                "weights_dir": str(tmp_path),
                "detected_nuclei": 2,
                "error": None,
                "traceback": None,
            }
            out_json_path.write_text(json.dumps(payload), encoding="utf-8")
            return subprocess.CompletedProcess(
                cmd, 0, stdout="noisy cellpose stdout\n", stderr=""
            )
        if bkey == "instanseg":
            return subprocess.CompletedProcess(
                cmd, 139, stdout="", stderr="simulated segfault"
            )
        return subprocess.CompletedProcess(
            cmd, 0, stdout="noisy non-json stdout", stderr=""
        )

    monkeypatch.setattr(seg_mod.subprocess, "run", _fake_subproc_run)
    setup_out = seg_mod.setup_segmentation_models(
        models=["cellpose", "instanseg", "stardist"],
        download_weights=True,
        verify_inference=True,
        device="auto",
    )
    assert seen_backends == ["cellpose", "instanseg", "stardist"]
    assert setup_out["cellpose"]["status"] == "ok"
    assert setup_out["cellpose"]["downloaded"] is True
    assert setup_out["cellpose"]["inference_ok"] is True
    assert setup_out["cellpose"]["detected_nuclei"] == 2
    assert setup_out["instanseg"]["status"] == "error"
    assert setup_out["instanseg"]["downloaded"] is False
    assert setup_out["instanseg"]["inference_ok"] is False
    assert "139" in setup_out["instanseg"]["error"]
    assert setup_out["stardist"]["status"] == "error"
    assert "invalid JSON" in setup_out["stardist"]["error"]

    # 3. _is_stardist_mocked detection & binary worker framing
    assert sd_mod._is_stardist_mocked() is False
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "stardist", types.ModuleType("stardist"))
        assert sd_mod._is_stardist_mocked() is True
    with monkeypatch.context() as mp:
        mp.setattr(sd_mod, "_load_stardist_pretrained_safe", lambda *_a: None)
        assert sd_mod._is_stardist_mocked() is True
    assert sd_mod._is_stardist_mocked() is False

    buf = io.BytesIO()
    arr_in = np.arange(12, dtype=np.float32).reshape(3, 4)
    sd_mod._write_worker_frame(buf, {"status": "ok", "n": 1}, arr_in)
    buf.seek(0)
    hdr_out, arr_out = sd_mod._read_worker_frame(buf)
    assert hdr_out == {"status": "ok", "n": 1}
    np.testing.assert_array_equal(arr_out, arr_in)

    # 4. Persistent StarDist worker lifecycle (reuse, env respawn, ValueError, shutdown)
    fake_worker_script = "\n".join(
        [
            "import os, sys",
            "if len(sys.argv) > 1 and sys.argv[1] not in sys.path:",
            "    sys.path.insert(0, sys.argv[1])",
            "import numpy as np",
            "from iris_viewer.engine.segmentation.stardist_backend import (",
            "    _read_worker_frame, _write_worker_frame",
            ")",
            "proto_in = sys.stdin.buffer",
            "proto_out = sys.stdout.buffer",
            "while True:",
            "    try:",
            "        hdr, arr = _read_worker_frame(proto_in)",
            "    except EOFError:",
            "        break",
            "    if hdr.get('model_type') == 'invalid_model':",
            "        _write_worker_frame(proto_out, {",
            "            'status': 'error',",
            "            'error_type': 'ValueError',",
            "            'error': 'Unknown StarDist model invalid_model',",
            "        })",
            "        continue",
            "    out = np.zeros(arr.shape, dtype=np.int32)",
            "    out[2:8, 2:8] = 1",
            "    _write_worker_frame(proto_out, {'status': 'ok', 'device': 'cpu'}, out)",
        ]
    )
    sd_mod.shutdown_stardist_worker()
    monkeypatch.setattr(sd_mod, "_STARDIST_WORKER_SCRIPT", fake_worker_script)

    try:
        sd = StardistBackend()
        img = np.zeros((2, 16, 16), dtype=np.uint16)
        img[0, 2:8, 2:8] = 500
        res1 = sd.segment(img, nuclear_channel=0, membrane_channel=None)
        assert int(res1["nuclear"].max()) == 1
        assert sd_mod._WORKER_PROC is not None
        pid_first = sd_mod._WORKER_PROC.pid

        res2 = sd.segment(img, nuclear_channel=0, membrane_channel=None)
        assert int(res2["nuclear"].max()) == 1
        assert sd_mod._WORKER_PROC is not None
        assert sd_mod._WORKER_PROC.pid == pid_first

        monkeypatch.setenv("KERAS_HOME", str(tmp_path / "keras_respawn"))
        res3 = sd.segment(img, nuclear_channel=0, membrane_channel=None)
        assert int(res3["nuclear"].max()) == 1
        assert sd_mod._WORKER_PROC is not None
        assert sd_mod._WORKER_PROC.pid != pid_first

        with pytest.raises(ValueError, match="Unknown StarDist model invalid_model"):
            sd.segment(
                img,
                nuclear_channel=0,
                membrane_channel=None,
                model_name="invalid_model",
            )

        assert "tensorflow" not in sys.modules
        StardistBackend.shutdown_worker()
        assert sd_mod._WORKER_PROC is None
    finally:
        sd_mod.shutdown_stardist_worker()


@pytest.mark.slow_regression
def test_round33_instanseg_headless_agg_mps_guard_and_temp_json_setup(
    monkeypatch, tmp_path: Path
):
    """Verify Round 33 MPS empty_cache guards, headless Agg/BLAS env, detach, and temp JSON setup."""
    import iris_viewer.engine.segmentation as seg_mod
    from iris_viewer.main import _configure_runtime_env

    # a. _cleanup_inference_memory() respects torch.backends.mps.is_available()
    mps_calls: List[str] = []
    mps_avail = {"flag": False}
    fake_torch_mem = types.ModuleType("torch")
    fake_torch_mem.backends = SimpleNamespace(
        mps=SimpleNamespace(is_available=lambda: mps_avail["flag"])
    )
    fake_torch_mem.mps = SimpleNamespace(empty_cache=lambda: mps_calls.append("mps"))
    fake_torch_mem.cuda = SimpleNamespace(
        is_available=lambda: False, empty_cache=lambda: mps_calls.append("cuda")
    )
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "torch", fake_torch_mem)
        seg_mod._cleanup_inference_memory()
        assert mps_calls == []
        mps_avail["flag"] = True
        seg_mod._cleanup_inference_memory()
        assert mps_calls == ["mps"]

    # b. _build_setup_subprocess_env(), configure_segmentation_env(), and _configure_runtime_env()
    thread_keys = (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    )
    for var in ("MPLBACKEND", "PYTHONFAULTHANDLER", "KMP_DUPLICATE_LIB_OK", *thread_keys):
        monkeypatch.delenv(var, raising=False)

    sub_env = seg_mod._build_setup_subprocess_env()
    assert sub_env["MPLBACKEND"] == "Agg"
    assert sub_env["PYTHONFAULTHANDLER"] == "1"
    assert sub_env["KMP_DUPLICATE_LIB_OK"] == "TRUE"
    for key in thread_keys:
        assert sub_env[key] == "1"

    with monkeypatch.context() as mp:
        mp.setattr(sys, "platform", "darwin")
        mp.setenv("IRIS_DATA_DIR", str(tmp_path / "iris_data_env"))
        mp.delitem(sys.modules, "matplotlib.pyplot", raising=False)
        for var in ("MPLBACKEND", "KMP_DUPLICATE_LIB_OK", *thread_keys):
            mp.delenv(var, raising=False)
        configure_segmentation_env()
        assert os.environ["MPLBACKEND"] == "Agg"
        assert os.environ["KMP_DUPLICATE_LIB_OK"] == "TRUE"
        for key in thread_keys:
            assert os.environ[key] == "1"

        for var in ("MPLBACKEND", "KMP_DUPLICATE_LIB_OK", *thread_keys):
            mp.delenv(var, raising=False)
        _configure_runtime_env()
        assert os.environ["MPLBACKEND"] == "Agg"
        assert os.environ["KMP_DUPLICATE_LIB_OK"] == "TRUE"
        for key in thread_keys:
            assert os.environ[key] == "1"

        mp.setitem(sys.modules, "matplotlib.pyplot", types.ModuleType("matplotlib.pyplot"))
        mp.delenv("MPLBACKEND", raising=False)
        configure_segmentation_env()
        _configure_runtime_env()
        assert "MPLBACKEND" not in os.environ

    # c1. InstanSegBackend.segment() sets MPLBACKEND=Agg, imports torch before instanseg,
    #     guards mps.empty_cache(), and detaches requires_grad=True torch.Tensor outputs.
    class _FakeGradTensor:
        def __init__(self, arr: np.ndarray, requires_grad: bool = False) -> None:
            self._arr = np.asarray(arr)
            self.requires_grad = requires_grad

        def unsqueeze(self, dim: int):
            return _FakeGradTensor(np.expand_dims(self._arr, axis=dim), self.requires_grad)

        def detach(self):
            return _FakeGradTensor(self._arr, requires_grad=False)

        def cpu(self):
            return self

        def numpy(self) -> np.ndarray:
            if self.requires_grad:
                raise RuntimeError("Can't call numpy() on Tensor that requires grad.")
            return self._arr

    def _run_segment_with_tensor(torch_mod: Any, make_tensor: Any) -> None:
        observed_env: List[str | None] = []
        observed_torch_loaded: List[bool] = []

        class _FakeInstanSeg012:
            def __init__(self, model_name, device="cpu", verbosity=0):
                observed_env.append(os.environ.get("MPLBACKEND"))
                observed_torch_loaded.append("torch" in sys.modules)

            def eval_medium_image(self, inp, **_kw):
                h, w = inp.shape[-2:] if hasattr(inp, "shape") else inp._arr.shape[-2:]
                out_arr = np.zeros((1, 2, h, w), dtype=np.float32)
                out_arr[0, 0, 6:16, 6:16] = 1.0
                out_arr[0, 1, 4:18, 4:18] = 1.0
                return (make_tensor(out_arr),)

        fake_is_mod = types.ModuleType("instanseg")
        fake_is_mod.InstanSeg = _FakeInstanSeg012

        with monkeypatch.context() as mp:
            mp.delenv("MPLBACKEND", raising=False)
            mp.delitem(sys.modules, "matplotlib.pyplot", raising=False)
            mp.setitem(sys.modules, "torch", torch_mod)
            mp.setitem(sys.modules, "instanseg", fake_is_mod)
            backend = InstanSegBackend()
            img = np.ones((2, 32, 32), dtype=np.uint16) * 50
            res = backend.segment(img, nuclear_channel=0, membrane_channel=1, device="mps")

        assert observed_env == ["Agg"]
        assert observed_torch_loaded == [True]
        assert set(np.unique(res["nuclear"]).tolist()) == {0, 1}
        assert set(np.unique(res["cytoplasm"]).tolist()) == {0, 1}

    mps_avail_seq = iter([True, False])
    mps_empty_calls: List[str] = []
    fake_torch_grad = types.ModuleType("torch")
    fake_torch_grad.float32 = "float32"
    fake_torch_grad.float64 = "float64"
    fake_torch_grad.Tensor = _FakeGradTensor
    fake_torch_grad.from_numpy = lambda arr: _FakeGradTensor(arr)
    fake_torch_grad.quantile = lambda inp, q, **_kw: inp
    fake_torch_grad.backends = SimpleNamespace(
        mps=SimpleNamespace(is_available=lambda: next(mps_avail_seq, False))
    )
    fake_torch_grad.mps = SimpleNamespace(empty_cache=lambda: mps_empty_calls.append("mps"))
    fake_torch_grad.cuda = SimpleNamespace(is_available=lambda: False)
    _run_segment_with_tensor(
        fake_torch_grad, lambda arr: _FakeGradTensor(arr, requires_grad=True)
    )
    assert mps_empty_calls == []

    if "torch" in sys.modules and sys.modules["torch"] is not None:
        real_torch = sys.modules["torch"]
    else:
        try:
            import torch as real_torch  # type: ignore[no-redef]
        except Exception:
            real_torch = None
    if real_torch is not None and hasattr(real_torch, "tensor"):
        _run_segment_with_tensor(
            real_torch,
            lambda arr: real_torch.tensor(arr, dtype=real_torch.float32, requires_grad=True),
        )

    # c2. setup_segmentation_models uses temp-file JSON without dup2 and executes _SETUP_CHILD_SCRIPT
    assert "os.dup(" not in seg_mod._SETUP_CHILD_SCRIPT
    assert "os.dup2(" not in seg_mod._SETUP_CHILD_SCRIPT

    fake_pkg_root = tmp_path / "fake_site"
    (fake_pkg_root / "torch").mkdir(parents=True)
    (fake_pkg_root / "instanseg").mkdir(parents=True)
    (fake_pkg_root / "torch" / "__init__.py").write_text(
        "\n".join(
            [
                "import types",
                "import numpy as np",
                "float32 = 'float32'",
                "float64 = 'float64'",
                "THREAD_CALLS = []",
                "INTEROP_CALLS = []",
                "def set_num_threads(n):",
                "    THREAD_CALLS.append(n)",
                "def set_num_interop_threads(n):",
                "    INTEROP_CALLS.append(n)",
                "class Tensor:",
                "    def __init__(self, arr, requires_grad=False):",
                "        self._arr = np.asarray(arr)",
                "        self.requires_grad = requires_grad",
                "    def unsqueeze(self, dim):",
                "        return Tensor(np.expand_dims(self._arr, axis=dim), self.requires_grad)",
                "    def detach(self):",
                "        return Tensor(self._arr, requires_grad=False)",
                "    def cpu(self):",
                "        return self",
                "    def numpy(self):",
                "        if self.requires_grad:",
                "            raise RuntimeError('non-detached tensor')",
                "        return self._arr",
                "def from_numpy(arr):",
                "    return Tensor(arr)",
                "def quantile(inp, q, **_kw):",
                "    return inp",
                "backends = types.SimpleNamespace(",
                "    mps=types.SimpleNamespace(is_available=lambda: False)",
                ")",
                "cuda = types.SimpleNamespace(is_available=lambda: False)",
                "jit = types.SimpleNamespace(load=lambda p, map_location='cpu': p)",
            ]
        ),
        encoding="utf-8",
    )
    (fake_pkg_root / "instanseg" / "__init__.py").write_text(
        "\n".join(
            [
                "import os, sys",
                "import numpy as np",
                "import torch",
                "assert os.environ.get('MPLBACKEND') == 'Agg'",
                "for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',",
                "          'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):",
                "    assert os.environ.get(k) == '1', (k, os.environ.get(k))",
                "assert torch.THREAD_CALLS == [1], torch.THREAD_CALLS",
                "INIT_COUNT = 0",
                "class InstanSeg:",
                "    def __init__(self, model_name, device='cpu', verbosity=0):",
                "        global INIT_COUNT",
                "        INIT_COUNT += 1",
                "        assert INIT_COUNT == 1, f'Expected single InstanSeg load, got {INIT_COUNT}'",
                "        sys.stdout.write('noisy instanseg init stdout\\n')",
                "    def eval_medium_image(self, inp, **_kw):",
                "        h, w = inp._arr.shape[-2:]",
                "        out = np.zeros((1, 2, h, w), dtype=np.float32)",
                "        out[0, 0, 10:25, 10:25] = 1.0",
                "        out[0, 1, 8:28, 8:28] = 1.0",
                "        return (torch.Tensor(out, requires_grad=True),)",
            ]
        ),
        encoding="utf-8",
    )

    repo_src = str(Path(__file__).resolve().parents[2] / "src")
    child_env = seg_mod._build_setup_subprocess_env()
    child_env["PYTHONPATH"] = os.pathsep.join([str(fake_pkg_root), repo_src])
    child_env["IRIS_DATA_DIR"] = str(tmp_path / "child_iris_data")
    child_env["INSTANSEG_BIOIMAGEIO_PATH"] = str(tmp_path / "child_bioimageio")
    out_json = tmp_path / "real_child_out.json"
    child_payload = {
        "backend": "instanseg",
        "download_weights": True,
        "verify_inference": True,
        "device": "cpu",
        "src_root": repo_src,
    }
    proc = subprocess.run(
        [
            sys.executable,
            "-X",
            "faulthandler",
            "-c",
            seg_mod._SETUP_CHILD_SCRIPT,
            json.dumps(child_payload),
            str(out_json),
        ],
        env=child_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert out_json.is_file()
    parsed_child = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed_child["status"] == "ok"
    assert parsed_child["downloaded"] is True
    assert parsed_child["verified"] is True
    assert parsed_child["detected_nuclei"] == 1
    assert parsed_child["device"] == "cpu"

    cached_pt = tmp_path / "diag_bio" / "fluorescence_nuclei_and_cells" / "instanseg.pt"
    cached_pt.parent.mkdir(parents=True, exist_ok=True)
    cached_pt.write_bytes(b"jit")
    diag_call_count = {"n": 0}

    def _fake_diagnose(include_cellsam: bool = False):
        diag_call_count["n"] += 1
        return {
            "instanseg": {
                "name": "InstanSeg",
                "available": True,
                "version": "0.1.2",
                "default_model": "fluorescence_nuclei_and_cells",
                "weights_cached": diag_call_count["n"] >= 2,
                "weights_path": str(cached_pt) if diag_call_count["n"] >= 2 else None,
                "install_hint": "",
                "notes": [],
            }
        }

    with monkeypatch.context() as mp:
        mp.setattr(seg_mod, "diagnose_segmentation_backends", _fake_diagnose)
        mp.setattr(
            seg_mod.subprocess,
            "run",
            lambda cmd, **_kw: subprocess.CompletedProcess(
                cmd, 1, stdout="stdout crash context line", stderr=""
            ),
        )
        fail_res = seg_mod.setup_segmentation_models(
            models=["instanseg"],
            download_weights=True,
            verify_inference=True,
            device="cpu",
        )
    ins_fail = fail_res["instanseg"]
    assert ins_fail["status"] == "error"
    assert "stdout crash context line" in ins_fail["error"]
    assert ins_fail["weights_cached"] is True
    assert ins_fail["weights_path"] == str(cached_pt)


def test_warm_cache_offline_resolution_bounded_retries_and_setup_import_order(
    monkeypatch, tmp_path: Path
):
    """Verify warm-cache offline loading, half-download rejection, retries, and iris_common order."""
    import ast

    import iris_viewer.engine.segmentation as seg_mod
    import iris_viewer.engine.segmentation.cellpose_backend as cp_mod
    import iris_viewer.engine.segmentation.instanseg_backend as ins_mod
    import iris_viewer.engine.segmentation.stardist_backend as sd_mod

    # (a) InstanSeg warm-cache TorchScript offline load + latest version + bounded retry
    bio_root = tmp_path / "bioimageio"
    ins_models_root = tmp_path / "instanseg_models"
    ins_models_root.mkdir()
    empty_ver = bio_root / "fluorescence_nuclei_and_cells" / "0.0.1"
    empty_ver.mkdir(parents=True)
    (empty_ver / "instanseg.pt").write_bytes(b"")

    old_ver = bio_root / "fluorescence_nuclei_and_cells" / "0.1.0"
    old_ver.mkdir(parents=True)
    (old_ver / "instanseg.pt").write_bytes(b"old_jit")

    new_ver = bio_root / "fluorescence_nuclei_and_cells" / "0.2.0"
    new_ver.mkdir(parents=True)
    new_pt = new_ver / "instanseg.pt"
    new_pt.write_bytes(b"new_jit")

    monkeypatch.setenv("INSTANSEG_BIOIMAGEIO_PATH", str(bio_root))
    monkeypatch.setenv("INSTANSEG_MODEL_PATH", str(ins_models_root))
    assert ins_mod._resolve_cached_instanseg_pt("fluorescence_nuclei_and_cells") == new_pt
    assert seg_mod._find_instanseg_cached_weights("fluorescence_nuclei_and_cells") == str(new_pt)

    jit_calls: List[tuple[str, Any]] = []
    ins_init_args: List[Any] = []
    sentinel_jit = object()
    fake_torch_jit = types.ModuleType("torch")
    fake_torch_jit.jit = SimpleNamespace(
        load=lambda path, map_location="cpu": (
            jit_calls.append((path, map_location)) or sentinel_jit
        )
    )

    class _RecordingInstanSeg:
        def __init__(self, model_arg, device="cpu", verbosity=0):
            ins_init_args.append((model_arg, device, verbosity))
            if isinstance(model_arg, str):
                raise AssertionError("Network download should not run for warm cache")

    loaded_ins = ins_mod._load_instanseg_model(
        _RecordingInstanSeg,
        fake_torch_jit,
        "fluorescence_nuclei_and_cells",
        "cpu",
    )
    assert isinstance(loaded_ins, _RecordingInstanSeg)
    assert jit_calls == [(str(new_pt), "cpu")]
    assert ins_init_args == [(sentinel_jit, "cpu", 0)]

    ins_sleeps: List[float] = []
    ins_attempts = {"n": 0}
    monkeypatch.setattr(ins_mod.time, "sleep", lambda sec: ins_sleeps.append(sec))

    class _RetryingInstanSeg:
        def __init__(self, model_arg, device="cpu", verbosity=0):
            ins_attempts["n"] += 1
            if ins_attempts["n"] < 3:
                raise ConnectionError(f"transient network error {ins_attempts['n']}")
            self.model_arg = model_arg

    recovered_ins = ins_mod._load_instanseg_model(
        _RetryingInstanSeg,
        fake_torch_jit,
        "uncached_instanseg_model_xyz",
        "cpu",
    )
    assert recovered_ins.model_arg == "uncached_instanseg_model_xyz"
    assert ins_attempts["n"] == 3
    assert ins_sleeps == [2.0, 4.0]

    # (b) StarDist warm-cache offline load + incomplete cache rejection + bounded retry
    keras_home = tmp_path / "keras_home"
    monkeypatch.setenv("KERAS_HOME", str(keras_home))
    sd_model_dir = keras_home / "models" / "StarDist2D" / "2D_versatile_fluo" / "2D_versatile_fluo"
    sd_model_dir.mkdir(parents=True)
    (sd_model_dir / "config.json").write_text('{"n_channel_in": 1}', encoding="utf-8")

    # Missing *.h5 must NOT be mistaken for valid cached weights
    assert sd_mod._resolve_cached_stardist_dir("2D_versatile_fluo") is None
    assert seg_mod._find_stardist_cached_weights("2D_versatile_fluo") is None

    (sd_model_dir / "weights_best.h5").write_bytes(b"")
    assert sd_mod._resolve_cached_stardist_dir("2D_versatile_fluo") is None

    (sd_model_dir / "weights_best.h5").write_bytes(b"valid_sd_weights")
    assert sd_mod._resolve_cached_stardist_dir("2D_versatile_fluo") == sd_model_dir
    assert seg_mod._find_stardist_cached_weights("2D_versatile_fluo") == str(
        sd_model_dir / "config.json"
    )

    class _OfflineStarDist2D:
        def __init__(self, config, name=None, basedir=None):
            self.init_args = (config, name, basedir)

        @classmethod
        def from_pretrained(cls, _name):
            raise AssertionError("from_pretrained should not run for warm cache")

    sd_offline = _load_stardist_pretrained_safe(_OfflineStarDist2D, "2D_versatile_fluo")
    assert sd_offline.init_args == (None, "2D_versatile_fluo", str(sd_model_dir.parent))

    sd_sleeps: List[float] = []
    sd_attempts = {"n": 0}
    monkeypatch.setattr(sd_mod.time, "sleep", lambda sec: sd_sleeps.append(sec))

    class _RetryingStarDist2D:
        def __init__(self, config, name=None, basedir=None):
            self.init_args = (config, name, basedir)

        @classmethod
        def from_pretrained(cls, name):
            sd_attempts["n"] += 1
            if sd_attempts["n"] < 3:
                raise TimeoutError(f"transient timeout {sd_attempts['n']}")
            return cls(None, name=name, basedir=None)

    sd_retried = _load_stardist_pretrained_safe(_RetryingStarDist2D, "2D_uncached_xyz")
    assert sd_retried.init_args == (None, "2D_uncached_xyz", None)
    assert sd_attempts["n"] == 3
    assert sd_sleeps == [2.0, 4.0]

    # (c) Cellpose warm-cache CELLPOSE_LOCAL_MODELS_PATH preference + bounded retry
    cp_cache_dir = tmp_path / "cp_local_models"
    cp_cache_dir.mkdir()
    monkeypatch.setenv("CELLPOSE_LOCAL_MODELS_PATH", str(cp_cache_dir))

    empty_cp = cp_cache_dir / "cpsam_v2"
    empty_cp.write_bytes(b"")

    cp_inits: List[Dict[str, Any]] = []
    cp_fail_attempts = {"n": 0}

    class _FakeRealCellposeModel:
        __module__ = "cellpose.models"

        def __init__(self, **kwargs):
            cp_inits.append(dict(kwargs))
            if kwargs.get("pretrained_model") == "uncached_cp_xyz":
                cp_fail_attempts["n"] += 1
                if cp_fail_attempts["n"] < 3:
                    raise ConnectionError(f"transient cp net error {cp_fail_attempts['n']}")

    fake_cp_models = types.ModuleType("cellpose.models")
    fake_cp_models.__file__ = str(tmp_path / "cellpose" / "models.py")
    fake_cp_models.CellposeModel = _FakeRealCellposeModel
    fake_cp_models.MODEL_NAMES = ["cpsam_v2", "uncached_cp_xyz"]
    fake_cp_models.MODEL_DIR = str(tmp_path / "default_cp_dir")

    empty_cp.write_bytes(b"real_cp_weights")
    cp_backend = CellposeBackend()
    cp_backend._build_model(fake_cp_models, "cpu", False, "cpsam_v2", True)
    assert cp_inits[-1]["pretrained_model"] == str(empty_cp)

    cp_sleeps: List[float] = []
    monkeypatch.setattr(cp_mod.time, "sleep", lambda sec: cp_sleeps.append(sec))
    cp_backend._build_model(fake_cp_models, "cpu", False, "uncached_cp_xyz", True)
    assert cp_fail_attempts["n"] == 3
    assert cp_sleeps == [2.0, 4.0]

    # (d) _SETUP_CHILD_SCRIPT imports iris_common prior to torch
    child_ast = ast.parse(seg_mod._SETUP_CHILD_SCRIPT)
    main_fn = next(
        n for n in child_ast.body if isinstance(n, ast.FunctionDef) and n.name == "_main"
    )
    import_order: List[str] = []
    for node in ast.walk(main_fn):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in ("iris_common", "torch"):
                    import_order.append(alias.name)
    assert "iris_common" in import_order and "torch" in import_order
    assert import_order.index("iris_common") < import_order.index("torch")

    fake_order_site = tmp_path / "fake_order_site"
    (fake_order_site / "torch").mkdir(parents=True)
    order_marker = tmp_path / "order_marker.txt"
    (fake_order_site / "torch" / "__init__.py").write_text(
        "\n".join(
            [
                "import os, sys",
                "from pathlib import Path",
                "assert 'iris_common' in sys.modules, 'iris_common must be imported before torch'",
                "marker = os.environ.get('IRIS_ORDER_MARKER')",
                "if marker:",
                "    Path(marker).write_text('iris_common_before_torch', encoding='utf-8')",
                "def set_num_threads(_n): pass",
                "def set_num_interop_threads(_n): pass",
            ]
        ),
        encoding="utf-8",
    )
    order_env = seg_mod._build_setup_subprocess_env()
    repo_src = str(Path(__file__).resolve().parents[2] / "src")
    order_env["PYTHONPATH"] = os.pathsep.join([str(fake_order_site), repo_src])
    order_env["IRIS_ORDER_MARKER"] = str(order_marker)
    order_json = tmp_path / "order_out.json"
    order_payload = {
        "backend": "cellpose",
        "download_weights": False,
        "verify_inference": False,
        "device": "cpu",
        "src_root": repo_src,
    }
    order_proc = subprocess.run(
        [
            sys.executable,
            "-c",
            seg_mod._SETUP_CHILD_SCRIPT,
            json.dumps(order_payload),
            str(order_json),
        ],
        env=order_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert order_proc.returncode == 0, f"STDOUT:\n{order_proc.stdout}\nSTDERR:\n{order_proc.stderr}"
    assert order_marker.read_text(encoding="utf-8") == "iris_common_before_torch"
    assert json.loads(order_json.read_text(encoding="utf-8"))["status"] == "ok"


def test_windows_reparse_broken_symlink_materialization_and_cache_probe_oserror_guards(
    monkeypatch, tmp_path: Path
):
    """Verify broken StarDist symlink healing, flattening, and OSError-safe cache probes."""
    import iris_viewer.engine.segmentation as seg_mod
    import iris_viewer.engine.segmentation.instanseg_backend as ins_mod
    import iris_viewer.engine.segmentation.stardist_backend as sd_mod

    class _OfflineStarDist2D:
        def __init__(self, config, name=None, basedir=None):
            self.init_args = (config, name, basedir)

        @classmethod
        def from_pretrained(cls, _name):
            raise AssertionError("from_pretrained must not run for warm cache")

    # (a) Broken symlink at 2D_versatile_fluo/2D_versatile_fluo alongside valid *_extracted
    keras_broken = tmp_path / "keras_broken"
    monkeypatch.setenv("KERAS_HOME", str(keras_broken))
    sd_base = keras_broken / "models" / "StarDist2D" / "2D_versatile_fluo"
    extracted = sd_base / "2D_versatile_fluo_extracted"
    extracted.mkdir(parents=True)
    (extracted / "config.json").write_text('{"n_channel_in": 1}', encoding="utf-8")
    (extracted / "weights_best.h5").write_bytes(b"sd_weights_v3")

    broken_target = sd_base / "2D_versatile_fluo"
    try:
        os.symlink(
            str(sd_base / "nonexistent_target"),
            str(broken_target),
            target_is_directory=True,
        )
    except OSError:
        broken_target.write_bytes(b"broken_reparse_placeholder")

    diag = diagnose_segmentation_backends()
    assert diag["stardist"]["weights_cached"] is True
    assert diag["stardist"]["weights_path"] == str(extracted / "config.json")

    loaded = _load_stardist_pretrained_safe(_OfflineStarDist2D, "2D_versatile_fluo")
    assert broken_target.is_dir()
    assert not broken_target.is_symlink()
    assert not os.path.islink(broken_target)
    assert (broken_target / "config.json").is_file()
    assert (broken_target / "weights_best.h5").read_bytes() == b"sd_weights_v3"
    assert loaded.init_args == (None, "2D_versatile_fluo", str(sd_base))

    # Fresh from_pretrained() symlink is flattened immediately into a real directory
    keras_fresh = tmp_path / "keras_fresh"
    monkeypatch.setenv("KERAS_HOME", str(keras_fresh))
    fresh_base = keras_fresh / "models" / "StarDist2D" / "2D_versatile_fluo"
    fresh_extracted = fresh_base / "2D_versatile_fluo_extracted"
    fresh_target = fresh_base / "2D_versatile_fluo"

    class _FreshSymlinkStarDist2D:
        def __init__(self, config, name=None, basedir=None):
            self.init_args = (config, name, basedir)

        @classmethod
        def from_pretrained(cls, name):
            fresh_extracted.mkdir(parents=True, exist_ok=True)
            (fresh_extracted / "config.json").write_text('{"n_channel_in": 1}', encoding="utf-8")
            (fresh_extracted / "weights_best.h5").write_bytes(b"fresh_sd_weights")
            try:
                os.symlink(
                    str(fresh_extracted),
                    str(fresh_target),
                    target_is_directory=True,
                )
            except OSError:
                fresh_target.mkdir(parents=True, exist_ok=True)
                (fresh_target / "config.json").write_text(
                    '{"n_channel_in": 1}', encoding="utf-8"
                )
                (fresh_target / "weights_best.h5").write_bytes(b"fresh_sd_weights")
            return cls(None, name=name, basedir=str(fresh_base))

    fresh_loaded = _load_stardist_pretrained_safe(
        _FreshSymlinkStarDist2D, "2D_versatile_fluo"
    )
    assert fresh_loaded.init_args == (None, "2D_versatile_fluo", str(fresh_base))
    assert fresh_target.is_dir()
    assert not fresh_target.is_symlink()
    assert not os.path.islink(fresh_target)
    assert (fresh_target / "weights_best.h5").read_bytes() == b"fresh_sd_weights"
    assert (fresh_extracted / "weights_best.h5").read_bytes() == b"fresh_sd_weights"

    # copytree failure falls back cleanly to loading *_extracted directly
    keras_fb = tmp_path / "keras_fallback"
    monkeypatch.setenv("KERAS_HOME", str(keras_fb))
    fb_base = keras_fb / "models" / "StarDist2D" / "2D_versatile_fluo"
    fb_extracted = fb_base / "2D_versatile_fluo_extracted"
    fb_extracted.mkdir(parents=True)
    (fb_extracted / "config.json").write_text('{"n_channel_in": 1}', encoding="utf-8")
    (fb_extracted / "weights_best.h5").write_bytes(b"fb_weights")

    assert "_load_local_cached_stardist_model" in sd_mod._STARDIST_WORKER_SCRIPT
    with monkeypatch.context() as mp:
        mp.setattr(
            sd_mod.shutil,
            "copytree",
            lambda *_a, **_kw: (_ for _ in ()).throw(OSError("copy failed")),
        )
        fb_loaded = _load_stardist_pretrained_safe(_OfflineStarDist2D, "2D_versatile_fluo")
        assert fb_loaded.init_args == (None, "2D_versatile_fluo_extracted", str(fb_base))

    # (b) Mocked OSError / broken reparse point in cache probes never crashes
    fake_home = tmp_path / "reparse_home"
    cp_dir = tmp_path / "reparse_cp"
    bio_dir = tmp_path / "reparse_bio"
    ins_dir = tmp_path / "reparse_ins"
    sd_err_keras = tmp_path / "reparse_keras"
    for d in (fake_home, cp_dir, bio_dir, ins_dir, sd_err_keras):
        d.mkdir(parents=True)
    (cp_dir / "cpsam_v2").write_bytes(b"cp")
    (bio_dir / "fluorescence_nuclei_and_cells" / "0.1.0").mkdir(parents=True)
    (bio_dir / "fluorescence_nuclei_and_cells" / "0.1.0" / "instanseg.pt").write_bytes(b"pt")
    sd_err_dir = sd_err_keras / "models" / "StarDist2D" / "2D_versatile_fluo" / "2D_versatile_fluo"
    sd_err_dir.mkdir(parents=True)
    (sd_err_dir / "config.json").write_text("{}", encoding="utf-8")
    (sd_err_dir / "weights_best.h5").write_bytes(b"sd")

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    monkeypatch.setenv("IRIS_DATA_DIR", str(tmp_path / "reparse_iris_data"))
    monkeypatch.setenv("CELLPOSE_LOCAL_MODELS_PATH", str(cp_dir))
    monkeypatch.setenv("INSTANSEG_BIOIMAGEIO_PATH", str(bio_dir))
    monkeypatch.setenv("INSTANSEG_MODEL_PATH", str(ins_dir))
    monkeypatch.setenv("KERAS_HOME", str(sd_err_keras))

    def _raise_reparse_oserror(*_args, **_kwargs):
        raise OSError("WinError 1920: The file cannot be accessed by the system")

    for probe_name in ("is_file", "is_dir", "glob", "rglob"):
        with monkeypatch.context() as mp:
            mp.setattr(Path, probe_name, _raise_reparse_oserror)
            diag_err = diagnose_segmentation_backends()
            assert diag_err["cellpose"]["weights_path"] is None or probe_name in (
                "is_dir",
                "glob",
                "rglob",
            )
            assert diag_err["stardist"]["weights_cached"] is False or probe_name == "rglob"
            if probe_name == "is_file":
                assert diag_err["cellpose"]["weights_cached"] is False
                assert diag_err["instanseg"]["weights_cached"] is False
            if probe_name == "is_dir":
                fake_mod = types.ModuleType("_fake_pkg_reparse")
                fake_mod.__file__ = str(tmp_path / "_fake_pkg_reparse" / "__init__.py")
                mp.setitem(sys.modules, "_fake_pkg_reparse", fake_mod)
                assert seg_mod._find_package_subdir("_fake_pkg_reparse", "sub") is None
            assert (
                ins_mod._resolve_cached_instanseg_pt("fluorescence_nuclei_and_cells") is None
                or probe_name in ("is_dir", "glob", "rglob")
            )
            assert (
                ins_mod._resolve_explicit_instanseg_pt(
                    str(bio_dir / "fluorescence_nuclei_and_cells")
                )
                is None
                or probe_name in ("glob", "rglob")
            )
            assert (
                ins_mod._resolve_instanseg_model_and_target(
                    "fluorescence_nuclei_and_cells"
                )[0]
                == "fluorescence_nuclei_and_cells"
            )
            assert (
                sd_mod._resolve_cached_stardist_dir("2D_versatile_fluo") is None
                or probe_name == "rglob"
            )
            if probe_name in ("is_file", "glob"):
                assert seg_mod._is_valid_stardist_cache_dir(sd_err_dir) is False

    orig_stat = Path.stat

    def _raise_stat_on_cache(self: Path, *args, **kwargs):
        norm = str(self).replace("\\", "/")
        if not norm.endswith("data/bioimageio"):
            raise OSError("WinError 4390: The file or directory is not a reparse point")
        return orig_stat(self, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(Path, "stat", _raise_stat_on_cache)
        diag_stat = diagnose_segmentation_backends()
        assert diag_stat["cellpose"]["weights_cached"] is False
        assert diag_stat["instanseg"]["weights_cached"] is False
        assert diag_stat["stardist"]["weights_cached"] is False
        assert seg_mod._find_cellpose_cached_weights("cpsam_v2") is None
        assert seg_mod._find_instanseg_cached_weights("fluorescence_nuclei_and_cells") is None
        assert seg_mod._find_stardist_cached_weights("2D_versatile_fluo") is None
        assert ins_mod._resolve_cached_instanseg_pt("fluorescence_nuclei_and_cells") is None
        assert ins_mod._resolve_explicit_instanseg_pt(str(cp_dir / "cpsam_v2")) is None
        assert ins_mod._resolve_instanseg_model_and_target("fluorescence_nuclei_and_cells") == (
            "fluorescence_nuclei_and_cells",
            "all_outputs",
        )
        assert sd_mod._resolve_cached_stardist_dir("2D_versatile_fluo") is None

        cp_calls: List[Dict[str, Any]] = []

        class _RecordingCellposeModel:
            __module__ = "cellpose.models"

            def __init__(self, **kwargs):
                cp_calls.append(dict(kwargs))

        fake_cp_models = types.ModuleType("cellpose.models")
        fake_cp_models.__file__ = str(tmp_path / "cellpose" / "models.py")
        fake_cp_models.CellposeModel = _RecordingCellposeModel
        fake_cp_models.MODEL_NAMES = ["cpsam_v2"]
        fake_cp_models.MODEL_DIR = str(tmp_path / "cp_model_dir")

        mp.setattr(os.path, "exists", _raise_reparse_oserror)
        mp.setattr(Path, "is_file", _raise_reparse_oserror)
        CellposeBackend()._build_model(fake_cp_models, "cpu", False, "cpsam_v2", True)
        assert cp_calls == [{"gpu": False, "device": "cpu", "pretrained_model": "cpsam_v2"}]


def test_sequential_membrane_support_gating_and_normalized_max_projection():
    """Reject DAPI-only nuclear-fallback masks in sequential steps and balance dim markers."""
    rng = np.random.default_rng(42)
    h, w = 80, 120
    # Channels: 0=DAPI, 1=PanCK (bright: 2500), 2=CD45 (25x dimmer: 100)
    img = rng.normal(loc=10.0, scale=1.0, size=(3, h, w)).clip(0.0, None).astype(np.float32)

    # 3 nuclei: ID 1 (PanCK+ epithelial), ID 2 (CD45+ immune), ID 3 (stromal marker-negative)
    img[0, 15:25, 15:25] = 800.0
    img[0, 15:25, 55:65] = 800.0
    img[0, 15:25, 95:105] = 800.0

    # PanCK cytoplasmic ring around cell 1 only
    img[1, 10:30, 10:30] = 2500.0
    img[1, 15:25, 15:25] = 400.0

    # CD45 cytoplasmic ring (25x dimmer than PanCK) around cell 2 only
    img[2, 11:29, 51:69] = 100.0
    img[2, 15:25, 55:65] = 25.0

    nuc_gt = np.zeros((h, w), dtype=np.uint32)
    nuc_gt[15:25, 15:25] = 1
    nuc_gt[15:25, 55:65] = 2
    nuc_gt[15:25, 95:105] = 3

    class _BaseNucBackend(SegmentationBackend):
        name = "BaseNuc"

        def is_available(self) -> bool:
            return True

        def get_default_params(self) -> dict:
            return {}

        def segment(self, image, nuclear_channel, membrane_channel=None, **kwargs):
            return {"nuclear": nuc_gt.copy(), "cytoplasm": None}

    class _PanCkFallbackBackend(SegmentationBackend):
        name = "PanCkSeq"
        supports_cytoplasm = True

        def is_available(self) -> bool:
            return True

        def get_default_params(self) -> dict:
            return {}

        def segment(self, image, nuclear_channel, membrane_channel=None, **kwargs):
            cyto = np.zeros(image.shape[-2:], dtype=np.uint32)
            # True whole-cell mask on PanCK+ cell 1
            cyto[10:30, 10:30] = 10
            # Hallucinated DAPI-only nuclear-fallback blobs on PanCK- cells 2 & 3:
            # Cell 2 has tight nuclear-only contour (ring_area < 25% nuc_area)
            cyto[15:25, 55:65] = 20
            # Cell 3 has expanded halo over pure background noise (p75 < min_signal)
            cyto[11:29, 91:109] = 30
            return {"nuclear": np.zeros_like(cyto), "cytoplasm": cyto}

    class _Cd45FallbackBackend(SegmentationBackend):
        name = "Cd45Seq"
        supports_cytoplasm = True

        def is_available(self) -> bool:
            return True

        def get_default_params(self) -> dict:
            return {}

        def segment(self, image, nuclear_channel, membrane_channel=None, **kwargs):
            cyto = np.zeros(image.shape[-2:], dtype=np.uint32)
            # True CD45+ whole-cell mask on cell 2 + background hallucination on cell 3
            cyto[11:29, 51:69] = 21
            cyto[11:29, 91:109] = 31
            return {"nuclear": np.zeros_like(cyto), "cytoplasm": cyto}

    backends = {
        "BaseNuc": _BaseNucBackend(),
        "PanCkSeq": _PanCkFallbackBackend(),
        "Cd45Seq": _Cd45FallbackBackend(),
    }
    seq_step1 = SegmentationSequence(
        steps=[
            SegmentationStep("BaseNuc", {"nuclear_channel": 0}, rule="Nuclear (Base)"),
            SegmentationStep(
                "PanCkSeq",
                {"nuclear_channel": 0, "membrane_channels": [1]},
                rule="Cytoplasm (Sequential)",
            ),
        ],
        auto_complete_cytoplasm=False,
    )
    seq_step2 = SegmentationSequence(
        steps=[
            *seq_step1.steps,
            SegmentationStep(
                "Cd45Seq",
                {"nuclear_channel": 0, "membrane_channels": [2]},
                rule="Cytoplasm (Sequential)",
            ),
        ],
        auto_complete_cytoplasm=False,
    )
    seq_full = SegmentationSequence(
        steps=list(seq_step2.steps),
        auto_complete_cytoplasm=True,
        fallback_dilation_radius=4,
    )
    res_s1 = execute_group_sync("MultiPop1", seq_step1, img, backends, device="cpu")
    res_s2 = execute_group_sync("MultiPop2", seq_step2, img, backends, device="cpu")
    res = execute_group_sync("MultiPopFull", seq_full, img, backends, device="cpu")
    # Step 1 claims ONLY PanCK+ cell 1; cells 2 and 3 are rejected for Step 2 / Auto-dilate
    assert set(np.unique(res_s1["cytoplasm"]).tolist()) - {0} == {1}
    # Step 2 claims CD45+ cell 2 ({1, 2}); stromal cell 3 is rejected and left for Auto-dilate
    assert set(np.unique(res_s2["cytoplasm"]).tolist()) - {0} == {1, 2}
    # Final mask contains all 3 cells (cell 3 completed by fallback dilation radius=4)
    assert set(np.unique(res["cytoplasm"]).tolist()) - {0} == {1, 2, 3}
    assert int(np.count_nonzero(res["cytoplasm"] == 3)) > int(np.count_nonzero(nuc_gt == 3))

    # Multi-channel normalized max-projection ([1, 2]) rescues 25x dimmer CD45 in a combined step
    class _CombinedSeqBackend(SegmentationBackend):
        name = "CombinedSeq"
        supports_cytoplasm = True

        def is_available(self) -> bool:
            return True

        def get_default_params(self) -> dict:
            return {}

        def segment(self, image, nuclear_channel, membrane_channel=None, **kwargs):
            # Both PanCK ring and 25x dimmer CD45 ring are scaled to ~1.0 in synth_img[1]
            assert float(image[1, 12, 12]) > 0.8
            assert float(image[1, 12, 52]) > 0.8
            cyto = np.zeros(image.shape[-2:], dtype=np.uint32)
            cyto[10:30, 10:30] = 1
            cyto[11:29, 51:69] = 2
            cyto[11:29, 91:109] = 3
            return {"nuclear": np.zeros_like(cyto), "cytoplasm": cyto}

    seq_combined = SegmentationSequence(
        steps=[
            SegmentationStep("BaseNuc", {"nuclear_channel": 0}, rule="Nuclear (Base)"),
            SegmentationStep(
                "CombinedSeq",
                {"nuclear_channel": 0, "membrane_channels": [1, 2]},
                rule="Cytoplasm (Sequential)",
            ),
        ],
        auto_complete_cytoplasm=False,
    )
    res_comb = execute_group_sync(
        "CombinedPop",
        seq_combined,
        img,
        {"BaseNuc": _BaseNucBackend(), "CombinedSeq": _CombinedSeqBackend()},
        device="cpu",
    )
    # Cells 1 & 2 pass membrane gate; marker-negative cell 3 is rejected
    assert set(np.unique(res_comb["cytoplasm"]).tolist()) - {0} == {1, 2}

    # Nuclear-anchored overlap in reconcile_nuclear_and_cytoplasm_masks rejects tiny <25% fragments
    nuc_100 = np.zeros((32, 32), dtype=np.uint32)
    nuc_100[10:20, 10:20] = 1  # 100 px nucleus
    tiny_frag = np.zeros((32, 32), dtype=np.uint32)
    tiny_frag[10:12, 10:12] = 7  # 4 px fragment (100% of blob, but only 4% of nucleus!)
    rec_n, rec_c = reconcile_nuclear_and_cytoplasm_masks(nuc_100, tiny_frag)
    np.testing.assert_array_equal(rec_n, nuc_100)
    assert int(rec_c.max()) == 0


def test_compartment_mismatch_guards_and_stepwidget_filtering(qapp, monkeypatch, tmp_path):
    """Verify all 4 compartment-mismatch guards, StepWidget filtering, and norm percentile sync."""
    markers = ["DAPI", "PanCK"]
    sw = StepWidget(["Cellpose", "StarDist", "InstanSeg", "CellSAM"], markers)
    try:
        # 1. StepWidget default norm percentile syncing when Pre-clip Percentiles is OFF
        sw.combo_type.setCurrentText("Nuclear (Base)")
        sw.combo_method.setCurrentText("Cellpose")
        assert (sw.spin_norm_pmin.value(), sw.spin_norm_pmax.value()) == pytest.approx((1.0, 99.0))
        sw.combo_method.setCurrentText("InstanSeg")
        assert (sw.spin_norm_pmin.value(), sw.spin_norm_pmax.value()) == pytest.approx((0.1, 99.9))
        assert [sw.combo_is_model.itemText(i) for i in range(sw.combo_is_model.count())] == [
            "fluorescence_nuclei_and_cells",
            "fluorescence_nuclei",
        ]
        assert sw.combo_is_target.isEnabled() is False
        assert sw.get_step_config(markers).params["target"] == "nuclei"

        sw.combo_method.setCurrentText("StarDist")
        assert (sw.spin_norm_pmin.value(), sw.spin_norm_pmax.value()) == pytest.approx((1.0, 99.8))
        sw.combo_method.setCurrentText("CellSAM")
        assert (sw.spin_norm_pmin.value(), sw.spin_norm_pmax.value()) == pytest.approx((0.0, 99.9))

        # Cytoplasm (Sequential) filtering
        sw.combo_type.setCurrentText("Cytoplasm (Sequential)")
        sw.combo_method.setCurrentText("InstanSeg")
        assert [sw.combo_method.itemText(i) for i in range(sw.combo_method.count())] == [
            "Cellpose",
            "InstanSeg",
            "CellSAM",
        ]
        assert [sw.combo_is_model.itemText(i) for i in range(sw.combo_is_model.count())] == [
            "fluorescence_nuclei_and_cells",
            "fluorescence_cells",
        ]
        assert sw.combo_is_target.isEnabled() is False
        assert sw.get_step_config(markers).params["target"] == "cells"
        assert "nuclei" not in [
            sw.combo_cp_model.itemText(i) for i in range(sw.combo_cp_model.count())
        ]

        # Switching to Independent unlocks target and resets locked target to 'auto'
        sw.combo_type.setCurrentText("Independent (Whole-Cell / Dual)")
        assert [sw.combo_method.itemText(i) for i in range(sw.combo_method.count())] == [
            "Cellpose",
            "InstanSeg",
            "CellSAM",
        ]
        sw.combo_method.setCurrentText("InstanSeg")
        assert sw.combo_is_target.isEnabled() is True
        assert sw.get_step_config(markers).params["target"] == "auto"

        # Pre-clip Percentiles ON locks custom user percentiles across method changes
        sw.chk_pre_normalize_clip.setChecked(True)
        sw.spin_norm_pmin.setValue(2.5)
        sw.spin_norm_pmax.setValue(98.5)
        sw.combo_method.setCurrentText("Cellpose")
        assert (sw.spin_norm_pmin.value(), sw.spin_norm_pmax.value()) == pytest.approx((2.5, 98.5))
    finally:
        sw.close()
        qapp.processEvents()

    # 2. InstanSegBackend compartment coercion: fluorescence_cells in Nuclear & fluorescence_nuclei in Sequential
    import torch

    seen_targets: List[str] = []

    class _FakeISModel:
        def __init__(self, *_a, **_kw):
            pass

        def eval_medium_image(self, inp, target="all_outputs", **_kw):
            seen_targets.append(target)
            out = torch.zeros((1, 1, inp.shape[-2], inp.shape[-1]), dtype=torch.int32)
            out[0, 0, 4:14, 4:14] = 1
            return (out,)

    fake_is_mod = types.ModuleType("instanseg")
    fake_is_mod.InstanSeg = _FakeISModel
    monkeypatch.setitem(sys.modules, "instanseg", fake_is_mod)

    img2 = np.ones((2, 24, 24), dtype=np.float32) * 50.0
    is_be = InstanSegBackend()
    res_nuc = is_be.segment(
        img2[:1],
        nuclear_channel=0,
        membrane_channel=None,
        device="cpu",
        model_name="fluorescence_cells",
    )
    res_seq = is_be.segment(
        img2,
        nuclear_channel=0,
        membrane_channel=1,
        device="cpu",
        model_name="fluorescence_nuclei",
        skip_nuclear=True,
    )
    assert seen_targets == ["nuclei", "cells"]
    assert int(res_nuc["nuclear"].max()) == 1
    assert int(res_seq["cytoplasm"].max()) == 1

    # 3. Cellpose v4 model_type='nuclei' + skip_nuclear=True runs whole-cell pass & boosts CPU threads
    cp_eval_shapes: List[tuple] = []
    thread_history: List[int] = []
    orig_get_threads = torch.get_num_threads
    orig_set_threads = torch.set_num_threads
    import iris_viewer.engine.segmentation.cellpose_backend as cp_mod

    monkeypatch.setenv("IRIS_DATA_DIR", str(tmp_path / "workstation_cache"))
    monkeypatch.setattr(cp_mod.sys, "platform", "linux")
    monkeypatch.setattr(torch, "get_num_threads", lambda: 1)
    monkeypatch.setattr(torch, "set_num_threads", lambda n: thread_history.append(int(n)))

    class _FakeCPv4Model:
        def __init__(self, **_kw):
            pass

        def eval(self, img, channel_axis=None, **_kw):
            cp_eval_shapes.append(tuple(img.shape))
            out = np.zeros(img.shape[-2:], dtype=np.int32)
            out[3:15, 3:15] = 1
            return (out,)

    fake_cp_models = types.ModuleType("cellpose.models")
    fake_cp_models.CellposeModel = _FakeCPv4Model
    fake_cp_models.MODEL_NAMES = ["cpsam_v2"]
    fake_cp_pkg = types.ModuleType("cellpose")
    fake_cp_pkg.models = fake_cp_models
    monkeypatch.setitem(sys.modules, "cellpose", fake_cp_pkg)
    monkeypatch.setitem(sys.modules, "cellpose.models", fake_cp_models)

    try:
        cp_res = CellposeBackend().segment(
            img2,
            nuclear_channel=0,
            membrane_channel=1,
            device="cpu",
            model_type="nuclei",
            skip_nuclear=True,
        )
    finally:
        monkeypatch.setattr(torch, "get_num_threads", orig_get_threads)
        monkeypatch.setattr(torch, "set_num_threads", orig_set_threads)

    assert cp_eval_shapes == [(2, 24, 24)]
    assert int(cp_res["cytoplasm"].max()) == 1
    if (os.cpu_count() or 1) > 1:
        assert thread_history == [min(4, os.cpu_count() or 1), 1]

    # 4. StarDist guard in pipeline.py & StardistBackend
    errs_sd: List[str] = []
    nuc_seed = np.zeros((24, 24), dtype=np.uint32)
    nuc_seed[5:12, 5:12] = 1

    class _SeedNuc(SegmentationBackend):
        name = "SeedNuc"

        def is_available(self) -> bool:
            return True

        def get_default_params(self) -> dict:
            return {}

        def segment(self, image, nuclear_channel, membrane_channel=None, **kwargs):
            return {"nuclear": nuc_seed.copy(), "cytoplasm": None}

    seq_bad_sd = SegmentationSequence(
        steps=[
            SegmentationStep("SeedNuc", {"nuclear_channel": 0}, rule="Nuclear (Base)"),
            SegmentationStep(
                "StarDist",
                {"nuclear_channel": 0, "membrane_channels": [1]},
                rule="Cytoplasm (Sequential)",
            ),
        ],
        auto_complete_cytoplasm=False,
    )
    execute_group_sync(
        "BadSD",
        seq_bad_sd,
        img2,
        {"SeedNuc": _SeedNuc(), "StarDist": StardistBackend()},
        device="cpu",
        errors_out=errs_sd,
    )
    assert any("StarDist is a nuclear-only model" in e for e in errs_sd)
    with pytest.raises(ValueError, match="StarDist is a nuclear-only model"):
        StardistBackend().segment(img2, 0, 1, skip_nuclear=True)

    # 5. CellSAM norm_limits clips [0, 1] while preserving normalize=True CLAHE & Gauge Size import
    cs_seg_calls: List[Dict[str, Any]] = []
    cs_gaging_calls: List[int] = []

    class _FakeCSModel:
        def to(self, _dev):
            return self

    fake_cs_mod = types.ModuleType("cellSAM")
    fake_cs_mod.get_model = lambda **_kw: _FakeCSModel()

    def _fake_seg_cell(comp, _model, **kw):
        cs_seg_calls.append({"min": float(comp.min()), "max": float(comp.max()), "kw": dict(kw)})
        out = np.zeros(comp.shape[:2], dtype=np.int32)
        out[2:10, 2:10] = 1
        return out, None, None

    fake_cs_mod.segment_cellular_image = _fake_seg_cell
    fake_cs_wsi = types.ModuleType("cellSAM.wsi")
    fake_cs_wsi.segment_wsi = lambda *a, **k: np.zeros((24, 24), dtype=np.int32)
    fake_cs_pipe = types.ModuleType("cellSAM.cellsam_pipeline")
    fake_cs_pipe.normalize_image = lambda arr: arr
    fake_cs_pipe.use_cellsize_gaging = (
        lambda *_a, **_k: (cs_gaging_calls.append(1) or np.ones((24, 24), dtype=np.int32))
    )
    monkeypatch.setitem(sys.modules, "cellSAM", fake_cs_mod)
    monkeypatch.setitem(sys.modules, "cellSAM.wsi", fake_cs_wsi)
    monkeypatch.delitem(sys.modules, "cellSAM.cellsam_pipeline", raising=False)

    import importlib

    orig_import_module = importlib.import_module
    monkeypatch.setattr(
        importlib,
        "import_module",
        lambda name, package=None: (
            fake_cs_pipe
            if name == "cellSAM.cellsam_pipeline"
            else orig_import_module(name, package)
        ),
    )
    hot_img = np.linspace(-50.0, 500.0, 24 * 24, dtype=np.float32).reshape(1, 24, 24)
    CellSAMBackend().segment(
        hot_img,
        nuclear_channel=0,
        membrane_channel=None,
        device="cpu",
        use_wsi=False,
        norm_limits={0: (0.0, 100.0)},
    )
    assert len(cs_seg_calls) == 1
    assert cs_seg_calls[0]["min"] >= 0.0
    assert cs_seg_calls[0]["max"] <= 1.0
    assert cs_seg_calls[0]["kw"]["normalize"] is True

    CellSAMBackend().segment(
        hot_img,
        nuclear_channel=0,
        membrane_channel=None,
        device="cpu",
        use_wsi=True,
        gauge_cell_size=True,
    )
    assert cs_gaging_calls == [1]


def test_require_nuclear_match_toggle_and_standalone_parity_mocks(qapp, monkeypatch):
    """Verify Require 1:1 nuclear match ON vs OFF across UI, batch_service, and backends."""
    from iris_viewer.app.services.batch_service import _coerce_sequence

    markers = ["DAPI", "PanCK"]
    group = PipelineGroupWidget(["Cellpose", "InstanSeg", "CellSAM"], markers)
    try:
        assert group.chk_require_nuclear_match.isChecked() is True
        assert group.to_config_dict()["require_nuclear_match"] is True
        assert group.get_sequence().require_nuclear_match is True
        assert group.get_steps()[0].params["require_nuclear_match"] is True

        group.chk_require_nuclear_match.setChecked(False)
        cfg = group.to_config_dict()
        assert cfg["require_nuclear_match"] is False
        seq_off = group.get_sequence()
        assert seq_off.require_nuclear_match is False
        assert _coerce_sequence(seq_off).require_nuclear_match is False
        assert _coerce_sequence(group.get_steps()).require_nuclear_match is False

        group2 = PipelineGroupWidget(["Cellpose", "InstanSeg", "CellSAM"], markers)
        try:
            group2.apply_config_dict(cfg)
            assert group2.chk_require_nuclear_match.isChecked() is False
        finally:
            group2.close()
    finally:
        group.close()
        qapp.processEvents()

    # Anucleate whole-cell label 2 (no overlapping nucleus) is pruned when ON, preserved when OFF
    import torch

    img = np.ones((2, 32, 32), dtype=np.float32) * 100.0
    native_nuc = np.zeros((32, 32), dtype=np.int32)
    native_nuc[4:12, 4:12] = 1
    native_wc = np.zeros((32, 32), dtype=np.int32)
    native_wc[2:14, 2:14] = 1
    native_wc[18:28, 18:28] = 2  # Anucleate cell 2

    # InstanSeg ON vs OFF
    class _FakeDualIS:
        def __init__(self, *_a, **_kw):
            pass

        def eval_medium_image(self, inp, **_kw):
            stacked = np.stack([native_nuc, native_wc], axis=0)[np.newaxis, ...]
            return (torch.from_numpy(stacked),)

    fake_is = types.ModuleType("instanseg")
    fake_is.InstanSeg = _FakeDualIS
    monkeypatch.setitem(sys.modules, "instanseg", fake_is)

    seq_is_on = SegmentationSequence(
        steps=[
            SegmentationStep(
                "InstanSeg",
                {"nuclear_channel": 0, "membrane_channels": [1]},
                rule="Independent",
            )
        ],
        require_nuclear_match=True,
    )
    seq_is_off = SegmentationSequence(
        steps=[
            SegmentationStep(
                "InstanSeg",
                {"nuclear_channel": 0, "membrane_channels": [1]},
                rule="Independent",
            )
        ],
        require_nuclear_match=False,
    )
    res_is_on = execute_group_sync(
        "IS_ON", seq_is_on, img, {"InstanSeg": InstanSegBackend()}, device="cpu"
    )
    res_is_off = execute_group_sync(
        "IS_OFF", seq_is_off, img, {"InstanSeg": InstanSegBackend()}, device="cpu"
    )
    assert set(np.unique(res_is_on["cytoplasm"]).tolist()) - {0} == {1}
    assert set(np.unique(res_is_off["cytoplasm"]).tolist()) - {0} == {1, 2}
    np.testing.assert_array_equal(res_is_off["cytoplasm"], native_wc.astype(np.uint32))

    # Cellpose single-pass eval([mem, nuc]) when require_nuclear_match=False
    cp_calls: List[int] = []

    class _FakeDualCP:
        def __init__(self, **_kw):
            pass

        def eval(self, arr, channel_axis=None, **_kw):
            cp_calls.append(arr.ndim)
            if arr.ndim == 2:
                return (native_nuc.copy(),)
            return (native_wc.copy(),)

    fake_cp_m = types.ModuleType("cellpose.models")
    fake_cp_m.CellposeModel = _FakeDualCP
    fake_cp_m.MODEL_NAMES = ["cpsam_v2"]
    fake_cp_p = types.ModuleType("cellpose")
    fake_cp_p.models = fake_cp_m
    monkeypatch.setitem(sys.modules, "cellpose", fake_cp_p)
    monkeypatch.setitem(sys.modules, "cellpose.models", fake_cp_m)

    seq_cp_off = SegmentationSequence(
        steps=[
            SegmentationStep(
                "Cellpose",
                {"nuclear_channel": 0, "membrane_channels": [1]},
                rule="Independent",
            )
        ],
        require_nuclear_match=False,
    )
    res_cp_off = execute_group_sync(
        "CP_OFF", seq_cp_off, img, {"Cellpose": CellposeBackend()}, device="cpu"
    )
    assert cp_calls == [3]  # Single 2-channel pass only!
    np.testing.assert_array_equal(res_cp_off["cytoplasm"], native_wc.astype(np.uint32))

    # CellSAM single-pass [0, nuc, mem] when require_nuclear_match=False
    cs_passes: List[bool] = []

    class _FakeCS:
        def to(self, _d):
            return self

    fake_cs = types.ModuleType("cellSAM")
    fake_cs.get_model = lambda **_kw: _FakeCS()
    fake_cs.segment_cellular_image = lambda comp, _m, **_kw: (
        cs_passes.append(bool(np.any(comp[..., 2] > 0)))
        or (native_wc.copy(), None, None)
    )
    monkeypatch.setitem(sys.modules, "cellSAM", fake_cs)

    seq_cs_off = SegmentationSequence(
        steps=[
            SegmentationStep(
                "CellSAM",
                {"nuclear_channel": 0, "membrane_channels": [1], "use_wsi": "false"},
                rule="Independent",
            )
        ],
        require_nuclear_match=False,
    )
    res_cs_off = execute_group_sync(
        "CS_OFF", seq_cs_off, img, {"CellSAM": CellSAMBackend()}, device="cpu"
    )
    assert cs_passes == [True]
    np.testing.assert_array_equal(res_cs_off["cytoplasm"], native_wc.astype(np.uint32))


@pytest.mark.slow_regression
def test_stepwidget_defaults_standalone_ari_parity_live_backends(qapp, parity_crop):
    """StepWidget UI defaults achieve ARI == 1.0 parity against standalone upstream APIs."""
    from sklearn.metrics import adjusted_rand_score

    cp = CellposeBackend()
    sd = StardistBackend()
    ins = InstanSegBackend()
    if not (cp.is_available() and sd.is_available() and ins.is_available()):
        pytest.skip("Cellpose, StarDist, and InstanSeg required for live ARI parity test")

    markers = ["DAPI", "Membrane"]
    backends = {"Cellpose": cp, "StarDist": sd, "InstanSeg": ins}

    # 1. StarDist Nuclear (Base) via StepWidget defaults
    group = PipelineGroupWidget(["Cellpose", "StarDist", "InstanSeg"], markers)
    try:
        group.chk_auto_complete_cyto.setChecked(False)
        sw = group.step_widgets[0]
        sw.combo_type.setCurrentText("Nuclear (Base)")
        sw.combo_method.setCurrentText("StarDist")
        res_sd = execute_group_sync(
            "SD_UI", group.get_sequence(), parity_crop, backends, device="cpu"
        )

        # 2. InstanSeg Nuclear (Base) & Independent (require_nuclear_match=False) via StepWidget
        sw.combo_type.setCurrentText("Nuclear (Base)")
        sw.combo_method.setCurrentText("InstanSeg")
        res_is_nuc = execute_group_sync(
            "IS_NUC_UI", group.get_sequence(), parity_crop, backends, device="cpu"
        )

        group.chk_require_nuclear_match.setChecked(False)
        sw.combo_type.setCurrentText("Independent (Whole-Cell / Dual)")
        sw.combo_method.setCurrentText("InstanSeg")
        sw.combo_mem.set_checked_items(["Membrane"])
        res_is_ind = execute_group_sync(
            "IS_IND_UI", group.get_sequence(), parity_crop, backends, device="cpu"
        )

        # 3. Cellpose Independent (require_nuclear_match=False) via StepWidget defaults
        cp_dev = resolve_segmentation_device()
        sw.combo_type.setCurrentText("Independent (Whole-Cell / Dual)")
        sw.combo_method.setCurrentText("Cellpose")
        sw.combo_mem.set_checked_items(["Membrane"])
        res_cp_ind = execute_group_sync(
            "CP_IND_UI", group.get_sequence(), parity_crop, backends, device=cp_dev
        )
    finally:
        group.close()
        qapp.processEvents()

    import torch
    from cellpose import models as cp_models
    from instanseg import InstanSeg

    # Standalone InstanSeg
    nat_is = InstanSeg("fluorescence_nuclei_and_cells", device="cpu", verbosity=0)
    nat_is_nuc = (
        nat_is.eval_small_image(
            torch.from_numpy(parity_crop[:1].astype(np.float32)).unsqueeze(0),
            pixel_size=None,
            normalise=True,
            target="nuclei",
        )[0]
        .cpu()
        .numpy()[0, 0]
        .astype(np.int32)
    )
    nat_is_all = (
        nat_is.eval_small_image(
            torch.from_numpy(parity_crop.astype(np.float32)).unsqueeze(0),
            pixel_size=None,
            normalise=True,
            target="all_outputs",
        )[0]
        .cpu()
        .numpy()[0]
        .astype(np.int32)
    )
    assert adjusted_rand_score(nat_is_nuc.ravel(), res_is_nuc["nuclear"].ravel()) == pytest.approx(
        1.0
    )
    assert adjusted_rand_score(
        nat_is_all[0].ravel(), res_is_ind["nuclear"].ravel()
    ) == pytest.approx(1.0)
    assert adjusted_rand_score(
        nat_is_all[1].ravel(), res_is_ind["cytoplasm"].ravel()
    ) == pytest.approx(1.0)

    # Standalone Cellpose single-pass eval([mem, nuc])
    nat_cp_model = cp_models.CellposeModel(
        gpu=(cp_dev in ("cuda", "mps")),
        device=torch.device(cp_dev),
        pretrained_model="cpsam_v2",
    )
    nat_cp_wc = nat_cp_model.eval(
        np.stack([parity_crop[1], parity_crop[0]], axis=0).astype(np.float32),
        channel_axis=0,
    )[0]
    assert adjusted_rand_score(nat_cp_wc.ravel(), res_cp_ind["cytoplasm"].ravel()) == pytest.approx(
        1.0
    )

    # Standalone StarDist via StardistBackend direct native call
    nat_sd = sd.segment(
        parity_crop[:1],
        nuclear_channel=0,
        membrane_channel=None,
        device="cpu",
        use_model_default_thresholds=True,
        pre_normalize_clip=False,
        norm_pmin=1.0,
        norm_pmax=99.8,
    )["nuclear"]
    assert adjusted_rand_score(nat_sd.ravel(), res_sd["nuclear"].ravel()) == pytest.approx(1.0)


def test_pipeline_builder_export_and_apply_ui_state(qapp, tmp_path):
    """PipelineBuilderWidget.export_ui_state / apply_ui_state round-trips & tolerates partial dicts."""
    pb = PipelineBuilderWidget()
    pb2 = PipelineBuilderWidget()
    try:
        pb.set_samples(["S1", "S2", "S3"], active_samples=["S1"])
        pb._add_group()
        mask_dir = tmp_path / "custom_masks"
        pb.set_mask_save_dir(mask_dir)
        pb.chk_save_masks_to_disk.setChecked(True)
        pb.chk_auto_preview.setChecked(True)
        pb.tab_widget.setCurrentIndex(1)
        pb.sample_scope_bar.set_checked_samples(["S2", "S3"], emit=False)
        pb.sample_scope_bar.set_scope_mode("selected", emit=False)

        exported = pb.export_ui_state()
        assert exported == {
            "save_masks_to_disk": True,
            "save_masks_user_overridden": True,
            "mask_save_dir": str(mask_dir),
            "auto_preview": True,
            "active_tab_index": 1,
            "sample_scope_mode": "Selected Samples",
            "selected_samples": ["S2", "S3"],
        }

        pb2.set_samples(["S1", "S2", "S3"], active_samples=["S1"])
        pb2._add_group()
        pb2.apply_ui_state(exported)
        assert pb2.export_ui_state() == exported
        assert pb2.get_mask_save_dir() == mask_dir

        # Partial / malformed dicts never raise and preserve _save_masks_user_overridden=False
        pb3 = PipelineBuilderWidget()
        try:
            pb3.apply_ui_state({})
            pb3.apply_ui_state({"active_tab_index": 99, "save_masks_to_disk": False})
            assert pb3._save_masks_user_overridden is False
            assert pb3.should_save_masks_to_disk() is False
            assert pb3.tab_widget.currentIndex() == 0
        finally:
            pb3.close()
    finally:
        pb.close()
        pb2.close()
        qapp.processEvents()
