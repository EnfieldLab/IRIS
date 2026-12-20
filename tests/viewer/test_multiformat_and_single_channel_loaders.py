"""Tests for pyramidal TIFF loaders, axis normalization, 1-ch folders, panel config, and external masks.

- Covers pyramidal Zarr-group ContainsGroupError regression and multi-axis CHW normalization
- Covers 1-channel-per-TIFF discovery, nuclear-first ordering, deduplication, and standardization
- Covers ViewerPanelConfigDialog, StepWidget nuclear aliases, Load Mask Directory, and companion masks
- Covers live ViewerController directory loading across all 5 /examples datasets
"""
from __future__ import annotations

import gc
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import dask.array as da
import numpy as np
import pandas as pd
import pytest
import qtpy
import tifffile
import zarr
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QDialog, QFileDialog, QLineEdit, QMessageBox, QPushButton
from zarr.errors import ContainsGroupError

from iris_analyzer.density import compute_cell_density
from iris_analyzer.proportion import compute_cell_proportions
from iris_viewer.app.controller import ViewerController
from iris_viewer.app.services.image_service import standardize_directory_samples
from iris_viewer.engine.feature_extraction import extract_cell_features
from iris_viewer.engine.segmentation.base import SegmentationBackend
from iris_viewer.io.loaders import (
    SampleImageSource,
    deduplicate_marker_names,
    discover_sample_sources,
    is_nuclear_marker_name,
    load_existing_mask,
    load_multichannel_tiff,
    normalize_array_to_chw,
    parse_channel_mapping_dict,
    probe_channel_count,
    probe_ome_channel_names,
    probe_panel_metadata,
)
from iris_viewer.io.mask_store import (
    discover_saved_masks_in_directory,
    load_saved_sample_masks,
)
from iris_viewer.widgets.config_dialogs import ViewerPanelConfigDialog
from iris_viewer.widgets.phenotyping.thresholding import (
    assess_gating_quality,
    compute_optimal_threshold,
)
from iris_viewer.widgets.segmentation_pipeline_builder import StepWidget

_EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples"


def _pump_until(qapp: Any, predicate: Any, timeout_s: float = 20.0) -> None:
    """Process Qt events until *predicate* holds or raise TimeoutError."""
    deadline = time.monotonic() + timeout_s
    while not predicate():
        qapp.processEvents()
        if time.monotonic() > deadline:
            raise TimeoutError("Timed out waiting for Qt/worker condition.")
        time.sleep(0.02)
    qapp.processEvents()


def _close_controller(ctrl: ViewerController, qapp: Any) -> None:
    """Shut down workers, dialogs, and the napari viewer cleanly."""
    try:
        ctrl.pipeline_service.cancel_all()
    except Exception:
        pass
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


def _sha256(path: Path) -> str:
    """Return hex SHA-256 digest of *path*."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_1ch_folder(
    folder: Path,
    marker_planes: Dict[str, np.ndarray],
) -> Dict[str, Path]:
    """Write 1-channel-per-TIFF planes into *folder* and return {marker: path}."""
    folder.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}
    for marker, plane in marker_planes.items():
        out_path = folder / f"{marker}.tiff"
        tifffile.imwrite(str(out_path), np.asarray(plane), photometric="minisblack")
        paths[marker] = out_path
    return paths


def _make_bimodal_tissue_and_mask(
    shape: Tuple[int, int] = (128, 128),
) -> Tuple[np.ndarray, np.ndarray]:
    """Build a (3, H, W) synthetic tissue [DAPI, CD8, PanCK] and 10-cell 2D mask."""
    h, w = shape
    rng = np.random.default_rng(7)
    img = rng.uniform(5.0, 15.0, size=(3, h, w)).astype(np.float32)
    mask = np.zeros((h, w), dtype=np.uint32)

    centers = [
        (20, 20),
        (20, 50),
        (20, 80),
        (20, 110),
        (55, 20),
        (55, 55),
        (55, 95),
        (95, 25),
        (95, 65),
        (95, 105),
    ]
    yy, xx = np.ogrid[:h, :w]
    for cid, (cy, cx) in enumerate(centers, start=1):
        cell_region = ((yy - cy) ** 2 + (xx - cx) ** 2) <= 7**2
        mask[cell_region] = cid
        img[0][cell_region] = 4200.0 + cid * 50.0
        if cid <= 5:
            img[1][cell_region] = 3200.0 + cid * 80.0
            img[2][cell_region] = 60.0 + cid * 5.0
        else:
            img[1][cell_region] = 70.0 + cid * 5.0
            img[2][cell_region] = 3600.0 + cid * 80.0
    return img, mask


def test_pyramidal_zarr_group_tiff_and_qptiff_regression(tmp_path: Path) -> None:
    """Verify multi-series pyramidal TIFF/QPTIFF reads level=0 lazily without ContainsGroupError."""
    full_pyr = np.arange(4 * 48 * 64, dtype=np.uint16).reshape(4, 48, 64)
    half_pyr = full_pyr[:, ::2, ::2]
    thumb = np.full((16, 16, 3), 120, dtype=np.uint8)

    pyr_tiff = tmp_path / "pyramidal_slide.tiff"
    with tifffile.TiffWriter(str(pyr_tiff)) as tif:
        tif.write(full_pyr, photometric="minisblack", subifds=1)
        tif.write(half_pyr, photometric="minisblack", subfiletype=1)
        tif.write(thumb, photometric="rgb", subfiletype=tifffile.FILETYPE.REDUCEDIMAGE)

    raw_store = tifffile.imread(str(pyr_tiff), aszarr=True)
    assert hasattr(zarr.open(raw_store, mode="r"), "keys")
    with pytest.raises(ContainsGroupError):
        da.from_zarr(raw_store)

    loaded_pyr, n_ch_pyr = load_multichannel_tiff(pyr_tiff)
    assert isinstance(loaded_pyr, da.Array)
    assert n_ch_pyr == 4
    assert loaded_pyr.shape == (4, 48, 64)
    np.testing.assert_array_equal(loaded_pyr.compute(), full_pyr)
    assert probe_channel_count(pyr_tiff) == 4
    assert probe_panel_metadata(pyr_tiff)["num_channels"] == 4

    qptiff_markers = ["DAPI", "PanCK", "CD8"]
    full_qp = np.arange(3 * 40 * 48, dtype=np.uint16).reshape(3, 40, 48)
    half_qp = full_qp[:, ::2, ::2]
    qptiff_path = tmp_path / "sample_scan.qptiff"
    with tifffile.TiffWriter(str(qptiff_path)) as tif:
        for idx, marker in enumerate(qptiff_markers):
            desc = (
                "<PerkinElmer-QPI-ImageDescription>"
                f"<Biomarker>{marker}</Biomarker>"
                "</PerkinElmer-QPI-ImageDescription>"
            )
            tif.write(full_qp[idx], photometric="minisblack", description=desc, metadata=None)
        for idx in range(len(qptiff_markers)):
            tif.write(
                half_qp[idx],
                photometric="minisblack",
                subfiletype=tifffile.FILETYPE.REDUCEDIMAGE,
                metadata=None,
            )
        tif.write(
            thumb,
            photometric="rgb",
            subfiletype=tifffile.FILETYPE.REDUCEDIMAGE,
            metadata=None,
        )

    qp_store = tifffile.imread(str(qptiff_path), aszarr=True)
    with pytest.raises(ContainsGroupError):
        da.from_zarr(qp_store)

    loaded_qp, n_ch_qp = load_multichannel_tiff(qptiff_path)
    assert isinstance(loaded_qp, da.Array)
    assert n_ch_qp == 3
    assert loaded_qp.shape == (3, 40, 48)
    np.testing.assert_array_equal(loaded_qp.compute(), full_qp)
    assert probe_channel_count(qptiff_path) == 3
    qp_meta = probe_panel_metadata(qptiff_path)
    assert qp_meta["num_channels"] == 3
    assert qp_meta["channel_names"] == qptiff_markers

    macro_first = tmp_path / "macro_first_pyramidal.tiff"
    with tifffile.TiffWriter(str(macro_first)) as tif:
        tif.write(thumb, photometric="rgb", subfiletype=tifffile.FILETYPE.MACRO)
        tif.write(full_pyr, photometric="minisblack", subifds=1)
        tif.write(half_pyr, photometric="minisblack", subfiletype=1)

    loaded_mf, n_ch_mf = load_multichannel_tiff(macro_first)
    assert isinstance(loaded_mf, da.Array)
    assert n_ch_mf == 4
    assert loaded_mf.shape == (4, 48, 64)
    np.testing.assert_array_equal(loaded_mf.compute(), full_pyr)
    assert probe_channel_count(macro_first) == 4
    assert probe_panel_metadata(macro_first)["num_channels"] == 4


def test_normalize_array_to_chw_and_tiff_roundtrips(tmp_path: Path) -> None:
    """Verify CHW normalization and TIFF roundtrips across CYX, YXC, YXS, XYC, TCYX, ZCYX, and YX."""
    h, w = 24, 32
    cases: List[Tuple[str, str, Tuple[int, ...], Dict[str, Any], np.ndarray]] = []

    arr_cyx = np.arange(5 * h * w, dtype=np.uint16).reshape(5, h, w)
    cases.append(
        (
            "cyx",
            "CYX",
            (5, h, w),
            {"ome": True, "photometric": "minisblack", "metadata": {"axes": "CYX"}},
            arr_cyx,
        )
    )

    arr_yxc_8 = np.arange(h * w * 8, dtype=np.uint16).reshape(h, w, 8)
    cases.append(
        (
            "yxc_8",
            "YXC",
            (8, h, w),
            {"photometric": "minisblack", "metadata": {"axes": "YXC"}},
            np.moveaxis(arr_yxc_8, -1, 0),
        )
    )

    arr_yxc_3 = np.arange(h * w * 3, dtype=np.uint16).reshape(h, w, 3)
    cases.append(
        (
            "yxc_3",
            "YXC",
            (3, h, w),
            {"photometric": "minisblack", "metadata": {"axes": "YXC"}},
            np.moveaxis(arr_yxc_3, -1, 0),
        )
    )

    arr_yxs = (np.arange(h * w * 3, dtype=np.uint16).reshape(h, w, 3) % 251).astype(np.uint8)
    cases.append(
        (
            "yxs",
            "YXS",
            (3, h, w),
            {"photometric": "rgb"},
            np.moveaxis(arr_yxs, -1, 0),
        )
    )

    arr_xyc = np.arange(w * h * 4, dtype=np.uint16).reshape(w, h, 4)
    cases.append(
        (
            "xyc",
            "XYC",
            (4, h, w),
            {"photometric": "minisblack", "metadata": {"axes": "XYC"}},
            np.transpose(arr_xyc, (2, 1, 0)),
        )
    )

    arr_tcyx = np.arange(2 * 4 * h * w, dtype=np.uint16).reshape(2, 4, h, w)
    cases.append(
        (
            "tcyx",
            "TCYX",
            (4, h, w),
            {"ome": True, "photometric": "minisblack", "metadata": {"axes": "TCYX"}},
            arr_tcyx[0],
        )
    )

    arr_zcyx = np.arange(2 * 4 * h * w, dtype=np.uint16).reshape(2, 4, h, w)
    cases.append(
        (
            "zcyx",
            "ZCYX",
            (4, h, w),
            {"ome": True, "photometric": "minisblack", "metadata": {"axes": "ZCYX"}},
            arr_zcyx[0],
        )
    )

    arr_yx = np.arange(h * w, dtype=np.uint16).reshape(h, w)
    cases.append(
        (
            "yx",
            "YX",
            (1, h, w),
            {"photometric": "minisblack"},
            arr_yx[np.newaxis, ...],
        )
    )

    raw_arrays = {
        "cyx": arr_cyx,
        "yxc_8": arr_yxc_8,
        "yxc_3": arr_yxc_3,
        "yxs": arr_yxs,
        "xyc": arr_xyc,
        "tcyx": arr_tcyx,
        "zcyx": arr_zcyx,
        "yx": arr_yx,
    }

    for tag, axes, expected_shape, write_kwargs, expected_chw in cases:
        raw = raw_arrays[tag]
        norm_arr, norm_ch = normalize_array_to_chw(raw, axes=axes)
        assert norm_ch == expected_shape[0], tag
        assert norm_arr.shape == expected_shape, tag
        np.testing.assert_array_equal(np.asarray(norm_arr), expected_chw)

        if tag in ("cyx", "yxc_8", "yxc_3", "yxs", "yx"):
            inferred_arr, inferred_ch = normalize_array_to_chw(raw, axes=None)
            assert inferred_ch == expected_shape[0], f"{tag}_inferred"
            assert inferred_arr.shape == expected_shape, f"{tag}_inferred"
            np.testing.assert_array_equal(np.asarray(inferred_arr), expected_chw)

        tiff_path = tmp_path / f"{tag}.tiff"
        tifffile.imwrite(str(tiff_path), raw, **write_kwargs)
        loaded_da, loaded_ch = load_multichannel_tiff(tiff_path)
        assert isinstance(loaded_da, da.Array), tag
        assert loaded_ch == expected_shape[0], tag
        assert loaded_da.shape == expected_shape, tag
        np.testing.assert_array_equal(loaded_da.compute(), expected_chw)


def test_load_existing_mask_normalization_and_preprocess_nan_inf(tmp_path: Path) -> None:
    """Verify load_existing_mask channel normalization and _preprocess_channel NaN/Inf sanitization."""
    h, w = 24, 32
    mask_hw2 = np.zeros((h, w, 2), dtype=np.uint32)
    mask_hw2[4:10, 5:12, 0] = 1
    mask_hw2[2:12, 3:14, 1] = 1
    mask_hw2_path = tmp_path / "mask_hw2.tiff"
    tifffile.imwrite(
        str(mask_hw2_path),
        mask_hw2,
        photometric="minisblack",
        metadata={"axes": "YXC"},
    )
    loaded_hw2 = load_existing_mask(mask_hw2_path)
    assert loaded_hw2 is not None
    assert loaded_hw2.dtype == np.uint32
    assert loaded_hw2.shape == (2, h, w)
    np.testing.assert_array_equal(loaded_hw2, np.moveaxis(mask_hw2, -1, 0))

    mask_1hw = np.zeros((1, h, w), dtype=np.uint16)
    mask_1hw[0, 8:16, 10:20] = 7
    mask_1hw_path = tmp_path / "mask_1hw.tiff"
    tifffile.imwrite(
        str(mask_1hw_path),
        mask_1hw,
        photometric="minisblack",
        metadata={"axes": "CYX"},
    )
    loaded_1hw = load_existing_mask(mask_1hw_path)
    assert loaded_1hw is not None
    assert loaded_1hw.dtype == np.uint32
    assert loaded_1hw.shape == (h, w)
    np.testing.assert_array_equal(loaded_1hw, mask_1hw[0].astype(np.uint32))

    class _DummyBackend(SegmentationBackend):
        name = "DummyBackend"

        def is_available(self) -> bool:
            return True

        def segment(
            self,
            image: np.ndarray,
            nuclear_channel: int,
            membrane_channel: Optional[int],
            diameter: Optional[float],
            device: str,
            expand_radius: int = 0,
            **kwargs: Any,
        ) -> Dict[str, Optional[np.ndarray]]:
            return {"nuclear": None, "cytoplasm": None}

        def get_default_params(self) -> Dict[str, Any]:
            return {}

    backend = _DummyBackend()
    dirty = np.linspace(10.0, 2000.0, h * w, dtype=np.float32).reshape(h, w)
    dirty[0, 0] = np.nan
    dirty[1, 3] = np.inf
    dirty[2, 5] = -np.inf

    clipped = backend._preprocess_channel(dirty, gaussian_sigma=1.0, clip=True)
    assert clipped.dtype == np.float32
    assert clipped.shape == (h, w)
    assert np.all(np.isfinite(clipped))
    assert float(clipped.min()) >= 0.0
    assert float(clipped.max()) <= 1.0
    assert float(clipped[-1, -1]) > float(clipped[4, 0])

    unclipped = backend._preprocess_channel(dirty, gaussian_sigma=0.0, clip=False)
    assert unclipped.dtype == np.float32
    assert np.all(np.isfinite(unclipped))


def test_single_channel_folder_discovery_nuclear_order_dedup_and_standardize(
    tmp_path: Path,
) -> None:
    """Verify 1-ch folder discovery, nuclear-first ordering, deduplication, and OME-TIFF output."""
    for positive in (
        "DAPI",
        "DAPI-01",
        "dsDNA",
        "Histone H3",
        "HistoneH3",
        "Hoechst 33342",
        "DNA1",
        "DNA",
        "H3",
        "SYTOX",
        "DRAQ5",
        "191Ir",
        "193Ir",
    ):
        assert is_nuclear_marker_name(positive) is True
    for negative in ("CD8", "CD45RO", "PanCK", "", "Ch_1"):
        assert is_nuclear_marker_name(negative) is False

    assert deduplicate_marker_names(["CD45RO", "CD45RO"]) == ["CD45RO", "CD45RO_2"]
    assert deduplicate_marker_names(["CD45RO", "cd45ro", "CD8", ""]) == [
        "CD45RO",
        "cd45ro_2",
        "CD8",
        "Ch_4",
    ]

    h, w = 24, 32
    sample_dir = tmp_path / "sampleA"
    planes_a = {
        "CD8": np.full((h, w), 100, dtype=np.uint16),
        "CD45RO": np.full((h, w), 200, dtype=np.uint16),
        "dsDNA": np.full((h, w), 300, dtype=np.uint16),
        "DAPI-01": np.full((h, w), 400, dtype=np.uint16),
    }
    raw_paths_a = _write_1ch_folder(sample_dir, planes_a)
    raw_hashes_a = {m: _sha256(p) for m, p in raw_paths_a.items()}

    sources_a = discover_sample_sources(sample_dir)
    assert list(sources_a.keys()) == ["sampleA"]
    src_a = sources_a["sampleA"]
    assert isinstance(src_a, SampleImageSource)
    assert src_a.is_standardized is False
    assert src_a.channel_paths is not None
    assert [p.stem for p in src_a.channel_paths] == [
        "DAPI-01",
        "dsDNA",
        "CD45RO",
        "CD8",
    ]

    meta_a = probe_panel_metadata(src_a)
    assert meta_a["num_channels"] == 4
    assert meta_a["channel_names"] == ["DAPI-01", "dsDNA", "CD45RO", "CD8"]

    lazy_a, n_ch_a = load_multichannel_tiff(src_a)
    assert isinstance(lazy_a, da.Array)
    assert n_ch_a == 4
    assert lazy_a.shape == (4, h, w)
    arr_a = lazy_a.compute()
    assert [int(arr_a[idx, 0, 0]) for idx in range(4)] == [400, 300, 200, 100]

    out_a = standardize_directory_samples(
        sources_a,
        selected_indices=None,
        marker_names=meta_a["channel_names"],
    )
    std_a = sample_dir / "sampleA_image.tiff"
    assert out_a["sampleA"] == std_a
    assert std_a.is_file()
    assert probe_ome_channel_names(std_a) == ["DAPI-01", "dsDNA", "CD45RO", "CD8"]
    for m, p in raw_paths_a.items():
        assert _sha256(p) == raw_hashes_a[m]

    rediscovered_a = discover_sample_sources(sample_dir)
    assert rediscovered_a["sampleA"].is_standardized is True
    assert rediscovered_a["sampleA"].primary_path == std_a

    cohort_dir = tmp_path / "cohort"
    cohort_raw_hashes: Dict[Path, str] = {}
    for sub_name, offset in (("1", 10), ("2", 20)):
        sub_planes = {
            "CD8": np.full((h, w), 100 + offset, dtype=np.uint16),
            "CD45RO": np.full((h, w), 200 + offset, dtype=np.uint16),
            "dsDNA": np.full((h, w), 300 + offset, dtype=np.uint16),
            "DAPI-01": np.full((h, w), 400 + offset, dtype=np.uint16),
        }
        for p in _write_1ch_folder(cohort_dir / sub_name, sub_planes).values():
            cohort_raw_hashes[p] = _sha256(p)

    core1_mask_dir = cohort_dir / "iris_masks" / "Core1"
    core1_mask_dir.mkdir(parents=True)
    tifffile.imwrite(
        str(core1_mask_dir / "StarDist_mask.tiff"),
        np.ones((h, w), dtype=np.uint32),
    )
    tifffile.imwrite(
        str(core1_mask_dir / "exclusion_mask.tiff"),
        np.zeros((h, w), dtype=np.uint8),
    )
    tifffile.imwrite(
        str(core1_mask_dir / "annotated_regions_mask.tiff"),
        np.zeros((h, w), dtype=np.uint8),
    )

    assert discover_sample_sources(cohort_dir / "iris_masks") == {}
    assert discover_sample_sources(core1_mask_dir) == {}
    cohort_sources = discover_sample_sources(cohort_dir)
    assert list(cohort_sources.keys()) == ["1", "2"]
    assert "Core1" not in cohort_sources

    out_cohort = standardize_directory_samples(
        cohort_sources,
        selected_indices=None,
        marker_names=["DAPI-01", "dsDNA", "CD45RO", "CD8"],
    )
    assert out_cohort == {
        "1": cohort_dir / "1_image.tiff",
        "2": cohort_dir / "2_image.tiff",
    }
    for out_file in out_cohort.values():
        assert out_file.is_file()
        assert probe_ome_channel_names(out_file) == ["DAPI-01", "dsDNA", "CD45RO", "CD8"]
    for raw_p, digest in cohort_raw_hashes.items():
        assert _sha256(raw_p) == digest


def test_image_service_on_load_directory_standardizes_single_and_cohort(
    qapp: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ImageService.on_load_directory writes <sample>_image.tiff and leaves raw files intact."""
    h, w = 32, 32
    cohort_dir = tmp_path / "cohort_ui"
    raw_hashes: Dict[Path, str] = {}
    for sub_name, base in (("1", 50), ("2", 90)):
        planes = {
            "CD8": np.full((h, w), base + 1, dtype=np.uint16),
            "CD45RO": np.full((h, w), base + 2, dtype=np.uint16),
            "dsDNA": np.full((h, w), base + 3, dtype=np.uint16),
            "DAPI-01": np.full((h, w), base + 4, dtype=np.uint16),
        }
        for p in _write_1ch_folder(cohort_dir / sub_name, planes).values():
            raw_hashes[p] = _sha256(p)

    core1_mask_dir = cohort_dir / "iris_masks" / "Core1"
    core1_mask_dir.mkdir(parents=True)
    tifffile.imwrite(
        str(core1_mask_dir / "Cellpose_mask.tiff"),
        np.ones((h, w), dtype=np.uint32),
    )

    seen_initial: List[List[str]] = []

    def _auto_accept_dialog(dlg_self: ViewerPanelConfigDialog) -> Any:
        seen_initial.append(list(dlg_self._initial_markers))
        dlg_self._validate_and_accept()
        return QDialog.Accepted

    monkeypatch.setattr(ViewerPanelConfigDialog, "exec", _auto_accept_dialog)

    ctrl = ViewerController(show=False)
    try:
        ctrl.image_svc.on_load_directory(str(cohort_dir))
        _pump_until(
            qapp,
            lambda: ctrl.state.raw_image is not None and len(ctrl._active_workers) == 0,
        )

        assert seen_initial == [["DAPI-01", "dsDNA", "CD45RO", "CD8"]]
        assert ctrl.state.markers == ["DAPI-01", "dsDNA", "CD45RO", "CD8"]
        assert sorted(ctrl.state.file_map.keys()) == ["1", "2"]
        assert ctrl.state.file_map["1"] == cohort_dir / "1_image.tiff"
        assert ctrl.state.file_map["2"] == cohort_dir / "2_image.tiff"
        assert (cohort_dir / "1_image.tiff").is_file()
        assert (cohort_dir / "2_image.tiff").is_file()
        assert probe_ome_channel_names(cohort_dir / "1_image.tiff") == [
            "DAPI-01",
            "dsDNA",
            "CD45RO",
            "CD8",
        ]
        assert ctrl.state.raw_image.shape == (4, h, w)
        for raw_p, digest in raw_hashes.items():
            assert _sha256(raw_p) == digest

        single_dir = tmp_path / "sampleSingle"
        single_planes = {
            "CD8": np.full((h, w), 11, dtype=np.uint16),
            "CD45RO": np.full((h, w), 22, dtype=np.uint16),
            "dsDNA": np.full((h, w), 33, dtype=np.uint16),
            "DAPI-01": np.full((h, w), 44, dtype=np.uint16),
        }
        single_raw = _write_1ch_folder(single_dir, single_planes)
        single_hashes = {m: _sha256(p) for m, p in single_raw.items()}

        ctrl.state.markers = []
        ctrl.state._directory_loaded_once = False
        ctrl.image_svc.on_load_directory(str(single_dir))
        _pump_until(
            qapp,
            lambda: (
                ctrl.state.current_sample_name == "sampleSingle"
                and ctrl.state.raw_image is not None
                and len(ctrl._active_workers) == 0
            ),
        )
        assert ctrl.state.file_map == {"sampleSingle": single_dir / "sampleSingle_image.tiff"}
        assert (single_dir / "sampleSingle_image.tiff").is_file()
        assert probe_ome_channel_names(single_dir / "sampleSingle_image.tiff") == [
            "DAPI-01",
            "dsDNA",
            "CD45RO",
            "CD8",
        ]
        for m, p in single_raw.items():
            assert _sha256(p) == single_hashes[m]
    finally:
        _close_controller(ctrl, qapp)


def test_viewer_panel_config_dialog_and_step_widget_nuclear_aliases(
    qapp: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ViewerPanelConfigDialog features (no First 10 button) and StepWidget nuclear aliases."""
    csv_sheet = tmp_path / "panel_mapping.csv"
    pd.DataFrame(
        {
            "Channel": [1, 2, 3, 4],
            "Marker": ["CD8", "DAPI-01", "CD45RO", "CD45RO"],
        }
    ).to_csv(csv_sheet, index=False)
    assert parse_channel_mapping_dict(csv_sheet) == {
        0: "CD8",
        1: "DAPI-01",
        2: "CD45RO",
        3: "CD45RO",
    }

    dlg = ViewerPanelConfigDialog(
        4,
        initial_markers=["PanCK", "dsDNA", "CD3", "CD3"],
    )
    try:
        button_texts = [b.text().lower() for b in dlg.findChildren(QPushButton)]
        assert all("first 10" not in txt for txt in button_texts)
        assert dlg.btn_select_all.text() == "Select All"
        assert dlg.btn_clear_all.text() == "Clear All"

        assert dlg.table.rowCount() == 4
        for row in range(4):
            item = dlg.table.item(row, 0)
            assert item is not None
            assert bool(item.flags() & Qt.ItemIsUserCheckable)
            assert not bool(item.flags() & Qt.ItemIsEditable)
            assert item.checkState() == Qt.Checked
            le = dlg.table.cellWidget(row, 1)
            assert isinstance(le, QLineEdit)

        assert [dlg.table.cellWidget(r, 1).text() for r in range(4)] == [
            "PanCK",
            "dsDNA",
            "CD3",
            "CD3",
        ]

        warnings: List[Tuple[str, str]] = []
        monkeypatch.setattr(
            QMessageBox,
            "warning",
            lambda _parent, title, text: warnings.append((title, text)) or QMessageBox.Ok,
        )
        dlg.btn_clear_all.click()
        assert all(dlg.table.item(r, 0).checkState() == Qt.Unchecked for r in range(4))
        dlg.btn_confirm.click()
        assert len(warnings) == 1
        assert "No Channels" in warnings[0][0]
        assert dlg.result() != QDialog.Accepted

        dlg.btn_select_all.click()
        assert all(dlg.table.item(r, 0).checkState() == Qt.Checked for r in range(4))

        monkeypatch.setattr(
            QFileDialog,
            "getOpenFileName",
            lambda *_args, **_kwargs: (str(csv_sheet), "CSV (*.csv)"),
        )
        monkeypatch.setattr(
            QMessageBox,
            "information",
            lambda *_args, **_kwargs: QMessageBox.Ok,
        )
        dlg.btn_load_sheet.click()
        assert [dlg.table.cellWidget(r, 1).text() for r in range(4)] == [
            "CD8",
            "DAPI-01",
            "CD45RO",
            "CD45RO",
        ]

        dlg.table.item(0, 0).setCheckState(Qt.Unchecked)
        dlg.btn_confirm.click()
        assert dlg.result() == QDialog.Accepted
        assert dlg.selected_channel_indices == [1, 2, 3]
        assert dlg.marker_panel == ["DAPI-01", "CD45RO", "CD45RO_2"]
    finally:
        dlg.close()

    step = StepWidget(["Cellpose", "StarDist"], ["Ch_1", "Ch_2", "Ch_3", "Ch_4"])
    try:
        step.markers = ["CD8", "CD45RO", "DAPI-01", "PanCK"]
        step._update_dropdowns()
        assert step.combo_nuc.currentText() == "DAPI-01"

        step.combo_nuc.clear()
        step.markers = ["CD8", "dsDNA", "PanCK"]
        step._update_dropdowns()
        assert step.combo_nuc.currentText() == "dsDNA"

        step.combo_nuc.clear()
        step.markers = ["CD3", "CD8", "PanCK", "Histone H3"]
        step._update_dropdowns()
        assert step.combo_nuc.currentText() == "Histone H3"
    finally:
        step.close()


@pytest.mark.slow_regression
def test_external_mask_directory_and_downstream_pipeline(
    qapp: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Load Mask Directory wiring, external 2D mask layouts, features, gating, and analyzer."""
    img, mask_2d = _make_bimodal_tissue_and_mask((128, 128))
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    img_path = img_dir / "CoreA_image.tiff"
    tifffile.imwrite(
        str(img_path),
        img,
        ome=True,
        photometric="minisblack",
        metadata={"axes": "CYX", "Channel": {"Name": ["DAPI", "CD8", "PanCK"]}},
    )

    ext_plain = tmp_path / "ext_plain"
    ext_plain.mkdir()
    tifffile.imwrite(str(ext_plain / "CoreA.tiff"), mask_2d)

    ext_suffix = tmp_path / "ext_suffix"
    ext_suffix.mkdir()
    tifffile.imwrite(str(ext_suffix / "CoreA_mask.tiff"), mask_2d)

    ext_whole_cell = tmp_path / "masks"
    (ext_whole_cell / "CoreA").mkdir(parents=True)
    tifffile.imwrite(str(ext_whole_cell / "CoreA" / "whole_cell.tiff"), mask_2d)

    ext_single_fb = tmp_path / "ext_single_fallback"
    ext_single_fb.mkdir()
    tifffile.imwrite(str(ext_single_fb / "external_segmentation_run42.tiff"), mask_2d)

    for ext_root, expected_file in (
        (ext_plain, ext_plain / "CoreA.tiff"),
        (ext_suffix, ext_suffix / "CoreA_mask.tiff"),
        (ext_whole_cell, ext_whole_cell / "CoreA" / "whole_cell.tiff"),
        (ext_single_fb, ext_single_fb / "external_segmentation_run42.tiff"),
    ):
        disc = discover_saved_masks_in_directory(
            img_dir,
            mask_root=ext_root,
            sample_names=["CoreA"],
        )
        assert disc == {"CoreA": {"Saved Mask": expected_file}}
        loaded = load_saved_sample_masks(
            img_dir,
            "CoreA",
            mask_root=ext_root,
            discovered_entries=disc["CoreA"],
        )
        assert "Saved Mask" in loaded
        assert loaded["Saved Mask"]["cytoplasm"] is None
        np.testing.assert_array_equal(loaded["Saved Mask"]["nuclear"], mask_2d)

    ctrl = ViewerController(show=False)
    try:
        cw = ctrl.control_widget
        assert hasattr(cw, "btn_load_mask_dir")
        assert cw.btn_load_mask_dir.text() == "Load Mask Directory"

        ctrl.image_svc.on_load_directory(
            str(img_dir),
            markers_override=["DAPI", "CD8", "PanCK"],
        )
        _pump_until(
            qapp,
            lambda: ctrl.state.raw_image is not None and len(ctrl._active_workers) == 0,
        )

        emitted_dirs: List[str] = []
        cw.loadMaskDirectoryTriggered.connect(emitted_dirs.append)
        monkeypatch.setattr(
            QFileDialog,
            "getExistingDirectory",
            lambda *_args, **_kwargs: str(ext_whole_cell),
        )
        cw.btn_load_mask_dir.click()
        assert emitted_dirs == [str(ext_whole_cell)]
        assert ctrl.state.saved_masks_dir == ext_whole_cell
        assert "Saved Mask" in ctrl.state.segmentation_results
        assert ctrl.state.segmentation_results["Saved Mask"]["cytoplasm"] is None
        np.testing.assert_array_equal(ctrl.state.masks_map["CoreA"], mask_2d)
        assert ctrl.feature_panel.get_selected_mask_source() == "Saved Mask"

        for alt_dir in (ext_plain, ext_suffix, ext_single_fb):
            ctrl.state.segmentation_results.clear()
            ctrl.state.active_segmentation_method = None
            ctrl._on_load_saved_masks_requested(str(alt_dir))
            assert "Saved Mask" in ctrl.state.segmentation_results
            assert ctrl.state.segmentation_results["Saved Mask"]["cytoplasm"] is None
            np.testing.assert_array_equal(
                ctrl.state.segmentation_results["Saved Mask"]["nuclear"],
                mask_2d,
            )

        ctrl._run_feature_extraction(["area"], ["mean"])
        _pump_until(
            qapp,
            lambda: ctrl.state.features_df is not None and len(ctrl._active_workers) == 0,
        )
        df_ctrl = ctrl.state.features_df
        assert len(df_ctrl) == 10
        assert {"ObjectNumber", "Pos_X", "Pos_Y", "area", "DAPI_mean", "CD8_mean", "PanCK_mean"} <= set(
            df_ctrl.columns
        )

        df_direct = extract_cell_features(
            mask=ctrl.state.masks_map["CoreA"],
            raw_image=img,
            markers=["DAPI", "CD8", "PanCK"],
            selected_morphology=["area"],
            selected_intensity=["mean"],
        )
        df_direct["Image"] = "CoreA"
        assert len(df_direct) == 10
        np.testing.assert_allclose(
            df_ctrl["CD8_mean"].to_numpy(),
            df_direct["CD8_mean"].to_numpy(),
            rtol=1e-5,
        )

        cd8_vals = df_ctrl["CD8_mean"].to_numpy(dtype=np.float64)
        thresh_cd8 = compute_optimal_threshold(cd8_vals, method="otsu")
        qual_label, _qual_color, sep_score = assess_gating_quality(cd8_vals, thresh_cd8)
        assert qual_label == "Clean Bimodal Separation"
        assert sep_score >= 2.4

        df_pheno = df_ctrl.copy()
        df_pheno["cell_type"] = np.where(df_pheno["CD8_mean"] >= thresh_cd8, "CD8+ T", "Tumor")
        assert (df_pheno["cell_type"] == "CD8+ T").sum() == 5
        assert (df_pheno["cell_type"] == "Tumor").sum() == 5

        den_res = compute_cell_density(
            df_pheno,
            cell_type_col="cell_type",
            image_shapes={"CoreA": (128, 128)},
            scale_factor=0.5,
            unit="mm2",
        )
        assert not den_res.replicates_df.empty
        assert not den_res.summary_df.empty
        all_row = den_res.replicates_df[den_res.replicates_df["cell_type"] == "All Cells"]
        per_type_rows = den_res.replicates_df[den_res.replicates_df["cell_type"] != "All Cells"]
        assert int(all_row["Count"].iloc[0]) == 10
        assert int(per_type_rows["Count"].sum()) == 10
        assert (den_res.replicates_df["Density"] > 0).all()

        prop_res = compute_cell_proportions(df_pheno, cell_type_col="cell_type")
        assert not prop_res.replicates_df.empty
        assert not prop_res.diversity_df.empty
        np.testing.assert_allclose(prop_res.replicates_df["proportion"].sum(), 1.0, atol=1e-6)
        assert set(prop_res.cell_types) == {"CD8+ T", "Tumor"}
    finally:
        _close_controller(ctrl, qapp)


@pytest.mark.slow_regression
def test_segmentation_completion_auto_saves_iris_masks_only(
    qapp: Any,
    tmp_path: Path,
) -> None:
    """Verify _on_all_segmentations_complete persists only iris_masks/ without <sample>_mask.tiff."""
    img, nuc_mask = _make_bimodal_tissue_and_mask((128, 128))
    cyto_mask = nuc_mask.copy()

    img_dir = tmp_path / "cohort_seg"
    img_dir.mkdir()
    img_path = img_dir / "CoreS_image.tiff"
    tifffile.imwrite(
        str(img_path),
        img,
        ome=True,
        photometric="minisblack",
        metadata={"axes": "CYX", "Channel": {"Name": ["DAPI", "CD8", "PanCK"]}},
    )

    ctrl = ViewerController(show=False)
    try:
        ctrl.image_svc.on_load_directory(
            str(img_dir),
            markers_override=["DAPI", "CD8", "PanCK"],
        )
        _pump_until(
            qapp,
            lambda: ctrl.state.raw_image is not None and len(ctrl._active_workers) == 0,
        )

        pb = ctrl.segmentation_panel.pipeline_builder
        pb.chk_save_masks_to_disk.setChecked(True)
        ctrl._save_masks_to_disk = True

        ctrl._on_group_complete("StarDist", {"nuclear": nuc_mask, "cytoplasm": cyto_mask})
        ctrl._on_all_segmentations_complete()

        companion_mask = img_dir / "CoreS_mask.tiff"
        assert not companion_mask.exists()

        saved_pipe_mask = img_dir / "iris_masks" / "CoreS" / "StarDist_mask.tiff"
        assert saved_pipe_mask.is_file()
        loaded_pipe = load_existing_mask(saved_pipe_mask)
        assert loaded_pipe is not None
        assert loaded_pipe.shape == (2, 128, 128)
        np.testing.assert_array_equal(loaded_pipe[0], nuc_mask)
        np.testing.assert_array_equal(loaded_pipe[1], cyto_mask)

        manifest_path = img_dir / "iris_masks" / "CoreS" / "manifest.json"
        assert manifest_path.is_file()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert "StarDist" in manifest.get("pipelines", {})
        assert "companion_mask" not in manifest

        discovered = discover_saved_masks_in_directory(img_dir)
        assert list(discovered.keys()) == ["CoreS"]
        assert list(discovered["CoreS"].keys()) == ["StarDist"]
        assert "Saved Mask" not in discovered["CoreS"]

        pb.chk_save_masks_to_disk.setChecked(False)
        ctrl._save_masks_to_disk = False
        ctrl.state.saved_mask_index.clear()
        ctrl.state.saved_masks_dir = None
        manifest_path.unlink()
        saved_pipe_mask.unlink()
        (img_dir / "iris_masks" / "CoreS").rmdir()
        (img_dir / "iris_masks").rmdir()

        ctrl._on_all_segmentations_complete()
        assert not companion_mask.exists()
        assert not (img_dir / "iris_masks").exists()
    finally:
        _close_controller(ctrl, qapp)


@pytest.mark.slow_regression
@pytest.mark.skipif(not _EXAMPLES_DIR.is_dir(), reason="examples directory not present")
def test_live_examples_five_datasets_viewer_load_end_to_end(
    qapp: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Load all 5 /examples folders into ViewerController without touching disk."""
    assert qtpy.API_NAME in ("PyQt5", "PyQt6", "PySide6", "PySide2")

    expected_datasets: Tuple[Tuple[str, int], ...] = (
        ("LATTICe-A Hallmarks", 5),
        ("LATTICe-A IO", 5),
        ("Metabolic NSCLC PCF", 3),
        ("MAPS-cHL CODEX", 1),
        ("MAPS-cHL MIBI", 1),
    )

    before_stats: Dict[Path, Tuple[int, int]] = {
        p.resolve(): (int(p.stat().st_mtime_ns), int(p.stat().st_size))
        for p in sorted(_EXAMPLES_DIR.rglob("*"))
        if p.is_file()
    }
    assert len(before_stats) > 0

    modal_errors: List[str] = []
    async_errors: List[str] = []

    monkeypatch.setattr(
        QMessageBox,
        "critical",
        lambda _parent, title, text, *_args: modal_errors.append(f"CRITICAL [{title}]: {text}")
        or QMessageBox.Ok,
    )
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda _parent, title, text, *_args: modal_errors.append(f"WARNING [{title}]: {text}")
        or QMessageBox.Ok,
    )

    ctrl = ViewerController(show=False)
    orig_img_err = ctrl.image_svc._on_image_load_error

    def _trap_img_err(exc: Exception, sample_name: str) -> None:
        async_errors.append(f"{sample_name}: {exc}")
        orig_img_err(exc, sample_name)

    monkeypatch.setattr(ctrl.image_svc, "_on_image_load_error", _trap_img_err)

    observed_counts: List[int] = []
    try:
        for ds_name, expected_n in expected_datasets:
            ds_dir = _EXAMPLES_DIR / ds_name
            assert ds_dir.is_dir(), f"Missing examples dataset directory: {ds_dir}"

            sources = discover_sample_sources(ds_dir)
            assert len(sources) == expected_n
            assert all(
                src.is_standardized or Path(src.standardized_image_path).is_file()
                for src in sources.values()
            )
            first_src = sources[sorted(sources.keys())[0]]
            meta = probe_panel_metadata(first_src, directory=ds_dir)
            n_ch = int(meta.get("num_channels") or 0)
            raw_names = list(meta.get("channel_names") or [])
            if len(raw_names) < n_ch:
                raw_names.extend(f"Ch_{idx + 1}" for idx in range(len(raw_names), n_ch))
            markers = deduplicate_marker_names(
                raw_names[:10] if len(raw_names) > 10 else raw_names
            )
            sel_idx = list(range(len(markers))) if len(markers) < n_ch else None

            modal_errors.clear()
            async_errors.clear()
            ctrl.state.markers = []
            ctrl.state._directory_loaded_once = False
            ctrl.state.raw_image = None
            ctrl.state.masks_map.clear()
            ctrl.state.segmentation_results.clear()
            ctrl.state.saved_mask_index.clear()
            ctrl.state.saved_masks_dir = None

            ctrl.image_svc.on_load_directory(
                str(ds_dir),
                selected_indices=sel_idx,
                markers_override=markers,
            )
            _pump_until(
                qapp,
                lambda: ctrl.state.raw_image is not None and len(ctrl._active_workers) == 0,
                timeout_s=120.0,
            )

            assert modal_errors == [], f"{ds_name} modal errors: {modal_errors}"
            assert async_errors == [], f"{ds_name} async errors: {async_errors}"
            assert len(ctrl.state.file_map) == expected_n
            observed_counts.append(len(ctrl.state.file_map))

            assert ctrl.state.raw_image is not None
            assert ctrl.state.raw_image.ndim == 3
            assert ctrl.state.raw_image.shape[0] == len(markers)
            assert ctrl.state.raw_image.shape[1] > 0 and ctrl.state.raw_image.shape[2] > 0

            assert len(ctrl.state.masks_map) > 0
            active_sample = (
                ctrl.state.current_sample_name or sorted(ctrl.state.masks_map.keys())[0]
            )
            active_mask = ctrl.state.masks_map.get(active_sample)
            assert active_mask is not None
            assert int((np.unique(active_mask) > 0).sum()) > 0
            gc.collect()

        assert tuple(observed_counts) == (5, 5, 3, 1, 1)
    finally:
        _close_controller(ctrl, qapp)

    after_stats: Dict[Path, Tuple[int, int]] = {
        p.resolve(): (int(p.stat().st_mtime_ns), int(p.stat().st_size))
        for p in sorted(_EXAMPLES_DIR.rglob("*"))
        if p.is_file()
    }
    assert after_stats == before_stats


def test_channel_discovery_axes_multiseries_ome_names_and_tile_cache(tmp_path: Path) -> None:
    """Cover subset shadowing, QYX axes, multi-series stacking, empty OME names, strips, and LRU budget."""
    from iris_viewer.app.services.image_service import (
        _compute_contrast_limits,
        _labels_layer_args,
        _resolve_standardization_target_path,
    )
    from iris_viewer.io.loaders import (
        _BoundedTileLRUStore,
        _resolve_axes_plan,
        is_default_visible_marker,
        load_multichannel_tiff_pyramid,
        write_standardized_image_tiff,
    )

    h, w = 48, 40
    # Bug 1: a 3-ch <sample>_image.tiff must not shadow the 6-ch raw file or a 4-ch 1-channel folder.
    root = tmp_path / "panel"
    root.mkdir()
    raw6 = np.stack([np.full((h, w), 10 * (i + 1), dtype=np.uint16) for i in range(6)])
    tifffile.imwrite(str(root / "S1.tiff"), raw6, photometric="minisblack", metadata={"axes": "CYX"})
    write_standardized_image_tiff(raw6[:3], root / "S1_image.tiff", channel_names=["a", "b", "c"])
    _write_1ch_folder(root / "S2", {f"M{i}": np.full((h, w), i, dtype=np.uint16) for i in range(4)})
    write_standardized_image_tiff(raw6[:2], root / "S2_image.tiff", channel_names=["a", "b"])
    sources = discover_sample_sources(root)
    assert sources["S1"].is_standardized is False
    assert sources["S1"].primary_path == root / "S1.tiff"
    assert probe_channel_count(sources["S1"]) == 6
    assert sources["S2"].is_standardized is False
    assert len(sources["S2"].channel_paths or ()) == 4

    # Subsets of raw sources go to <stem>_subset_image.tiff, never <sample>_image.tiff.
    target = _resolve_standardization_target_path("S1", sources["S1"], is_subset=True)
    assert target.name == "S1_subset_image.tiff"
    out = standardize_directory_samples({"S1": sources["S1"]}, [0, 2], [f"m{i}" for i in range(6)])
    assert out["S1"].name == "S1_subset_image.tiff"
    assert probe_ome_channel_names(out["S1"]) == ["m0", "m2"]
    assert probe_channel_count(root / "S1_image.tiff") == 3

    # Bug 4a: generic 'QYX' on (H, W, C) / (H, W, 2) arrays falls through to the shape heuristic.
    assert _resolve_axes_plan((256, 200, 5), "QYX") == (2, 0, 1, 5, (256, 200))
    assert _resolve_axes_plan((256, 200, 2), "QYX")[0] == 2
    assert _resolve_axes_plan((5, 256, 200), "QYX") == (0, 1, 2, 5, (256, 200))
    chw, n_ch = normalize_array_to_chw(np.zeros((64, 64, 2), dtype=np.uint16), axes="QYX")
    assert chw.shape == (2, 64, 64) and n_ch == 2

    # Bug 4b: K same-shape 2-D series (1 channel per series) stack as (K, H, W).
    ms_path = tmp_path / "multi_series.tiff"
    with tifffile.TiffWriter(str(ms_path)) as tw:
        for val in (7, 8, 9):
            tw.write(np.full((h, w), val, dtype=np.uint16), photometric="minisblack")
    assert probe_channel_count(ms_path) == 3
    ms_arr, ms_n = load_multichannel_tiff(ms_path)
    assert ms_n == 3 and ms_arr.shape == (3, h, w)
    assert [int(v) for v in np.asarray(ms_arr[:, 0, 0])] == [7, 8, 9]

    # Bug 4c: empty OME <Channel Name=""> keeps later names in place.
    ome_path = tmp_path / "empty_name.ome.tiff"
    tifffile.imwrite(
        str(ome_path),
        raw6[:3],
        photometric="minisblack",
        metadata={"axes": "CYX", "Channel": {"Name": ["DAPI", "", "CD3"]}},
    )
    assert probe_ome_channel_names(ome_path) == ["DAPI", "Ch_2", "CD3"]

    # Full-width strip TIFFs are merged vertically, never split into 512-px tiles.
    strip_path = tmp_path / "strips.tiff"
    strip_img = np.random.default_rng(0).integers(0, 255, size=(2, 2048, 1024), dtype=np.uint8)
    tifffile.imwrite(
        str(strip_path), strip_img, photometric="minisblack", rowsperstrip=16, metadata={"axes": "CYX"}
    )
    strip_pyr, _names = load_multichannel_tiff_pyramid(strip_path, compute_contrast=False)
    assert strip_pyr[0].chunksize == (1, 512, 1024)
    assert strip_pyr[0].numblocks == (2, 4, 1)
    np.testing.assert_array_equal(np.asarray(strip_pyr[0][1, 600:610, :]), strip_img[1, 600:610, :])
    strip_pyr.close_stores()

    # Virtual pyramid levels are opt-out for native-scale single-image display.
    wide_path = tmp_path / "wide.tiff"
    tifffile.imwrite(str(wide_path), np.ones((1, 64, 4200), dtype=np.uint8), photometric="minisblack")
    wide_virtual, _ = load_multichannel_tiff_pyramid(wide_path, compute_contrast=False)
    wide_native, _ = load_multichannel_tiff_pyramid(
        wide_path, compute_contrast=False, allow_virtual_pyramid=False
    )
    assert len(wide_virtual) > 1 and len(wide_native) == 1
    wide_virtual.close_stores()
    wide_native.close_stores()

    # Byte-budget LRU keeps hot tiles resident without exceeding the configured budget.
    backing = {f"0.{i}": bytes(1024 * 1024) for i in range(10)}
    lru = _BoundedTileLRUStore(backing, max_bytes=3 * 1024 * 1024)
    for key in backing:
        _ = lru[key]
    assert len(lru._chunk_cache) == 3 and lru._cached_bytes <= 3 * 1024 * 1024
    _ = lru["0.9"]
    assert lru.hits == 1

    # Bug 3: padded sparse channels keep foreground-aware limits instead of collapsing to [0, 1].
    sparse = np.zeros((2048, 2048), dtype=np.uint16)
    sparse[900:1000, 900:1000] = np.linspace(500, 1000, 100 * 100).reshape(100, 100).astype(np.uint16)
    lo, hi = _compute_contrast_limits([da.from_array(sparse, chunks=(512, 512))])
    assert lo >= 400.0 and hi > 900.0

    # Single-sample masks <= 16384 px stay native 2-D Labels (no "resolution:" control).
    mask_4k = np.zeros((4096, 4096), dtype=np.uint16)
    native_data, native_kwargs = _labels_layer_args(mask_4k, {}, multiscale_threshold=16384)
    assert native_data is mask_4k and "multiscale" not in native_kwargs
    _pyr_data, pyr_kwargs = _labels_layer_args(mask_4k, {})
    assert pyr_kwargs.get("multiscale") is True

    assert all(is_default_visible_marker(m) for m in ("Pan-CK", "alpha-SMA", "Hoechst 33342", "Red"))
    assert not is_default_visible_marker("CD3")


def test_single_image_native_scale_companion_panel_visibility_and_two_channel_mask(
    qapp: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Single image opens native-scale with ChannelList names, a visible channel, and a 2-ch mask."""
    h, w = 4200, 64
    img_dir = tmp_path / "single_img"
    img_dir.mkdir()
    img = np.zeros((2, h, w), dtype=np.uint8)
    img[0, 100:200, 10:50] = 200
    img[1, 300:400, 10:50] = 150
    img_path = img_dir / "S.tiff"
    tifffile.imwrite(str(img_path), img, photometric="minisblack", metadata={"axes": "CYX"})
    pd.DataFrame({"Channel": [1, 2], "Marker": ["CD3", "CD8"]}).to_csv(
        img_dir / "ChannelList.csv", index=False
    )
    nuc = np.zeros((h, w), dtype=np.uint32)
    cyto = np.zeros((h, w), dtype=np.uint32)
    for cid, y0 in enumerate((100, 300), start=1):
        cyto[y0 : y0 + 40, 10:50] = cid
        nuc[y0 + 10 : y0 + 30, 20:40] = cid
    tifffile.imwrite(str(img_dir / "S_mask.tiff"), np.stack([nuc, cyto]), photometric="minisblack")

    dialog_calls: List[int] = []

    def _auto_accept(dlg_self: ViewerPanelConfigDialog) -> Any:
        dialog_calls.append(1)
        dlg_self._validate_and_accept()
        return QDialog.Accepted

    monkeypatch.setattr(ViewerPanelConfigDialog, "exec", _auto_accept)

    ctrl = ViewerController(show=False)
    try:
        ctrl.image_svc.on_load_file(str(img_path))
        _pump_until(
            qapp,
            lambda: ctrl.state.raw_image is not None and len(ctrl._active_workers) == 0,
        )
        assert dialog_calls == []
        assert ctrl.state.markers == ["CD3", "CD8"]
        cd3, cd8 = ctrl.viewer.layers["CD3"], ctrl.viewer.layers["CD8"]
        assert cd3.multiscale is False and cd8.multiscale is False
        assert cd3.visible is True and cd8.visible is False
        assert ctrl.state.persistent_settings["CD3"]["visible"] is True

        loaded = ctrl.state.segmentation_results["Loaded"]
        assert loaded["cytoplasm"] is not None
        assert ctrl.state.cytoplasm_mask is not None
        assert int(ctrl.state.cytoplasm_mask.max()) == 2
        assert ctrl.state.active_segmentation_method
        assert ctrl.viewer.layers["Nuclear Segmentation"].multiscale is False

        # Table-first markers never skip image channel probing, and short marker lists are padded.
        cohort = tmp_path / "cohort"
        cohort.mkdir()
        tifffile.imwrite(
            str(cohort / "C1.tiff"),
            np.ones((3, 32, 32), dtype=np.uint16),
            photometric="minisblack",
            metadata={"axes": "CYX"},
        )
        ctrl.state.markers = ["TableOnly"]
        ctrl.state._markers_from_annotation_only = True
        ctrl.state._directory_loaded_once = False
        ctrl.image_svc.on_load_directory(str(cohort))
        _pump_until(
            qapp,
            lambda: ctrl.state.current_sample_name == "C1"
            and ctrl.state.raw_image is not None
            and len(ctrl._active_workers) == 0,
        )
        assert dialog_calls == [1]
        assert ctrl.state._markers_from_annotation_only is False
        assert len(ctrl.state.markers) == 3

        ctrl.image_svc.on_load_directory(str(cohort), markers_override=["OnlyOne"])
        _pump_until(
            qapp,
            lambda: len(ctrl.state.markers) == 3 and len(ctrl._active_workers) == 0,
        )
        assert ctrl.state.markers == ["OnlyOne", "Ch_2", "Ch_3"]
        assert all(m in ctrl.viewer.layers for m in ("OnlyOne", "Ch_2", "Ch_3"))

        # Saved Mask dedup requires BOTH nuclear and cytoplasm equivalence.
        nuc_32 = np.zeros((32, 32), dtype=np.uint32)
        nuc_32[4:12, 4:12] = 1
        cyto_32 = np.zeros((32, 32), dtype=np.uint32)
        cyto_32[2:14, 2:14] = 1
        ctrl.state.segmentation_results = {"Loaded": {"nuclear": nuc_32, "cytoplasm": None}}
        ctrl.state.saved_mask_index["C1"] = {"Saved Mask": cohort / "other_saved_mask.tiff"}
        monkeypatch.setattr(
            "iris_viewer.app.services.image_service._load_sample_masks_safe",
            lambda *_a, **_k: {"Saved Mask": {"nuclear": nuc_32.copy(), "cytoplasm": cyto_32.copy()}},
        )
        ctrl.image_svc._load_saved_pipelines_for_sample("C1", cohort / "C1.tiff", cohort / "C1_mask.tiff", 1.0)
        assert "Saved Mask" in ctrl.state.segmentation_results
        assert ctrl.state.segmentation_results["Saved Mask"]["cytoplasm"] is not None

        del ctrl.state.segmentation_results["Saved Mask"]
        ctrl.state.segmentation_results["Loaded"] = {"nuclear": nuc_32, "cytoplasm": cyto_32}
        ctrl.image_svc._load_saved_pipelines_for_sample("C1", cohort / "C1.tiff", cohort / "C1_mask.tiff", 1.0)
        assert "Saved Mask" not in ctrl.state.segmentation_results
    finally:
        _close_controller(ctrl, qapp)
