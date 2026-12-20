"""Cold-controller regression tests for Pillar 1 portable session round-trip fidelity."""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pytest
import tifffile
from qtpy.QtTest import QTest

from iris_analyzer.density import ROISpec
from iris_common.anndata_io import dataframe_to_anndata
from iris_phenotyper.gating import GateDefinition
from iris_viewer.app.controller import ViewerController
from iris_viewer.engine.artifact_qc import ArtifactAnnotation, train_artifact_classifier
from iris_viewer.engine.curation import FINAL_CURATED_MASK_NAME
from iris_viewer.engine.disagreement import compute_model_disagreement
from iris_viewer.io.mask_store import save_pipeline_mask_for_sample
from iris_viewer.io.session_bundle import get_session_bundle_dir
from iris_viewer.widgets.phenotyping.hierarchy import GatingHierarchyNode


def _pump_until(qapp: Any, predicate: Any, timeout_s: float = 20.0) -> None:
    """Process Qt events until *predicate()* returns True or timeout expires."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        qapp.processEvents()
        if predicate():
            return
        QTest.qWait(8)
    qapp.processEvents()
    assert predicate(), "Timed out waiting for asynchronous Qt condition."


def _close_controller(qapp: Any, ctrl: Optional[ViewerController]) -> None:
    """Drain background tasks and close Napari viewer cleanly."""
    if ctrl is None:
        return
    try:
        qapp.processEvents()
        _pump_until(
            qapp,
            lambda: len(getattr(ctrl, "_active_workers", [])) == 0,
            timeout_s=10.0,
        )
    except Exception:
        pass
    try:
        ctrl.viewer.close()
    finally:
        qapp.processEvents()


def _write_ome_tiffs(
    img_dir: Path,
    sample_names: Sequence[str],
    *,
    markers: Sequence[str] = ("DAPI", "CD3", "CD8", "PanCK"),
    shape: Tuple[int, int] = (64, 64),
    pixel_size_um: Optional[float] = 0.5,
) -> Path:
    """Write synthetic multi-channel OME-TIFFs with optional physical pixel calibration."""
    img_dir.mkdir(parents=True, exist_ok=True)
    h, w = int(shape[0]), int(shape[1])
    yy, xx = np.mgrid[0:h, 0:w]
    for s_idx, sname in enumerate(sample_names):
        arr = np.zeros((len(markers), h, w), dtype=np.uint16)
        for ch_idx in range(len(markers)):
            base = 40 + 15 * (s_idx + 1) + ((xx * 7 + yy * 5 + ch_idx * 17) % 90)
            plane = base.astype(np.uint16)
            plane[8:28, 8:28] += np.uint16(600 if ch_idx in (0, 3) else 40)
            plane[34:56, 34:56] += np.uint16(650 if ch_idx in (0, 1, 2) else 30)
            arr[ch_idx] = plane

        meta: dict[str, Any] = {
            "axes": "CYX",
            "Channel": {"Name": list(markers)},
        }
        if pixel_size_um is not None:
            meta["PhysicalSizeX"] = float(pixel_size_um)
            meta["PhysicalSizeXUnit"] = "\u00b5m"
            meta["PhysicalSizeY"] = float(pixel_size_um)
            meta["PhysicalSizeYUnit"] = "\u00b5m"
        tifffile.imwrite(
            img_dir / f"{sname}.ome.tif",
            arr,
            photometric="minisblack",
            metadata=meta,
        )
    return img_dir


def _make_pair_masks(shape: Tuple[int, int] = (64, 64)) -> Tuple[dict, dict]:
    """Create two competing nuclear + cytoplasm mask pairs with clear hotspot disagreements."""
    nuc_a = np.zeros(shape, dtype=np.uint32)
    nuc_a[10:20, 10:20] = 1
    nuc_a[10:20, 36:46] = 2
    nuc_a[36:52, 12:28] = 3
    cyto_a = np.zeros(shape, dtype=np.uint32)
    cyto_a[8:22, 8:22] = 1
    cyto_a[8:22, 34:48] = 2
    cyto_a[34:54, 10:30] = 3

    nuc_b = np.zeros(shape, dtype=np.uint32)
    nuc_b[10:20, 10:20] = 1
    nuc_b[10:20, 36:41] = 2
    nuc_b[10:20, 42:47] = 3
    nuc_b[36:44, 12:28] = 4
    cyto_b = np.zeros(shape, dtype=np.uint32)
    cyto_b[8:22, 8:22] = 1
    cyto_b[8:22, 35:41] = 2
    cyto_b[8:22, 42:48] = 3
    cyto_b[35:45, 11:29] = 4

    return (
        {"nuclear": nuc_a, "cytoplasm": cyto_a},
        {"nuclear": nuc_b, "cytoplasm": cyto_b},
    )


def test_portable_bundle_masks_curation_classifier_boundary_and_ui_state(
    qapp: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify cold-controller portability after relocating project and wiping workspace cache."""
    cache_a = tmp_path / "cache_machine_a"
    monkeypatch.setenv("IRIS_DATA_DIR", str(cache_a))

    proj_a = tmp_path / "machine_a" / "project"
    img_dir_a = _write_ome_tiffs(
        proj_a / "images",
        ["Core01"],
        markers=("DAPI", "CD3", "CD8", "PanCK"),
        shape=(64, 64),
        pixel_size_um=0.5,
    )

    ctrl1: Optional[ViewerController] = None
    ctrl2: Optional[ViewerController] = None
    try:
        ctrl1 = ViewerController(show=False)
        pb1 = ctrl1.segmentation_panel.pipeline_builder
        pb1.chk_save_masks_to_disk.setChecked(False)

        ctrl1.image_svc.on_load_directory(
            str(img_dir_a),
            selected_indices=[0, 1, 2, 3],
            markers_override=["DAPI", "CD3", "CD8", "PanCK"],
        )
        _pump_until(qapp, lambda: ctrl1.state.raw_image is not None and len(ctrl1._active_workers) == 0)

        # 1. In-memory segmentation masks (chk_save_masks_to_disk=False) + Step 3 Final Curated Mask
        res_a, res_b = _make_pair_masks((64, 64))
        ctrl1.state.segmentation_results["MethodA"] = res_a
        ctrl1.state.segmentation_results["MethodB"] = res_b
        ctrl1.state.active_segmentation_method = "MethodA"
        ctrl1.state.current_mask = res_a["nuclear"]
        ctrl1.state.cytoplasm_mask = res_a["cytoplasm"]

        report = compute_model_disagreement(
            {"MethodA": res_a, "MethodB": res_b},
            compare_mode="Nuclear Masks",
            reference_method="MethodA",
            iou_threshold=0.75,
        )
        assert len(report.items) >= 2
        ctrl1.state.disagreement_report = report
        ctrl1._ctx.flagged_cells = list(report.items)
        ctrl1._ctx.current_issue_idx = 0

        ctrl1.review_svc.curate_hotspot_and_advance(
            "MethodB", item=report.items[0], auto_advance=False
        )
        manual_poly = np.array([[37.0, 14.0], [37.0, 25.0], [48.0, 25.0], [48.0, 14.0]])
        curated_state = ctrl1.review_svc.curate_hotspot_with_manual_polygons(
            [manual_poly],
            item=report.items[1],
            dilation_radius=2,
            auto_advance=False,
        )
        assert curated_state is not None
        expected_curated_nuc = curated_state.nuclear.copy()
        expected_curated_cyto = (
            curated_state.cytoplasm.copy() if curated_state.cytoplasm is not None else None
        )
        expected_decisions = dict(curated_state.region_decisions)
        assert len(expected_decisions) == 2

        # 2. Trained artifact_classifier + exclusion mask + unsaved canvas tissue boundary
        clf = train_artifact_classifier(
            {"Core01": ctrl1.state.raw_image},
            [
                ArtifactAnnotation(
                    sample_name="Core01",
                    class_name="Valid Tissue",
                    polygon_yx=np.array([[8.0, 8.0], [8.0, 26.0], [26.0, 26.0], [26.0, 8.0]]),
                ),
                ArtifactAnnotation(
                    sample_name="Core01",
                    class_name="Fold",
                    polygon_yx=np.array([[38.0, 38.0], [38.0, 58.0], [58.0, 58.0], [58.0, 38.0]]),
                ),
            ],
            downsample=1,
            region_classes=ctrl1.state.region_classes,
        )
        ctrl1.state.artifact_classifier = clf

        excl_mask = np.zeros((64, 64), dtype=bool)
        excl_mask[10:30, 10:30] = True  # 20 x 20 = 400 px^2 excluded inside 50 x 50 boundary
        ctrl1.state.exclusion_masks["Core01"] = excl_mask
        ctrl1.state.apply_artifact_exclusion = True

        bnd_poly = np.array([[5.0, 5.0], [5.0, 55.0], [55.0, 55.0], [55.0, 5.0]], dtype=float)
        ctrl1.viewer.add_shapes(
            [bnd_poly],
            shape_type="polygon",
            name="Boundary - Core01",
            scale=(0.5, 0.5),
            metadata={"layer_type": "tissue_boundary", "sample_name": "Core01"},
        )

        # 3. Step 4 multi-compartment checkboxes, scale bar, canvas legend, camera lock, active dock
        fp1 = ctrl1.feature_panel
        fp1.set_has_cytoplasm_mask(True)
        fp1.compartment_checkboxes["whole_cell"].setChecked(True)
        fp1.compartment_checkboxes["nuclear"].setChecked(True)
        fp1.compartment_checkboxes["cytoplasm"].setChecked(True)
        fp1.compartment_checkboxes["membrane"].setChecked(True)
        fp1.compartment_checkboxes["nc_ratio"].setChecked(True)
        fp1.spin_ring_width.setValue(7.0)
        if "solidity" in fp1.morph_checkboxes:
            fp1.morph_checkboxes["solidity"].setChecked(False)

        cw1 = ctrl1.control_widget
        cw1.chk_show_scalebar.setChecked(True)
        cw1.combo_sb_pos.setCurrentText("Top-Left")
        cw1.spin_sb_size.setValue(18)
        cw1.chk_canvas_legend.setChecked(True)
        cw1.canvas_legend._custom_pos = (42, 77)
        cw1.spin_legend_opacity.setValue(0.7)
        cw1.spin_legend_font.setValue(12)

        ctrl1.viewer.camera.center = (0.0, 18.5, 22.5)
        ctrl1.viewer.camera.zoom = 3.75
        cw1.chk_lock_camera.setChecked(True)
        ctrl1._toggle_view_lock(True)

        session_a = proj_a / "sessions" / "portable_work.json"
        ctrl1._save_session(session_a)
        bundle_a = get_session_bundle_dir(session_a)
        assert session_a.is_file()
        assert bundle_a.is_dir()
        assert (bundle_a / "curation_states.json").is_file()
        assert (bundle_a / "artifact_classifier.iris_qc.npz").is_file()
        assert (bundle_a / "boundaries" / "Core01_boundary.json").is_file()

        _close_controller(qapp, ctrl1)
        ctrl1 = None

        # Move project + session + companion bundle to a new location and wipe cache_machine_a
        proj_b = tmp_path / "machine_b" / "relocated_project"
        proj_b.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(proj_a), str(proj_b))
        if cache_a.exists():
            shutil.rmtree(cache_a)
        monkeypatch.setenv("IRIS_DATA_DIR", str(tmp_path / "cache_machine_b"))

        session_b = proj_b / "sessions" / "portable_work.json"
        ctrl2 = ViewerController(show=False)
        # Clear areas_map inside saved JSON to prove 1-sample load recomputes net viable area
        with open(session_b, "r", encoding="utf-8") as fh:
            s_payload = json.load(fh)
        assert s_payload["version"] == 3
        s_payload["areas_map"] = {}
        with open(session_b, "w", encoding="utf-8") as fh:
            json.dump(s_payload, fh, indent=2)

        ctrl2._load_session(session_b)
        _pump_until(qapp, lambda: len(ctrl2._active_workers) == 0)
        qapp.processEvents()

        # Verify in-memory segmentation masks & Final Curated Mask decisions survived cache wipe
        assert "MethodA" in ctrl2.state.segmentation_results
        assert "MethodB" in ctrl2.state.segmentation_results
        assert FINAL_CURATED_MASK_NAME in ctrl2.state.segmentation_results
        restored_final = ctrl2.state.segmentation_results[FINAL_CURATED_MASK_NAME]
        assert np.array_equal(restored_final["nuclear"], expected_curated_nuc)
        if expected_curated_cyto is not None:
            assert restored_final["cytoplasm"] is not None
            assert np.array_equal(restored_final["cytoplasm"], expected_curated_cyto)

        restored_cstate = ctrl2.review_svc._curated_states.get("Core01")
        assert restored_cstate is not None
        assert restored_cstate.region_decisions == expected_decisions
        assert len(restored_cstate.manual_region_masks) == 1
        assert FINAL_CURATED_MASK_NAME in ctrl2.disagreement_panel.lbl_final_mask_status.text()

        # Verify trained artifact_classifier + net exclusion-subtracted viable boundary area
        assert ctrl2.state.artifact_classifier is not None
        assert ctrl2.artifact_qc_panel.lbl_classifier_status.text() != "Model: Not trained"
        # Boundary 50x50 = 2500 px^2 minus 20x20 = 400 px^2 exclusion = 2100 px^2 * (0.5^2) = 525.0 um^2
        assert ctrl2.state.areas_map.get("Core01") == pytest.approx(525.0, rel=1e-2)

        # Verify Step 4 multi-compartment checkboxes, scale bar, canvas legend, camera lock
        fp2 = ctrl2.feature_panel
        assert fp2.compartment_checkboxes["nuclear"].isChecked() is True
        assert fp2.compartment_checkboxes["cytoplasm"].isChecked() is True
        assert fp2.compartment_checkboxes["membrane"].isChecked() is True
        assert fp2.compartment_checkboxes["nc_ratio"].isChecked() is True
        assert fp2.get_ring_width_px() == 7 or fp2.get_ring_width_um() == pytest.approx(7.0)
        if "solidity" in fp2.morph_checkboxes:
            assert fp2.morph_checkboxes["solidity"].isChecked() is False

        cw2 = ctrl2.control_widget
        assert cw2.chk_show_scalebar.isChecked() is True
        assert cw2.get_scale_bar_position() == "top_left"
        assert cw2.spin_sb_size.value() == 18
        assert cw2.chk_canvas_legend.isChecked() is True
        assert tuple(cw2.canvas_legend._custom_pos) == (42, 77)
        assert cw2.spin_legend_opacity.value() == pytest.approx(0.7)
        assert cw2.spin_legend_font.value() == 12

        assert ctrl2.viewer.camera.zoom == pytest.approx(3.75, rel=1e-3)
        assert ctrl2.viewer.camera.center[-2] == pytest.approx(18.5, abs=1e-2)
        assert ctrl2.viewer.camera.center[-1] == pytest.approx(22.5, abs=1e-2)
        assert cw2.chk_lock_camera.isChecked() is True
        assert ctrl2.viewer.camera.mouse_zoom is False
        assert ctrl2.segmentation_panel.pipeline_builder.chk_save_masks_to_disk.isChecked() is False
    finally:
        _close_controller(qapp, ctrl1)
        _close_controller(qapp, ctrl2)


def test_channel_subsetting_single_wsi_and_scale_reset_to_px_roundtrip(
    qapp: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify channel subsetting (<=4096 px & >4096 px single WSI) and Reset-to-px override."""
    cache_a = tmp_path / "cache_subset_a"
    monkeypatch.setenv("IRIS_DATA_DIR", str(cache_a))

    # Part A: 2-sample calibrated OME-TIFF directory with channel subset + Reset to px
    proj_dir = tmp_path / "cohort_a"
    img_dir = _write_ome_tiffs(
        proj_dir / "images",
        ["Sample1", "Sample2"],
        markers=("DAPI", "CD3", "AF488_Tech", "PanCK"),
        shape=(48, 48),
        pixel_size_um=0.5,
    )

    ctrl1: Optional[ViewerController] = None
    ctrl2: Optional[ViewerController] = None
    ctrl3: Optional[ViewerController] = None
    ctrl4: Optional[ViewerController] = None
    try:
        ctrl1 = ViewerController(show=False)
        ctrl1.image_svc.on_load_directory(
            str(img_dir),
            selected_indices=[0, 1, 3],
            markers_override=["DAPI", "CD3", "PanCK"],
        )
        _pump_until(qapp, lambda: len(ctrl1._active_workers) == 0 and ctrl1.state.raw_image is not None)
        ctrl1.multi_sample_svc.add_samples_to_canvas(["Sample1", "Sample2"])
        _pump_until(qapp, lambda: len(ctrl1._active_workers) == 0 and len(ctrl1.state.sample_layers_map) == 2)
        assert ctrl1.state.scale_calibrated is True
        assert ctrl1.state.scale_factor == pytest.approx(0.5)

        # User explicitly clicks Reset to px + configures custom mask dir, Selected Samples, and boundary
        ctrl1.control_widget.reset_scale_to_px()
        custom_masks_a = proj_dir / "my_custom_masks"
        custom_masks_a.mkdir(parents=True, exist_ok=True)
        pb1 = ctrl1.segmentation_panel.pipeline_builder
        pb1.set_mask_save_dir(custom_masks_a)
        pb1.sample_scope_bar.set_scope_mode("Selected Samples", emit=False)
        pb1.sample_scope_bar.set_checked_samples(["Sample2"], emit=False)
        ctrl1.viewer.add_shapes(
            [np.array([[4.0, 4.0], [4.0, 40.0], [40.0, 40.0], [40.0, 4.0]])],
            shape_type="polygon",
            name="Boundary - Sample2",
            metadata={"layer_type": "tissue_boundary", "sample_name": "Sample2"},
        )
        qapp.processEvents()
        assert ctrl1.state.scale_calibrated is False
        assert ctrl1.state.scale_factor == pytest.approx(1.0)
        assert ctrl1.state.scale_user_overridden is True

        sess_dir_a = proj_dir / "reset_px_subset.json"
        ctrl1._save_session(sess_dir_a)
        with open(sess_dir_a, "r", encoding="utf-8") as fh:
            assert json.load(fh)["saved_masks_dir"] is None
        _close_controller(qapp, ctrl1)
        ctrl1 = None

        relocated_dir = tmp_path / "cohort_b"
        shutil.move(str(proj_dir), str(relocated_dir))
        if cache_a.exists():
            shutil.rmtree(cache_a)
        monkeypatch.setenv("IRIS_DATA_DIR", str(tmp_path / "cache_subset_b"))

        other_dir = _write_ome_tiffs(
            tmp_path / "warm_other_folder",
            ["OtherA", "OtherB"],
            markers=("DAPI", "CD3"),
            shape=(24, 24),
        )
        ctrl2 = ViewerController(show=False)
        ctrl2.image_svc.on_load_directory(
            str(other_dir),
            selected_indices=[0, 1],
            markers_override=["DAPI", "CD3"],
        )
        _pump_until(qapp, lambda: len(ctrl2._active_workers) == 0 and ctrl2.state.raw_image is not None)

        ctrl2._load_session(relocated_dir / "reset_px_subset.json")
        _pump_until(qapp, lambda: len(ctrl2._active_workers) == 0)
        qapp.processEvents()

        assert ctrl2.state.markers == ["DAPI", "CD3", "PanCK"]
        assert "AF488_Tech" not in [lyr.name for lyr in ctrl2.viewer.layers]
        assert ctrl2.state.scale_calibrated is False
        assert ctrl2.state.scale_user_overridden is True
        assert ctrl2.state.scale_factor == pytest.approx(1.0)
        pb2 = ctrl2.segmentation_panel.pipeline_builder
        assert pb2.get_mask_save_dir() == (relocated_dir / "my_custom_masks")
        assert pb2.sample_scope_bar.get_scope_mode() == "Selected Samples"
        assert pb2.sample_scope_bar.get_checked_samples() == ["Sample2"]

        # Switch canvas to Sample1 only so Sample2 is off-canvas, then Save Session As
        ctrl2.image_svc.on_sample_selected("Sample1")
        _pump_until(qapp, lambda: len(ctrl2._active_workers) == 0)
        save_as_json = relocated_dir / "saved_as_subset.json"
        ctrl2._save_session(save_as_json)
        assert (
            get_session_bundle_dir(save_as_json) / "boundaries" / "Sample2_boundary.json"
        ).is_file()
        _close_controller(qapp, ctrl2)
        ctrl2 = None

        # Part B: >4096 px single-file WSI with virtual channel subset + sibling file ignored
        wsi_dir = tmp_path / "wsi_folder"
        _write_ome_tiffs(
            wsi_dir,
            ["BigSlide"],
            markers=("DAPI", "TechAuto", "PanCK"),
            shape=(48, 4128),
            pixel_size_um=0.25,
        )
        _write_ome_tiffs(
            wsi_dir,
            ["UnreadSibling"],
            markers=("DAPI", "TechAuto", "PanCK"),
            shape=(48, 64),
            pixel_size_um=0.25,
        )

        ctrl3 = ViewerController(show=False)
        big_path = wsi_dir / "BigSlide.ome.tif"
        ctrl3.image_svc.on_load_file(
            str(big_path),
            selected_indices=[0, 2],
            markers_override=["DAPI", "PanCK"],
        )
        _pump_until(qapp, lambda: len(ctrl3._active_workers) == 0 and ctrl3.state.raw_image is not None)
        qapp.processEvents()
        assert ctrl3.state.single_image_mode is True
        assert int(ctrl3.state.raw_image.shape[0]) == 2

        wsi_sess = wsi_dir / "single_wsi_session.json"
        ctrl3._save_session(wsi_sess)
        _close_controller(qapp, ctrl3)
        ctrl3 = None

        ctrl4 = ViewerController(show=False)
        ctrl4._load_session(wsi_sess)
        _pump_until(qapp, lambda: len(ctrl4._active_workers) == 0)
        qapp.processEvents()

        assert ctrl4.state.single_image_mode is True
        assert list(ctrl4.state.file_map.keys()) == ["BigSlide"]
        assert "UnreadSibling" not in ctrl4.state.file_map
        assert ctrl4.state.markers == ["DAPI", "PanCK"]
        assert int(ctrl4.state.raw_image.shape[0]) == 2
    finally:
        for c in (ctrl1, ctrl2, ctrl3, ctrl4):
            _close_controller(qapp, c)


def test_virtual_mosaic_18_cores_overlays_visibility_clims_and_extraction(
    qapp: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify >16-core Virtual Mosaic Tissue QC overlays, phenotype_visible, clims, and extraction."""
    monkeypatch.setenv("IRIS_DATA_DIR", str(tmp_path / "mosaic_cache_a"))

    sample_names = [f"Core_{idx:02d}" for idx in range(1, 19)]
    proj_a = tmp_path / "tma_a"
    img_dir = _write_ome_tiffs(
        proj_a / "cores",
        sample_names,
        markers=("DAPI", "CD3", "PanCK"),
        shape=(32, 32),
        pixel_size_um=None,
    )
    masks_dir = proj_a / "cores" / "iris_masks"
    rows = []
    for s_idx, sname in enumerate(sample_names):
        nuc = np.zeros((32, 32), dtype=np.uint32)
        nuc[4:12, 4:12] = 1
        nuc[18:26, 18:26] = 2
        save_pipeline_mask_for_sample(masks_dir, sname, "Cellpose", nuc, None)
        cts = ["T_Cell", "Macrophage"] if (s_idx % 2 == 0) else ["Tumor", "Macrophage"]
        rows.append(
            {
                "Image": sname,
                "ObjectNumber": 1,
                "Pos_X": 8.0,
                "Pos_Y": 8.0,
                "DAPI": 500.0,
                "CD3": 300.0,
                "PanCK": 100.0,
                "CellType": cts[0],
            }
        )
        rows.append(
            {
                "Image": sname,
                "ObjectNumber": 2,
                "Pos_X": 22.0,
                "Pos_Y": 22.0,
                "DAPI": 480.0,
                "CD3": 90.0,
                "PanCK": 420.0,
                "CellType": cts[1],
            }
        )

    cohort_df = pd.DataFrame(rows)

    ctrl1: Optional[ViewerController] = None
    ctrl2: Optional[ViewerController] = None
    try:
        ctrl1 = ViewerController(show=False)
        ctrl1.image_svc.on_load_directory(
            str(img_dir),
            selected_indices=[0, 1, 2],
            markers_override=["DAPI", "CD3", "PanCK"],
        )
        _pump_until(qapp, lambda: len(ctrl1._active_workers) == 0 and ctrl1.state.raw_image is not None)
        ctrl1.multi_sample_svc.add_samples_to_canvas(sample_names)
        _pump_until(
            qapp,
            lambda: len(ctrl1._active_workers) == 0 and len(ctrl1.state.mosaic_core_slots) == 18,
        )
        ctrl1.state.multi_sample_images.clear()

        ctrl1.state.master_df = cohort_df.copy()
        ctrl1.state.current_mapped_df = cohort_df.copy()
        ctrl1.state.selected_phenotype_col = "CellType"
        ctrl1.state.sync_master_anndata()
        ctrl1.multi_sample_svc.update_phenotypes_on_canvas()
        qapp.processEvents()

        # Hide Macrophage phenotype via legend row & adjust DAPI contrast limits
        macro_rows = [
            r for r in ctrl1.legend_widget.ref_ct_rows if getattr(r, "name", "") == "Macrophage"
        ]
        assert macro_rows
        macro_rows[0].checkbox.setChecked(False)
        qapp.processEvents()
        assert ctrl1.state.phenotype_visible.get("Macrophage") is False

        dapi_lyr = ctrl1.viewer.layers["DAPI"]
        dapi_lyr.contrast_limits = (15.0, 420.0)
        qapp.processEvents()

        # Add an Artifact QC exclusion mask on Core_03 in Virtual Mosaic mode
        excl_c3 = np.zeros((32, 32), dtype=bool)
        excl_c3[2:14, 2:14] = True
        ctrl1.state.exclusion_masks["Core_03"] = excl_c3
        ctrl1._sync_artifact_qc_canvas_multi()

        sess_a = proj_a / "mosaic_18.json"
        ctrl1._save_session(sess_a)
        _close_controller(qapp, ctrl1)
        ctrl1 = None

        proj_b = tmp_path / "tma_b"
        shutil.move(str(proj_a), str(proj_b))
        monkeypatch.setenv("IRIS_DATA_DIR", str(tmp_path / "mosaic_cache_b"))

        ctrl2 = ViewerController(show=False)
        ctrl2._load_session(proj_b / "mosaic_18.json")
        _pump_until(
            qapp,
            lambda: len(ctrl2._active_workers) == 0 and len(ctrl2.state.mosaic_core_slots) == 18,
        )
        qapp.processEvents()

        # 1. DAPI contrast limits preserved and _iris_pending_clims popped
        dapi_lyr2 = ctrl2.viewer.layers["DAPI"]
        assert tuple(float(v) for v in dapi_lyr2.contrast_limits) == pytest.approx((15.0, 420.0))
        assert "_iris_pending_clims" not in (dapi_lyr2.metadata or {})

        # 2. Hidden phenotype ("Macrophage") remains hidden on Virtual Mosaic canvas
        assert ctrl2.state.phenotype_visible.get("Macrophage") is False
        pheno_layers = [
            lyr
            for lyr in ctrl2.viewer.layers
            if lyr.name in ("Phenotypes", "Centroids")
        ]
        assert pheno_layers
        for plyr in pheno_layers:
            pmeta = plyr.metadata or {}
            assert pmeta.get("phenotype_visible", {}).get("Macrophage") is False

        # 3. Tissue QC exclusion overlay restored on Virtual Mosaic canvas even when multi_sample_images is empty
        ctrl2.state.multi_sample_images.clear()
        ctrl2._sync_artifact_qc_canvas_multi()
        assert any("Exclusion" in lyr.name for lyr in ctrl2.viewer.layers)

        # 4. Active Canvas feature extraction extracts across all 18 Virtual Mosaic cores
        ctrl2.feature_panel._emit_extract_signal()
        _pump_until(
            qapp,
            lambda: len(ctrl2._active_workers) == 0 and ctrl2.state.features_df is not None,
        )
        assert ctrl2.state.features_df is not None
        assert ctrl2.state.features_df["Image"].nunique() == 18
    finally:
        _close_controller(qapp, ctrl1)
        _close_controller(qapp, ctrl2)


def test_dual_tables_anndata_h5ad_gating_clustering_hitl_and_spatial_analyzer_roundtrip(
    qapp: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify dual master+features tables, h5ad upgrade, Manual Gating, Clustering, HITL, and Spatial Analyzer."""
    monkeypatch.setenv("IRIS_DATA_DIR", str(tmp_path / "full_cache_a"))

    proj_a = tmp_path / "study_a"
    img_dir = _write_ome_tiffs(
        proj_a / "images",
        ["Sample1", "Sample2"],
        markers=("DAPI", "CD45", "CD3", "CD8", "PanCK"),
        shape=(64, 64),
        pixel_size_um=0.5,
    )
    masks_dir = proj_a / "images" / "iris_masks"
    for sname in ("Sample1", "Sample2"):
        nuc = np.zeros((64, 64), dtype=np.uint32)
        for cid in range(1, 21):
            r0 = 4 + ((cid - 1) // 5) * 14
            c0 = 4 + ((cid - 1) % 5) * 12
            nuc[r0 : r0 + 6, c0 : c0 + 6] = cid
        save_pipeline_mask_for_sample(masks_dir, sname, "Cellpose", nuc, None)

    rng = np.random.default_rng(42)
    records = []
    for s_idx, (sname, rep_id) in enumerate((("Sample1", "Donor_1"), ("Sample2", "Donor_2"))):
        for cid in range(1, 21):
            r0 = 4 + ((cid - 1) // 5) * 14 + 3
            c0 = 4 + ((cid - 1) % 5) * 12 + 3
            is_t = cid <= 10
            records.append(
                {
                    "Image": sname,
                    "Replicate_ID": rep_id,
                    "ObjectNumber": cid,
                    "Pos_X": float(c0),
                    "Pos_Y": float(r0),
                    "Area": float(36 + (cid % 5)),
                    "CD45": float(rng.uniform(80, 140) if is_t else rng.uniform(2, 10)),
                    "CD3": float(rng.uniform(90, 150) if is_t else rng.uniform(1, 8)),
                    "CD8": float(rng.uniform(85, 145) if (is_t and cid <= 6) else rng.uniform(1, 9)),
                    "PanCK": float(rng.uniform(2, 10) if is_t else rng.uniform(95, 160)),
                    "CellType": "CD8_T" if (is_t and cid <= 6) else ("CD4_T" if is_t else "Tumor"),
                    "Cluster": f"Cluster {cid % 3}",
                    "Custom_Master_Tag": f"M_{s_idx}_{cid}",
                }
            )
    master_df = pd.DataFrame(records)
    features_df = master_df[["Image", "ObjectNumber", "Pos_X", "Pos_Y", "CD45", "CD3", "CD8", "PanCK"]].copy()
    features_df["Extracted_Ring_Ratio"] = np.linspace(0.2, 1.8, len(features_df))

    ctrl1: Optional[ViewerController] = None
    ctrl2: Optional[ViewerController] = None
    try:
        ctrl1 = ViewerController(show=False)
        ctrl1.image_svc.on_load_directory(
            str(img_dir),
            selected_indices=[0, 1, 2, 3, 4],
            markers_override=["DAPI", "CD45", "CD3", "CD8", "PanCK"],
        )
        _pump_until(qapp, lambda: len(ctrl1._active_workers) == 0 and ctrl1.state.raw_image is not None)
        ctrl1.multi_sample_svc.add_samples_to_canvas(["Sample1", "Sample2"])
        _pump_until(qapp, lambda: len(ctrl1._active_workers) == 0 and len(ctrl1.state.sample_layers_map) == 2)

        # 1. Dual master_df + features_df AND custom .uns/.obsm (without .layers) -> .h5ad upgrade
        ctrl1.state.master_df = master_df.copy()
        ctrl1.state.current_mapped_df = master_df.copy()
        ctrl1.state.features_df = features_df.copy()
        ctrl1.state.selected_phenotype_col = "CellType"
        ctrl1.state.master_adata = dataframe_to_anndata(
            master_df, markers=["CD45", "CD3", "CD8", "PanCK"]
        )
        ctrl1.state.master_adata.uns["study_metadata"] = {"cohort_name": "Pillar1_Audit"}
        ctrl1.state.master_adata.obsm["X_embed"] = np.ones((len(master_df), 2), dtype=np.float32)
        ctrl1.state.sync_features_anndata()

        bio_markers = ["CD45", "CD3", "CD8", "PanCK"]
        ctrl1.phenotyper_panel.set_data(master_df, bio_markers)
        ctrl1.analyzer_panel.set_data(
            master_df,
            markers=bio_markers,
            celltype_col="CellType",
            ctx=ctrl1._ctx,
        )

        # 2. Manual Gating 2-level parent-child tree including a polygon gate
        mg1 = ctrl1.phenotyper_panel.manual_gating
        mg1.combo_scale.setCurrentText("Arcsinh")
        mg1.spin_cofactor.setValue(12.5)
        mg1.combo_x.setCurrentText("CD3")
        mg1.combo_y.setCurrentText("CD8")
        parent_def = GateDefinition(
            name="Leukocytes",
            marker="CD45",
            threshold=1.5,
            direction="above",
            color="#00E5FF",
            metadata={"gate_type": "1d", "scale_mode": "Arcsinh", "cofactor": 12.5},
        )
        parent_node = GatingHierarchyNode(
            name="Leukocytes",
            parent=mg1.hierarchy_root,
            color="#00E5FF",
            markers=("CD45",),
            criteria_desc="CD45 >= 1.50",
            gate_definition=parent_def,
        )
        poly_verts = [[1.0, 1.0], [6.0, 1.0], [6.0, 6.0], [1.0, 6.0]]
        child_def = GateDefinition(
            name="Cytotoxic_T_Poly",
            marker="CD3",
            threshold=1.0,
            marker_y="CD8",
            threshold_y=1.0,
            parent_name="Leukocytes",
            color="#FF0055",
            metadata={
                "gate_type": "polygon",
                "vertices": poly_verts,
                "scale_mode": "Arcsinh",
                "cofactor": 12.5,
            },
        )
        GatingHierarchyNode(
            name="Cytotoxic_T_Poly",
            parent=parent_node,
            color="#FF0055",
            markers=("CD3", "CD8"),
            criteria_desc="Polygon(CD3, CD8)",
            gate_definition=child_def,
        )
        mg1.hierarchy_root.recompute_masks(master_df)
        mg1._refresh_dock_hierarchy_tree()
        mg1.spin_tx.setValue(1.35)
        mg1.spin_ty.setValue(1.85)
        expected_poly_count = mg1.hierarchy_root.find_by_path(
            "Leukocytes / Cytotoxic_T_Poly"
        ).cell_count
        assert expected_poly_count > 0

        # 3. Clustering cards & parameters
        pp1 = ctrl1.phenotyper_panel
        assert pp1.list_clusters.count() == 3
        pp1.combo_cluster_method.setCurrentText("PhenoGraph")
        pp1.spin_pheno_k.setValue(22)
        pp1.spin_pheno_min_size.setValue(7)

        # 4. HITL Ensemble Studio (prior_df, Stage 2 model bundle, human adjudications, round 2)
        dlg1 = pp1._ensure_ensemble_studio_dialog(refresh=True)
        prior_df = pd.DataFrame(
            [[1.0, 1.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
            index=pd.Index(["CD8_T", "Tumor"], name="CellTypes"),
            columns=["CD45", "CD3", "CD8", "PanCK"],
        )
        dlg1.prior_widget.set_prior(prior_df, all_markers=bio_markers)
        dlg1.prior_df = dlg1.prior_widget.get_prior()
        dlg1.chk_models["xgboost"].setChecked(True)
        dlg1.chk_models["catboost"].setChecked(False)
        dlg1.chk_models["lightgbm"].setChecked(False)
        dlg1.chk_models["random_forest"].setChecked(True)
        dlg1.spin_min_seeds.setValue(3)
        dlg1.run_quick_pipeline(
            mode="fast_preset",
            target_col="HITL_Ensemble_CellType",
            include_morphology=False,
            enable_eb_alignment=False,
        )
        _pump_until(
            qapp,
            lambda: len(ctrl1._active_workers) == 0
            and dlg1.stage2_res is not None
            and dlg1.df_working is not None,
            timeout_s=30.0,
        )
        dlg1.df_working.loc[0, "final_phenotype"] = "CD8_T"
        dlg1.df_working.loc[0, "confidence_level"] = "HUMAN_VERIFIED"
        dlg1.df_working.loc[0, "review_status"] = "reviewed"
        dlg1.df_working.loc[0, "review_notes"] = "Verified CD8 T cell"
        dlg1.review_round = 2
        dlg1.convergence_df = pd.DataFrame(
            [{"round": 0, "n_high": 20, "n_low": 20}, {"round": 2, "n_high": 35, "n_low": 5}]
        )

        # 5. Spatial Analyzer ROIs, Replicate, group_map, all 4 results, and active CN canvas overlay
        az1 = ctrl1.analyzer_panel
        az1.group_map = {"Sample1": "Responder", "Sample2": "NonResponder"}
        idx_rep = az1.combo_donor_col.findData("Replicate_ID")
        assert idx_rep >= 0
        az1.combo_donor_col.setCurrentIndex(idx_rep)
        assert az1.donor_col == "Replicate_ID"

        custom_roi = ROISpec(
            name="Tumor_Bed_ROI",
            sample="Sample1",
            inclusion_polygons=[np.array([[2.0, 2.0], [2.0, 60.0], [60.0, 60.0], [60.0, 2.0]])],
            microns_per_pixel=0.5,
            coordinate_unit="px",
        )
        az1.density_widget._select_area_mode_silent("Custom Drawn / JSON ROIs")
        az1.density_widget._user_selected_area_mode = True
        az1.density_widget.rois = [custom_roi]
        az1.density_widget._roi_source_mode = "explicit"
        assert az1.density_widget.compute_density() is not None
        assert az1.proportion_widget.compute_proportions() is not None

        az1.interactions_widget.spin_permutations.setValue(50)
        assert az1.interactions_widget.run_analysis(sync=True) is not None

        az1.neighborhoods_widget.spin_mw_niches.setValue(3)
        az1.neighborhoods_widget.spin_mw_k.setValue(5)
        az1.neighborhoods_widget.extract_neighborhoods(sync=True)
        _pump_until(qapp, lambda: az1.neighborhoods_widget.last_result is not None)
        az1.neighborhoods_widget.set_cn_name(0, "Immune_Hotspot")
        az1.neighborhoods_widget.set_cn_color(0, "#FF3366")
        cn_layers = az1.neighborhoods_widget.render_canvas_overlay()
        assert len(cn_layers) > 0
        az1.switch_tab(3)

        sess_a = proj_a / "full_fidelity.json"
        ctrl1._save_session(sess_a)
        assert (proj_a / "full_fidelity.iris_cells.h5ad").is_file()
        _close_controller(qapp, ctrl1)
        ctrl1 = None

        # Relocate project + companion bundle + .h5ad to a fresh folder
        proj_b = tmp_path / "study_b_relocated"
        shutil.move(str(proj_a), str(proj_b))
        monkeypatch.setenv("IRIS_DATA_DIR", str(tmp_path / "full_cache_b"))

        ctrl2 = ViewerController(show=False)
        ctrl2._load_session(proj_b / "full_fidelity.json")
        _pump_until(qapp, lambda: len(ctrl2._active_workers) == 0)
        qapp.processEvents()

        # Assert dual master_df + features_df AND lossless AnnData .uns/.obsm
        assert ctrl2.state.master_df is not None
        assert "Custom_Master_Tag" in ctrl2.state.master_df.columns
        assert ctrl2.state.features_df is not None
        assert "Extracted_Ring_Ratio" in ctrl2.state.features_df.columns
        assert ctrl2.state.master_adata is not None
        assert ctrl2.state.master_adata.uns.get("study_metadata", {}).get("cohort_name") == "Pillar1_Audit"
        assert "X_embed" in ctrl2.state.master_adata.obsm

        # Assert Manual Gating 2-level polygon gate tree survived set_data & Load Session
        mg2 = ctrl2.phenotyper_panel.manual_gating
        assert mg2.spin_cofactor.value() == pytest.approx(12.5)
        assert mg2.combo_x.currentText() == "CD3"
        assert mg2.combo_y.currentText() == "CD8"
        assert mg2.spin_tx.value() == pytest.approx(1.35)
        assert mg2.spin_ty.value() == pytest.approx(1.85)
        restored_poly_node = mg2.hierarchy_root.find_by_path("Leukocytes / Cytotoxic_T_Poly")
        assert restored_poly_node is not None
        assert restored_poly_node.cell_count == expected_poly_count

        # Assert Clustering enrichment cards & UI params restored
        pp2 = ctrl2.phenotyper_panel
        assert pp2.list_clusters.count() == 3
        assert len(pp2.cluster_profiles) == 3
        assert pp2.combo_cluster_method.currentText() == "PhenoGraph"
        assert pp2.spin_pheno_k.value() == 22
        assert pp2.spin_pheno_min_size.value() == 7

        # Assert HITL Ensemble Studio AnnData, prior_df, trained Stage 2 models, and adjudications restored
        dlg2 = pp2._ensure_ensemble_studio_dialog(refresh=True)
        assert dlg2.adata is not None
        assert dlg2.prior_df is not None and list(dlg2.prior_df.index) == ["CD8_T", "Tumor"]
        assert dlg2.stage2_res is not None and len(dlg2.stage2_res.models) >= 1
        assert dlg2.review_round == 2
        assert dlg2.df_working is not None
        assert str(dlg2.df_working.loc[0, "confidence_level"]) == "HUMAN_VERIFIED"
        assert str(dlg2.df_working.loc[0, "review_notes"]) == "Verified CD8 T cell"
        assert len(dlg2.convergence_df) == 2

        # Assert Spatial Analyzer ROIs, Replicate, group_map, cached results, and active CN overlay restored
        az2 = ctrl2.analyzer_panel
        assert az2.stack.currentIndex() == 3
        assert az2.donor_col == "Replicate_ID"
        assert az2.group_map == {"Sample1": "Responder", "Sample2": "NonResponder"}
        assert len(az2.density_widget.rois) == 1
        assert az2.density_widget.rois[0].name == "Tumor_Bed_ROI"
        assert az2.density_widget.last_result is not None
        assert az2.proportion_widget.last_result is not None
        assert az2.interactions_widget.last_result is not None
        assert az2.neighborhoods_widget.last_result is not None
        assert az2.neighborhoods_widget.niche_metadata[0]["name"] == "Immune_Hotspot"
        assert az2.neighborhoods_widget.niche_metadata[0]["color"].lower() == "#ff3366"
        assert any(
            isinstance(getattr(lyr, "metadata", None), dict)
            and lyr.metadata.get("iris_neighborhood_overlay")
            for lyr in ctrl2.viewer.layers
        )
    finally:
        _close_controller(qapp, ctrl1)
        _close_controller(qapp, ctrl2)


def test_legacy_v2_session_json_without_bundle_backward_compatibility(
    qapp: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify legacy schema v2 session JSONs without <stem>.iris_session/ load cleanly."""
    monkeypatch.setenv("IRIS_DATA_DIR", str(tmp_path / "legacy_cache"))
    img_dir = _write_ome_tiffs(
        tmp_path / "legacy_imgs",
        ["LegacyCore"],
        markers=("DAPI", "CD3"),
        shape=(32, 32),
        pixel_size_um=0.5,
    )
    cells_path = tmp_path / "legacy_session.iris_cells.parquet"
    pd.DataFrame(
        {
            "Image": ["LegacyCore", "LegacyCore"],
            "ObjectNumber": [1, 2],
            "Pos_X": [8.0, 20.0],
            "Pos_Y": [8.0, 20.0],
            "CD3": [120.0, 15.0],
            "CellType": ["T_Cell", "Other"],
        }
    ).to_parquet(cells_path, index=False)

    legacy_json = tmp_path / "legacy_session.json"
    legacy_payload = {
        "version": 2,
        "image_dir": str(img_dir),
        "session_table_path": "legacy_session.iris_cells.parquet",
        "current_sample_name": "LegacyCore",
        "active_canvas_samples": ["LegacyCore"],
        "markers": ["DAPI", "CD3"],
        "selected_channel_indices": [0, 1],
        "selected_phenotype_col": "CellType",
        "scale_factor": 0.5,
        "scale_calibrated": True,
    }
    with open(legacy_json, "w", encoding="utf-8") as fh:
        json.dump(legacy_payload, fh, indent=2)

    assert not get_session_bundle_dir(legacy_json).exists()

    ctrl: Optional[ViewerController] = None
    try:
        ctrl = ViewerController(show=False)
        ctrl._load_session(legacy_json)
        _pump_until(qapp, lambda: len(ctrl._active_workers) == 0)
        qapp.processEvents()
        assert ctrl.state.current_sample_name == "LegacyCore"
        assert ctrl.state.get_active_df() is not None
        assert len(ctrl.state.get_active_df()) == 2
        assert ctrl.state.scale_calibrated is True
        assert ctrl.state.scale_factor == pytest.approx(0.5)
    finally:
        _close_controller(qapp, ctrl)
