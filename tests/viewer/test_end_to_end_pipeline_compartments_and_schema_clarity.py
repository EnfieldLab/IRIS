"""End-to-end regressions for multi-sample image-to-spatial workflows, compartment schema, and dropdown hygiene."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pytest
import tifffile
from qtpy.QtCore import Qt
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QMessageBox

import iris_viewer.app.services.image_service as image_service_mod
import iris_viewer.engine.feature_extraction as feature_extraction_mod
from iris_analyzer.widgets import IrisAnalyzerPanelWidget
from iris_common.anndata_io import dataframe_to_anndata
from iris_common.schema import (
    ensure_canonical_dataframe,
    list_biological_markers,
    list_phenotype_columns,
    list_sample_level_metadata_columns,
    merge_scoped_columns,
    resolve_marker_column,
)
from iris_common.widgets.sample_scope import SCOPE_ALL, SCOPE_SELECTED
from iris_common.widgets.theme import DataComboBox
from iris_phenotyper.gating import resolve_marker_col as gating_resolve_marker_col
from iris_phenotyper.hitl_ensemble.schema_bridge import detect_available_markers
from iris_viewer.app.controller import ViewerController
from iris_viewer.app.services.annotation_service import (
    NO_PHENOTYPE_COLUMN_PLACEHOLDER,
    _discover_phenotype_columns,
)
from iris_viewer.engine.artifact_qc import coerce_region_classes
from iris_viewer.engine.curation import FINAL_CURATED_MASK_NAME
from iris_viewer.engine.feature_extraction import (
    MORPHOLOGY_FEATURES,
    build_extract_ring_kwargs,
    extract_cell_features,
)
from iris_viewer.engine.pipeline import SegmentationSequence, SegmentationStep
from iris_viewer.engine.segmentation.base import SegmentationBackend
from iris_viewer.io.data_adapter import IrisDataAdapter
from iris_viewer.io.mask_store import (
    get_default_mask_root,
    save_annotated_regions_mask_for_sample,
    save_exclusion_mask_for_sample,
)
from iris_viewer.widgets.feature_panel import FeaturePanelWidget
from iris_viewer.widgets.marker_expression import (
    IrisMarkerExpressionWidget,
    MarkerExpressionDialog,
)
from iris_viewer.widgets.marker_expression.dialog import (
    _discover_categorical_phenotype_columns,
)
from iris_viewer.widgets.phenotyping import PhenotyperPanelWidget
from iris_viewer.widgets.phenotyping.thresholding import (
    resolve_marker_col as thresholding_resolve_marker_col,
)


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


def _close_controller(qapp: Any, ctrl: Optional[ViewerController]) -> None:
    """Drain background tasks and close Napari viewer cleanly."""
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


def _write_test_tiffs(
    img_dir: Path,
    sample_names: Sequence[str],
    *,
    markers: Sequence[str] = ("DAPI", "CD3", "CD8", "PanCK"),
    shape: Tuple[int, int] = (64, 64),
    pixel_size_um: Optional[float] = 0.5,
) -> Path:
    """Write multi-channel TIFFs with optional physical OME pixel calibration."""
    img_dir.mkdir(parents=True, exist_ok=True)
    h, w = int(shape[0]), int(shape[1])
    yy, xx = np.mgrid[0:h, 0:w]
    for s_idx, sname in enumerate(sample_names):
        arr = np.zeros((len(markers), h, w), dtype=np.uint16)
        for ch_idx in range(len(markers)):
            base = 60 + 20 * (s_idx + 1) + ((xx * 5 + yy * 3 + ch_idx * 19) % 120)
            plane = base.astype(np.uint16)
            if ch_idx in (0, 3):
                plane[6:30, 6:58] += 700
            if ch_idx in (0, 1, 2):
                plane[34:58, 6:58] += 650
            arr[ch_idx] = plane

        if pixel_size_um is not None:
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
        else:
            tifffile.imwrite(
                img_dir / f"{sname}.tif",
                arr,
                photometric="minisblack",
            )
    return img_dir


def _write_boundary_sidecar(
    img_dir: Path,
    sample_name: str,
    vertices_yx: Sequence[Sequence[float]],
) -> Path:
    """Write ``<sample_name>_boundary.json`` sidecar in canonical ``[y, x]`` pixel coordinates."""
    out_path = img_dir / f"{sample_name}_boundary.json"
    payload = {
        "sample_name": sample_name,
        "vertices": [[float(y), float(x)] for y, x in vertices_yx],
    }
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    return out_path


class _DeterministicCohortSegBackend(SegmentationBackend):
    """Fast deterministic nuclear segmentation placing 6 valid cells and 1 artifact-corner cell."""

    name = "FastCohortSeg"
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
        centers = [
            (14, 14),
            (14, 30),
            (14, 46),
            (42, 14),
            (42, 30),
            (42, 46),
            (58, 58),
        ]
        for label_id, (cy, cx) in enumerate(centers, start=1):
            y0, y1 = max(0, cy - 3), min(h, cy + 3)
            x0, x1 = max(0, cx - 3), min(w, cx + 3)
            nuc[y0:y1, x0:x1] = label_id
        return {"nuclear": nuc, "cytoplasm": None}


def test_end_to_end_multisample_raw_image_to_spatial_and_session_journey(
    qapp: Any,
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """Verify full 2-sample raw-image pipeline, curation preservation, companion session I/O, and scale reset."""
    monkeypatch.setattr(
        QMessageBox,
        "information",
        staticmethod(lambda *a, **k: QMessageBox.Ok),
    )
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        staticmethod(lambda *a, **k: QMessageBox.Ok),
    )

    markers = ("DAPI", "CD3", "CD8", "PanCK")
    dataset_a_dir = _write_test_tiffs(
        tmp_path / "dataset_a",
        ["SampleA", "SampleB"],
        markers=markers,
        shape=(64, 64),
        pixel_size_um=0.5,
    )
    mask_root_a = get_default_mask_root(dataset_a_dir)
    region_specs = coerce_region_classes(
        [
            {"name": "Tumor", "color": "#FF3B30", "is_excluded": False},
            {"name": "Stroma", "color": "#34C759", "is_excluded": False},
        ]
    )
    tumor_id = next(s.class_id for s in region_specs if s.name == "Tumor")
    stroma_id = next(s.class_id for s in region_specs if s.name == "Stroma")

    for sname in ("SampleA", "SampleB"):
        ann_mask = np.zeros((64, 64), dtype=np.uint8)
        ann_mask[6:30, 6:54] = tumor_id
        ann_mask[34:54, 6:54] = stroma_id
        save_annotated_regions_mask_for_sample(
            mask_root_a,
            sname,
            ann_mask,
            region_classes=region_specs,
        )
        excl_mask = np.zeros((64, 64), dtype=bool)
        excl_mask[54:64, 54:64] = True
        save_exclusion_mask_for_sample(
            mask_root_a,
            sname,
            excl_mask,
            region_classes=region_specs,
        )
        _write_boundary_sidecar(
            dataset_a_dir,
            sname,
            [(4, 4), (4, 54), (54, 54), (54, 4)],
        )

    ctrl = ViewerController(show=False)
    try:
        qapp.processEvents()
        ctrl.image_svc.on_load_directory(
            str(dataset_a_dir),
            markers_override=markers,
        )
        _pump_until(
            qapp,
            lambda: len(ctrl._active_workers) == 0
            and ctrl.state.current_sample_name == "SampleA"
            and ctrl.state.raw_image is not None,
        )
        assert ctrl.state.scale_calibrated is True
        assert ctrl.state.scale_factor == pytest.approx(0.5)
        ctrl.state.region_classes = [s.to_dict() for s in region_specs]

        ctrl.pipeline_service.backends["FastCohortSeg"] = _DeterministicCohortSegBackend()
        fast_seq = SegmentationSequence(
            steps=[
                SegmentationStep(
                    "FastCohortSeg",
                    {"nuclear_channel": 0},
                    rule="Nuclear (Base)",
                )
            ]
        )
        monkeypatch.setattr(
            ctrl.batch_svc,
            "_get_pipeline_groups",
            lambda: {"FastCohortSeg": fast_seq},
        )
        ctrl.batch_svc.run_batch_processing()
        _pump_until(
            qapp,
            lambda: set(ctrl.state.batch_results.keys()) == {"SampleA", "SampleB"}
            and len(ctrl._active_workers) == 0,
        )
        qapp.processEvents()

        # Batch extraction populates both samples in features_df and features_adata without Final Curated Mask
        assert ctrl.state.master_df is None
        assert ctrl.state.features_df is not None
        assert len(ctrl.state.features_df) == 12
        assert set(ctrl.state.features_df["Image"].unique()) == {"SampleA", "SampleB"}
        assert set(ctrl.state.features_df["Annotated_Region"].unique()) == {
            "Tumor",
            "Stroma",
        }
        assert ctrl.state.features_adata is not None
        assert ctrl.state.features_adata.n_obs == 12

        cohort_csv_candidates = list(dataset_a_dir.rglob("batch_cohort_features.csv"))
        assert len(cohort_csv_candidates) == 1
        cohort_csv_df = pd.read_csv(cohort_csv_candidates[0], encoding="utf-8")
        assert len(cohort_csv_df) == 12
        assert set(cohort_csv_df["Image"].unique()) == {"SampleA", "SampleB"}
        assert set(cohort_csv_df["Annotated_Region"].unique()) == {"Tumor", "Stroma"}

        assert FINAL_CURATED_MASK_NAME not in ctrl.state.segmentation_results
        for s_saved in ctrl.state.saved_mask_index.values():
            assert FINAL_CURATED_MASK_NAME not in s_saved
        assert list(dataset_a_dir.rglob("*Final*Curated*")) == []

        # Un-phenotyped table sets disabled placeholder in Control and populates Phenotyper + Spatial Analyzer
        assert ctrl.control_widget.combo_ref.count() == 1
        assert (
            ctrl.control_widget.combo_ref.currentText()
            == NO_PHENOTYPE_COLUMN_PLACEHOLDER
        )
        assert not ctrl.control_widget.combo_ref.isEnabled()

        pheno_df = ctrl.phenotyper_panel.manual_gating.get_active_dataframe()
        assert pheno_df is not None and len(pheno_df) == 12
        assert ctrl.analyzer_panel._full_df is not None
        assert len(ctrl.analyzer_panel._full_df) == 12
        assert set(ctrl.analyzer_panel._full_df["Image"].unique()) == {
            "SampleA",
            "SampleB",
        }

        # First-click canvas curation on un-phenotyped features_df initializes unselected cells to "Unassigned"
        ctrl.curation_svc.apply_quick_phenotype_change(
            obj_id=1,
            new_type="CD3_T",
            ref_col=NO_PHENOTYPE_COLUMN_PLACEHOLDER,
            sample_name="SampleA",
        )
        qapp.processEvents()
        active_after_click = ctrl.state.get_active_df()
        assert active_after_click is not None
        assert len(active_after_click) == 12
        assert int((active_after_click["cell_type"] == "CD3_T").sum()) == 1
        assert int((active_after_click["cell_type"] == "Unassigned").sum()) == 11
        assert int((active_after_click["Verified_CellType"] == "CD3_T").sum()) == 1
        assert int((active_after_click["Verified_CellType"] == "Unassigned").sum()) == 11
        assert ctrl.control_widget.combo_ref.isEnabled()
        assert (
            ctrl.control_widget.combo_ref.findText(NO_PHENOTYPE_COLUMN_PLACEHOLDER)
            == -1
        )
        assert ctrl.control_widget.combo_ref.currentText() == "cell_type"

        # Switching samples in Control / 3. Review preserves full 2-sample cohort in state
        ctrl.image_svc.on_sample_selected("SampleB")
        _pump_until(
            qapp,
            lambda: len(ctrl._active_workers) == 0
            and ctrl.state.current_sample_name == "SampleB"
            and ctrl.state.raw_image is not None,
        )
        assert ctrl.state.features_df is not None and len(ctrl.state.features_df) == 12
        assert ctrl.state.features_adata is not None and ctrl.state.features_adata.n_obs == 12

        ctrl.image_svc.on_sample_selected("SampleA")
        _pump_until(
            qapp,
            lambda: len(ctrl._active_workers) == 0
            and ctrl.state.current_sample_name == "SampleA"
            and ctrl.state.raw_image is not None,
        )
        assert ctrl.state.features_df is not None and len(ctrl.state.features_df) == 12

        # Curate ONLY SampleA ("Final Curated Mask" on SampleA; SampleB stays on uncurated pipeline mask)
        curated_state_a = ctrl.review_svc.use_pipeline_as_final_mask("FastCohortSeg")
        assert curated_state_a is not None
        qapp.processEvents()
        assert FINAL_CURATED_MASK_NAME in ctrl.state.segmentation_results
        assert FINAL_CURATED_MASK_NAME not in (
            ctrl.state.saved_mask_index.get("SampleB") or {}
        )

        # All-Samples feature extraction with Final Curated Mask falls back to SampleB's pipeline mask without creating Final Curated Mask on SampleB
        ctrl.feature_panel.sample_scope_bar.set_scope_mode(SCOPE_ALL, emit=False)
        ctrl.feature_panel.update_mask_sources(
            [FINAL_CURATED_MASK_NAME, "FastCohortSeg"],
            active=FINAL_CURATED_MASK_NAME,
        )
        selected_morph = list(MORPHOLOGY_FEATURES.keys())
        ctrl._run_feature_extraction(selected_morph, ["mean"])
        _pump_until(
            qapp,
            lambda: len(ctrl._active_workers) == 0
            and ctrl.feature_panel.btn_extract.isEnabled(),
        )
        qapp.processEvents()
        assert ctrl.state.features_df is not None
        assert len(ctrl.state.features_df) == 12
        assert set(ctrl.state.features_df["Image"].unique()) == {"SampleA", "SampleB"}
        assert FINAL_CURATED_MASK_NAME not in (
            ctrl.state.saved_mask_index.get("SampleB") or {}
        )

        # Manual gating, clustering, and HITL propagation with only SampleA on canvas preserve full 2-sample cohort
        mg = ctrl.phenotyper_panel.manual_gating
        gate_mask = (ctrl.state.features_df["PanCK_mean"].to_numpy(dtype=float) > 400.0)
        mg.on_gate_applied(
            {
                "label": "PanCK_Pos",
                "color": "#FF6B6B",
                "target_col": "Manual_Gate",
                "count": int(gate_mask.sum()),
                "pct": float(gate_mask.mean() * 100.0),
                "markers": ("PanCK",),
                "mask": gate_mask,
            }
        )
        qapp.processEvents()
        assert ctrl.state.get_active_df() is not None
        assert len(ctrl.state.get_active_df()) == 12
        assert set(ctrl.state.get_active_df()["Image"].unique()) == {
            "SampleA",
            "SampleB",
        }

        pp = ctrl.phenotyper_panel
        idx_km = pp.combo_cluster_method.findText("KMeans")
        assert idx_km >= 0
        pp.combo_cluster_method.setCurrentIndex(idx_km)
        pp.spin_kmeans_k.setValue(2)
        pp._run_clustering()
        _pump_until(
            qapp,
            lambda: pp.btn_run_cluster.isEnabled()
            and "Cluster" in ctrl.state.features_df.columns,
        )
        qapp.processEvents()
        assert len(ctrl.state.get_active_df()) == 12
        assert set(ctrl.state.get_active_df()["Image"].unique()) == {
            "SampleA",
            "SampleB",
        }

        ctrl.state.features_df["HITL_Ensemble_CellType"] = np.where(
            ctrl.state.features_df["Annotated_Region"] == "Tumor",
            "Tumor_Epithelial",
            "Stromal_T",
        )
        pp._propagate_prediction_columns(
            ctrl.state.features_df,
            ["HITL_Ensemble_CellType"],
            primary_col="HITL_Ensemble_CellType",
            unique_types=["Tumor_Epithelial", "Stromal_T"],
            markers=list(markers),
        )
        qapp.processEvents()
        assert ctrl.state.master_df is None
        assert len(ctrl.state.get_active_df()) == 12
        assert set(ctrl.state.get_active_df()["Image"].unique()) == {
            "SampleA",
            "SampleB",
        }

        # Spatial Analyzer runs immediately on the 2-sample image-first cohort
        dens_res = ctrl.analyzer_panel.density_widget.compute_density()
        assert dens_res is not None
        assert set(dens_res.replicates_df["Image"].unique()) == {"SampleA", "SampleB"}

        # _save_session and _load_session persist companion .iris_cells.parquet (and .h5ad when multi-layer) + areas_map for annotation_path=None
        assert ctrl.state.annotation_path is None
        ctrl.state.areas_map["SampleB"] = 1940.25
        expected_areas = dict(ctrl.state.areas_map)
        assert expected_areas["SampleA"] == pytest.approx(625.0)
        assert expected_areas["SampleB"] == pytest.approx(1940.25)
        session_parquet_json = tmp_path / "saved_sessions" / "cohort_flat.json"
        ctrl._save_session(session_parquet_json)
        companion_parquet = tmp_path / "saved_sessions" / "cohort_flat.iris_cells.parquet"
        assert session_parquet_json.is_file()
        assert companion_parquet.is_file()

        ctrl.state.features_df = None
        ctrl.state.features_adata = None
        ctrl.state.session_table_path = None
        ctrl.state.areas_map.clear()
        ctrl._load_session(session_parquet_json)
        _pump_until(
            qapp,
            lambda: len(ctrl._active_workers) == 0,
        )
        qapp.processEvents()
        assert ctrl.state.annotation_path is None
        assert ctrl.state.features_df is not None
        assert len(ctrl.state.features_df) == 12
        assert set(ctrl.state.features_df["Image"].unique()) == {
            "SampleA",
            "SampleB",
        }
        assert (
            ctrl.state.features_df["HITL_Ensemble_CellType"]
            .isin(["Tumor_Epithelial", "Stromal_T"])
            .all()
        )
        assert ctrl.state.features_adata is not None
        assert ctrl.state.features_adata.n_obs == 12
        assert ctrl.state.areas_map == pytest.approx(expected_areas)

        # Also verify multi-compartment .iris_cells.h5ad companion session save/load cycle
        ctrl.state.features_df["CD3_nuc_mean"] = (
            ctrl.state.features_df["CD3_mean"].to_numpy(dtype=float) * 0.9
        )
        ctrl.state.features_adata = None
        ctrl.state.sync_features_anndata()
        assert ctrl.state.features_adata is not None
        assert len(ctrl.state.features_adata.layers) > 0
        session_h5ad_json = tmp_path / "saved_sessions" / "cohort_layered.json"
        ctrl._save_session(session_h5ad_json)
        companion_h5ad = tmp_path / "saved_sessions" / "cohort_layered.iris_cells.h5ad"
        assert companion_h5ad.is_file()
        ctrl.state.features_df = None
        ctrl.state.features_adata = None
        ctrl._load_session(session_h5ad_json)
        _pump_until(qapp, lambda: len(ctrl._active_workers) == 0)
        assert ctrl.state.features_adata is not None
        assert "nuclear" in ctrl.state.features_adata.layers

        # Loading a second uncalibrated folder/file resets stale 0.377 um/px calibration from Dataset A,
        # while cancelling ViewerPanelConfigDialog preserves the active cohort's tables, masks, and calibration
        ctrl.state.set_scale_calibration(0.377, True)
        ctrl.control_widget.set_scale_calibration(0.377, True, emit=True)
        assert ctrl.state.scale_calibrated is True
        assert ctrl.state.scale_factor == pytest.approx(0.377)

        uncal_dir = _write_test_tiffs(
            tmp_path / "dataset_b_uncal",
            ["UncalSample1"],
            markers=("DAPI", "CD3"),
            shape=(48, 48),
            pixel_size_um=None,
        )
        ctrl.state.areas_map["SampleA"] = 1234.0
        ctrl.state.exclusion_masks["SampleA"] = np.ones((64, 64), dtype=bool)
        orig_panel_exec = image_service_mod.ViewerPanelConfigDialog.exec
        monkeypatch.setattr(
            image_service_mod.ViewerPanelConfigDialog,
            "exec",
            lambda _self: 0,
        )
        ctrl.image_svc.on_load_directory(str(uncal_dir))
        ctrl.image_svc.on_load_file(str(uncal_dir / "UncalSample1.tif"))
        monkeypatch.setattr(
            image_service_mod.ViewerPanelConfigDialog,
            "exec",
            orig_panel_exec,
        )
        assert ctrl.state.image_dir == dataset_a_dir
        assert ctrl.state.features_df is not None and len(ctrl.state.features_df) == 12
        assert set(ctrl.state.batch_results.keys()) == {"SampleA", "SampleB"}
        assert ctrl.state.areas_map.get("SampleA") == pytest.approx(1234.0)
        assert "SampleA" in ctrl.state.exclusion_masks
        assert ctrl.state.scale_calibrated is True
        assert ctrl.state.scale_factor == pytest.approx(0.377)

        ctrl.image_svc.on_load_directory(
            str(uncal_dir),
            markers_override=("DAPI", "CD3"),
        )
        _pump_until(
            qapp,
            lambda: len(ctrl._active_workers) == 0
            and ctrl.state.current_sample_name == "UncalSample1",
        )
        assert ctrl.state.scale_calibrated is False
        assert ctrl.state.scale_factor == pytest.approx(1.0)
        assert ctrl.state.features_df is None

        ctrl.state.set_scale_calibration(0.377, True)
        single_uncal_tif = uncal_dir / "UncalSample1.tif"
        ctrl.image_svc.on_load_file(
            str(single_uncal_tif),
            markers_override=("DAPI", "CD3"),
        )
        _pump_until(qapp, lambda: len(ctrl._active_workers) == 0)
        assert ctrl.state.scale_calibrated is False
        assert ctrl.state.scale_factor == pytest.approx(1.0)
    finally:
        _close_controller(qapp, ctrl)


def test_features_pruned_morphometrics_mask_aware_compartments_and_flat_marker_resolution(
    qapp: Any,
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """Verify 9 pruned morphometrics, mask-aware FeaturePanelWidget, N:C math, flat 3-suffix lookup, and GROUP protection."""
    monkeypatch.setattr(
        QMessageBox,
        "information",
        staticmethod(lambda *a, **k: QMessageBox.Ok),
    )
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        staticmethod(lambda *a, **k: QMessageBox.Ok),
    )

    # 1. Redundant morphology features and dead pre-CSR helpers removed
    for pruned_key in ("compactness", "extent", "orientation"):
        assert pruned_key not in MORPHOLOGY_FEATURES
    assert set(MORPHOLOGY_FEATURES.keys()) == {
        "area",
        "perimeter",
        "eccentricity",
        "solidity",
        "major_axis_length",
        "minor_axis_length",
        "equivalent_diameter_area",
        "circularity",
        "elongation",
    }
    for deleted_helper in (
        "_label_pixel_counts",
        "custom_sum_intensity",
        "custom_median_intensity",
        "_compute_compartment_intensities",
    ):
        assert not hasattr(feature_extraction_mod, deleted_helper)

    # 2. FeaturePanelWidget mask awareness, Ring Width spinbox defaults, and "None" compartment emission
    fp = FeaturePanelWidget()
    try:
        assert fp.spin_ring_width.value() == pytest.approx(3.0)
        assert fp.spin_ring_width.suffix() == " px"
        assert fp.get_ring_width_px() == 3

        fp.set_scale_calibration(0.5, True)
        assert fp.spin_ring_width.value() == pytest.approx(1.5)
        assert fp.spin_ring_width.suffix() == " \u00b5m"
        assert fp.get_ring_width_um() == pytest.approx(1.5)
        assert fp.get_ring_width_px() == 3

        fp.set_scale_calibration(1.0, False)
        assert fp.spin_ring_width.value() == pytest.approx(3.0)
        assert fp.spin_ring_width.suffix() == " px"

        for comp_key in ("cytoplasm", "membrane", "nc_ratio"):
            fp.compartment_checkboxes[comp_key].setChecked(True)
        fp.set_has_cytoplasm_mask(False)
        assert (
            fp.compartment_checkboxes["whole_cell"].text()
            == "Whole-Cell (Nuclear mask only)"
        )
        for comp_key in ("cytoplasm", "membrane", "nc_ratio"):
            chk = fp.compartment_checkboxes[comp_key]
            assert not chk.isEnabled()
            assert not chk.isChecked()
        assert not fp.spin_ring_width.isEnabled()

        fp.set_has_cytoplasm_mask(True)
        assert fp.compartment_checkboxes["whole_cell"].text() == "Whole-Cell"
        for comp_key in ("cytoplasm", "membrane", "nc_ratio"):
            assert fp.compartment_checkboxes[comp_key].isEnabled()
        assert fp.spin_ring_width.isEnabled()

        emitted_calls: List[Tuple[List[str], List[str]]] = []
        fp.extractTriggered.connect(
            lambda morph, intensity: emitted_calls.append((list(morph), list(intensity)))
        )
        fp._toggle_compartment_checks(False)
        assert fp.get_selected_compartments() == []
        fp.btn_extract.click()
        assert len(emitted_calls) == 1
        assert emitted_calls[0][1] == []
    finally:
        fp.close()

    # 3. Negative background-subtracted N:C ratio safety, nuclear-only NaN nuclear_fraction, and zero-intensity extraction
    nuc_mask = np.zeros((32, 32), dtype=np.uint32)
    cyto_mask = np.zeros((32, 32), dtype=np.uint32)
    # Cell 1: nucleus + outer cytoplasm ring; Cell 2: nuclear-only (cyto == nuc -> cyto ring area == 0)
    nuc_mask[6:12, 6:12] = 1
    cyto_mask[4:14, 4:14] = 1
    nuc_mask[20:26, 20:26] = 2
    cyto_mask[20:26, 20:26] = 2

    raw_bg_sub = np.zeros((2, 32, 32), dtype=np.float32)
    # Marker 0 (CD3): negative background-subtracted means on Cell 1 (-4.0 nuc, -12.0 cyto)
    raw_bg_sub[0, 4:14, 4:14] = -12.0
    raw_bg_sub[0, 6:12, 6:12] = -4.0
    raw_bg_sub[0, 20:26, 20:26] = 25.0
    # Marker 1 (PanCK): positive signal
    raw_bg_sub[1, 4:14, 4:14] = 10.0
    raw_bg_sub[1, 6:12, 6:12] = 30.0
    raw_bg_sub[1, 20:26, 20:26] = 40.0

    morph_only_df = extract_cell_features(
        mask=nuc_mask,
        raw_image=raw_bg_sub,
        markers=["CD3", "PanCK"],
        selected_morphology=list(MORPHOLOGY_FEATURES.keys()),
        selected_intensity=[],
        compartments=[],
    )
    assert len(morph_only_df) == 2
    assert not any(
        c.startswith(("CD3", "PanCK")) for c in morph_only_df.columns
    )

    nuc_only_wc_df = extract_cell_features(
        mask=nuc_mask,
        raw_image=raw_bg_sub,
        markers=["CD3", "PanCK"],
        cytoplasm_mask=None,
        compartments=["whole_cell"],
        selected_intensity=["mean"],
    )
    assert "nuclear_area" not in nuc_only_wc_df.columns
    assert "cyto_area" not in nuc_only_wc_df.columns
    assert "nc_area_ratio" not in nuc_only_wc_df.columns

    nuc_only_nc_df = extract_cell_features(
        mask=nuc_mask,
        raw_image=raw_bg_sub,
        markers=["CD3", "PanCK"],
        cytoplasm_mask=None,
        compartments=["whole_cell", "nc_ratio"],
        selected_intensity=["mean"],
    )
    assert np.all(np.isnan(nuc_only_nc_df["CD3_nuclear_fraction"].to_numpy(dtype=float)))
    assert np.all(
        np.isnan(nuc_only_nc_df["PanCK_nuclear_fraction"].to_numpy(dtype=float))
    )

    comp_df = extract_cell_features(
        mask=nuc_mask,
        raw_image=raw_bg_sub,
        markers=["CD3", "PanCK"],
        cytoplasm_mask=cyto_mask,
        compartments=["whole_cell", "nuclear", "cytoplasm", "membrane", "nc_ratio"],
        selected_intensity=["mean", "sum"],
        ring_width_px=2,
    )
    cd3_ratios = comp_df["CD3_nc_ratio"].to_numpy(dtype=float)
    assert float(cd3_ratios[0]) >= 0.0
    assert float(cd3_ratios[0]) > -1e3
    assert np.isfinite(float(cd3_ratios[0]))
    # Cell 2 has 0 cytoplasmic ring pixels -> nuclear_fraction stays NaN
    assert np.isfinite(float(comp_df.loc[comp_df["ObjectNumber"] == 1, "PanCK_nuclear_fraction"].iloc[0]))
    assert np.isnan(float(comp_df.loc[comp_df["ObjectNumber"] == 2, "PanCK_nuclear_fraction"].iloc[0]))

    # 4. {marker}_nuclear_fraction never leaks as a protein channel anywhere
    comp_df["Image"] = "SampleA"
    assert list_biological_markers(comp_df) == ["CD3", "PanCK"]
    assert detect_available_markers(comp_df) == ["CD3", "PanCK"]
    adapter_comp = IrisDataAdapter(comp_df)
    assert adapter_comp.markers == ["CD3", "PanCK"]
    adata_comp = dataframe_to_anndata(comp_df)
    assert list(adata_comp.var_names) == ["CD3", "PanCK"]
    assert not any("nuclear_fraction" in str(v) for v in adata_comp.var_names)
    assert not any("nc_ratio" in str(v) for v in adata_comp.var_names)

    # 5. Nuclear-only ({marker}_nuc_mean) and membrane-only ({marker}_mem_mean) flat 3-suffix resolution
    nuc_only_tbl = pd.DataFrame(
        {
            "Image": ["S1", "S1"],
            "ObjectNumber": [1, 2],
            "Pos_X": [10.0, 20.0],
            "Pos_Y": [12.0, 24.0],
            "CD3_nuc_mean": [15.0, 85.0],
            "Ki67_nuc_mean": [40.0, 5.0],
        }
    )
    mem_only_tbl = pd.DataFrame(
        {
            "Image": ["S1", "S1"],
            "ObjectNumber": [1, 2],
            "Pos_X": [10.0, 20.0],
            "Pos_Y": [12.0, 24.0],
            "CD8_mem_mean": [65.0, 12.0],
            "PanCK_mem_mean": [8.0, 120.0],
        }
    )
    for tbl, expected_markers, expected_suffix in (
        (nuc_only_tbl, ["CD3", "Ki67"], "_nuc_mean"),
        (mem_only_tbl, ["CD8", "PanCK"], "_mem_mean"),
    ):
        assert list_biological_markers(tbl) == expected_markers
        ad_sub = dataframe_to_anndata(tbl)
        assert list(ad_sub.var_names) == expected_markers
        for m_name in expected_markers:
            expected_col = f"{m_name}{expected_suffix}"
            assert resolve_marker_column(tbl, m_name) == expected_col
            assert thresholding_resolve_marker_col(tbl, m_name) == expected_col
            assert gating_resolve_marker_col(tbl, m_name) == expected_col

    # 6. Lowercase clinical "Group" is NOT hijacked as cell_type; uppercase legacy "GROUP" IS recognized and protected
    df_clinical_group = pd.DataFrame(
        {
            "Image": ["S1", "S1", "S2", "S2"],
            "ObjectNumber": [1, 2, 1, 2],
            "Pos_X": [10.0, 20.0, 15.0, 25.0],
            "Pos_Y": [10.0, 20.0, 15.0, 25.0],
            "Group": ["Control", "Control", "Treated", "Treated"],
            "CD3_mean": [10.0, 50.0, 12.0, 60.0],
        }
    )
    canon_clinical = ensure_canonical_dataframe(df_clinical_group)
    assert "cell_type" not in canon_clinical.columns
    assert list_phenotype_columns(df_clinical_group) == []
    assert _discover_phenotype_columns(df_clinical_group) == []
    assert _discover_categorical_phenotype_columns(df_clinical_group, ["CD3"]) == []
    assert "Group" in list_sample_level_metadata_columns(df_clinical_group)

    df_legacy_group = pd.DataFrame(
        {
            "Image": ["S1", "S1", "S1", "S1"],
            "ObjectNumber": [1, 2, 3, 4],
            "Pos_X": [10.0, 20.0, 30.0, 40.0],
            "Pos_Y": [10.0, 20.0, 30.0, 40.0],
            "GROUP": ["Legacy_Tumor", "Legacy_Tumor", "Legacy_Stroma", "Legacy_Stroma"],
            "CD3_mean": [5.0, 6.0, 90.0, 95.0],
            "PanCK_mean": [100.0, 110.0, 8.0, 9.0],
            "Cluster": ["Cluster 0", "Cluster 0", "Cluster 1", "Cluster 1"],
        }
    )
    canon_legacy = ensure_canonical_dataframe(df_legacy_group)
    assert canon_legacy["cell_type"].tolist() == [
        "Legacy_Tumor",
        "Legacy_Tumor",
        "Legacy_Stroma",
        "Legacy_Stroma",
    ]
    assert "GROUP" in list_phenotype_columns(df_legacy_group)
    assert "GROUP" in _discover_phenotype_columns(df_legacy_group)

    ctrl = ViewerController(show=False)
    try:
        qapp.processEvents()
        ctrl.state.master_df = df_legacy_group.copy()
        ctrl.state.markers = ["CD3", "PanCK"]
        ctrl.annotation_svc._populate_celltype_combos(ctrl.state.master_df)
        ctrl.control_widget.combo_ref.setCurrentText("GROUP")
        assert ctrl.control_widget.combo_ref.currentText() == "GROUP"

        pp = ctrl.phenotyper_panel
        pp.set_data(ctrl.state.master_df, markers=["CD3", "PanCK"])
        from qtpy.QtWidgets import QListWidgetItem

        pp.list_clusters.clear()
        c0_item = QListWidgetItem("Cluster 0")
        c0_item.setData(Qt.UserRole, "Cluster 0")
        pp.list_clusters.addItem(c0_item)
        c0_item.setSelected(True)
        pp.txt_cluster_pheno.setText("Curated_Epithelial")
        pp._apply_cluster_phenotype()
        qapp.processEvents()

        assert ctrl.state.master_df["GROUP"].tolist() == [
            "Legacy_Tumor",
            "Legacy_Tumor",
            "Legacy_Stroma",
            "Legacy_Stroma",
        ]
        assert "Cluster_Phenotype" in ctrl.state.master_df.columns
        assert ctrl.state.master_df["Cluster_Phenotype"].tolist() == [
            "Curated_Epithelial",
            "Curated_Epithelial",
            "Unassigned",
            "Unassigned",
        ]
        assert ctrl.control_widget.combo_ref.currentText() == "Cluster_Phenotype"
    finally:
        _close_controller(qapp, ctrl)

    # 7. Pop-out MarkerExpressionDialog protects int64 Cluster -> Cluster_Phenotype without TypeError, plus shared helpers
    df_int_cluster = pd.DataFrame(
        {
            "Image": ["S1", "S1", "S1", "S1"],
            "ObjectNumber": [1, 2, 3, 4],
            "Pos_X": [10.0, 20.0, 30.0, 40.0],
            "Pos_Y": [10.0, 20.0, 30.0, 40.0],
            "CD3_mean": [5.0, 6.0, 90.0, 95.0],
            "PanCK_mean": [100.0, 110.0, 8.0, 9.0],
            "Cluster": np.array([0, 0, 1, 1], dtype=np.int64),
        }
    )
    expr_dlg = MarkerExpressionDialog(
        df_int_cluster,
        markers=["CD3", "PanCK"],
        celltype_col="Cluster",
        current_dataset=SCOPE_ALL,
    )
    try:
        expr_dlg._active_row = "0"
        expr_dlg.txt_dialog_pheno.setText("CD3_T_Cluster")
        expr_dlg._apply_phenotype_from_dialog()
        assert pd.api.types.is_integer_dtype(df_int_cluster["Cluster"])
        assert df_int_cluster["Cluster"].tolist() == [0, 0, 1, 1]
        assert df_int_cluster["Cluster_Phenotype"].tolist() == [
            "CD3_T_Cluster",
            "CD3_T_Cluster",
            "Unassigned",
            "Unassigned",
        ]
    finally:
        expr_dlg.close()

    combo_data = DataComboBox()
    combo_data.addItem("Human Label", "raw_key")
    combo_data.setCurrentText("RAW_KEY")
    assert combo_data.currentIndex() == 0
    fp_check = FeaturePanelWidget()
    try:
        assert "ring_width_px" in build_extract_ring_kwargs(fp_check, False)
        assert "ring_width_px" not in build_extract_ring_kwargs(fp_check, True)
    finally:
        fp_check.close()


def test_dropdown_hygiene_offcanvas_boundaries_and_tissue_qc_compartment_rois(
    qapp: Any,
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """Verify 10k-cell dropdown leak prevention, off-canvas boundaries, Tissue QC ROIs, scoped CN merge, and (px)/(um) graph mode."""
    monkeypatch.setattr(
        QMessageBox,
        "information",
        staticmethod(lambda *a, **k: QMessageBox.Ok),
    )
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        staticmethod(lambda *a, **k: QMessageBox.Ok),
    )

    # 1. Un-phenotyped features_df returns [] from list_phenotype_columns
    unpheno_df = pd.DataFrame(
        {
            "Image": ["SampleA", "SampleA", "SampleB", "SampleB"],
            "ObjectNumber": [1, 2, 1, 2],
            "cell_id": [1, 2, 3, 4],
            "Pos_X": [12.0, 24.0, 14.0, 28.0],
            "Pos_Y": [10.0, 20.0, 16.0, 32.0],
            "area": [50.0, 62.0, 48.0, 55.0],
            "CD3_mean": [15.0, 42.0, 18.0, 39.0],
            "PanCK_mean": [88.0, 12.0, 91.0, 10.0],
        }
    )
    assert list_phenotype_columns(unpheno_df) == []
    assert _discover_phenotype_columns(unpheno_df) == []

    # 2. 10,000-cell table with high-cardinality cell_uid, HITL audit cols, QC flags, and integer Cluster/leiden
    n_cells = 10_000
    rng = np.random.default_rng(42)
    half = n_cells // 2
    sample_arr = np.array(["SampleA"] * half + ["SampleB"] * (n_cells - half), dtype=object)
    obj_arr = np.concatenate(
        [np.arange(1, half + 1, dtype=np.int64), np.arange(1, n_cells - half + 1, dtype=np.int64)]
    )
    large_df = pd.DataFrame(
        {
            "Image": sample_arr,
            "ObjectNumber": obj_arr,
            "cell_id": np.arange(1, n_cells + 1, dtype=np.int64),
            "cell_uid": [f"uid_{i:05d}" for i in range(n_cells)],
            "Pos_X": rng.uniform(5.0, 95.0, size=n_cells),
            "Pos_Y": rng.uniform(5.0, 95.0, size=n_cells),
            "voron_x": rng.uniform(5.0, 95.0, size=n_cells),
            "voron_y": rng.uniform(5.0, 95.0, size=n_cells),
            "Donor_ID": np.where(sample_arr == "SampleA", "Donor_01", "Donor_02"),
            "Group": np.where(sample_arr == "SampleA", "Control", "Treated"),
            "cohort_case_int": np.where(sample_arr == "SampleA", 101, 202).astype(np.int64),
            "Annotated_Region": np.where(obj_arr % 2 == 0, "Tumor", "Stroma"),
            "cell_type": np.where(obj_arr % 3 == 0, "CD8_T", "Tumor"),
            "Cluster": (np.arange(n_cells, dtype=np.int64) % 3),
            "leiden": ((np.arange(n_cells, dtype=np.int64) + 1) % 3),
            "spatial_niche": (np.arange(n_cells, dtype=np.int64) % 4),
            "HITL_Top2_Candidates": [f"Tumor:{0.6 + (i % 30) * 0.01:.2f}|CD8_T:{i % 17}" for i in range(n_cells)],
            "HITL_Model_Agreement": rng.uniform(0.5, 1.0, size=n_cells),
            "qc_artifact_mask": (np.arange(n_cells) % 11 == 0),
            "reviewed_round": (np.arange(n_cells, dtype=np.int64) % 2),
            "is_control_core": (np.arange(n_cells, dtype=np.int64) % 2),
            "CD3_mean": rng.uniform(1.0, 120.0, size=n_cells),
            "CD8_mean": rng.uniform(1.0, 110.0, size=n_cells),
            "PanCK_mean": rng.uniform(1.0, 150.0, size=n_cells),
            "CD3_nuclear_fraction": rng.uniform(0.1, 0.9, size=n_cells),
        }
    )

    forbidden_leaks = {
        "cell_uid",
        "HITL_Top2_Candidates",
        "HITL_Model_Agreement",
        "qc_artifact_mask",
        "voron_x",
        "voron_y",
        "ObjectNumber",
        "cell_id",
        "reviewed_round",
        "is_control_core",
        "CD3_nuclear_fraction",
        "Annotated_Region",
    }

    schema_pheno_cols = list_phenotype_columns(large_df)
    ann_pheno_cols = _discover_phenotype_columns(large_df)
    expr_group_cols = _discover_categorical_phenotype_columns(
        large_df, ["CD3", "CD8", "PanCK"]
    )
    for col_list in (schema_pheno_cols, ann_pheno_cols, expr_group_cols):
        assert {"cell_type", "Cluster", "leiden", "spatial_niche"}.issubset(set(col_list))
        assert forbidden_leaks.isdisjoint(set(col_list))
        assert "Donor_ID" not in col_list
        assert "Group" not in col_list
        assert "cohort_case_int" not in col_list
    assert set(list_sample_level_metadata_columns(large_df)) == {
        "Donor_ID",
        "Group",
        "cohort_case_int",
    }

    expr_widget = IrisMarkerExpressionWidget()
    pheno_widget = PhenotyperPanelWidget()
    analyzer_for_leaks = IrisAnalyzerPanelWidget()
    try:
        expr_widget.set_data(df=large_df)
        group_by_items = {
            expr_widget.combo_group_by.itemText(i)
            for i in range(expr_widget.combo_group_by.count())
        }
        assert {"cell_type", "Cluster", "leiden"}.issubset(group_by_items)
        assert forbidden_leaks.isdisjoint(group_by_items)
        assert set(expr_widget.markers) == {"CD3", "CD8", "PanCK"}

        pheno_widget.set_data(df=large_df)
        cluster_marker_items = {
            pheno_widget.list_cluster_markers.item(i).text()
            for i in range(pheno_widget.list_cluster_markers.count())
        }
        assert cluster_marker_items == {"CD3", "CD8", "PanCK"}
        assert forbidden_leaks.isdisjoint(cluster_marker_items)

        analyzer_for_leaks.set_data(large_df, celltype_col="cell_type")
        replicate_items = {
            analyzer_for_leaks.combo_donor_col.itemData(i)
            for i in range(analyzer_for_leaks.combo_donor_col.count())
            if analyzer_for_leaks.combo_donor_col.itemData(i) is not None
        }
        assert replicate_items == {"Donor_ID", "Group", "cohort_case_int"}
        assert forbidden_leaks.isdisjoint(replicate_items)
        assert {"cell_type", "Cluster", "leiden", "spatial_niche", "Image"}.isdisjoint(
            replicate_items
        )
    finally:
        expr_widget.close()
        pheno_widget.close()
        analyzer_for_leaks.close()

    # 3. Spatial Analyzer off-canvas SampleB_boundary.json, Tissue QC Compartments, scoped CN merge, and dynamic (px)/(um)
    spatial_dir = _write_test_tiffs(
        tmp_path / "spatial_offcanvas",
        ["SampleA", "SampleB"],
        markers=("DAPI", "CD3", "PanCK"),
        shape=(80, 80),
        pixel_size_um=0.5,
    )
    spatial_mask_root = get_default_mask_root(spatial_dir)
    qc_specs = coerce_region_classes(
        [
            {"name": "Tumor", "color": "#FF3B30", "is_excluded": False},
            {"name": "Stroma", "color": "#34C759", "is_excluded": False},
        ]
    )
    t_id = next(s.class_id for s in qc_specs if s.name == "Tumor")
    s_id = next(s.class_id for s in qc_specs if s.name == "Stroma")

    for sname, x_max in (("SampleA", 64), ("SampleB", 74)):
        # SampleA boundary: 60x60 px = 3600 px2 = 900 um2; SampleB off-canvas boundary: 60x70 px = 4200 px2 = 1050 um2
        _write_boundary_sidecar(
            spatial_dir,
            sname,
            [(4, 4), (4, x_max), (64, x_max), (64, 4)],
        )
        reg_mask = np.zeros((80, 80), dtype=np.uint8)
        reg_mask[6:36, 6:66] = t_id
        reg_mask[40:70, 6:66] = s_id
        save_annotated_regions_mask_for_sample(
            spatial_mask_root,
            sname,
            reg_mask,
            region_classes=qc_specs,
        )

    rows: List[Dict[str, Any]] = []
    for sname in ("SampleA", "SampleB"):
        for idx, (py, px, ctype, reg) in enumerate(
            [
                (14.0, 14.0, "Tumor_Cell", "Tumor"),
                (14.0, 32.0, "Tumor_Cell", "Tumor"),
                (24.0, 20.0, "CD8_T", "Tumor"),
                (24.0, 44.0, "Tumor_Cell", "Tumor"),
                (48.0, 14.0, "CD8_T", "Stroma"),
                (48.0, 32.0, "CD8_T", "Stroma"),
                (58.0, 20.0, "Fibroblast", "Stroma"),
                (58.0, 44.0, "Fibroblast", "Stroma"),
            ],
            start=1,
        ):
            rows.append(
                {
                    "Image": sname,
                    "ObjectNumber": idx,
                    "Pos_Y": py,
                    "Pos_X": px,
                    "cell_type": ctype,
                    "Annotated_Region": reg,
                    "CD3_mean": 80.0 if ctype == "CD8_T" else 10.0,
                    "PanCK_mean": 95.0 if ctype == "Tumor_Cell" else 8.0,
                }
            )
    spatial_df = pd.DataFrame(rows)

    ctrl = ViewerController(show=False)
    try:
        qapp.processEvents()
        # Load directory so ONLY SampleA is on canvas while SampleB stays off-canvas
        ctrl.image_svc.on_load_directory(
            str(spatial_dir),
            markers_override=("DAPI", "CD3", "PanCK"),
        )
        _pump_until(
            qapp,
            lambda: len(ctrl._active_workers) == 0
            and ctrl.state.current_sample_name == "SampleA"
            and ctrl.state.raw_image is not None,
        )
        assert list(ctrl.state.sample_layers_map.keys()) == ["SampleA"]
        assert "SampleB" not in ctrl.state.sample_layers_map

        ctrl.state.region_classes = [s.to_dict() for s in qc_specs]
        ctrl.state.master_df = None
        ctrl.state.features_df = spatial_df.copy()
        ctrl.state.sync_features_anndata()
        ctrl._sync_downstream_panels(df=ctrl.state.features_df, col="cell_type")
        qapp.processEvents()

        ap = ctrl.analyzer_panel
        dw = ap.density_widget

        # Off-canvas SampleB_boundary.json is loaded without dropping SampleB
        dw.combo_area_mode.setCurrentText("Viewer Boundary & QC Mask")
        res_boundary = dw.compute_density()
        assert res_boundary is not None
        assert set(res_boundary.replicates_df["Image"].unique()) == {
            "SampleA",
            "SampleB",
        }
        area_by_sample = dict(
            zip(
                res_boundary.roi_areas_df["Image"],
                res_boundary.roi_areas_df["Area_um2"],
            )
        )
        assert area_by_sample["SampleA"] == pytest.approx(900.0, rel=1e-3)
        assert area_by_sample["SampleB"] == pytest.approx(1050.0, rel=1e-3)

        # "Tissue QC Compartments (Annotated Regions)" analyzes Tumor vs Stroma ROIs across both samples
        dw.combo_area_mode.setCurrentText("Tissue QC Compartments (Annotated Regions)")
        res_compartments = dw.compute_density()
        assert res_compartments is not None
        assert set(res_compartments.replicates_df["Image"].unique()) == {
            "SampleA",
            "SampleB",
        }
        roi_names_joined = " | ".join(
            str(r) for r in res_compartments.roi_areas_df["ROI"].tolist()
        )
        assert "Tumor" in roi_names_joined
        assert "Stroma" in roi_names_joined

        # Scoped Neighborhoods on SampleA merges back into state.features_df without shadowing SampleB,
        # polluting SampleB's RangeIndex(0, N_B) current_mapped_df / resolved_dfs, or creating master_df
        sb_canvas_df = (
            spatial_df.loc[spatial_df["Image"] == "SampleB"].reset_index(drop=True).copy()
        )
        sa_canvas_df = (
            spatial_df.loc[spatial_df["Image"] == "SampleA"].reset_index(drop=True).copy()
        )
        ctrl.state.current_mapped_df = sb_canvas_df.copy()
        ctrl.state.resolved_dfs = {
            "SampleA": sa_canvas_df.copy(),
            "SampleB": sb_canvas_df.copy(),
        }
        ap.sample_scope_bar.set_checked_samples(["SampleA"], emit=False)
        ap.sample_scope_bar.set_scope_mode(SCOPE_SELECTED, emit=True)
        qapp.processEvents()
        nw = ap.neighborhoods_widget
        nw.spin_mw_k.setValue(3)
        nw.spin_mw_niches.setValue(2)
        cn_res = nw.extract_neighborhoods(sync=True)
        assert cn_res is not None
        qapp.processEvents()

        assert ctrl.state.master_df is None
        assert ctrl.state.features_df is not None
        assert len(ctrl.state.features_df) == 16
        assert set(ctrl.state.features_df["Image"].unique()) == {"SampleA", "SampleB"}
        assert "Cellular_Neighborhood" in ctrl.state.features_df.columns
        sa_cn = ctrl.state.features_df.loc[
            ctrl.state.features_df["Image"] == "SampleA", "Cellular_Neighborhood"
        ]
        sb_cn = ctrl.state.features_df.loc[
            ctrl.state.features_df["Image"] == "SampleB", "Cellular_Neighborhood"
        ]
        assert sa_cn.notna().all() and (sa_cn != "Unassigned").all()
        assert (sb_cn.isna() | (sb_cn == "Unassigned")).all()
        assert "Cellular_Neighborhood" not in ctrl.state.current_mapped_df.columns
        assert "Cellular_Neighborhood" not in ctrl.state.resolved_dfs["SampleB"].columns
        assert (
            ctrl.state.resolved_dfs["SampleA"]["Cellular_Neighborhood"].tolist()
            == sa_cn.tolist()
        )
        unchanged_sb = merge_scoped_columns(
            sb_canvas_df,
            cn_res.updated_df,
            ["Cellular_Neighborhood"],
        )
        assert unchanged_sb is not None
        assert "Cellular_Neighborhood" not in unchanged_sb.columns

        # Interactions -> Graph Mode dynamically switches between (px) and (um)
        iw = ap.interactions_widget
        ap.set_scale_calibration(1.0, False)
        uncal_modes = [
            iw.combo_graph_mode.itemText(i)
            for i in range(iw.combo_graph_mode.count())
        ]
        assert any("(px)" in m for m in uncal_modes)
        assert not any("(\u00b5m)" in m for m in uncal_modes)

        ap.set_scale_calibration(0.5, True)
        cal_modes = [
            iw.combo_graph_mode.itemText(i)
            for i in range(iw.combo_graph_mode.count())
        ]
        assert any("(\u00b5m)" in m for m in cal_modes)
        assert not any("(px)" in m for m in cal_modes)
    finally:
        _close_controller(qapp, ctrl)
