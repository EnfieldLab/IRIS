"""Consolidated tests for AppContext, layer metadata helpers, ViewerAppState, and session/preset persistence."""
from __future__ import annotations

import tempfile
import types
from pathlib import Path

import numpy as np
import pytest
import tifffile
from napari.utils.colormaps import Colormap
from qtpy.QtWidgets import QFileDialog, QMessageBox

from iris_viewer.app.controller import ViewerController
from iris_viewer.core.context import AppContext
from iris_viewer.core.layers import (
    get_layer_base_name,
    get_layer_metadata,
    get_layer_sample_name,
    get_layer_type,
)
from iris_viewer.core.state import ViewerAppState
from iris_viewer.widgets.segmentation_pipeline_builder import PipelineBuilderWidget


def _pump_until(qapp, predicate, timeout_s: float = 20.0) -> None:
    import time

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        qapp.processEvents()
        if predicate():
            return
        time.sleep(0.02)
    qapp.processEvents()
    assert predicate(), f"Timed out after {timeout_s}s waiting for condition"


def _close_controller(ctrl: ViewerController, qapp) -> None:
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


def test_app_context_initialization_defaults_and_dynamic_attributes():
    """Verify AppContext initializes with typed fields, proper defaults, and supports dynamic attributes."""
    state = ViewerAppState()
    ctx = AppContext(state=state)

    # Initial defaults
    assert ctx.state is state
    assert ctx.active_workers == []
    assert ctx.flagged_cells == []
    assert ctx.current_issue_idx == -1
    assert ctx.added_legend_entries == set()
    assert isinstance(ctx, types.SimpleNamespace)

    # Dynamic attribute attachment
    ctx.custom_field = "dynamic_property"
    assert hasattr(ctx, "custom_field")
    assert ctx.custom_field == "dynamic_property"


def test_app_context_active_workers_backward_compatibility_alias():
    """Verify AppContext._active_workers getter and setter alias keeps active_workers synchronized."""
    ctx = AppContext()

    # Append via alias
    dummy_worker_1 = object()
    ctx._active_workers.append(dummy_worker_1)
    assert dummy_worker_1 in ctx.active_workers
    assert ctx._active_workers == ctx.active_workers

    # Reassignment via alias
    new_worker_list = [object(), object()]
    ctx._active_workers = new_worker_list
    assert ctx.active_workers is new_worker_list
    assert len(ctx.active_workers) == 2


def test_get_layer_metadata_lookup_and_default_fallback():
    """Verify get_layer_metadata extracts values when present and returns default otherwise."""
    layer_with_meta = types.SimpleNamespace(
        name="PanCK [Sample_1]",
        metadata={"sample_name": "Sample_1", "marker": "PanCK"},
    )
    assert get_layer_metadata(layer_with_meta, "marker") == "PanCK"
    assert get_layer_metadata(layer_with_meta, "sample_name") == "Sample_1"
    assert get_layer_metadata(layer_with_meta, "nonexistent", default="fallback") == "fallback"

    layer_no_meta = types.SimpleNamespace(name="CD3", metadata=None)
    assert get_layer_metadata(layer_no_meta, "marker", default="none") == "none"


def test_get_layer_base_name_prefers_metadata_over_string_split():
    """Verify get_layer_base_name uses structured metadata first before falling back to string parsing."""
    # Marker metadata
    channel_layer = types.SimpleNamespace(
        name="PanCK [Sample_A]",
        metadata={"marker": "PanCK", "sample_name": "Sample_A"},
    )
    assert get_layer_base_name(channel_layer) == "PanCK"

    # Cell-type metadata
    pheno_layer = types.SimpleNamespace(
        name="Tumor [Sample_B]",
        metadata={"cell_type": "Tumor", "sample_name": "Sample_B"},
    )
    assert get_layer_base_name(pheno_layer) == "Tumor"

    # Legacy string splitting fallback
    legacy_layer = types.SimpleNamespace(name="CD8 [Sample_C]", metadata={})
    assert get_layer_base_name(legacy_layer) == "CD8"

    # Plain name without bracket
    plain_layer = types.SimpleNamespace(name="DAPI", metadata=None)
    assert get_layer_base_name(plain_layer) == "DAPI"


def test_get_layer_sample_name_prefers_metadata_over_brackets():
    """Verify get_layer_sample_name uses metadata before falling back to bracket parsing."""
    # Metadata presence
    layer = types.SimpleNamespace(
        name="CD4 [TMA_Core_1]",
        metadata={"sample_name": "TMA_Core_1"},
    )
    assert get_layer_sample_name(layer) == "TMA_Core_1"

    # String fallback
    legacy = types.SimpleNamespace(name="CD4 [TMA_Core_2]", metadata={})
    assert get_layer_sample_name(legacy) == "TMA_Core_2"

    # No sample in name
    no_sample = types.SimpleNamespace(name="Global Mask", metadata=None)
    assert get_layer_sample_name(no_sample) is None


def test_get_layer_type_identifies_semantic_roles_with_prefix_fallback():
    """Verify get_layer_type detects layer roles from metadata or name patterns."""
    # Explicit metadata
    channel_lyr = types.SimpleNamespace(name="CD3", metadata={"layer_type": "channel"})
    assert get_layer_type(channel_lyr) == "channel"

    pheno_lyr = types.SimpleNamespace(name="Stroma", metadata={"layer_type": "phenotype"})
    assert get_layer_type(pheno_lyr) == "phenotype"

    # Prefix fallbacks
    bounds_lyr = types.SimpleNamespace(name="Bounds - Core_1", metadata={})
    assert get_layer_type(bounds_lyr) == "bounds"

    centroids_lyr = types.SimpleNamespace(name="Centroids - Core_1", metadata={})
    assert get_layer_type(centroids_lyr) == "centroids"

    niches_lyr = types.SimpleNamespace(name="Niches - Core_1", metadata={})
    assert get_layer_type(niches_lyr) == "niches"

    mask_lyr = types.SimpleNamespace(name="Nuclear Mask", metadata={})
    assert get_layer_type(mask_lyr) == "segmentation"


def _make_populated_state() -> ViewerAppState:
    st = ViewerAppState()
    st.image_dir = Path("/some/dir")
    st.markers = ["DAPI", "CD45", "CK"]
    st.current_sample_name = "sample_01"
    nuc_cp = np.array([[0, 1, 2], [1, 2, 0]], dtype=np.uint32)
    cyto_cp = np.array([[1, 1, 2], [1, 2, 2]], dtype=np.uint32)
    nuc_sd = np.array([[0, 1, 0], [1, 0, 3]], dtype=np.uint32)
    st.segmentation_results = {
        "Cellpose": {"nuclear": nuc_cp, "cytoplasm": cyto_cp},
        "StarDist": {"nuclear": nuc_sd, "cytoplasm": None},
    }
    st.set_active_segmentation_method("Cellpose")
    st.raw_image = np.ones((3, 2, 3), dtype=np.float32)
    st.disagreement_heatmap = np.array([[0.0, 0.5, 0.8], [0.1, 0.4, 0.9]], dtype=np.float32)
    st.disagreement_report = {"flagged_regions": 2}
    st.preview_roi_bbox = (0, 0, 2, 3)
    st.persistent_settings = {"foo": "bar"}
    st.channel_colors = {"DAPI": "#0000FF"}
    st.celltype_colors = {"Tumor": "#FF0000"}
    return st


class TestSessionPersistence:

    def test_viewer_app_state_to_session_dict_fields(self):
        st = _make_populated_state()
        d = st.to_session_dict(disagreement_threshold=0.75)

        assert d["version"] == 3
        assert d["image_dir"] == str(Path("/some/dir"))
        assert d["markers"] == ["DAPI", "CD45", "CK"]
        assert d["current_sample_name"] == "sample_01"
        assert d["active_segmentation_method"] == "Cellpose"
        assert d["disagreement_threshold"] == pytest.approx(0.75)
        assert d["persistent_settings"] == {"foo": "bar"}
        assert d["channel_colors"] == {"DAPI": "#0000FF"}
        assert d["celltype_colors"] == {"Tumor": "#FF0000"}

    def test_viewer_app_state_active_method_roundtrip(self):
        st = _make_populated_state()
        d = st.to_session_dict()
        restored = ViewerAppState.from_session_dict(d)

        assert restored.active_segmentation_method == "Cellpose"
        assert restored.current_sample_name == "sample_01"

    def test_viewer_app_state_numpy_arrays_not_serialised(self):
        """Large numpy arrays and report objects must NOT end up in session JSON."""
        st = _make_populated_state()
        d = st.to_session_dict()

        for excluded in (
            "raw_image",
            "current_mask",
            "cytoplasm_mask",
            "segmentation_results",
            "disagreement_heatmap",
            "disagreement_report",
            "preview_roi_bbox",
        ):
            assert excluded not in d

    def test_viewer_app_state_save_and_load_roundtrip(self):
        st = _make_populated_state()

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "session.json"
            st.save_session(path, disagreement_threshold=0.6)

            assert path.is_file()

            restored, raw = ViewerAppState.load_session(path)
            assert restored.markers == ["DAPI", "CD45", "CK"]
            assert restored.active_segmentation_method == "Cellpose"
            assert raw["disagreement_threshold"] == pytest.approx(0.6)

    def test_viewer_app_state_load_with_missing_image_dir_does_not_raise(self):
        """Non-existent image_dir should not raise — it is a Path, not validated here."""
        data = {
            "version": 2,
            "image_dir": "/nonexistent/path",
            "markers": [],
            "current_sample_name": None,
            "active_segmentation_method": None,
            "persistent_settings": {},
        }
        restored = ViewerAppState.from_session_dict(data)
        assert restored.image_dir == Path("/nonexistent/path")
        assert restored.active_segmentation_method is None
        v1_restored = ViewerAppState.from_session_dict({**data, "version": 1})
        assert v1_restored.image_dir == Path("/nonexistent/path")

    def test_viewer_app_state_empty_state_session_roundtrip(self):
        st = ViewerAppState()
        d = st.to_session_dict()

        assert d["image_dir"] is None
        assert d["markers"] == []
        assert d["active_segmentation_method"] is None
        assert d["disagreement_threshold"] == pytest.approx(0.65)

        restored = ViewerAppState.from_session_dict(d)
        assert restored.markers == []
        assert restored.active_segmentation_method is None


class TestActiveMethodSelection:

    def test_legacy_consensus_attributes_removed(self):
        st = ViewerAppState()
        for legacy_attr in (
            "consensus_mask",
            "confidence_map",
            "per_cell_confidence",
            "cell_method_map",
            "manual_overrides",
            "override_history",
            "snapshot_override_state",
            "undo_override",
        ):
            assert not hasattr(st, legacy_attr)

    def test_set_and_get_active_segmentation_method(self):
        st = _make_populated_state()
        nuc, cyto = st.get_active_masks()
        np.testing.assert_array_equal(nuc, st.segmentation_results["Cellpose"]["nuclear"])
        np.testing.assert_array_equal(cyto, st.segmentation_results["Cellpose"]["cytoplasm"])
        assert st.current_mask is nuc
        assert st.cytoplasm_mask is cyto

        nuc_sd, cyto_sd = st.set_active_segmentation_method("StarDist")
        assert st.active_segmentation_method == "StarDist"
        np.testing.assert_array_equal(nuc_sd, st.segmentation_results["StarDist"]["nuclear"])
        assert cyto_sd is None
        assert st.current_mask is nuc_sd
        assert st.cytoplasm_mask is None

    def test_set_active_method_missing_or_none_clears_masks(self):
        st = _make_populated_state()
        nuc, cyto = st.set_active_segmentation_method("NonExistent")
        assert (nuc, cyto) == (None, None)
        assert st.active_segmentation_method is None
        assert st.current_mask is None
        assert st.cytoplasm_mask is None

        st.set_active_segmentation_method("Cellpose")
        nuc2, cyto2 = st.set_active_segmentation_method(None)
        assert (nuc2, cyto2) == (None, None)
        assert st.active_segmentation_method is None
        assert st.current_mask is None
        assert st.cytoplasm_mask is None

    def test_get_active_masks_falls_back_to_loaded_masks_when_no_active_method(self):
        st = ViewerAppState()
        loaded_nuc = np.array([[0, 1], [1, 0]], dtype=np.uint32)
        loaded_cyto = np.array([[1, 1], [1, 0]], dtype=np.uint32)
        st.current_mask = loaded_nuc
        st.cytoplasm_mask = loaded_cyto

        nuc, cyto = st.get_active_masks()
        assert nuc is loaded_nuc
        assert cyto is loaded_cyto


class TestStateReset:

    def test_viewer_app_state_reset_sample_state_clears_volatile(self):
        st = _make_populated_state()
        st.reset_sample_state()

        assert st.raw_image is None
        assert st.segmentation_results == {}
        assert st.segmentation_status == {}
        assert st.active_segmentation_method is None
        assert st.disagreement_report is None
        assert st.disagreement_heatmap is None
        assert st.preview_roi_bbox is None
        assert st.current_mask is None
        assert st.cytoplasm_mask is None
        assert st.features_df is None
        # Global configuration preserved
        assert st.image_dir == Path("/some/dir")
        assert st.markers == ["DAPI", "CD45", "CK"]
        assert st.channel_colors == {"DAPI": "#0000FF"}
        assert st.celltype_colors == {"Tumor": "#FF0000"}

    def test_viewer_app_state_reset_all_clears_everything(self):
        st = _make_populated_state()
        st.reset_all()

        assert st.image_dir is None
        assert st.markers == []
        assert st.current_sample_name is None
        assert st.active_segmentation_method is None
        assert st.disagreement_report is None
        assert st.disagreement_heatmap is None
        assert st.preview_roi_bbox is None

    def test_viewer_app_state_channel_contrast_limits_cleared_on_reset(self):
        st = ViewerAppState()
        st.channel_contrast_limits["DAPI"] = [0.0, 100.0]
        st.reset_sample_state()

        assert st.channel_contrast_limits == {}


@pytest.mark.slow_regression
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
