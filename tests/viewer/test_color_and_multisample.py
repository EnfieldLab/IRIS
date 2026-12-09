"""Consolidated tests for ColorService, MultiSampleService, color persistence, and iris_masks autoload parity."""
from __future__ import annotations

import types
from pathlib import Path
from unittest.mock import MagicMock

import matplotlib.colors as mcolors
import napari
import numpy as np
import pandas as pd
import pytest
from napari.utils.colormaps import Colormap

from iris_viewer.app.controller import ViewerController
from iris_viewer.app.services.color_service import ColorService
from iris_viewer.app.services.image_service import ImageService
from iris_viewer.app.services.multi_sample_service import MultiSampleService, get_sample_sub_df
from iris_viewer.core.context import AppContext
from iris_viewer.core.layers import get_layer_base_name, get_layer_sample_name
from iris_viewer.core.state import ViewerAppState
from iris_viewer.engine.artifact_qc import (
    QC_CLASS_ARTIFACT,
    QC_CLASS_COLORS,
    QC_CLASS_IDS,
    QC_CLASS_NECROSIS,
)
from iris_viewer.engine.curation import FINAL_CURATED_MASK_NAME
from iris_viewer.io.loaders import discover_image_files
from iris_viewer.io.mask_store import (
    get_default_mask_root,
    save_exclusion_mask_for_sample,
    save_pipeline_mask_for_sample,
)
from iris_viewer.widgets.legend import ViewerLegendWidget

try:
    from napari.utils.colormaps import DirectLabelColormap
except ImportError:
    DirectLabelColormap = None

import tifffile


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


def test_state_color_persistence_roundtrip():
    """State should serialize and deserialize channel and celltype colors."""
    state = ViewerAppState()
    state.channel_colors = {"dapi": "#00ffff", "cd45": "#ff00ff"}
    state.celltype_colors = {"t cell": "#ff5500", "b cell": "#00aa55"}

    data = state.to_session_dict()
    assert "channel_colors" in data
    assert "celltype_colors" in data
    assert data["channel_colors"]["dapi"] == "#00ffff"
    assert data["celltype_colors"]["t cell"] == "#ff5500"

    restored = ViewerAppState.from_session_dict(data)
    assert restored.channel_colors["dapi"] == "#00ffff"
    assert restored.celltype_colors["t cell"] == "#ff5500"


def test_state_reset_sample_preserves_colors():
    """reset_sample_state should preserve channel_colors and celltype_colors."""
    state = ViewerAppState()
    state.channel_colors = {"ck": "#ffff00"}
    state.celltype_colors = {"tumor": "#e6194B"}
    state.persistent_settings = {"CK": {"colormap": "custom"}}

    state.reset_sample_state()
    assert state.channel_colors == {"ck": "#ffff00"}
    assert state.celltype_colors == {"tumor": "#e6194B"}
    assert "CK" in state.persistent_settings


def test_color_service_load_channel_colors(tmp_path: Path):
    """Loading CSV marker colors should update default_colors, state, and persistent_settings."""
    csv_file = tmp_path / "marker_colors.csv"
    csv_file.write_text("marker,color\nPanCK,#FF5733\nCD3,#33FF57\n", encoding="utf-8")

    state = ViewerAppState()
    state.markers = ["PanCK", "CD3"]

    ctx = types.SimpleNamespace(
        state=state,
        viewer=types.SimpleNamespace(layers=[]),
        control_widget=None,
        legend_widget=None,
    )

    default_colors: dict = {}
    celltype_colors: dict = {}
    svc = ColorService(ctx, default_colors, celltype_colors)

    svc.load_channel_colors(str(csv_file), show_dialog=False)

    # Verify updated in shared dict
    assert default_colors.get("panck") == "#ff5733"
    assert default_colors.get("PanCK") == "#ff5733"
    assert default_colors.get("cd3") == "#33ff57"

    # Verify updated in state
    assert state.channel_colors.get("panck") == "#ff5733"
    assert state.channel_colors.get("cd3") == "#33ff57"

    # Verify colormap created in persistent_settings
    assert "panck" in state.persistent_settings
    assert isinstance(state.persistent_settings["panck"]["colormap"], Colormap)


def test_color_service_load_celltype_colors(tmp_path: Path):
    """Loading CSV celltype colors should update celltype_colors and state."""
    csv_file = tmp_path / "celltype_colors.csv"
    csv_file.write_text("cell_type,color\nMacrophage,#800080\nEndothelial,#008080\n", encoding="utf-8")

    state = ViewerAppState()
    ctx = types.SimpleNamespace(
        state=state,
        viewer=types.SimpleNamespace(layers=[]),
        control_widget=None,
        legend_widget=None,
    )

    default_colors: dict = {}
    celltype_colors: dict = {}
    svc = ColorService(ctx, default_colors, celltype_colors)

    svc.load_celltype_colors(str(csv_file), show_dialog=False)

    assert celltype_colors.get("macrophage") == "#800080"
    assert celltype_colors.get("endothelial") == "#008080"
    assert state.celltype_colors.get("macrophage") == "#800080"


def test_multi_sample_service_marker_color_resolution():
    """MultiSampleService.get_marker_color should resolve case-insensitively with overrides."""
    state = ViewerAppState()
    ctx = types.SimpleNamespace(
        state=state,
        viewer=types.SimpleNamespace(layers=[]),
        legend_widget=None,
        control_widget=None,
    )

    svc = MultiSampleService(ctx)

    # Initially default color for DAPI
    assert svc.get_marker_color("DAPI").lower() == "#0000ff" or svc.get_marker_color("DAPI") == "blue"

    # Override via state
    state.channel_colors["dapi"] = "#00ffff"
    assert svc.get_marker_color("DAPI") == "#00ffff"
    assert svc.get_marker_color("dapi") == "#00ffff"
    assert svc.get_marker_color("Dapi") == "#00ffff"


def test_image_service_marker_color_resolution():
    """ImageService.get_marker_color should query multi_sample_svc and state."""
    state = ViewerAppState()
    ctx = types.SimpleNamespace(
        state=state,
        viewer=types.SimpleNamespace(layers=[]),
        legend_widget=None,
        control_widget=None,
    )
    multi_svc = MultiSampleService(ctx)
    ctx.multi_sample_svc = multi_svc

    img_svc = ImageService(ctx)

    # Override marker color
    state.channel_colors["cd45"] = "#ff0077"
    assert img_svc.get_marker_color("CD45") == "#ff0077"
    assert img_svc.get_marker_color("cd45") == "#ff0077"


def test_color_service_centralized_defaults_and_helpers():
    """ColorService should initialize with default marker colors when args are omitted."""
    state = ViewerAppState()
    ctx = types.SimpleNamespace(
        state=state,
        viewer=types.SimpleNamespace(layers=[]),
        legend_widget=None,
        control_widget=None,
    )
    svc = ColorService(ctx)
    assert "DAPI" in svc.default_colors
    assert svc.celltype_colors == {}

    # Resolves default marker color
    assert svc.get_marker_color("DAPI").lower() == "#0000ff" or svc.get_marker_color("DAPI") == "blue"

    # Resolves celltype color with fallback
    assert svc.get_celltype_color("UnknownType", fallback="#123456") == "#123456"
    svc.celltype_colors["tumor"] = "#ff0000"
    assert svc.get_celltype_color("Tumor") == "#ff0000"

    # Resolves colormap from hex
    cmap = svc.get_layer_colormap("#00ff00", "GFP")
    assert isinstance(cmap, Colormap)


def test_color_service_and_multi_sample_service_sync():
    """MultiSampleService should share color dictionary references with ColorService on ctx."""
    state = ViewerAppState()
    ctx = types.SimpleNamespace(
        state=state,
        viewer=types.SimpleNamespace(layers=[]),
        legend_widget=None,
        control_widget=None,
    )
    color_svc = ColorService(ctx)
    ctx.color_svc = color_svc

    multi_svc = MultiSampleService(ctx)
    ctx.multi_sample_svc = multi_svc

    # Check shared references
    assert multi_svc.DEFAULT_COLORS is color_svc.default_colors
    assert multi_svc.CELLTYPE_COLORS is color_svc.celltype_colors

    # Mutating via multi_svc mutates color_svc
    multi_svc.DEFAULT_COLORS["TEST_MARKER"] = "#aabbcc"
    assert color_svc.get_marker_color("TEST_MARKER") == "#aabbcc"
    assert multi_svc.get_marker_color("TEST_MARKER") == "#aabbcc"

    # ImageService uses color_svc via ctx
    img_svc = ImageService(ctx)
    assert img_svc.get_marker_color("TEST_MARKER") == "#aabbcc"



def test_get_sample_sub_df_ensures_canonical_pos_x_pos_y():
    """Verify get_sample_sub_df standardizes coordinates into Pos_X and Pos_Y."""
    df = pd.DataFrame({
        "Image": ["sample_a", "sample_a", "sample_b"],
        "Centroid_X": [12.5, 14.5, 99.0],
        "Centroid_Y": [22.0, 24.0, 99.0],
        "cell_type": ["B_cell", "T_cell", "Tumor"],
    })
    sub_df = get_sample_sub_df(df, "sample_a")
    assert len(sub_df) == 2
    assert "Pos_X" in sub_df.columns
    assert "Pos_Y" in sub_df.columns
    assert list(sub_df["Pos_X"]) == [12.5, 14.5]
    assert list(sub_df["Pos_Y"]) == [22.0, 24.0]


def test_get_sample_sub_df_tiered_sample_name_matching():
    """Verify get_sample_sub_df matches sample identifiers with stripped extensions or suffixes."""
    df = pd.DataFrame({
        "Image": ["TMA_Core_A1_image.tiff", "TMA_Core_A1_image.tiff", "TMA_Core_B2.tiff"],
        "Pos_X": [10.0, 20.0, 30.0],
        "Pos_Y": [15.0, 25.0, 35.0],
    })
    # Stripped match for TMA_Core_A1
    sub_a = get_sample_sub_df(df, "TMA_Core_A1")
    assert len(sub_a) == 2

    # Stripped match for TMA_Core_B2
    sub_b = get_sample_sub_df(df, "TMA_Core_B2")
    assert len(sub_b) == 1

    # Nonexistent sample returns empty DataFrame
    sub_c = get_sample_sub_df(df, "Nonexistent_Core")
    assert sub_c.empty


def _create_sample_switching_context(tmp_path: Path) -> AppContext:
    """Set up a test context with 2 distinct samples and annotation master_df."""
    viewer = napari.Viewer(show=False)
    state = ViewerAppState()
    legend_widget = ViewerLegendWidget(viewer)

    ctx = AppContext(
        viewer=viewer,
        state=state,
        legend_widget=legend_widget,
        added_legend_entries=set(),
        active_workers=[],
    )
    legend_widget.ctx = ctx

    # Mock ControlWidget
    cw = MagicMock()
    cw.combo_ref.currentText.return_value = "cell_type"
    cw.spin_scale.value.return_value = 1.0
    ctx.control_widget = cw

    # Services
    ms_svc = MultiSampleService(ctx)
    img_svc = ImageService(ctx)
    ctx.multi_sample_svc = ms_svc
    ctx.image_svc = img_svc

    # Sample A mask and df
    mask_a = np.zeros((100, 100), dtype=np.uint32)
    mask_a[10:20, 10:20] = 1
    mask_a[30:40, 30:40] = 2
    mask_a[50:60, 50:60] = 3

    # Sample B mask and df
    mask_b = np.zeros((100, 100), dtype=np.uint32)
    mask_b[15:25, 15:25] = 1
    mask_b[35:45, 35:45] = 2
    mask_b[55:65, 55:65] = 3

    master_df = pd.DataFrame({
        "Image": [
            "sample_A", "sample_A", "sample_A",
            "sample_B", "sample_B", "sample_B"
        ],
        "ObjectNumber": [1, 2, 3, 1, 2, 3],
        "cell_type": [
            "Tumor", "T cells", "B cells",
            "B cells", "Macrophage", "Epithelial"
        ],
        "Pos_X": [15, 35, 55, 20, 40, 60],
        "Pos_Y": [15, 35, 55, 20, 40, 60],
    })
    state.master_df = master_df

    ctx._sample_masks = {
        "sample_A": mask_a,
        "sample_B": mask_b,
    }

    return ctx


@pytest.fixture
def sample_switching_ctx(tmp_path, qapp):
    """Yield a sample-switching AppContext and close its headless Napari viewer on teardown."""
    ctx = _create_sample_switching_context(tmp_path)
    try:
        yield ctx
    finally:
        ctx.viewer.close()
        qapp.processEvents()


def test_multi_sample_service_single_sample_switch_synchronizes_phenotype_legends(
    sample_switching_ctx,
):
    """Verify switching between single samples correctly updates active cell phenotype legend rows."""
    ctx = sample_switching_ctx
    legend_widget = ctx.legend_widget
    ms_svc = ctx.multi_sample_svc

    # Step 1: Load Sample A
    sample_a = "sample_A"
    ctx.state.current_sample_name = sample_a
    ctx.state.masks_map[sample_a] = ctx._sample_masks[sample_a]
    ctx.state.sample_layers_map[sample_a] = []

    ms_svc.update_phenotypes_on_canvas()

    legend_names_a = [r.name for r in legend_widget.ref_ct_rows]
    assert sorted(legend_names_a) == ["B cells", "T cells", "Tumor"]
    assert any(r.name == "Centroids" for r in legend_widget.seg_rows)
    assert ctx.state.current_sample_name == "sample_A"

    # Step 2: Switch to Sample B
    sample_b = "sample_B"
    ctx.viewer.layers.clear()
    ctx.legend_widget.clear()
    ctx.added_legend_entries.clear()
    if hasattr(ctx, "multi_sample_svc") and hasattr(ctx.multi_sample_svc, "_added_master_legends"):
        ctx.multi_sample_svc._added_master_legends.clear()
    ctx.state.sample_layers_map.clear()
    ctx.state.reset_sample_state()
    ctx.state.current_sample_name = sample_b

    ctx.state.masks_map[sample_b] = ctx._sample_masks[sample_b]
    ctx.state.sample_layers_map[sample_b] = []

    ms_svc.update_phenotypes_on_canvas()

    legend_names_b = [r.name for r in legend_widget.ref_ct_rows]
    # ALL of sample_B's phenotypes MUST appear, including "B cells" which was also in Sample A
    assert sorted(legend_names_b) == ["B cells", "Epithelial", "Macrophage"]
    assert "T cells" not in legend_names_b
    assert "Tumor" not in legend_names_b
    assert any(r.name == "Centroids" for r in legend_widget.seg_rows)

    # Step 3: Switch back to Sample A
    ctx.viewer.layers.clear()
    ctx.legend_widget.clear()
    ctx.added_legend_entries.clear()
    if hasattr(ctx, "multi_sample_svc") and hasattr(ctx.multi_sample_svc, "_added_master_legends"):
        ctx.multi_sample_svc._added_master_legends.clear()
    ctx.state.sample_layers_map.clear()
    ctx.state.reset_sample_state()
    ctx.state.current_sample_name = sample_a

    ctx.state.masks_map[sample_a] = ctx._sample_masks[sample_a]
    ctx.state.sample_layers_map[sample_a] = []

    ms_svc.update_phenotypes_on_canvas()

    legend_names_a_again = [r.name for r in legend_widget.ref_ct_rows]
    assert sorted(legend_names_a_again) == ["B cells", "T cells", "Tumor"]
    assert "Macrophage" not in legend_names_a_again
    assert "Epithelial" not in legend_names_a_again


def test_multi_sample_service_legend_row_deduplication(sample_switching_ctx):
    """Verify adding the same phenotype row multiple times does not produce duplicates."""
    ctx = sample_switching_ctx
    legend_widget = ctx.legend_widget

    legend_widget.add_ref_ct_row(None, "B cells", "#FF0000")
    legend_widget.add_ref_ct_row(None, "B cells", "#FF0000")
    legend_widget.add_ref_ct_row(None, "B cells", "#00FF00")

    matching = [r for r in legend_widget.ref_ct_rows if r.name == "B cells"]
    assert len(matching) == 1
    assert matching[0].hex_color == "#00FF00"


def test_multi_sample_service_legend_clear_synchronizes_state(sample_switching_ctx):
    """Verify calling clear() on legend_widget resets rows and empties tracking sets."""
    ctx = sample_switching_ctx
    legend_widget = ctx.legend_widget
    ms_svc = ctx.multi_sample_svc

    legend_widget.add_ref_ct_row(None, "Plasma cells", "#123456")
    ms_svc._added_master_legends.add("Plasma cells")
    ctx.added_legend_entries.add("DAPI")

    assert len(legend_widget.ref_ct_rows) == 1
    assert "Plasma cells" in ms_svc._added_master_legends
    assert "DAPI" in ctx.added_legend_entries

    legend_widget.clear()

    assert len(legend_widget.ref_ct_rows) == 0
    assert len(ms_svc._added_master_legends) == 0
    assert len(ctx.added_legend_entries) == 0


@pytest.mark.slow_regression
def test_round10_multisample_iris_masks_autoload_parity(qapp, tmp_path):
    """Verify multi-sample iris_masks + companion _mask.tiff + exclusion auto-load parity."""
    cohort_dir = tmp_path / "tma_ome_cohort"
    cohort_dir.mkdir()
    mask_root = get_default_mask_root(cohort_dir)

    img_a = np.zeros((3, 80, 80), dtype=np.float32)
    img_a[0, 10:25, 10:25] = 900.0
    img_b = np.zeros((3, 80, 80), dtype=np.float32)
    img_b[0, 30:45, 30:45] = 950.0

    p_a = cohort_dir / "Sample_A.ome.tiff"
    p_b = cohort_dir / "Sample_B.ome.tiff"
    tifffile.imwrite(str(p_a), img_a, photometric="minisblack")
    tifffile.imwrite(str(p_b), img_b, photometric="minisblack")

    # Multi-pipeline masks + exclusion_mask.tiff under iris_masks/<sample>/ for both samples
    for sn, offset in (("Sample_A", 0), ("Sample_B", 20)):
        nuc_cp = np.zeros((80, 80), dtype=np.uint32)
        cyto_cp = np.zeros((80, 80), dtype=np.uint32)
        nuc_cp[10 + offset : 22 + offset, 10 + offset : 22 + offset] = 1
        cyto_cp[8 + offset : 24 + offset, 8 + offset : 24 + offset] = 1
        save_pipeline_mask_for_sample(mask_root, sn, "Cellpose_Pipe", nuc_cp, cyto_cp)

        nuc_sd = np.zeros((80, 80), dtype=np.uint32)
        cyto_sd = np.zeros((80, 80), dtype=np.uint32)
        nuc_sd[12 + offset : 24 + offset, 12 + offset : 24 + offset] = 1
        cyto_sd[10 + offset : 26 + offset, 10 + offset : 26 + offset] = 1
        save_pipeline_mask_for_sample(mask_root, sn, "StarDist_Pipe", nuc_sd, cyto_sd)

        nuc_cur = np.zeros((80, 80), dtype=np.uint32)
        cyto_cur = np.zeros((80, 80), dtype=np.uint32)
        nuc_cur[11 + offset : 23 + offset, 11 + offset : 23 + offset] = 1
        cyto_cur[9 + offset : 25 + offset, 9 + offset : 25 + offset] = 1
        save_pipeline_mask_for_sample(
            mask_root, sn, FINAL_CURATED_MASK_NAME, nuc_cur, cyto_cur
        )

        excl = np.zeros((80, 80), dtype=bool)
        excl[55:75, 55:75] = True
        cls_map = np.zeros((80, 80), dtype=np.uint8)
        cls_map[55:75, 55:75] = QC_CLASS_IDS[QC_CLASS_ARTIFACT]
        save_exclusion_mask_for_sample(mask_root, sn, excl, cls_map)

    # Sample_B ALSO has a distinct companion Sample_B_mask.tiff; Sample_A has NONE
    comp_b = np.zeros((80, 80), dtype=np.uint32)
    comp_b[5:15, 45:55] = 1
    tifffile.imwrite(str(cohort_dir / "Sample_B_mask.tiff"), comp_b, compression="zlib")

    # Verify discover_image_files parses .ome.tiff stems and skips *_mask.tiff
    discovered_imgs = discover_image_files(cohort_dir)
    assert discovered_imgs == {"Sample_A": p_a, "Sample_B": p_b}

    ctrl = ViewerController()
    try:
        ctrl.state.image_dir = cohort_dir
        ctrl.state.saved_masks_dir = mask_root
        ctrl.state.markers = ["DAPI", "PanCK", "CD8"]
        ctrl.state.file_map = {"Sample_A": p_a, "Sample_B": p_b}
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

        # Both Sample_A (without companion) and Sample_B (with companion) loaded all iris_masks
        expected_a = {"Cellpose_Pipe", "StarDist_Pipe", FINAL_CURATED_MASK_NAME}
        expected_b = expected_a | {"Saved Mask"}
        assert set(ctrl.state.batch_results["Sample_A"].keys()) == expected_a
        assert set(ctrl.state.batch_results["Sample_B"].keys()) == expected_b
        assert set(ctrl.state.masks_map.keys()) == {"Sample_A", "Sample_B"}
        assert set(ctrl.state.exclusion_masks.keys()) == {"Sample_A", "Sample_B"}
        assert FINAL_CURATED_MASK_NAME in ctrl.state.segmentation_results
        assert "Cellpose_Pipe" in ctrl.state.segmentation_results
        assert "StarDist_Pipe" in ctrl.state.segmentation_results

        # Verify per-pipeline nuclear/cyto layers and translucent white exclusion layers + grid align
        dapi_by_sample = {
            get_layer_sample_name(lyr): lyr
            for lyr in ctrl.viewer.layers
            if get_layer_base_name(lyr) == "DAPI"
        }
        assert set(dapi_by_sample.keys()) == {"Sample_A", "Sample_B"}
        t_a = tuple(float(v) for v in dapi_by_sample["Sample_A"].translate)
        t_b = tuple(float(v) for v in dapi_by_sample["Sample_B"].translate)
        assert any(abs(v) > 0.0 for v in t_b)
        assert t_a != t_b

        layer_by_name = {lyr.name: lyr for lyr in ctrl.viewer.layers}
        for sn, expected_pipes, expected_t in (
            ("Sample_A", expected_a, t_a),
            ("Sample_B", expected_b, t_b),
        ):
            for p_name in expected_pipes:
                nuc_name = f"{p_name} Nuclear Mask - {sn}"
                assert nuc_name in layer_by_name
                nuc_lyr = layer_by_name[nuc_name]
                assert tuple(float(v) for v in nuc_lyr.translate) == pytest.approx(expected_t)
                assert nuc_lyr.visible is (p_name == FINAL_CURATED_MASK_NAME)
                if p_name != "Saved Mask":
                    cyto_name = f"{p_name} Cyto Mask - {sn}"
                    assert cyto_name in layer_by_name
                    cyto_lyr = layer_by_name[cyto_name]
                    assert tuple(float(v) for v in cyto_lyr.translate) == pytest.approx(
                        expected_t
                    )
                    assert cyto_lyr.visible is (p_name == FINAL_CURATED_MASK_NAME)

            excl_name = f"Artifact Exclusion Mask - {sn}"
            assert excl_name in layer_by_name
            excl_lyr = layer_by_name[excl_name]
            assert tuple(float(v) for v in excl_lyr.translate) == pytest.approx(expected_t)
            assert excl_lyr.opacity == pytest.approx(0.45)
            assert excl_lyr.visible is True
            if DirectLabelColormap is not None:
                assert isinstance(excl_lyr.colormap, DirectLabelColormap)
                expected_red = list(mcolors.to_rgb(QC_CLASS_COLORS[QC_CLASS_ARTIFACT])) + [1.0]
                expected_amber = list(mcolors.to_rgb(QC_CLASS_COLORS[QC_CLASS_NECROSIS])) + [1.0]
                np.testing.assert_allclose(
                    excl_lyr.colormap.color_dict[QC_CLASS_IDS[QC_CLASS_ARTIFACT]],
                    expected_red,
                    atol=1e-4,
                )
                np.testing.assert_allclose(
                    excl_lyr.colormap.color_dict[QC_CLASS_IDS[QC_CLASS_NECROSIS]],
                    expected_amber,
                    atol=1e-4,
                )

        # Tier 1 & Tier 2 Legend registration (default #888888 grey swatches in Legend)
        tier1_names = {r.name: r.hex_color.upper() for r in ctrl.legend_widget.seg_rows}
        assert tier1_names.get("Artifact Exclusion Mask") == "#888888"
        assert tier1_names.get(f"{FINAL_CURATED_MASK_NAME} Nuclear Mask") == "#888888"
        assert tier1_names.get("Cellpose_Pipe Nuclear Mask") == "#888888"
        assert tier1_names.get("StarDist_Pipe Nuclear Mask") == "#888888"

        for sn in ("Sample_A", "Sample_B"):
            sg = ctrl.legend_widget.sample_group_widgets[sn]
            assert "Artifact Exclusion Mask" in sg.child_rows
            assert sg.child_rows["Artifact Exclusion Mask"].hex_color.upper() == "#888888"
            assert sg.child_rows[f"{FINAL_CURATED_MASK_NAME} Nuclear Mask"].hex_color.upper() == "#888888"
            assert sg.child_rows["Cellpose_Pipe Nuclear Mask"].hex_color.upper() == "#888888"
            assert sg.child_rows["StarDist_Pipe Nuclear Mask"].hex_color.upper() == "#888888"

        # DisagreementPanelWidget & FeaturePanelWidget populated and ready
        dp = ctrl.disagreement_panel
        qc_samples = [
            dp.combo_qc_sample.itemText(i) for i in range(dp.combo_qc_sample.count())
        ]
        assert set(qc_samples) == {"Sample_A", "Sample_B"}
        assert "Cellpose_Pipe" in dp._methods
        assert "StarDist_Pipe" in dp._methods

        fp = ctrl.feature_panel
        mask_sources = [
            fp.combo_active_mask.itemText(i) for i in range(fp.combo_active_mask.count())
        ]
        assert FINAL_CURATED_MASK_NAME in mask_sources
        assert "Cellpose_Pipe" in mask_sources
        assert "StarDist_Pipe" in mask_sources
    finally:
        _close_controller(ctrl, qapp)

