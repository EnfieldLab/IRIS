"""Round 15 test suite for Annular Union, Canvas Patch Grid, Guided Studio, and ES TMA Cohort.

Covers:
1. Annular non-overlapping cytoplasm + nuclear whole-cell mask union (100% centroid hit
   and single clean outer contour boundary).
2. Native IRIS Canvas Patch Grid across ``All Micro-Clusters``, ``Selected Cluster``, and
   ``Marker Split`` with real ``napari.Viewer(show=False)``, ``ViewerLegendWidget``,
   ``CanvasLegendOverlay``, whole-FOV contrast fidelity, shader parity, canvas tile
   selection -> Studio sync, live legend toggling, and full ``exit_grid()`` restoration.
3. Procedural 5-step guided Studio (hidden tab bar, 5 step buttons, Compact View toggle,
   Next buttons, collapsed Advanced drawers, concise labels) and full two-way sync with
   docked ``PhenotyperPanelWidget`` review controls.
4. Read-only integration on ``/Users/wwu/Documents/test`` (17-marker ES TMA channel list,
   marker & cell-type color spreadsheets, 3 cores from ``AOneCytoNoOverlap.xlsx``, lazy
   Dask slicing on ``(17, 14273, 2963)`` TIFF, annular ``(2, 14273, 2963)`` mask union,
   smart mask matching, all 3 Canvas Grid modes, and ``exit_grid()`` restoration).
"""
from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.colors as mcolors
import napari
import numpy as np
import pandas as pd
import pytest
import tifffile
from napari.utils.colormaps import Colormap
from qtpy.QtWidgets import QApplication, QComboBox, QLabel

from iris_viewer.app.services.color_service import ColorService
from iris_viewer.core.context import AppContext
from iris_viewer.core.state import ViewerAppState
from iris_viewer.widgets.canvas_legend import CanvasLegendOverlay
from iris_viewer.widgets.legend import ViewerLegendWidget
from iris_viewer.widgets.phenotyping.canvas_patch_grid import (
    GRID_MODE_ALL_CLUSTERS,
    GRID_MODE_MARKER_SPLIT,
    GRID_MODE_SELECTED_CLUSTER,
)
from iris_viewer.widgets.phenotyping.ensemble_inspector_widgets import (
    combine_whole_cell_mask,
    extract_patch_contour_polylines,
    resolve_patch_mask_and_target_id,
)
from iris_viewer.widgets.phenotyping.panel import PhenotyperPanelWidget
from iris_viewer.widgets.phenotyping.patch_gallery_widget import (
    ChannelRolesDialog,
    PriorMarkerMatrixDialog,
)

_TEST_COHORT_ROOT = Path("/Users/wwu/Documents/test")
_TEST_COHORT_XLSX = _TEST_COHORT_ROOT / "AOneCytoNoOverlap.xlsx"


@pytest.fixture(scope="session")
def qapp():
    """Ensure a QApplication instance is active for Qt tests."""
    return QApplication.instance() or QApplication([])


def _collect_canvas_legend_labels(canvas_legend: CanvasLegendOverlay) -> List[Tuple[str, str]]:
    """Extract ``(label_text, hex_color)`` rows currently rendered in CanvasLegendOverlay."""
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
            match = re.search(r"background-color:\s*(#[0-9a-fA-F]{6})", qss)
            hex_c = match.group(1).lower() if match else ""
            rows.append((name_w.text(), hex_c))
    return rows


def _colormap_endpoint_hex(cmap: Any) -> str:
    """Return lower-case hex color of a Napari colormap's high endpoint."""
    colors = getattr(cmap, "colors", None)
    if colors is not None and len(colors) > 0:
        rgb = np.clip(np.asarray(colors[-1][:3], dtype=float), 0.0, 1.0)
        return mcolors.to_hex(rgb).lower()
    return ""


def _build_synthetic_fov_cohort(
    tmp_path: Path,
    *,
    n_per_core: int = 36,
    seed: int = 2026,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, np.ndarray], Dict[str, Tuple[float, float]]]:
    """Create a 2-sample synthetic cohort with annular 2-plane masks and FOV contrast range."""
    rng = np.random.default_rng(seed)
    markers = ["DAPI", "CD3", "CD8", "CD20", "CK"]
    prior = pd.DataFrame(
        {
            "CD3": [1.0, 0.0, 0.0],
            "CD8": [1.0, 0.0, 0.0],
            "CD20": [0.0, 1.0, 0.0],
            "CK": [0.0, 0.0, 1.0],
        },
        index=pd.Index(["CD8+ T cells", "B cells", "Epithelial cells"], name="CellTypes"),
    )
    cts = list(prior.index)

    rows: List[Dict[str, Any]] = []
    images: Dict[str, np.ndarray] = {}

    for s_name in ("Sample_Alpha", "Sample_Beta"):
        img = rng.uniform(0.05, 0.30, size=(len(markers), 128, 128)).astype(np.float32)
        mask_2ch = np.zeros((2, 128, 128), dtype=np.int32)

        for obj_num in range(1, n_per_core + 1):
            ct = cts[(obj_num - 1) % len(cts)]
            sig = prior.loc[ct]
            slot = (obj_num - 1) % 9
            px = int(20 + (slot % 3) * 40)
            py = int(20 + (slot // 3) * 40)

            # Annular non-overlapping nuclear (ch0) + cytoplasm (ch1)
            mask_2ch[0, py - 3 : py + 3, px - 3 : px + 3] = obj_num
            mask_2ch[1, py - 6 : py + 6, px - 6 : px + 6] = obj_num
            mask_2ch[1, py - 3 : py + 3, px - 3 : px + 3] = 0

            # Slot 0 stays dim (tests zero local per-patch background amplification vs slot >= 1)
            scale = 0.08 if slot == 0 else 1.0
            img[0, py - 5 : py + 5, px - 5 : px + 5] = 28.0 * scale
            if sig["CD3"] == 1:
                img[1, py - 5 : py + 5, px - 5 : px + 5] = 24.0 * scale
            if sig["CD8"] == 1:
                img[2, py - 5 : py + 5, px - 5 : px + 5] = 22.0 * scale
            if sig["CD20"] == 1:
                img[3, py - 5 : py + 5, px - 5 : px + 5] = 25.0 * scale
            if sig["CK"] == 1:
                img[4, py - 5 : py + 5, px - 5 : px + 5] = 26.0 * scale

            rows.append(
                {
                    "ObjectNumber": obj_num,
                    "Image": s_name,
                    "Pos_X": float(px),
                    "Pos_Y": float(py),
                    "area": float(rng.uniform(90.0, 130.0)),
                    "perimeter": float(rng.uniform(34.0, 42.0)),
                    "major_axis_length": float(rng.uniform(11.0, 14.0)),
                    "minor_axis_length": float(rng.uniform(8.5, 11.0)),
                    "eccentricity": float(rng.uniform(0.25, 0.55)),
                    "DAPI_mean": float(rng.normal(28.0, 2.0)),
                    "CD3_mean": max(0.05, float(rng.normal(24.0 if sig["CD3"] == 1 else 0.4, 1.8))),
                    "CD8_mean": max(0.05, float(rng.normal(22.0 if sig["CD8"] == 1 else 0.4, 1.8))),
                    "CD20_mean": max(
                        0.05, float(rng.normal(25.0 if sig["CD20"] == 1 else 0.4, 1.8))
                    ),
                    "CK_mean": max(0.05, float(rng.normal(26.0 if sig["CK"] == 1 else 0.4, 1.8))),
                    "GROUP": ct,
                }
            )

        images[s_name] = img
        tifffile.imwrite(str(tmp_path / f"{s_name}_image.tiff"), img, photometric="minisblack")
        tifffile.imwrite(str(tmp_path / f"{s_name}_mask.tiff"), mask_2ch)

    alpha_img = images["Sample_Alpha"]
    fov_clims: Dict[str, Tuple[float, float]] = {}
    for idx, m in enumerate(markers):
        lo = float(np.percentile(alpha_img[idx], 1))
        hi = float(np.percentile(alpha_img[idx], 99.9))
        if lo >= hi:
            hi = lo + 1.0
        fov_clims[m] = (lo, hi)

    return pd.DataFrame(rows), prior, images, fov_clims


# ---------------------------------------------------------------------------
# 1. Annular Non-Overlapping Cytoplasm + Nuclear Whole-Cell Union
# ---------------------------------------------------------------------------


def test_round15_annular_cyto_nuclear_whole_cell_union():
    """Verify combine_whole_cell_mask fills hollow annular cytoplasm with nuclear core."""
    mask_2ch = np.zeros((2, 96, 96), dtype=np.int32)
    mask_2ch[0, 44:52, 44:52] = 25
    mask_2ch[1, 40:56, 40:56] = 25
    mask_2ch[1, 44:52, 44:52] = 0

    assert int(mask_2ch[1, 48, 48]) == 0
    assert int(mask_2ch[0, 48, 48]) == 25

    combined = combine_whole_cell_mask(mask_2ch)
    assert combined is not None
    assert combined.shape == (96, 96)
    assert int(combined[48, 48]) == 25
    assert bool((combined[40:56, 40:56] == 25).all())
    assert int((combined > 0).sum()) == 16 * 16

    # (H, W, 2) orientation also produces the exact same solid 16x16 cell
    combined_hwc = combine_whole_cell_mask(np.moveaxis(mask_2ch, 0, -1))
    assert combined_hwc is not None
    assert np.array_equal(combined, combined_hwc)

    # Centroid lookup hits 100% directly on ID 25 and extracts one clean outer boundary
    sub_mask, target_id, _crop = resolve_patch_mask_and_target_id(
        mask_2ch,
        pos_x=48.0,
        pos_y=48.0,
        radius=20,
        h=96,
        w=96,
    )
    assert target_id == 25
    tgt_polys, nb_polys = extract_patch_contour_polylines(sub_mask, target_id)
    assert len(tgt_polys) == 1
    assert nb_polys == []


# ---------------------------------------------------------------------------
# 2. Native IRIS Canvas Patch Grid, Legend Parity & Shader Fidelity
# ---------------------------------------------------------------------------


def test_round15_canvas_patch_grid_modes_legend_parity_and_shader_fidelity(qapp, tmp_path):
    """Verify All Micro-Clusters, Selected Cluster, Marker Split, Legend, Shader, and Exit."""
    df_cohort, prior, images, fov_clims = _build_synthetic_fov_cohort(tmp_path)
    markers = ["DAPI", "CD3", "CD8", "CD20", "CK"]
    custom_hex = {
        "DAPI": "#2979ff",
        "CD3": "#00e5ff",
        "CD8": "#ffd54f",
        "CD20": "#ff6d00",
        "CK": "#e53935",
    }

    viewer = napari.Viewer(show=False)
    state = ViewerAppState()
    state.features_df = df_cohort
    state.master_df = df_cohort.copy()
    state.current_mapped_df = df_cohort.copy()
    state.markers = list(markers)
    state.current_sample_name = "Sample_Alpha"
    state.channel_colors = dict(custom_hex)
    state.channel_contrast_limits = {m: list(fov_clims[m]) for m in markers}

    lw = ViewerLegendWidget(viewer)
    overlay = CanvasLegendOverlay(viewer)
    overlay.set_visible(True)
    combo_ref = QComboBox()
    combo_ref.addItems(["GROUP"])
    cw = SimpleNamespace(combo_ref=combo_ref, custom_legend=overlay)
    ctx = AppContext(viewer=viewer, state=state, control_widget=cw, legend_widget=lw)
    lw.ctx = ctx

    orig_slide_layers: Dict[str, Any] = {}
    alpha_img = images["Sample_Alpha"]
    for ch_i, m in enumerate(markers):
        rgb = list(mcolors.to_rgb(custom_hex[m]))
        cmap = Colormap(np.array([[0, 0, 0, 0], rgb + [1.0]], dtype=np.float32), name=f"slide_{m}")
        lyr = viewer.add_image(
            alpha_img[ch_i],
            name=m,
            colormap=cmap,
            contrast_limits=list(fov_clims[m]),
            blending="additive",
            visible=(m in ("DAPI", "CD3")),
            metadata={"sample_name": "Sample_Alpha", "marker": m, "layer_type": "channel"},
        )
        orig_slide_layers[m] = lyr
        lw.add_channel_row(lyr, m, custom_hex[m])

    orig_center = (52.0, 58.0)
    orig_zoom = 1.85
    viewer.camera.center = orig_center
    viewer.camera.zoom = orig_zoom
    qapp.processEvents()

    panel = PhenotyperPanelWidget(ctx=ctx)
    panel.set_data(df=df_cohort, markers=markers)
    studio = panel.open_ensemble_studio_dialog(stage_index=0)
    studio._patch_provider.set_default_channel_names(markers)
    studio._patch_provider.set_external_folder(str(tmp_path))

    try:
        studio.prior_widget.set_prior(prior, all_markers=list(prior.columns))
        studio.spin_min_seeds.setValue(10)
        studio._on_run_stage1_clicked()
        qapp.processEvents()

        studio.chk_outer_cv.setChecked(False)
        studio._on_run_stage2_clicked()
        qapp.processEvents()

        studio.spin_agree_thresh.setValue(0.85)
        studio.spin_top2_margin.setValue(0.95)
        studio.chk_unanimous_relief.setChecked(False)
        studio._on_run_stage3_clicked()
        qapp.processEvents()

        studio.show_stage_tab(3)
        studio.combo_queue_mode.setCurrentText("Micro-Cluster Batches")
        studio.combo_review_status.setCurrentText("Pending LOW")
        qapp.processEvents()
        assert studio.table_review_queue.rowCount() >= 2

        # 1. Project "All Micro-Clusters"
        assert studio.show_on_iris_canvas(GRID_MODE_ALL_CLUSTERS) is True
        qapp.processEvents()

        ctrl = studio.canvas_grid_ctrl
        assert ctrl.is_active is True
        assert ctrl.active_mode == GRID_MODE_ALL_CLUSTERS
        assert viewer.grid.enabled is False
        assert len(ctrl.tiles) >= 2

        # Shader fidelity & whole-FOV contrast limits (synced from active slide limits)
        expected_all_clims = fov_clims
        for m in studio.stage1_res.phenotyping_markers:
            p_lyr = ctrl._channel_layers[m]
            assert p_lyr.blending == "additive"
            assert float(p_lyr.gamma) == pytest.approx(1.0)
            assert str(p_lyr.interpolation2d) == "nearest"
            assert list(p_lyr.contrast_limits) == pytest.approx(
                list(expected_all_clims[m]), abs=1e-4
            )
            assert _colormap_endpoint_hex(p_lyr.colormap) == custom_hex[m]

        # Verify a dim/background cell tile is NOT locally stretched up to the FOV maximum
        dim_tile = next(
            (t for t in ctrl.tiles if t["pos_x"] == pytest.approx(20.0) and t["pos_y"] == pytest.approx(20.0)),
            None,
        )
        if dim_tile is not None:
            y0, x0, y1, x1 = dim_tile["bbox"]
            cd3_patch = np.asarray(ctrl._channel_layers["CD3"].data)[y0:y1, x0:x1]
            # Check center 11x11 target cell region (neighbor slot 3 at 40px overlaps 91x91 edge)
            assert float(np.max(cd3_patch[40:51, 40:51])) < 5.0

        # Patch Grid utility layers present, but skipped in CanvasLegendOverlay
        layer_names = [lyr.name for lyr in viewer.layers]
        assert "Patch Grid - Neighbor Contours" in layer_names
        assert "Patch Grid - Target Contours" in layer_names
        assert "Patch Grid - Tile Frames" in layer_names
        legend_entries = _collect_canvas_legend_labels(overlay)
        assert legend_entries
        assert not any(lbl.startswith("Patch Grid - ") for lbl, _ in legend_entries)

        # Live ViewerLegendWidget toggle updates projected canvas layer + CanvasLegendOverlay
        cd20_row = lw._channel_row_mirrors["CD20"][0]
        assert ctrl._channel_layers["CD20"].visible is False
        cd20_row.checkbox.click()
        qapp.processEvents()
        assert ctrl._channel_layers["CD20"].visible is True
        legend_after_on = [lbl for lbl, _ in _collect_canvas_legend_labels(overlay)]
        assert "CD20" in legend_after_on

        # Simulate clicking tile 1 on canvas -> tileSelected -> selects cluster in Studio
        tile_hits: List[Dict[str, Any]] = []
        ctrl.tileSelected.connect(tile_hits.append)
        tile1 = ctrl.tiles[1]
        ty0, tx0, ty1, tx1 = tile1["bbox"]
        picked = ctrl.select_tile_at(0.5 * (ty0 + ty1), 0.5 * (tx0 + tx1))
        qapp.processEvents()
        assert picked is not None
        assert len(tile_hits) >= 1
        assert tile_hits[-1]["tile_index"] == 1
        assert studio.table_review_queue.currentRow() == 1
        target_cluster_id = tile1["row"]["_studio_cluster_id"]
        assert target_cluster_id in studio.lbl_adjudication_target.text()

        # 2. Project "Selected Cluster" (filter to Sample_Alpha so FOV matches active slide)
        studio.combo_review_sample.setCurrentText("Sample_Alpha")
        qapp.processEvents()
        assert studio.table_review_queue.rowCount() >= 1
        alpha_cluster_id = studio._displayed_clusters[0].cluster_id
        assert studio.show_on_iris_canvas(GRID_MODE_SELECTED_CLUSTER) is True
        qapp.processEvents()
        assert ctrl.active_mode == GRID_MODE_SELECTED_CLUSTER
        assert viewer.grid.enabled is False
        assert len(ctrl.tiles) >= 1
        assert all(t["row"]["_studio_cluster_id"] == alpha_cluster_id for t in ctrl.tiles)
        for m in studio.stage1_res.phenotyping_markers:
            assert list(ctrl._channel_layers[m].contrast_limits) == pytest.approx(
                list(fov_clims[m]), abs=1e-4
            )

        # 3. Project "Marker Split" (Composite tile 0 + individual marker tiles + contours)
        assert studio.show_on_iris_canvas(GRID_MODE_MARKER_SPLIT) is True
        qapp.processEvents()
        assert ctrl.active_mode == GRID_MODE_MARKER_SPLIT
        assert viewer.grid.enabled is False
        split_tiles = ctrl.tiles
        assert split_tiles[0]["tile_type"] == "composite"
        assert split_tiles[0]["label"] == "Composite"
        expected_split_markers = list(studio.stage1_res.phenotyping_markers)
        assert [t["label"] for t in split_tiles[1:]] == expected_split_markers
        assert all(t["tile_type"] == "channel_split" for t in split_tiles[1:])

        for m in expected_split_markers:
            s_name = f"Patch Grid - Split {m}"
            assert s_name in [lyr.name for lyr in viewer.layers]
            s_lyr = ctrl._split_layers[m]
            assert list(s_lyr.contrast_limits) == pytest.approx(list(fov_clims[m]), abs=1e-4)
            assert s_lyr.blending == "additive"
            assert float(s_lyr.gamma) == pytest.approx(1.0)
            assert str(s_lyr.interpolation2d) == "nearest"
            assert _colormap_endpoint_hex(s_lyr.colormap) == custom_hex[m]

        assert len(ctrl._target_contour_layer.data) >= 1
        split_legend = [lbl for lbl, _ in _collect_canvas_legend_labels(overlay)]
        assert not any(lbl.startswith("Patch Grid - ") for lbl in split_legend)

        # 4. Exit Grid restores original slide layers, legend bindings, and camera intact
        assert studio.exit_iris_canvas_grid() is True
        qapp.processEvents()
        assert ctrl.is_active is False
        assert not any(lyr.name.startswith("Patch Grid - ") for lyr in viewer.layers)
        assert set(viewer.layers) == set(orig_slide_layers.values())
        assert orig_slide_layers["DAPI"].visible is True
        assert orig_slide_layers["CD3"].visible is True
        assert orig_slide_layers["CD8"].visible is False
        assert orig_slide_layers["CD20"].visible is False
        assert orig_slide_layers["CK"].visible is False

        # Legend rows rebound cleanly to original slide layers
        cd8_row = lw._channel_row_mirrors["CD8"][0]
        assert cd8_row._bound_layer is orig_slide_layers["CD8"]
        cd8_row.checkbox.click()
        qapp.processEvents()
        assert orig_slide_layers["CD8"].visible is True
        cd8_row.checkbox.click()
        qapp.processEvents()
        assert orig_slide_layers["CD8"].visible is False

        assert tuple(float(v) for v in viewer.camera.center[-2:]) == pytest.approx(
            orig_center, abs=1e-3
        )
        assert float(viewer.camera.zoom) == pytest.approx(orig_zoom, abs=1e-3)
    finally:
        studio.close()
        panel.close()
        viewer.close()
        qapp.processEvents()


# ---------------------------------------------------------------------------
# 3. Procedural 5-Step Guided Studio, Collapsed Drawers, Labels & Docked Sync
# ---------------------------------------------------------------------------


def test_round15_guided_5step_studio_collapsed_drawers_labels_and_docked_sync(qapp, tmp_path):
    """Verify 5-step stepper, Compact View, collapsed Advanced drawers, labels, and dock sync."""
    df_cohort, prior, _images, _clims = _build_synthetic_fov_cohort(tmp_path)
    markers = ["DAPI", "CD3", "CD8", "CD20", "CK"]

    viewer = napari.Viewer(show=False)
    state = ViewerAppState()
    state.features_df = df_cohort
    state.master_df = df_cohort.copy()
    state.current_mapped_df = df_cohort.copy()
    state.markers = list(markers)
    state.current_sample_name = "Sample_Alpha"
    combo_ref = QComboBox()
    combo_ref.addItems(["GROUP"])
    ctx = AppContext(
        viewer=viewer,
        state=state,
        control_widget=SimpleNamespace(combo_ref=combo_ref),
    )

    panel = PhenotyperPanelWidget(ctx=ctx)
    panel.set_data(df=df_cohort, markers=markers)
    panel.btn_nav_hitl_ensemble.click()
    studio = panel.open_ensemble_studio_dialog(stage_index=0)
    studio._patch_provider.set_default_channel_names(markers)
    studio._patch_provider.set_external_folder(str(tmp_path))
    studio.show()
    qapp.processEvents()

    roles_dlg: Optional[ChannelRolesDialog] = None
    pm_dlg: Optional[PriorMarkerMatrixDialog] = None
    try:
        # Procedural 5-step stepper + hidden QTabBar + Compact View
        assert len(studio.step_buttons) == 5
        assert [b.text() for b in studio.step_buttons] == [
            "1. Select Cells",
            "2. Train Models",
            "3. Consensus",
            "4. Review",
            "5. Export",
        ]
        assert studio.tabs.tabBar() is not None
        assert studio.tabs.tabBar().isVisible() is False

        assert studio.btn_compact_view.text() == "Compact View"
        studio.btn_compact_view.setChecked(True)
        qapp.processEvents()
        assert studio.width() <= 720
        studio.btn_compact_view.setChecked(False)
        qapp.processEvents()
        assert studio.width() >= 1200

        # Next buttons advance through steps 0 -> 1 -> 2 -> 3 -> 4
        studio.btn_next_to_stage2.click()
        assert studio.tabs.currentIndex() == 1
        studio.btn_next_to_stage3.click()
        assert studio.tabs.currentIndex() == 2
        studio.btn_next_to_stage4.click()
        assert studio.tabs.currentIndex() == 3
        studio.btn_next_to_stage5.click()
        assert studio.tabs.currentIndex() == 4
        studio.step_buttons[0].click()
        assert studio.tabs.currentIndex() == 0

        # Collapsed Advanced drawers stay hidden until toggled
        for toggle_btn, container in (
            (studio.btn_adv_cal_toggle, studio.adv_cal_container),
            (studio.btn_adv_stage2_toggle, studio.adv_stage2_container),
            (studio.btn_adv_gate_toggle, studio.adv_gate_container),
        ):
            assert toggle_btn.isChecked() is False
            assert container.isVisible() is False
            assert "Advanced" in toggle_btn.text()

        studio.show_stage_tab(0)
        studio.btn_adv_cal_toggle.click()
        qapp.processEvents()
        assert studio.adv_cal_container.isVisible() is True

        studio.show_stage_tab(1)
        studio.btn_adv_stage2_toggle.click()
        qapp.processEvents()
        assert studio.adv_stage2_container.isVisible() is True

        studio.show_stage_tab(2)
        studio.btn_adv_gate_toggle.click()
        qapp.processEvents()
        assert studio.adv_gate_container.isVisible() is True

        # Concise button labels across Studio, pop-ups, and docked panel
        roles_dlg = studio._on_open_channel_roles_dialog()
        pm_dlg = studio._on_open_prior_matrix_dialog()
        qapp.processEvents()
        assert roles_dlg.btn_apply_close.text() == "Close"
        assert pm_dlg.btn_apply_close.text() == "Close"
        roles_dlg.close()
        pm_dlg.close()

        assert studio.btn_run_stage1.text() == "Select Cells"
        assert studio.btn_run_stage2.text() == "Train Models"
        assert studio.btn_run_stage3.text() == "Run Consensus"
        assert studio.btn_accept_candidate.text() == "Accept"
        assert studio.btn_assign_runner_up.text() == "Runner-Up"
        assert studio.btn_mark_unassigned.text() == "Unassigned"
        assert studio.btn_apply_review_label.text() == "Assign"
        assert studio.btn_run_al_retrain.text() == "Retrain"
        assert "Retrain (" in studio.btn_retrain_drawer_toggle.text()
        assert studio.btn_header_apply.text() == "Apply to IRIS"
        assert studio.btn_tab3_apply.text() == "Apply to IRIS"
        assert studio.btn_apply_final.text() == "Apply to IRIS"
        assert studio.btn_popout_roles.text() == "\u2922 Expand"
        assert studio.btn_popout_quant_profile.text() == "\u2922 Expand"
        assert studio.prior_widget.btn_popout_matrix.text() == "\u2922 Expand"

        assert panel.btn_dock_accept.text() == "Accept"
        assert panel.btn_dock_runner_up.text() == "Runner-Up"
        assert panel.btn_dock_unassigned.text() == "Unassigned"
        assert panel.btn_dock_assign.text() == "Assign"
        assert panel.btn_dock_retrain.text() == "Retrain"

        # Run Stages 1-3 -> sync review queue to docked PhenotyperPanelWidget
        studio.show_stage_tab(0)
        studio.prior_widget.set_prior(prior, all_markers=list(prior.columns))
        studio.spin_min_seeds.setValue(10)
        studio._on_run_stage1_clicked()
        qapp.processEvents()

        studio.chk_outer_cv.setChecked(False)
        studio._on_run_stage2_clicked()
        qapp.processEvents()

        studio.spin_agree_thresh.setValue(0.85)
        studio.spin_top2_margin.setValue(0.95)
        studio.chk_unanimous_relief.setChecked(False)
        studio._on_run_stage3_clicked()
        qapp.processEvents()

        studio.show_stage_tab(3)
        studio.combo_queue_mode.setCurrentText("Individual Cells")
        studio.combo_review_status.setCurrentText("Pending LOW")
        qapp.processEvents()
        assert studio.table_review_queue.rowCount() >= 8

        # Docked Canvas Grid sync: Show on Canvas -> Mode switch -> Exit Grid
        assert [
            panel.combo_dock_grid_mode.itemText(i)
            for i in range(panel.combo_dock_grid_mode.count())
        ] == [GRID_MODE_SELECTED_CLUSTER, GRID_MODE_MARKER_SPLIT]
        panel.combo_dock_grid_mode.setCurrentText(GRID_MODE_MARKER_SPLIT)
        panel.btn_dock_show_grid.click()
        qapp.processEvents()
        assert studio.canvas_grid_ctrl.is_active is True
        assert studio.canvas_grid_ctrl.active_mode == GRID_MODE_MARKER_SPLIT
        assert panel.btn_dock_exit_grid.isEnabled() is True

        panel.combo_dock_grid_mode.setCurrentText(GRID_MODE_SELECTED_CLUSTER)
        qapp.processEvents()
        assert studio.combo_canvas_grid_mode.currentText() == GRID_MODE_SELECTED_CLUSTER
        assert studio.canvas_grid_ctrl.active_mode == GRID_MODE_SELECTED_CLUSTER

        panel.btn_dock_exit_grid.click()
        qapp.processEvents()
        assert studio.canvas_grid_ctrl.is_active is False
        assert panel.btn_dock_exit_grid.isEnabled() is False

        # Docked Prev / Next navigation syncs Studio queue row & target label
        assert studio.table_review_queue.currentRow() == 0
        panel.btn_dock_next.click()
        qapp.processEvents()
        assert studio.table_review_queue.currentRow() == 1
        panel.btn_dock_prev.click()
        qapp.processEvents()
        assert studio.table_review_queue.currentRow() == 0

        def _active_cid() -> int:
            idx = studio._selected_df_indices()[0]
            return int(studio.df_working.at[idx, "cell_id"])

        # Docked adjudication buttons update studio.df_working & refresh review state
        cid_acc = _active_cid()
        cand_acc = str(
            studio.df_working.loc[studio.df_working["cell_id"] == cid_acc, "candidate_label"].iloc[0]
        )
        panel.btn_dock_accept.click()
        qapp.processEvents()
        row_acc = studio.df_working[studio.df_working["cell_id"] == cid_acc].iloc[0]
        assert row_acc["review_status"] == "reviewed"
        assert row_acc["confidence_level"] == "HUMAN_VERIFIED"
        assert row_acc["human_label"] == cand_acc
        assert row_acc["final_phenotype"] == cand_acc

        cid_ru = _active_cid()
        ru_exp = studio._extract_runner_up(
            studio.df_working[studio.df_working["cell_id"] == cid_ru].iloc[0]
        )
        panel.btn_dock_runner_up.click()
        qapp.processEvents()
        row_ru = studio.df_working[studio.df_working["cell_id"] == cid_ru].iloc[0]
        assert row_ru["review_status"] == "reviewed"
        assert row_ru["human_label"] == ru_exp
        assert row_ru["final_phenotype"] == ru_exp

        cid_un = _active_cid()
        panel.btn_dock_unassigned.click()
        qapp.processEvents()
        row_un = studio.df_working[studio.df_working["cell_id"] == cid_un].iloc[0]
        assert row_un["review_status"] == "reviewed"
        assert row_un["confidence_level"] == "VERIFIED_UNASSIGNED"
        assert row_un["human_label"] == "Unassigned"

        cid_cust = _active_cid()
        panel.combo_dock_phenotype.setEditText("Docked_Novel_Subset")
        panel.btn_dock_assign.click()
        qapp.processEvents()
        row_cust = studio.df_working[studio.df_working["cell_id"] == cid_cust].iloc[0]
        assert row_cust["review_status"] == "reviewed"
        assert row_cust["confidence_level"] == "HUMAN_VERIFIED"
        assert row_cust["human_label"] == "Docked_Novel_Subset"
        assert "Verified: 4" in panel.lbl_hitl_queue_summary.text()

        # Docked Retrain updates Studio review_round & docked summary
        panel.btn_dock_retrain.click()
        qapp.processEvents()
        assert studio.review_round == 1
        assert "Round 1 |" in panel.lbl_hitl_queue_summary.text()
    finally:
        if roles_dlg is not None:
            roles_dlg.close()
        if pm_dlg is not None:
            pm_dlg.close()
        studio.close()
        panel.close()
        viewer.close()
        qapp.processEvents()


# ---------------------------------------------------------------------------
# 4. Real Read-Only /Users/wwu/Documents/test Cohort Integration
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not _TEST_COHORT_XLSX.exists(),
    reason="Real ES TMA cohort (/Users/wwu/Documents/test/AOneCytoNoOverlap.xlsx) not present",
)
def test_round15_real_es_tma_cohort_lazy_dask_annular_and_canvas_grid(qapp):
    """Verify real ES TMA 3-core cohort with lazy Dask slicing, annular union & Canvas Grid."""
    ch_df = pd.read_excel(_TEST_COHORT_ROOT / "ES_TMA_BlockA_ChannelList.xlsx")
    markers = [str(m).strip() for m in ch_df["markers"].tolist() if str(m).strip()]
    assert len(markers) == 17

    cores = ["A1_r1c3_ALL_NM", "A1_r1c4_ALL_NM", "A1_r1c5_ALL_NM"]
    df_all = pd.read_excel(_TEST_COHORT_XLSX)
    df_sub = df_all[df_all["file"].isin(cores)].copy().reset_index(drop=True)
    assert set(df_sub["file"].unique()) == set(cores)
    assert len(df_sub) > 1000

    viewer = napari.Viewer(show=False)
    state = ViewerAppState()
    state.features_df = df_sub
    state.master_df = df_sub.copy()
    state.current_mapped_df = df_sub.copy()
    state.markers = list(markers)
    state.current_sample_name = "A1_r1c5_ALL_NM"

    lw = ViewerLegendWidget(viewer)
    overlay = CanvasLegendOverlay(viewer)
    overlay.set_visible(True)
    combo_ref = QComboBox()
    combo_ref.addItems(["GROUP"])
    cw = SimpleNamespace(combo_ref=combo_ref, custom_legend=overlay)
    ctx = AppContext(viewer=viewer, state=state, control_widget=cw, legend_widget=lw)
    lw.ctx = ctx

    color_svc = ColorService(ctx)
    ctx.color_svc = color_svc
    color_svc.load_channel_colors(
        str(_TEST_COHORT_ROOT / "ES_TMA_Marker_Color.xlsx"), show_dialog=False
    )
    color_svc.load_celltype_colors(
        str(_TEST_COHORT_ROOT / "ES_TMA_CellType_Color.xlsx"), show_dialog=False
    )
    assert str(color_svc.get_marker_color("CD3")).lower() == "#90caf9"
    assert str(color_svc.get_marker_color("CD8")).lower() == "#4caf50"
    assert str(color_svc.get_marker_color("CD20")).lower() == "#30ced8"
    assert len(color_svc.celltype_colors) >= 14

    panel = PhenotyperPanelWidget(ctx=ctx)
    panel.set_data(df=df_sub, markers=markers)
    studio = panel.open_ensemble_studio_dialog(stage_index=0)
    img_folder = _TEST_COHORT_ROOT / "A1_OnetoManyCytoNooverlap"
    studio._patch_provider.set_default_channel_names(markers)
    studio._patch_provider.set_external_folder(str(img_folder))

    try:
        # 1. Verify smart mask matching and lazy Dask slicing on (17, 14273, 2963) + annular (2, 14273, 2963)
        for core in cores:
            m_path = studio._patch_provider._select_mask_path(core)
            assert m_path is not None and m_path.name == f"{core}_mask.tiff"

        fov_c5 = studio._patch_provider.resolve_fov("A1_r1c5_ALL_NM")
        assert fov_c5 is not None
        img_chw, mask_2d, resolved_ch = fov_c5
        assert hasattr(img_chw, "compute")
        assert tuple(img_chw.shape) == (17, 14273, 2963)
        assert mask_2d is not None and tuple(mask_2d.shape) == (14273, 2963)
        assert resolved_ch == markers

        c5_row0 = df_sub[df_sub["file"] == "A1_r1c5_ALL_NM"].iloc[0]
        px0 = int(round(float(c5_row0["voron_x"])))
        py0 = int(round(float(c5_row0["voron_y"])))
        assert int(mask_2d[py0, px0]) > 0

        bundle = studio._patch_provider.extract_patch_bundle(
            "A1_r1c5_ALL_NM",
            float(c5_row0["voron_x"]),
            float(c5_row0["voron_y"]),
            radius=45,
            channel_names_hint=markers,
        )
        assert bundle is not None
        assert bundle["patch_chw"].shape == (17, 91, 91)
        assert bundle["target_id"] > 0
        assert len(bundle["target_polylines"]) >= 1

        fov_clims = studio._patch_provider.resolve_fov_contrast_limits("A1_r1c5_ALL_NM", markers)
        assert set(fov_clims.keys()) == set(markers)

        # Register representative slide layers with ES TMA colors & exact FOV contrast limits
        slide_markers = ["DAPI", "CD3", "CD8", "CD20", "CK"]
        orig_slide_layers: Dict[str, Any] = {}
        for m in slide_markers:
            ch_i = markers.index(m)
            cval = color_svc.get_marker_color(m)
            cmap = color_svc.get_layer_colormap(cval, m)
            hx = mcolors.to_hex(cval) if isinstance(cval, str) and mcolors.is_color_like(cval) else "#FFFFFF"
            state.channel_contrast_limits[m] = list(fov_clims[m])
            lyr = viewer.add_image(
                img_chw[ch_i],
                name=m,
                colormap=cmap,
                contrast_limits=list(fov_clims[m]),
                blending="additive",
                visible=(m in ("DAPI", "CK")),
                metadata={"sample_name": "A1_r1c5_ALL_NM", "marker": m, "layer_type": "channel"},
            )
            orig_slide_layers[m] = lyr
            lw.add_channel_row(lyr, m, hx)

        orig_center = (11742.0, 1769.0)
        orig_zoom = 2.5
        viewer.camera.center = orig_center
        viewer.camera.zoom = orig_zoom
        qapp.processEvents()

        # 2. Run Stages 1-3 on 3-core ES TMA slice
        prior = pd.DataFrame(
            {
                "CD3": [1.0, 1.0, 0.0, 0.0, 0.0],
                "CD4": [1.0, 0.0, 0.0, 0.0, 0.0],
                "CD8": [0.0, 1.0, 0.0, 0.0, 0.0],
                "CD20": [0.0, 0.0, 1.0, 0.0, 0.0],
                "CK": [0.0, 0.0, 0.0, 1.0, 0.0],
                "CD68": [0.0, 0.0, 0.0, 0.0, 1.0],
            },
            index=pd.Index(
                ["CD4+ T cells", "CD8+ T cells", "B cells", "Epithelial cells", "Macrophages"],
                name="CellTypes",
            ),
        )
        studio.prior_widget.set_prior(prior, all_markers=studio._active_phenotyping_markers())
        studio.spin_min_seeds.setValue(20)
        studio._on_run_stage1_clicked()
        qapp.processEvents()
        assert studio.stage1_res is not None
        assert studio.stage1_res.summary["n_seeds"] >= 100

        studio.chk_outer_cv.setChecked(False)
        studio._on_run_stage2_clicked()
        qapp.processEvents()
        assert studio.stage2_res is not None

        studio._on_run_stage3_clicked()
        qapp.processEvents()
        assert studio.df_working is not None

        studio.show_stage_tab(3)
        studio.combo_queue_mode.setCurrentText("Micro-Cluster Batches")
        studio.combo_review_status.setCurrentText("Pending LOW")
        qapp.processEvents()
        assert studio.table_review_queue.rowCount() >= 1

        # 3. Project all 3 Canvas Grid modes with custom marker colors & unmodified FOV contrast
        ctrl = studio.canvas_grid_ctrl
        assert studio.show_on_iris_canvas(GRID_MODE_ALL_CLUSTERS) is True
        qapp.processEvents()
        assert ctrl.is_active is True
        assert viewer.grid.enabled is False
        assert _colormap_endpoint_hex(ctrl._channel_layers["CD3"].colormap) == "#90caf9"
        assert _colormap_endpoint_hex(ctrl._channel_layers["CD8"].colormap) == "#4caf50"
        assert _colormap_endpoint_hex(ctrl._channel_layers["CD20"].colormap) == "#30ced8"
        first_all_sample = ctrl.tiles[0]["sample"]
        expected_all_clims = (
            fov_clims
            if first_all_sample == "A1_r1c5_ALL_NM"
            else studio._patch_provider.resolve_fov_contrast_limits(first_all_sample, markers)
        )
        for m in ("CD3", "CD8", "CD20"):
            p_lyr = ctrl._channel_layers[m]
            assert p_lyr.blending == "additive"
            assert float(p_lyr.gamma) == pytest.approx(1.0)
            assert str(p_lyr.interpolation2d) == "nearest"
            assert list(p_lyr.contrast_limits) == pytest.approx(
                list(expected_all_clims[m]), abs=1e-4
            )

        # Filter to A1_r1c5_ALL_NM so Selected Cluster & Marker Split match exact active slide FOV clims
        studio.combo_review_sample.setCurrentText("A1_r1c5_ALL_NM")
        qapp.processEvents()
        assert studio.table_review_queue.rowCount() >= 1

        assert studio.show_on_iris_canvas(GRID_MODE_SELECTED_CLUSTER) is True
        qapp.processEvents()
        assert ctrl.is_active is True
        assert ctrl.active_mode == GRID_MODE_SELECTED_CLUSTER
        for m in ("CD3", "CD8", "CD20"):
            assert list(ctrl._channel_layers[m].contrast_limits) == pytest.approx(
                list(fov_clims[m]), abs=1e-4
            )

        assert studio.show_on_iris_canvas(GRID_MODE_MARKER_SPLIT) is True
        qapp.processEvents()
        assert ctrl.is_active is True
        assert ctrl.active_mode == GRID_MODE_MARKER_SPLIT
        assert ctrl.tiles[0]["label"] == "Composite"
        assert _colormap_endpoint_hex(ctrl._split_layers["CD3"].colormap) == "#90caf9"
        assert _colormap_endpoint_hex(ctrl._split_layers["CD8"].colormap) == "#4caf50"
        assert _colormap_endpoint_hex(ctrl._split_layers["CD20"].colormap) == "#30ced8"
        for m in ("CD3", "CD8", "CD20"):
            assert list(ctrl._split_layers[m].contrast_limits) == pytest.approx(
                list(fov_clims[m]), abs=1e-4
            )

        # 4. Exit Grid restores original slide layers, legend bindings, and camera intact
        assert studio.exit_iris_canvas_grid() is True
        qapp.processEvents()
        assert ctrl.is_active is False
        assert not any(lyr.name.startswith("Patch Grid - ") for lyr in viewer.layers)
        assert set(viewer.layers) == set(orig_slide_layers.values())
        assert orig_slide_layers["DAPI"].visible is True
        assert orig_slide_layers["CD3"].visible is False
        assert lw._channel_row_mirrors["CD3"][0]._bound_layer is orig_slide_layers["CD3"]
        assert tuple(float(v) for v in viewer.camera.center[-2:]) == pytest.approx(
            orig_center, abs=1e-3
        )
        assert float(viewer.camera.zoom) == pytest.approx(orig_zoom, abs=1e-3)
    finally:
        studio.close()
        panel.close()
        viewer.close()
        qapp.processEvents()
