"""Round 16 test suite for Static Canvas Grid, Channel Sync, Biological Clusters, and Docked Sync.

Covers:
1. Raw unscaled intensities and zero-padded TMA contrast floor on read-only
   ``/Users/wwu/Documents/test`` (``A1_r1c3_ALL_NM_image.tiff`` + ``AOneCytoNoOverlap.xlsx``).
2. Static camera lock and in-place layer reuse across Step 2 and Step 4 canvas stepping
   with a ``14273 x 2963`` hidden whole-slide layer present.
3. White ``#ffffff`` primary border, ``#ffd54f`` Shift+Click / ``toggle_multi`` selection,
   ``Selected Tiles Only`` outlier split, and independent Target W / Neighbor W contours.
4. Two-way channel parameter sync (opacity, contrast_limits, gamma, blending, interpolation2d)
   across ``_channel_layers``, ``_split_layers``, inline Studio Channel Tuning controls, and
   whole-slide layers, plus single-click ``ViewerLegendRow`` layer selection.
5. High-dimensional biological expression clustering across 51%/49% candidate ties, resolution
   sensitivity (Coarse 0.6 <= Fine 1.6), ``marker_signature``, ``top2_summary``, and clean
   tile headers without ``Cxxxx`` IDs.
6. Docked panel sync (``Fit Grid``, ``Target W``, ``Neighbor W``, ``< Prev`` / ``Next >``,
   and sanitized biological Top-2 label updates via ``reviewStateChanged``).
"""
from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import dask.array as da
import matplotlib.colors as mcolors
import napari
import numpy as np
import pandas as pd
import pytest
import tifffile
from napari.utils.colormaps import Colormap
from qtpy.QtCore import Qt
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QApplication, QComboBox

from iris_phenotyper.hitl_ensemble.stage4_active_learning import (
    build_hitl_expression_clusters,
    build_hitl_micro_clusters,
    format_cell_top2_badge,
)
from iris_viewer.core.context import AppContext
from iris_viewer.core.state import ViewerAppState
from iris_viewer.widgets.canvas_legend import CanvasLegendOverlay
from iris_viewer.widgets.legend import ViewerLegendWidget
from iris_viewer.widgets.phenotyping.canvas_patch_grid import (
    GRID_MODE_ALL_CLUSTERS,
    GRID_MODE_MARKER_SPLIT,
    GRID_MODE_SELECTED_CLUSTER,
    CanvasPatchGridController,
)
from iris_viewer.widgets.phenotyping.panel import PhenotyperPanelWidget
from iris_viewer.widgets.phenotyping.patch_gallery_widget import DiskBackedFOVPatchProvider

_TEST_COHORT_ROOT = Path("/Users/wwu/Documents/test")
_TEST_COHORT_XLSX = _TEST_COHORT_ROOT / "AOneCytoNoOverlap.xlsx"
_TEST_CHANNEL_XLSX = _TEST_COHORT_ROOT / "ES_TMA_BlockA_ChannelList.xlsx"
_TEST_IMG_FOLDER = _TEST_COHORT_ROOT / "A1_OnetoManyCytoNooverlap"


@pytest.fixture(scope="session")
def qapp():
    """Ensure a QApplication instance is active for Qt tests."""
    return QApplication.instance() or QApplication([])


def _build_synthetic_cohort(
    tmp_path: Path,
    *,
    n_per_core: int = 48,
    seed: int = 2026,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, np.ndarray], Dict[str, Tuple[float, float]]]:
    """Create a 2-sample cohort with >= 32 cells per phenotype for multi-page stepping."""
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
        img = rng.uniform(0.05, 0.30, size=(len(markers), 160, 160)).astype(np.float32)
        mask_2ch = np.zeros((2, 160, 160), dtype=np.int32)

        for obj_num in range(1, n_per_core + 1):
            ct = cts[(obj_num - 1) % len(cts)]
            sig = prior.loc[ct]
            slot = (obj_num - 1) % 16
            px = int(20 + (slot % 4) * 36)
            py = int(20 + (slot // 4) * 36)

            mask_2ch[0, py - 3 : py + 3, px - 3 : px + 3] = obj_num
            mask_2ch[1, py - 6 : py + 6, px - 6 : px + 6] = obj_num
            mask_2ch[1, py - 3 : py + 3, px - 3 : px + 3] = 0

            # Keep neighbor cell around slot+1 so neighbor contours exist
            img[0, py - 5 : py + 5, px - 5 : px + 5] = 28.0
            if sig["CD3"] == 1:
                img[1, py - 5 : py + 5, px - 5 : px + 5] = 24.0
            if sig["CD8"] == 1:
                img[2, py - 5 : py + 5, px - 5 : px + 5] = 22.0
            if sig["CD20"] == 1:
                img[3, py - 5 : py + 5, px - 5 : px + 5] = 25.0
            if sig["CK"] == 1:
                img[4, py - 5 : py + 5, px - 5 : px + 5] = 26.0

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
                    "DAPI_mean": float(rng.normal(28.0, 1.5)),
                    "CD3_mean": max(0.05, float(rng.normal(24.0 if sig["CD3"] == 1 else 0.4, 1.2))),
                    "CD8_mean": max(0.05, float(rng.normal(22.0 if sig["CD8"] == 1 else 0.4, 1.2))),
                    "CD20_mean": max(
                        0.05, float(rng.normal(25.0 if sig["CD20"] == 1 else 0.4, 1.2))
                    ),
                    "CK_mean": max(0.05, float(rng.normal(26.0 if sig["CK"] == 1 else 0.4, 1.2))),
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


def _setup_studio_session(
    tmp_path: Path,
    *,
    n_per_core: int = 48,
    include_large_hidden_slide: bool = False,
) -> Dict[str, Any]:
    """Create Viewer + Legend + Panel + Studio and run Stages 1-3."""
    df_cohort, prior, images, fov_clims = _build_synthetic_cohort(tmp_path, n_per_core=n_per_core)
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
        cmap = Colormap(np.array([[0, 0, 0, 0], rgb + [1.0]], dtype=np.float32), name=f"s_{m}")
        if include_large_hidden_slide and ch_i == 0:
            plane_data: Any = da.zeros((14273, 2963), chunks=(1024, 1024), dtype=np.uint8)
        else:
            plane_data = alpha_img[ch_i]
        lyr = viewer.add_image(
            plane_data,
            name=m,
            colormap=cmap,
            contrast_limits=list(fov_clims[m]),
            blending="additive",
            visible=(m in ("DAPI", "CD3")),
            metadata={"sample_name": "Sample_Alpha", "marker": m, "layer_type": "channel"},
        )
        orig_slide_layers[m] = lyr
        lw.add_channel_row(lyr, m, custom_hex[m])

    panel = PhenotyperPanelWidget(ctx=ctx)
    panel.set_data(df=df_cohort, markers=markers)
    studio = panel.open_ensemble_studio_dialog(stage_index=0)
    studio._patch_provider.set_default_channel_names(markers)
    studio._patch_provider.set_external_folder(str(tmp_path))

    studio.prior_widget.set_prior(prior, all_markers=list(prior.columns))
    studio.spin_min_seeds.setValue(10)
    studio._on_run_stage1_clicked()
    studio.chk_outer_cv.setChecked(False)
    studio._on_run_stage2_clicked()
    studio.spin_agree_thresh.setValue(0.85)
    studio.spin_top2_margin.setValue(0.95)
    studio.chk_unanimous_relief.setChecked(False)
    studio._on_run_stage3_clicked()

    return {
        "viewer": viewer,
        "state": state,
        "lw": lw,
        "overlay": overlay,
        "ctx": ctx,
        "panel": panel,
        "studio": studio,
        "orig_slide_layers": orig_slide_layers,
        "fov_clims": fov_clims,
        "custom_hex": custom_hex,
        "markers": markers,
        "images": images,
        "df_cohort": df_cohort,
    }


# ---------------------------------------------------------------------------
# 2a. Raw Unscaled Intensities + Zero-Padded TMA Contrast Floor
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (_TEST_COHORT_XLSX.exists() and _TEST_CHANNEL_XLSX.exists() and _TEST_IMG_FOLDER.exists()),
    reason="Read-only ES TMA cohort (/Users/wwu/Documents/test) not present",
)
def test_round16_raw_unscaled_intensities_and_tma_contrast_floor():
    """Verify exact raw pixel placement and non-zero tissue contrast floor on ES TMA."""
    ch_df = pd.read_excel(_TEST_CHANNEL_XLSX)
    markers = [str(m).strip() for m in ch_df["markers"].tolist() if str(m).strip()]
    assert len(markers) == 17

    df_all = pd.read_excel(_TEST_COHORT_XLSX)
    c3_rows = df_all[df_all["file"] == "A1_r1c3_ALL_NM"].reset_index(drop=True)
    assert len(c3_rows) > 100

    # 1. Verify _compute_fov_contrast_limits ignores zero padding on synthetic sparse TMA
    sparse_uint8 = np.zeros((2, 200, 200), dtype=np.uint8)
    sparse_uint8[0, 50:150, 50:150] = 25
    sparse_uint8[1, 60:70, 60:70] = 12  # noise floor inside sparse tissue
    clims_synth = DiskBackedFOVPatchProvider._compute_fov_contrast_limits(sparse_uint8)
    assert clims_synth[1][1] >= 64.0

    # 2. Real read-only A1_r1c3_ALL_NM_image.tiff contrast floor on sparse markers
    provider = DiskBackedFOVPatchProvider()
    provider.set_default_channel_names(markers)
    provider.set_external_folder(str(_TEST_IMG_FOLDER))

    fov_clims = provider.resolve_fov_contrast_limits("A1_r1c3_ALL_NM", markers)
    for sparse_m in ("CD56", "FoxP3", "CD3", "CD20"):
        lo, hi = fov_clims[sparse_m]
        assert hi > 26.0, f"{sparse_m} collapsed onto background noise: {(lo, hi)}"
        assert hi >= 64.0
        assert lo < hi

    # 3. Verify _place_channel_tile copies raw pixel values without per-core linear scaling
    cell_row = c3_rows.iloc[10]
    px = float(cell_row["voron_x"])
    py = float(cell_row["voron_y"])
    radius = 35
    bundle = provider.extract_patch_bundle(
        "A1_r1c3_ALL_NM",
        px,
        py,
        radius=radius,
        channel_names_hint=markers,
    )
    assert bundle is not None
    patch_chw = bundle["patch_chw"]
    side = 2 * radius + 1
    assert patch_chw.shape == (17, side, side)

    # Compare against raw pixels read directly from A1_r1c3_ALL_NM_image.tiff
    raw_tiff = tifffile.imread(str(_TEST_IMG_FOLDER / "A1_r1c3_ALL_NM_image.tiff"))
    cx, cy = int(round(px)), int(round(py))
    h, w = raw_tiff.shape[1], raw_tiff.shape[2]
    y0, y1 = max(0, cy - radius), min(h, cy + radius + 1)
    x0, x1 = max(0, cx - radius), min(w, cx + radius + 1)
    dy0 = y0 - (cy - radius)
    dx0 = x0 - (cx - radius)
    dy1 = dy0 + (y1 - y0)
    dx1 = dx0 + (x1 - x0)

    mosaic = np.zeros((side + 10, side + 10), dtype=np.float32)
    cd3_idx = markers.index("CD3")
    CanvasPatchGridController._place_channel_tile(mosaic, patch_chw[cd3_idx], 4, 4)
    placed_tile = mosaic[4 : 4 + side, 4 : 4 + side]
    expected_raw = np.zeros((side, side), dtype=np.float32)
    expected_raw[dy0:dy1, dx0:dx1] = raw_tiff[cd3_idx, y0:y1, x0:x1].astype(np.float32)
    assert np.array_equal(placed_tile, expected_raw)

    # Verify projecting across two cores via CanvasPatchGridController preserves raw intensities
    c4_rows = df_all[df_all["file"] == "A1_r1c4_ALL_NM"].reset_index(drop=True)
    batch_df = pd.DataFrame([c3_rows.iloc[10].to_dict(), c4_rows.iloc[10].to_dict()])
    viewer = napari.Viewer(show=False)
    state = ViewerAppState()
    state.markers = list(markers)
    ctx = AppContext(viewer=viewer, state=state)
    ctrl = CanvasPatchGridController(ctx=ctx, provider=provider)
    ctrl.radius = radius
    try:
        assert ctrl.project_grid(
            GRID_MODE_SELECTED_CLUSTER, batch_df, markers=markers, reset_camera=True
        )
        t0_y0, t0_x0, t0_y1, t0_x1 = ctrl.tiles[0]["bbox"]
        cd3_mosaic = np.asarray(ctrl._channel_layers["CD3"].data)
        assert np.array_equal(cd3_mosaic[t0_y0:t0_y1, t0_x0:t0_x1], expected_raw)
    finally:
        ctrl.exit_grid()
        viewer.close()


# ---------------------------------------------------------------------------
# 2b. Static Camera Lock + In-Place Layer Reuse (Step 2 & Step 4)
# ---------------------------------------------------------------------------


def test_round16_static_camera_lock_and_inplace_layer_reuse(qapp, tmp_path):
    """Verify mosaic framing ignores hidden 14273x2963 slide and stepping locks camera & layer ids."""
    env = _setup_studio_session(tmp_path, n_per_core=72, include_large_hidden_slide=True)
    viewer = env["viewer"]
    panel = env["panel"]
    studio = env["studio"]
    ctrl = studio.canvas_grid_ctrl

    try:
        # Step 2: Selected Type Grid -> initial fit frames mosaic, NOT 14273 x 2963 hidden slide
        studio.show_stage_tab(1)
        studio.combo_stage2_canvas_mode.setCurrentText("Selected Type Grid")
        assert studio._on_stage2_show_canvas_clicked() is True
        qapp.processEvents()

        assert ctrl.is_active is True
        assert env["orig_slide_layers"]["DAPI"].visible is False
        ch_h, ch_w = ctrl._canvas_shape
        assert ch_h < 1000 and ch_w < 1000

        init_center = tuple(float(v) for v in viewer.camera.center[-2:])
        init_zoom = float(viewer.camera.zoom)
        assert init_center == pytest.approx((ch_h / 2.0, ch_w / 2.0), abs=1e-2)
        assert init_zoom > 0.3  # Would be ~0.04 if framed to 14273 x 2963 slide

        # Simulate user adjusting zoom slightly, then step Next / Prev in Step 2 Selected Type Grid
        user_zoom = init_zoom * 1.25
        user_center = (init_center[0] + 12.0, init_center[1] - 8.0)
        viewer.camera.center = user_center
        viewer.camera.zoom = user_zoom

        layer_ids_s2_grid = {m: id(lyr) for m, lyr in ctrl._channel_layers.items()}
        frame_id_s2 = id(ctrl._tile_frame_layer)
        tgt_id_s2 = id(ctrl._target_contour_layer)
        nb_id_s2 = id(ctrl._neighbor_contour_layer)

        assert studio.btn_stage2_next.isEnabled() is True
        assert studio.step_canvas_next() is True
        qapp.processEvents()
        assert tuple(float(v) for v in viewer.camera.center[-2:]) == pytest.approx(
            user_center, abs=1e-4
        )
        assert float(viewer.camera.zoom) == pytest.approx(user_zoom, abs=1e-4)
        assert {m: id(lyr) for m, lyr in ctrl._channel_layers.items()} == layer_ids_s2_grid
        assert id(ctrl._tile_frame_layer) == frame_id_s2
        assert id(ctrl._target_contour_layer) == tgt_id_s2
        assert id(ctrl._neighbor_contour_layer) == nb_id_s2

        assert studio.step_canvas_prev() is True
        qapp.processEvents()
        assert tuple(float(v) for v in viewer.camera.center[-2:]) == pytest.approx(
            user_center, abs=1e-4
        )
        assert float(viewer.camera.zoom) == pytest.approx(user_zoom, abs=1e-4)
        assert {m: id(lyr) for m, lyr in ctrl._channel_layers.items()} == layer_ids_s2_grid

        # Step 2: Marker Split stepping keeps camera & all channel+split layer id()s static
        studio.combo_stage2_canvas_mode.setCurrentText("Marker Split")
        qapp.processEvents()
        split_center = tuple(float(v) for v in viewer.camera.center[-2:])
        split_zoom = float(viewer.camera.zoom)
        s2_split_ch_ids = {m: id(lyr) for m, lyr in ctrl._channel_layers.items()}
        s2_split_sp_ids = {m: id(lyr) for m, lyr in ctrl._split_layers.items()}

        assert studio.step_canvas_next() is True
        qapp.processEvents()
        assert tuple(float(v) for v in viewer.camera.center[-2:]) == pytest.approx(
            split_center, abs=1e-4
        )
        assert float(viewer.camera.zoom) == pytest.approx(split_zoom, abs=1e-4)
        assert {m: id(lyr) for m, lyr in ctrl._channel_layers.items()} == s2_split_ch_ids
        assert {m: id(lyr) for m, lyr in ctrl._split_layers.items()} == s2_split_sp_ids

        assert studio.step_canvas_prev() is True
        qapp.processEvents()
        assert tuple(float(v) for v in viewer.camera.center[-2:]) == pytest.approx(
            split_center, abs=1e-4
        )
        assert float(viewer.camera.zoom) == pytest.approx(split_zoom, abs=1e-4)

        # Step 4: Expression Clusters intra-cluster paging (Selected Cluster) & Marker Split
        studio.show_stage_tab(3)
        studio.combo_queue_mode.setCurrentText("Expression Clusters")
        studio.combo_review_status.setCurrentText("Pending LOW")
        studio._cluster_member_page_size = 4  # Force >= 2 intra-cluster pages on any cluster
        qapp.processEvents()

        # Select a cluster with > 4 members
        target_row = next(
            (i for i, mc in enumerate(studio._displayed_clusters) if mc.n_cells > 4), 0
        )
        studio.table_review_queue.selectRow(target_row)
        studio.table_review_queue.setCurrentCell(target_row, 0)
        qapp.processEvents()

        assert studio.show_on_iris_canvas(GRID_MODE_SELECTED_CLUSTER) is True
        qapp.processEvents()
        s4_center = (
            float(viewer.camera.center[-2]) + 5.0,
            float(viewer.camera.center[-1]) - 5.0,
        )
        s4_zoom = float(viewer.camera.zoom) * 1.15
        viewer.camera.center = s4_center
        viewer.camera.zoom = s4_zoom

        s4_ch_ids = {m: id(lyr) for m, lyr in ctrl._channel_layers.items()}
        s4_frame_id = id(ctrl._tile_frame_layer)

        assert studio.step_canvas_next() is True
        qapp.processEvents()
        assert "Pg 2/" in studio.lbl_stage4_canvas_nav.text()
        assert tuple(float(v) for v in viewer.camera.center[-2:]) == pytest.approx(
            s4_center, abs=1e-4
        )
        assert float(viewer.camera.zoom) == pytest.approx(s4_zoom, abs=1e-4)
        assert {m: id(lyr) for m, lyr in ctrl._channel_layers.items()} == s4_ch_ids
        assert id(ctrl._tile_frame_layer) == s4_frame_id

        assert studio.step_canvas_prev() is True
        qapp.processEvents()
        assert "Pg 1/" in studio.lbl_stage4_canvas_nav.text()
        assert tuple(float(v) for v in viewer.camera.center[-2:]) == pytest.approx(
            s4_center, abs=1e-4
        )
        assert float(viewer.camera.zoom) == pytest.approx(s4_zoom, abs=1e-4)
        assert {m: id(lyr) for m, lyr in ctrl._channel_layers.items()} == s4_ch_ids

        # Step 4: Marker Split stepping keeps camera & layer id()s static
        assert studio.show_on_iris_canvas(GRID_MODE_MARKER_SPLIT) is True
        qapp.processEvents()
        s4_sp_center = tuple(float(v) for v in viewer.camera.center[-2:])
        s4_sp_zoom = float(viewer.camera.zoom)
        s4_sp_ch_ids = {m: id(lyr) for m, lyr in ctrl._channel_layers.items()}
        s4_sp_sp_ids = {m: id(lyr) for m, lyr in ctrl._split_layers.items()}

        assert studio.step_canvas_next() is True
        qapp.processEvents()
        assert tuple(float(v) for v in viewer.camera.center[-2:]) == pytest.approx(
            s4_sp_center, abs=1e-4
        )
        assert float(viewer.camera.zoom) == pytest.approx(s4_sp_zoom, abs=1e-4)
        assert {m: id(lyr) for m, lyr in ctrl._channel_layers.items()} == s4_sp_ch_ids
        assert {m: id(lyr) for m, lyr in ctrl._split_layers.items()} == s4_sp_sp_ids

        assert studio.step_canvas_prev() is True
        qapp.processEvents()
        assert tuple(float(v) for v in viewer.camera.center[-2:]) == pytest.approx(
            s4_sp_center, abs=1e-4
        )
        assert float(viewer.camera.zoom) == pytest.approx(s4_sp_zoom, abs=1e-4)
    finally:
        studio.close()
        panel.close()
        viewer.close()
        qapp.processEvents()


# ---------------------------------------------------------------------------
# 2c. White #FFFFFF Border, Shift+Click Outlier Split & Independent Widths
# ---------------------------------------------------------------------------


def test_round16_white_border_multi_tile_outlier_split_and_dual_widths(qapp, tmp_path):
    """Verify #FFFFFF active frame, #FFD54F Shift+Click multi-select, outlier split, and widths."""
    env = _setup_studio_session(tmp_path, n_per_core=48)
    viewer = env["viewer"]
    panel = env["panel"]
    studio = env["studio"]
    ctrl = studio.canvas_grid_ctrl

    try:
        studio.show_stage_tab(3)
        studio.combo_queue_mode.setCurrentText("Expression Clusters")
        studio.combo_review_status.setCurrentText("Pending LOW")
        qapp.processEvents()

        target_row = next(
            (i for i, mc in enumerate(studio._displayed_clusters) if mc.n_cells >= 4), 0
        )
        studio.table_review_queue.selectRow(target_row)
        studio.table_review_queue.setCurrentCell(target_row, 0)
        qapp.processEvents()

        mc = studio._displayed_clusters[target_row]
        assert studio.show_on_iris_canvas(GRID_MODE_SELECTED_CLUSTER) is True
        qapp.processEvents()
        assert len(ctrl.tiles) >= 4

        # Primary selected border is #ffffff (2.6) and unselected is #3c4352 (1.0)
        colors, widths = ctrl._compute_frame_styles()
        assert colors[0].lower() == "#ffffff"
        assert widths[0] == pytest.approx(2.6)
        assert colors[1].lower() == "#3c4352"
        edge_hexes = [mcolors.to_hex(c).lower() for c in ctrl._tile_frame_layer.edge_color]
        assert edge_hexes[0] == "#ffffff"
        assert edge_hexes[1] == "#3c4352"

        # Shift+Click tile 1 + toggle_multi tile 2 -> #ffd54f (2.2) secondary highlight
        t1_y0, t1_x0, t1_y1, t1_x1 = ctrl.tiles[1]["bbox"]
        shift_event = SimpleNamespace(modifiers=["Shift"])
        ctrl._on_viewer_mouse_click(shift_event, 0.5 * (t1_y0 + t1_y1), 0.5 * (t1_x0 + t1_x1))
        ctrl.select_tile_index(2, toggle_multi=True)
        qapp.processEvents()

        assert set(ctrl.selected_tile_indices) == {0, 1, 2}
        colors_m, widths_m = ctrl._compute_frame_styles()
        assert colors_m[0].lower() == "#ffffff"
        assert colors_m[1].lower() == "#ffd54f"
        assert colors_m[2].lower() == "#ffd54f"
        assert widths_m[1] == pytest.approx(2.2)
        if len(colors_m) > 3:
            assert colors_m[3].lower() == "#3c4352"
        edge_hexes_m = [mcolors.to_hex(c).lower() for c in ctrl._tile_frame_layer.edge_color]
        assert edge_hexes_m[0] == "#ffffff"
        assert edge_hexes_m[1] == "#ffd54f"
        assert edge_hexes_m[2] == "#ffd54f"
        assert studio.chk_apply_selected_tiles_only.isChecked() is True

        # Adjudicate Selected Tiles Only -> ONLY tiles 0, 1, 2 become reviewed; rest stay pending
        selected_df_idxs = [ctrl.tiles[i]["row"]["_studio_df_idx"] for i in (0, 1, 2)]
        remaining_df_idxs = [
            idx for idx in mc.member_df_indices if idx not in set(selected_df_idxs)
        ]
        assert len(remaining_df_idxs) >= 1

        n_adj = studio.adjudicate_from_dock("custom", "Outlier_Split_Subset")
        qapp.processEvents()
        assert n_adj == 3
        assert (
            studio.df_working.loc[selected_df_idxs, "human_label"] == "Outlier_Split_Subset"
        ).all()
        assert (studio.df_working.loc[selected_df_idxs, "review_status"] == "reviewed").all()
        assert (studio.df_working.loc[remaining_df_idxs, "review_status"] != "reviewed").all()
        assert studio.chk_apply_selected_tiles_only.isChecked() is False
        assert len(ctrl.selected_tile_indices) <= 1

        # Independent Target W & Neighbor W (neighbor_width=0 hides neighbor contours)
        studio.set_dual_contour_widths(4.5, 2.0)
        qapp.processEvents()
        assert ctrl._target_contour_layer.visible is True
        assert np.allclose(ctrl._target_contour_layer.edge_width, 4.5)
        if len(ctrl._neighbor_contour_layer.data) > 0:
            assert ctrl._neighbor_contour_layer.visible is True
            assert np.allclose(ctrl._neighbor_contour_layer.edge_width, 2.0)

        studio.set_dual_contour_widths(3.5, 0.0)
        qapp.processEvents()
        assert ctrl._target_contour_layer.visible is True
        assert np.allclose(ctrl._target_contour_layer.edge_width, 3.5)
        assert ctrl._neighbor_contour_layer.visible is False
    finally:
        studio.close()
        panel.close()
        viewer.close()
        qapp.processEvents()


# ---------------------------------------------------------------------------
# 2d. Two-Way Channel Parameter Sync + Legend Single-Click
# ---------------------------------------------------------------------------


def test_round16_two_way_channel_sync_and_legend_single_click(qapp, tmp_path):
    """Verify two-way sync across channel/split/tuning/slide layers and Legend single-click."""
    env = _setup_studio_session(tmp_path, n_per_core=48)
    viewer = env["viewer"]
    lw = env["lw"]
    state = env["state"]
    panel = env["panel"]
    studio = env["studio"]
    ctrl = studio.canvas_grid_ctrl
    orig_slides = env["orig_slide_layers"]

    try:
        studio.show_stage_tab(3)
        studio.combo_queue_mode.setCurrentText("Expression Clusters")
        studio.combo_review_status.setCurrentText("Pending LOW")
        qapp.processEvents()

        assert studio.show_on_iris_canvas(GRID_MODE_MARKER_SPLIT) is True
        qapp.processEvents()

        # Direction 1: Inline Studio Step 4 Channel Tuning controls -> _channel_layers, _split_layers,
        # whole-slide layers, persistent_settings, and Step 2 inline tuning widgets
        studio.combo_s4_tune_channel.setCurrentText("CD3")
        studio.spin_s4_opacity.setValue(0.60)
        studio.spin_s4_gamma.setValue(1.50)
        studio.spin_s4_clim_lo.setValue(1.5)
        studio.spin_s4_clim_hi.setValue(18.0)
        studio.combo_s4_blending.setCurrentText("translucent")
        studio.combo_s4_interp.setCurrentText("linear")
        qapp.processEvents()

        for lyr in (ctrl._channel_layers["CD3"], ctrl._split_layers["CD3"], orig_slides["CD3"]):
            assert float(lyr.opacity) == pytest.approx(0.60, abs=1e-4)
            assert float(lyr.gamma) == pytest.approx(1.50, abs=1e-4)
            assert list(lyr.contrast_limits) == pytest.approx([1.5, 18.0], abs=1e-4)
            assert str(lyr.blending) == "translucent"
            assert str(lyr.interpolation2d) == "linear"

        ps_cd3 = state.persistent_settings["CD3"]
        assert float(ps_cd3["opacity"]) == pytest.approx(0.60, abs=1e-4)
        assert float(ps_cd3["gamma"]) == pytest.approx(1.50, abs=1e-4)
        assert list(ps_cd3["contrast_limits"]) == pytest.approx([1.5, 18.0], abs=1e-4)
        assert ps_cd3["blending"] == "translucent"
        assert ps_cd3["interpolation2d"] == "linear"

        assert studio.combo_s2_tune_channel.currentText() == "CD3"
        assert float(studio.spin_s2_opacity.value()) == pytest.approx(0.60, abs=1e-4)
        assert float(studio.spin_s2_gamma.value()) == pytest.approx(1.50, abs=1e-4)

        # Direction 2: Mutate Napari _split_layers["CD3"] directly -> syncs back everywhere
        sp_cd3 = ctrl._split_layers["CD3"]
        sp_cd3.opacity = 0.42
        sp_cd3.gamma = 0.85
        sp_cd3.contrast_limits = [2.5, 22.0]
        sp_cd3.blending = "additive"
        sp_cd3.interpolation2d = "cubic"
        qapp.processEvents()

        for lyr in (ctrl._channel_layers["CD3"], orig_slides["CD3"]):
            assert float(lyr.opacity) == pytest.approx(0.42, abs=1e-4)
            assert float(lyr.gamma) == pytest.approx(0.85, abs=1e-4)
            assert list(lyr.contrast_limits) == pytest.approx([2.5, 22.0], abs=1e-4)
            assert str(lyr.blending) == "additive"
            assert str(lyr.interpolation2d) == "cubic"
        assert float(studio.spin_s4_opacity.value()) == pytest.approx(0.42, abs=1e-4)
        assert float(studio.spin_s4_gamma.value()) == pytest.approx(0.85, abs=1e-4)
        assert float(studio.spin_s4_clim_lo.value()) == pytest.approx(2.5, abs=1e-4)
        assert float(studio.spin_s4_clim_hi.value()) == pytest.approx(22.0, abs=1e-4)
        assert studio.combo_s4_blending.currentText() == "additive"
        assert studio.combo_s4_interp.currentText() == "cubic"

        # Direction 3: Mutate Napari _channel_layers["CD8"] directly -> syncs to split & slide
        ch_cd8 = ctrl._channel_layers["CD8"]
        ch_cd8.opacity = 0.75
        ch_cd8.gamma = 1.25
        ch_cd8.contrast_limits = [1.0, 19.5]
        ch_cd8.blending = "translucent_no_depth"
        ch_cd8.interpolation2d = "linear"
        qapp.processEvents()

        for lyr in (ctrl._split_layers["CD8"], orig_slides["CD8"]):
            assert float(lyr.opacity) == pytest.approx(0.75, abs=1e-4)
            assert float(lyr.gamma) == pytest.approx(1.25, abs=1e-4)
            assert list(lyr.contrast_limits) == pytest.approx([1.0, 19.5], abs=1e-4)
            assert str(lyr.blending) == "translucent_no_depth"
            assert str(lyr.interpolation2d) == "linear"

        # Single-clicking ViewerLegendRow emits layerSelected and activates grid layer
        selected_names: List[str] = []
        lw.layerSelected.connect(selected_names.append)
        cd20_row = lw._channel_row_mirrors["CD20"][0]
        QTest.mouseClick(cd20_row.label, Qt.LeftButton)
        qapp.processEvents()

        assert "CD20" in selected_names
        assert viewer.layers.selection.active is ctrl._channel_layers["CD20"]

        # Exit grid preserves tuned non-visibility parameters on slide layers
        assert studio.exit_iris_canvas_grid() is True
        qapp.processEvents()
        assert float(orig_slides["CD3"].opacity) == pytest.approx(0.42, abs=1e-4)
        assert float(orig_slides["CD8"].opacity) == pytest.approx(0.75, abs=1e-4)
    finally:
        studio.close()
        panel.close()
        viewer.close()
        qapp.processEvents()


# ---------------------------------------------------------------------------
# 2e. High-Dimensional Biological Clustering & Top-2 (xx%) Badges
# ---------------------------------------------------------------------------


def test_round16_bio_expression_clustering_ties_resolution_and_headers():
    """Verify biological clustering groups shared marker profiles across 51%/49% ties."""
    assert build_hitl_expression_clusters is build_hitl_micro_clusters

    rng = np.random.default_rng(17)
    n_per_pop = 16
    rows: List[Dict[str, Any]] = []
    probs: List[List[float]] = []

    # Pop 1: CD3+ CD8+ (half 51% TypeA / 49% TypeB, half 51% TypeB / 49% TypeA)
    for i in range(n_per_pop):
        flip = i % 2 == 1
        cand = "TypeB" if flip else "TypeA"
        top2 = "TypeB (51%) vs TypeA (49%)" if flip else "TypeA (51%) vs TypeB (49%)"
        p_row = [0.49, 0.51, 0.0] if flip else [0.51, 0.49, 0.0]
        probs.append(p_row)
        rows.append(
            {
                "cell_id": 1000 + i,
                "Image": "Core_1",
                "CD3": float(rng.normal(25.0, 0.5)),
                "CD8": float(rng.normal(24.0, 0.5)),
                "CD20": float(rng.normal(0.2, 0.05)),
                "CK": float(rng.normal(0.2, 0.05)),
                "candidate_label": cand,
                "top2_candidates": top2,
                "ensemble_confidence": 0.51,
                "ensemble_agreement": 0.50,
                "max_conflict_score": 0.30,
                "top2_prob_margin": 0.02,
                "review_status": "pending",
                "confidence_level": "LOW",
            }
        )

    # Pop 2: CD20+ CK+ (also mixed 51%/49% ties)
    for i in range(n_per_pop):
        flip = i % 2 == 1
        cand = "TypeB" if flip else "TypeA"
        top2 = "TypeB (51%) vs TypeA (49%)" if flip else "TypeA (51%) vs TypeB (49%)"
        p_row = [0.49, 0.51, 0.0] if flip else [0.51, 0.49, 0.0]
        probs.append(p_row)
        rows.append(
            {
                "cell_id": 2000 + i,
                "Image": "Core_1",
                "CD3": float(rng.normal(0.2, 0.05)),
                "CD8": float(rng.normal(0.2, 0.05)),
                "CD20": float(rng.normal(28.0, 0.5)),
                "CK": float(rng.normal(26.0, 0.5)),
                "candidate_label": cand,
                "top2_candidates": top2,
                "ensemble_confidence": 0.51,
                "ensemble_agreement": 0.50,
                "max_conflict_score": 0.30,
                "top2_prob_margin": 0.02,
                "review_status": "pending",
                "confidence_level": "LOW",
            }
        )

    df = pd.DataFrame(rows)
    probs_arr = np.asarray(probs, dtype=float)
    class_names = ["TypeA", "TypeB", "TypeC"]
    markers = ["CD3", "CD8", "CD20", "CK"]

    clusters_bal = build_hitl_micro_clusters(
        df,
        markers=markers,
        ensemble_probs=probs_arr,
        class_names=class_names,
        resolution=1.0,
        max_cluster_size=40,
        random_state=42,
    )
    assert len(clusters_bal) >= 2
    has_mixed_tie_cluster = False
    for mc in clusters_bal:
        assert re.fullmatch(r"\d{3}", mc.cluster_id)
        assert not mc.cluster_id.startswith("Bio-")
        assert mc.marker_signature
        assert re.match(r"^Type[AB] \(\d+%\) / Type[AB] \(\d+%\)$", mc.top2_summary)
        assert 49.0 <= mc.candidate_pct <= 51.0
        assert 49.0 <= mc.runner_up_pct <= 51.0
        assert mc.display_name == f"{mc.marker_signature} | {mc.top2_summary}"
        assert 0.0 <= mc.cohesion_score <= 1.0
        # Each cluster should be pure in biological profile (all Pop 1 OR all Pop 2)
        cids = set(mc.member_cell_ids)
        assert cids.issubset(set(range(1000, 1000 + n_per_pop))) or cids.issubset(
            set(range(2000, 2000 + n_per_pop))
        )
        cands_in_cluster = set(df.loc[mc.member_df_indices, "candidate_label"].tolist())
        if len(cands_in_cluster) == 2:
            has_mixed_tie_cluster = True
    assert has_mixed_tie_cluster is True

    # Coarse (0.6) <= Fine (1.6) cluster count
    clusters_coarse = build_hitl_micro_clusters(
        df,
        markers=markers,
        ensemble_probs=probs_arr,
        class_names=class_names,
        resolution=0.6,
        max_cluster_size=40,
        random_state=42,
    )
    clusters_fine = build_hitl_micro_clusters(
        df,
        markers=markers,
        ensemble_probs=probs_arr,
        class_names=class_names,
        resolution=1.6,
        max_cluster_size=40,
        random_state=42,
    )
    assert len(clusters_coarse) <= len(clusters_fine)

    # Top-2 badge & tile headers never expose Cxxxx internal cell IDs
    badge = format_cell_top2_badge(df.iloc[0].to_dict(), probs_row=[0.54, 0.39, 0.07], class_names=class_names)
    assert badge == "TypeA (54%) / TypeB (39%)"
    assert not re.search(r"\bC\d{3,}\b", badge)

    tile_row = {
        "cell_id": 1234,
        "top2_candidates": "CD8+ T cells (54%) vs CD4+ T cells (39%)",
        "_studio_cluster_id": "Bio-001",
        "_studio_cluster_n_cells": 16,
    }
    hdr_sel = CanvasPatchGridController._format_tile_header(tile_row, GRID_MODE_SELECTED_CLUSTER)
    hdr_all = CanvasPatchGridController._format_tile_header(tile_row, GRID_MODE_ALL_CLUSTERS)
    assert hdr_sel == "CD8+ T cells (54%) / CD4+ T cells (39%)"
    assert hdr_all == "001: CD8+ T cells (54%) / CD4+ T cells (39%) [n=16]"
    assert not re.search(r"\bC\d{3,}\b", hdr_sel)
    assert not re.search(r"\bC\d{3,}\b", hdr_all)


# ---------------------------------------------------------------------------
# 2f. Docked Panel Sync (panel.py)
# ---------------------------------------------------------------------------


def test_round16_docked_panel_sync_fit_widths_stepping_and_bio_labels(qapp, tmp_path):
    """Verify Fit Grid, Target W, Neighbor W, Prev/Next stepping, and sanitized labels in panel.py."""
    env = _setup_studio_session(tmp_path, n_per_core=72)
    viewer = env["viewer"]
    panel = env["panel"]
    studio = env["studio"]
    ctrl = studio.canvas_grid_ctrl

    try:
        studio.show_stage_tab(3)
        studio.combo_queue_mode.setCurrentText("Expression Clusters")
        studio.combo_review_status.setCurrentText("Pending LOW")
        studio._cluster_member_page_size = 4
        qapp.processEvents()

        # Sanitized biological Top-2 label in docked panel (no MC-xxx or Cxxxx)
        lbl_txt = panel.lbl_dock_review_target.text()
        assert lbl_txt and lbl_txt != "No active review queue"
        assert not re.search(r"\bMC-\d+\b", lbl_txt)
        assert not re.search(r"\bC\d{3,}\b", lbl_txt)

        # Inactive grid: < Prev / Next > steps review queue row
        assert ctrl.is_active is False
        assert panel.btn_hitl_dock_fit_grid.isEnabled() is False
        assert studio.table_review_queue.currentRow() == 0
        panel.btn_dock_next.click()
        qapp.processEvents()
        assert studio.table_review_queue.currentRow() == 1
        panel.btn_dock_prev.click()
        qapp.processEvents()
        assert studio.table_review_queue.currentRow() == 0

        # Show grid in Selected Cluster mode -> Fit Grid enabled, Prev/Next step canvas pages
        panel.combo_dock_grid_mode.setCurrentText(GRID_MODE_SELECTED_CLUSTER)
        panel.btn_dock_show_grid.click()
        qapp.processEvents()
        assert ctrl.is_active is True
        assert panel.btn_hitl_dock_fit_grid.isEnabled() is True

        # Pan/zoom away, then click docked Fit Grid -> restores mosaic fit
        expected_center = tuple(float(v) for v in viewer.camera.center)
        expected_zoom = float(viewer.camera.zoom)
        viewer.camera.center = (expected_center[0] + 150.0, expected_center[1] + 150.0)
        viewer.camera.zoom = expected_zoom * 0.35
        panel.btn_hitl_dock_fit_grid.click()
        qapp.processEvents()
        assert tuple(float(v) for v in viewer.camera.center[-2:]) == pytest.approx(
            expected_center[-2:], abs=1e-2
        )
        assert float(viewer.camera.zoom) == pytest.approx(expected_zoom, abs=1e-3)

        # Docked Target W / Neighbor W sync two-way with Studio & Shapes layers
        panel.spin_hitl_dock_target_w.setValue(4.0)
        panel.spin_hitl_dock_neighbor_w.setValue(0.0)
        qapp.processEvents()
        assert float(studio.spin_target_contour_width.value()) == pytest.approx(4.0)
        assert float(studio.spin_neighbor_contour_width.value()) == pytest.approx(0.0)
        assert ctrl._target_contour_layer.visible is True
        assert np.allclose(ctrl._target_contour_layer.edge_width, 4.0)
        assert ctrl._neighbor_contour_layer.visible is False

        # Reverse sync via reviewStateChanged
        studio.set_dual_contour_widths(2.5, 1.5)
        qapp.processEvents()
        assert float(panel.spin_hitl_dock_target_w.value()) == pytest.approx(2.5)
        assert float(panel.spin_hitl_dock_neighbor_w.value()) == pytest.approx(1.5)

        # Active grid: docked Next > / < Prev steps intra-cluster canvas page
        target_row = next(
            (i for i, mc in enumerate(studio._displayed_clusters) if mc.n_cells > 4), 0
        )
        studio.table_review_queue.selectRow(target_row)
        studio.table_review_queue.setCurrentCell(target_row, 0)
        qapp.processEvents()

        assert "Pg 1/" in panel.lbl_dock_review_target.text()
        panel.btn_dock_next.click()
        qapp.processEvents()
        assert "Pg 2/" in panel.lbl_dock_review_target.text()
        panel.btn_dock_prev.click()
        qapp.processEvents()
        assert "Pg 1/" in panel.lbl_dock_review_target.text()

        # Verify reviewStateChanged directly strips legacy MC-xxx / Cxxxx if emitted
        studio.reviewStateChanged.emit(
            {
                "has_queue": True,
                "grid_active": True,
                "display_name": "CD3+ CD8+ | TypeA (55%) / TypeB (45%)",
                "top2_summary": "TypeA (55%) / TypeB (45%)",
                "target_summary": "MC-007: C1234 | TypeA (55%)",
                "canvas_nav_text": "Bio-001 Pg 1/2 (16 cells)",
                "target_contour_width": 3.0,
                "neighbor_contour_width": 1.0,
            }
        )
        qapp.processEvents()
        lbl_sanitized = panel.lbl_dock_review_target.text()
        assert "CD3+ CD8+" in lbl_sanitized
        assert "TypeA (55%) / TypeB (45%)" in lbl_sanitized
        assert not re.search(r"\bMC-\d+\b", lbl_sanitized)
        assert not re.search(r"\bC\d{3,}\b", lbl_sanitized)
    finally:
        studio.close()
        panel.close()
        viewer.close()
        qapp.processEvents()
