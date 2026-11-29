"""Round 17 test suite for Dual Contours, Grid Sizing, Canvas HUD, Paint Mode, and Studio UX.

Covers:
1. Numeric cluster IDs ("001", "002", no "Bio-" prefix), exclusion of nuclear counterstains
   (DAPI, Hoechst, DNA1, Ir191) from ``marker_signature`` & ``marker_summary``, and
   ``select_cluster_focus_markers`` priority selection.
2. Dual Nuclear (Solid) + Cytoplasm (Dashed) contours on read-only ``/Users/wwu/Documents/test``
   (``A1_r1c3_ALL_NM_image.tiff`` + ``(2, H, W)`` ``A1_r1c3_ALL_NM_mask.tiff``),
   ``split_compartment_masks``, ``extract_patch_bundle`` nuclear/cyto polylines, and in-place
   ``set_compartment_contour_styles("Dotted", "Hidden")`` / ``("Solid", "Solid")`` restyling.
3. Configurable ``Rows x Cols`` via ``set_grid_dimensions(2, 3)``, wide ``row_gap`` header spacing
   (``>= 26 px``), and removal of ``All Micro-Clusters`` from Studio & Dock combos.
4. Floating ``CanvasPatchReviewHUD``, Paint-Outlier mode + 1-click Accept preservation,
   non-blocking right-click tile ``QMenu`` (``build_tile_context_menu``), and
   ``focus_defining_channels`` / ``Auto-Channels``.
5. Two-way docked ``PhenotyperPanelWidget`` sync (Rows x Cols, Nuc/Cyto styles, Focus Channels,
   dynamic Accept/Runner-Up labels & tooltips, and sanitized numeric cluster labels).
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
from qtpy.QtWidgets import QApplication, QComboBox, QMenu

from iris_phenotyper.hitl_ensemble.stage4_active_learning import (
    _format_marker_signature,
    build_hitl_micro_clusters,
    is_nuclear_counterstain_marker,
    select_cluster_focus_markers,
)
from iris_viewer.core.context import AppContext
from iris_viewer.core.state import ViewerAppState
from iris_viewer.widgets.canvas_legend import CanvasLegendOverlay
from iris_viewer.widgets.legend import ViewerLegendWidget
from iris_viewer.widgets.phenotyping.canvas_patch_grid import (
    CANVAS_GRID_MODES,
    CONTOUR_LINE_STYLES,
    GRID_MODE_ALL_CLUSTERS,
    GRID_MODE_MARKER_SPLIT,
    GRID_MODE_SELECTED_CLUSTER,
    CanvasPatchGridController,
    CanvasPatchReviewHUD,
    style_contour_polylines,
)
from iris_viewer.widgets.phenotyping.ensemble_inspector_widgets import split_compartment_masks
from iris_viewer.widgets.phenotyping.ensemble_studio_dialog import HITLEnsembleStudioDialog
from iris_viewer.widgets.phenotyping.panel import PhenotyperPanelWidget
from iris_viewer.widgets.phenotyping.patch_gallery_widget import DiskBackedFOVPatchProvider

_TEST_COHORT_ROOT = Path("/Users/wwu/Documents/test")
_TEST_COHORT_XLSX = _TEST_COHORT_ROOT / "AOneCytoNoOverlap.xlsx"
_TEST_CHANNEL_XLSX = _TEST_COHORT_ROOT / "ES_TMA_BlockA_ChannelList.xlsx"
_TEST_IMG_FOLDER = _TEST_COHORT_ROOT / "A1_OnetoManyCytoNooverlap"
_REAL_TMA_AVAILABLE = (
    _TEST_COHORT_XLSX.exists()
    and _TEST_CHANNEL_XLSX.exists()
    and (_TEST_IMG_FOLDER / "A1_r1c3_ALL_NM_image.tiff").exists()
    and (_TEST_IMG_FOLDER / "A1_r1c3_ALL_NM_mask.tiff").exists()
)


@pytest.fixture(scope="session")
def qapp():
    """Ensure a QApplication instance is active for Qt tests."""
    return QApplication.instance() or QApplication([])


def _build_synthetic_round17_cohort(
    tmp_path: Path,
    *,
    n_per_core: int = 64,
    seed: int = 2027,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, np.ndarray], Dict[str, Tuple[float, float]]]:
    """Create a 2-sample synthetic cohort with 2-plane masks and 4 cell types."""
    rng = np.random.default_rng(seed)
    markers = ["DAPI", "TRITC", "CD3", "CD4", "CD8", "CD20", "CK"]
    prior = pd.DataFrame(
        {
            "CD3": [1.0, 1.0, 0.0, 0.0],
            "CD4": [1.0, 0.0, 0.0, 0.0],
            "CD8": [0.0, 1.0, 0.0, 0.0],
            "CD20": [0.0, 0.0, 1.0, 0.0],
            "CK": [0.0, 0.0, 0.0, 1.0],
        },
        index=pd.Index(
            ["CD4+ T cells", "CD8+ T cells", "B cells", "Epithelial cells"],
            name="CellTypes",
        ),
    )
    cts = list(prior.index)

    rows: List[Dict[str, Any]] = []
    images: Dict[str, np.ndarray] = {}

    for s_name in ("Sample_Alpha", "Sample_Beta"):
        img = rng.uniform(0.05, 0.25, size=(len(markers), 180, 180)).astype(np.float32)
        mask_2ch = np.zeros((2, 180, 180), dtype=np.int32)

        for obj_num in range(1, n_per_core + 1):
            ct = cts[(obj_num - 1) % len(cts)]
            sig = prior.loc[ct]
            slot = (obj_num - 1) % 16
            px = int(20 + (slot % 4) * 40)
            py = int(20 + (slot // 4) * 40)

            mask_2ch[0, py - 4 : py + 4, px - 4 : px + 4] = obj_num
            mask_2ch[1, py - 8 : py + 8, px - 8 : px + 8] = obj_num
            mask_2ch[1, py - 4 : py + 4, px - 4 : px + 4] = 0

            img[0, py - 6 : py + 6, px - 6 : px + 6] = 30.0
            if sig["CD3"] == 1:
                img[2, py - 6 : py + 6, px - 6 : px + 6] = 24.0
            if sig["CD4"] == 1:
                img[3, py - 6 : py + 6, px - 6 : px + 6] = 23.0
            if sig["CD8"] == 1:
                img[4, py - 6 : py + 6, px - 6 : px + 6] = 22.0
            if sig["CD20"] == 1:
                img[5, py - 6 : py + 6, px - 6 : px + 6] = 25.0
            if sig["CK"] == 1:
                img[6, py - 6 : py + 6, px - 6 : px + 6] = 26.0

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
                    "DAPI_mean": float(rng.normal(35.0, 1.5)),
                    "TRITC_mean": float(rng.normal(0.5, 0.1)),
                    "CD3_mean": max(
                        0.05, float(rng.normal(24.0 if sig["CD3"] == 1 else 0.4, 1.2))
                    ),
                    "CD4_mean": max(
                        0.05, float(rng.normal(23.0 if sig["CD4"] == 1 else 0.4, 1.2))
                    ),
                    "CD8_mean": max(
                        0.05, float(rng.normal(22.0 if sig["CD8"] == 1 else 0.4, 1.2))
                    ),
                    "CD20_mean": max(
                        0.05, float(rng.normal(25.0 if sig["CD20"] == 1 else 0.4, 1.2))
                    ),
                    "CK_mean": max(
                        0.05, float(rng.normal(26.0 if sig["CK"] == 1 else 0.4, 1.2))
                    ),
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


def _setup_round17_studio(
    tmp_path: Path,
    *,
    n_per_core: int = 64,
) -> Dict[str, Any]:
    """Create Viewer + Legend + Panel + Studio and run Stages 1-3 with plenty of LOW cells."""
    df_cohort, prior, images, fov_clims = _build_synthetic_round17_cohort(
        tmp_path, n_per_core=n_per_core
    )
    markers = ["DAPI", "TRITC", "CD3", "CD4", "CD8", "CD20", "CK"]
    custom_hex = {
        "DAPI": "#2979ff",
        "TRITC": "#9e9e9e",
        "CD3": "#00e5ff",
        "CD4": "#ab47bc",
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

    alpha_img = images["Sample_Alpha"]
    for ch_i, m in enumerate(markers):
        rgb = list(mcolors.to_rgb(custom_hex[m]))
        cmap = Colormap(np.array([[0, 0, 0, 0], rgb + [1.0]], dtype=np.float32), name=f"r17_{m}")
        lyr = viewer.add_image(
            alpha_img[ch_i],
            name=m,
            colormap=cmap,
            contrast_limits=list(fov_clims[m]),
            blending="additive",
            visible=(m in ("DAPI", "CD3")),
            metadata={"sample_name": "Sample_Alpha", "marker": m, "layer_type": "channel"},
        )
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
        "ctx": ctx,
        "panel": panel,
        "studio": studio,
        "prior": prior,
        "markers": markers,
    }


# ---------------------------------------------------------------------------
# 2a. Numeric Cluster IDs & Nuclear Counterstain Signature Exclusion
# ---------------------------------------------------------------------------


def test_round17_numeric_cluster_ids_nuclear_exclusion_and_focus_markers():
    """Verify 001/002 cluster IDs, nuclear counterstain exclusion, and focus marker selection."""
    for nuc_m in ("DAPI", "dapi", "Hoechst", "Hoechst33342", "DNA1", "DNA2", "Ir191", "HistoneH3"):
        assert is_nuclear_counterstain_marker(nuc_m) is True
    for bio_m in ("CD3", "CD4", "CD8", "CD20", "CK", "PanCK", "FoxP3"):
        assert is_nuclear_counterstain_marker(bio_m) is False

    # Direct signature check when nuclear counterstains have highest Z-scores
    sig_str, sig_summary = _format_marker_signature(
        ["DAPI", "Hoechst", "DNA1", "Ir191", "CD3", "CD4"],
        np.array([5.8, 5.2, 4.9, 4.7, 2.3, 1.9]),
    )
    assert sig_str == "CD3+ CD4+"
    assert "CD3" in sig_summary and "CD4" in sig_summary
    for banned in ("DAPI", "Hoechst", "DNA1", "Ir191"):
        assert banned not in sig_str
        assert banned not in sig_summary

    rng = np.random.default_rng(1701)
    rows: List[Dict[str, Any]] = []
    probs: List[List[float]] = []

    # Pop 1: nuclear markers calibrated highest via negative low cells vs high nuclear signal,
    # while CD3/CD4 define biological identity.
    for i in range(16):
        rows.append(
            {
                "cell_id": 100 + i,
                "Image": "Core_1",
                "DAPI": float(rng.normal(90.0, 2.0)),
                "Hoechst": float(rng.normal(80.0, 2.0)),
                "DNA1": float(rng.normal(75.0, 2.0)),
                "Ir191": float(rng.normal(70.0, 2.0)),
                "CD3": float(rng.normal(24.0, 0.6)),
                "CD4": float(rng.normal(22.0, 0.6)),
                "CD20": float(rng.normal(0.2, 0.05)),
                "CK": float(rng.normal(0.2, 0.05)),
                "candidate_label": "CD4+ T cells",
                "top2_candidates": "CD4+ T cells (54%) vs CD8+ T cells (38%)",
                "ensemble_confidence": 0.54,
                "ensemble_agreement": 0.50,
                "max_conflict_score": 0.30,
                "top2_prob_margin": 0.16,
                "review_status": "pending",
                "confidence_level": "LOW",
            }
        )
        probs.append([0.54, 0.38, 0.04, 0.04])

    # Pop 2: CD20+ CK+ with lower nuclear intensity so nuclear Z-scores dominate variance
    for i in range(16):
        rows.append(
            {
                "cell_id": 200 + i,
                "Image": "Core_1",
                "DAPI": float(rng.normal(4.0, 0.5)),
                "Hoechst": float(rng.normal(3.5, 0.5)),
                "DNA1": float(rng.normal(3.0, 0.5)),
                "Ir191": float(rng.normal(2.5, 0.5)),
                "CD3": float(rng.normal(0.2, 0.05)),
                "CD4": float(rng.normal(0.2, 0.05)),
                "CD20": float(rng.normal(26.0, 0.6)),
                "CK": float(rng.normal(25.0, 0.6)),
                "candidate_label": "B cells",
                "top2_candidates": "B cells (52%) vs Epithelial cells (41%)",
                "ensemble_confidence": 0.52,
                "ensemble_agreement": 0.50,
                "max_conflict_score": 0.25,
                "top2_prob_margin": 0.11,
                "review_status": "pending",
                "confidence_level": "LOW",
            }
        )
        probs.append([0.04, 0.03, 0.52, 0.41])

    df = pd.DataFrame(rows)
    all_markers = ["DAPI", "Hoechst", "DNA1", "Ir191", "CD3", "CD4", "CD20", "CK"]
    class_names = ["CD4+ T cells", "CD8+ T cells", "B cells", "Epithelial cells"]

    clusters = build_hitl_micro_clusters(
        df,
        markers=all_markers,
        ensemble_probs=np.asarray(probs, dtype=float),
        class_names=class_names,
        resolution=1.0,
        max_cluster_size=40,
        random_state=42,
    )
    assert len(clusters) >= 2
    assert clusters[0].cluster_id == "001"
    assert clusters[1].cluster_id == "002"
    for mc in clusters:
        assert re.fullmatch(r"\d{3}", mc.cluster_id)
        assert not mc.cluster_id.startswith("Bio-")
        assert not mc.cluster_id.startswith("MC-")
        assert not mc.display_name.startswith("Bio-")
        for nuclear_name in ("DAPI", "Hoechst", "DNA1", "Ir191"):
            assert nuclear_name not in mc.marker_signature
            assert nuclear_name not in mc.marker_summary
        assert any(m in mc.marker_signature for m in ("CD3", "CD4", "CD20", "CK"))

    # Legacy clustering mode preserves MC-xxx IDs
    legacy_clusters = build_hitl_micro_clusters(df, markers=all_markers, clustering_mode="legacy")
    assert legacy_clusters and legacy_clusters[0].cluster_id.startswith("MC-")

    # select_cluster_focus_markers picks DAPI + discriminating Top-1/Top-2 + signature markers
    prior_df = pd.DataFrame(
        {
            "CD3": [1.0, 1.0, 0.0, 0.0],
            "CD4": [1.0, 0.0, 0.0, 0.0],
            "CD8": [0.0, 1.0, 0.0, 0.0],
            "CD20": [0.0, 0.0, 1.0, 0.0],
            "CK": [0.0, 0.0, 0.0, 1.0],
        },
        index=["CD4+ T cells", "CD8+ T cells", "B cells", "Epithelial cells"],
    )
    focused = select_cluster_focus_markers(
        ["Hoechst", "DAPI", "TRITC", "CD3", "CD4", "CD8", "CD20", "CK"],
        prior_df=prior_df,
        candidate_label="CD4+ T cells",
        runner_up_label="CD8+ T cells",
        marker_signature="CD3+ CD4+ CD45+",
        max_lineage_markers=4,
    )
    assert focused[0] == "DAPI"
    assert "Hoechst" not in focused
    assert "CD4" in focused and "CD8" in focused
    assert "CD3" in focused
    assert "CD20" not in focused and "CK" not in focused and "TRITC" not in focused

    # Fallback when DAPI absent picks Hoechst, and without prior uses signature + expression
    focused_no_dapi = select_cluster_focus_markers(
        ["Hoechst", "CD3", "CD4", "CD20"],
        marker_signature="CD3+ CD4+",
        row_or_df=df.iloc[0].to_dict(),
    )
    assert focused_no_dapi[0] == "Hoechst"
    assert "CD3" in focused_no_dapi and "CD4" in focused_no_dapi


# ---------------------------------------------------------------------------
# 2b. Dual Nuclear (Solid) + Cytoplasm (Dashed) Contours on Read-Only ES TMA
# ---------------------------------------------------------------------------


def test_round17_split_compartment_masks_and_contour_styles_unit():
    """Verify 3D/2D/Dask compartment splitting and Solid/Dashed/Dotted/Hidden styling."""
    mask_2ch = np.zeros((2, 48, 48), dtype=np.int32)
    mask_2ch[0, 18:30, 18:30] = 7
    mask_2ch[1, 12:36, 12:36] = 7
    mask_2ch[1, 18:30, 18:30] = 0

    wc, nuc, has_nuc = split_compartment_masks(mask_2ch)
    assert has_nuc is True
    assert wc is not None and nuc is not None
    assert wc.shape == (48, 48) and nuc.shape == (48, 48)
    assert int(wc[24, 24]) == 7
    assert int(nuc[24, 24]) == 7
    assert int(nuc[14, 14]) == 0
    assert int(wc[14, 14]) == 7

    wc_hwc, nuc_hwc, has_hwc = split_compartment_masks(np.moveaxis(mask_2ch, 0, -1))
    assert has_hwc is True
    assert np.array_equal(wc, wc_hwc)
    assert np.array_equal(nuc, nuc_hwc)

    wc_da, nuc_da, has_da = split_compartment_masks(da.from_array(mask_2ch, chunks=(1, 24, 24)))
    assert has_da is True
    assert np.array_equal(wc, wc_da)
    assert np.array_equal(nuc, nuc_da)

    wc_2d, nuc_2d, has_2d = split_compartment_masks(wc)
    assert has_2d is False
    assert nuc_2d is None
    assert np.array_equal(wc_2d, wc)

    assert split_compartment_masks(None) == (None, None, False)

    square = np.array(
        [[10.0, 10.0], [10.0, 30.0], [30.0, 30.0], [30.0, 10.0], [10.0, 10.0]],
        dtype=np.float32,
    )
    solid = style_contour_polylines([square], "Solid")
    dashed = style_contour_polylines([square], "Dashed")
    dotted = style_contour_polylines([square], "Dotted")
    hidden = style_contour_polylines([square], "Hidden")
    assert len(solid) == 1
    assert len(dashed) > 4
    assert len(dotted) > len(dashed)
    assert hidden == []


@pytest.mark.skipif(
    not _REAL_TMA_AVAILABLE,
    reason="Read-only /Users/wwu/Documents/test A1_r1c3_ALL_NM files not present",
)
def test_round17_real_tma_dual_nuclear_cyto_contours_and_inplace_styles(qapp):
    """Verify dual Nuclear (Solid) + Cytoplasm (Dashed) contours on read-only ES TMA."""
    ch_df = pd.read_excel(_TEST_CHANNEL_XLSX)
    markers = [str(m).strip() for m in ch_df["markers"].tolist() if str(m).strip()]
    df_all = pd.read_excel(_TEST_COHORT_XLSX)
    c3_rows = df_all[df_all["file"] == "A1_r1c3_ALL_NM"].reset_index(drop=True)
    assert len(c3_rows) > 100

    # Read-only load of (2, H, W) A1_r1c3_ALL_NM_mask.tiff
    mask_path = _TEST_IMG_FOLDER / "A1_r1c3_ALL_NM_mask.tiff"
    raw_mask = tifffile.imread(str(mask_path))
    assert raw_mask.ndim == 3 and raw_mask.shape[0] == 2
    whole_cell, nuclear, has_nuc = split_compartment_masks(raw_mask)
    assert has_nuc is True
    assert whole_cell is not None and nuclear is not None
    assert whole_cell.shape == nuclear.shape == raw_mask.shape[1:]
    assert np.array_equal(nuclear, raw_mask[0])

    provider = DiskBackedFOVPatchProvider()
    provider.set_default_channel_names(markers)
    provider.set_external_folder(str(_TEST_IMG_FOLDER))

    row0 = c3_rows.iloc[0]
    bundle = provider.extract_patch_bundle(
        "A1_r1c3_ALL_NM",
        float(row0["voron_x"]),
        float(row0["voron_y"]),
        radius=45,
        channel_names_hint=markers,
    )
    assert bundle is not None
    assert bundle["has_nuclear_mask"] is True
    assert len(bundle["target_nuclear_polylines"]) >= 1
    assert len(bundle["target_cyto_polylines"]) >= 1

    batch_df = c3_rows.head(4).copy().reset_index(drop=True)
    viewer = napari.Viewer(show=False)
    state = ViewerAppState()
    state.features_df = batch_df
    state.master_df = batch_df.copy()
    state.markers = list(markers)
    state.current_sample_name = "A1_r1c3_ALL_NM"
    ctx = AppContext(viewer=viewer, state=state)

    studio = HITLEnsembleStudioDialog(df=batch_df, ctx=ctx)
    studio._patch_provider = provider
    studio.canvas_grid_ctrl.set_provider(provider)
    ctrl = studio.canvas_grid_ctrl
    try:
        assert ctrl.nuclear_contour_style == "Solid"
        assert ctrl.cyto_contour_style == "Dashed"
        assert studio.combo_nuclear_style.currentText() == "Solid"
        assert studio.combo_cyto_style.currentText() == "Dashed"

        assert ctrl.project_grid(
            GRID_MODE_SELECTED_CLUSTER,
            batch_df,
            markers=markers,
            reset_camera=True,
        )
        qapp.processEvents()

        assert len(ctrl._raw_target_nuclear_paths) >= 4
        assert len(ctrl._raw_target_cyto_paths) >= 4
        expected_default = len(
            style_contour_polylines(ctrl._raw_target_nuclear_paths, "Solid")
        ) + len(style_contour_polylines(ctrl._raw_target_cyto_paths, "Dashed"))
        assert len(ctrl._target_contour_layer.data) == expected_default
        assert len(ctrl._target_contour_layer.data) > (
            len(ctrl._raw_target_nuclear_paths) + len(ctrl._raw_target_cyto_paths)
        )

        tgt_lyr = ctrl._target_contour_layer
        nb_lyr = ctrl._neighbor_contour_layer
        cam_center = tuple(float(v) for v in viewer.camera.center)
        cam_zoom = float(viewer.camera.zoom)

        # Dotted nuclear + Hidden cytoplasm updates in-place without recreating layers or moving camera
        studio.set_compartment_contour_styles("Dotted", "Hidden")
        qapp.processEvents()
        assert ctrl.nuclear_contour_style == "Dotted"
        assert ctrl.cyto_contour_style == "Hidden"
        assert ctrl._target_contour_layer is tgt_lyr
        assert ctrl._neighbor_contour_layer is nb_lyr
        assert tuple(float(v) for v in viewer.camera.center) == pytest.approx(cam_center, abs=1e-6)
        assert float(viewer.camera.zoom) == pytest.approx(cam_zoom, abs=1e-6)
        expected_dotted_nuc = len(
            style_contour_polylines(ctrl._raw_target_nuclear_paths, "Dotted")
        )
        assert len(ctrl._target_contour_layer.data) == expected_dotted_nuc
        assert ctrl._target_contour_layer.visible is True

        # Solid nuclear + Solid cytoplasm updates in-place without recreating layers or moving camera
        studio.set_compartment_contour_styles("Solid", "Solid")
        qapp.processEvents()
        assert ctrl.nuclear_contour_style == "Solid"
        assert ctrl.cyto_contour_style == "Solid"
        assert ctrl._target_contour_layer is tgt_lyr
        assert ctrl._neighbor_contour_layer is nb_lyr
        assert tuple(float(v) for v in viewer.camera.center) == pytest.approx(cam_center, abs=1e-6)
        assert float(viewer.camera.zoom) == pytest.approx(cam_zoom, abs=1e-6)
        assert len(ctrl._target_contour_layer.data) == (
            len(ctrl._raw_target_nuclear_paths) + len(ctrl._raw_target_cyto_paths)
        )

        # Hidden + Hidden hides contour layers in-place
        studio.set_compartment_contour_styles("Hidden", "Hidden")
        qapp.processEvents()
        assert ctrl._target_contour_layer is tgt_lyr
        assert ctrl._target_contour_layer.visible is False
        assert ctrl._neighbor_contour_layer.visible is False
    finally:
        ctrl.exit_grid()
        studio.close()
        viewer.close()
        qapp.processEvents()


# ---------------------------------------------------------------------------
# 2c. Configurable Rows x Cols, Row Gap Header Spacing & Removed All Micro-Clusters
# ---------------------------------------------------------------------------


def test_round17_rows_cols_row_gap_and_removed_all_clusters(qapp, tmp_path):
    """Verify CANVAS_GRID_MODES, 2x3 Rows x Cols layout, >=26px row gap, and Marker Split cols."""
    assert CANVAS_GRID_MODES == (GRID_MODE_SELECTED_CLUSTER, GRID_MODE_MARKER_SPLIT)
    assert CONTOUR_LINE_STYLES == ("Solid", "Dashed", "Dotted", "Hidden")
    assert GRID_MODE_ALL_CLUSTERS not in CANVAS_GRID_MODES

    env = _setup_round17_studio(tmp_path, n_per_core=64)
    viewer = env["viewer"]
    panel = env["panel"]
    studio = env["studio"]
    ctrl = studio.canvas_grid_ctrl
    assert isinstance(ctrl, CanvasPatchGridController)

    try:
        studio_modes = [
            studio.combo_canvas_grid_mode.itemText(i)
            for i in range(studio.combo_canvas_grid_mode.count())
        ]
        dock_modes = [
            panel.combo_dock_grid_mode.itemText(i)
            for i in range(panel.combo_dock_grid_mode.count())
        ]
        assert studio_modes == ["Selected Cluster", "Marker Split"]
        assert dock_modes == ["Selected Cluster", "Marker Split"]
        assert "All Micro-Clusters" not in studio_modes
        assert "All Micro-Clusters" not in dock_modes

        studio.show_stage_tab(3)
        studio.combo_queue_mode.setCurrentText("Expression Clusters")
        studio.combo_review_status.setCurrentText("Pending LOW")
        qapp.processEvents()

        # Select a cluster with >= 6 cells so 2x3 page fills 6 tiles
        target_row = next(
            (i for i, mc in enumerate(studio._displayed_clusters) if mc.n_cells >= 6), 0
        )
        assert studio._displayed_clusters[target_row].n_cells >= 6
        studio.table_review_queue.selectRow(target_row)
        studio.table_review_queue.setCurrentCell(target_row, 0)
        qapp.processEvents()

        assert studio.show_on_iris_canvas(GRID_MODE_SELECTED_CLUSTER) is True
        qapp.processEvents()

        studio.set_grid_dimensions(2, 3)
        qapp.processEvents()

        assert studio.spin_grid_rows.value() == 2
        assert studio.spin_grid_cols.value() == 3
        assert studio.spin_stage2_grid_rows.value() == 2
        assert studio.spin_stage2_grid_cols.value() == 3
        assert ctrl.grid_rows == 2
        assert ctrl.grid_cols == 3
        assert ctrl.max_tiles_per_page == 6
        assert len(ctrl.tiles) == 6

        # Verify 2 rows x 3 cols geometry and vertical gap >= 26 px
        y0_r0, x0_r0, y1_r0, _x1_r0 = ctrl.tiles[0]["bbox"]
        y0_r0_c2, x0_r0_c2, _, _ = ctrl.tiles[2]["bbox"]
        y0_r1, x0_r1, _y1_r1, _x1_r1 = ctrl.tiles[3]["bbox"]
        side = y1_r0 - y0_r0
        assert y0_r0 == y0_r0_c2
        assert x0_r0 == x0_r1
        assert x0_r0_c2 > x0_r0
        assert (y0_r1 - (y0_r0 + side)) >= 26
        assert ctrl.row_gap >= 26

        # Marker Split lays out 3 columns (row 0 has tiles 0..2, row 1 starts at tile 3)
        assert studio.show_on_iris_canvas(GRID_MODE_MARKER_SPLIT) is True
        qapp.processEvents()
        assert len(ctrl.tiles) >= 6
        ms_y0_r0, ms_x0_r0, ms_y1_r0, _ = ctrl.tiles[0]["bbox"]
        ms_y0_r0_c2, ms_x0_r0_c2, _, _ = ctrl.tiles[2]["bbox"]
        ms_y0_r1, ms_x0_r1, _, _ = ctrl.tiles[3]["bbox"]
        ms_side = ms_y1_r0 - ms_y0_r0
        assert ms_y0_r0 == ms_y0_r0_c2
        assert ms_x0_r0_c2 > ms_x0_r0
        assert ms_x0_r1 == ms_x0_r0
        assert (ms_y0_r1 - (ms_y0_r0 + ms_side)) >= 26

        # Step 2 Selected Type Grid uses 2x3 = 6 tiles per batch
        studio.show_stage_tab(1)
        studio.combo_stage2_canvas_mode.setCurrentText("Selected Type Grid")
        assert studio._on_stage2_show_canvas_clicked() is True
        qapp.processEvents()
        assert len(ctrl.tiles) == 6
    finally:
        ctrl.exit_grid()
        studio.close()
        panel.close()
        viewer.close()
        qapp.processEvents()


# ---------------------------------------------------------------------------
# 2d. Floating CanvasPatchReviewHUD, Paint-Outlier, Context Menu & Auto-Channels
# ---------------------------------------------------------------------------


def test_round17_canvas_hud_paint_outlier_context_menu_and_auto_channels(qapp, tmp_path):
    """Verify CanvasPatchReviewHUD, Paint Tile + Accept, context menu, and Auto-Channels."""
    env = _setup_round17_studio(tmp_path, n_per_core=64)
    viewer = env["viewer"]
    panel = env["panel"]
    studio = env["studio"]
    ctrl = studio.canvas_grid_ctrl
    assert isinstance(ctrl, CanvasPatchGridController)

    try:
        # Stage 2 projection hides Stage 4 review controls on HUD
        studio.show_stage_tab(1)
        assert studio._on_stage2_show_canvas_clicked() is True
        qapp.processEvents()
        assert isinstance(ctrl.hud, CanvasPatchReviewHUD)
        assert not ctrl.hud.isHidden()
        assert ctrl.hud_review_mode is False
        assert ctrl.hud.review_controls_widget.isHidden() is True

        # Stage 4 projection enables Stage 4 review HUD
        studio.show_stage_tab(3)
        studio.combo_queue_mode.setCurrentText("Expression Clusters")
        studio.combo_review_status.setCurrentText("Pending LOW")
        qapp.processEvents()

        # Find a cluster with >= 4 cells and distinct runner-up
        target_row = next(
            (
                i
                for i, mc in enumerate(studio._displayed_clusters)
                if mc.n_cells >= 4
                and mc.runner_up_label
                and mc.runner_up_label != mc.candidate_label
                and mc.runner_up_label != "Mixed Runner-Up"
            ),
            0,
        )
        mc_paint = studio._displayed_clusters[target_row]
        assert mc_paint.n_cells >= 4
        studio.table_review_queue.selectRow(target_row)
        studio.table_review_queue.setCurrentCell(target_row, 0)
        qapp.processEvents()

        assert studio.show_on_iris_canvas(GRID_MODE_SELECTED_CLUSTER) is True
        qapp.processEvents()

        hud = ctrl.hud
        assert hud is not None
        assert not hud.isHidden()
        assert ctrl.hud_review_mode is True
        assert not hud.review_controls_widget.isHidden()

        hud_txt = hud.lbl_hud_target.text()
        assert hud_txt and "Grid Active" not in hud_txt
        assert not re.search(r"\b(?:Bio|MC)-\d+\b", hud_txt)
        assert not re.search(r"\bC\d{3,}\b", hud_txt)
        assert hud.btn_hud_accept.text().startswith("Accept: ")
        if (
            mc_paint.runner_up_label
            and mc_paint.runner_up_label != mc_paint.candidate_label
            and mc_paint.runner_up_label != "Mixed Runner-Up"
        ):
            assert hud.btn_hud_runner_up.text().startswith("Runner-Up: ")

        # 1. Paint Tile mode: two-way sync + click tile 1 paints ONLY tile 1 green (#66BB6A)
        paint_label = "Outlier_Custom_Type"
        studio.combo_adjudicate_label.setCurrentText(paint_label)
        studio.btn_paint_tiles_mode.click()
        qapp.processEvents()
        assert ctrl.paint_mode_enabled is True
        assert hud.btn_hud_paint.isChecked() is True

        # Reverse sync via HUD Paint button off & back on
        hud.btn_hud_paint.click()
        qapp.processEvents()
        assert studio.btn_paint_tiles_mode.isChecked() is False
        assert ctrl.paint_mode_enabled is False
        hud.btn_hud_paint.click()
        qapp.processEvents()
        assert studio.btn_paint_tiles_mode.isChecked() is True
        assert ctrl.paint_mode_enabled is True

        t1_y0, t1_x0, t1_y1, t1_x1 = ctrl.tiles[1]["bbox"]
        tile1_df_idx = ctrl.tiles[1]["row"]["_studio_df_idx"]
        other_df_idxs = [idx for idx in mc_paint.member_df_indices if idx != tile1_df_idx]
        assert len(other_df_idxs) >= 3

        ctrl._on_viewer_mouse_click(
            SimpleNamespace(modifiers=()),
            0.5 * (t1_y0 + t1_y1),
            0.5 * (t1_x0 + t1_x1),
        )
        qapp.processEvents()

        assert ctrl._painted_tiles == {1: paint_label}
        edge_hexes = [mcolors.to_hex(c).lower() for c in ctrl._tile_frame_layer.edge_color]
        assert edge_hexes[1] == "#66bb6a"
        assert ctrl.tiles[1]["label"].startswith(f"[{paint_label}] ")
        assert studio.df_working.at[tile1_df_idx, "review_status"] == "reviewed"
        assert studio.df_working.at[tile1_df_idx, "human_label"] == paint_label
        assert (studio.df_working.loc[other_df_idxs, "review_status"] != "reviewed").all()

        # 1-click HUD Accept adjudicates remaining pending cells while preserving painted outlier
        hud.btn_hud_accept.click()
        qapp.processEvents()
        assert studio.df_working.at[tile1_df_idx, "human_label"] == paint_label
        assert (studio.df_working.loc[other_df_idxs, "review_status"] == "reviewed").all()
        assert (studio.df_working.loc[other_df_idxs, "human_label"] == mc_paint.candidate_label).all()

        # 2. HUD Runner-Up adjudication on next pending cluster
        assert len(studio._displayed_clusters) >= 1
        ru_row = next(
            (
                i
                for i, mc in enumerate(studio._displayed_clusters)
                if mc.n_cells >= 2
                and mc.runner_up_label
                and mc.runner_up_label != mc.candidate_label
                and mc.runner_up_label != "Mixed Runner-Up"
            ),
            0,
        )
        mc_ru = studio._displayed_clusters[ru_row]
        studio.table_review_queue.selectRow(ru_row)
        studio.table_review_queue.setCurrentCell(ru_row, 0)
        qapp.processEvents()
        assert studio.show_on_iris_canvas(GRID_MODE_SELECTED_CLUSTER) is True
        qapp.processEvents()

        expected_ru = mc_ru.runner_up_label
        ru_member_idxs = list(mc_ru.member_df_indices)
        hud.btn_hud_runner_up.click()
        qapp.processEvents()
        assert (studio.df_working.loc[ru_member_idxs, "review_status"] == "reviewed").all()
        if expected_ru and expected_ru != "Mixed Runner-Up":
            assert (studio.df_working.loc[ru_member_idxs, "human_label"] == expected_ru).all()

        # 3. Right-click build_tile_context_menu triggers tile outlier assignment without blocking
        ctx_row = next(
            (i for i, mc in enumerate(studio._displayed_clusters) if mc.n_cells >= 3), 0
        )
        mc_ctx = studio._displayed_clusters[ctx_row]
        studio.table_review_queue.selectRow(ctx_row)
        studio.table_review_queue.setCurrentCell(ctx_row, 0)
        qapp.processEvents()
        assert studio.show_on_iris_canvas(GRID_MODE_SELECTED_CLUSTER) is True
        qapp.processEvents()

        menu = ctrl.build_tile_context_menu(1)
        assert isinstance(menu, QMenu)
        action_texts = [act.text() for act in menu.actions() if act.text()]
        assert "Accept Tile(s)" in action_texts
        assert "Assign Runner-Up" in action_texts
        assert "Mark Tile(s) Unassigned" in action_texts
        assert "Assign Phenotype" in action_texts
        assert "Focus Defining Channels" in action_texts

        tile1_ctx_df_idx = ctrl.tiles[1]["row"]["_studio_df_idx"]
        other_ctx_idxs = [idx for idx in mc_ctx.member_df_indices if idx != tile1_ctx_df_idx]
        act_unass = next(a for a in menu.actions() if a.text() == "Mark Tile(s) Unassigned")
        act_unass.trigger()
        qapp.processEvents()
        assert studio.df_working.at[tile1_ctx_df_idx, "review_status"] == "reviewed"
        assert studio.df_working.at[tile1_ctx_df_idx, "confidence_level"] == "VERIFIED_UNASSIGNED"
        assert studio.df_working.at[tile1_ctx_df_idx, "human_label"] == "Unassigned"
        assert (studio.df_working.loc[other_ctx_idxs, "review_status"] != "reviewed").all()

        # 4. focus_defining_channels & Auto-Channels toggle
        for m in ctrl.available_channels():
            ctrl.set_channel_params(m, visible=True)
        focused = studio.focus_defining_channels()
        qapp.processEvents()
        non_focused = [m for m in ctrl.available_channels() if m not in focused]
        assert "DAPI" in focused
        assert non_focused
        for m in focused:
            assert ctrl._channel_layers[m].visible is True
        for m in non_focused:
            assert ctrl._channel_layers[m].visible is False

        studio.chk_auto_focus_channels.setChecked(True)
        qapp.processEvents()
        assert hud.chk_hud_auto_channels.isChecked() is True
        for m in ctrl.available_channels():
            ctrl.set_channel_params(m, visible=True)
        assert studio.show_on_iris_canvas(GRID_MODE_SELECTED_CLUSTER) is True
        qapp.processEvents()
        assert ctrl._channel_layers["DAPI"].visible is True
        assert any(
            ctrl._channel_layers[m].visible is False for m in ctrl.available_channels()
        )

        assert studio.exit_iris_canvas_grid() is True
        qapp.processEvents()
        assert hud.isHidden() is True
    finally:
        ctrl.exit_grid()
        studio.close()
        panel.close()
        viewer.close()
        qapp.processEvents()


# ---------------------------------------------------------------------------
# 2e. Docked Panel Sync (panel.py)
# ---------------------------------------------------------------------------


def test_round17_docked_panel_two_way_sync(qapp, tmp_path):
    """Verify Rows x Cols, Nuc/Cyto styles, Focus Channels, dynamic labels, and numeric IDs."""
    env = _setup_round17_studio(tmp_path, n_per_core=64)
    viewer = env["viewer"]
    panel = env["panel"]
    studio = env["studio"]
    ctrl = studio.canvas_grid_ctrl
    assert isinstance(ctrl, CanvasPatchGridController)

    try:
        studio.show_stage_tab(3)
        studio.combo_queue_mode.setCurrentText("Expression Clusters")
        studio.combo_review_status.setCurrentText("Pending LOW")
        qapp.processEvents()

        assert [
            panel.combo_dock_grid_mode.itemText(i)
            for i in range(panel.combo_dock_grid_mode.count())
        ] == ["Selected Cluster", "Marker Split"]

        panel.btn_dock_show_grid.click()
        qapp.processEvents()
        assert ctrl.is_active is True

        # Dock -> Studio: Rows x Cols
        panel.spin_hitl_dock_rows.setValue(2)
        panel.spin_hitl_dock_cols.setValue(3)
        qapp.processEvents()
        assert studio.spin_grid_rows.value() == 2
        assert studio.spin_grid_cols.value() == 3
        assert studio.spin_stage2_grid_rows.value() == 2
        assert studio.spin_stage2_grid_cols.value() == 3
        assert ctrl.grid_rows == 2 and ctrl.grid_cols == 3

        # Studio -> Dock reverse sync: Rows x Cols
        studio.set_grid_dimensions(3, 5)
        qapp.processEvents()
        assert panel.spin_hitl_dock_rows.value() == 3
        assert panel.spin_hitl_dock_cols.value() == 5

        # Dock -> Studio: Nuc / Cyto styles
        panel.combo_hitl_dock_nuc_style.setCurrentText("Dotted")
        panel.combo_hitl_dock_cyto_style.setCurrentText("Hidden")
        qapp.processEvents()
        assert studio.combo_nuclear_style.currentText() == "Dotted"
        assert studio.combo_cyto_style.currentText() == "Hidden"
        assert ctrl.nuclear_contour_style == "Dotted"
        assert ctrl.cyto_contour_style == "Hidden"

        # Studio -> Dock reverse sync: Nuc / Cyto styles
        studio.set_compartment_contour_styles("Solid", "Dashed")
        qapp.processEvents()
        assert panel.combo_hitl_dock_nuc_style.currentText() == "Solid"
        assert panel.combo_hitl_dock_cyto_style.currentText() == "Dashed"

        # Dock Focus Channels button activates DAPI + defining channels
        for m in ctrl.available_channels():
            ctrl.set_channel_params(m, visible=True)
        panel.btn_hitl_dock_focus_channels.click()
        qapp.processEvents()
        assert ctrl._channel_layers["DAPI"].visible is True
        assert any(
            ctrl._channel_layers[m].visible is False for m in ctrl.available_channels()
        )

        # Dynamic Accept / Runner-Up labels, tooltips & sanitized numeric cluster IDs
        studio.reviewStateChanged.emit(
            {
                "has_queue": True,
                "grid_active": True,
                "grid_mode": "Selected Cluster",
                "grid_rows": 3,
                "grid_cols": 5,
                "nuclear_contour_style": "Solid",
                "cyto_contour_style": "Dashed",
                "candidate_label": "CD8+ T cells",
                "runner_up_label": "CD4+ T cells",
                "display_name": "CD3+ CD8+ | CD8+ T cells (54%) / CD4+ T cells (41%)",
                "top2_summary": "CD8+ T cells (54%) / CD4+ T cells (41%)",
                "target_summary": "MC-007: C1234 | CD8+ T cells (54%)",
                "canvas_nav_text": "Bio-001 Pg 1/2 (16 cells)",
                "n_verified": 3,
            }
        )
        qapp.processEvents()

        assert panel.btn_dock_accept.text() == "Accept: CD8+ T cells"
        assert "CD8+ T cells" in panel.btn_dock_accept.toolTip()
        assert panel.btn_dock_runner_up.text() == "Runner-Up: CD4+ T cells"
        assert "CD4+ T cells" in panel.btn_dock_runner_up.toolTip()
        assert not panel.btn_dock_accept.text().endswith("...")

        lbl_txt = panel.lbl_dock_review_target.text()
        assert "001" in lbl_txt
        assert "Bio-" not in lbl_txt
        assert "MC-007" not in lbl_txt
        assert "C1234" not in lbl_txt

        # Empty candidate / runner-up resets button captions cleanly
        studio.reviewStateChanged.emit(
            {
                "has_queue": False,
                "grid_active": False,
                "candidate_label": "",
                "runner_up_label": "",
            }
        )
        qapp.processEvents()
        assert panel.btn_dock_accept.text() == "Accept"
        assert panel.btn_dock_runner_up.text() == "Runner-Up"
    finally:
        ctrl.exit_grid()
        studio.close()
        panel.close()
        viewer.close()
        qapp.processEvents()
