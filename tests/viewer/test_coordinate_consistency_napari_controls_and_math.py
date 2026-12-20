"""Comprehensive tests for Napari CN controls sync, global coordinate/scale consistency, and math/security invariants."""
from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import anndata as ad
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import tifffile
from napari.utils.colormaps import Colormap, DirectLabelColormap
from qtpy.QtCore import Qt
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QHBoxLayout, QLabel, QPushButton

from iris_analyzer.density import ROISpec, compute_cell_density
from iris_analyzer.graph import build_spatial_graph, compute_concentric_neighbor_layers
from iris_analyzer.interactions import (
    _empty_cozi_accums,
    _finalize_cozi_arrays,
    _update_cozi_accums_from_batch,
    compute_spatial_co_occurrence,
    run_cozi_interactions,
    run_pairwise_interactions,
)
from iris_analyzer.proportion import (
    compute_cell_proportions,
    compute_local_shannon_diversity,
    compute_sample_diversity,
)
from iris_analyzer.widgets.analyzer_panel import IrisAnalyzerPanelWidget
from iris_analyzer.widgets.density_widget import GEOMETRY_CENTROID, GEOMETRY_MASK, GEOMETRY_VORONOI
from iris_analyzer.widgets.interactions_widget import OVERLAY_NND
from iris_analyzer.widgets.neighborhoods_widget import (
    METHOD_MOVING_WINDOW,
    METHOD_SPATIAL_LDA,
    OVERLAY_DISCRETE,
    OVERLAY_ENTROPY,
    OVERLAY_TOPIC_PROB,
)
from iris_common.anndata_io import anndata_to_dataframe, dataframe_to_anndata
from iris_common.engine.statistics import run_group_comparison
from iris_phenotyper.clustering import build_jaccard_connectivities
from iris_phenotyper.hitl_ensemble import (
    HITLEnsembleConfig,
    ensure_derived_features,
    evaluate_certainty_tiers,
    run_stage1_seed_selection,
    run_stage3_ensemble,
    train_stage2_models,
)
from iris_phenotyper.hitl_ensemble.stage3_ensemble import predict_ensemble_with_triage
from iris_viewer.app.controller import ViewerController
from iris_viewer.app.services.image_service import standardize_directory_samples
from iris_viewer.engine.feature_extraction import extract_cell_features
from iris_viewer.io.data_adapter import IrisDataAdapter, IrisPhenotypeMapper
from iris_viewer.io.loaders import discover_sample_sources
from iris_viewer.io.mask_store import (
    save_annotated_regions_mask_for_sample,
    save_companion_sample_mask,
    save_exclusion_mask_for_sample,
    save_pipeline_mask_for_sample,
    save_region_annotations_for_sample,
)
from iris_viewer.widgets.phenotyping.ensemble_inspector_widgets import PriorMarkerMatrixWidget
from iris_viewer.widgets.phenotyping.ensemble_studio_dialog import HITLEnsembleStudioDialog


def _pump_until(qapp: Any, predicate: Any, timeout_s: float = 15.0) -> None:
    """Process Qt events until *predicate()* returns True or timeout expires."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        qapp.processEvents()
        if predicate():
            return
        QTest.qWait(25)
    qapp.processEvents()
    assert predicate(), "Timed out waiting for async Qt condition."


def _close_controller(qapp: Any, ctrl: Optional[ViewerController]) -> None:
    """Drain active workers, close child popups, and tear down ViewerController."""
    if ctrl is None:
        return
    try:
        ap = getattr(ctrl, "analyzer_panel", None)
        if ap is not None:
            dlg = getattr(ap, "batch_export_dialog", None)
            if dlg is not None:
                dlg.close()
            for attr in (
                "density_widget",
                "proportion_widget",
                "interactions_widget",
                "neighborhoods_widget",
            ):
                sub = getattr(ap, attr, None)
                pop = getattr(sub, "popup_dialog", None) if sub is not None else None
                if pop is not None:
                    pop.close()
        pp = getattr(ctrl, "phenotyper_panel", None)
        if pp is not None:
            for attr in ("ensemble_studio_dialog", "iris_grid_dialog"):
                dlg = getattr(pp, attr, None)
                if dlg is not None:
                    dlg.close()
    except Exception:
        pass
    try:
        QTest.qWait(260)
        qapp.processEvents()
    except Exception:
        pass
    try:
        _pump_until(qapp, lambda: len(getattr(ctrl, "_active_workers", [])) == 0, timeout_s=8.0)
    except AssertionError:
        pass
    try:
        ctrl.viewer.close()
    finally:
        qapp.processEvents()


def _create_synthetic_ome_tiffs(
    img_dir: Path,
    sample_names: Sequence[str],
    markers: Sequence[str] = ("CD3", "CD8"),
    shape: Tuple[int, int] = (64, 64),
    physical_size_x: Optional[float] = None,
) -> Path:
    """Write deterministic compact CYX OME-TIFFs, optionally embedding PhysicalSizeX."""
    img_dir.mkdir(parents=True, exist_ok=True)
    h, w = int(shape[0]), int(shape[1])
    yy, xx = np.mgrid[0:h, 0:w]
    for s_idx, sname in enumerate(sample_names):
        arr = np.zeros((len(markers), h, w), dtype=np.uint16)
        for ch_idx in range(len(markers)):
            base = 200 * (s_idx + 1) + 50 * (ch_idx + 1)
            arr[ch_idx] = (base + ((xx * 3 + yy * 5 + ch_idx * 40) % 400)).astype(np.uint16)
        meta: Dict[str, Any] = {"axes": "CYX", "Channel": {"Name": list(markers)}}
        if physical_size_x is not None:
            meta["PhysicalSizeX"] = float(physical_size_x)
            meta["PhysicalSizeXUnit"] = "\u00b5m"
            meta["PhysicalSizeY"] = float(physical_size_x)
            meta["PhysicalSizeYUnit"] = "\u00b5m"
        tifffile.imwrite(
            img_dir / f"{sname}.ome.tif",
            arr,
            photometric="minisblack",
            metadata=meta,
        )
    return img_dir


def _build_grid_cells_and_masks(
    sample_names: Sequence[str],
    *,
    grid_n: int = 4,
    spacing_px: float = 12.0,
    origin_px: float = 12.0,
    shape: Tuple[int, int] = (64, 64),
    disk_radius: float = 3.0,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """Build deterministic cell table rows and non-overlapping nuclear segmentation masks."""
    h, w = int(shape[0]), int(shape[1])
    yy, xx = np.mgrid[0:h, 0:w]
    rows: List[Dict[str, Any]] = []
    masks: Dict[str, np.ndarray] = {}

    for s_idx, sname in enumerate(sample_names):
        mask_2d = np.zeros((h, w), dtype=np.uint16)
        obj_num = 1
        for iy in range(grid_n):
            for ix in range(grid_n):
                if ix < grid_n // 2:
                    ct = "Tumor"
                elif (ix + iy + s_idx) % 2 == 0:
                    ct = "CD8_T"
                else:
                    ct = "Macrophage"
                px = origin_px + ix * spacing_px
                py = origin_px + iy * spacing_px
                dist2 = (yy - py) ** 2 + (xx - px) ** 2
                mask_2d[dist2 <= disk_radius ** 2] = obj_num
                rows.append(
                    {
                        "Image": sname,
                        "ObjectNumber": obj_num,
                        "Pos_X": float(px),
                        "Pos_Y": float(py),
                        "cell_type": ct,
                        "CD3": 120.0 if ct == "CD8_T" else 25.0,
                        "CD8": 95.0 if ct == "CD8_T" else (45.0 if ct == "Macrophage" else 15.0),
                    }
                )
                obj_num += 1
        masks[sname] = mask_2d

    return pd.DataFrame(rows), masks


def _bind_directory_to_controller(
    ctrl: ViewerController,
    img_dir: Path,
    markers: Sequence[str],
) -> List[str]:
    """Bind *img_dir* sample sources into *ctrl* without interactive dialogs."""
    sources = discover_sample_sources(img_dir)
    sample_names = sorted(sources.keys())
    ctrl.state.image_dir = img_dir
    ctrl.state.sample_sources = sources
    ctrl.state.markers = list(markers)
    ctrl.state.file_map = standardize_directory_samples(sources, None, list(markers))
    ctrl.state._directory_loaded_once = True
    ctrl.control_widget.lbl_dir_path.setText(str(img_dir))
    ctrl.control_widget.update_sample_list(sample_names)
    ctrl.comparison_widget.update_sample_list(sample_names)
    ctrl.segmentation_panel.update_channel_dropdowns(list(markers))
    return sample_names


def _extract_canvas_legend_entries(canvas_legend: Any) -> Dict[str, str]:
    """Extract ``{label_text: hex_color}`` rows currently rendered in Active Legend."""
    entries: Dict[str, str] = {}
    root_layout = getattr(canvas_legend, "layout", None)
    if root_layout is None:
        return entries
    for idx in range(root_layout.count()):
        item = root_layout.itemAt(idx)
        sub = item.layout() if item is not None else None
        if not isinstance(sub, QHBoxLayout):
            continue
        labels = [
            sub.itemAt(j).widget()
            for j in range(sub.count())
            if sub.itemAt(j) is not None and isinstance(sub.itemAt(j).widget(), QLabel)
        ]
        if len(labels) < 2:
            continue
        swatch_lbl, name_lbl = labels[0], labels[1]
        m = re.search(r"background-color:\s*(#[0-9A-Fa-f]{6})", swatch_lbl.styleSheet())
        if m:
            entries[name_lbl.text()] = m.group(1).lower()
    return entries


def test_pillar_a_cn_legend_double_click_napari_controls_and_two_way_sync(
    qapp: Any, tmp_path: Path
) -> None:
    """Verify Legend CN double-click opens Napari controls, seg mask isolation, two-way CN sync, and no stale colormap overwrite."""
    markers = ("CD3", "CD8")
    sample_names = ["S1", "S2"]
    img_dir = _create_synthetic_ome_tiffs(
        tmp_path / "images", sample_names, markers=markers, shape=(64, 64)
    )
    df_ann, masks_by_sample = _build_grid_cells_and_masks(
        sample_names, grid_n=4, spacing_px=12.0, origin_px=12.0, shape=(64, 64), disk_radius=3.0
    )
    for sname, mask_2d in masks_by_sample.items():
        save_companion_sample_mask(
            img_dir,
            sname,
            mask_2d,
            mask_root=img_dir / "iris_masks",
            source_pipeline="synthetic",
        )
    anno_csv = tmp_path / "cells.csv"
    df_ann.to_csv(anno_csv, index=False)

    ctrl = ViewerController()
    try:
        QTest.qWait(260)
        qapp.processEvents()
        ctrl.control_widget.chk_canvas_legend.setChecked(True)
        _bind_directory_to_controller(ctrl, img_dir, markers)
        ctrl.multi_sample_svc.add_samples_to_canvas(sample_names)
        _pump_until(
            qapp,
            lambda: len(ctrl._active_workers) == 0
            and set(sample_names).issubset(ctrl.state.multi_sample_images.keys()),
        )
        ctrl.annotation_svc.load_annotation_file(str(anno_csv), show_dialog=False)
        qapp.processEvents()

        ctrl.analyzer_panel.switch_tab(3)
        nw = ctrl.analyzer_panel.neighborhoods_widget
        nw.set_method(METHOD_MOVING_WINDOW)
        nw.spin_mw_niches.setValue(3)
        nw.spin_mw_k.setValue(4)
        nw.combo_overlay_mode.setCurrentText(OVERLAY_DISCRETE)
        nw.combo_render_geometry.setCurrentText(GEOMETRY_MASK)
        nw.extract_neighborhoods(sync=True)
        qapp.processEvents()

        cn_lbl_layers = [
            lyr
            for lyr in ctrl.viewer.layers
            if isinstance(getattr(lyr, "metadata", None), dict)
            and lyr.metadata.get("iris_neighborhood_overlay")
            and lyr.__class__.__name__ == "Labels"
        ]
        assert len(cn_lbl_layers) == 2
        cn_s1 = next(lyr for lyr in cn_lbl_layers if lyr.metadata.get("sample_name") == "S1")
        cn_s2 = next(lyr for lyr in cn_lbl_layers if lyr.metadata.get("sample_name") == "S2")

        # Double-clicking CN 0 and CN 1 rows selects CN Labels, sets selected_label, and shows dockLayerControls
        cn0_row = next(r for r in ctrl.legend_widget.cn_rows if getattr(r, "_cn_id", None) == 0)
        cn1_row = next(r for r in ctrl.legend_widget.cn_rows if getattr(r, "_cn_id", None) == 1)

        dock = ctrl.viewer.window._qt_viewer.dockLayerControls
        dock.setVisible(False)
        qapp.processEvents()

        QTest.mouseDClick(cn0_row.label, Qt.LeftButton)
        qapp.processEvents()
        assert len(ctrl.viewer.layers.selection) > 0
        assert any(lyr in ctrl.viewer.layers.selection for lyr in cn_lbl_layers)
        active_lyr = ctrl.viewer.layers.selection.active
        assert active_lyr in cn_lbl_layers
        assert active_lyr.selected_label == 1
        assert dock.isVisible() is True

        QTest.mouseDClick(cn1_row.label, Qt.LeftButton)
        qapp.processEvents()
        assert ctrl.viewer.layers.selection.active in cn_lbl_layers
        assert ctrl.viewer.layers.selection.active.selected_label == 2

        # Segmentation Masks Outline/Filled & Nuc Opacity must NOT alter CN or Phenotype Labels
        orig_cn_s1_contour = int(cn_s1.contour)
        orig_cn_s2_contour = int(cn_s2.contour)
        orig_cn_s1_opacity = float(cn_s1.opacity)
        orig_cn_s2_opacity = float(cn_s2.opacity)

        ctrl.legend_widget.set_mask_render_mode("outline")
        ctrl.legend_widget.spin_nuc_opacity.setValue(0.35)
        qapp.processEvents()
        label_layers = [
            (lyr, lyr.metadata if isinstance(getattr(lyr, "metadata", None), dict) else {})
            for lyr in ctrl.viewer.layers
            if lyr.__class__.__name__ == "Labels"
        ]
        seg_layers = [
            lyr
            for lyr, meta in label_layers
            if not meta.get("iris_neighborhood_overlay")
            and meta.get("layer_kind") != "phenotype_labels"
            and meta.get("layer_type") != "phenotype"
        ]
        pheno_label_layers = [
            lyr
            for lyr, meta in label_layers
            if meta.get("layer_kind") == "phenotype_labels"
            or meta.get("layer_type") == "phenotype"
        ]
        assert seg_layers
        assert all(int(lyr.contour) == 2 for lyr in seg_layers)
        assert all(float(lyr.opacity) == pytest.approx(0.35, abs=0.02) for lyr in seg_layers)
        assert all(int(plyr.contour) == 0 for plyr in pheno_label_layers)
        assert int(cn_s1.contour) == orig_cn_s1_contour
        assert int(cn_s2.contour) == orig_cn_s2_contour
        assert float(cn_s1.opacity) == pytest.approx(orig_cn_s1_opacity)
        assert float(cn_s2.opacity) == pytest.approx(orig_cn_s2_opacity)

        ctrl.legend_widget.set_mask_render_mode("filled")
        qapp.processEvents()
        assert all(int(lyr.contour) == 0 for lyr in seg_layers)
        assert all(int(plyr.contour) == 0 for plyr in pheno_label_layers)

        # Changing CN Labels opacity, contour, blending, and colormap updates metadata, legend, sibling, and Active Legend
        cn_s1.opacity = 0.55
        cn_s1.contour = 2
        cn_s1.blending = "additive"
        new_color_dict = dict(cn_s1.colormap.color_dict)
        new_color_dict[1] = np.array(mcolors.to_rgba("#22FF88"), dtype=np.float32)
        new_color_dict[2] = np.array(mcolors.to_rgba("#FF44AA"), dtype=np.float32)
        cn_s1.colormap = DirectLabelColormap(color_dict=new_color_dict)
        qapp.processEvents()

        assert nw.niche_metadata[0]["color"].lower() == "#22ff88"
        assert nw.niche_metadata[1]["color"].lower() == "#ff44aa"
        assert cn0_row.hex_color.lower() == "#22ff88"
        assert cn1_row.hex_color.lower() == "#ff44aa"

        assert float(cn_s2.opacity) == pytest.approx(0.55, abs=0.02)
        assert int(cn_s2.contour) == 2
        assert str(cn_s2.blending) == "additive"
        assert np.allclose(cn_s2.colormap.map(1)[:3], mcolors.to_rgb("#22FF88"), atol=0.03)
        assert np.allclose(cn_s2.colormap.map(2)[:3], mcolors.to_rgb("#FF44AA"), atol=0.03)

        active_entries = _extract_canvas_legend_entries(ctrl.control_widget.canvas_legend)
        assert active_entries.get(nw.niche_metadata[0]["name"]) == "#22ff88"
        assert active_entries.get(nw.niche_metadata[1]["name"]) == "#ff44aa"

        # Re-rendering overlays must preserve updated CN colors rather than overwriting with stale MultiSampleService cache
        rerendered = nw.render_canvas_overlay()
        qapp.processEvents()
        assert len(rerendered) == 2
        re_s1 = next(lyr for lyr in rerendered if lyr.metadata.get("sample_name") == "S1")
        re_s2 = next(lyr for lyr in rerendered if lyr.metadata.get("sample_name") == "S2")
        assert np.allclose(re_s1.colormap.map(1)[:3], mcolors.to_rgb("#22FF88"), atol=0.03)
        assert np.allclose(re_s2.colormap.map(2)[:3], mcolors.to_rgb("#FF44AA"), atol=0.03)
    finally:
        _close_controller(qapp, ctrl)


@pytest.mark.slow_regression
def test_pillar_a_continuous_scalar_transparency_and_multicategory_protection(
    qapp: Any, tmp_path: Path
) -> None:
    """Verify continuous Topic/Entropy background transparency, multi-CN face_color protection, and Interactions Voronoi recoloring."""
    markers = ("CD3", "CD8")
    sample_names = ["S1", "S2"]
    img_dir = _create_synthetic_ome_tiffs(
        tmp_path / "images", sample_names, markers=markers, shape=(64, 64)
    )
    df_ann, masks_by_sample = _build_grid_cells_and_masks(
        sample_names, grid_n=4, spacing_px=12.0, origin_px=12.0, shape=(64, 64), disk_radius=3.0
    )
    for sname, mask_2d in masks_by_sample.items():
        save_companion_sample_mask(
            img_dir,
            sname,
            mask_2d,
            mask_root=img_dir / "iris_masks",
            source_pipeline="synthetic",
        )
    anno_csv = tmp_path / "cells.csv"
    df_ann.to_csv(anno_csv, index=False)

    ctrl = ViewerController(show=False)
    try:
        QTest.qWait(260)
        qapp.processEvents()
        ctrl.control_widget.chk_canvas_legend.setChecked(True)
        _bind_directory_to_controller(ctrl, img_dir, markers)
        ctrl.multi_sample_svc.add_samples_to_canvas(sample_names)
        _pump_until(
            qapp,
            lambda: len(ctrl._active_workers) == 0
            and set(sample_names).issubset(ctrl.state.multi_sample_images.keys()),
        )
        ctrl.annotation_svc.load_annotation_file(str(anno_csv), show_dialog=False)
        qapp.processEvents()

        # 1. Continuous Topic Probability & Entropy Image layers preserve transparent [0, 0, 0, 0] at LUT index 0
        ctrl.analyzer_panel.switch_tab(3)
        nw = ctrl.analyzer_panel.neighborhoods_widget
        nw.set_method(METHOD_SPATIAL_LDA)
        nw.spin_lda_topics.setValue(3)
        nw.spin_lda_iters.setValue(2)
        nw.combo_render_geometry.setCurrentText(GEOMETRY_MASK)
        nw.extract_neighborhoods(sync=True)
        qapp.processEvents()

        import matplotlib.pyplot as plt

        plasma_rgba = plt.colormaps.get_cmap("plasma")(np.linspace(0.0, 1.0, 256)).astype(np.float32)
        plasma_opaque = Colormap(plasma_rgba, name="plasma_opaque_test")
        for cont_mode in (OVERLAY_TOPIC_PROB, OVERLAY_ENTROPY):
            nw.combo_overlay_mode.setCurrentText(cont_mode)
            qapp.processEvents()
            img_layers = [
                lyr
                for lyr in ctrl.viewer.layers
                if isinstance(getattr(lyr, "metadata", None), dict)
                and lyr.metadata.get("iris_neighborhood_overlay")
                and lyr.__class__.__name__ == "Image"
            ]
            assert len(img_layers) == 2
            ctrl.viewer.layers.selection.clear()
            ctrl.viewer.layers.selection.add(img_layers[0])
            ctrl.viewer.layers.selection.active = img_layers[0]
            img_layers[0].colormap = plasma_opaque
            qapp.processEvents()
            for lyr in img_layers:
                assert np.allclose(lyr.colormap.colors[0], [0.0, 0.0, 0.0, 0.0], atol=1e-5)

        # 2. Moving Window CN Voronoi & CN Centroids preserve multi-CN face_color when selected / current_face_color changes
        nw.set_method(METHOD_MOVING_WINDOW)
        nw.spin_mw_niches.setValue(3)
        nw.spin_mw_k.setValue(4)
        nw.combo_overlay_mode.setCurrentText(OVERLAY_DISCRETE)
        nw.combo_render_geometry.setCurrentText(GEOMETRY_VORONOI)
        nw.extract_neighborhoods(sync=True)
        qapp.processEvents()

        cn_vor_layers = [
            lyr
            for lyr in ctrl.viewer.layers
            if isinstance(getattr(lyr, "metadata", None), dict)
            and lyr.metadata.get("iris_neighborhood_voronoi")
        ]
        assert len(cn_vor_layers) == 2
        vor_s1 = cn_vor_layers[0]
        vor_orig = np.asarray(vor_s1.face_color).copy()
        assert len(np.unique(np.round(vor_orig[:, :3], 3), axis=0)) >= 2
        ctrl.viewer.layers.selection.active = vor_s1
        vor_s1.selected_data = set()
        vor_s1.current_face_color = "#112233"
        qapp.processEvents()
        assert np.allclose(vor_s1.face_color, vor_orig, atol=1e-5)

        # Single-sample CN Overlay - Discrete (Points) also preserves per-cell multi-CN face_color
        nw.combo_render_geometry.setCurrentText(GEOMETRY_CENTROID)
        cn_pts = nw.render_canvas_overlay()
        qapp.processEvents()
        assert len(cn_pts) == 2
        pts_s1 = cn_pts[0]
        pts_orig = np.asarray(pts_s1.face_color).copy()
        assert len(np.unique(np.round(pts_orig[:, :3], 3), axis=0)) >= 2
        ctrl.viewer.layers.selection.active = pts_s1
        pts_s1.selected_data = set()
        pts_s1.current_face_color = "#445566"
        qapp.processEvents()
        assert np.allclose(pts_s1.face_color, pts_orig, atol=1e-5)

        # Interactions Voronoi Cells STILL supports explicit current_face_color recoloring
        ctrl.analyzer_panel.switch_tab(2)
        iw = ctrl.analyzer_panel.interactions_widget
        iw.spin_permutations.setValue(25)
        iw.run_analysis(sync=True)
        iw.combo_overlay_kind.setCurrentText("Voronoi Diagram (Cells)")
        iw.highlight_edges_on_canvas()
        qapp.processEvents()
        int_vor = next(
            lyr
            for lyr in ctrl.viewer.layers
            if isinstance(getattr(lyr, "metadata", None), dict)
            and lyr.metadata.get("analyzer_tab") == "interactions"
            and lyr.__class__.__name__ == "Shapes"
        )
        int_vor.selected_data = set()
        int_vor.current_face_color = "#00DD88"
        qapp.processEvents()
        assert np.allclose(int_vor.face_color[:, :3], mcolors.to_rgb("#00DD88"), atol=0.03)
    finally:
        _close_controller(qapp, ctrl)


@pytest.mark.slow_regression
def test_pillar_b_off_canvas_isolation_and_unmatched_cohort_non_dump(
    qapp: Any, tmp_path: Path
) -> None:
    """Verify Analyzer renders ONLY active canvas samples and unmatched cohort never dumps onto a single sample."""
    markers = ("CD3", "CD8")
    cohort_samples = ["S1", "S2", "S3"]
    img_dir = _create_synthetic_ome_tiffs(
        tmp_path / "images", ["S1"], markers=markers, shape=(64, 64)
    )
    df_cohort, _ = _build_grid_cells_and_masks(
        cohort_samples, grid_n=4, spacing_px=12.0, origin_px=12.0, shape=(64, 64), disk_radius=3.0
    )
    anno_csv = tmp_path / "cohort.csv"
    df_cohort.to_csv(anno_csv, index=False)

    ctrl = ViewerController(show=False)
    try:
        QTest.qWait(260)
        qapp.processEvents()
        _bind_directory_to_controller(ctrl, img_dir, markers)
        ctrl.image_svc.on_sample_selected("S1")
        _pump_until(
            qapp,
            lambda: len(ctrl._active_workers) == 0
            and "S1" in ctrl.state.sample_layers_map
            and len(ctrl.state.sample_layers_map["S1"]) >= 2,
        )
        ctrl.annotation_svc.load_annotation_file(str(anno_csv), show_dialog=False)
        qapp.processEvents()

        s1_count = int((df_cohort["Image"] == "S1").sum())

        # Neighborhoods Centroids & Voronoi plot ONLY S1 (never S2/S3 at (0, 0))
        ctrl.analyzer_panel.switch_tab(3)
        nw = ctrl.analyzer_panel.neighborhoods_widget
        nw.set_method(METHOD_MOVING_WINDOW)
        nw.spin_mw_niches.setValue(2)
        nw.spin_mw_k.setValue(4)
        nw.combo_overlay_mode.setCurrentText(OVERLAY_DISCRETE)
        nw.combo_render_geometry.setCurrentText(GEOMETRY_CENTROID)
        nw.extract_neighborhoods(sync=True)
        qapp.processEvents()

        cn_pts = [
            lyr
            for lyr in ctrl.viewer.layers
            if isinstance(getattr(lyr, "metadata", None), dict)
            and lyr.metadata.get("iris_neighborhood_overlay")
        ]
        assert len(cn_pts) == 1
        assert cn_pts[0].__class__.__name__ == "Points"
        assert cn_pts[0].name == "CN Overlay - Discrete"
        assert cn_pts[0].metadata.get("sample_name") == "S1"
        assert len(cn_pts[0].data) == s1_count
        orig_disc_fc = np.asarray(cn_pts[0].face_color).copy()
        cn_pts[0].selected_data = set()
        cn_pts[0].current_face_color = "#778899"
        qapp.processEvents()
        assert np.allclose(cn_pts[0].face_color, orig_disc_fc, atol=1e-5)

        nw.combo_render_geometry.setCurrentText(GEOMETRY_VORONOI)
        cn_vor = nw.render_canvas_overlay()
        qapp.processEvents()
        assert len(cn_vor) == 1
        assert cn_vor[0].__class__.__name__ == "Shapes"
        assert cn_vor[0].metadata.get("sample_name") == "S1"
        assert len(cn_vor[0].data) == s1_count

        # Interactions pairwise edges and NND plot ONLY S1
        ctrl.analyzer_panel.switch_tab(2)
        iw = ctrl.analyzer_panel.interactions_widget
        iw.spin_permutations.setValue(25)
        iw.run_analysis(sync=True)
        iw.combo_overlay_kind.setCurrentText("Pairwise Interacting Edges (Source <-> Target)")
        iw.combo_source_type.setCurrentText("Tumor")
        iw.combo_target_type.setCurrentText("CD8_T")
        iw.highlight_edges_on_canvas()
        qapp.processEvents()
        edge_layers = [
            lyr
            for lyr in ctrl.viewer.layers
            if isinstance(getattr(lyr, "metadata", None), dict)
            and lyr.metadata.get("analyzer_tab") == "interactions"
        ]
        assert len(edge_layers) == 1
        assert edge_layers[0].metadata.get("sample_name") == "S1"

        iw.combo_overlay_kind.setCurrentText(OVERLAY_NND)
        iw.highlight_edges_on_canvas()
        qapp.processEvents()
        nnd_layers = [
            lyr
            for lyr in ctrl.viewer.layers
            if isinstance(getattr(lyr, "metadata", None), dict)
            and lyr.metadata.get("analyzer_tab") == "interactions"
        ]
        assert len(nnd_layers) == 1
        assert nnd_layers[0].metadata.get("sample_name") == "S1"
        assert len(nnd_layers[0].data) <= s1_count

        # Block 60-sample cohort dump onto an unmatched single sample
        unmatched_dir = _create_synthetic_ome_tiffs(
            tmp_path / "unmatched", ["Unmatched_Core"], markers=markers, shape=(40, 40)
        )
        ctrl.multi_sample_svc.clear_canvas()
        _bind_directory_to_controller(ctrl, unmatched_dir, markers)
        ctrl.multi_sample_svc.add_samples_to_canvas(["Unmatched_Core"])
        _pump_until(
            qapp,
            lambda: len(ctrl._active_workers) == 0
            and "Unmatched_Core" in ctrl.state.multi_sample_images,
        )
        rows_60 = [
            {
                "Image": f"Cohort_{idx:02d}",
                "ObjectNumber": 1,
                "Pos_X": 15.0,
                "Pos_Y": 15.0,
                "cell_type": "Tumor",
            }
            for idx in range(60)
        ]
        ctrl.state.master_df = pd.DataFrame(rows_60)
        ctrl.multi_sample_svc.update_phenotypes_on_canvas()
        qapp.processEvents()
        unmatched_layers = ctrl.state.sample_layers_map.get("Unmatched_Core", [])
        assert not any(
            getattr(lyr, "metadata", {}).get("layer_type") in ("centroids", "phenotype")
            for lyr in unmatched_layers
            if isinstance(getattr(lyr, "metadata", None), dict)
        )
        assert ctrl.curation_svc.get_cell_at_position((15.0, 15.0)) == (None, None)
    finally:
        _close_controller(qapp, ctrl)


@pytest.mark.slow_regression
def test_pillar_b_update_scale_and_tma_alignment_gap_consistency(
    qapp: Any, tmp_path: Path
) -> None:
    """Verify ImageService.update_scale and align_samples_on_canvas scale both scale and translate uniformly across all layers."""
    markers = ("CD3", "CD8")
    sample_names = ["Core_r1c1", "Core_r1c2"]
    img_dir = _create_synthetic_ome_tiffs(
        tmp_path / "images", sample_names, markers=markers, shape=(60, 60)
    )
    df_ann, masks_by_sample = _build_grid_cells_and_masks(
        sample_names, grid_n=4, spacing_px=12.0, origin_px=12.0, shape=(60, 60), disk_radius=3.0
    )
    for sname, mask_2d in masks_by_sample.items():
        save_companion_sample_mask(
            img_dir,
            sname,
            mask_2d,
            mask_root=img_dir / "iris_masks",
            source_pipeline="synthetic",
        )
    anno_csv = tmp_path / "cohort.csv"
    df_ann.to_csv(anno_csv, index=False)

    ctrl = ViewerController(show=False)
    try:
        QTest.qWait(260)
        qapp.processEvents()
        _bind_directory_to_controller(ctrl, img_dir, markers)
        ctrl.multi_sample_svc.add_samples_to_canvas(sample_names)
        _pump_until(
            qapp,
            lambda: len(ctrl._active_workers) == 0
            and set(sample_names).issubset(ctrl.state.multi_sample_images.keys()),
        )
        ctrl.annotation_svc.load_annotation_file(str(anno_csv), show_dialog=False)
        qapp.processEvents()

        # Calibrate to 0.5 um/px and align with gap=20 px -> gap scaled by 0.5
        ctrl.control_widget.set_scale_calibration(0.5, True, emit=True)
        qapp.processEvents()
        ctrl.multi_sample_svc.align_samples_on_canvas(sample_names, gap=20)
        qapp.processEvents()

        b1 = next(lyr for lyr in ctrl.viewer.layers if lyr.name == "Bounds - Core_r1c1")
        b2 = next(lyr for lyr in ctrl.viewer.layers if lyr.name == "Bounds - Core_r1c2")
        b1_right_world_x = float(np.max(b1.data[0][:, 1])) * float(b1.scale[-1]) + float(
            b1.translate[-1]
        )
        b2_left_world_x = float(np.min(b2.data[0][:, 1])) * float(b2.scale[-1]) + float(
            b2.translate[-1]
        )
        assert b2_left_world_x - b1_right_world_x == pytest.approx(20.0 * 0.5)

        # Render Interactions edges and CN Labels at 0.5 um/px
        ctrl.analyzer_panel.switch_tab(2)
        iw = ctrl.analyzer_panel.interactions_widget
        iw.spin_permutations.setValue(25)
        iw.run_analysis(sync=True)
        iw.combo_overlay_kind.setCurrentText("Pairwise Interacting Edges (Source <-> Target)")
        iw.combo_source_type.setCurrentText("Tumor")
        iw.combo_target_type.setCurrentText("CD8_T")
        iw.highlight_edges_on_canvas()

        ctrl.analyzer_panel.switch_tab(3)
        nw = ctrl.analyzer_panel.neighborhoods_widget
        nw.set_method(METHOD_MOVING_WINDOW)
        nw.spin_mw_niches.setValue(2)
        nw.spin_mw_k.setValue(4)
        nw.combo_overlay_mode.setCurrentText(OVERLAY_DISCRETE)
        nw.combo_render_geometry.setCurrentText(GEOMETRY_MASK)
        nw.extract_neighborhoods(sync=True)
        qapp.processEvents()

        # Snapshot scale and translate at 0.5 um/px across Image, Mask, Centroids, CN Labels, Interactions edges, Bounds
        def _collect_tracked() -> Tuple[
            Dict[str, Tuple[Tuple[float, float], Tuple[float, float]]], set[str]
        ]:
            out: Dict[str, Tuple[Tuple[float, float], Tuple[float, float]]] = {}
            cats: set[str] = set()
            for lyr in ctrl.viewer.layers:
                meta = getattr(lyr, "metadata", None) or {}
                ltype = meta.get("layer_type")
                matched = False
                if ltype in ("channel", "segmentation", "centroids", "bounds"):
                    cats.add(str(ltype))
                    matched = True
                if meta.get("iris_neighborhood_overlay"):
                    cats.add("neighborhoods")
                    matched = True
                if meta.get("analyzer_tab") == "interactions":
                    cats.add("interactions")
                    matched = True
                if matched and hasattr(lyr, "scale") and hasattr(lyr, "translate"):
                    key = f"{lyr.name}::{id(lyr)}"
                    sc = tuple(float(v) for v in lyr.scale[-2:])
                    tr = tuple(float(v) for v in lyr.translate[-2:])
                    out[key] = (sc, tr)
            return out, cats

        snap_05, cats_05 = _collect_tracked()
        assert cats_05 == {
            "channel",
            "segmentation",
            "centroids",
            "bounds",
            "neighborhoods",
            "interactions",
        }
        assert len(snap_05) >= 10
        assert all(sc == pytest.approx((0.5, 0.5)) for sc, _ in snap_05.values())

        # Rescale 0.5 -> 1.0 um/px
        ctrl.image_svc.update_scale(1.0)
        qapp.processEvents()

        snap_10, _ = _collect_tracked()
        assert set(snap_10.keys()) == set(snap_05.keys())
        for key, (_sc05, tr05) in snap_05.items():
            sc10, tr10 = snap_10[key]
            assert sc10 == pytest.approx((1.0, 1.0))
            assert tr10 == pytest.approx((tr05[0] * 2.0, tr05[1] * 2.0))

        # Now also verify CN Centroids scales identically when rescaled 1.0 -> 0.5
        nw.combo_render_geometry.setCurrentText(GEOMETRY_CENTROID)
        cn_pts = nw.render_canvas_overlay()
        qapp.processEvents()
        assert len(cn_pts) == 2
        cn_pt_c2 = next(lyr for lyr in cn_pts if lyr.metadata.get("sample_name") == "Core_r1c2")
        tr_cn_10 = tuple(float(v) for v in cn_pt_c2.translate[-2:])
        ctrl.image_svc.update_scale(0.5)
        qapp.processEvents()
        assert tuple(float(v) for v in cn_pt_c2.scale[-2:]) == pytest.approx((0.5, 0.5))
        assert tuple(float(v) for v in cn_pt_c2.translate[-2:]) == pytest.approx(
            (tr_cn_10[0] * 0.5, tr_cn_10[1] * 0.5)
        )

        # Verify every Core_r1c2 cell centroid aligns inside its nucleus mask and Bounds box
        mask_c2 = next(
            lyr
            for lyr in ctrl.viewer.layers
            if lyr.__class__.__name__ == "Labels"
            and (getattr(lyr, "metadata", None) or {}).get("sample_name") == "Core_r1c2"
            and not (getattr(lyr, "metadata", None) or {}).get("iris_neighborhood_overlay")
        )
        b_world = b2.data[0] * np.asarray(b2.scale[-2:]) + np.asarray(b2.translate[-2:])
        min_wy, min_wx = np.min(b_world, axis=0)
        max_wy, max_wx = np.max(b_world, axis=0)
        pts_world = np.asarray(cn_pt_c2.data) * np.asarray(cn_pt_c2.scale[-2:]) + np.asarray(
            cn_pt_c2.translate[-2:]
        )
        assert np.all((pts_world[:, 0] >= min_wy) & (pts_world[:, 0] <= max_wy))
        assert np.all((pts_world[:, 1] >= min_wx) & (pts_world[:, 1] <= max_wx))
        pix_yx = np.round(
            (pts_world - np.asarray(mask_c2.translate[-2:])) / np.asarray(mask_c2.scale[-2:])
        ).astype(int)
        sampled_ids = np.asarray(mask_c2.data)[pix_yx[:, 0], pix_yx[:, 1]]
        assert np.all(sampled_ids > 0)
    finally:
        _close_controller(qapp, ctrl)


@pytest.mark.slow_regression
def test_pillar_b_calibration_auto_import_and_coordinate_unit_conversion(
    qapp: Any, tmp_path: Path
) -> None:
    """Verify OME-TIFF PhysicalSizeX, .h5ad calibration adoption, QuPath CSV um->px conversion, and combo_coord_units."""
    markers = ("CD3", "CD8")
    img_dir = _create_synthetic_ome_tiffs(
        tmp_path / "ome_cal", ["S1"], markers=markers, shape=(64, 64), physical_size_x=0.45
    )

    # 1. OME-TIFF PhysicalSizeX="0.45" auto-calibrates on load + QuPath um->px CSV conversion
    ctrl = ViewerController(show=False)
    try:
        QTest.qWait(260)
        qapp.processEvents()
        assert ctrl.state.scale_calibrated is False
        _bind_directory_to_controller(ctrl, img_dir, markers)
        ctrl.image_svc.on_sample_selected("S1")
        _pump_until(
            qapp,
            lambda: len(ctrl._active_workers) == 0
            and "S1" in ctrl.state.sample_layers_map
            and len(ctrl.state.sample_layers_map["S1"]) >= 2,
        )
        assert ctrl.state.scale_calibrated is True
        assert ctrl.state.scale_factor == pytest.approx(0.45)
        assert ctrl.control_widget.spin_scale.value() == pytest.approx(0.45)

        qupath_csv = tmp_path / "qupath_cells.csv"
        pd.DataFrame(
            {
                "Image": ["S1", "S1"],
                "ObjectNumber": [1, 2],
                "Centroid X \u00b5m": [4.5, 9.0],
                "Centroid Y \u00b5m": [9.0, 18.0],
                "cell_type": ["Tumor", "CD8_T"],
            }
        ).to_csv(qupath_csv, index=False)

        ctrl.annotation_svc.load_annotation_file(str(qupath_csv), show_dialog=False)
        qapp.processEvents()
        assert ctrl.state.master_df["Pos_X"].to_numpy() == pytest.approx([10.0, 20.0])
        assert ctrl.state.master_df["Pos_Y"].to_numpy() == pytest.approx([20.0, 40.0])

        # Explicit combo_coord_units="px" skips um conversion
        px_idx = ctrl.control_widget.combo_coord_units.findData("px")
        ctrl.control_widget.combo_coord_units.setCurrentIndex(px_idx)
        qapp.processEvents()
        ctrl.annotation_svc.load_annotation_file(str(qupath_csv), show_dialog=False)
        qapp.processEvents()
        assert ctrl.state.master_df["Pos_X"].to_numpy() == pytest.approx([4.5, 9.0])
        assert ctrl.state.master_df["Pos_Y"].to_numpy() == pytest.approx([9.0, 18.0])

        # Explicit combo_coord_units="um" converts plain Pos_X / Pos_Y
        plain_um_csv = tmp_path / "plain_um.csv"
        pd.DataFrame(
            {
                "Image": ["S1", "S1"],
                "Pos_X": [4.5, 9.0],
                "Pos_Y": [9.0, 18.0],
                "cell_type": ["Tumor", "CD8_T"],
            }
        ).to_csv(plain_um_csv, index=False)
        um_idx = ctrl.control_widget.combo_coord_units.findData("um")
        ctrl.control_widget.combo_coord_units.setCurrentIndex(um_idx)
        qapp.processEvents()
        ctrl.annotation_svc.load_annotation_file(str(plain_um_csv), show_dialog=False)
        qapp.processEvents()
        assert ctrl.state.master_df["Pos_X"].to_numpy() == pytest.approx([10.0, 20.0])
        assert ctrl.state.master_df["Pos_Y"].to_numpy() == pytest.approx([20.0, 40.0])
    finally:
        _close_controller(qapp, ctrl)

    # 2. Uncalibrated session adopts scale_factor=0.5 from .h5ad uns["iris"]
    h5_path = tmp_path / "calibrated.h5ad"
    ad_cal = ad.AnnData(
        X=np.array([[10.0, 5.0], [2.0, 12.0]], dtype=np.float32),
        obs=pd.DataFrame(
            {
                "Image": ["S1", "S1"],
                "ObjectNumber": [1, 2],
                "Pos_X": [10.0, 20.0],
                "Pos_Y": [12.0, 22.0],
                "cell_type": ["Tumor", "CD8_T"],
            },
            index=["0", "1"],
        ),
        var=pd.DataFrame(index=["CD3", "CD8"]),
    )
    ad_cal.uns["iris"] = {"scale_factor": 0.5, "scale_calibrated": True}
    ad_cal.write_h5ad(h5_path)

    ctrl2 = ViewerController(show=False)
    try:
        QTest.qWait(260)
        qapp.processEvents()
        assert ctrl2.state.scale_calibrated is False
        ctrl2.annotation_svc.load_annotation_file(str(h5_path), show_dialog=False)
        qapp.processEvents()
        assert ctrl2.state.scale_calibrated is True
        assert ctrl2.state.scale_factor == pytest.approx(0.5)
        assert ctrl2.control_widget.spin_scale.value() == pytest.approx(0.5)
    finally:
        _close_controller(qapp, ctrl2)


def test_pillar_b_adapter_column_priority_and_concave_object_id_preservation() -> None:
    """Verify IrisDataAdapter ordered Pos_X priority over x and IrisPhenotypeMapper crescent ObjectNumber preservation."""
    df_xy_first = pd.DataFrame(
        {
            "Image": ["S1", "S1"],
            "x": [999.0, 888.0],
            "y": [777.0, 666.0],
            "Pos_X": [12.0, 24.0],
            "Pos_Y": [15.0, 30.0],
            "cell_type": ["Tumor", "CD8_T"],
        }
    )
    df_pos_first = df_xy_first[["Image", "Pos_X", "Pos_Y", "x", "y", "cell_type"]]
    for df_in in (df_xy_first, df_pos_first):
        adapter = IrisDataAdapter(df_in)
        assert adapter.normalised["Pos_X"].to_numpy() == pytest.approx([12.0, 24.0])
        assert adapter.normalised["Pos_Y"].to_numpy() == pytest.approx([15.0, 30.0])

    # Crescent/concave shapes where centroid falls on adjacent object 2 or background 0
    mask = np.zeros((32, 32), dtype=np.int32)
    mask[8:24, 6:10] = 1
    mask[8:12, 6:20] = 1
    mask[20:24, 6:20] = 1
    mask[14:17, 14:17] = 2
    mask[4:6, 24:28] = 3

    df_cells = pd.DataFrame(
        {
            "Image": ["S1", "S1", "S1"],
            "ObjectNumber": [1, 2, 3],
            "Pos_Y": [15.0, 15.0, 10.0],
            "Pos_X": [15.0, 15.0, 26.0],
            "cell_type": ["Tumor", "CD8_T", "Macrophage"],
        }
    )
    mapper = IrisPhenotypeMapper(mask, df_cells, target_col="cell_type")
    resolved = mapper.resolve_ids()
    assert resolved["ObjectNumber"].tolist() == [1, 2, 3]


def test_pillar_c_statistics_scale_relative_paired_wilcoxon_and_tukey_n1() -> None:
    """Verify scale-relative constancy/t-tests, IEEE-754 stability, matched-pair Wilcoxon means, and n=1 Tukey-Kramer."""
    # 1. Scale-relative zero-variance t-test at 1e-8 density scale
    df_tiny = pd.DataFrame(
        {
            "Sample": ["A1", "A2", "A3", "B1", "B2", "B3"],
            "Group": ["A", "A", "A", "B", "B", "B"],
            "Density": [1e-8, 1e-8, 1e-8, 2e-8, 2e-8, 2e-8],
        }
    )
    res_tiny = run_group_comparison(df_tiny, "Density", "Group", sample_col="Sample", test="welch_t")
    assert len(res_tiny) == 1
    assert res_tiny[0].p_value < 1e-6

    # 2. IEEE-754 floating-point noise on [0.1, 0.1, 0.1] vs [0.3 - 0.2, ...] -> p == 1.0
    df_ieee = pd.DataFrame(
        {
            "Sample": ["A1", "A2", "A3", "B1", "B2", "B3"],
            "Group": ["A", "A", "A", "B", "B", "B"],
            "Val": [0.1, 0.1, 0.1, 0.3 - 0.2, 0.1 + 1e-17, 0.1],
        }
    )
    res_ieee = run_group_comparison(df_ieee, "Val", "Group", sample_col="Sample", test="student_t")
    assert len(res_ieee) == 1
    assert res_ieee[0].p_value == pytest.approx(1.0)
    assert res_ieee[0].statistic == pytest.approx(0.0)

    # 3. Paired Wilcoxon mean1/mean2/median1/median2 computed strictly on matched pairs
    df_paired = pd.DataFrame(
        {
            "Sample": ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8"],
            "PairID": ["P1", "P2", "P3", "UNPAIRED_A", "P1", "P2", "P3", "UNPAIRED_B"],
            "Group": ["Pre", "Pre", "Pre", "Pre", "Post", "Post", "Post", "Post"],
            "Score": [1.0, 2.0, 3.0, 1000.0, 4.0, 5.0, 6.0, 2000.0],
        }
    )
    res_wil = run_group_comparison(
        df_paired,
        "Score",
        "Group",
        sample_col="Sample",
        paired_by="PairID",
        test="wilcoxon_paired",
    )
    assert len(res_wil) == 1
    r0 = res_wil[0]
    assert r0.n1 == 3 and r0.n2 == 3
    assert r0.mean1 == pytest.approx(5.0)
    assert r0.mean2 == pytest.approx(2.0)
    assert r0.median1 == pytest.approx(5.0)
    assert r0.median2 == pytest.approx(2.0)

    # 4. Unequal-n Tukey-Kramer with an n=1 group when error_df >= 1
    df_tukey = pd.DataFrame(
        {
            "Sample": ["S1", "S2", "S3", "S4", "S5", "S6", "S7"],
            "Group": ["G1", "G1", "G1", "G2", "G2", "G2", "G3"],
            "Val": [1.0, 1.1, 0.9, 1.2, 1.0, 1.1, 10.0],
        }
    )
    res_tuk = run_group_comparison(
        df_tukey,
        "Val",
        "Group",
        sample_col="Sample",
        test="anova_oneway",
        correction="tukey",
    )
    assert len(res_tuk) == 3
    g1_g3 = next(r for r in res_tuk if {r.group1, r.group2} == {"G1", "G3"})
    assert np.isfinite(g1_g3.p_value)
    assert g1_g3.p_value < 0.01


def test_pillar_c_graph_shells_knn_boundary_cozi_co_occurrence_chunking_and_diagonal() -> None:
    """Verify CSR concentric shell baseline, inclusive knn_radius, COZI rare vs segregated, co-occurrence, chunked permutations, and diagonal halving."""
    # 1. CSR tissue with 60% anchor cells -> shell 1 log2_enrichment ~ 0.0 for non-anchors
    rng = np.random.default_rng(7)
    n_csr = 500
    pts_csr = rng.uniform(0.0, 250.0, size=(n_csr, 2))
    cts_csr = rng.choice(["Anchor", "TypeB", "TypeC"], size=n_csr, p=[0.60, 0.25, 0.15])
    df_csr = pd.DataFrame(
        {"Image": "S1", "Pos_X": pts_csr[:, 0], "Pos_Y": pts_csr[:, 1], "cell_type": cts_csr}
    )
    g_csr = build_spatial_graph(df_csr, mode="delaunay")
    sh = compute_concentric_neighbor_layers(g_csr, df_csr["cell_type"].tolist(), ["Anchor"], max_layers=3)
    non_anchor_pop = sh.layer_summary_df[
        (sh.layer_summary_df["cell_type"] != "Anchor") & (sh.layer_summary_df["layer_total"] >= 20)
    ]
    assert not non_anchor_pop.empty
    assert np.all(np.abs(non_anchor_pop["log2_enrichment"].to_numpy()) < 0.15)

    # 2. Inclusive exact-boundary knn_radius (d == radius_um)
    df_bnd = pd.DataFrame(
        {
            "Image": ["S1", "S1", "S1"],
            "Pos_X": [0.0, 20.0, 45.0],
            "Pos_Y": [0.0, 0.0, 0.0],
            "cell_type": ["A", "B", "C"],
        }
    )
    g_bnd_1 = build_spatial_graph(
        df_bnd, mode="knn_radius", k=2, radius_um=20.0, microns_per_pixel=1.0
    )
    assert bool(g_bnd_1.adjacency[0, 1]) is True
    assert bool(g_bnd_1.adjacency[0, 2]) is False
    g_bnd_05 = build_spatial_graph(
        df_bnd, mode="knn_radius", k=2, radius_um=10.0, microns_per_pixel=0.5
    )
    assert bool(g_bnd_05.adjacency[0, 1]) is True

    # 3. COZI rare-pair single chance contact (no false +4.36 attraction) vs abundant segregated avoidance
    xs, ys = np.meshgrid(np.arange(6) * 10.0, np.arange(6) * 10.0)
    coords = np.column_stack([xs.ravel(), ys.ravel()])
    labels = np.array(["Bg"] * len(coords), dtype=object)
    labels[0] = "RareA"
    labels[1] = "RareB"
    labels[32:36] = "RareB"
    df_rare = pd.DataFrame(
        {"Image": "S1", "Pos_X": coords[:, 0], "Pos_Y": coords[:, 1], "cell_type": labels}
    )
    res_rare = run_cozi_interactions(df_rare, mode="radius", radius_um=11.0, n_permutations=100, random_state=42)
    pw_rare = res_rare.pairwise_df
    rare_row = pw_rare[(pw_rare["source_type"] == "RareA") & (pw_rare["target_type"] == "RareB")].iloc[0]
    assert rare_row["conditional_score"] == pytest.approx(1.0)
    assert abs(float(rare_row["z_score"])) < 1.0
    assert float(rare_row["p_two_sided"]) > 0.5
    assert rare_row["interaction_class"] == "Non-significant"

    xs2, ys2 = np.meshgrid(np.arange(8) * 10.0, np.arange(8) * 10.0)
    coords2 = np.column_stack([xs2.ravel(), ys2.ravel()])
    labels2 = np.where(coords2[:, 0] < 35.0, "SegA", np.where(coords2[:, 0] > 45.0, "SegB", "Bg"))
    df_seg = pd.DataFrame(
        {"Image": "S1", "Pos_X": coords2[:, 0], "Pos_Y": coords2[:, 1], "cell_type": labels2}
    )
    res_seg = run_cozi_interactions(df_seg, mode="delaunay", n_permutations=100, random_state=42)
    pw_seg = res_seg.pairwise_df
    seg_row = pw_seg[(pw_seg["source_type"] == "SegA") & (pw_seg["target_type"] == "SegB")].iloc[0]
    assert seg_row["observed_count"] == pytest.approx(0.0)
    assert float(seg_row["z_score"]) < -2.0
    assert float(seg_row["p_avoid"]) < 0.05

    # 4. Multi-sample + homotypic compute_spatial_co_occurrence under CSR -> ratio ~ 1.0
    co_frames = []
    for s_idx, sname in enumerate(("S1", "S2", "S3")):
        rng_s = np.random.default_rng(100 + s_idx)
        pts_s = rng_s.uniform(0.0, 120.0, size=(240, 2))
        cts_s = rng_s.choice(["Tumor", "CD8_T", "Stromal"], size=240, p=[0.4, 0.3, 0.3])
        co_frames.append(
            pd.DataFrame({"Image": sname, "Pos_X": pts_s[:, 0], "Pos_Y": pts_s[:, 1], "cell_type": cts_s})
        )
    df_co = pd.concat(co_frames, ignore_index=True)
    co_df = compute_spatial_co_occurrence(
        df_co, reference_type="Tumor", radii=[0.0, 25.0, 50.0]
    )
    homotypic = co_df[co_df["target_type"] == "Tumor"]
    heterotypic = co_df[co_df["target_type"] == "CD8_T"]
    assert np.all((homotypic["co_occurrence_ratio"] > 0.85) & (homotypic["co_occurrence_ratio"] < 1.15))
    assert np.all((heterotypic["co_occurrence_ratio"] > 0.85) & (heterotypic["co_occurrence_ratio"] < 1.15))

    # 5. Chunked permutations produce exact Phipson-Smyth empirical p-values
    n_perm = 25
    res_ps = run_pairwise_interactions(df_seg, mode="delaunay", n_permutations=n_perm, random_state=42)
    for col in ("p_enrich", "p_avoid"):
        vals = res_ps.pairwise_df[col].dropna().to_numpy()
        scaled = vals * float(n_perm + 1)
        assert np.allclose(scaled, np.round(scaled), atol=1e-12)

    obs_test = np.array([[2.0, 3.0], [3.0, 1.0]])
    act_test = np.array([[2.0, 2.0], [2.0, 1.0]])
    c_test = np.divide(obs_test, act_test)
    o_all = np.broadcast_to(obs_test, (10, 2, 2)).copy()
    o_all[3:6, 0, 1] += 1.0
    a_all = np.broadcast_to(act_test, (10, 2, 2)).copy()
    acc_full = _empty_cozi_accums(2)
    _update_cozi_accums_from_batch(acc_full, o_all, obs_test, act_batch=a_all, act_obs=act_test, c_obs=c_test, compute_cozi=True)
    acc_chunk = _empty_cozi_accums(2)
    for sl in (slice(0, 3), slice(3, 7), slice(7, 10)):
        _update_cozi_accums_from_batch(acc_chunk, o_all[sl], obs_test, act_batch=a_all[sl], act_obs=act_test, c_obs=c_test, compute_cozi=True)
    res_full = _finalize_cozi_arrays(obs_test, act_test, c_test, acc_full, 10)
    res_chunk = _finalize_cozi_arrays(obs_test, act_test, c_test, acc_chunk, 10)
    for arr_f, arr_c in zip(res_full, res_chunk):
        assert np.allclose(arr_f, arr_c, atol=1e-12, equal_nan=True)

    # 6. Undirected diagonal halving matches graph_result.edge_count
    pw_cl = res_ps.pairwise_df
    types_cl = res_ps.cell_types
    idx_map = {t: i for i, t in enumerate(types_cl)}
    unique_edge_sum = sum(
        float(row["observed_count"])
        for _, row in pw_cl.iterrows()
        if idx_map[row["source_type"]] <= idx_map[row["target_type"]]
    )
    assert unique_edge_sum == pytest.approx(float(res_ps.graph_result.edge_count))


def test_pillar_c_density_proportion_diversity_batch_export_rois_and_anndata(qapp: Any) -> None:
    """Verify zero-area NaN density, area-weighted ROI aggregation, denominator_mode='total', unassigned diversity exclusion, ROI forwarding, and AnnData valid compartment mask."""
    df_cells = pd.DataFrame(
        {
            "Image": ["S1"] * 150 + ["S2"] * 4,
            "Pos_X": (
                [50.0] * 100
                + [1500.0] * 50
                + [20.0, 22.0, 24.0, 26.0]
            ),
            "Pos_Y": (
                [50.0] * 100
                + [50.0] * 50
                + [20.0, 20.0, 20.0, 20.0]
            ),
            "cell_type": (
                ["Tumor"] * 10
                + ["CD8_T"] * 30
                + ["Stromal"] * 60
                + ["Tumor"] * 20
                + ["Stromal"] * 30
                + ["Unassigned", np.nan, "Tumor", "CD8_T"]
            ),
        }
    )

    # 1. Zero-area ROI -> Density is NaN; multi-ROI aggregation is area-weighted (sum C / sum A)
    roi_zero = ROISpec(
        name="ZeroROI",
        sample="S1",
        inclusion_polygons=[np.array([[0.0, 0.0], [0.0, 100.0], [100.0, 100.0], [100.0, 0.0]])],
        exclusion_polygons=[np.array([[0.0, 0.0], [0.0, 100.0], [100.0, 100.0], [100.0, 0.0]])],
        microns_per_pixel=1.0,
    )
    roi_big = ROISpec(
        name="BigROI",
        sample="S1",
        inclusion_polygons=[np.array([[0.0, 0.0], [0.0, 1000.0], [1000.0, 1000.0], [1000.0, 0.0]])],
        microns_per_pixel=1.0,
    )
    roi_small = ROISpec(
        name="SmallROI",
        sample="S1",
        inclusion_polygons=[np.array([[0.0, 1450.0], [0.0, 1550.0], [100.0, 1550.0], [100.0, 1450.0]])],
        microns_per_pixel=1.0,
    )
    dens_res = compute_cell_density(
        df_cells[df_cells["Image"] == "S1"],
        rois=[roi_zero, roi_big, roi_small],
        scale_factor=1.0,
        unit="mm2",
    )
    zero_rows = dens_res.replicates_df[dens_res.replicates_df["ROI"] == "ZeroROI"]
    assert zero_rows["Density"].isna().all()
    all_sum = dens_res.summary_df[dens_res.summary_df["cell_type"] == "All Cells"].iloc[0]
    expected_aw = 150.0 / (1.0 + 0.01)
    assert float(all_sum["Mean_Density"]) == pytest.approx(expected_aw, rel=1e-6)

    # 2. denominator_mode='total' with parent_subset uses total typed sample count (100 for S1_only)
    df_s1_first100 = df_cells.iloc[:100].copy()
    prop_res = compute_cell_proportions(
        df_s1_first100,
        denominator_mode="total",
        parent_subset=["Tumor"],
    )
    rep_t = prop_res.replicates_df.iloc[0]
    assert int(rep_t["denominator_count"]) == 100
    assert float(rep_t["proportion"]) == pytest.approx(0.10)

    # 3. Unassigned / NaN excluded by default from compute_sample_diversity & compute_local_shannon_diversity
    div_rep = pd.DataFrame(
        {
            "Image": ["S1", "S1", "S1", "S1", "S2"],
            "cell_type": ["Tumor", "CD8_T", "Unassigned", "", "Unassigned"],
            "count": [50, 50, 100, 20, 40],
        }
    )
    div_df = compute_sample_diversity(div_rep)
    s1_div = div_df[div_df["Image"] == "S1"].iloc[0]
    s2_div = div_df[div_df["Image"] == "S2"].iloc[0]
    assert int(s1_div["richness"]) == 2
    assert int(s1_div["total_count"]) == 100
    assert float(s1_div["shannon_H"]) == pytest.approx(np.log(2.0))
    assert np.isnan(float(s2_div["shannon_H"]))

    s2_df = df_cells[df_cells["Image"] == "S2"].copy()
    local_h = compute_local_shannon_diversity(s2_df, k_neighbors=4)
    assert np.isnan(float(local_h.iloc[0]))
    assert np.isnan(float(local_h.iloc[1]))
    assert float(local_h.iloc[2]) == pytest.approx(np.log(2.0))
    assert float(local_h.iloc[3]) == pytest.approx(np.log(2.0))

    # 4. IrisAnalyzerPanelWidget.open_batch_export_dialog forwards density_widget.current_rois()
    panel = IrisAnalyzerPanelWidget()
    dlg = None
    try:
        panel.set_data(df_s1_first100, markers=["CD3", "CD8"], celltype_col="cell_type", scale_factor=1.0)
        panel.density_widget.set_rois([roi_big], source_mode="Custom Drawn / JSON ROIs")
        assert len(panel.density_widget.current_rois()) == 1
        dlg = panel.open_batch_export_dialog()
        assert dlg.rois is not None
        assert len(dlg.rois) == 1
        assert dlg.rois[0].name == "BigROI"
    finally:
        if dlg is not None:
            dlg.close()
        panel.close()
        qapp.processEvents()

    # 5. .h5ad unmeasured compartment marker never becomes all-zero column
    df_comp = pd.DataFrame(
        {
            "Image": ["S1", "S1"],
            "Pos_X": [10.0, 20.0],
            "Pos_Y": [10.0, 20.0],
            "CD3_mean": [5.0, 6.0],
            "CD8_mean": [7.0, 8.0],
            "CD3_nuc_mean": [4.0, 5.0],
        }
    )
    adata_comp = dataframe_to_anndata(df_comp, markers=["CD3", "CD8"])
    df_rt = anndata_to_dataframe(adata_comp, include_markers=True)
    assert "CD3_nuc_mean" in df_rt.columns
    assert "CD8_nuc_mean" not in df_rt.columns


def test_pillar_c_features_clustering_stage2_stage3_and_mask_store_security(tmp_path: Path) -> None:
    """Verify cyto_area==0 NaN ratios, 1-hop Jaccard, zero GROUP leakage in Stage 2 outer CV, batch-invariant Stage 3, and mask_store traversal blocking."""
    # 1. feature_extraction.py: cyto_area == 0 -> NaN ratios (not 10^6), negative sentinels clamped
    nuc_mask = np.full((16, 16), -1, dtype=np.int32)
    nuc_mask[4:8, 4:8] = 1
    nuc_mask[10:14, 10:14] = 2
    raw_img = np.ones((2, 16, 16), dtype=np.float32) * 10.0
    feat_df = extract_cell_features(
        nuc_mask,
        raw_img,
        markers=["CD3", "CD8"],
        cytoplasm_mask=None,
        compartments=["whole_cell", "nuclear", "cytoplasm", "nc_ratio"],
    )
    assert len(feat_df) == 2
    assert np.all(feat_df["cyto_area"].to_numpy() == 0.0)
    assert feat_df["nc_area_ratio"].isna().all()
    assert feat_df["CD3_nc_ratio"].isna().all()
    assert feat_df["CD8_nc_ratio"].isna().all()

    # 2. clustering.py: build_jaccard_connectivities restricts N <= 20000 to direct 1-hop k-NN edges
    nbr_idx = np.array(
        [
            [1],
            [2],
            [3],
            [0],
        ],
        dtype=np.int32,
    )
    j_mat = build_jaccard_connectivities(nbr_idx)
    assert isinstance(j_mat, sp.csr_matrix)
    # 0 and 2 do not have each other in direct k=1 edges (even though both share 1? wait: 0->1, 2->3)
    nbr_idx_2 = np.array(
        [
            [1, 3],
            [0, 2],
            [1, 4],
            [0, 4],
            [2, 3],
        ],
        dtype=np.int32,
    )
    j2 = build_jaccard_connectivities(nbr_idx_2).toarray()
    # Nodes 0 and 2 share neighbor 1, yet neither 0 is in 2's kNN nor 2 is in 0's kNN -> 0.0 (1-hop only)
    assert j2[0, 2] == 0.0
    assert j2[2, 0] == 0.0

    # 3. stage2_models.py & stage3_ensemble.py: zero GROUP leakage in outer CV + batch-size invariant Stage 3
    rng = np.random.default_rng(123)
    prior = pd.DataFrame(
        {
            "CD3": [1.0, 1.0, 0.0],
            "CD4": [1.0, 0.0, 0.0],
            "CD8": [0.0, 1.0, 0.0],
            "CD20": [0.0, 0.0, 1.0],
        },
        index=pd.Index(["CD4+ T cells", "CD8+ T cells", "B cells"], name="CellTypes"),
    )
    cts = list(prior.index)
    rows_ml: List[Dict[str, Any]] = []
    for c_idx in range(3):
        fname = f"Core_{c_idx + 1}"
        for obj in range(1, 31):
            ct = cts[(obj - 1) % len(cts)]
            sig = prior.loc[ct]
            rows_ml.append(
                {
                    "ObjectNumber": obj,
                    "Image": fname,
                    "Pos_X": float(10 + obj * 4),
                    "Pos_Y": float(10 + obj * 4),
                    "area": float(rng.uniform(80.0, 120.0)),
                    "perimeter": 36.0,
                    "major_axis_length": 12.0,
                    "minor_axis_length": 9.0,
                    "CD3_mean": float(rng.normal(25.0, 2.0) if sig["CD3"] == 1 else rng.normal(0.5, 0.2)),
                    "CD4_mean": float(rng.normal(24.0, 2.0) if sig["CD4"] == 1 else rng.normal(0.5, 0.2)),
                    "CD8_mean": float(rng.normal(24.0, 2.0) if sig["CD8"] == 1 else rng.normal(0.5, 0.2)),
                    "CD20_mean": float(rng.normal(26.0, 2.0) if sig["CD20"] == 1 else rng.normal(0.5, 0.2)),
                    "GROUP": ct,
                }
            )
    df_ml = pd.DataFrame(rows_ml)
    cfg = HITLEnsembleConfig(min_cells_per_type=12, n_cv_folds=3, enable_eb_alignment=False)
    s1 = run_stage1_seed_selection(df_ml, prior, config=cfg, enable_eb_alignment=False, build_adata=False)
    hc_orig = s1.df_eb[s1.df_eb["is_high_confidence"]].copy()

    s2_orig = train_stage2_models(
        hc_orig,
        prior=prior,
        df_full=s1.df_clean,
        markers=s1.phenotyping_markers,
        model_names=["random_forest"],
        mode="fast_preset",
        run_outer_cv=True,
        config=cfg,
    )

    df_scrambled = s1.df_clean.copy()
    hc_scrambled = hc_orig.copy()
    perm_full = rng.permutation(len(df_scrambled))
    perm_hc = rng.permutation(len(hc_scrambled))
    df_scrambled["GROUP"] = df_scrambled["GROUP"].to_numpy()[perm_full]
    hc_scrambled["GROUP"] = hc_scrambled["GROUP"].to_numpy()[perm_hc]

    s2_scram = train_stage2_models(
        hc_scrambled,
        prior=prior,
        df_full=df_scrambled,
        markers=s1.phenotyping_markers,
        model_names=["random_forest"],
        mode="fast_preset",
        run_outer_cv=True,
        config=cfg,
    )
    assert s2_scram.model_qualities["random_forest"] == pytest.approx(
        s2_orig.model_qualities["random_forest"], abs=1e-12
    )

    # Stage 3 batch-size invariance (batch vs single-row inference)
    df_eval = s1.df_clean.iloc[:10].copy()
    out_batch, _, _ = predict_ensemble_with_triage(
        df_eval,
        s2_orig.models,
        s2_orig.label_encoders,
        s2_orig.feature_names_map,
        prior=prior,
        cal_thresh_df=s1.cal_thresh_df,
        model_qualities=s2_orig.model_qualities,
    )
    for row_i in range(len(df_eval)):
        out_single, _, _ = predict_ensemble_with_triage(
            df_eval.iloc[row_i : row_i + 1].copy(),
            s2_orig.models,
            s2_orig.label_encoders,
            s2_orig.feature_names_map,
            prior=prior,
            cal_thresh_df=s1.cal_thresh_df,
            model_qualities=s2_orig.model_qualities,
        )
        assert out_single["ensemble_label"].iloc[0] == out_batch["ensemble_label"].iloc[row_i]
        assert out_single["confidence_level"].iloc[0] == out_batch["confidence_level"].iloc[row_i]
        assert float(out_single["ensemble_confidence"].iloc[0]) == pytest.approx(
            float(out_batch["ensemble_confidence"].iloc[row_i]), abs=1e-12
        )
        assert np.allclose(
            out_single.attrs["ensemble_probs"][0],
            out_batch.attrs["ensemble_probs"][row_i],
            atol=1e-12,
        )

    # Mismatched scores_df vs prior.index must never raise KeyError in certainty tiers or Stage 3
    bad_scores_df = pd.DataFrame(
        {
            "cell_id": df_eval["cell_id"].to_numpy(),
            "Mismatched_Class_A": np.full(len(df_eval), 0.9, dtype=float),
            "Mismatched_Class_B": np.full(len(df_eval), 0.1, dtype=float),
        }
    )
    tier_empty = evaluate_certainty_tiers(
        out_batch, df_eval, bad_scores_df, s1.cal_thresh_df, prior
    )
    assert isinstance(tier_empty, pd.DataFrame)
    assert tier_empty.empty

    s3_recomputed = run_stage3_ensemble(
        df_eval,
        s2_orig,
        cal_thresh_df=s1.cal_thresh_df,
        prior=prior,
        scores_df=bad_scores_df,
    )
    assert len(s3_recomputed.df_pred) == len(df_eval)
    assert s3_recomputed.tier_summary is not None

    df_eval_derived = ensure_derived_features(
        df_eval,
        s2_orig.feature_names,
        prior=prior,
        cal_thresh_df=s1.cal_thresh_df,
    )
    s3_uncal = run_stage3_ensemble(
        df_eval_derived,
        s2_orig,
        cal_thresh_df=pd.DataFrame(columns=["marker"]),
        prior=prior,
        scores_df=bad_scores_df,
    )
    assert len(s3_uncal.df_pred) == len(df_eval)
    assert s3_uncal.tier_summary is None

    # 4. mask_store.py: path traversal sample names raise ValueError
    tiny_mask = np.ones((8, 8), dtype=np.uint32)
    mask_root = tmp_path / "iris_masks"
    for bad_name in ("../escape", "..\\escape", "sub/dir", "..", ""):
        with pytest.raises(ValueError):
            save_pipeline_mask_for_sample(mask_root, bad_name, "pipe", tiny_mask)
        with pytest.raises(ValueError):
            save_companion_sample_mask(tmp_path, bad_name, tiny_mask, mask_root=mask_root)
        with pytest.raises(ValueError):
            save_exclusion_mask_for_sample(mask_root, bad_name, tiny_mask)
        with pytest.raises(ValueError):
            save_annotated_regions_mask_for_sample(mask_root, bad_name, tiny_mask)
        with pytest.raises(ValueError):
            save_region_annotations_for_sample(mask_root, bad_name, [])


def test_studio_and_prior_widget_buttons_disable_autodefault(qapp: Any) -> None:
    """Verify HITLEnsembleStudioDialog and PriorMarkerMatrixWidget disable autoDefault/default on all buttons."""
    prior_w = PriorMarkerMatrixWidget()
    studio_dlg = HITLEnsembleStudioDialog()
    try:
        assert prior_w.btn_seed_gating.autoDefault() is False
        assert prior_w.btn_seed_gating.isDefault() is False
        prior_btns = prior_w.findChildren(QPushButton)
        assert len(prior_btns) >= 1
        assert all(not btn.autoDefault() and not btn.isDefault() for btn in prior_btns)

        assert studio_dlg.prior_widget.btn_seed_gating.autoDefault() is False
        assert studio_dlg.prior_widget.btn_seed_gating.isDefault() is False
        studio_btns = studio_dlg.findChildren(QPushButton)
        assert len(studio_btns) >= 1
        assert all(not btn.autoDefault() and not btn.isDefault() for btn in studio_btns)
    finally:
        studio_dlg.close()
        prior_w.close()
        qapp.processEvents()
