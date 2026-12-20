"""Comprehensive E2E and engine tests for acellular holes, phenotype alpha sync, Active Legend, COZI, AnnData, and batch export."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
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
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QHBoxLayout, QLabel
from shapely.geometry import Point, Polygon

from iris_analyzer import (
    DensityResult,
    InteractionResult,
    MovingWindowCNResult,
    ProportionResult,
    SpatialGraphResult,
    SpatialLDAResult,
    build_spatial_graph,
    compute_cell_density,
    compute_cell_proportions,
    compute_inter_cn_coordination,
    compute_nearest_neighbor_distances,
    compute_spatial_co_occurrence,
    generate_intensity_tissue_mask_and_polygons,
    rasterize_roi_polygons_to_mask,
    run_cozi_interactions,
    run_cozi_neighborhood_cn,
    run_moving_window_cn,
    run_pairwise_interactions,
    run_spatial_lda,
)
from iris_analyzer.widgets import (
    CellDensityWidget,
    CellularNeighborhoodStudioDialog,
    CellularNeighborhoodsWidget,
    IrisAnalyzerPanelWidget,
    PairwiseInteractionStudioDialog,
    PairwiseInteractionsWidget,
)
from iris_analyzer.widgets.batch_export_dialog import SpatialBatchExportDialog
from iris_analyzer.widgets.density_widget import (
    DENSITY_GEOMETRY_CHOICES,
    GEOMETRY_CENTROID,
    GEOMETRY_MASK,
    GEOMETRY_VORONOI,
)
from iris_analyzer.widgets.interactions_widget import (
    INTERACTION_METHOD_CLASSICAL,
    INTERACTION_METHOD_COZI,
    OVERLAY_NND,
)
from iris_analyzer.widgets.neighborhoods_widget import (
    COORD_METHOD_COZI,
    METHOD_COZI_NEP,
    METHOD_MOVING_WINDOW,
    METHOD_SPATIAL_LDA,
    OVERLAY_DISCRETE,
    OVERLAY_ENTROPY,
    OVERLAY_TOPIC_PROB,
)
from iris_common import (
    CANONICAL_CELLTYPE_PALETTE,
    anndata_to_dataframe,
    dataframe_to_anndata,
    ensure_canonical_dataframe,
    read_spatial_anndata,
    write_spatial_anndata,
)
from iris_phenotyper.base import PhenotypingPredictionResult
from iris_viewer.app.controller import ViewerController
from iris_viewer.app.services.image_service import standardize_directory_samples
from iris_viewer.io.data_adapter import IrisDataAdapter, IrisPhenotypeMapper
from iris_viewer.io.loaders import discover_sample_sources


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
    ctrl.control_widget.update_sample_list(sample_names)
    ctrl.comparison_widget.update_sample_list(sample_names)
    return sample_names


def _write_ome_tiff(
    path: Path,
    arr_cyx: np.ndarray,
    markers: Sequence[str],
) -> None:
    """Write a CYX OME-TIFF image with channel metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(
        path,
        arr_cyx.astype(np.uint16),
        photometric="minisblack",
        metadata={"axes": "CYX", "Channel": {"Name": list(markers)}},
    )


def _extract_canvas_legend_labels(canvas_legend: Any) -> List[Tuple[str, str]]:
    """Return ``[(text, hex_or_css_lower), ...]`` for live rows inside Active Legend layout."""
    out: List[Tuple[str, str]] = []
    root_layout = canvas_legend.layout
    for idx in range(root_layout.count()):
        item = root_layout.itemAt(idx)
        if item is None:
            continue
        w = item.widget()
        if isinstance(w, QLabel) and w.text().strip():
            out.append((w.text().strip(), (w.styleSheet() or "").lower()))
            continue
        sub = item.layout()
        if isinstance(sub, QHBoxLayout):
            labels = [
                sub.itemAt(j).widget()
                for j in range(sub.count())
                if sub.itemAt(j) is not None and isinstance(sub.itemAt(j).widget(), QLabel)
            ]
            if len(labels) >= 2:
                swatch_lbl, name_lbl = labels[0], labels[1]
                css = (swatch_lbl.styleSheet() or "").lower()
                m = re.search(r"background-color:\s*(#[0-9a-f]{6})", css)
                hex_or_css = m.group(1) if m else css
                out.append((name_lbl.text().strip(), hex_or_css))
    return out


def _build_asymmetric_tissue_df() -> pd.DataFrame:
    """Create asymmetric Tumor-core + rare bordering ExhT + distant Stroma spatial cohort."""
    rows: List[dict] = []
    cid = 1
    for s_idx, sname in enumerate(("S1", "S2")):
        # Dense 6x6 Tumor core at x in [20..120], y in [20..120] (36 cells)
        for iy in range(6):
            for ix in range(6):
                px = 20.0 + ix * 20.0
                py = 20.0 + iy * 20.0
                rows.append(
                    {
                        "Image": sname,
                        "ObjectNumber": cid,
                        "Pos_X": float(px),
                        "Pos_Y": float(py),
                        "cell_type": "Tumor",
                        "CD3_mean": 1.0 + 0.05 * s_idx,
                        "CD8_mean": 0.5,
                        "PanCK_mean": 12.0 + 0.1 * ix,
                    }
                )
                cid += 1
        # 4 rare Exhausted T cells tightly bordering the right rim of the Tumor core
        for ex_idx, (px, py) in enumerate(
            [(132.0, 30.0), (132.0, 50.0), (132.0, 70.0), (132.0, 90.0)]
        ):
            rows.append(
                {
                    "Image": sname,
                    "ObjectNumber": cid,
                    "Pos_X": float(px),
                    "Pos_Y": float(py),
                    "cell_type": "ExhT",
                    "CD3_mean": 9.5 + 0.2 * ex_idx,
                    "CD8_mean": 8.0,
                    "PanCK_mean": 0.4,
                }
            )
            cid += 1
        # 16 distant Stroma cells isolated far away at x in [300..360]
        for sy in range(4):
            for sx in range(4):
                px = 300.0 + sx * 20.0
                py = 200.0 + sy * 20.0
                rows.append(
                    {
                        "Image": sname,
                        "ObjectNumber": cid,
                        "Pos_X": float(px),
                        "Pos_Y": float(py),
                        "cell_type": "Stroma",
                        "CD3_mean": 0.8,
                        "CD8_mean": 0.6,
                        "PanCK_mean": 0.5,
                    }
                )
                cid += 1
    return pd.DataFrame(rows)


def _create_masked_multisample_cohort(
    base_dir: Path,
    *,
    sample_names: Sequence[str] = ("S1", "S2"),
    markers: Sequence[str] = ("CD3", "CD8", "PanCK"),
    shape: Tuple[int, int] = (140, 140),
) -> Tuple[Path, Path, pd.DataFrame, Dict[str, np.ndarray]]:
    """Create synthetic OME-TIFF images, nuclear masks, and matching single-cell CSV."""
    img_dir = base_dir / "images"
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w]
    rows: List[dict] = []
    masks: Dict[str, np.ndarray] = {}

    for s_idx, sname in enumerate(sample_names):
        img = np.zeros((len(markers), h, w), dtype=np.uint16)
        for ch_idx in range(len(markers)):
            img[ch_idx] = (150 + 40 * ch_idx + ((xx * 3 + yy * 5) % 400)).astype(np.uint16)
        _write_ome_tiff(img_dir / f"{sname}.ome.tif", img, markers)

        mask_2d = np.zeros((h, w), dtype=np.uint16)
        obj_num = 1
        for iy in range(4):
            for ix in range(4):
                if ix < 2:
                    ct = "Tumor"
                elif (ix + iy + s_idx) % 2 == 0:
                    ct = "CD8_T"
                else:
                    ct = "Macrophage"
                px = 24.0 + ix * 28.0
                py = 24.0 + iy * 28.0
                mask_2d[((yy - py) ** 2 + (xx - px) ** 2) <= 25.0] = obj_num
                rows.append(
                    {
                        "Image": sname,
                        "ObjectNumber": obj_num,
                        "Pos_X": float(px),
                        "Pos_Y": float(py),
                        "cell_type": ct,
                        "CD3_mean": 110.0 if ct == "CD8_T" else 20.0,
                        "CD8_mean": 95.0 if ct == "CD8_T" else 15.0,
                        "PanCK_mean": 130.0 if ct == "Tumor" else 10.0,
                    }
                )
                obj_num += 1
        masks[sname] = mask_2d
        mask_dir = img_dir / "iris_masks" / sname
        mask_dir.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(mask_dir / f"{sname}_mask.tiff", mask_2d)

    df = pd.DataFrame(rows)
    csv_path = base_dir / "cells.csv"
    df.to_csv(csv_path, index=False)
    return img_dir, csv_path, df, masks


def test_acellular_density_exclusion_holes_engine_and_widget_e2e(
    qapp: Any, tmp_path: Path
) -> None:
    """Verify vesicular nuclear holes and cell-enclosing voids are suppressed while acellular lumens remain."""
    h, w = 240, 240
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.zeros((2, h, w), dtype=np.uint16)

    # Outer tissue region [12:228, 12:228] with bright cytoplasm signal
    tissue_box = (yy >= 12) & (yy < 228) & (xx >= 12) & (xx < 228)
    img[0, tissue_box] = 1800
    img[1, tissue_box] = 2200

    # Large vesicular / unstained nuclear holes overlapping cells + ring enclosing cell #4
    vesicular_centers = [(55.0, 55.0), (55.0, 120.0), (120.0, 55.0)]
    cell_mask = np.zeros((h, w), dtype=np.uint16)
    cell_rows: List[dict] = []
    for cid, (cy, cx) in enumerate(vesicular_centers, start=1):
        d2 = (yy - cy) ** 2 + (xx - cx) ** 2
        # Unstained dark interior void radius 15 px (area ~ 707 px)
        img[:, d2 <= 15.0**2] = 0
        # Nuclear cell mask overlaps the vesicular dark interior
        cell_mask[d2 <= 10.0**2] = cid
        cell_rows.append(
            {
                "Image": "LumenSample",
                "ObjectNumber": cid,
                "Pos_Y": cy,
                "Pos_X": cx,
                "cell_type": "Tumor",
                "DAPI_mean": 400.0,
                "PanCK_mean": 1800.0,
            }
        )

    # Cell #4 sits inside an unstained moat ring void (cy=180, cx=55)
    ring_d2 = (yy - 180.0) ** 2 + (xx - 55.0) ** 2
    img[:, (ring_d2 >= 7.0**2) & (ring_d2 <= 19.0**2)] = 0
    cell_mask[ring_d2 <= 5.0**2] = 4
    cell_rows.append(
        {
            "Image": "LumenSample",
            "ObjectNumber": 4,
            "Pos_Y": 180.0,
            "Pos_X": 55.0,
            "cell_type": "Tumor",
            "DAPI_mean": 450.0,
            "PanCK_mean": 1900.0,
        }
    )

    # True acellular vessel lumen at (cy=170, cx=170), radius 28 px (zero cells anywhere near)
    lumen_cy, lumen_cx = 170.0, 170.0
    lumen_d2 = (yy - lumen_cy) ** 2 + (xx - lumen_cx) ** 2
    img[:, lumen_d2 <= 28.0**2] = 0

    df_cells = pd.DataFrame(cell_rows)
    coords_yx = df_cells[["Pos_Y", "Pos_X"]].to_numpy(dtype=np.float64)

    # Without cell protection, vesicular nuclear holes are emitted as exclusion holes
    _, _, excl_raw = generate_intensity_tissue_mask_and_polygons(
        img,
        channel_indices=[1],
        method="otsu",
        gaussian_sigma=1.0,
        min_area_px=500,
        min_hole_area_px=150,
        exclude_cell_holes=False,
    )
    assert len(excl_raw) >= 4

    # With cell_mask + cell_coords_yx + exclude_cell_holes=True: zero cell-bearing holes, lumen retained
    fg_mask, incl_safe, excl_safe = generate_intensity_tissue_mask_and_polygons(
        img,
        channel_indices=[1],
        method="otsu",
        gaussian_sigma=1.0,
        min_area_px=500,
        min_hole_area_px=150,
        cell_mask=cell_mask,
        cell_coords_yx=coords_yx,
        exclude_cell_holes=True,
    )
    assert len(incl_safe) >= 1
    assert len(excl_safe) == 1

    excl_raster = rasterize_roi_polygons_to_mask((h, w), excl_safe)
    assert not np.any(excl_raster & (cell_mask > 0))
    hole_poly = Polygon(excl_safe[0])
    for py, px in coords_yx:
        assert not hole_poly.contains(Point(float(py), float(px)))
    assert hole_poly.contains(Point(lumen_cy, lumen_cx))
    assert np.all(fg_mask[cell_mask > 0] > 0)

    # Widget E2E via ViewerController + CellDensityWidget.run_auto_tissue_mask()
    img_dir = tmp_path / "images"
    _write_ome_tiff(img_dir / "LumenSample.ome.tif", img, ["DAPI", "PanCK"])
    m_dir = img_dir / "iris_masks" / "LumenSample"
    m_dir.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(m_dir / "LumenSample_mask.tiff", cell_mask)
    csv_path = tmp_path / "lumen_cells.csv"
    df_cells.to_csv(csv_path, index=False)

    ctrl = ViewerController(show=False)
    try:
        QTest.qWait(220)
        qapp.processEvents()
        sample_names = _bind_directory_to_controller(ctrl, img_dir, ["DAPI", "PanCK"])
        ctrl.multi_sample_svc.add_samples_to_canvas(sample_names)
        _pump_until(
            qapp,
            lambda: len(ctrl._active_workers) == 0
            and "LumenSample" in ctrl.state.multi_sample_images,
        )
        ctrl.annotation_svc.load_annotation_file(str(csv_path), show_dialog=False)
        qapp.processEvents()

        dw: CellDensityWidget = ctrl.analyzer_panel.density_widget
        assert dw.chk_exclude_cell_holes.isChecked() is True
        dw.combo_channel.setCurrentIndex(1)
        dw.spin_tissue_sigma.setValue(1.0)
        dw.spin_min_hole_area.setValue(150.0)

        rois = dw.run_auto_tissue_mask()
        assert len(rois) == 1
        roi_excl = rois[0].exclusion_polygons
        assert len(roi_excl) == 1
        widget_hole = Polygon(roi_excl[0])
        assert widget_hole.contains(Point(lumen_cy, lumen_cx))
        for py, px in coords_yx:
            assert not widget_hole.contains(Point(float(py), float(px)))
        assert not np.any(rasterize_roi_polygons_to_mask((h, w), roi_excl) & (cell_mask > 0))

        # Unchecking restores cell-bearing holes
        dw.chk_exclude_cell_holes.setChecked(False)
        rois_unfiltered = dw.run_auto_tissue_mask()
        assert len(rois_unfiltered[0].exclusion_polygons) > len(roi_excl)
    finally:
        _close_controller(qapp, ctrl)


@pytest.mark.slow_regression
def test_phenotype_alpha_sync_voronoi_centroids_and_no_density_centroids_e2e(
    qapp: Any, tmp_path: Path
) -> None:
    """Verify alpha=0.5 phenotype color sync across Centroids/Voronoi and zero Density Centroids."""
    assert list(IrisPhenotypeMapper.DEFAULT_COLORS) == list(CANONICAL_CELLTYPE_PALETTE)
    # 1. Masked mode E2E: Centroids + Interactions Voronoi Cells + Live Swatch & CSV Reload
    masked_dir = tmp_path / "masked"
    img_dir, csv_path, _, _ = _create_masked_multisample_cohort(masked_dir)

    ctrl = ViewerController(show=False)
    try:
        QTest.qWait(220)
        qapp.processEvents()
        sample_names = _bind_directory_to_controller(ctrl, img_dir, ["CD3", "CD8", "PanCK"])
        ctrl.multi_sample_svc.add_samples_to_canvas(sample_names)
        _pump_until(
            qapp,
            lambda: len(ctrl._active_workers) == 0
            and set(sample_names).issubset(ctrl.state.multi_sample_images.keys()),
        )
        ctrl.annotation_svc.load_annotation_file(str(csv_path), show_dialog=False)
        qapp.processEvents()

        # Verify masked Centroids layers have alpha=0.5 and match Legend -> Phenotypes hex
        centroid_layers = [
            lyr
            for lyr in ctrl.viewer.layers
            if lyr.__class__.__name__ == "Points"
            and (
                (getattr(lyr, "metadata", None) or {}).get("layer_type") == "centroids"
                or getattr(lyr, "name", "") == "Centroids"
            )
        ]
        assert len(centroid_layers) == 2
        legend_pheno_hex = {r.name: r.hex_color.lower() for r in ctrl.legend_widget.ref_ct_rows}
        assert set(legend_pheno_hex.keys()) == {"Tumor", "CD8_T", "Macrophage"}

        for c_lyr in centroid_layers:
            assert c_lyr.opacity == pytest.approx(1.0)
            fc = np.asarray(c_lyr.face_color, dtype=np.float32)
            assert fc.ndim == 2 and fc.shape[1] == 4
            assert np.allclose(fc[:, 3], 0.5, atol=0.02)
            cell_phenos = c_lyr.metadata["cell_phenotypes"]
            for idx, ct in enumerate(cell_phenos):
                expected_rgb = np.array(mcolors.to_rgb(legend_pheno_hex[ct]), dtype=np.float32)
                assert np.allclose(fc[idx, :3], expected_rgb, atol=0.02)

        # Verify Density 2-choice geometry & legacy Centroid -> Voronoi (never "Density Centroids")
        panel = ctrl.analyzer_panel
        dw = panel.density_widget
        assert [
            dw.combo_render_geometry.itemText(i)
            for i in range(dw.combo_render_geometry.count())
        ] == list(DENSITY_GEOMETRY_CHOICES)
        assert list(DENSITY_GEOMETRY_CHOICES) == [GEOMETRY_MASK, GEOMETRY_VORONOI]
        dw.compute_density()
        dw.combo_render_geometry.setCurrentText(GEOMETRY_CENTROID)
        assert dw.combo_render_geometry.currentText() == GEOMETRY_VORONOI
        dens_layers = dw.show_overlay_on_canvas()
        assert len(dens_layers) == 2
        assert all(lyr.__class__.__name__ == "Shapes" for lyr in dens_layers)
        assert not any("Density Centroids" in getattr(lyr, "name", "") for lyr in ctrl.viewer.layers)

        # Render Interactions Voronoi Cells and Dual Overlay -> alpha=0.5 matching Legend -> Phenotypes
        panel.switch_tab(2)
        iw = panel.interactions_widget
        iw.spin_permutations.setValue(25)
        iw.run_analysis(sync=True)
        iw.combo_overlay_kind.setCurrentText("Voronoi Diagram (Cells)")
        iw.highlight_edges_on_canvas()
        qapp.processEvents()

        vor_layers = [
            lyr
            for lyr in ctrl.viewer.layers
            if isinstance(getattr(lyr, "metadata", None), dict)
            and lyr.metadata.get("analyzer_tab") == "interactions"
            and "Voronoi Cells" in getattr(lyr, "name", "")
        ]
        assert len(vor_layers) == 2
        for v_lyr in vor_layers:
            assert v_lyr.opacity == pytest.approx(1.0)
            fc = np.asarray(v_lyr.face_color, dtype=np.float32)
            assert np.allclose(fc[:, 3], 0.5, atol=0.02)
            v_phenos = v_lyr.metadata["cell_phenotypes"]
            for idx, ct in enumerate(v_phenos):
                expected_rgb = np.array(mcolors.to_rgb(legend_pheno_hex[ct]), dtype=np.float32)
                assert np.allclose(fc[idx, :3], expected_rgb, atol=0.02)

        # Dual overlay also renders Voronoi Cells with alpha=0.5
        iw.combo_overlay_kind.setCurrentText("Voronoi + Delaunay Dual Overlay")
        iw.highlight_edges_on_canvas()
        qapp.processEvents()
        dual_vor_layers = [
            lyr
            for lyr in ctrl.viewer.layers
            if isinstance(getattr(lyr, "metadata", None), dict)
            and lyr.metadata.get("analyzer_tab") == "interactions"
            and "Voronoi Cells" in getattr(lyr, "name", "")
        ]
        assert len(dual_vor_layers) == 2
        for v_lyr in dual_vor_layers:
            assert np.allclose(np.asarray(v_lyr.face_color)[:, 3], 0.5, atol=0.02)

        # Live swatch edit in Legend -> Phenotypes updates both Centroids and Voronoi Cells
        tumor_row = next(r for r in ctrl.legend_widget.ref_ct_rows if r.name == "Tumor")
        new_tumor_hex = "#FF00AA"
        tumor_row.colorChanged.emit("Tumor", new_tumor_hex)
        qapp.processEvents()
        tumor_rgb = np.array(mcolors.to_rgb(new_tumor_hex), dtype=np.float32)

        for lyr in centroid_layers + dual_vor_layers:
            fc = np.asarray(lyr.face_color, dtype=np.float32)
            phenos = lyr.metadata["cell_phenotypes"]
            tumor_idx = [i for i, p in enumerate(phenos) if p == "Tumor"]
            assert tumor_idx
            assert np.allclose(fc[tumor_idx, :3], tumor_rgb, atol=0.02)
            assert np.allclose(fc[tumor_idx, 3], 0.5, atol=0.02)

        # ColorService.load_celltype_colors CSV reload also live-updates with alpha=0.5
        color_csv = masked_dir / "custom_colors.csv"
        pd.DataFrame(
            [{"cell_type": "CD8_T", "color": "#00E5FF"}]
        ).to_csv(color_csv, index=False)
        ctrl.color_svc.load_celltype_colors(str(color_csv), show_dialog=False)
        qapp.processEvents()
        cd8_rgb = np.array(mcolors.to_rgb("#00E5FF"), dtype=np.float32)
        for lyr in centroid_layers + dual_vor_layers:
            fc = np.asarray(lyr.face_color, dtype=np.float32)
            phenos = lyr.metadata["cell_phenotypes"]
            cd8_idx = [i for i, p in enumerate(phenos) if p == "CD8_T"]
            assert cd8_idx
            assert np.allclose(fc[cd8_idx, :3], cd8_rgb, atol=0.02)
            assert np.allclose(fc[cd8_idx, 3], 0.5, atol=0.02)
    finally:
        _close_controller(qapp, ctrl)

    # 2. Maskless mode E2E: per-phenotype Points layers use alpha=0.5 and live-update
    maskless_dir = tmp_path / "maskless"
    img_dir_ml = maskless_dir / "images"
    yy, xx = np.mgrid[0:100, 0:100]
    arr_ml = np.stack(
        [100 + xx + yy, 200 + xx * 2], axis=0
    ).astype(np.uint16)
    _write_ome_tiff(img_dir_ml / "ML1.ome.tif", arr_ml, ["CD3", "PanCK"])
    df_ml = pd.DataFrame(
        [
            {"Image": "ML1", "ObjectNumber": 1, "Pos_X": 20.0, "Pos_Y": 20.0, "cell_type": "Tumor"},
            {"Image": "ML1", "ObjectNumber": 2, "Pos_X": 40.0, "Pos_Y": 40.0, "cell_type": "CD8_T"},
            {"Image": "ML1", "ObjectNumber": 3, "Pos_X": 60.0, "Pos_Y": 60.0, "cell_type": "Macrophage"},
        ]
    )
    ml_csv = maskless_dir / "ml_cells.csv"
    df_ml.to_csv(ml_csv, index=False)

    ctrl_ml = ViewerController(show=False)
    try:
        QTest.qWait(220)
        qapp.processEvents()
        _bind_directory_to_controller(ctrl_ml, img_dir_ml, ["CD3", "PanCK"])
        ctrl_ml.multi_sample_svc.add_samples_to_canvas(["ML1"])
        _pump_until(
            qapp,
            lambda: len(ctrl_ml._active_workers) == 0
            and "ML1" in ctrl_ml.state.multi_sample_images,
        )
        ctrl_ml.annotation_svc.load_annotation_file(str(ml_csv), show_dialog=False)
        qapp.processEvents()

        ml_pheno_layers = [
            lyr
            for lyr in ctrl_ml.viewer.layers
            if lyr.__class__.__name__ == "Points"
            and (getattr(lyr, "metadata", None) or {}).get("layer_type") == "phenotype"
        ]
        assert len(ml_pheno_layers) == 3
        legend_ml = {r.name: r.hex_color.lower() for r in ctrl_ml.legend_widget.ref_ct_rows}
        for lyr in ml_pheno_layers:
            ct = lyr.metadata["cell_type"]
            fc = np.asarray(lyr.face_color, dtype=np.float32)
            assert lyr.opacity == pytest.approx(1.0)
            assert np.allclose(fc[:, 3], 0.5, atol=0.02)
            assert np.allclose(fc[0, :3], mcolors.to_rgb(legend_ml[ct]), atol=0.02)

        # Edit Tumor swatch in Legend -> Phenotypes and verify live alpha=0.5 update
        tumor_row_ml = next(r for r in ctrl_ml.legend_widget.ref_ct_rows if r.name == "Tumor")
        tumor_row_ml.colorChanged.emit("Tumor", "#AA33FF")
        qapp.processEvents()
        tumor_lyr = next(l for l in ml_pheno_layers if l.metadata["cell_type"] == "Tumor")
        fc_t = np.asarray(tumor_lyr.face_color, dtype=np.float32)
        assert np.allclose(fc_t[:, :3], mcolors.to_rgb("#AA33FF"), atol=0.02)
        assert np.allclose(fc_t[:, 3], 0.5, atol=0.02)
    finally:
        _close_controller(qapp, ctrl_ml)


@pytest.mark.slow_regression
def test_no_orange_cn_ghost_in_active_legend_and_multisample_topic_toggle_e2e(
    qapp: Any, tmp_path: Path
) -> None:
    """Verify zero orange Cellular Neighborhoods ghost in Active Legend and multi-sample Topic toggle."""
    img_dir, csv_path, _, _ = _create_masked_multisample_cohort(tmp_path)

    ctrl = ViewerController(show=False)
    try:
        QTest.qWait(220)
        qapp.processEvents()
        ctrl.control_widget.chk_canvas_legend.setChecked(True)
        sample_names = _bind_directory_to_controller(ctrl, img_dir, ["CD3", "CD8", "PanCK"])
        ctrl.multi_sample_svc.add_samples_to_canvas(sample_names)
        _pump_until(
            qapp,
            lambda: len(ctrl._active_workers) == 0
            and set(sample_names).issubset(ctrl.state.multi_sample_images.keys()),
        )
        ctrl.annotation_svc.load_annotation_file(str(csv_path), show_dialog=False)
        qapp.processEvents()

        nw: CellularNeighborhoodsWidget = ctrl.analyzer_panel.neighborhoods_widget
        ctrl.analyzer_panel.switch_tab(3)

        # Part A: Discrete CNs across S1 and S2 -> hide all CN rows -> zero orange CN ghost
        nw.set_method(METHOD_MOVING_WINDOW)
        nw.spin_mw_niches.setValue(2)
        nw.combo_overlay_mode.setCurrentText(OVERLAY_DISCRETE)
        nw.extract_neighborhoods(sync=True)
        qapp.processEvents()

        cn_rows = list(ctrl.legend_widget.cn_rows)
        assert len(cn_rows) >= 2
        for row in cn_rows:
            row.checkbox.setChecked(False)
        qapp.processEvents()

        labels_after_hide = _extract_canvas_legend_labels(ctrl.control_widget.canvas_legend)
        assert not any("Cellular Neighborhoods" in txt for txt, _ in labels_after_hide)
        assert not any("#e64b35" in css for _, css in labels_after_hide)

        # Part B: Spatial-LDA Topics & Entropy across S1 and S2
        nw.set_method(METHOD_SPATIAL_LDA)
        nw.spin_lda_topics.setValue(3)
        nw.spin_lda_iters.setValue(2)
        nw.extract_neighborhoods(sync=True)
        qapp.processEvents()

        nw.combo_overlay_mode.setCurrentText(OVERLAY_TOPIC_PROB)
        topic_layers = nw.render_canvas_overlay()
        qapp.processEvents()
        assert len(topic_layers) >= 2
        assert all(bool(lyr.visible) for lyr in topic_layers)

        topic_row = next(
            r for r in ctrl.legend_widget.cn_rows if "Topic" in r.name and "Probability" in r.name
        )
        topic_row.checkbox.setChecked(False)
        qapp.processEvents()
        assert all(not bool(lyr.visible) for lyr in topic_layers)

        labels_topic_hidden = _extract_canvas_legend_labels(ctrl.control_widget.canvas_legend)
        assert not any("Cellular Neighborhoods" in txt for txt, _ in labels_topic_hidden)
        assert not any("#e64b35" in css for _, css in labels_topic_hidden)

        nw.combo_overlay_mode.setCurrentText(OVERLAY_ENTROPY)
        entropy_layers = nw.render_canvas_overlay()
        qapp.processEvents()
        assert len(entropy_layers) >= 2
        entropy_row = next(
            r for r in ctrl.legend_widget.cn_rows if "Entropy" in r.name
        )
        entropy_row.checkbox.setChecked(False)
        qapp.processEvents()
        assert all(not bool(lyr.visible) for lyr in entropy_layers)

        labels_entropy_hidden = _extract_canvas_legend_labels(ctrl.control_widget.canvas_legend)
        assert not any("Cellular Neighborhoods" in txt for txt, _ in labels_entropy_hidden)
        assert not any("#e64b35" in css for _, css in labels_entropy_hidden)
    finally:
        _close_controller(qapp, ctrl)


@pytest.mark.slow_regression
def test_cozi_interactions_ccr_nnd_cooccurrence_and_cozi_cn(qapp: Any) -> None:
    """Verify asymmetric COZI Z-scores, CCR, NND self-skip/calibration, co-occurrence, and Studio tabs."""
    df = _build_asymmetric_tissue_df()

    # 1. COZI directional interactions vs classical symmetric interactions
    cozi_via_wrapper = run_cozi_interactions(
        df, mode="knn", k=6, n_permutations=60, random_state=42
    )
    cozi_via_method = run_pairwise_interactions(
        df, mode="knn", k=6, n_permutations=60, random_state=42, method="cozi"
    )
    assert cozi_via_wrapper.ccr_matrix is not None
    assert np.allclose(
        cozi_via_wrapper.z_matrix.to_numpy(dtype=float),
        cozi_via_method.z_matrix.to_numpy(dtype=float),
    )
    assert "conditional_cell_ratio" in cozi_via_wrapper.pairwise_df.columns

    z_exh_tumor = float(cozi_via_wrapper.z_matrix.loc["ExhT", "Tumor"])
    z_tumor_exh = float(cozi_via_wrapper.z_matrix.loc["Tumor", "ExhT"])
    assert z_exh_tumor != pytest.approx(z_tumor_exh, abs=1e-3)

    ccr_exh_tumor = float(cozi_via_wrapper.ccr_matrix.loc["ExhT", "Tumor"])
    ccr_tumor_exh = float(cozi_via_wrapper.ccr_matrix.loc["Tumor", "ExhT"])
    assert ccr_exh_tumor > ccr_tumor_exh

    # 2. Nearest-Neighbor Distance: self-skip via k=2 + px vs um calibration
    nnd_px = compute_nearest_neighbor_distances(df, calibrated=False)
    nnd_um = compute_nearest_neighbor_distances(df, scale_factor=0.5, calibrated=True)
    assert nnd_px.unit_label == "px"
    assert nnd_um.unit_label == "um"
    assert float(nnd_px.pair_matrix.loc["ExhT", "ExhT"]) == pytest.approx(20.0)
    assert float(nnd_um.pair_matrix.loc["ExhT", "ExhT"]) == pytest.approx(10.0)
    assert float(nnd_um.pair_matrix.loc["ExhT", "Tumor"]) == pytest.approx(
        0.5 * float(nnd_px.pair_matrix.loc["ExhT", "Tumor"])
    )

    # 3. Spatial Co-Occurrence ratio: bordering ExhT enriched near Tumor vs distant Stroma
    co_occ = compute_spatial_co_occurrence(
        df, reference_type="Tumor", radii=[0.0, 35.0, 180.0, 450.0]
    )
    assert {"conditional_prob", "baseline_prob", "co_occurrence_ratio", "unit"}.issubset(
        co_occ.columns
    )
    near_exh = co_occ[(co_occ["target_type"] == "ExhT") & (co_occ["r_max"] <= 40.0)]
    near_str = co_occ[(co_occ["target_type"] == "Stroma") & (co_occ["r_max"] <= 40.0)]
    assert float(near_exh["co_occurrence_ratio"].iloc[0]) > float(
        near_str["co_occurrence_ratio"].iloc[0]
    )

    # 4. COZI Neighbor Preference CN + asymmetric COZI inter-CN coordination
    cn_res = run_cozi_neighborhood_cn(
        df,
        window_mode="knn",
        k_neighbors=8,
        clustering_method="kmeans",
        n_niches=3,
        n_permutations=40,
        coordination_method="cozi",
        random_state=42,
    )
    assert isinstance(cn_res, MovingWindowCNResult)
    assert cn_res.inter_cn_coordination is not None
    assert cn_res.inter_cn_ccr is not None
    assert "Cellular_Neighborhood" in cn_res.updated_df.columns

    z_coord, ccr_coord = compute_inter_cn_coordination(
        cn_res.updated_df,
        method="cozi",
        graph_mode="knn",
        k_neighbors=8,
        n_permutations=40,
        return_ccr=True,
    )
    assert z_coord.shape == ccr_coord.shape
    assert not np.allclose(z_coord.to_numpy(dtype=float), z_coord.to_numpy(dtype=float).T)

    # 5. PairwiseInteractionsWidget & Studio 8 tabs + OVERLAY_NND + CellularNeighborhoodsWidget
    iw = PairwiseInteractionsWidget()
    nw = CellularNeighborhoodsWidget()
    inter_studio = None
    cn_studio = None
    try:
        assert iw.combo_interaction_method.currentText() == INTERACTION_METHOD_COZI
        iw.set_data(df, markers=["CD3", "CD8", "PanCK"], celltype_col="cell_type")
        iw.spin_permutations.setValue(30)
        res_ui = iw.run_analysis(sync=True)
        assert res_ui is not None and res_ui.ccr_matrix is not None

        iw.combo_interaction_method.setCurrentText(INTERACTION_METHOD_CLASSICAL)
        res_cl = iw.run_analysis(sync=True)
        assert res_cl is not None

        class _StudioState:
            scale_factor = 0.5
            scale_calibrated = True
            celltype_colors = {}

        class _StudioCtx:
            state = _StudioState()
            viewer = None
            color_svc = None

        inter_studio = PairwiseInteractionStudioDialog(
            res_ui,
            ctx=_StudioCtx(),
            df=df,
            celltype_col="cell_type",
        )
        tab_titles = [inter_studio.tabs.tabText(i) for i in range(inter_studio.tabs.count())]
        assert len(tab_titles) == 8
        assert "Conditional Cell Ratio (CCR) Heatmap" in tab_titles
        assert "Nearest-Neighbor Distance (Source -> Target)" in tab_titles
        assert "Spatial Co-Occurrence" in tab_titles
        assert "Pairwise Table" in tab_titles
        for t_idx in range(inter_studio.tabs.count()):
            inter_studio.tabs.setCurrentIndex(t_idx)
            qapp.processEvents()

        # Test NND canvas overlay without needing full ViewerController via lightweight viewer
        import napari

        viewer = napari.Viewer(show=False)
        try:
            class _Ctx:
                pass

            ctx = _Ctx()
            ctx.viewer = viewer
            ctx.state = None
            iw.set_data(df, markers=["CD3", "CD8", "PanCK"], celltype_col="cell_type", ctx=ctx)
            iw.combo_overlay_kind.setCurrentText(OVERLAY_NND)
            iw.combo_source_type.setCurrentText("ExhT")
            iw.combo_target_type.setCurrentText("Tumor")
            iw.highlight_edges_on_canvas()
            nnd_layers = [
                lyr
                for lyr in viewer.layers
                if (getattr(lyr, "metadata", None) or {}).get("metric")
                == "nearest_neighbor_distance"
            ]
            assert len(nnd_layers) >= 1
            assert nnd_layers[0].metadata["source_type"] == "ExhT"
            assert nnd_layers[0].metadata["target_type"] == "Tumor"
        finally:
            viewer.close()

        assert nw.combo_coord_method.currentText() == COORD_METHOD_COZI
        nw.set_data(df, markers=["CD3", "CD8", "PanCK"], celltype_col="cell_type")
        nw.set_method(METHOD_COZI_NEP)
        nw.spin_cozi_niches.setValue(3)
        cn_ui_res = nw.extract_neighborhoods(sync=True)
        assert isinstance(cn_ui_res, MovingWindowCNResult)
        assert cn_ui_res.inter_cn_ccr is not None

        cn_studio = CellularNeighborhoodStudioDialog(
            cn_ui_res,
            niche_metadata=nw.niche_metadata,
            phenotype_colors=nw.phenotype_colors,
        )
        cn_studio.tabs.setCurrentIndex(3)
        qapp.processEvents()
        assert len(cn_studio.tabs) >= 4
    finally:
        if inter_studio is not None:
            inter_studio.close()
        if cn_studio is not None:
            cn_studio.close()
        iw.close()
        nw.close()
        qapp.processEvents()


def test_anndata_dense_proteomics_and_sparse_2000_gene_consistency(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify dense compartment AnnData, 2,000-gene sparse CSR zero-densification, and round-trips."""
    # 1. Dense proteomics AnnData with nuclear/cytoplasm/membrane compartment layers + obsm["spatial"]
    df_prot = pd.DataFrame(
        [
            {
                "Image": "P1",
                "ObjectNumber": i + 1,
                "Pos_X": float(20 + (i % 6) * 20),
                "Pos_Y": float(20 + (i // 6) * 20),
                "cell_type": ("Tumor" if i % 2 == 0 else "CD8_T"),
                "CD3_mean": 5.0 + 0.1 * i,
                "CD3_nuc_mean": 1.0 + 0.05 * i,
                "CD3_cyto_mean": 3.0 + 0.05 * i,
                "CD3_mem_mean": 7.0 + 0.05 * i,
                "CD8_mean": 4.0 + 0.1 * i,
                "CD8_nuc_mean": 0.5,
                "CD8_cyto_mean": 2.5,
                "CD8_mem_mean": 6.0,
            }
            for i in range(24)
        ]
    )
    adata_prot = dataframe_to_anndata(
        df_prot, markers=["CD3", "CD8"], modality="protein", sparse_x=False
    )
    assert {"nuclear", "cytoplasm", "membrane"}.issubset(adata_prot.layers.keys())
    assert adata_prot.obsm["spatial"].shape == (24, 2)
    prot_h5ad = tmp_path / "proteomics.h5ad"
    write_spatial_anndata(adata_prot, prot_h5ad)
    adata_prot_back = read_spatial_anndata(prot_h5ad)
    df_prot_back = anndata_to_dataframe(adata_prot_back, include_markers=True)
    assert "CD3_nuc_mean" in df_prot_back.columns
    assert "CD3_cyto_mean" in df_prot_back.columns
    assert "CD3_mem_mean" in df_prot_back.columns
    assert np.allclose(df_prot_back["CD3_mem_mean"].to_numpy(), df_prot["CD3_mem_mean"].to_numpy())

    # 2. Sparse 2,000-gene spatial transcriptomics AnnData: verify zero full csr_matrix densification
    rng = np.random.default_rng(7)
    n_cells, n_genes = 60, 2000
    x_sparse = sp.random(n_cells, n_genes, density=0.05, format="csr", dtype=np.float32, random_state=7)
    base_df = _build_asymmetric_tissue_df().iloc[:n_cells].copy().reset_index(drop=True)
    obs_df = base_df[["Image", "ObjectNumber", "Pos_X", "Pos_Y", "cell_type"]].copy()
    obs_df.index = [f"cell_{i}" for i in range(n_cells)]
    var_df = pd.DataFrame(index=[f"Gene_{g:04d}" for g in range(n_genes)])
    adata_rna = ad.AnnData(
        X=x_sparse,
        obs=obs_df,
        var=var_df,
        obsm={"spatial": base_df[["Pos_X", "Pos_Y"]].to_numpy(dtype=np.float64)},
        uns={"iris": {"modality": "transcriptomics", "scale_factor": 0.5, "scale_calibrated": True}},
    )
    rna_h5ad = tmp_path / "sparse_rna_2000.h5ad"
    write_spatial_anndata(adata_rna, rna_h5ad)
    adata_rna_loaded = read_spatial_anndata(rna_h5ad)
    assert sp.issparse(adata_rna_loaded.X)

    orig_toarray = sp.csr_matrix.toarray
    orig_todense = sp.csr_matrix.todense
    dense_calls: List[Tuple[int, int]] = []

    def _spy_toarray(self_mat: Any, *args: Any, **kwargs: Any) -> np.ndarray:
        dense_calls.append(tuple(self_mat.shape))
        return orig_toarray(self_mat, *args, **kwargs)

    def _spy_todense(self_mat: Any, *args: Any, **kwargs: Any) -> Any:
        dense_calls.append(tuple(self_mat.shape))
        return orig_todense(self_mat, *args, **kwargs)

    monkeypatch.setattr(sp.csr_matrix, "toarray", _spy_toarray)
    monkeypatch.setattr(sp.csr_matrix, "todense", _spy_todense)

    canon_from_adata = ensure_canonical_dataframe(adata_rna_loaded, include_markers=False)
    assert len(canon_from_adata) == n_cells
    assert dense_calls == []

    # Run all 4 analyzer engines on AnnData vs DataFrame and assert identical numbers
    dens_ad = compute_cell_density(adata_rna_loaded)
    dens_df = compute_cell_density(canon_from_adata)
    assert np.allclose(
        dens_ad.summary_df["Mean_Density"].to_numpy(dtype=float),
        dens_df.summary_df["Mean_Density"].to_numpy(dtype=float),
    )

    prop_ad = compute_cell_proportions(adata_rna_loaded)
    prop_df = compute_cell_proportions(canon_from_adata)
    assert np.allclose(
        prop_ad.summary_df["Mean_Proportion"].to_numpy(dtype=float),
        prop_df.summary_df["Mean_Proportion"].to_numpy(dtype=float),
    )

    inter_ad = run_cozi_interactions(adata_rna_loaded, mode="knn", k=6, n_permutations=30, random_state=11)
    inter_df = run_cozi_interactions(canon_from_adata, mode="knn", k=6, n_permutations=30, random_state=11)
    assert np.allclose(
        inter_ad.z_matrix.to_numpy(dtype=float),
        inter_df.z_matrix.to_numpy(dtype=float),
        equal_nan=True,
    )

    cn_ad = run_moving_window_cn(adata_rna_loaded, window_mode="knn", k_neighbors=8, n_niches=3, n_permutations=20)
    cn_df = run_moving_window_cn(canon_from_adata, window_mode="knn", k_neighbors=8, n_niches=3, n_permutations=20)
    assert np.allclose(cn_ad.centers, cn_df.centers)

    lda_ad = run_spatial_lda(adata_rna_loaded, n_topics=3, n_iters=2, random_state=11)
    assert dense_calls == []

    # Test .write_to_anndata() for SpatialGraphResult, Density, Proportion, Interaction, CN, LDA, Phenotyping
    graph_res = build_spatial_graph(adata_rna_loaded, mode="knn", k=6)
    assert isinstance(graph_res, SpatialGraphResult)
    assert isinstance(dens_ad, DensityResult)
    assert isinstance(prop_ad, ProportionResult)
    assert isinstance(inter_ad, InteractionResult)
    assert isinstance(cn_ad, MovingWindowCNResult)
    assert isinstance(lda_ad, SpatialLDAResult)

    graph_res.write_to_anndata(adata_rna_loaded)
    dens_ad.write_to_anndata(adata_rna_loaded)
    prop_ad.write_to_anndata(adata_rna_loaded)
    inter_ad.write_to_anndata(adata_rna_loaded)
    cn_ad.write_to_anndata(adata_rna_loaded)
    lda_ad.write_to_anndata(adata_rna_loaded)

    obj_ids_pred = base_df["ObjectNumber"].to_numpy()
    prob_df = pd.DataFrame(
        {
            "Tumor": np.where(base_df["cell_type"] == "Tumor", 0.85, 0.10),
            "ExhT": np.where(base_df["cell_type"] == "ExhT", 0.85, 0.05),
            "Stroma": np.where(base_df["cell_type"] == "Stroma", 0.85, 0.05),
        },
        index=obj_ids_pred,
    )
    pred_res = PhenotypingPredictionResult(
        method_name="TestEnsemble",
        labels=pd.Series(base_df["cell_type"].to_numpy(), index=obj_ids_pred),
        probabilities=prob_df,
        confidence=pd.Series(rng.uniform(0.7, 0.99, size=n_cells), index=obj_ids_pred),
    )
    pred_res.write_to_anndata(adata_rna_loaded, col_prefix="test")

    assert "spatial_connectivities" in adata_rna_loaded.obsp
    assert "iris_density" in adata_rna_loaded.uns
    assert "iris_proportion" in adata_rna_loaded.uns
    assert "iris_interactions" in adata_rna_loaded.uns
    assert "iris_neighborhoods" in adata_rna_loaded.uns
    assert "iris_spatial_lda" in adata_rna_loaded.uns
    assert "X_spatial_lda" in adata_rna_loaded.obsm
    assert "test" in adata_rna_loaded.obs.columns
    assert "test_confidence" in adata_rna_loaded.obs.columns
    assert "probs_TestEnsemble" in adata_rna_loaded.obsm
    assert "probs_TestEnsemble_classes" in adata_rna_loaded.uns

    roundtrip_path = tmp_path / "enriched_roundtrip.h5ad"
    write_spatial_anndata(adata_rna_loaded, roundtrip_path)
    adata_rt = read_spatial_anndata(roundtrip_path)
    assert "spatial_connectivities" in adata_rt.obsp
    assert "Cellular_Neighborhood" in adata_rt.obs.columns
    assert sp.issparse(adata_rt.X)

    # IrisDataAdapter.from_file caps dense dataframe markers at max_dense_markers=256 while preserving 2,000-gene _adata
    adapter = IrisDataAdapter.from_file(roundtrip_path)
    assert adapter._adata is not None
    assert int(adapter._adata.n_vars) == n_genes
    assert len(adapter.markers) == 256


@pytest.mark.slow_regression
def test_viewer_anndata_state_and_live_cn_sync_e2e(qapp: Any, tmp_path: Path) -> None:
    """Verify .h5ad loading into ViewerAppState.master_adata and live CN sync across widgets."""
    img_dir, _, df, _ = _create_masked_multisample_cohort(
        tmp_path, sample_names=("S1",), markers=("CD3", "CD8", "PanCK")
    )
    adata_in = dataframe_to_anndata(df, markers=["CD3", "CD8", "PanCK"], modality="protein")
    h5ad_path = tmp_path / "cohort.h5ad"
    write_spatial_anndata(adata_in, h5ad_path)

    ctrl = ViewerController(show=False)
    try:
        QTest.qWait(220)
        qapp.processEvents()
        sample_names = _bind_directory_to_controller(ctrl, img_dir, ["CD3", "CD8", "PanCK"])
        ctrl.multi_sample_svc.add_samples_to_canvas(sample_names)
        _pump_until(
            qapp,
            lambda: len(ctrl._active_workers) == 0
            and "S1" in ctrl.state.multi_sample_images,
        )
        ctrl.annotation_svc.load_annotation_file(str(h5ad_path), show_dialog=False)
        qapp.processEvents()

        assert ctrl.state.master_adata is not None
        assert int(ctrl.state.master_adata.n_obs) == len(df)
        assert ctrl.state.master_df is not None

        # Extract neighborhoods and verify live propagation to master_df, master_adata, combo_ref, and MarkerExpressionWidget
        ctrl.analyzer_panel.switch_tab(3)
        nw = ctrl.analyzer_panel.neighborhoods_widget
        nw.set_method(METHOD_MOVING_WINDOW)
        nw.spin_mw_niches.setValue(2)
        nw.extract_neighborhoods(sync=True)
        qapp.processEvents()

        assert "Cellular_Neighborhood" in ctrl.state.master_df.columns
        assert "Cellular_Neighborhood" in ctrl.state.master_adata.obs.columns
        assert ctrl.control_widget.combo_ref.findText("Cellular_Neighborhood") >= 0
        assert ctrl.marker_widget.combo_group_by.findText("Cellular_Neighborhood") >= 0
        assert "Cellular_Neighborhood" in ctrl.marker_widget.df.columns

        # Rename CN 0 and verify immediate sync into state, AnnData, and MarkerExpressionWidget
        nw.set_cn_name(0, "Tumor_Niche_Alpha")
        qapp.processEvents()
        assert "Tumor_Niche_Alpha" in set(ctrl.state.master_df["Cellular_Neighborhood"].astype(str))
        assert "Tumor_Niche_Alpha" in set(
            ctrl.state.master_adata.obs["Cellular_Neighborhood"].astype(str)
        )
        assert "Tumor_Niche_Alpha" in set(
            ctrl.marker_widget.df["Cellular_Neighborhood"].astype(str)
        )
    finally:
        _close_controller(qapp, ctrl)


@pytest.mark.slow_regression
def test_batch_export_dialog_modes_and_headless_cli(qapp: Any, tmp_path: Path) -> None:
    """Verify SpatialBatchExportDialog 3 modes, panel button, and headless iris analyze/inspect CLI."""
    df = _build_asymmetric_tissue_df()
    adata = dataframe_to_anndata(
        df, markers=["CD3", "CD8", "PanCK"], modality="protein"
    )
    h5ad_in = tmp_path / "cli_input.h5ad"
    write_spatial_anndata(adata, h5ad_in)

    # 1. Dialog defaults & 3 export modes
    panel = IrisAnalyzerPanelWidget()
    dlg_default = None
    try:
        panel.set_data(df, markers=["CD3", "CD8", "PanCK"], celltype_col="cell_type")
        assert hasattr(panel, "btn_batch_export")
        dlg_default = panel.open_batch_export_dialog()
        assert isinstance(dlg_default, SpatialBatchExportDialog)
        assert dlg_default.current_export_mode() == "results_only"
        assert dlg_default.combo_export_mode.currentText() == "Results Only (Tables & Manifest)"
        assert dlg_default.chk_xlsx.isEnabled() is True
        assert dlg_default.chk_pdf.isEnabled() is False

        # Mode 1: results_only -> tables, xlsx, h5ad, manifest; zero figures
        out_res = tmp_path / "out_results_only"
        dlg_default.edit_output_dir.setText(str(out_res))
        res_only = dlg_default.run_export(sync=True)
        assert res_only is not None
        assert res_only.report_xlsx_path is not None and res_only.report_xlsx_path.is_file()
        assert res_only.manifest_path is not None and res_only.manifest_path.is_file()
        assert len(res_only.written_tables) >= 4
        assert any(p.suffix == ".h5ad" and p.is_file() for p in res_only.written_single_cell)
        assert res_only.written_figures == []
        assert not list(out_res.rglob("*.pdf"))
        assert not list(out_res.rglob("*.png"))

        manifest_data = json.loads(res_only.manifest_path.read_text(encoding="utf-8"))
        assert manifest_data["export_mode"] == "results_only"

        # Mode 2: figures_only -> PDF/PNG/SVG figures; zero CSV/xlsx tables
        out_fig = tmp_path / "out_figures_only"
        dlg_default.combo_export_mode.setCurrentIndex(1)
        assert dlg_default.current_export_mode() == "figures_only"
        assert dlg_default.chk_pdf.isEnabled() is True
        assert dlg_default.chk_xlsx.isEnabled() is False
        dlg_default.edit_output_dir.setText(str(out_fig))
        fig_only = dlg_default.run_export(sync=True)
        assert fig_only is not None
        assert len(fig_only.written_figures) > 0
        assert any(p.suffix == ".pdf" and p.is_file() for p in fig_only.written_figures)
        assert any(p.suffix == ".png" and p.is_file() for p in fig_only.written_figures)
        assert not list(out_fig.rglob("*.csv"))
        assert not list(out_fig.rglob("*.xlsx"))

        # Mode 3: both -> tables + xlsx + h5ad + manifest + figures
        out_both = tmp_path / "out_both"
        dlg_default.combo_export_mode.setCurrentIndex(2)
        assert dlg_default.current_export_mode() == "both"
        dlg_default.edit_output_dir.setText(str(out_both))
        res_both = dlg_default.run_export(sync=True)
        assert res_both is not None
        assert res_both.report_xlsx_path is not None and res_both.report_xlsx_path.is_file()
        assert res_both.manifest_path is not None and res_both.manifest_path.is_file()
        assert len(res_both.written_tables) >= 4
        assert len(res_both.written_figures) > 0
        assert any(p.suffix == ".h5ad" and p.is_file() for p in res_both.written_single_cell)
    finally:
        if dlg_default is not None:
            dlg_default.close()
        panel.close()
        qapp.processEvents()

    # 2. Headless CLI subprocesses: `iris inspect <.h5ad>` & `iris analyze <.h5ad>` with zero GUI imports
    iris_bin = Path(sys.executable).parent / "iris"
    cli_cmd_prefix = [str(iris_bin)] if iris_bin.is_file() else [sys.executable, "-m", "iris_viewer.main"]

    insp_proc = subprocess.run(
        [*cli_cmd_prefix, "inspect", str(h5ad_in)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert insp_proc.returncode == 0, insp_proc.stderr
    assert "Format: H5AD (AnnData)" in insp_proc.stdout

    cli_out = tmp_path / "cli_analyze_out"
    ana_proc = subprocess.run(
        [
            *cli_cmd_prefix,
            "analyze",
            str(h5ad_in),
            "-o",
            str(cli_out),
            "--export-mode",
            "results_only",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ana_proc.returncode == 0, ana_proc.stderr
    assert (cli_out / "IRIS_Spatial_Analysis_Report.xlsx").is_file()
    assert (cli_out / "analysis_manifest.json").is_file()
    assert not list(cli_out.rglob("*.png"))

    # Verify zero qtpy / PyQt5 / napari imports when executing main() headlessly in-process
    repo_src = Path(__file__).resolve().parents[2] / "src"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_src) + os.pathsep + env.get("PYTHONPATH", "")
    headless_out = tmp_path / "cli_headless_guard"
    guard_code = (
        "import sys\n"
        "for mod in ('napari', 'qtpy', 'PyQt5', 'PyQt6', 'PySide2', 'PySide6'):\n"
        "    sys.modules[mod] = None\n"
        "from iris_viewer.main import main\n"
        f"rc1 = main(['inspect', {str(h5ad_in)!r}])\n"
        "assert rc1 == 0\n"
        f"rc2 = main(['analyze', {str(h5ad_in)!r}, '-o', {str(headless_out)!r}, '--export-mode', 'results_only'])\n"
        "assert rc2 == 0\n"
        "for mod in ('napari', 'qtpy', 'PyQt5', 'PyQt6', 'PySide2', 'PySide6'):\n"
        "    assert sys.modules.get(mod) is None, f'GUI module leaked: {mod}'\n"
        "print('HEADLESS_CLI_OK')\n"
    )
    guard_proc = subprocess.run(
        [sys.executable, "-c", guard_code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert guard_proc.returncode == 0, guard_proc.stderr
    assert "HEADLESS_CLI_OK" in guard_proc.stdout


def test_batch_export_explicit_uncalibrated_pixel_mode_ignores_stored_scale(tmp_path: Path) -> None:
    """Explicit scale_calibrated=False keeps cells/10^6 px^2 densities free of 0.5 um/px scaling."""
    from iris_analyzer.batch_export import SpatialBatchExportConfig, run_spatial_batch_export

    assert SpatialBatchExportConfig(scale_factor=0.5).scale_calibrated is True
    assert SpatialBatchExportConfig().scale_calibrated is False

    rng = np.random.default_rng(11)
    df = pd.DataFrame(
        {
            "Image": "S1",
            "Pos_X": rng.uniform(0.0, 800.0, 300),
            "Pos_Y": rng.uniform(0.0, 800.0, 300),
            "cell_type": rng.choice(["A", "B"], 300),
        }
    )

    def _run(name: str, **cfg_kw: Any) -> Any:
        cfg = SpatialBatchExportConfig(
            output_dir=tmp_path / name,
            modules=["density"],
            density_unit="1e6_px2",
            export_xlsx=False,
            export_csv=False,
            export_h5ad=False,
            **cfg_kw,
        )
        return run_spatial_batch_export(df.copy(), cfg)

    forced = _run("forced_px", scale_factor=0.5, scale_calibrated=False)
    plain = _run("plain_px", scale_factor=1.0, scale_calibrated=False)
    assert forced.adata.uns["iris"]["scale_calibrated"] is False
    assert float(forced.adata.uns["iris"]["scale_factor"]) == 1.0

    f_rep = forced.density_result.replicates_df
    p_rep = plain.density_result.replicates_df
    assert set(f_rep["Unit"]) == set(p_rep["Unit"])
    assert all("px" in str(u) for u in f_rep["Unit"])
    np.testing.assert_allclose(f_rep["Density"].to_numpy(), p_rep["Density"].to_numpy())

    areas = forced.density_result.roi_areas_df
    assert float(areas["Scale_um_per_px"].iloc[0]) == 1.0
    all_row = f_rep[f_rep["cell_type"] == "All Cells"].iloc[0]
    assert np.isclose(
        float(all_row["Density"]),
        float(all_row["Count"]) / float(areas["Pixel_Area"].iloc[0]) * 1e6,
    )
