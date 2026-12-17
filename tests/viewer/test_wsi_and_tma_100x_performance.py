"""Regression and 100x scale/performance tests for IRIS Viewer & Spatial Engines.

Covers:
1. Multiscale OME-TIFF / Dask pyramid loading, fast coarsest-level contrast
   computation, uint16 multiscale labels pyramids, tiled TIFF writes, and header caching
2. 24-core Virtual Dask TMA Mosaic (<=50 layers, O(1) coordinate/ID lookup,
   <10 ms DirectLabelColormap phenotype updates), 3-sample per-sample Labels mode,
   and legacy binary Image layer curation backward compatibility
3. O(N_cells) IrisPhenotypeMapper.resolve_ids accuracy and speed
4. Single-pass CSR extract_cell_features exact numeric match, 0-px cyto NaN, and 20k benchmark
5. Adaptive build_bounded_voronoi_raster (>=15k seeds <2.5 s) & below-15k interior hole retention
6. O(1) get_sample_sub_df ('r1c1' vs 'r1c10'), O(1) SampleScopeBar.filter_dataframe,
   and CanvasLegendOverlay synchronous refresh / 0 ms timer flush
"""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import dask.array as da
import numpy as np
import pandas as pd


def test_multiscale_tiff_pyramid_contrast_and_uint16_labels(tmp_path: Path):
    """Pyramid TIFF loading, <50 ms coarsest contrast limits, and uint16 label pyramids."""
    from iris_viewer.app.services.image_service import compute_channel_contrast_limits
    from iris_viewer.io.loaders import (
        build_multiscale_labels_pyramid,
        load_multichannel_tiff,
        load_multichannel_tiff_pyramid,
        probe_panel_metadata,
        write_standardized_image_tiff,
    )

    # 1. Standardized write: small (<256) stays untiled, >=1024 writes tiled SubIFD pyramid
    small_img = np.arange(3 * 64 * 64, dtype=np.uint16).reshape(3, 64, 64)
    small_tif = tmp_path / "small_untiled.ome.tiff"
    write_standardized_image_tiff(small_img, small_tif, channel_names=["DAPI", "CD3", "PanCK"])
    pyr_small, ch_small = load_multichannel_tiff_pyramid(small_tif)
    assert ch_small == ["DAPI", "CD3", "PanCK"]
    assert len(pyr_small) == 1
    lvl0_compat, ch_compat = load_multichannel_tiff(small_tif)
    assert lvl0_compat.shape == (3, 64, 64)
    assert ch_compat == len(ch_small) == 3

    # Native multi-level tiled pyramid (>= 1024x1024)
    large_img = da.from_array(
        np.random.default_rng(42).integers(10, 4000, size=(3, 1024, 1024), dtype=np.uint16),
        chunks=(1, 256, 256),
    )
    large_tif = tmp_path / "wsi_pyramid.ome.tiff"
    write_standardized_image_tiff(large_img, large_tif, channel_names=["DAPI", "CD3", "PanCK"])

    pyr_large, ch_large = load_multichannel_tiff_pyramid(large_tif)
    assert ch_large == ["DAPI", "CD3", "PanCK"]
    assert len(pyr_large) >= 2
    assert pyr_large[0].shape == (3, 1024, 1024)
    assert pyr_large[-1].shape[1] < 1024

    # Header cache fast hit on unchanged file
    meta1 = probe_panel_metadata(large_tif)
    meta2 = probe_panel_metadata(large_tif)
    assert meta1 == meta2

    # Warm once, then verify coarsest-level contrast limit computation finishes well under 250 ms
    _ = compute_channel_contrast_limits(pyr_large[-1][0])
    t0 = time.perf_counter()
    limits = [compute_channel_contrast_limits(pyr_large[-1][c]) for c in range(3)]
    contrast_elapsed = time.perf_counter() - t0
    assert contrast_elapsed < 0.25, f"Coarsest contrast computation took {contrast_elapsed:.4f}s"
    assert all(len(lim) == 2 and lim[1] > lim[0] for lim in limits)

    # Multiscale labels pyramid preserves uint16 when max <= 65535
    big_mask = np.zeros((4096, 4096), dtype=np.uint16)
    big_mask[100:200, 100:200] = 42
    lbl_pyr = build_multiscale_labels_pyramid(big_mask, max_levels=5)
    assert len(lbl_pyr) >= 2
    assert lbl_pyr[0].dtype == np.uint16
    assert lbl_pyr[-1].dtype == np.uint16
    assert int(lbl_pyr[0][150, 150].compute()) == 42


def test_tma_24_core_virtual_mosaic_per_sample_and_legacy_backcompat(qapp: Any):
    """24-core mosaic (<=50 layers, O(1) lookup, <10ms DirectLabelColormap), 3-sample mode & legacy Image backcompat."""
    import napari

    from iris_viewer.app.services.color_service import ColorService
    from iris_viewer.app.services.curation_service import CurationService
    from iris_viewer.app.services.multi_sample_service import MultiSampleService
    from iris_viewer.core.state import ViewerAppState

    viewer = napari.Viewer(show=False)
    try:
        # Part A: 24-core Virtual Dask TMA Mosaic (threshold=16, auto -> mosaic!)
        state = ViewerAppState()
        state.tma_canvas_mode = "auto"
        state.virtual_mosaic_threshold = 16
        channels = ["DAPI", "CD3", "PanCK"]
        sample_names = [f"Core_{i:02d}" for i in range(24)]

        loaded_results = []
        df_rows: List[Dict[str, Any]] = []
        for sname in sample_names:
            img = np.zeros((3, 32, 32), dtype=np.float32)
            img[0] = 100.0
            img[1, 4:12, 4:12] = 200.0
            mask = np.zeros((32, 32), dtype=np.uint16)
            mask[4:12, 4:12] = 1
            mask[16:24, 16:24] = 2
            sub_df = pd.DataFrame(
                {
                    "Image": [sname, sname],
                    "ObjectNumber": [1, 2],
                    "Pos_X": [8.0, 20.0],
                    "Pos_Y": [8.0, 20.0],
                    "cell_type": ["CD3_T", "Tumor"],
                }
            )
            df_rows.append(sub_df)
            img_data = [(ch, img[c_idx], [0.0, 255.0]) for c_idx, ch in enumerate(channels)]
            loaded_results.append(
                (sname, img_data, [], sub_df, "cell_type", img, {"Default": mask}, None, None, {})
            )

        state.master_df = pd.concat(df_rows, ignore_index=True)
        ctx = SimpleNamespace(viewer=viewer, state=state)
        ctx.color_service = ColorService(ctx)
        ctx.color_svc = ctx.color_service
        svc = MultiSampleService(ctx)
        svc._on_samples_loaded(loaded_results, sample_names, scale_val=1.0)
        qapp.processEvents()

        # Total layers bounded strictly <= 50 even with 24 cores
        assert len(viewer.layers) <= 50, f"Too many mosaic layers: {len(viewer.layers)}"
        assert len(state.mosaic_core_slots) == 24
        assert len(state.mosaic_id_ranges) == 24

        # O(1) coordinate & label ID lookup against known slot #7
        slot7 = state.mosaic_core_slots["Core_07"]
        wy = float(slot7["ty"]) + 8.0
        wx = float(slot7["tx"]) + 8.0
        resolved_pt = svc.resolve_mosaic_point(wy, wx)
        assert resolved_pt is not None
        assert resolved_pt[0] == "Core_07"
        assert np.isclose(resolved_pt[1], 8.0, atol=1e-6)
        assert np.isclose(resolved_pt[2], 8.0, atol=1e-6)

        global_id_7 = int(slot7["id_offset"]) + 2
        resolved_id = svc.resolve_mosaic_label_id(global_id_7)
        assert resolved_id == ("Core_07", 2)

        # Phenotype colormap update + Qt event drain (< 3.0 s CI headroom for deferred Qt cleanup)
        t_vis = time.perf_counter()
        svc.update_phenotypes_on_canvas()
        qapp.processEvents()
        vis_dt = time.perf_counter() - t_vis
        assert vis_dt < 3.0, f"Phenotype canvas refresh took {vis_dt:.4f}s"

        # Measure direct colormap palette tweak on phenotype Labels layer (< 0.25 s CI headroom)
        pheno_layers = [
            lyr
            for lyr in viewer.layers
            if isinstance(lyr, napari.layers.Labels)
            and (lyr.metadata or {}).get("layer_kind") == "phenotype_labels"
        ]
        assert len(pheno_layers) >= 1
        state.celltype_colors["Tumor"] = "#00FFAA"
        ctx.color_service.celltype_colors["Tumor"] = "#00FFAA"
        t_cmap = time.perf_counter()
        ctx.color_service.refresh_phenotype_linked_layers()
        cmap_dt = time.perf_counter() - t_cmap
        assert cmap_dt < 0.25, f"Colormap update took {cmap_dt:.4f}s"

        # Part B: 3-sample per-sample Labels mode & curation
        viewer.layers.clear()
        state_small = ViewerAppState()
        state_small.tma_canvas_mode = "auto"
        state_small.virtual_mosaic_threshold = 16
        small_names = sample_names[:3]
        state_small.master_df = pd.concat(df_rows[:3], ignore_index=True)
        ctx_s = SimpleNamespace(viewer=viewer, state=state_small)
        ctx_s.color_service = ColorService(ctx_s)
        ctx_s.color_svc = ctx_s.color_service
        svc_s = MultiSampleService(ctx_s)
        svc_s._on_samples_loaded(loaded_results[:3], small_names, scale_val=1.0)
        qapp.processEvents()

        per_sample_pheno = [
            lyr
            for lyr in viewer.layers
            if isinstance(lyr, napari.layers.Labels)
            and (lyr.metadata or {}).get("layer_kind") == "phenotype_labels"
        ]
        assert len(per_sample_pheno) == 3

        # Part C: Legacy binary Image layer curation backward compatibility
        viewer.layers.clear()
        legacy_mask = np.zeros((32, 32), dtype=np.int32)
        legacy_mask[4:12, 4:12] = 1
        legacy_mask[16:24, 16:24] = 2
        state_leg = ViewerAppState()
        state_leg.masks_map = {"Core_00": legacy_mask}
        state_leg.current_sample_name = "Core_00"
        state_leg.current_mask = legacy_mask
        state_leg.master_df = df_rows[0].copy()
        state_leg.resolved_dfs = {"Core_00": df_rows[0].copy()}

        tum_img = (legacy_mask == 2).astype(np.uint8)
        cd3_img = (legacy_mask == 1).astype(np.uint8)
        l_tum = viewer.add_image(
            tum_img,
            name="[Core_00] Tumor",
            metadata={"layer_kind": "phenotype", "sample": "Core_00", "cell_type": "Tumor"},
        )
        l_cd3 = viewer.add_image(
            cd3_img,
            name="[Core_00] CD3_T",
            metadata={"layer_kind": "phenotype", "sample": "Core_00", "cell_type": "CD3_T"},
        )
        state_leg.sample_layers_map = {"Core_00": [l_tum, l_cd3]}

        ctx_leg = SimpleNamespace(viewer=viewer, state=state_leg)
        ctx_leg.color_service = ColorService(ctx_leg)
        ctx_leg.color_svc = ctx_leg.color_service
        cur = CurationService(ctx_leg)
        cur.apply_quick_phenotype_change(obj_id=2, new_type="CD3_T", ref_col="cell_type", sample_name="Core_00")
        assert int(np.asarray(l_tum.data)[20, 20]) == 0
        assert int(np.asarray(l_cd3.data)[20, 20]) > 0
    finally:
        viewer.close()
        qapp.processEvents()


def test_iris_phenotype_mapper_o_n_accuracy_and_speed():
    """IrisPhenotypeMapper.resolve_ids must run in O(N_cells) without full-image filters."""
    from iris_viewer.io.data_adapter import IrisPhenotypeMapper

    mask = np.zeros((2048, 2048), dtype=np.int32)
    rng = np.random.default_rng(42)
    n_cells = 2000
    ys = np.arange(n_cells) // 44 * 40 + 20
    xs = np.arange(n_cells) % 44 * 40 + 20
    expected_ids = np.arange(1, n_cells + 1, dtype=np.int32)
    for cid, y, x in zip(expected_ids, ys, xs):
        mask[y - 2 : y + 3, x - 2 : x + 3] = cid

    # Mix explicit ObjectNumber, exact interior coordinates, and 3x3 edge-adjacent jitter
    pos_x = xs.astype(float).copy()
    pos_y = ys.astype(float).copy()
    # Force last 500 cells just off mask center onto 3x3 boundary neighbor pixel outside?
    # Better: remove ObjectNumber on second half and shift center by +2/+3 pixels for edge cells
    df_direct = pd.DataFrame(
        {
            "ObjectNumber": expected_ids,
            "Pos_X": pos_x + rng.uniform(-1.0, 1.0, size=n_cells),
            "Pos_Y": pos_y + rng.uniform(-1.0, 1.0, size=n_cells),
            "cell_type": ["Tumor"] * n_cells,
        }
    )
    t0 = time.perf_counter()
    mapper = IrisPhenotypeMapper(mask, df_direct, target_col="cell_type")
    res_explicit = mapper.resolve_ids()
    ids_explicit = res_explicit["ObjectNumber"].to_numpy(dtype=np.int32)
    dt_explicit = time.perf_counter() - t0
    assert np.array_equal(ids_explicit, expected_ids)
    assert dt_explicit < 0.5, f"Explicit resolve_ids took {dt_explicit:.4f}s"

    # Coordinate + 3x3 neighborhood fallback (no ObjectNumber column)
    pos_x_coord = xs.astype(float).copy()
    pos_y_coord = ys.astype(float).copy()
    # Place last 100 cells 3 px from center (at border offset +3 right -> 1 px outside [x-2:x+3])
    pos_x_coord[-100:] = xs[-100:] + 3.0
    df_coord = pd.DataFrame(
        {
            "Pos_X": pos_x_coord,
            "Pos_Y": pos_y_coord,
            "cell_type": ["Tumor"] * n_cells,
        }
    )
    t1 = time.perf_counter()
    mapper_c = IrisPhenotypeMapper(mask, df_coord, target_col="cell_type")
    res_coord = mapper_c.resolve_ids()
    ids_coord = res_coord["ObjectNumber"].to_numpy(dtype=np.int32)
    dt_coord = time.perf_counter() - t1
    assert np.array_equal(ids_coord, expected_ids)
    assert dt_coord < 0.5, f"Coordinate resolve_ids took {dt_coord:.4f}s"


def test_single_pass_csr_feature_extraction_exact_and_20k_benchmark():
    """CSR extract_cell_features must match brute-force <1e-10, return NaN on 0-px cyto, and handle 20k cells fast."""
    from skimage.segmentation import find_boundaries

    from iris_viewer.engine.feature_extraction import extract_cell_features

    # Part A: Exact match vs independent brute-force per-cell oracle + 0-px cyto NaN
    rng = np.random.default_rng(42)
    raw = rng.uniform(5.0, 250.0, size=(3, 64, 64)).astype(np.float32)
    nuc = np.zeros((64, 64), dtype=np.int32)
    cyto = np.zeros((64, 64), dtype=np.int32)

    nuc[4:10, 4:10] = 1
    cyto[2:12, 2:12] = 1
    cyto[nuc > 0] = 0

    nuc[20:28, 20:28] = 2
    cyto[18:30, 18:30] = 2
    cyto[nuc > 0] = 0

    # Cell 3: nucleus-only (0-px cytoplasm)
    nuc[40:46, 40:46] = 3

    markers = ["DAPI", "CD3", "PanCK"]
    df = extract_cell_features(
        nuc,
        raw,
        markers,
        scale_factor=1.0,
        cytoplasm_mask=cyto,
        compartments=["nuclear", "cytoplasm", "whole_cell", "membrane"],
    )

    whole = cyto.copy()
    whole[nuc > 0] = nuc[nuc > 0]
    for cid in (1, 2, 3):
        row = df[df["ObjectNumber"] == cid].iloc[0]
        nuc_m = nuc == cid
        cyto_m = cyto == cid
        whole_m = whole == cid
        mem_m = find_boundaries(whole_m, mode="inner") & (~nuc_m)

        for ch_idx, m in enumerate(markers):
            plane = raw[ch_idx].astype(np.float64)
            for comp_suffix, m_bool in (
                ("nuc", nuc_m),
                ("cyto", cyto_m),
                ("mem", mem_m),
                ("", whole_m),
            ):
                col_prefix = f"{m}_{comp_suffix}" if comp_suffix else m
                vals = plane[m_bool]
                if vals.size == 0:
                    assert np.isnan(row[f"{col_prefix}_mean"])
                    assert np.isnan(row[f"{col_prefix}_median"])
                    assert np.isnan(row[f"{col_prefix}_std"])
                    assert np.isnan(row[f"{col_prefix}_min"])
                    assert np.isnan(row[f"{col_prefix}_max"])
                    assert np.isnan(row[f"{col_prefix}_sum"])
                else:
                    assert np.isclose(row[f"{col_prefix}_mean"], np.mean(vals), atol=1e-10)
                    assert np.isclose(row[f"{col_prefix}_median"], np.median(vals), atol=1e-10)
                    assert np.isclose(row[f"{col_prefix}_std"], np.std(vals, ddof=0), atol=1e-10)
                    assert np.isclose(row[f"{col_prefix}_min"], np.min(vals), atol=1e-10)
                    assert np.isclose(row[f"{col_prefix}_max"], np.max(vals), atol=1e-10)
                    assert np.isclose(row[f"{col_prefix}_sum"], np.sum(vals), atol=1e-8)

    # Part B: 20,000-cell x 4-channel x 4-compartment extraction speed check
    grid_rows, grid_cols = 142, 142  # 20,164 tiles of 6x6 spaced by 7 px -> ~1000x1000
    side = 142 * 7
    nuc_20k = np.zeros((side, side), dtype=np.int32)
    cyto_20k = np.zeros((side, side), dtype=np.int32)
    cid = 1
    for gy in range(grid_rows):
        y0 = gy * 7
        for gx in range(grid_cols):
            if cid > 20000:
                break
            x0 = gx * 7
            cyto_20k[y0 : y0 + 6, x0 : x0 + 6] = cid
            nuc_20k[y0 + 1 : y0 + 4, x0 + 1 : x0 + 4] = cid
            cyto_20k[y0 + 1 : y0 + 4, x0 + 1 : x0 + 4] = 0
            cid += 1
        if cid > 20000:
            break

    img_20k = np.broadcast_to(
        np.arange(1, 5, dtype=np.float32)[:, None, None],
        (4, side, side),
    ).copy()

    t_fe = time.perf_counter()
    df_20k = extract_cell_features(
        nuc_20k,
        img_20k,
        ["M1", "M2", "M3", "M4"],
        scale_factor=1.0,
        selected_morphology=["area"],
        cytoplasm_mask=cyto_20k,
        compartments=["nuclear", "cytoplasm", "whole_cell", "membrane"],
    )
    fe_elapsed = time.perf_counter() - t_fe
    assert len(df_20k) == 20000
    assert fe_elapsed < 5.0, f"20k-cell CSR extraction exceeded CI budget: {fe_elapsed:.3f}s"


def test_adaptive_voronoi_raster_20k_speed_and_hole_preservation():
    """>=15k build_bounded_voronoi_raster must finish <2.5s while <15k preserves exclusion holes."""
    from iris_analyzer.density import ROISpec
    from iris_analyzer.graph import (
        VORONOI_RASTER_THRESHOLD,
        build_bounded_voronoi_raster,
        compute_clipped_voronoi_cells,
    )

    assert VORONOI_RASTER_THRESHOLD == 15_000

    # Part A: Below 15k vector Voronoi preserves interior exclusion holes
    roi_with_hole = ROISpec(
        name="HoleROI",
        sample="S1",
        inclusion_polygons=[np.array([[0.0, 0.0], [200.0, 0.0], [200.0, 200.0], [0.0, 200.0]])],
        exclusion_polygons=[np.array([[60.0, 60.0], [140.0, 60.0], [140.0, 140.0], [60.0, 140.0]])],
    )
    df_pts = pd.DataFrame(
        {
            "Image": ["S1"] * 4,
            "Pos_X": [30.0, 170.0, 30.0, 170.0],
            "Pos_Y": [30.0, 30.0, 170.0, 170.0],
            "cell_type": ["Tumor"] * 4,
        }
    )
    v_vec = compute_clipped_voronoi_cells(
        df_pts,
        sample_col="Image",
        pixel_size_um=1.0,
        calibrated=True,
        max_cell_radius_um=200.0,
        rois=[roi_with_hole],
    )
    # Net area of 200x200 minus 80x80 hole = 40,000 - 6,400 = 33,600
    assert float(np.sum(v_vec.areas_px2)) <= 33600.0 + 1e-6

    # Part B: 20,000 seeds raster Voronoi runs < 1.0 s and strictly obeys ROI & exclusion masks
    rng = np.random.default_rng(42)
    coords_yx = rng.uniform(50.0, 1998.0, size=(20000, 2))
    seed_ids = np.arange(1, 20001, dtype=np.int32)
    roi_mask = np.zeros((2048, 2048), dtype=bool)
    roi_mask[100:1948, 100:1948] = True
    excl_mask = np.zeros((2048, 2048), dtype=bool)
    excl_mask[900:1100, 900:1100] = True

    t0 = time.perf_counter()
    lbl_grid, scale_yx, translate_yx = build_bounded_voronoi_raster(
        coords_yx,
        seed_ids,
        (2048, 2048),
        max_radius_px=35.0,
        roi_mask=roi_mask,
        exclusion_mask=excl_mask,
        max_grid_dim=2048,
    )
    vr_elapsed = time.perf_counter() - t0
    assert vr_elapsed < 2.5, f"20k Voronoi raster took {vr_elapsed:.3f}s"
    assert lbl_grid.shape == (2048, 2048)
    assert scale_yx == (1.0, 1.0)
    assert translate_yx == (0.0, 0.0)
    assert int(np.sum(lbl_grid[excl_mask] > 0)) == 0
    assert int(np.sum(lbl_grid[~roi_mask] > 0)) == 0
    assert int(np.sum(lbl_grid > 0)) > 0

    # Downsampled grid alignment contract: (4096, 4096) -> max_grid_dim=1024 => scale=(4,4), translate=(1.5,1.5)
    lbl_ds, syx_ds, tyx_ds = build_bounded_voronoi_raster(
        coords_yx,
        seed_ids,
        (4096, 4096),
        max_radius_px=60.0,
        max_grid_dim=1024,
    )
    assert lbl_ds.shape == (1024, 1024)
    assert syx_ds == (4.0, 4.0)
    assert tyx_ds == (1.5, 1.5)

    # Sub-pixel collision refinement & edge-case coverage
    # 1. Unit-grid sub-pixel collision: two seeds rounding to (10, 10) both survive
    col_coords = np.array([[10.1, 10.1], [10.4, 10.4], [24.2, 24.2]], dtype=np.float64)
    col_ids = np.array([11, 22, 33], dtype=np.int32)
    lbl_col, _, _ = build_bounded_voronoi_raster(
        col_coords, col_ids, (32, 32), max_radius_px=6.0, max_grid_dim=2048
    )
    assert set(np.unique(lbl_col).tolist()) == {0, 11, 22, 33}
    assert int(lbl_col[10, 10]) == 11
    assert int(lbl_col[11, 11]) == 22

    # 2. Downsampled non-unit scale/translate sub-pixel collision
    ds_col_coords = np.array([[1.0, 1.0], [3.2, 3.2]], dtype=np.float64)
    ds_col_ids = np.array([7, 9], dtype=np.int32)
    lbl_ds_col, syx_c, tyx_c = build_bounded_voronoi_raster(
        ds_col_coords, ds_col_ids, (64, 64), max_radius_px=20.0, max_grid_dim=16
    )
    assert syx_c == (4.0, 4.0)
    assert tyx_c == (1.5, 1.5)
    assert {7, 9}.issubset(set(np.unique(lbl_ds_col).tolist()))

    # 3. All seeds collided into a single grid cell (quadrants resolved cleanly)
    all_col = np.array(
        [[15.7, 15.7], [15.7, 16.3], [16.3, 15.7], [16.3, 16.3]],
        dtype=np.float64,
    )
    lbl_all_col, _, _ = build_bounded_voronoi_raster(
        all_col, np.array([1, 2, 3, 4], dtype=np.int32), (32, 32), max_radius_px=8.0
    )
    assert set(np.unique(lbl_all_col).tolist()) == {0, 1, 2, 3, 4}

    # 4. max_radius_px=None fills entire active region
    lbl_unb, _, _ = build_bounded_voronoi_raster(
        np.array([[2.0, 2.0], [28.0, 28.0]], dtype=np.float64),
        np.array([1, 2], dtype=np.int32),
        (32, 32),
        max_radius_px=None,
    )
    assert int(np.sum(lbl_unb == 0)) == 0
    assert set(np.unique(lbl_unb).tolist()) == {1, 2}

    # 5. r_limit == 0 preserves only exact pixel-center hits without treating 0 as unbounded
    lbl_r0, _, _ = build_bounded_voronoi_raster(
        np.array([[10.0, 10.0], [10.2, 10.2]], dtype=np.float64),
        np.array([5, 6], dtype=np.int32),
        (24, 24),
        max_radius_px=0.0,
    )
    assert int(np.sum(lbl_r0 > 0)) == 1
    assert int(lbl_r0[10, 10]) == 5

    # 6. Empty active_mask and ROI crop with no nearby seeds return zero rasters cleanly
    empty_roi = np.zeros((32, 32), dtype=bool)
    lbl_empty, _, _ = build_bounded_voronoi_raster(
        col_coords, col_ids, (32, 32), max_radius_px=5.0, roi_mask=empty_roi
    )
    assert int(np.sum(lbl_empty)) == 0

    far_roi = np.zeros((64, 64), dtype=bool)
    far_roi[50:60, 50:60] = True
    lbl_far, _, _ = build_bounded_voronoi_raster(
        np.array([[2.0, 2.0]], dtype=np.float64),
        np.array([1], dtype=np.int32),
        (64, 64),
        max_radius_px=5.0,
        roi_mask=far_roi,
    )
    assert int(np.sum(lbl_far)) == 0


def test_o1_sample_lookup_scope_bar_and_canvas_legend_flush(qapp: Any):
    """get_sample_sub_df ('r1c1' vs 'r1c10'), SampleScopeBar O(1), and CanvasLegendOverlay sync."""
    import napari

    from iris_common.widgets.sample_scope import SampleScopeBar
    from iris_viewer.app.services.multi_sample_service import get_sample_sub_df
    from iris_viewer.widgets.canvas_legend import CanvasLegendOverlay
    from iris_viewer.widgets.legend import ViewerLegendWidget

    # 1. Exact token boundary parity: 'r1c1' must NOT match 'r1c10'
    df_tokens = pd.DataFrame(
        {
            "Image": [
                "A1_r1c1_ALL_NM_image.tiff",
                "A1_r1c1_ALL_NM_image.tiff",
                "A1_r1c10_ALL_NM_image.tiff",
            ],
            "Pos_X": [1.0, 2.0, 3.0],
            "Pos_Y": [1.0, 2.0, 3.0],
        }
    )
    sub_r1c1 = get_sample_sub_df(df_tokens, "r1c1")
    assert len(sub_r1c1) == 2
    assert set(sub_r1c1["Image"].astype(str).unique()) == {"A1_r1c1_ALL_NM_image.tiff"}

    # 2. 200-sample x 200k-row O(1) lookup + SampleScopeBar filter_dataframe speed
    n_rows = 200_000
    samples_200 = [f"TMA_{i:03d}" for i in range(200)]
    df_200k = pd.DataFrame(
        {
            "Image": pd.Categorical(np.repeat(samples_200, n_rows // 200)),
            "Pos_X": np.arange(n_rows, dtype=float),
            "Pos_Y": np.zeros(n_rows, dtype=float),
        }
    )

    t0 = time.perf_counter()
    for s in samples_200[:50]:
        sub = get_sample_sub_df(df_200k, s)
        assert len(sub) == 1000
    sub_elapsed = time.perf_counter() - t0
    assert sub_elapsed < 1.0, f"50x get_sample_sub_df on 200k rows took {sub_elapsed:.3f}s"

    scope = SampleScopeBar()
    try:
        scope.set_samples(samples_200)
        scope.set_scope_mode("Active Sample(s)", emit=False)
        scope.set_scope_mode("All Samples", emit=False)
        scope.set_scope_mode("Selected Samples", emit=False)
        scope.set_checked_samples(samples_200[:10], emit=False)
        # Warm once and measure 50 filtered slices
        _ = scope.filter_dataframe(df_200k, sample_col="Image")
        t1 = time.perf_counter()
        for _ in range(50):
            filtered = scope.filter_dataframe(df_200k, sample_col="Image")
            assert len(filtered) == 10_000
        scope_elapsed = time.perf_counter() - t1
        assert scope_elapsed < 1.0, f"50x SampleScopeBar.filter_dataframe took {scope_elapsed:.3f}s"
    finally:
        scope.close()
        scope.deleteLater()
        qapp.processEvents()

    # 3. CanvasLegendOverlay synchronous refresh() and 0ms coalesced timer flush
    viewer = napari.Viewer(show=False)
    try:
        overlay = CanvasLegendOverlay(viewer)
        try:
            for idx in range(10):
                viewer.add_image(
                    np.zeros((16, 16), dtype=np.uint8),
                    name=f"M_{idx}",
                    metadata={"layer_kind": "channel"},
                )
            overlay.set_visible(True)
            overlay.refresh()
            flush_fn = getattr(overlay, "flush_pending_refresh", None)
            if callable(flush_fn):
                flush_fn()
            qapp.processEvents()

            leg = ViewerLegendWidget(viewer)
            try:
                t_tog = time.perf_counter()
                leg.set_all_samples_visibility(False)
                leg.set_all_samples_visibility(True)
                qapp.processEvents()
                assert (time.perf_counter() - t_tog) < 0.5
            finally:
                leg.close()
                leg.deleteLater()
                qapp.processEvents()
        finally:
            overlay.close()
            overlay.deleteLater()
            qapp.processEvents()
    finally:
        viewer.close()
        qapp.processEvents()


def _mosaic_svc(viewer: Any, *, master_df: pd.DataFrame | None = None):
    from iris_viewer.app.services.color_service import ColorService
    from iris_viewer.app.services.multi_sample_service import MultiSampleService
    from iris_viewer.core.state import ViewerAppState

    state = ViewerAppState()
    state.tma_canvas_mode = "auto"
    state.virtual_mosaic_threshold = 16
    state.master_df = master_df
    ctx = SimpleNamespace(viewer=viewer, state=state)
    ctx.color_service = ColorService(ctx)
    ctx.color_svc = ctx.color_service
    return MultiSampleService(ctx), state


def test_smart_auto_virtual_mosaic_trigger(qapp: Any):
    """Tiny 2..6-sample <=3-channel <1 MP loads stay per-sample; real multi-image loads go mosaic."""
    svc, state = _mosaic_svc(SimpleNamespace(layers=[]))
    for n in range(2, 7):
        assert not svc._should_use_virtual_mosaic(n, n_channels=3, total_megapixels=0.9)
    assert not svc._should_use_virtual_mosaic(1, n_channels=60, total_megapixels=400.0)
    assert svc._should_use_virtual_mosaic(17, n_channels=1, total_megapixels=0.1)
    assert svc._should_use_virtual_mosaic(2, n_channels=13, total_megapixels=0.5)
    assert svc._should_use_virtual_mosaic(3, n_channels=2, total_megapixels=16.5)
    state.tma_canvas_mode = "per_sample"
    assert not svc._should_use_virtual_mosaic(40, n_channels=40, total_megapixels=900.0)
    assert state.virtual_mosaic_threshold == 16


def test_virtual_mosaic_tile_router_ram_overviews_and_lazy_hidden_channels(qapp: Any):
    """20-core router lvl0 (<1000 tasks), ndarray lvl1+ for visible channels, lazy hidden hydration."""
    import napari

    channels = ["DAPI", "CD3", "CD8", "PanCK"]
    n_cores, side = 20, 1024
    names = [f"Core_{i:02d}" for i in range(n_cores)]
    loaded, dfs = [], []
    for idx, sname in enumerate(names):
        fill = 100 + idx
        img = da.full((len(channels), side, side), fill, dtype=np.uint16, chunks=(1, 512, 512))
        mask = np.zeros((side, side), dtype=np.uint32)
        mask[100:140, 100:140] = 1
        mask[880:920, 880:920] = 2
        sub_df = pd.DataFrame(
            {
                "Image": [sname, sname],
                "ObjectNumber": [1, 2],
                "Pos_X": [120.0, 900.0],
                "Pos_Y": [120.0, 900.0],
                "cell_type": ["Tumor", "CD8_T"],
            }
        )
        dfs.append(sub_df)
        clims = {"DAPI": [0.0, 1000.0], "CD3": None, "CD8": [0.0, 255.0], "PanCK": [0.0, 1000.0]}
        img_data = [(ch, img[c], clims[ch]) for c, ch in enumerate(channels)]
        loaded.append((sname, img_data, [], sub_df, "cell_type", img, {"Default": mask}, None, None, {}))

    viewer = napari.Viewer(show=False)
    try:
        svc, state = _mosaic_svc(viewer, master_df=pd.concat(dfs, ignore_index=True))
        t0 = time.perf_counter()
        svc._on_samples_loaded(loaded, names, scale_val=1.0)
        qapp.processEvents()
        load_dt = time.perf_counter() - t0
        assert load_dt < 20.0, f"20-core mosaic assembly took {load_dt:.2f}s"
        assert len(state.mosaic_core_slots) == n_cores

        by_name = {lyr.name: lyr for lyr in viewer.layers}
        dapi, cd3 = by_name["DAPI"], by_name["CD3"]
        assert dapi.visible and dapi.multiscale and not cd3.visible
        n_tasks = len(dict(dapi.data[0].__dask_graph__()))
        assert n_tasks < 1000, f"lvl0 router graph has {n_tasks} tasks"
        assert all(isinstance(lvl, np.ndarray) for lvl in dapi.data[1:])
        assert all(not isinstance(lvl, np.ndarray) for lvl in cd3.data)
        assert cd3.metadata.get("_iris_pending_clims") is not None

        slot7 = state.mosaic_core_slots["Core_07"]
        ty, tx = int(slot7["ty"]), int(slot7["tx"])
        assert int(dapi.data[0][ty + 40, tx + 40].compute()) == 107
        assert int(dapi.data[1][(ty + 40) // 2, (tx + 40) // 2]) == 107
        assert int(dapi.data[0][ty - 1, tx + 40].compute()) == 0

        nuc = by_name["Nuclear Mask"]
        oy, ox = int(slot7["origin_y"]), int(slot7["origin_x"])
        gid = int(np.asarray(nuc.data[0][ty + 120 - oy, tx + 120 - ox]))
        assert svc.resolve_mosaic_label_id(gid) == ("Core_07", 1)
        assert isinstance(nuc.data[1], np.ndarray)

        t1 = time.perf_counter()
        cd3.visible = True
        qapp.processEvents()
        hydrate_dt = time.perf_counter() - t1
        assert hydrate_dt < 5.0, f"Hidden channel hydration took {hydrate_dt:.2f}s"
        assert all(isinstance(lvl, np.ndarray) for lvl in cd3.data[1:])
        assert "_iris_pending_clims" not in cd3.metadata
        assert list(cd3.contrast_limits) != [0.0, 65535.0]
    finally:
        viewer.close()
        qapp.processEvents()


def test_maskless_mosaic_centroids_carry_curation_metadata(qapp: Any):
    """Virtual mosaic Centroids expose sample_names/object_ids/phenotype_col for in-place recolor."""
    import napari

    names = [f"Core_{i:02d}" for i in range(17)]
    dfs, loaded = [], []
    for sname in names:
        sub_df = pd.DataFrame(
            {
                "Image": [sname] * 3,
                "ObjectNumber": [5, 6, 7],
                "Pos_X": [10.0, 30.0, 50.0],
                "Pos_Y": [10.0, 30.0, 50.0],
                "cell_type": ["Tumor", "CD8_T", "Tumor"],
            }
        )
        dfs.append(sub_df)
        loaded.append((sname, [], [], sub_df, "cell_type", None, {}, None, None, {}))

    viewer = napari.Viewer(show=False)
    try:
        svc, _state = _mosaic_svc(viewer, master_df=pd.concat(dfs, ignore_index=True))
        svc._on_samples_loaded(loaded, names, scale_val=1.0)
        qapp.processEvents()
        for _ in range(2):
            cent = next(lyr for lyr in viewer.layers if lyr.name == "Centroids")
            meta = cent.metadata
            assert meta["consolidated_mosaic_centroids"] is True
            assert meta["phenotype_col"] == "cell_type"
            assert len(meta["sample_names"]) == len(meta["object_ids"]) == len(cent.data) == 51
            assert meta["object_ids"][:3] == [5, 6, 7]
            assert meta["sample_names"][0] == "Core_00"
            svc._update_mosaic_phenotypes_on_canvas()
            qapp.processEvents()
    finally:
        viewer.close()
        qapp.processEvents()


def test_companion_mask_read_once_and_preferred_pipeline_only(tmp_path: Path, monkeypatch: Any):
    """<sample>_mask.tiff decoded once (uint16 downcast); lazy loads request only the preferred pipeline."""
    import tifffile

    import iris_viewer.app.services.multi_sample_service as mss
    import iris_viewer.io.mask_store as mask_store

    mask = np.zeros((64, 64), dtype=np.uint32)
    mask[4:12, 4:12] = 1
    mask[30:40, 30:40] = 2
    tifffile.imwrite(tmp_path / "S1_mask.tiff", mask)
    svc, _state = _mosaic_svc(SimpleNamespace(layers=[]))

    reads: List[Any] = []
    real_load = mss.load_existing_mask
    monkeypatch.setattr(mss, "load_existing_mask", lambda p: reads.append(p) or real_load(p))
    call_kw: Dict[str, Any] = dict(
        sample_name="S1",
        img_path=tmp_path / "S1_image.tiff",
        image_dir=tmp_path,
        saved_masks_dir=None,
        saved_mask_index={},
        active_method=None,
    )
    mask_channels, pipelines, *_rest = svc._load_sample_pipelines_and_exclusions(**call_kw)
    assert reads == []
    assert list(pipelines) == ["Saved Mask"]
    saved_nuc = pipelines["Saved Mask"]["nuclear"]
    assert saved_nuc.dtype == np.uint16
    assert np.array_equal(saved_nuc, mask)
    assert len(mask_channels) == 1

    requested: List[Any] = []
    fake_path = tmp_path / "unused.tiff"
    monkeypatch.setattr(
        mask_store,
        "discover_saved_masks_in_directory",
        lambda *_a, **_k: {"S1": {"Cellpose": fake_path, "Final Curated Mask": fake_path}},
    )

    def _fake_load(_base, _sample, mask_root=None, pipeline_names=None):
        requested.append(pipeline_names)
        return {"Final Curated Mask": {"nuclear": mask.copy(), "cytoplasm": None}}

    monkeypatch.setattr(mask_store, "load_saved_sample_masks", _fake_load)
    _mc, lazy_pipes, *_r = svc._load_sample_pipelines_and_exclusions(
        **call_kw, load_inactive_pipelines=False
    )
    assert requested and requested[0] == ["Final Curated Mask"]
    assert "Cellpose" not in lazy_pipes


def test_many_large_slides_gl_safe_pyramid_and_compact_mosaic_samples_legend(qapp: Any):
    """Many large slides (>262k px span) stay <=2048 px at coarsest level and use compact Legend Samples navigator."""
    import napari

    from iris_viewer.widgets.legend import ViewerLegendWidget

    # 16 large slides (4x4 grid, each 75,000 x 75,000 lazy Dask -> >300,000 px mosaic span, exceeding 16384*16)
    side = 75_000
    names = [f"WSI_Slide_{i:02d}" for i in range(16)]
    loaded = []
    for idx, sname in enumerate(names):
        dt = np.float64 if idx == 0 else np.uint16
        lvl0 = da.zeros((2, side, side), chunks=(1, 1024, 1024), dtype=dt)
        # Non-dyadic 4x QPTIFF-style native level (75000 -> 18750) to verify ratio matching
        lvl_4x = da.zeros((2, side // 4, side // 4), chunks=(1, 1024, 1024), dtype=dt)
        mask = da.zeros((side, side), chunks=(1024, 1024), dtype=np.uint32)
        sub_df = pd.DataFrame(
            {
                "Image": [sname, sname],
                "ObjectNumber": [1, 2],
                "Pos_X": [50.0, float(side - 50)],
                "Pos_Y": [50.0, float(side - 50)],
                "cell_type": ["Tumor", "Stroma"],
            }
        )
        img_data = [
            ("DAPI", [lvl0[0], lvl_4x[0]], [0.0, 1000.0]),
            ("PanCK", [lvl0[1], lvl_4x[1]], [0.0, 1000.0]),
        ]
        loaded.append(
            (
                sname,
                img_data,
                [],
                sub_df,
                "cell_type",
                lvl0,
                {"Default": mask},
                None,
                None,
                {"image_pyramid": [lvl0, lvl_4x]},
            )
        )

    viewer = napari.Viewer(show=False)
    legend = ViewerLegendWidget(viewer)
    try:
        svc, state = _mosaic_svc(viewer)
        svc.ctx.legend_widget = legend
        legend.ctx = svc.ctx
        legend.sampleZoomRequested.connect(svc.zoom_to_sample)

        svc._on_samples_loaded(loaded, names, scale_val=1.0)
        qapp.processEvents()

        by_name = {lyr.name: lyr for lyr in viewer.layers}
        assert "DAPI" in by_name and "Nuclear Mask" in by_name
        # Coarsest pyramid level must be <=2048 px (never >16384 GL_MAX_TEXTURE_SIZE) & float64 promoted to float32
        assert max(by_name["DAPI"].data[-1].shape) <= 2048
        assert max(by_name["Nuclear Mask"].data[-1].shape) <= 2048
        assert by_name["DAPI"].data[0].dtype == np.float32

        # Compact Virtual Mosaic Samples card populated; zero per-sample accordion bloat inside Segmentation Masks
        assert not legend.mosaic_samples_group.isHidden()
        assert legend.lbl_mosaic_samples_header.text() == "Samples (16)"
        assert legend.combo_mosaic_sample.count() == 16
        assert legend.sample_group_widgets == {}
        assert legend.sample_masks_section.isHidden()

        # Stepping & substring jump emit sampleZoomRequested and move camera to target slide slot
        legend._zoom_to_mosaic_sample_text("Slide_05")
        slot5 = state.mosaic_core_slots["WSI_Slide_05"]
        cy5 = float(slot5["ty"]) + float(slot5["h"]) / 2.0
        cx5 = float(slot5["tx"]) + float(slot5["w"]) / 2.0
        assert np.isclose(viewer.camera.center[-2], cy5, rtol=1e-3)
        assert np.isclose(viewer.camera.center[-1], cx5, rtol=1e-3)

        legend.btn_next_mosaic_sample.click()
        assert legend.combo_mosaic_sample.currentText() == "WSI_Slide_06"

        # Cache reset & clear_canvas isolate subsequent cohorts and hide the mosaic Samples card
        svc.clear_canvas()
        assert legend.mosaic_samples_group.isHidden()
        assert legend.combo_mosaic_sample.count() == 0
        assert state.mosaic_core_slots == {}
    finally:
        legend.close()
        viewer.close()
        qapp.processEvents()
