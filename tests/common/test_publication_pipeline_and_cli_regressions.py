"""Publication pipeline, CLI, headless import, and Qt6 regression tests across Viewer, Phenotyper, Analyzer, and Common."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import tifffile
from sklearn.metrics import adjusted_rand_score

from iris_common.anndata_io import dataframe_to_anndata
from iris_common.engine.statistics import adjust_p_values, run_group_comparison
from iris_common.schema import COL_CELL_TYPE, COL_SAMPLE, COL_X, COL_Y
from iris_viewer.core.state import ViewerAppState


def test_masks_sparse_uint32_nan_csr_membrane_nc_and_quorum_consensus() -> None:
    """Verify unpaired mask reconciliation, sparse uint32, NaN CSR medians, 1.5 um membrane, regularized N/C, and 2-vs-1 quorum."""
    from iris_viewer.engine.curation import auto_adjudicate_consensus_mask
    from iris_viewer.engine.disagreement import compute_model_disagreement
    from iris_viewer.engine.feature_extraction import extract_cell_features

    # 1. Unpaired (nuclear_mask, cytoplasm_mask) spatial contingency reconciliation
    nuc = np.zeros((48, 48), dtype=np.int32)
    cyto = np.zeros((48, 48), dtype=np.int32)
    nuc[4:10, 4:10] = 10
    cyto[2:12, 2:12] = 1
    nuc[24:30, 6:12] = 2
    cyto[24:36, 24:36] = 3

    raw = np.zeros((2, 48, 48), dtype=np.float32)
    raw[0, 4:10, 4:10] = 80.0
    raw[1, 2:12, 2:12] = 40.0
    raw[1, 4:10, 4:10] = 10.0
    raw[0, 24:30, 6:12] = 60.0
    raw[1, 24:36, 24:36] = 50.0

    df_unp = extract_cell_features(
        nuc,
        raw,
        ["DAPI", "PanCK"],
        scale_factor=1.0,
        cytoplasm_mask=cyto,
        compartments=["nuclear", "cytoplasm", "whole_cell", "membrane", "nc_ratio"],
    )
    assert set(df_unp["ObjectNumber"].tolist()) == {1, 2, 3}
    r1 = df_unp.loc[df_unp["ObjectNumber"] == 1].iloc[0]
    assert r1["nuclear_area"] == pytest.approx(36.0)
    assert r1["cyto_area"] == pytest.approx(64.0)
    assert r1["area"] == pytest.approx(100.0)
    assert r1["DAPI_nuc_mean"] == pytest.approx(80.0)
    assert r1["PanCK_cyto_mean"] == pytest.approx(40.0)

    r2 = df_unp.loc[df_unp["ObjectNumber"] == 2].iloc[0]
    assert r2["nuclear_area"] == pytest.approx(36.0)
    assert r2["cyto_area"] == pytest.approx(0.0)
    assert np.isnan(r2["PanCK_mem_mean"])
    assert np.isnan(r2["DAPI_nc_ratio"])

    # 2. Sparse uint32 extraction with max_id = 100_000
    u32_mask = np.zeros((64, 64), dtype=np.uint32)
    u32_mask[2:6, 2:6] = np.uint32(1)
    u32_mask[20:25, 20:25] = np.uint32(50_000)
    u32_mask[40:46, 40:46] = np.uint32(100_000)
    u32_raw = np.ones((1, 64, 64), dtype=np.float32) * 12.5
    df_u32 = extract_cell_features(
        u32_mask,
        u32_raw,
        ["DAPI"],
        scale_factor=1.0,
        selected_morphology=["area"],
    )
    assert df_u32["ObjectNumber"].tolist() == [1, 50_000, 100_000]
    assert df_u32["area"].tolist() == [16.0, 25.0, 36.0]

    # 3. NaN-contaminated CSR medians & all-NaN cell safety
    nan_mask = np.zeros((24, 24), dtype=np.int32)
    nan_mask[2:6, 2:6] = 1
    nan_mask[12:16, 12:16] = 2
    nan_raw = np.full((1, 24, 24), np.nan, dtype=np.float32)
    c1_vals = np.array([10.0] * 7 + [30.0] * 7 + [np.nan, np.nan], dtype=np.float32)
    nan_raw[0, 2:6, 2:6] = c1_vals.reshape(4, 4)
    df_nan = extract_cell_features(
        nan_mask,
        nan_raw,
        ["CD3"],
        scale_factor=1.0,
        selected_morphology=["area"],
    )
    row_c1 = df_nan.loc[df_nan["ObjectNumber"] == 1].iloc[0]
    row_c2 = df_nan.loc[df_nan["ObjectNumber"] == 2].iloc[0]
    assert row_c1["CD3_median"] == pytest.approx(20.0)
    assert row_c1["CD3_mean"] == pytest.approx(20.0)
    assert row_c1["CD3_sum"] == pytest.approx(280.0)
    assert np.isnan(row_c2["CD3_median"])
    assert np.isnan(row_c2["CD3_mean"])
    assert np.isnan(row_c2["CD3_sum"])

    # 4. Physical 1.5 um non-nuclear membrane ring + regularized nuclear ratio/fraction
    nuc_m = np.zeros((40, 40), dtype=np.int32)
    cyto_m = np.zeros((40, 40), dtype=np.int32)
    nuc_m[16:24, 16:24] = 1
    cyto_m[10:30, 10:30] = 1
    cyto_m[nuc_m > 0] = 0
    nuc_m[2:6, 2:6] = 2
    cyto_m[1:7, 1:7] = 2
    cyto_m[2:6, 2:6] = 0

    mem_raw = np.zeros((1, 40, 40), dtype=np.float32)
    # Nuclear intensity = 100, cytoplasm intensity = 0 except outer 1px shell = 50
    mem_raw[0, 16:24, 16:24] = 100.0
    mem_raw[0, 10:30, 10:30] = np.where(cyto_m[10:30, 10:30] > 0, 0.0, 100.0)
    mem_raw[0, 10, 10:30] = 50.0
    mem_raw[0, 29, 10:30] = 50.0
    mem_raw[0, 10:30, 10] = 50.0
    mem_raw[0, 10:30, 29] = 50.0
    # Cell 2: positive nucleus (100.0), zero cytoplasm (0.0) -> finite regularized N/C ratio & fraction=1.0
    mem_raw[0, 2:6, 2:6] = 100.0

    df_cal_05 = extract_cell_features(
        nuc_m,
        mem_raw,
        ["CD8"],
        scale_factor=0.5,
        calibrated=True,
        cytoplasm_mask=cyto_m,
        compartments=["nuclear", "cytoplasm", "membrane", "nc_ratio"],
        ring_width_um=1.5,
    )
    df_cal_10 = extract_cell_features(
        nuc_m,
        mem_raw,
        ["CD8"],
        scale_factor=1.0,
        calibrated=True,
        cytoplasm_mask=cyto_m,
        compartments=["nuclear", "cytoplasm", "membrane", "nc_ratio"],
        ring_width_um=1.5,
    )
    m_05 = df_cal_05.loc[df_cal_05["ObjectNumber"] == 1, "CD8_mem_mean"].iloc[0]
    m_10 = df_cal_10.loc[df_cal_10["ObjectNumber"] == 1, "CD8_mem_mean"].iloc[0]
    # 0.5 um/px -> 3 px ring dilutes the 50-intensity outer 1 px shell more than 1.0 um/px -> 2 px ring
    assert 0.0 < m_05 < m_10 < 50.0

    c2_nc = df_cal_05.loc[df_cal_05["ObjectNumber"] == 2].iloc[0]
    assert np.isfinite(c2_nc["CD8_nc_ratio"])
    assert c2_nc["CD8_nc_ratio"] == pytest.approx(1000.0)
    assert c2_nc["CD8_nuclear_fraction"] == pytest.approx(1.0)

    # 5. 3-model 2-vs-1 coalition quorum consensus in auto_adjudicate_consensus_mask
    m_ref = np.zeros((40, 40), dtype=np.int32)
    m_b = np.zeros((40, 40), dtype=np.int32)
    m_c = np.zeros((40, 40), dtype=np.int32)
    # Agreed anchor cell (ID 1)
    m_ref[4:12, 4:12] = 1
    m_b[4:12, 4:12] = 1
    m_c[4:12, 4:12] = 1
    # Disputed hotspot: ModelB & ModelC agree strongly while ModelA (reference) is shifted away
    m_ref[20:26, 20:26] = 2
    m_b[22:32, 22:32] = 2
    m_c[22:32, 22:32] = 2

    seg_results = {
        "ModelA": {"nuclear": m_ref, "cytoplasm": None},
        "ModelB": {"nuclear": m_b, "cytoplasm": None},
        "ModelC": {"nuclear": m_c, "cytoplasm": None},
    }
    report = compute_model_disagreement(
        seg_results,
        compare_mode="Nuclear Masks",
        reference_method="ModelA",
        iou_threshold=0.65,
    )
    assert len(report.items) >= 1
    curated = auto_adjudicate_consensus_mask(seg_results, report, min_peer_iou=0.50)
    assert any(str(v) in ("Consensus: ModelB", "Consensus: ModelC") for v in curated.region_decisions.values())
    assert np.array_equal(curated.nuclear[22:32, 22:32] > 0, np.ones((10, 10), dtype=bool))


def test_export_mask_tiff_png_overflow_guard_and_uint32(tmp_path: Path) -> None:
    """Verify export_mask_tiff rejects PNG when max_id > 65535 and preserves uint32 TIFF."""
    from iris_viewer.io.exporters import export_mask_tiff

    high_mask = np.zeros((24, 24), dtype=np.uint32)
    high_mask[4:10, 4:10] = np.uint32(1)
    high_mask[12:18, 12:18] = np.uint32(100_000)

    png_path = tmp_path / "overflow.png"
    with pytest.raises(ValueError, match="65535"):
        export_mask_tiff(png_path, high_mask)
    assert not png_path.exists()

    tif_path = tmp_path / "labels_32bit.tif"
    export_mask_tiff(tif_path, high_mask)
    loaded = tifffile.imread(str(tif_path))
    assert loaded.dtype == np.uint32
    assert int(loaded.max()) == 100_000

    u16_mask = np.zeros((16, 16), dtype=np.uint32)
    u16_mask[2:6, 2:6] = np.uint32(300)
    u16_png = tmp_path / "ok_u16.png"
    export_mask_tiff(u16_png, u16_mask)
    assert u16_png.is_file()


def test_wsi_tiling_seam_dedup_and_frozen_slide_norm_limits() -> None:
    """Verify WSI tile-and-stitch deduplicates seam cells and freezes slide-level [pmin, pmax] pre-exclusion."""
    from iris_viewer.engine.pipeline import (
        SegmentationSequence,
        SegmentationStep,
        execute_group_sync,
    )
    from iris_viewer.engine.segmentation.base import SegmentationBackend

    img = np.full((2, 200, 200), 20.0, dtype=np.float32)
    img[0, 105:121, 105:121] = 200.0
    # Extreme bright artifact corner covered by exclusion_mask
    img[0, 0:25, 0:25] = 50_000.0
    excl = np.zeros((200, 200), dtype=bool)
    excl[0:25, 0:25] = True

    seen_limits: List[Any] = []

    class _MockWSIBackend(SegmentationBackend):
        name = "MockWSI"
        supports_cytoplasm = False

        def is_available(self) -> bool:
            return True

        def get_default_params(self) -> Dict[str, Any]:
            return {}

        def segment(
            self,
            image: np.ndarray,
            nuclear_channel: int,
            membrane_channel: Any = None,
            diameter: Any = None,
            device: str = "cpu",
            expand_radius: int = 0,
            **kwargs: Any,
        ) -> Dict[str, Any]:
            seen_limits.append(kwargs.get("norm_limits"))
            th, tw = image.shape[-2:]
            out = np.zeros((th, tw), dtype=np.uint32)
            # Mark foreground spot wherever local coords fall inside global [105:121, 105:121]
            fg = image[nuclear_channel] > 100.0
            if np.any(fg):
                out[fg] = np.uint32(1)
            return {"nuclear": out, "cytoplasm": None}

    seq = SegmentationSequence(
        steps=[SegmentationStep("MockWSI", {"nuclear_channel": 0}, rule="Nuclear (Base)")]
    )
    res = execute_group_sync(
        "wsi_audit",
        seq,
        img,
        {"MockWSI": _MockWSIBackend()},
        device="cpu",
        exclusion_mask=excl,
        wsi_tile_threshold_px=10_000,
        wsi_tile_size=128,
        wsi_tile_overlap=32,
    )
    assert len(seen_limits) == 4
    first_lim = seen_limits[0]
    assert first_lim is not None
    assert all(lim == first_lim for lim in seen_limits)
    # Frozen p99.8 must reflect valid slide tissue (~200), NOT the 50,000 excluded artifact
    assert first_lim[0][1] < 500.0

    stitched = res["nuclear"]
    assert stitched is not None
    assert stitched.dtype == np.uint32
    unique_ids = [int(x) for x in np.unique(stitched) if int(x) > 0]
    assert len(unique_ids) == 1


def test_hitl_linear_gain_splits_calibration_smote_clustering_and_gating() -> None:
    """Verify HITL linear gain, donor-grouped splits, T<1 calibration, SMOTE weights, IVF kNN, Jaccard, Leiden, and gating."""
    from iris_phenotyper.clustering import (
        _ivf_knn,
        build_jaccard_connectivities,
        build_knn_indices_and_distances,
        run_leiden,
    )
    from iris_phenotyper.gating import compute_auto_threshold
    from iris_phenotyper.hitl_ensemble.stage1_seeds import (
        apply_eb_core_aligner,
        fit_eb_core_aligner,
    )
    from iris_phenotyper.hitl_ensemble.stage2_models import (
        TemperatureCalibrator,
        apply_resampling,
        split_subtrain_es_calibration,
    )

    # 1. HITL linear-photon 2x gain recovery
    rng = np.random.default_rng(42)
    markers = ["CK", "CD3", "CD8", "CD20", "PD-L1"]
    prior = pd.DataFrame(
        [
            [1, 0, 0, 0, 0],
            [0, 1, 1, 0, 0],
            [0, 0, 0, 1, 0],
        ],
        index=["Tumor", "CD8_T", "B_Cell"],
        columns=markers,
    )
    rows: List[Dict[str, Any]] = []
    for core_name, gain_mult in (("Core_Ref", 1.0), ("Core_2x", 2.0)):
        for idx in range(90):
            ct_idx = idx % 3
            vals = np.full(len(markers), 1.5, dtype=float)
            if ct_idx == 0:
                vals[0] = 60.0
            elif ct_idx == 1:
                vals[1] = 55.0
                vals[2] = 50.0
            else:
                vals[3] = 58.0
            vals = np.clip(vals * gain_mult + rng.normal(0.0, 0.5, size=len(markers)), 0.1, None)
            rec = {m: float(v) for m, v in zip(markers, vals)}
            rec["file"] = core_name
            rec["voron_x"] = float((idx % 10) * 15.0)
            rec["voron_y"] = float((idx // 10) * 15.0)
            rows.append(rec)
    df_eb_in = pd.DataFrame(rows)
    aligner = fit_eb_core_aligner(df_eb_in[df_eb_in["file"] == "Core_Ref"], prior, already_arcsinh=False)
    df_eb_out, diag = apply_eb_core_aligner(df_eb_in, aligner, already_arcsinh=False)
    gain_2x = float(diag.loc[diag["file"] == "Core_2x", "gain"].iloc[0])
    assert 0.40 <= gain_2x <= 0.65
    ref_ck = float(np.quantile(df_eb_out.loc[df_eb_out["file"] == "Core_Ref", "CK"], 0.95))
    scaled_ck = float(np.quantile(df_eb_out.loc[df_eb_out["file"] == "Core_2x", "CK"], 0.95))
    assert scaled_ck == pytest.approx(ref_ck, rel=0.25)

    # 2. Donor/core-grouped leakage-free split
    n_per_donor = 18
    donors = np.repeat([f"D{i}" for i in range(6)], n_per_donor)
    y_split = np.tile(np.array([0, 1, 2]), len(donors) // 3)
    X_split = pd.DataFrame({"f1": rng.normal(size=len(donors)), "f2": rng.normal(size=len(donors))})
    sub_idx, es_idx, cal_idx = split_subtrain_es_calibration(
        X_split, y_split, groups_train=donors, random_state=7
    )
    assert len(sub_idx) > 0 and len(es_idx) > 0 and len(cal_idx) > 0
    assert set(donors[sub_idx]).isdisjoint(set(donors[es_idx]))
    assert set(donors[sub_idx]).isdisjoint(set(donors[cal_idx]))
    assert set(donors[es_idx]).isdisjoint(set(donors[cal_idx]))

    # 3. Unclamped TemperatureCalibrator allowing T < 1.0 on under-confident logits
    y_cal = np.tile(np.array([0, 1, 2]), 40)
    raw_probs = np.full((len(y_cal), 3), 0.20, dtype=float)
    raw_probs[np.arange(len(y_cal)), y_cal] = 0.60
    cal = TemperatureCalibrator(base_model=None).fit_from_log_probs(np.log(raw_probs), y_cal)
    assert 0.05 <= cal.temperature_ < 1.0

    # 4. 3.0x human weight preservation under SMOTE
    X_imbal = pd.DataFrame(
        {
            "m1": np.concatenate([rng.normal(0.0, 0.4, 30), rng.normal(3.0, 0.4, 6)]),
            "m2": np.concatenate([rng.normal(0.0, 0.4, 30), rng.normal(3.0, 0.4, 6)]),
        }
    )
    y_imbal = np.array([0] * 30 + [1] * 6, dtype=int)
    weights = np.ones(len(y_imbal), dtype=float)
    weights[-6:] = 3.0
    X_res, y_res, sw_res = apply_resampling(
        X_imbal,
        y_imbal,
        strategy="smote",
        sample_weight=weights,
        return_weights=True,
        random_state=11,
    )
    assert len(y_res) > len(y_imbal)
    assert np.allclose(sw_res[30:36], 3.0)
    assert np.allclose(sw_res[36:], 1.0)

    # 5. Query-sorted IVF kNN + directed PhenoGraph Jaccard + converged seeded Leiden
    centers = np.array([[0.0, 0.0, 0.0], [8.0, 8.0, 8.0], [-8.0, 8.0, -8.0]])
    X_blobs = np.vstack([c + rng.normal(0.0, 0.4, size=(40, 3)) for c in centers])
    y_true = np.repeat([0, 1, 2], 40)
    exact_idx, exact_dist = build_knn_indices_and_distances(X_blobs, n_neighbors=8, exact_max_cells=500)
    ivf_idx, ivf_dist = _ivf_knn(X_blobs, k=8, n_centroids=3, n_probe=3, random_state=42)
    assert np.array_equal(ivf_idx, exact_idx)
    assert np.allclose(ivf_dist, exact_dist, atol=1e-5)

    jacc = build_jaccard_connectivities(exact_idx)
    assert sp.issparse(jacc)
    assert np.allclose(jacc.diagonal(), 0.0)
    assert np.allclose((jacc - jacc.T).toarray(), 0.0, atol=1e-6)
    assert float(jacc.max()) <= 1.0 + 1e-6

    lbl_a = run_leiden(X_blobs, n_neighbors=10, resolution=0.6, random_state=42)
    lbl_b = run_leiden(X_blobs, n_neighbors=10, resolution=0.6, random_state=42)
    assert np.array_equal(lbl_a, lbl_b)
    assert adjusted_rand_score(y_true, lbl_a) > 0.90

    # 6. Headless iris_phenotyper.gating zero-inflated MAD tail + Otsu midpoint
    zero_inflated = np.concatenate([np.zeros(180), np.linspace(4.0, 20.0, 20)])
    mad_thr = compute_auto_threshold(zero_inflated, method="mad")
    assert 0.0 < mad_thr < 20.0
    bimodal = np.concatenate([np.zeros(50), np.full(50, 10.0)])
    otsu_thr = compute_auto_threshold(bimodal, method="otsu", bins=10)
    assert otsu_thr == pytest.approx(5.0, abs=1e-6)


def test_tma_donor_stats_clr_cozi_and_spatial_lda() -> None:
    """Verify donor_col two-stage inference, NaN q_value, 100x CLR, Pielou S=1 NaN, COZI meta-Z, and Spatial-LDA."""
    from iris_analyzer.interactions import run_cozi_interactions
    from iris_analyzer.neighborhoods import run_spatial_lda
    from iris_analyzer.proportion import _compute_multiplicative_clr, compute_sample_diversity

    # 1. donor_col two-stage TMA inference (N = N_donors vs pseudoreplicated cores)
    rows_tma: List[Dict[str, Any]] = []
    for grp, donor_means in (("Ctrl", (2.0, 5.0)), ("Treat", (3.5, 6.5))):
        for d_idx, d_mean in enumerate(donor_means):
            donor_id = f"{grp}_Donor{d_idx + 1}"
            for c_idx in range(6):
                core_id = f"{donor_id}_Core{c_idx + 1}"
                for cell_i in range(10):
                    rows_tma.append(
                        {
                            COL_SAMPLE: core_id,
                            "donor_id": donor_id,
                            "Group": grp,
                            "Metric": d_mean + 0.05 * (c_idx - 2.5) + 0.01 * (cell_i - 4.5),
                        }
                    )
    df_tma = pd.DataFrame(rows_tma)
    res_donor = run_group_comparison(
        df_tma,
        value_col="Metric",
        group_col="Group",
        sample_col=COL_SAMPLE,
        donor_col="donor_id",
        test="welch_t",
    )
    res_core = run_group_comparison(
        df_tma,
        value_col="Metric",
        group_col="Group",
        sample_col=COL_SAMPLE,
        donor_col=None,
        test="welch_t",
        _warn_donor=False,
    )
    assert res_donor[0].aggregation_level == "donor"
    assert res_donor[0].n1 == 2 and res_donor[0].n2 == 2
    assert res_core[0].aggregation_level == "sample"
    assert res_core[0].n1 == 12 and res_core[0].n2 == 12
    assert res_donor[0].p_value > res_core[0].p_value

    # 2. q_value NaN preservation
    q_vals = adjust_p_values(np.array([0.01, np.nan, 0.04]), method="fdr_bh")
    assert q_vals[0] == pytest.approx(0.02)
    assert np.isnan(q_vals[1])
    assert q_vals[2] == pytest.approx(0.04)

    # 3. 100x scale-invariant multiplicative CLR
    clr_1x, _ = _compute_multiplicative_clr(np.array([25.0, 25.0, 50.0, 0.0]), 100.0, 1e-4)
    clr_100x, _ = _compute_multiplicative_clr(np.array([2500.0, 2500.0, 5000.0, 0.0]), 10000.0, 1e-4)
    assert np.allclose(clr_1x, clr_100x, atol=1e-12)

    # 4. pielou_J == NaN at richness S == 1
    div = compute_sample_diversity(
        pd.DataFrame({COL_SAMPLE: ["S_mono"], COL_CELL_TYPE: ["Tumor"], "count": [42]})
    )
    assert int(div.loc[0, "richness"]) == 1
    assert np.isnan(div.loc[0, "pielou_J"])

    # 5. Continuous COZI incidence/conditional Z + sample-balanced Stouffer meta-Z
    rng = np.random.default_rng(17)
    cozi_rows: List[Dict[str, Any]] = []
    for sname, n_cells in (("Small", 60), ("Large", 300)):
        pts = rng.uniform(0.0, 200.0, size=(n_cells, 2))
        cts = ["Tumor" if i % 2 == 0 else "CD8_T" for i in range(n_cells)]
        for idx in range(n_cells):
            cozi_rows.append(
                {
                    COL_SAMPLE: sname,
                    COL_X: float(pts[idx, 0]),
                    COL_Y: float(pts[idx, 1]),
                    COL_CELL_TYPE: cts[idx],
                }
            )
    df_cozi = pd.DataFrame(cozi_rows)
    cozi_res = run_cozi_interactions(df_cozi, mode="knn", k=6, n_permutations=30, random_state=21)
    assert {"cozi_incidence_z", "cozi_conditional_z"}.issubset(cozi_res.pairwise_df.columns)
    rep_df = cozi_res.replicates_df
    for src, tgt in (("Tumor", "CD8_T"), ("Tumor", "Tumor")):
        sub = rep_df[(rep_df["source_type"] == src) & (rep_df["target_type"] == tgt)]
        vals = sub["z_score"].to_numpy(dtype=float)
        fin = vals[np.isfinite(vals)]
        expected_meta_z = float(np.sum(fin) / np.sqrt(len(fin)))
        assert float(cozi_res.z_matrix.loc[src, tgt]) == pytest.approx(expected_meta_z, abs=1e-10)

    # 6. Smooth Spatial-LDA ELBO convergence + -1 unassigned isolated cells
    lda_rows: List[Dict[str, Any]] = []
    for gx in range(6):
        for gy in range(6):
            ct = "Tumor" if gx < 3 else "Stroma"
            lda_rows.append(
                {
                    COL_SAMPLE: "Core1",
                    COL_X: float(gx * 10.0),
                    COL_Y: float(gy * 10.0),
                    COL_CELL_TYPE: ct,
                }
            )
    # Two isolated cells far beyond radius_um=25 and max_edge_um=25
    lda_rows.append({COL_SAMPLE: "Core1", COL_X: 1000.0, COL_Y: 1000.0, COL_CELL_TYPE: "Tumor"})
    lda_rows.append({COL_SAMPLE: "Core1", COL_X: 2000.0, COL_Y: 2000.0, COL_CELL_TYPE: "Stroma"})
    lda_res = run_spatial_lda(
        pd.DataFrame(lda_rows),
        n_topics=2,
        radius_um=25.0,
        max_edge_um=25.0,
        difference_penalty=0.25,
        random_state=42,
    )
    assert len(lda_res.elbo_history) >= 2
    assert all(np.isfinite(v) for v in lda_res.elbo_history)
    ids = lda_res.updated_df["Cellular_Neighborhood_ID"].to_numpy()
    assert ids[-1] == -1 and ids[-2] == -1
    assert lda_res.updated_df["Cellular_Neighborhood"].iloc[-1] == "Unassigned"


def test_ometiff_units_readonly_ws_portable_session_adapter_and_anndata(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify OME-TIFF units, read-only chmod 0555 workspace routing, portable sessions, ObjectNumber=0, MultiIndex, and NaN AnnData."""
    from iris_viewer.io.data_adapter import IrisDataAdapter
    from iris_viewer.io.loaders import _extract_ome_physical_size_um
    from iris_viewer.io.mask_store import resolve_writable_workspace_dir

    # 1. OME-TIFF unit="pixel" -> None and unit="inch" -> 25400.0 um/inch
    xml_pixel = (
        '<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">'
        '<Image ID="Image:0"><Pixels ID="Pixels:0" PhysicalSizeX="1.0" '
        'PhysicalSizeXUnit="pixel"/></Image></OME>'
    )
    xml_inch = (
        '<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">'
        '<Image ID="Image:0"><Pixels ID="Pixels:0" PhysicalSizeX="1.0" '
        'PhysicalSizeXUnit="inch"/></Image></OME>'
    )
    assert _extract_ome_physical_size_um(xml_pixel) is None
    assert _extract_ome_physical_size_um(xml_inch) == pytest.approx(25400.0)

    # 2. Cross-platform read-only folder workspace fallback via resolve_writable_workspace_dir
    iris_data = tmp_path / "iris_data_root"
    ro_dir = tmp_path / "readonly_cohort"
    ro_dir.mkdir(parents=True)
    monkeypatch.setenv("IRIS_DATA_DIR", str(iris_data))

    orig_open = os.open

    def _readonly_open(path: Any, flags: int, mode: int = 0o777, *args: Any, **kwargs: Any) -> int:
        if Path(path).parent.resolve() == ro_dir.resolve():
            raise PermissionError(f"Simulated read-only directory: {path}")
        return orig_open(path, flags, mode, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(os, "open", _readonly_open)
        ws_dir_sim = resolve_writable_workspace_dir(ro_dir, create=True)
        assert ws_dir_sim != ro_dir
        assert iris_data in ws_dir_sim.parents
        assert ws_dir_sim.is_dir()
        probe_sim = ws_dir_sim / "write_ok.tmp"
        probe_sim.write_text("ok", encoding="utf-8")
        probe_sim.unlink()

    if sys.platform != "win32" and getattr(os, "geteuid", lambda: 1)() != 0:
        os.chmod(ro_dir, 0o555)
        try:
            ws_dir = resolve_writable_workspace_dir(ro_dir, create=True)
            assert ws_dir != ro_dir
            assert iris_data in ws_dir.parents
            assert ws_dir.is_dir()
            probe = ws_dir / "write_ok.tmp"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
        finally:
            os.chmod(ro_dir, 0o755)

    # 3. Portable *_session.json token stripping and moved relative path resolution
    dir_a = tmp_path / "project_orig"
    imgs_a = dir_a / "images"
    imgs_a.mkdir(parents=True)
    session_file = dir_a / "study_session.json"

    state = ViewerAppState()
    state.image_dir = imgs_a
    state.pipeline_configs = [
        {
            "method": "CellSAM",
            "params": {
                "token": "hf_super_secret",
                "api_key": "key_secret",
                "diameter": 22,
            },
        }
    ]
    state.save_session(session_file)
    saved_text = session_file.read_text(encoding="utf-8")
    assert "hf_super_secret" not in saved_text
    assert "key_secret" not in saved_text
    saved_json = json.loads(saved_text)
    assert saved_json["pipeline_configs"][0]["params"] == {"diameter": 22}

    dir_b = tmp_path / "project_moved"
    shutil.move(str(dir_a), str(dir_b))
    restored, _raw = ViewerAppState.load_session(dir_b / "study_session.json")
    assert restored.image_dir is not None
    assert restored.image_dir.resolve() == (dir_b / "images").resolve()

    # 4. IrisDataAdapter ObjectNumber == 0 preservation and (Image, ObjectNumber) MultiIndex
    df_zero = pd.DataFrame(
        {
            COL_SAMPLE: ["Core1", "Core1", "Core1"],
            "ObjectNumber": [0, 1, 2],
            COL_X: [10.0, 20.0, 30.0],
            COL_Y: [10.0, 20.0, 30.0],
            "CD3": [1.0, 2.0, 3.0],
        }
    )
    adp_zero = IrisDataAdapter(df_zero)
    assert adp_zero.normalised["ObjectNumber"].tolist() == [0, 1, 2]

    df_multi = pd.DataFrame(
        {
            COL_SAMPLE: ["Core1", "Core1", "Core2", "Core2"],
            "ObjectNumber": [1, 2, 1, 2],
            COL_X: [10.0, 20.0, 15.0, 25.0],
            COL_Y: [10.0, 20.0, 15.0, 25.0],
            "CD3": [1.0, 2.0, 3.0, 4.0],
        }
    )
    adp_multi = IrisDataAdapter(df_multi)
    imat = adp_multi.intensity_matrix()
    assert isinstance(imat.index, pd.MultiIndex)
    assert list(imat.index.names) == ["Image", "ObjectNumber"]

    # 5. dataframe_to_anndata(..., sparse_x=True) keeps NaN dense and NaN-free sparse
    df_with_nan = pd.DataFrame(
        {
            COL_SAMPLE: ["S1", "S1"],
            "ObjectNumber": [1, 2],
            COL_X: [1.0, 2.0],
            COL_Y: [1.0, 2.0],
            "CD3": [5.0, np.nan],
            "CD8": [1.0, 2.0],
        }
    )
    adata_nan = dataframe_to_anndata(df_with_nan, markers=["CD3", "CD8"], sparse_x=True)
    assert not sp.issparse(adata_nan.X)
    assert np.isnan(adata_nan.X[1, 0])

    df_clean = df_with_nan.fillna(0.0)
    adata_sp = dataframe_to_anndata(df_clean, markers=["CD3", "CD8"], sparse_x=True)
    assert sp.issparse(adata_sp.X)


def test_cli_verify_ground_truth_and_inspect_json(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify iris verify-ground-truth --strict and iris inspect --json via in-process CLI entrypoint."""
    import iris_common.synthetic_phantoms as synth_mod
    from iris_viewer.main import main as iris_cli_main

    csv_path = tmp_path / "cohort.csv"
    pd.DataFrame(
        {
            COL_SAMPLE: ["S1", "S2"],
            "ObjectNumber": [1, 1],
            COL_X: [10.0, 20.0],
            COL_Y: [10.0, 20.0],
            "CD3": [4.0, 8.0],
            COL_CELL_TYPE: ["Tumor", "CD8_T"],
        }
    ).to_csv(csv_path, index=False, encoding="utf-8")

    capsys.readouterr()
    rc_ins = iris_cli_main(["inspect", str(csv_path), "--json"])
    assert rc_ins == 0
    payload_ins = json.loads(capsys.readouterr().out)
    assert payload_ins["format"] == "CSV table"
    assert payload_ins["cells"] == 2
    assert payload_ins["samples"] == ["S1", "S2"]
    assert "CD3" in payload_ins["markers"]
    assert payload_ins["top_cell_types"] == {"Tumor": 1, "CD8_T": 1}

    stub_report = {
        "all_passed": True,
        "passed_count": 50,
        "total_count": 50,
        "suites": [{"name": "phantom_suite", "passed": True, "elapsed_s": 0.01}],
        "checks": [],
        "elapsed_s": 0.01,
    }
    monkeypatch.setattr(
        synth_mod, "verify_all_synthetic_ground_truth", lambda verbose=False: stub_report
    )
    capsys.readouterr()
    rc_gt = iris_cli_main(["verify-ground-truth", "--strict"])
    gt_out = capsys.readouterr().out
    assert rc_gt == 0
    assert "IRIS Analytical Ground-Truth Verification" in gt_out
    assert "[PASS] 50/50 checks passed" in gt_out


def test_headless_qt_free_imports_and_ipykernel_omp_unclamped(repo_root: Path) -> None:
    """Verify Qt-free headless package imports and ipykernel OMP_NUM_THREADS non-clamping."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root / "src") + os.pathsep + env.get("PYTHONPATH", "")
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMBA_THREADING_LAYER",
        "NUMBA_NUM_THREADS",
        "IRIS_SINGLE_THREAD",
        "IRIS_ALLOW_MULTITHREAD",
    ):
        env.pop(key, None)

    probe_qt_free = "\n".join(
        [
            "import sys",
            "import iris_common",
            "import iris_common.plotting",
            "import iris_phenotyper",
            "import iris_phenotyper.gating",
            "import iris_analyzer",
            "for mod in ('PyQt6', 'PyQt5', 'qtpy', 'napari'):",
            "    assert mod not in sys.modules, f'Unexpected GUI module loaded: {mod}'",
            "print('QT_FREE_OK')",
        ]
    )
    proc_qt = subprocess.run(
        [sys.executable, "-c", probe_qt_free],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        check=True,
    )
    assert "QT_FREE_OK" in proc_qt.stdout

    probe_ipykernel = "\n".join(
        [
            "import os, sys, types",
            "sys.modules['ipykernel'] = types.ModuleType('ipykernel')",
            "import iris_common",
            "assert 'OMP_NUM_THREADS' not in os.environ, os.environ.get('OMP_NUM_THREADS')",
            "print('IPYKERNEL_OK')",
        ]
    )
    proc_ipy = subprocess.run(
        [sys.executable, "-c", probe_ipykernel],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        check=True,
    )
    assert "IPYKERNEL_OK" in proc_ipy.stdout


def test_qt6_signals_marker_expr_batch_export_legend_and_analyzer_sync(
    qapp: Any,
    tmp_path: Path,
) -> None:
    """Verify 11 PyQt6 clicked.emit(False) handlers, non-mutating MarkerExpression, selective batch export, CanvasLegendOverlay, and Analyzer cache invalidation."""
    from iris_analyzer.widgets.analyzer_panel import IrisAnalyzerPanelWidget
    from iris_analyzer.widgets.batch_export_dialog import SpatialBatchExportDialog
    from iris_common.widgets.publication_studio import PublicationStyleSidebar
    from iris_viewer.widgets.canvas_legend import CanvasLegendOverlay, _ColorbarGradientWidget
    from iris_viewer.widgets.image_control import ImageControlWidget
    from iris_viewer.widgets.marker_expression.widget import IrisMarkerExpressionWidget
    from iris_viewer.widgets.multi_sample import MultiSampleComparisonWidget
    from iris_viewer.widgets.phenotyping.ensemble_inspector_widgets import PriorMarkerMatrixWidget
    from iris_viewer.widgets.phenotyping.patch_gallery_widget import _ChannelSelectorMenu

    # 1. All 11 PyQt6 .clicked.emit(False) button invocations without TypeError
    sidebar = PublicationStyleSidebar(categories=["Tumor"])
    img_ctrl = ImageControlWidget()
    multi_w = MultiSampleComparisonWidget()
    prior_w = PriorMarkerMatrixWidget()
    chan_menu = _ChannelSelectorMenu()

    fired: List[str] = []
    sidebar.copyClipboardRequested.connect(lambda: fired.append("copy_clipboard"))
    sidebar.exportFigureRequested.connect(lambda: fired.append("export_figure"))
    sidebar.exportSourceDataRequested.connect(lambda: fired.append("export_source"))
    img_ctrl.saveSessionTriggered.connect(lambda: fired.append("save_session"))
    img_ctrl.loadSessionTriggered.connect(lambda: fired.append("load_session"))
    multi_w.clearCanvasTriggered.connect(lambda: fired.append("clear_canvas"))
    prior_w.seedFromGatingRequested.connect(lambda: fired.append("seed_gating"))
    prior_w.popoutRequested.connect(lambda: fired.append("popout_matrix"))
    chan_menu.topRequested.connect(lambda: fired.append("chan_top"))
    chan_menu.allRequested.connect(lambda: fired.append("chan_all"))
    chan_menu.noneRequested.connect(lambda: fired.append("chan_none"))

    buttons = [
        sidebar.btn_copy_clipboard,
        sidebar.btn_export_figure,
        sidebar.btn_export_source_data,
        img_ctrl.btn_save_session,
        img_ctrl.btn_load_session,
        multi_w.btn_clear,
        prior_w.btn_seed_gating,
        prior_w.btn_popout_matrix,
        chan_menu.btn_top,
        chan_menu.btn_all,
        chan_menu.btn_none,
    ]
    assert len(buttons) == 11
    for btn in buttons:
        btn.clicked.emit(False)
    qapp.processEvents()
    assert len(fired) == 11

    # 2. Non-mutating IrisMarkerExpressionWidget on numeric Cluster column
    df_expr = pd.DataFrame(
        {
            COL_SAMPLE: ["S1", "S1", "S1", "S1"],
            "Cluster": [0, 1, 0, 1],
            "CD3": [1.0, 5.0, 2.0, 6.0],
        }
    )
    expr_w = IrisMarkerExpressionWidget()
    expr_w.set_data(df_expr, markers=["CD3"], celltype_col="Cluster")
    assert pd.api.types.is_integer_dtype(df_expr["Cluster"])
    assert df_expr["Cluster"].tolist() == [0, 1, 0, 1]

    # 3. SpatialBatchExportDialog selective export (no .h5ad / .xlsx when unchecked)
    df_batch = pd.DataFrame(
        {
            COL_SAMPLE: ["S1"] * 12 + ["S2"] * 12,
            "ObjectNumber": list(range(1, 13)) + list(range(1, 13)),
            COL_X: [float(10 + (i % 4) * 15) for i in range(24)],
            COL_Y: [float(10 + (i // 4) * 15) for i in range(24)],
            COL_CELL_TYPE: ["Tumor", "CD8_T", "Stroma"] * 8,
        }
    )
    batch_out = tmp_path / "selective_batch"
    dlg_batch = SpatialBatchExportDialog(
        df_batch,
        default_output_dir=str(batch_out),
    )
    dlg_batch.combo_export_mode.setCurrentIndex(0)
    dlg_batch.chk_xlsx.setChecked(False)
    dlg_batch.chk_h5ad.setChecked(False)
    dlg_batch.chk_csv.setChecked(True)
    dlg_batch.chk_interactions.setChecked(False)
    dlg_batch.chk_neighborhoods.setChecked(False)
    batch_res = dlg_batch.run_export(sync=True)
    assert batch_res is not None
    assert list(batch_out.rglob("*.csv"))
    assert list(batch_out.rglob("*.h5ad")) == []
    assert list(batch_out.rglob("*.xlsx")) == []

    # 4. CanvasLegendOverlay zero #000000 swatches + continuous colorbar
    class _FakeEvents:
        def __init__(self) -> None:
            for name in (
                "inserted",
                "removed",
                "reordered",
                "visible",
                "colormap",
                "color",
                "name",
                "data",
                "face_color",
                "edge_color",
                "current_face_color",
                "current_edge_color",
            ):
                setattr(self, name, SimpleNamespace(connect=lambda *_a: None, disconnect=lambda *_a: None))

    class _FakeLayerList(list):
        def __init__(self, items: List[Any]) -> None:
            super().__init__(items)
            self.events = _FakeEvents()

    black_layer = SimpleNamespace(
        name="BlackChannel",
        visible=True,
        metadata={"layer_type": "channel", "legend_color": "#000000"},
        events=_FakeEvents(),
    )
    cbar_layer = SimpleNamespace(
        name="Local Density Overlay",
        visible=True,
        colormap=None,
        metadata={
            "_iris_colorbar_spec": {
                "title": "Local Density",
                "unit": "cells/mm2",
                "cmap": "viridis",
                "vmin": 0.0,
                "vmax": 250.0,
            }
        },
        events=_FakeEvents(),
    )
    fake_viewer = SimpleNamespace(window=None, layers=_FakeLayerList([black_layer, cbar_layer]))
    overlay = CanvasLegendOverlay(fake_viewer)
    overlay.set_visible(True)
    qapp.processEvents()

    from qtpy.QtWidgets import QLabel

    swatch_qss = [
        lbl.styleSheet()
        for lbl in overlay.findChildren(QLabel)
        if "background-color:" in lbl.styleSheet()
    ]
    assert swatch_qss
    assert not any("#000000" in qss.lower() for qss in swatch_qss)
    assert len(overlay.findChildren(_ColorbarGradientWidget)) == 1

    # 5. Phenotyper -> SpatialAnalyzerPanel stale-cache invalidation on fixed-shape label change
    panel = IrisAnalyzerPanelWidget()
    df_p1 = df_batch.copy()
    panel.set_data(df_p1, celltype_col=COL_CELL_TYPE)
    res_p1 = panel.density_widget.compute_density()
    prop_p1 = panel.proportion_widget.compute_proportions()
    assert res_p1 is not None
    assert prop_p1 is not None
    assert panel.density_widget.last_result is not None
    assert panel.proportion_widget.last_result is not None

    df_p2 = df_p1.copy()
    df_p2[COL_CELL_TYPE] = ["Stroma"] * len(df_p2)
    assert df_p2.shape == df_p1.shape
    panel.set_data(df_p2, celltype_col=COL_CELL_TYPE)
    assert panel.density_widget.last_result is None
    assert panel.proportion_widget.last_result is None

    for w in (sidebar, img_ctrl, multi_w, prior_w, chan_menu, expr_w, dlg_batch, overlay, panel):
        w.close()
        w.deleteLater()
    qapp.processEvents()
