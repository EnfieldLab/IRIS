"""Multiblock HITL ensemble and spatial analyzer reproducibility regressions."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from qtpy.QtWidgets import QLabel
from sklearn.preprocessing import LabelEncoder

from iris_analyzer import (
    SpatialBatchExportConfig,
    compute_cell_density,
    compute_cell_proportions,
    compute_nearest_neighbor_distances,
    load_boundary_json_rois,
    run_cozi_interactions,
    run_moving_window_cn,
    run_spatial_batch_export,
)
from iris_analyzer.widgets import CellDensityWidget, IrisAnalyzerPanelWidget
from iris_common.schema import (
    normalize_tma_core_id,
    resolve_data_scale_calibration,
    resolve_marker_column,
)
from iris_phenotyper.hitl_ensemble import (
    ADJUDICATION_LOG_COLUMNS,
    HITLEnsembleConfig,
    HITLEnsemblePhenotyper,
    apply_adjudication_log,
    build_effective_cv_groups,
    build_initial_cohort_adata,
    build_leakfree_outer_cv_splits,
    detect_available_markers,
    export_adjudication_log,
    initialize_review_table,
    load_adjudication_log,
    load_cohort_adata,
    load_multiblock_cohort_tables,
    predict_ensemble_with_triage,
    prepare_cohort_dataframe,
    replay_hitl_session,
    run_active_learning_round,
    run_stage1_seed_selection,
    run_stage3_ensemble,
    save_cohort_adata,
    train_stage2_models,
    update_adata_stage1,
    update_adata_stage3,
)
from iris_phenotyper.hitl_ensemble.stage2_models import (
    encode_labels,
    resolve_stage2_cal_thresh_df,
    split_subtrain_es_calibration,
)
from iris_viewer.io.data_adapter import IrisDataAdapter
from iris_viewer.main import _run_iris_analyze, build_analyze_parser
from iris_viewer.widgets.phenotyping.ensemble_studio_dialog import HITLEnsembleStudioDialog

BLOCK_PIXEL_SIZE_UM: Dict[str, float] = {"A": 0.28, "B": 0.23, "C": 0.23}

CORE_SPECS: Tuple[Tuple[str, str, float, str], ...] = (
    ("A", "A1_r1c1_ALL_NM", 1.0, "Responder"),
    ("A", "A1_r1c2_ALL_NM", 1.0, "Responder"),
    ("A", "A2_r2c1_ALL_NM", 2.0, "Responder"),
    ("B", "B2_r1c1_ALL_NM", 2.0, "Responder"),
    ("B", "B3_r1c2_ALL_NM", 3.0, "Responder"),
    ("B", "B3_r2c1_ALL_NM", 3.0, "Responder"),
    ("B", "B4_r2c2_ALL_NM", 4.0, "NonResponder"),
    ("C", "C4_r1c1_ALL_NM", 4.0, "NonResponder"),
    ("C", "C5_r1c2_ALL_NM", 5.0, "NonResponder"),
    ("C", "C5_r2c1_ALL_NM", 5.0, "NonResponder"),
    ("A", "A6_r3c1_ALL_NM", 6.0, "NonResponder"),
    ("C", "C6_r2c2_ALL_NM", 6.0, "NonResponder"),
    ("A", "A_ctrl1_ALL_NM", float("nan"), "Responder"),
    ("B", "B_ctrl2_ALL_NM", float("nan"), "NonResponder"),
)


def _build_prior_matrix() -> pd.DataFrame:
    prior = pd.DataFrame(
        {
            "CD3": [1.0, 0.0, 0.0],
            "CD8": [1.0, 0.0, 0.0],
            "CD20": [0.0, 1.0, 0.0],
            "CK": [0.0, 0.0, 1.0],
        },
        index=pd.Index(["CD8+ T cells", "B cells", "Epithelial cells"], name="CellTypes"),
    )
    return prior


def _build_replicate_metadata_df() -> pd.DataFrame:
    rows = []
    for _block, core_raw, study_val, arm in CORE_SPECS:
        rows.append(
            {
                "core_id": normalize_tma_core_id(core_raw),
                "study_id": study_val,
                "arm": arm,
            }
        )
    return pd.DataFrame(rows)


def _build_group_map() -> Dict[str, str]:
    return {core_raw: arm for _block, core_raw, _sid, arm in CORE_SPECS}


def _build_synthetic_tma_blocks(
    *,
    include_qc_artifacts: bool = False,
) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    """Create 3 deterministic TMA block tables with permuted marker orders and 14 cores."""
    rng = np.random.default_rng(20260446)
    block_rows: Dict[str, List[Dict[str, Any]]] = {"A": [], "B": [], "C": []}

    archetypes = (
        ("CD8+ T cells", (95.0, 88.0, 1.5, 1.2)),
        ("B cells", (1.4, 1.1, 96.0, 1.3)),
        ("Epithelial cells", (1.2, 1.0, 1.4, 105.0)),
    )

    for core_idx, (block_id, core_name, _study_id, arm) in enumerate(CORE_SPECS):
        obj_id = 1
        type_counts = (10, 7, 7) if arm == "Responder" else (6, 8, 10)
        for t_idx, ((ct_name, (cd3_b, cd8_b, cd20_b, ck_b)), n_ct) in enumerate(
            zip(archetypes, type_counts)
        ):
            for k in range(n_ct):
                gx = 80.0 + float((k % 5) * 70 + t_idx * 18 + (core_idx % 3) * 5)
                gy = 90.0 + float((k // 5) * 75 + t_idx * 110)
                noise = rng.uniform(0.0, 4.0, size=4)
                block_rows[block_id].append(
                    {
                        "Image": core_name,
                        "ObjectNumber": obj_id,
                        "voron_x": gx,
                        "voron_y": gy,
                        "CD3": float(cd3_b + noise[0]),
                        "CD8": float(cd8_b + noise[1]),
                        "CD20": float(cd20_b + noise[2]),
                        "CK": float(ck_b + noise[3]),
                        "area": float(140.0 + 4.0 * k + t_idx * 7.0),
                        "cell_type": ct_name,
                    }
                )
                obj_id += 1

    if include_qc_artifacts:
        block_rows["A"].append(
            {
                "Image": "A1_r1c1_ALL_NM",
                "ObjectNumber": 901,
                "voron_x": 110.0,
                "voron_y": 115.0,
                "CD3": -1.0,
                "CD8": -1.0,
                "CD20": -1.0,
                "CK": -1.0,
                "area": 120.0,
                "cell_type": "Unassigned",
            }
        )
        block_rows["B"].append(
            {
                "Image": "B2_r1c1_ALL_NM.ome.tiff",
                "ObjectNumber": 902,
                "voron_x": 125.0,
                "voron_y": 130.0,
                "CD3": 85.0,
                "CD8": 80.0,
                "CD20": 2.0,
                "CK": 1.0,
                "area": 0.0,
                "cell_type": "Unassigned",
            }
        )
        block_rows["C"].append(
            {
                "Image": "C4_r1c1_ALL_NM",
                "ObjectNumber": 903,
                "voron_x": 135.0,
                "voron_y": 140.0,
                "CD3": -1.0,
                "CD8": -1.0,
                "CD20": -1.0,
                "CK": -1.0,
                "area": -4.0,
                "cell_type": "Unassigned",
            }
        )

    cols_a = [
        "Image",
        "ObjectNumber",
        "voron_x",
        "voron_y",
        "CD3",
        "CD8",
        "CD20",
        "CK",
        "area",
        "cell_type",
    ]
    cols_bc = [
        "Image",
        "ObjectNumber",
        "voron_x",
        "voron_y",
        "CK",
        "CD20",
        "CD8",
        "CD3",
        "area",
        "cell_type",
    ]

    blocks = {
        "A": pd.DataFrame(block_rows["A"])[cols_a],
        "B": pd.DataFrame(block_rows["B"])[cols_bc],
        "C": pd.DataFrame(block_rows["C"])[cols_bc],
    }
    return blocks, _build_replicate_metadata_df()


class _FixedProbModel:
    """Minimal deterministic probability stub for testing epistemic JSD confidence gating."""

    def __init__(self, probs: np.ndarray) -> None:
        self._probs = np.asarray(probs, dtype=np.float64)

    def predict_proba(self, x_df: pd.DataFrame) -> np.ndarray:
        assert len(x_df) == len(self._probs)
        return self._probs.copy()

    def predict(self, x_df: pd.DataFrame) -> np.ndarray:
        assert len(x_df) == len(self._probs)
        return np.argmax(self._probs, axis=1).astype(np.int64)


def test_spatial_analyzer_replicate_ui_study_id_autodetect_and_um_calibration(
    qapp: Any,
    tmp_path: Path,
) -> None:
    """Verify Replicate label, study_id auto-selection, um calibration, hull parity, batch export, and CLI."""
    blocks, rep_meta = _build_synthetic_tma_blocks(include_qc_artifacts=False)
    cohort_um = load_multiblock_cohort_tables(
        blocks,
        block_pixel_size_um=BLOCK_PIXEL_SIZE_UM,
        replicate_metadata_df=rep_meta,
    )
    um_only_df = pd.DataFrame(
        {
            "TMA core": cohort_um["file"].to_numpy(),
            "Centroid X \u00b5m": cohort_um["Centroid X \u00b5m"].to_numpy(dtype=np.float64),
            "Centroid Y \u00b5m": cohort_um["Centroid Y \u00b5m"].to_numpy(dtype=np.float64),
            "cell_type": cohort_um["cell_type"].to_numpy(),
            "study_id": cohort_um["study_id"].to_numpy(),
            "arm": cohort_um["arm"].to_numpy(),
            "cohort_case_int": np.repeat(np.arange(1, 15, dtype=np.int64), 24),
        }
    )

    panel = IrisAnalyzerPanelWidget()
    dw = CellDensityWidget()
    try:
        qapp.processEvents()
        label_texts = [lbl.text().strip() for lbl in panel.findChildren(QLabel)]
        assert "Replicate:" in label_texts
        assert "Donor / Replicate:" not in label_texts

        panel.set_data(um_only_df, celltype_col="cell_type")
        qapp.processEvents()
        assert panel.donor_col == "study_id"
        assert panel.combo_donor_col.currentData() == "study_id"
        combo_items = [
            panel.combo_donor_col.itemData(i) for i in range(panel.combo_donor_col.count())
        ]
        assert "cohort_case_int" in combo_items
        assert "| Replicate: study_id" in panel.lbl_summary.text()
        assert panel.scale_calibrated is True
        assert panel.scale_factor == pytest.approx(1.0)
        assert "1.0000 \u00b5m/px" in panel.lbl_summary.text()

        # CellDensityWidget 5.0 um concave-hull parity vs headless compute_cell_density
        group_map = _build_group_map()
        dw.set_data(um_only_df, celltype_col="cell_type", donor_col="study_id", group_map=group_map)
        qapp.processEvents()
        assert dw.scale_calibrated is True
        assert dw.scale_factor == pytest.approx(1.0)

        rois_ui = dw.run_auto_concave_hull()
        assert len(rois_ui) == 14
        res_ui = dw.compute_density()
        assert res_ui is not None

        res_headless = compute_cell_density(
            um_only_df,
            cell_type_col="cell_type",
            donor_col="study_id",
            group_map=group_map,
            scale_factor=1.0,
            unit="mm2",
            alpha_ratio=float(dw.spin_alpha.value()),
            area_mode="auto_concave_hull",
        )
        ui_areas = res_ui.roi_areas_df.set_index("Image")["Area_mm2"].sort_index()
        hl_areas = res_headless.roi_areas_df.set_index("Image")["Area_mm2"].sort_index()
        np.testing.assert_allclose(ui_areas.to_numpy(), hl_areas.to_numpy(), rtol=1e-12, atol=1e-12)
        ui_sum = res_ui.summary_df.sort_values(["Group", "cell_type"]).reset_index(drop=True)
        hl_sum = res_headless.summary_df.sort_values(["Group", "cell_type"]).reset_index(drop=True)
        np.testing.assert_allclose(
            ui_sum["Mean_Density"].to_numpy(),
            hl_sum["Mean_Density"].to_numpy(),
            rtol=1e-12,
            atol=1e-12,
        )

        # Calibrated .h5ad direct um loading in IrisAnalyzerPanelWidget and run_spatial_batch_export
        obs_h5 = pd.DataFrame(
            {
                "Image": cohort_um["file"].astype(str).to_numpy(),
                "ObjectNumber": np.arange(1, len(cohort_um) + 1, dtype=np.int64),
                "Pos_X": cohort_um["Pos_X"].to_numpy(dtype=np.float64),
                "Pos_Y": cohort_um["Pos_Y"].to_numpy(dtype=np.float64),
                "cell_type": cohort_um["cell_type"].astype(str).to_numpy(),
                "study_id": cohort_um["study_id"].to_numpy(dtype=np.float64),
                "arm": cohort_um["arm"].astype(str).to_numpy(),
            },
            index=pd.Index([str(i) for i in range(len(cohort_um))]),
        )
        adata_um = ad.AnnData(
            X=cohort_um[["CD3", "CD8", "CD20", "CK"]].to_numpy(dtype=np.float64),
            obs=obs_h5,
            var=pd.DataFrame(index=pd.Index(["CD3", "CD8", "CD20", "CK"])),
            obsm={
                "spatial": np.column_stack(
                    [
                        cohort_um["Pos_X"].to_numpy(dtype=np.float64),
                        cohort_um["Pos_Y"].to_numpy(dtype=np.float64),
                    ]
                )
            },
            uns={
                "iris": {
                    "scale_factor": 1.0,
                    "scale_calibrated": True,
                    "coordinate_units": "um",
                }
            },
        )
        h5ad_path = tmp_path / "calibrated_tma.h5ad"
        adata_um.write_h5ad(h5ad_path)
        reloaded_h5 = ad.read_h5ad(h5ad_path)

        panel.set_data(reloaded_h5, celltype_col="cell_type")
        qapp.processEvents()
        assert panel.scale_calibrated is True
        assert panel.scale_factor == pytest.approx(1.0)
        assert panel.donor_col == "study_id"
        assert "| Replicate: study_id" in panel.lbl_summary.text()

        batch_df_res = run_spatial_batch_export(
            um_only_df,
            SpatialBatchExportConfig(
                output_dir=tmp_path / "batch_um_df",
                export_mode="results_only",
                modules=("density", "proportions"),
                donor_col="study_id",
                group_col="arm",
                export_xlsx=False,
                export_h5ad=False,
            ),
        )
        batch_h5_res = run_spatial_batch_export(
            reloaded_h5,
            SpatialBatchExportConfig(
                output_dir=tmp_path / "batch_um_h5",
                export_mode="results_only",
                modules=("density", "proportions"),
                donor_col="study_id",
                group_col="arm",
                export_xlsx=False,
                export_h5ad=True,
            ),
        )
        assert batch_df_res.density_result is not None
        assert batch_h5_res.density_result is not None
        assert batch_df_res.density_result.metadata["coordinate_unit"] == "um"
        assert batch_h5_res.density_result.metadata["coordinate_unit"] == "um"
        assert batch_h5_res.adata.uns["iris"]["scale_calibrated"] is True
        assert batch_h5_res.adata.uns["iris"]["coordinate_units"] == "um"
        np.testing.assert_allclose(
            batch_df_res.density_result.roi_areas_df.set_index("Image")["Area_mm2"].sort_index(),
            batch_h5_res.density_result.roi_areas_df.set_index("Image")["Area_mm2"].sort_index(),
            rtol=1e-12,
            atol=1e-12,
        )

        # Headless CLI parser and execution check
        parser = build_analyze_parser()
        cli_out_dir = tmp_path / "cli_analyze_out"
        parsed = parser.parse_args(
            [
                str(h5ad_path),
                "-o",
                str(cli_out_dir),
                "--replicate-col",
                "study_id",
                "--group-col",
                "arm",
                "--seed",
                "123",
                "--stat-test",
                "welch_t",
                "--modules",
                "density",
                "proportions",
                "--no-h5ad",
                "--silent",
            ]
        )
        assert parsed.donor_col == "study_id"
        assert parsed.group_col == "arm"
        assert parsed.seed == 123
        assert parsed.stat_test == "welch_t"
        assert _run_iris_analyze(parsed) == 0
        cli_summary = pd.read_csv(
            cli_out_dir / "01_cell_density" / "tables" / "density_summary.csv",
            encoding="utf-8",
        )
        cli_stats = pd.read_csv(
            cli_out_dir / "01_cell_density" / "tables" / "density_stats.csv",
            encoding="utf-8",
        )
        assert set(cli_summary["Group"]) == {"Responder", "NonResponder"}
        assert set(cli_summary["N_Donors"]) == {3}
        assert ((cli_stats["n1"] + cli_stats["n2"]) == 6).all()
        assert cli_stats["test_name"].str.lower().str.contains("welch").all()
    finally:
        dw.close()
        dw.deleteLater()
        panel.close()
        panel.deleteLater()
        plt.close("all")
        qapp.processEvents()


def test_multiblock_xlsx_ingestion_per_block_scale_channel_check_qupath_and_pre_qc(
    tmp_path: Path,
) -> None:
    """Verify 3-block .xlsx loading, permuted channels, 0.28 vs 0.23 um/px, QuPath aliases, and pre-QC quarantine."""
    blocks, rep_meta = _build_synthetic_tma_blocks(include_qc_artifacts=True)
    prior = _build_prior_matrix()

    xlsx_paths = {
        "A": tmp_path / "AOneCyto_block.xlsx",
        "B": tmp_path / "BOneCyto_block.xlsx",
        "C": tmp_path / "COneCyto_block.xlsx",
    }
    for bid, bdf in blocks.items():
        bdf.to_excel(xlsx_paths[bid], index=False)

    valid_channel_lists = {
        "A": ["CD3", "CD8", "CD20", "CK"],
        "B": ["CK", "CD20", "CD8", "CD3"],
        "C": pd.DataFrame({"markers": ["CK", "CD20", "CD8", "CD3"]}),
    }
    with pytest.raises(ValueError, match="Channel list mismatch"):
        load_multiblock_cohort_tables(
            [xlsx_paths["A"], xlsx_paths["B"], xlsx_paths["C"]],
            block_pixel_size_um=BLOCK_PIXEL_SIZE_UM,
            channel_lists={"A": ["CD8", "CD3", "CD20", "CK"]},
        )

    unified = load_multiblock_cohort_tables(
        [xlsx_paths["A"], xlsx_paths["B"], xlsx_paths["C"]],
        block_pixel_size_um=BLOCK_PIXEL_SIZE_UM,
        channel_lists=valid_channel_lists,
        replicate_metadata_df=rep_meta,
    )
    assert list(unified["block_id"].unique()) == ["A", "B", "C"]
    assert resolve_data_scale_calibration(unified) == (1.0, True, "um")

    # Verify permuted marker columns in Block B were aligned by marker name rather than position
    raw_b0 = blocks["B"].iloc[0]
    uni_b0 = unified[unified["block_id"] == "B"].iloc[0]
    assert uni_b0["CD3"] == pytest.approx(float(raw_b0["CD3"]), abs=1e-12)
    assert uni_b0["CK"] == pytest.approx(float(raw_b0["CK"]), abs=1e-12)

    # Verify 0.28 um/px (A) vs 0.23 um/px (B, C) coordinate and area calibration
    uni_a0 = unified[unified["block_id"] == "A"].iloc[0]
    uni_c0 = unified[unified["block_id"] == "C"].iloc[0]
    assert uni_a0["pixel_size_um"] == pytest.approx(0.28)
    assert uni_a0["Pos_X"] == pytest.approx(uni_a0["voron_x_px"] * 0.28, rel=1e-12)
    assert uni_a0["area_um2"] == pytest.approx(uni_a0["area_px2"] * (0.28**2), rel=1e-12)
    assert uni_b0["pixel_size_um"] == pytest.approx(0.23)
    assert uni_b0["Pos_X"] == pytest.approx(uni_b0["voron_x_px"] * 0.23, rel=1e-12)
    assert uni_b0["area_um2"] == pytest.approx(uni_b0["area_px2"] * (0.23**2), rel=1e-12)
    assert uni_c0["pixel_size_um"] == pytest.approx(0.23)

    # Verify _ALL_NM and .ome.tiff core_id normalization + replicate_metadata_df join
    assert set(unified["core_id"].unique()) == set(rep_meta["core_id"])
    ctrl_mask = unified["core_id"].isin({"A_ctrl1", "B_ctrl2"})
    assert unified.loc[ctrl_mask, "study_id"].isna().all()
    assert unified.loc[~ctrl_mask, "study_id"].notna().all()
    assert set(unified.loc[~ctrl_mask, "study_id"].astype(int).unique()) == {1, 2, 3, 4, 5, 6}

    # Verify IrisDataAdapter.from_files parity across the 3 .xlsx files
    adapter = IrisDataAdapter.from_files(
        [xlsx_paths["A"], xlsx_paths["B"], xlsx_paths["C"]],
        block_pixel_size_um=BLOCK_PIXEL_SIZE_UM,
    )
    assert resolve_data_scale_calibration(adapter.normalised) == (1.0, True, "um")
    assert set(adapter.core_ids().unique()) == set(rep_meta["core_id"])
    ad_a0 = adapter.normalised[adapter.normalised["block_id"] == "A"].iloc[0]
    ad_b0 = adapter.normalised[adapter.normalised["block_id"] == "B"].iloc[0]
    assert ad_a0["Pos_X"] == pytest.approx(ad_a0["voron_x_px"] * 0.28, rel=1e-12)
    assert ad_b0["Pos_X"] == pytest.approx(ad_b0["voron_x_px"] * 0.23, rel=1e-12)

    # Verify QuPath column resolution ("Cell: CD3 mean", "TMA core", "Centroid X µm")
    qupath_df = pd.DataFrame(
        {
            "TMA core": ["A1_r1c1_ALL_NM", "A1_r1c1_ALL_NM", "B2_r1c1_ALL_NM"],
            "Centroid X \u00b5m": [12.5, 25.0, 37.5],
            "Centroid Y \u00b5m": [15.0, 30.0, 45.0],
            "Cell: CD3 mean": [90.0, 2.0, -1.0],
            "Cell: CD8 mean": [85.0, 1.5, -1.0],
            "Cytoplasm: CK mean": [1.0, 95.0, -1.0],
            "Cell: Area \u00b5m^2": [110.0, 130.0, 0.0],
        }
    )
    assert detect_available_markers(qupath_df) == ["CD3", "CD8", "CK"]
    assert resolve_marker_column(qupath_df, "CD3") == "Cell: CD3 mean"
    assert resolve_marker_column(qupath_df, "CK") == "Cytoplasm: CK mean"
    qp_adapter = IrisDataAdapter(qupath_df)
    assert qp_adapter.detected_coordinate_unit == "um"
    assert list(qp_adapter.core_ids()) == ["A1_r1c1", "A1_r1c1", "B2_r1c1"]
    qp_clean, qp_info = prepare_cohort_dataframe(qupath_df)
    assert qp_info["sample_col_used"] == "TMA core"
    assert qp_clean["qc_artifact_mask"].tolist() == [False, False, True]
    assert "sentinel_neg_one_intensity" in qp_clean.loc[2, "qc_artifact_reason"]

    # Verify pre-imputation qc_artifact_mask quarantine across Stage 1 and Stage 3
    assert int(unified["qc_artifact_mask"].sum()) == 3
    reasons = set(unified.loc[unified["qc_artifact_mask"], "qc_artifact_reason"])
    assert reasons == {
        "sentinel_neg_one_intensity",
        "degenerate_zero_area",
        "sentinel_neg_one_intensity;degenerate_zero_area",
    }

    unified_clean_only = unified.loc[~unified["qc_artifact_mask"]].reset_index(drop=True)
    unified_clean_only.attrs = dict(unified.attrs)
    cfg = HITLEnsembleConfig(
        enable_eb_alignment=False,
        strict_deterministic=True,
        arcsinh_cofactor=5.0,
        cv_group_col="study_id",
        random_state=42,
        model_names=("xgboost", "catboost"),
        boosting_max_rounds=60,
        early_stopping_rounds=10,
    )
    s1_with_qc = run_stage1_seed_selection(
        unified, prior, config=cfg, enable_eb_alignment=False, build_adata=False
    )
    s1_clean_only = run_stage1_seed_selection(
        unified_clean_only, prior, config=cfg, enable_eb_alignment=False, build_adata=False
    )
    tau_diff = np.max(
        np.abs(
            s1_with_qc.cal_thresh_df.set_index("marker")["final_pos_threshold_z"]
            - s1_clean_only.cal_thresh_df.set_index("marker")["final_pos_threshold_z"]
        )
    )
    assert float(tau_diff) == 0.0
    qc_rows = s1_with_qc.df_eb["qc_artifact_mask"].to_numpy(dtype=bool)
    assert int(qc_rows.sum()) == 3
    assert not bool(s1_with_qc.df_eb.loc[qc_rows, "is_high_confidence"].any())
    assert s1_with_qc.df_eb.loc[qc_rows, "hc_label"].isna().all()

    hc_seeds = s1_with_qc.df_eb[s1_with_qc.df_eb["is_high_confidence"]].copy()
    s2_qc = train_stage2_models(
        hc_seeds,
        prior=prior,
        df_full=s1_with_qc.df_eb,
        markers=s1_with_qc.phenotyping_markers,
        model_names=cfg.model_names,
        run_outer_cv=False,
        config=cfg,
    )
    s3_qc = run_stage3_ensemble(
        s1_with_qc.df_eb,
        s2_qc,
        cal_thresh_df=s2_qc.cal_thresh_df,
        prior=prior,
        scores_df=s1_with_qc.scores_df,
        config=cfg,
    )
    quarantined = s3_qc.df_pred.loc[qc_rows]
    assert (quarantined["ensemble_label"] == "Unassigned").all()
    assert (quarantined["candidate_label"] == "Unassigned").all()
    assert (quarantined["confidence_level"] == "LOW").all()
    assert (quarantined["triage_reason"] == "qc_excluded_artifact").all()
    assert (quarantined["triage_flags"] == "qc_excluded_artifact").all()


def test_hitl_bit_exact_determinism_patient_cv_jsd_and_composite_uid_replay(
    qapp: Any,
    tmp_path: Path,
) -> None:
    """Verify study_id grouped CV, bit-exact determinism, .h5ad float64 parity, JSD gating, and cell_uid replay."""
    blocks, rep_meta = _build_synthetic_tma_blocks(include_qc_artifacts=False)
    prior = _build_prior_matrix()
    cohort_abc = load_multiblock_cohort_tables(
        {"A": blocks["A"], "B": blocks["B"], "C": blocks["C"]},
        block_pixel_size_um=BLOCK_PIXEL_SIZE_UM,
        replicate_metadata_df=rep_meta,
    )
    cfg = HITLEnsembleConfig(
        enable_eb_alignment=False,
        strict_deterministic=True,
        arcsinh_cofactor=5.0,
        cv_group_col="study_id",
        random_state=42,
        model_names=("xgboost", "catboost"),
        boosting_max_rounds=60,
        early_stopping_rounds=10,
    )

    # 1. Patient-grouped CV keys and 0 cross-fold study_id leakage with isolated NaN control cores
    eff_groups = build_effective_cv_groups(
        cohort_abc, group_col="file", cv_group_col="study_id"
    )
    assert set(eff_groups) == {
        "rep::1",
        "rep::2",
        "rep::3",
        "rep::4",
        "rep::5",
        "rep::6",
        "core::A_ctrl1_ALL_NM",
        "core::B_ctrl2_ALL_NM",
    }

    outer_splits, group_to_fold = build_leakfree_outer_cv_splits(
        cohort_abc,
        prior,
        group_col="file",
        n_splits=4,
        random_state=42,
        enable_eb_alignment=False,
        config=cfg,
    )
    assert len(outer_splits) == 4
    assert "core::A_ctrl1_ALL_NM" in group_to_fold
    assert "core::B_ctrl2_ALL_NM" in group_to_fold
    for sp_dict in outer_splits:
        assert set(sp_dict["train_groups"]).isdisjoint(set(sp_dict["test_groups"]))
        tr_patients = set(sp_dict["hc_train_df"]["study_id"].dropna().astype(int))
        te_patients = set(sp_dict["hc_test_df"]["study_id"].dropna().astype(int))
        assert tr_patients.isdisjoint(te_patients)

    # 2. Two independent runs + .h5ad save/reload round-trip bit-exactness (max |dp| == 0.0)
    pred_run1, s1_run1, s2_run1, s3_run1 = replay_hitl_session(
        cohort_abc, prior, config=cfg
    )
    pred_run2, s1_run2, _s2_run2, s3_run2 = replay_hitl_session(
        cohort_abc, prior, config=cfg
    )
    assert set(s2_run1.models.keys()) == {"xgboost", "catboost"}

    y_enc, _, cls_names = encode_labels(
        s1_run1.df_eb.loc[s1_run1.df_eb["is_high_confidence"], "hc_label"]
    )
    hc_only = s1_run1.df_eb.loc[s1_run1.df_eb["is_high_confidence"]].reset_index(drop=True)
    sub_i, es_i, cal_i = split_subtrain_es_calibration(
        hc_only,
        y_enc,
        n_classes=len(cls_names),
        random_state=cfg.random_state,
        cv_group_col="study_id",
        group_col="file",
    )
    sub_p = set(hc_only.iloc[sub_i]["study_id"].dropna().astype(int))
    es_p = set(hc_only.iloc[es_i]["study_id"].dropna().astype(int))
    cal_p = set(hc_only.iloc[cal_i]["study_id"].dropna().astype(int))
    assert sub_p.isdisjoint(es_p)
    assert sub_p.isdisjoint(cal_p)
    assert es_p.isdisjoint(cal_p)

    assert float(np.max(np.abs(s3_run1.ensemble_probs - s3_run2.ensemble_probs))) == 0.0
    assert (
        float(
            np.max(
                np.abs(
                    s1_run1.cal_thresh_df["final_pos_threshold_z"].to_numpy(dtype=np.float64)
                    - s1_run2.cal_thresh_df["final_pos_threshold_z"].to_numpy(dtype=np.float64)
                )
            )
        )
        == 0.0
    )
    assert (pred_run1["final_phenotype"] == pred_run2["final_phenotype"]).all()

    adata_cohort = build_initial_cohort_adata(
        s1_run1.df_clean,
        phenotyping_markers=s1_run1.phenotyping_markers,
        prior=prior,
        config=cfg,
        already_arcsinh=bool(s1_run1.cal_ref["is_arcsinh"]),
    )
    update_adata_stage1(
        adata_cohort,
        s1_run1.df_eb,
        s1_run1.cal_ref,
        s1_run1.eb_aligner,
        s1_run1.eb_diag_df,
        s1_run1.scores_df,
        prior,
    )
    update_adata_stage3(
        adata_cohort,
        s3_run1.df_pred,
        s3_run1.ensemble_weights,
        s3_run1.class_names,
    )
    h5_roundtrip_path = save_cohort_adata(adata_cohort, tmp_path / "hitl_cohort_roundtrip.h5ad")
    reloaded_adata = load_cohort_adata(h5_roundtrip_path)
    assert reloaded_adata.X.dtype == np.float64
    assert reloaded_adata.layers["eb_aligned"].dtype == np.float64
    assert reloaded_adata.obsm["ensemble_probs"].dtype == np.float64
    assert (
        float(np.max(np.abs(reloaded_adata.obsm["ensemble_probs"] - s3_run1.ensemble_probs)))
        == 0.0
    )
    for m_key, orig_tau in s1_run1.cal_ref["tau_z"].items():
        assert float(reloaded_adata.uns["calibration"]["tau_z"][m_key]) - float(orig_tau) == 0.0

    _pred_h5, s1_h5, _s2_h5, s3_h5 = replay_hitl_session(
        h5_roundtrip_path, prior, config=cfg
    )
    assert float(np.max(np.abs(s3_h5.ensemble_probs - s3_run1.ensemble_probs))) == 0.0
    assert (
        float(
            np.max(
                np.abs(
                    s1_h5.cal_thresh_df["final_pos_threshold_z"].to_numpy(dtype=np.float64)
                    - s1_run1.cal_thresh_df["final_pos_threshold_z"].to_numpy(dtype=np.float64)
                )
            )
        )
        == 0.0
    )

    # 3. Aleatoric entropy and epistemic JSD bounds + probability-disagreement HIGH confidence gate
    for u_col in ("aleatoric_entropy", "epistemic_jsd"):
        u_vals = s3_run1.df_pred[u_col].to_numpy(dtype=np.float64)
        assert np.all(np.isfinite(u_vals))
        assert float(np.min(u_vals)) >= 0.0
        assert float(np.max(u_vals)) <= 1.0

    le_probe = LabelEncoder()
    le_probe.classes_ = np.array(["B cells", "CD8+ T cells", "Epithelial cells"], dtype=object)
    probe_df = pd.DataFrame({"cell_id": [0, 1, 2], "f0": [1.0, 2.0, 3.0]})
    m1_probs = np.array(
        [
            [0.96, 0.02, 0.02],
            [0.52, 0.48, 0.00],
            [0.99, 0.005, 0.005],
        ],
        dtype=np.float64,
    )
    m2_probs = np.array(
        [
            [0.96, 0.02, 0.02],
            [0.52, 0.00, 0.48],
            [0.005, 0.99, 0.005],
        ],
        dtype=np.float64,
    )
    jsd_pred, _, _ = predict_ensemble_with_triage(
        probe_df,
        models={"xgboost": _FixedProbModel(m1_probs), "catboost": _FixedProbModel(m2_probs)},
        label_encoders={"xgboost": le_probe, "catboost": le_probe},
        feature_names_map={"xgboost": ["f0"], "catboost": ["f0"]},
        max_epistemic_jsd=0.20,
    )
    assert jsd_pred.loc[0, "epistemic_jsd"] == pytest.approx(0.0, abs=1e-9)
    assert jsd_pred.loc[0, "confidence_level"] == "HIGH"
    # Row 1: both models vote class 0 (agreement == 1.0, mean prob == 0.52, margin == 0.28),
    # yet opposite runner-up support yields epistemic JSD > 0.45 -> gated to LOW confidence
    assert jsd_pred.loc[1, "ensemble_agreement"] == pytest.approx(1.0)
    assert float(jsd_pred.loc[1, "epistemic_jsd"]) > 0.45
    assert jsd_pred.loc[1, "confidence_level"] == "LOW"
    assert "model_disagreement" in str(jsd_pred.loc[1, "triage_flags"])
    # Row 2: sharp opposite predictions -> near-1.0 epistemic JSD, low aleatoric entropy
    assert float(jsd_pred.loc[2, "epistemic_jsd"]) > 0.90
    assert float(jsd_pred.loc[2, "aleatoric_entropy"]) < 0.10
    assert jsd_pred.loc[2, "confidence_level"] == "LOW"

    # 4. Composite-UID adjudication log export -> load -> replay across permuted block & row orders
    review_interactive = initialize_review_table(s3_run1.df_pred, config=cfg)
    target_uids = [
        str(cohort_abc.iloc[5]["cell_uid"]),
        str(cohort_abc.iloc[130]["cell_uid"]),
        str(cohort_abc.iloc[260]["cell_uid"]),
    ]
    target_labels = ["CD8+ T cells", "B cells", "Unassigned"]
    for t_uid, t_lbl in zip(target_uids, target_labels):
        hit_mask = review_interactive["cell_uid"] == t_uid
        assert int(hit_mask.sum()) == 1
        review_interactive.loc[hit_mask, "review_status"] = "reviewed"
        review_interactive.loc[hit_mask, "human_label"] = t_lbl
        review_interactive.loc[hit_mask, "final_phenotype"] = t_lbl
        review_interactive.loc[hit_mask, "reviewed_round"] = 1
        review_interactive.loc[hit_mask, "review_notes"] = "cohort_audit"

    log_csv_path = export_adjudication_log(review_interactive, tmp_path / "adjudication_log.csv")
    loaded_log = load_adjudication_log(log_csv_path)
    assert list(loaded_log.columns) == list(ADJUDICATION_LOG_COLUMNS)
    assert set(loaded_log["cell_uid"]) == set(target_uids)

    base_corpus = s1_run1.df_eb[s1_run1.df_eb["is_high_confidence"].fillna(False)].copy()
    base_corpus["label_source"] = "stage1_seed"
    base_corpus["sample_weight"] = 1.0
    al_interactive = run_active_learning_round(
        base_corpus,
        review_interactive,
        s1_run1.df_eb,
        s2_run1.cal_thresh_df,
        prior,
        s2_run1,
        config=cfg,
        model_names=list(s2_run1.models.keys()),
        dry_run=False,
        scores_df=s1_run1.scores_df,
    )

    replayed_abc, _, _, s3_rep_abc = replay_hitl_session(
        cohort_abc, prior, loaded_log, config=cfg, retrain_after_log=True
    )
    assert (
        float(np.max(np.abs(s3_rep_abc.ensemble_probs - al_interactive.stage3_res.ensemble_probs)))
        == 0.0
    )
    assert (
        replayed_abc["ensemble_label"].to_numpy()
        == al_interactive.stage3_res.df_pred["ensemble_label"].to_numpy()
    ).all()

    # Permute block order [C, B, A] and shuffle rows (regenerating cell_id so only cell_uid aligns)
    cohort_cba = load_multiblock_cohort_tables(
        {"C": blocks["C"], "B": blocks["B"], "A": blocks["A"]},
        block_pixel_size_um=BLOCK_PIXEL_SIZE_UM,
        replicate_metadata_df=rep_meta,
    )
    perm_idx = np.random.default_rng(99).permutation(len(cohort_cba))
    cohort_permuted = cohort_cba.iloc[perm_idx].reset_index(drop=True)
    cohort_permuted["cell_id"] = np.arange(len(cohort_permuted), dtype=np.int64)
    cohort_permuted.attrs = dict(cohort_cba.attrs)

    replayed_perm, _, _, _ = replay_hitl_session(
        cohort_permuted, prior, loaded_log, config=cfg, retrain_after_log=True
    )
    orig_by_uid = replayed_abc.set_index("cell_uid")
    perm_by_uid = replayed_perm.set_index("cell_uid").loc[orig_by_uid.index]
    assert (perm_by_uid["ensemble_label"] == orig_by_uid["ensemble_label"]).all()
    assert (perm_by_uid["final_phenotype"] == orig_by_uid["final_phenotype"]).all()
    for t_uid, t_lbl in zip(target_uids, target_labels):
        assert perm_by_uid.loc[t_uid, "ensemble_label"] == t_lbl
        expected_tier = "VERIFIED_UNASSIGNED" if t_lbl == "Unassigned" else "HUMAN_VERIFIED"
        assert perm_by_uid.loc[t_uid, "confidence_level"] == expected_tier

    # Verify HITLEnsembleStudioDialog exposes Export Review Log & Import Review Log
    studio_dlg = HITLEnsembleStudioDialog(df=cohort_permuted.iloc[:36].copy())
    try:
        qapp.processEvents()
        assert studio_dlg.btn_export_review_log.text() == "Export Review Log"
        assert studio_dlg.btn_import_review_log.text() == "Import Review Log"
        assert studio_dlg.btn_tab5_export_review_log.text() == "Export Review Log"
        assert studio_dlg.btn_tab5_import_review_log.text() == "Import Review Log"

        studio_work = apply_adjudication_log(
            initialize_review_table(s3_run1.df_pred, config=cfg), loaded_log
        )
        studio_dlg.df_working = studio_work
        studio_log_path = studio_dlg.export_review_log(tmp_path / "studio_review_log.csv")
        assert studio_log_path.is_file()

        permuted_pred = s3_run1.df_pred.iloc[perm_idx].reset_index(drop=True)
        permuted_pred["cell_id"] = np.arange(len(permuted_pred), dtype=np.int64)
        studio_dlg.df_working = initialize_review_table(permuted_pred, config=cfg)
        imported_df = studio_dlg.import_review_log(studio_log_path)
        imp_by_uid = imported_df.set_index("cell_uid")
        for t_uid, t_lbl in zip(target_uids, target_labels):
            assert imp_by_uid.loc[t_uid, "review_status"] == "reviewed"
            assert imp_by_uid.loc[t_uid, "human_label"] == t_lbl
            assert imp_by_uid.loc[t_uid, "final_phenotype"] == t_lbl
    finally:
        studio_dlg.close()
        studio_dlg.deleteLater()
        plt.close("all")
        qapp.processEvents()


def test_curated_boundary_rois_nan_replicate_exclusion_and_order_invariant_leiden_cozi(
    tmp_path: Path,
) -> None:
    """Verify load_boundary_json_rois, um double-scale guard, N_Donors==6 parity, and [A,B,C] vs [C,B,A] invariance."""
    blocks, rep_meta = _build_synthetic_tma_blocks(include_qc_artifacts=False)
    group_map = _build_group_map()

    df_abc = load_multiblock_cohort_tables(
        {"A": blocks["A"], "B": blocks["B"], "C": blocks["C"]},
        block_pixel_size_um=BLOCK_PIXEL_SIZE_UM,
        replicate_metadata_df=rep_meta,
    )
    df_cba = load_multiblock_cohort_tables(
        {"C": blocks["C"], "B": blocks["B"], "A": blocks["A"]},
        block_pixel_size_um=BLOCK_PIXEL_SIZE_UM,
        replicate_metadata_df=rep_meta,
    )

    # 1. Curated load_boundary_json_rois [y, x] scaling (0.28 vs 0.23 um/px), fallback, & um guard
    boundary_dir = tmp_path / "boundaries"
    boundary_dir.mkdir(parents=True, exist_ok=True)
    boundary_specs = (
        ("A1_r1c1_ALL_NM", [[0, 0], [0, 1000], [1000, 1000], [1000, 0]]),
        ("B2_r1c1_ALL_NM", [[0, 0], [0, 1000], [1000, 1000], [1000, 0]]),
        ("C4_r1c1_ALL_NM", [[0, 0], [0, 600], [1000, 600], [1000, 0]]),
    )
    for sample_name, verts_yx in boundary_specs:
        (boundary_dir / f"{sample_name}_boundary.json").write_text(
            json.dumps({"sample_name": sample_name, "vertices": verts_yx}),
            encoding="utf-8",
        )

    rois = load_boundary_json_rois(
        boundary_dir,
        sample_pixel_size_um=BLOCK_PIXEL_SIZE_UM,
    )
    assert len(rois) == 3
    roi_by_sample = {str(r.sample): r for r in rois}
    assert roi_by_sample["A1_r1c1_ALL_NM"].microns_per_pixel == pytest.approx(1.0)
    assert roi_by_sample["B2_r1c1_ALL_NM"].microns_per_pixel == pytest.approx(1.0)
    assert roi_by_sample["C4_r1c1_ALL_NM"].microns_per_pixel == pytest.approx(1.0)

    # Asymmetric C4_r1c1_ALL_NM has y in [0, 1000] px and x in [0, 600] px at 0.23 um/px -> x_max=138, y_max=230
    c_poly_yx = roi_by_sample["C4_r1c1_ALL_NM"].inclusion_polygons[0]
    c_poly_xy = roi_by_sample["C4_r1c1_ALL_NM"].inclusion_polygons_xy[0]
    assert float(np.max(c_poly_yx[:, 0])) == pytest.approx(1000.0 * 0.23, rel=1e-12)
    assert float(np.max(c_poly_yx[:, 1])) == pytest.approx(600.0 * 0.23, rel=1e-12)
    assert float(np.max(c_poly_xy[:, 0])) == pytest.approx(600.0 * 0.23, rel=1e-12)
    assert float(np.max(c_poly_xy[:, 1])) == pytest.approx(1000.0 * 0.23, rel=1e-12)

    dens_roi_fb = compute_cell_density(
        df_abc,
        cell_type_col="cell_type",
        donor_col="study_id",
        rois=rois,
        scale_factor=0.28,
        fallback_unmatched_samples=True,
        unit="mm2",
    )
    assert dens_roi_fb.metadata["coordinate_unit"] == "um"
    assert dens_roi_fb.metadata["scale_factor"] == pytest.approx(1.0)
    areas_by_img = dens_roi_fb.roi_areas_df.set_index("Image")
    assert len(areas_by_img) == 14
    assert areas_by_img.loc["A1_r1c1_ALL_NM", "Area_um2"] == pytest.approx(
        (1000.0 * 0.28) ** 2, rel=1e-12
    )
    assert areas_by_img.loc["B2_r1c1_ALL_NM", "Area_um2"] == pytest.approx(
        (1000.0 * 0.23) ** 2, rel=1e-12
    )
    assert areas_by_img.loc["C4_r1c1_ALL_NM", "Area_um2"] == pytest.approx(
        (600.0 * 0.23) * (1000.0 * 0.23), rel=1e-12
    )
    assert (
        areas_by_img.loc[
            ~areas_by_img.index.isin(["A1_r1c1_ALL_NM", "B2_r1c1_ALL_NM", "C4_r1c1_ALL_NM"]),
            "Area_Source",
        ]
        == "concave_hull"
    ).all()

    # Double-scale guard on coord_unit == "um" across compute_cell_density and NND
    dens_sf1 = compute_cell_density(df_abc, cell_type_col="cell_type", scale_factor=1.0)
    dens_sf028 = compute_cell_density(df_abc, cell_type_col="cell_type", scale_factor=0.28)
    np.testing.assert_allclose(
        dens_sf1.roi_areas_df["Area_um2"].to_numpy(),
        dens_sf028.roi_areas_df["Area_um2"].to_numpy(),
        rtol=1e-12,
        atol=1e-12,
    )
    nnd_sf1 = compute_nearest_neighbor_distances(df_abc, cell_type_col="cell_type", scale_factor=1.0)
    nnd_sf028 = compute_nearest_neighbor_distances(
        df_abc, cell_type_col="cell_type", scale_factor=0.28
    )
    np.testing.assert_allclose(
        nnd_sf1.cell_distances.to_numpy(),
        nnd_sf028.cell_distances.to_numpy(),
        rtol=1e-12,
        atol=1e-12,
    )

    # 2. NaN-replicate exclusion: N_Donors == 6 parity across Density, Proportions, Interactions, Neighborhoods
    assert (dens_roi_fb.summary_df["N_Donors"] == 6).all()
    assert (dens_roi_fb.summary_df["N_Samples"] == 12).all()
    assert dens_roi_fb.replicates_df["Image"].nunique() == 14
    assert (
        set(dens_roi_fb.replicates_df.loc[dens_roi_fb.replicates_df["study_id"].isna(), "Image"])
        == {"A_ctrl1_ALL_NM", "B_ctrl2_ALL_NM"}
    )

    dens_grp = compute_cell_density(
        df_abc,
        cell_type_col="cell_type",
        donor_col="study_id",
        group_map=group_map,
        rois=rois,
        fallback_unmatched_samples=True,
    )
    assert (dens_grp.summary_df.groupby("cell_type")["N_Donors"].sum() == 6).all()
    assert ((dens_grp.stats_df["n1"] + dens_grp.stats_df["n2"]) == 6).all()

    prop_all = compute_cell_proportions(df_abc, cell_type_col="cell_type", donor_col="study_id")
    assert (prop_all.summary_df["N_Donors"] == 6).all()
    assert (prop_all.summary_df["N_Samples"] == 12).all()
    assert prop_all.replicates_df["Image"].nunique() == 14
    assert (
        set(prop_all.replicates_df.loc[prop_all.replicates_df["study_id"].isna(), "Image"])
        == {"A_ctrl1_ALL_NM", "B_ctrl2_ALL_NM"}
    )
    prop_grp = compute_cell_proportions(
        df_abc,
        cell_type_col="cell_type",
        donor_col="study_id",
        group_map=group_map,
    )
    assert (prop_grp.summary_df.groupby("cell_type")["N_Donors"].sum() == 6).all()
    assert ((prop_grp.stats_df["n1"] + prop_grp.stats_df["n2"]) == 6).all()

    cozi_abc = run_cozi_interactions(
        df_abc,
        cell_type_col="cell_type",
        donor_col="study_id",
        group_map=group_map,
        n_permutations=120,
        random_state=42,
    )
    assert cozi_abc.metadata["n_donors"] == 6
    assert cozi_abc.replicates_df["Image"].nunique() == 14
    assert (
        set(cozi_abc.replicates_df.loc[cozi_abc.replicates_df["study_id"].isna(), "Image"])
        == {"A_ctrl1_ALL_NM", "B_ctrl2_ALL_NM"}
    )
    assert ((cozi_abc.cohort_stats_df["n1"] + cozi_abc.cohort_stats_df["n2"]) == 6).all()

    df_patients_only = df_abc[df_abc["study_id"].notna()].copy()
    df_patients_only.attrs = dict(df_abc.attrs)
    cozi_no_ctrl = run_cozi_interactions(
        df_patients_only,
        cell_type_col="cell_type",
        donor_col="study_id",
        group_map=group_map,
        n_permutations=120,
        random_state=42,
    )
    assert (
        float(np.nanmax(np.abs(cozi_abc.z_matrix.to_numpy() - cozi_no_ctrl.z_matrix.to_numpy())))
        == 0.0
    )

    cn_abc = run_moving_window_cn(
        df_abc,
        cell_type_col="cell_type",
        window_mode="knn",
        k_neighbors=8,
        cluster_method="leiden",
        resolution=0.6,
        compute_coordination=True,
        coordination_method="cozi",
        n_permutations=100,
        donor_col="study_id",
        group_map=group_map,
        random_state=42,
    )
    assert cn_abc.metadata.get("clustering_fallback") is None
    assert cn_abc.replicates_df["Image"].nunique() == 14
    assert int(cn_abc.replicates_df["study_id"].dropna().nunique()) == 6
    assert (
        set(cn_abc.replicates_df.loc[cn_abc.replicates_df["study_id"].isna(), "Image"])
        == {"A_ctrl1_ALL_NM", "B_ctrl2_ALL_NM"}
    )
    cn_stats = cn_abc.metadata["cohort_stats_df"]
    assert not cn_stats.empty
    assert ((cn_stats["n1"] + cn_stats["n2"]) == 6).all()

    # 3. 100% block-order invariance ([A, B, C] vs [C, B, A]) for Leiden CNs and COZI Z-scores
    cozi_cba = run_cozi_interactions(
        df_cba,
        cell_type_col="cell_type",
        donor_col="study_id",
        group_map=group_map,
        n_permutations=120,
        random_state=42,
    )
    assert list(cozi_abc.z_matrix.index) == list(cozi_cba.z_matrix.index)
    assert (
        float(np.nanmax(np.abs(cozi_abc.z_matrix.to_numpy() - cozi_cba.z_matrix.to_numpy())))
        == 0.0
    )
    pw_abc = cozi_abc.pairwise_df.set_index(["source_type", "target_type"])
    pw_cba = cozi_cba.pairwise_df.set_index(["source_type", "target_type"]).loc[pw_abc.index]
    assert (
        float(
            np.nanmax(
                np.abs(
                    pw_abc["cozi_zscore"].to_numpy(dtype=np.float64)
                    - pw_cba["cozi_zscore"].to_numpy(dtype=np.float64)
                )
            )
        )
        == 0.0
    )

    cn_cba = run_moving_window_cn(
        df_cba,
        cell_type_col="cell_type",
        window_mode="knn",
        k_neighbors=8,
        cluster_method="leiden",
        resolution=0.6,
        compute_coordination=True,
        coordination_method="cozi",
        n_permutations=100,
        donor_col="study_id",
        group_map=group_map,
        random_state=42,
    )
    abc_niche_by_uid = cn_abc.updated_df.set_index("cell_uid")
    cba_niche_by_uid = cn_cba.updated_df.set_index("cell_uid").loc[abc_niche_by_uid.index]
    assert (
        abc_niche_by_uid["Cellular_Neighborhood_ID"].to_numpy()
        == cba_niche_by_uid["Cellular_Neighborhood_ID"].to_numpy()
    ).all()
    assert (
        abc_niche_by_uid["Cellular_Neighborhood"].to_numpy()
        == cba_niche_by_uid["Cellular_Neighborhood"].to_numpy()
    ).all()
    assert cn_abc.inter_cn_coordination is not None
    assert cn_cba.inter_cn_coordination is not None
    assert (
        float(
            np.nanmax(
                np.abs(
                    cn_abc.inter_cn_coordination.to_numpy(dtype=np.float64)
                    - cn_cba.inter_cn_coordination.to_numpy(dtype=np.float64)
                )
            )
        )
        == 0.0
    )


def test_multiblock_umbrella_bayes_prior_and_catchall_routing_reproducibility() -> None:
    """Verify multiblock umbrella hierarchy, Bayes prior calibration, and fold-safe cal_thresh."""
    nan = np.nan
    prior = pd.DataFrame(
        {
            "CD45": [0.0, nan, nan, nan, nan, 1.0],
            "CD3": [0.0, 0.0, 0.0, 1.0, 1.0, 0.0],
            "CD4": [0.0, 0.0, nan, 1.0, 0.0, 0.0],
            "CD20": [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            "CD11c": [0.0, 0.0, nan, 0.0, 0.0, 0.0],
            "CD68": [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            "CK": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        },
        index=pd.Index(
            [
                "Epithelial cells",
                "B cells",
                "Macrophages",
                "CD4+ T cells",
                "Other T cells",
                "Other Immune cells",
            ],
            name="CellTypes",
        ),
    )
    rng = np.random.default_rng(7711)
    rows: List[Dict[str, Any]] = []
    cid = 0
    for blk_idx, blk in enumerate(("Block_A", "Block_B", "Block_C")):
        gain = (1.0, 1.35, 0.85)[blk_idx]
        block_specs = [
            ("Epithelial cells", 220, {"CK": 45.0}),
            ("B cells", 75, {"CD45": 32.0, "CD20": 40.0}),
            ("Macrophages", 55, {"CD45": 10.0, "CD68": 46.0, "CD11c": 30.0}),
            ("CD4+ T cells", 85, {"CD45": 34.0, "CD3": 32.0, "CD4": 26.0}),
            ("Other T cells", 35, {"CD45": 32.0, "CD3": 32.0}),
            ("Other Immune cells", 45, {"CD45": 35.0}),
            ("Unassigned", 120, {}),
        ]
        for gt_lbl, n_cls, hi_map in block_specs:
            for _ in range(n_cls):
                row: Dict[str, Any] = {
                    "cell_id": cid,
                    "file": f"{blk}_Core_{(cid % 2) + 1}",
                    "study_id": f"Patient_{blk_idx + 1}",
                    "voron_x": float((cid % 40) * 24),
                    "voron_y": float((cid // 40) * 24),
                    "GROUP": gt_lbl,
                }
                for mk in prior.columns:
                    base_v = rng.normal(hi_map[mk], 2.5) if mk in hi_map else rng.uniform(0.1, 1.5)
                    row[mk] = float(max(0.05, gain * base_v))
                rows.append(row)
                cid += 1
    df_multi = pd.DataFrame(rows)

    cfg = HITLEnsembleConfig(
        cv_group_col="study_id",
        min_cells_per_type=20,
        min_cells_rare_boost=12,
    )
    # 3 patient groups -> shared fold-safe helper forces Stage 2 to refit thresholds on sub-train
    dummy_cal = pd.DataFrame({"marker": list(prior.columns)})
    assert resolve_stage2_cal_thresh_df(df_multi, dummy_cal, config=cfg) is None
    assert (
        resolve_stage2_cal_thresh_df(
            df_multi[df_multi["study_id"] == "Patient_1"], dummy_cal, config=cfg
        )
        is dummy_cal
    )

    pheno = HITLEnsemblePhenotyper(prior=prior, config=cfg, mode="fast_preset", sample_col="file")
    pheno.fit(df_multi, sample_col="file")
    res = pheno.predict(df_multi, sample_col="file")
    preds = res.labels.to_numpy(dtype=str)
    gt = df_multi["GROUP"].to_numpy(dtype=str)

    assert float((preds[gt == "B cells"] == "B cells").mean()) >= 0.90
    assert float((preds[gt == "CD4+ T cells"] == "CD4+ T cells").mean()) >= 0.90
    assert float((preds[gt == "Macrophages"] == "Macrophages").mean()) >= 0.90
    assert float((preds[gt == "Other Immune cells"] == "Other Immune cells").mean()) >= 0.85
    assert int((preds == "Unassigned").sum()) <= int((gt == "Unassigned").sum()) + 60

    rev_unass = initialize_review_table(
        pheno.stage3_result_.df_pred,
        config=HITLEnsembleConfig(**{**cfg.to_dict(), "unreviewed_low_policy": "unassigned"}),
    )
    low_mask = rev_unass["confidence_level"].astype(str) == "LOW"
    assert (rev_unass.loc[low_mask, "final_phenotype"] == "Unassigned").all()

