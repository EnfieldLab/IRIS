"""Consolidated headless unit and integration tests for iris_phenotyper.hitl_ensemble."""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import LabelEncoder

from iris_phenotyper.base import PhenotypingPredictionResult
from iris_phenotyper.hitl_ensemble import (
    CLASS_WEIGHT_POWER,
    DEFAULT_MODEL_NAMES,
    MAX_CLASS_WEIGHT,
    MIN_SIMILARITY_MARGIN,
    MODEL_NAMES,
    NON_CELLTYPE_LABELS,
    ORDERED_CELL_TYPES,
    HITLEnsembleConfig,
    HITLEnsemblePhenotyper,
    HITLMicroCluster,
    Stage2Result,
    TemperatureCalibrator,
    apply_eb_core_aligner,
    apply_pan_negative_auto_unassign,
    apply_prior_calibrator,
    build_hitl_micro_clusters,
    build_initial_cohort_adata,
    build_prior_from_rules,
    classify_default_channel_roles,
    compute_al_graduation_support,
    compute_prior_similarity_scores,
    detect_available_markers,
    encode_labels,
    ensure_derived_features,
    extract_dataframe_view,
    fit_eb_core_aligner,
    fit_prior_calibrator,
    initialize_review_table,
    load_cohort_adata,
    load_model_bundle,
    load_prior_marker_info,
    predict_ensemble_with_triage,
    prepare_cohort_dataframe,
    run_active_learning_round,
    run_stage1_seed_selection,
    run_stage3_ensemble,
    save_cohort_adata,
    save_model_bundle,
    save_prior_marker_info,
    select_high_confidence_cells,
    train_stage2_models,
)
from iris_phenotyper.hitl_ensemble.stage1_seeds import (
    _fit_2comp_threshold,
    _gmm_midpoint_1d,
    _infer_prior_hierarchy,
    _symmetric_neg_ctrls,
    compute_prior_derived_features,
    is_derived_prior_feature,
)
from iris_phenotyper.hitl_ensemble.stage4_active_learning import (
    _format_marker_signature,
    _prepare_al_corpus,
    build_hitl_expression_clusters,
    format_cell_top2_badge,
    is_nuclear_counterstain_marker,
    select_cluster_focus_markers,
)


class _MockLinearModel:
    """Deterministic lightweight classifier for controlled Stage 3 unit tests."""

    def __init__(self, probs: np.ndarray, preds: Optional[np.ndarray] = None) -> None:
        self._probs = np.asarray(probs, dtype=float)
        self._preds = (
            np.asarray(preds, dtype=int)
            if preds is not None
            else np.argmax(self._probs, axis=1).astype(int)
        )
        self.classes_ = np.arange(self._probs.shape[1], dtype=int)

    def predict_proba(self, X: Any) -> np.ndarray:
        return self._probs[: len(X)]

    def predict(self, X: Any) -> np.ndarray:
        return self._preds[: len(X)]


def _make_standard_prior() -> pd.DataFrame:
    """Build a 4-class x 5-marker hierarchical prior matrix."""
    data = {
        "CD3": [1.0, 1.0, 0.0, 0.0],
        "CD4": [1.0, 0.0, 0.0, 0.0],
        "CD8": [0.0, 1.0, 0.0, 0.0],
        "CD20": [0.0, 0.0, 1.0, 0.0],
        "CK": [0.0, 0.0, 0.0, 1.0],
    }
    return pd.DataFrame(
        data,
        index=pd.Index(
            ["CD4+ T cells", "CD8+ T cells", "B cells", "Epithelial cells"],
            name="CellTypes",
        ),
    )


def _make_multicore_cohort(
    n_per_core: int = 80,
    n_cores: int = 4,
    *,
    dim_core_idx: Optional[int] = None,
    bg_core_idx: Optional[int] = None,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generate a synthetic multi-core cohort with IRIS _mean & regionprops columns."""
    rng = np.random.default_rng(seed)
    prior = _make_standard_prior()
    cell_types = list(prior.index)

    rows: List[Dict[str, Any]] = []
    for c_idx in range(n_cores):
        core_name = f"Core_{c_idx + 1}"
        gain = 0.55 if dim_core_idx is not None and c_idx == dim_core_idx else 1.0
        for obj_num in range(1, n_per_core + 1):
            ct = cell_types[(obj_num - 1) % len(cell_types)]
            sig = prior.loc[ct]
            cd3 = (rng.normal(24.0, 2.5) if sig["CD3"] == 1 else rng.normal(0.5, 0.2)) * gain
            cd4 = (rng.normal(22.0, 2.2) if sig["CD4"] == 1 else rng.normal(0.5, 0.2)) * gain
            cd8 = (rng.normal(22.0, 2.2) if sig["CD8"] == 1 else rng.normal(0.5, 0.2)) * gain
            cd20 = (rng.normal(26.0, 2.5) if sig["CD20"] == 1 else rng.normal(0.5, 0.2)) * gain
            ck = (rng.normal(28.0, 3.0) if sig["CK"] == 1 else rng.normal(0.5, 0.2)) * gain
            if bg_core_idx is not None and c_idx == bg_core_idx:
                cd20 += 4.5

            rows.append(
                {
                    "ObjectNumber": obj_num,
                    "Image": core_name,
                    "Pos_X": float(12.0 + (obj_num % 10) * 18.0 + rng.normal(0, 1.0)),
                    "Pos_Y": float(12.0 + (obj_num // 10) * 18.0 + rng.normal(0, 1.0)),
                    "area": float(rng.uniform(70.0, 140.0)),
                    "perimeter": float(rng.uniform(32.0, 44.0)),
                    "major_axis_length": float(rng.uniform(11.0, 16.0)),
                    "minor_axis_length": float(rng.uniform(7.5, 10.5)),
                    "eccentricity": float(rng.uniform(0.3, 0.75)),
                    "DAPI_mean": float(rng.normal(30.0, 3.0)),
                    "Ki67_mean": float(rng.normal(6.0, 2.0)),
                    "CD3_mean": max(0.05, float(cd3)),
                    "CD4_mean": max(0.05, float(cd4)),
                    "CD8_mean": max(0.05, float(cd8)),
                    "CD20_mean": max(0.05, float(cd20)),
                    "CK_mean": max(0.05, float(ck)),
                    "GROUP": ct,
                }
            )
    return pd.DataFrame(rows), prior


def test_schema_bridge_markers_morphology_prior_and_adata_roundtrip(tmp_path):
    """Verify marker detection, channel roles, morphology, priors, and AnnData round-trip."""
    raw_df = pd.DataFrame(
        {
            "ObjectNumber": [1, 2, 1, 2],
            "Image": ["CoreA", "CoreA", "CoreB", "CoreB"],
            "Pos_X": [10.0, 20.0, 15.0, 25.0],
            "Pos_Y": [12.0, 22.0, 18.0, 28.0],
            "area": [100.0, -5.0, 120.0, np.nan],
            "perimeter": [36.0, 40.0, 42.0, 38.0],
            "major_axis_length": [12.0, 14.0, 15.0, 11.0],
            "minor_axis_length": [10.0, 7.0, 10.0, 10.0],
            "eccentricity": [0.5, 0.8, 0.7, 0.4],
            "DAPI_mean": [30.0, 31.0, 29.0, 32.0],
            "Ki67_mean": [4.0, 1.0, 5.0, 2.0],
            "CD3_mean": [20.0, -2.0, 18.0, 0.5],
            "CD8_mean": [15.0, 0.2, 16.0, 0.3],
            "CD20_mean": [0.4, 22.0, 0.3, 24.0],
            "CD3_nuc_mean": [12.0, 0.1, 10.0, 0.2],
            "CD3_nc_ratio": [0.6, 0.5, 0.55, 0.4],
            "HITL_Ensemble_CellType": ["T", "B", "T", "B"],
            "HITL_Ensemble_CellType_Confidence": [0.95, 0.90, 0.92, 0.88],
            "HITL_Ensemble_CellType_Agreement": [1.0, 0.75, 1.0, 1.0],
            "HITL_Ensemble_CellType_ConfidenceLevel": ["HIGH", "HIGH", "HIGH", "HIGH"],
            "HITL_Ensemble_CellType_TriageReason": ["high_confidence_consensus"] * 4,
            "HITL_Ensemble_CellType_IsLowConf": [False, False, False, False],
            "CD3_nimbus_positivity": [0.9, 0.1, 0.85, 0.05],
        }
    )

    detected = detect_available_markers(raw_df)
    assert detected == ["DAPI", "Ki67", "CD3", "CD8", "CD20"]

    roles = classify_default_channel_roles(detected + ["TRITC", "Cy5", "AF"])
    assert roles["DAPI"] == "technical"
    assert roles["TRITC"] == "technical"
    assert roles["Cy5"] == "technical"
    assert roles["AF"] == "technical"
    assert roles["Ki67"] == "functional_state"
    assert roles["CD3"] == "phenotyping"
    assert roles["CD20"] == "phenotyping"

    df_clean, info = prepare_cohort_dataframe(
        raw_df, markers=["CD3", "CD8", "CD20"], include_morphology=True
    )
    assert df_clean["cell_id"].tolist() == [0, 1, 2, 3]
    assert df_clean["cell_id"].is_unique
    assert df_clean["_source_row_idx"].tolist() == [0, 1, 2, 3]
    assert df_clean["_orig_object_number"].tolist() == [1, 2, 1, 2]
    assert (df_clean["CD3"] >= 0.0).all()
    assert (df_clean["area"] > 0.0).all()
    assert df_clean["sphericity"].between(0.01, 1.0).all()
    assert df_clean["elongation"].between(1.0, 25.0).all()
    assert info["morphology_sources"]["sphericity"].startswith("derived:")
    assert info["morphology_sources"]["elongation"].startswith("derived:")
    assert info["cell_id_regenerated"] is True
    assert info["had_orig_object_number"] is True

    # GatingHierarchyNode prior + <2 rule fallback
    from iris_viewer.widgets.phenotyping.hierarchy import GatingHierarchyNode

    root = GatingHierarchyNode("Root")
    GatingHierarchyNode("CD8+ T cells", parent=root, markers=("CD3_mean", "CD8_mean"))
    GatingHierarchyNode("B cells", parent=root, markers=("CD20",))
    prior_tree = build_prior_from_rules(root, ["CD3", "CD8", "CD20"])
    assert list(prior_tree.index) == ["CD8+ T cells", "B cells"]
    assert prior_tree.loc["CD8+ T cells", "CD3"] == 1.0
    assert prior_tree.loc["CD8+ T cells", "CD20"] == 0.0

    prior_fallback = build_prior_from_rules(
        [{"name": "Only_One", "markers_positive": ["CD3"], "markers_negative": ["CD20"]}],
        ["CD3", "CD8", "CD20"],
    )
    assert len(prior_fallback) >= 2
    assert "Only_One" in prior_fallback.index
    assert np.isnan(prior_fallback.loc["Only_One", "CD8"])

    # .xlsx and .csv prior round-trips
    xlsx_p = save_prior_marker_info(prior_fallback, tmp_path / "prior.xlsx")
    csv_p = save_prior_marker_info(prior_fallback, tmp_path / "prior.csv")
    loaded_xlsx = load_prior_marker_info(xlsx_p)
    loaded_csv = load_prior_marker_info(csv_p)
    pd.testing.assert_frame_equal(loaded_xlsx, prior_fallback)
    pd.testing.assert_frame_equal(loaded_csv, prior_fallback)

    # AnnData build -> save -> load -> extract_dataframe_view round-trip
    adata = build_initial_cohort_adata(
        df_clean,
        phenotyping_markers=["CD3", "CD8", "CD20"],
        prior=prior_tree,
    )
    adata.obs["review_status"] = ["reviewed", "pending", "not_required", "not_required"]
    adata.obs["human_label"] = ["CD8+ T cells", "", "", ""]
    adata.obs["reviewed_round"] = [1, -1, -1, -1]
    h5_path = save_cohort_adata(adata, tmp_path / "cohort.h5ad")
    adata_rt = load_cohort_adata(h5_path)
    df_view = extract_dataframe_view(adata_rt, include_morphology=True)
    assert list(df_view["cell_id"]) == [0, 1, 2, 3]
    assert list(df_view["_orig_object_number"]) == [1, 2, 1, 2]
    assert list(df_view["_source_row_idx"]) == [0, 1, 2, 3]
    assert list(df_view["review_status"]) == ["reviewed", "pending", "not_required", "not_required"]
    assert list(df_view["human_label"])[0] == "CD8+ T cells"
    assert {"CD3", "CD8", "CD20", "area", "sphericity", "elongation"}.issubset(df_view.columns)




def test_stage1_calibration_eb_alignment_and_seed_selection():
    """Verify two-regime calibration, parent hierarchy, multi-core EB, and fallbacks."""
    df_raw, prior = _make_multicore_cohort(
        n_per_core=80, n_cores=4, dim_core_idx=1, bg_core_idx=2, seed=42
    )
    df_clean, _ = prepare_cohort_dataframe(df_raw, markers=list(prior.columns))

    cal_ref = fit_prior_calibrator(df_clean, prior)
    assert set(cal_ref["tau_z"].keys()) == set(prior.columns)
    assert set(cal_ref["excl_z"].keys()) == set(prior.columns)
    assert set(cal_ref["scale_z"].keys()) == set(prior.columns)
    assert cal_ref["parents"]["CD4"] == ["CD3"]
    assert cal_ref["parents"]["CD8"] == ["CD3"]

    cal_res = apply_prior_calibrator(df_clean, cal_ref)
    assert np.all((cal_res["act_pos"].to_numpy() >= -1.0) & (cal_res["act_pos"].to_numpy() <= 1.0))
    assert np.all(cal_res["act_neg_excess"].to_numpy() >= 0.0)
    assert np.all((cal_res["prob_pos"].to_numpy() > 0.0) & (cal_res["prob_pos"].to_numpy() < 1.0))

    # Multi-core EB alignment
    eb_aligner = fit_eb_core_aligner(df_clean, prior, cal_ref=cal_ref)
    df_eb, eb_diag = apply_eb_core_aligner(df_clean, eb_aligner)
    assert len(eb_diag) == 4
    core2_gain = float(eb_diag.loc[eb_diag["file"] == "Core_2", "gain"].iloc[0])
    assert core2_gain > 1.0

    # Single-FOV + degenerate coordinate fallback
    df_single = df_clean[df_clean["file"] == "Core_1"].copy()
    df_single["voron_x"] = 0.0
    df_single["voron_y"] = 0.0
    s_aligner = fit_eb_core_aligner(df_single, prior)
    df_single_eb, diag_single = apply_eb_core_aligner(df_single, s_aligner)
    assert len(diag_single) == 1
    assert len(df_single_eb) == len(df_single)

    # Disabled EB alignment via run_stage1_seed_selection
    cfg = HITLEnsembleConfig(min_cells_per_type=30, enable_eb_alignment=False)
    s1_no_eb = run_stage1_seed_selection(
        df_raw, prior, config=cfg, enable_eb_alignment=False, build_adata=False
    )
    assert s1_no_eb.eb_aligner is None
    assert s1_no_eb.eb_diag_df.empty
    assert s1_no_eb.summary["eb_enabled"] is False
    assert s1_no_eb.summary["n_classes_seeded"] == 4

    # Scores & conflict-gated stratified seed selection (including duplicate-intensity ties)
    scores_df, valid_df = compute_prior_similarity_scores(cal_res, prior)
    assert scores_df.shape == (len(df_clean), len(prior))
    assert valid_df.to_numpy().dtype == bool
    hc_labels, margin, best_type, best_valid = select_high_confidence_cells(
        scores_df, valid_df, prior, cal_result=cal_res, min_cells=25
    )
    assert hc_labels.notna().sum() >= 80
    assert len(margin) == len(df_clean)
    assert len(best_type) == len(df_clean)
    assert best_valid.dtype == bool

    # Constant-intensity fallback inside stratified seed selection (duplicates='drop'/nlargest)
    cal_tied = apply_prior_calibrator(df_clean, cal_ref)
    cal_tied["Z"].loc[:, :] = 3.0
    hc_tied, _, _, _ = select_high_confidence_cells(
        scores_df, valid_df, prior, cal_result=cal_tied, min_cells=25
    )
    assert hc_tied.notna().sum() >= 80




@pytest.mark.slow_regression
def test_stage2_all_learners_fast_optuna_bundle_and_adapter(tmp_path):
    """Verify all 4 models in fast_preset + optuna(2), calibration, IO, and adapter."""
    df_raw, prior = _make_multicore_cohort(n_per_core=70, n_cores=4, seed=99)
    cfg_fast = HITLEnsembleConfig(min_cells_per_type=25)
    s1 = run_stage1_seed_selection(df_raw, prior, config=cfg_fast, build_adata=False)
    hc_df = s1.df_eb[s1.df_eb["is_high_confidence"]].copy()

    # Fast preset across all 4 learners
    s2_fast = train_stage2_models(
        hc_df,
        prior=prior,
        df_full=s1.df_clean,
        markers=s1.phenotyping_markers,
        model_names=MODEL_NAMES,
        mode="fast_preset",
        run_outer_cv=False,
        config=cfg_fast,
    )
    assert isinstance(s2_fast, Stage2Result)
    assert list(s2_fast.models.keys()) == list(MODEL_NAMES)
    for mname in MODEL_NAMES:
        cal_mdl = s2_fast.models[mname]
        assert isinstance(cal_mdl, TemperatureCalibrator)
        assert 0.05 <= cal_mdl.temperature_ <= 10.0
        probs = cal_mdl.predict_proba(hc_df[s2_fast.feature_names_map[mname]].head(10))
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-6)

    # Optuna mode (n_trials=2 for speed) across all 4 learners
    cfg_opt = HITLEnsembleConfig(min_cells_per_type=25, optuna_n_trials=2)
    s2_opt = train_stage2_models(
        hc_df,
        prior=prior,
        df_full=s1.df_clean,
        markers=s1.phenotyping_markers,
        model_names=MODEL_NAMES,
        mode="optuna",
        run_outer_cv=False,
        config=cfg_opt,
    )
    assert list(s2_opt.models.keys()) == list(MODEL_NAMES)
    assert set(s2_opt.search_df["Search Method"]) == {"Bayesian (Optuna TPE)"}

    # Bundle save / load round-trip
    bundle_dir = save_model_bundle(s2_fast, tmp_path / "hitl_bundle")
    s2_loaded = load_model_bundle(bundle_dir)
    assert list(s2_loaded.models.keys()) == list(MODEL_NAMES)
    X_chk = hc_df[s2_fast.feature_names].head(12)
    for mname in MODEL_NAMES:
        np.testing.assert_allclose(
            s2_loaded.models[mname].predict_proba(X_chk),
            s2_fast.models[mname].predict_proba(X_chk),
            atol=1e-6,
        )

    # Lazy top-level export without eager torch / napari
    cmd = (
        "import sys; sys.modules['napari'] = None; "
        "import iris_phenotyper; "
        "assert 'torch' not in sys.modules; "
        "from iris_phenotyper import HITLEnsemblePhenotyper; "
        "assert HITLEnsemblePhenotyper.__name__ == 'HITLEnsemblePhenotyper'; "
        "print('HITL_LAZY_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", cmd], capture_output=True, text=True, check=True)
    assert "HITL_LAZY_OK" in proc.stdout

    # Wave 1 defaults contract: Optuna + DEFAULT_MODEL_NAMES=("xgboost", "catboost")
    default_cfg = HITLEnsembleConfig()
    assert DEFAULT_MODEL_NAMES == ("xgboost", "catboost")
    assert default_cfg.model_names == DEFAULT_MODEL_NAMES
    assert HITLEnsemblePhenotyper().get_default_params()["mode"] == "optuna"
    assert tuple(HITLEnsemblePhenotyper().get_default_params()["model_names"]) == DEFAULT_MODEL_NAMES
    assert callable(ensure_derived_features)
    assert len(ORDERED_CELL_TYPES) == 12

    # HITLEnsemblePhenotyper fast_preset contract
    adapter = HITLEnsemblePhenotyper(prior=prior, mode="fast_preset", min_cells_per_type=25)
    assert adapter.is_available() is True
    assert adapter.get_default_params()["mode"] == "fast_preset"
    adapter.fit(df_raw, prior=prior)
    pred_res = adapter.predict(df_raw)
    assert isinstance(pred_res, PhenotypingPredictionResult)
    pred_res.validate()
    df_p = adapter.stage3_result_.df_pred
    np.testing.assert_array_equal(
        pred_res.is_novel.to_numpy(),
        (df_p["confidence_level"].astype(str) == "LOW").to_numpy(),
    )

    # Empty DataFrame prediction contract
    empty_res = adapter.predict(df_raw.iloc[:0])
    empty_res.validate()
    assert len(empty_res.labels) == 0

    saved_dir = adapter.save(tmp_path / "adapter_bundle")
    reloaded = HITLEnsemblePhenotyper.from_model_dir(saved_dir, prior=prior)
    pred_reloaded = reloaded.predict(df_raw.head(20))
    pred_reloaded.validate()
    assert len(pred_reloaded.labels) == 20


@pytest.mark.slow_regression
def test_real_artifacts_legacy_temperature_calibrator_and_stage3_compat(repo_root: Path):
    """Verify legacy model_utils.TemperatureCalibrator unpickles and runs Stage 3."""
    legacy_root = Path(
        os.environ.get("IRIS_LEGACY_ARTIFACTS_DIR")
        or (repo_root.parent / "cellphenotyping" / "IRIS")
    )
    models_dir = legacy_root / "outputs" / "models"
    prior_path = legacy_root / "data" / "prior_marker_info.xlsx"
    cohort_path = legacy_root / "outputs" / "results" / "iris_cohort.h5ad"
    if not (models_dir.exists() and prior_path.exists()):
        pytest.skip("External cellphenotyping artifacts not available on this machine.")

    prior = load_prior_marker_info(prior_path)
    assert prior.shape == (13, 13)

    s2_res = load_model_bundle(models_dir)
    assert set(s2_res.models.keys()) == set(MODEL_NAMES)
    for mname in MODEL_NAMES:
        assert isinstance(s2_res.models[mname], TemperatureCalibrator)

    if cohort_path.exists():
        backed = ad.read_h5ad(cohort_path, backed="r")
        try:
            sub = backed[:200].to_memory()
        finally:
            backed.file.close()
        df_eval = extract_dataframe_view(sub, layer="eb_aligned", include_morphology=True)
    else:
        rng = np.random.default_rng(7)
        data = {f: rng.uniform(0.5, 25.0, size=100) for f in s2_res.feature_names}
        data["cell_id"] = np.arange(100)
        data["file"] = ["Core_1"] * 100
        df_eval = pd.DataFrame(data)

    cal_ref = fit_prior_calibrator(df_eval, prior)
    s3_res = run_stage3_ensemble(
        df_eval,
        s2_res,
        cal_thresh_df=cal_ref["calibration_df"],
        prior=prior,
        compute_evaluations=False,
    )
    assert len(s3_res.df_pred) == len(df_eval)
    assert set(s3_res.ensemble_weights.keys()) == set(MODEL_NAMES)
    assert s3_res.pairwise_agreement.shape == (4, 4)




def test_stage3_ensemble_zero_vote_guard_all_triage_flags_and_locks():
    """Verify opinion pooling, zero-vote guard, all 6 triage flags, and review locks."""
    prior = pd.DataFrame(
        {
            "CD3": [1.0, 0.0, 0.0],
            "CD20": [0.0, 1.0, 0.0],
            "CK": [0.0, 0.0, 1.0],
        },
        index=pd.Index(["T cells", "B cells", "Tumor"], name="CellTypes"),
    )
    cal_df = pd.DataFrame(
        {
            "marker": ["CD3", "CD20", "CK"],
            "final_pos_threshold_z": [2.0, 2.0, 2.0],
            "soft_excl_anchor_z": [2.1, 2.1, 2.1],
            "scale_z": [0.5, 0.5, 0.5],
            "cofactor": [1.0, 1.0, 1.0],
        }
    )

    # 8 crafted cells:
    # 0: clean T cell (HIGH)
    # 1: zero-vote guard + model_disagreement + ambiguous_boundary_tie
    # 2: pan_negative_or_artefact
    # 3: lineage_conflict_coexpression (CD3 high & CD20 high when predicted T cells)
    # 4: subthreshold_weak_support (CD3 slightly below tau_z so prob_pos < 0.40)
    # 5: low_probability (max prob < 0.50 -> Unassigned)
    # 6: HUMAN_VERIFIED lock (even though marker profile is pan-negative)
    # 7: VERIFIED_UNASSIGNED lock (even though marker profile is clean Tumor)
    df = pd.DataFrame(
        {
            "cell_id": [100, 101, 102, 103, 104, 105, 106, 107],
            "CD3": [
                np.sinh(3.2),
                np.sinh(3.0),
                0.1,
                np.sinh(3.2),
                np.sinh(1.5),
                np.sinh(3.0),
                0.1,
                0.2,
            ],
            "CD20": [0.2, 0.2, 0.1, np.sinh(3.2), 0.2, 0.2, 0.1, 0.2],
            "CK": [0.2, 0.2, 0.1, 0.2, 0.2, 0.2, 0.1, np.sinh(3.2)],
        }
    )

    n = len(df)
    p_m1 = np.tile([0.92, 0.04, 0.04], (n, 1))
    p_m2 = np.tile([0.92, 0.04, 0.04], (n, 1))
    p_m3 = np.tile([0.92, 0.04, 0.04], (n, 1))
    p_m4 = np.tile([0.92, 0.04, 0.04], (n, 1))

    # Row 1: zero-vote guard! M1/M2 vote 0 (0.52, 0.02, 0.46), M3/M4 vote 1 (0.02, 0.52, 0.46)
    # Mean prob = [0.27, 0.27, 0.46] -> raw argmax=2 has 0 votes; guard selects voted class!
    p_m1[1], p_m2[1] = [0.52, 0.02, 0.46], [0.52, 0.02, 0.46]
    p_m3[1], p_m4[1] = [0.02, 0.52, 0.46], [0.02, 0.52, 0.46]

    # Row 5: low_probability (<0.50) even with 100% hard-vote consensus on class 0
    for arr in (p_m1, p_m2, p_m3, p_m4):
        arr[5] = [0.40, 0.30, 0.30]
        arr[7] = [0.04, 0.04, 0.92]

    # Make m4 slightly disagree on row 0? Keep row 0 unanimous for clean HIGH check;
    # create disagreement on row 5? No, test model_disagreement on row 1 (50% agreement).
    # Give m3 slightly different probs on row 4? Actually make m4 predict class 1 on row 5?
    # Keep row 5 unanimous [0.40, 0.30, 0.30] so it hits low_probability + ambiguous_boundary_tie.
    le = LabelEncoder()
    le.classes_ = np.array(["T cells", "B cells", "Tumor"], dtype=object)

    models = {
        "m1": _MockLinearModel(p_m1),
        "m2": _MockLinearModel(p_m2),
        "m3": _MockLinearModel(p_m3),
        "m4": _MockLinearModel(p_m4),
    }
    les = {k: le for k in models}
    fmap = {k: ["CD3", "CD20", "CK"] for k in models}
    quals = {"m1": 1.0, "m2": 0.9, "m3": 0.85, "m4": 0.85}

    al_support = {
        "verified_human_map": {106: "B cells"},
        "verified_unassigned_ids": {107},
    }
    df_out, _, _ = predict_ensemble_with_triage(
        df,
        models,
        les,
        fmap,
        cal_thresh_df=cal_df,
        prior=prior,
        model_qualities=quals,
        al_support=al_support,
    )

    weights = df_out.attrs["ensemble_weights"]
    assert sum(weights.values()) == pytest.approx(1.0)
    assert df_out.loc[0, "confidence_level"] == "HIGH"
    assert df_out.loc[0, "triage_flags"] == "none"

    # Zero-vote guard: row 1 candidate_label must NOT be "Tumor" (0 hard votes)
    assert df_out.loc[1, "candidate_label"] in ("T cells", "B cells")
    assert "model_disagreement" in df_out.loc[1, "triage_flags"]
    assert "ambiguous_boundary_tie" in df_out.loc[1, "triage_flags"]
    assert "low_probability" in df_out.loc[1, "triage_flags"]

    # Remaining triage flags
    assert "pan_negative_or_artefact" in df_out.loc[2, "triage_flags"]
    assert df_out.loc[2, "ensemble_label"] == "Unassigned"
    assert "lineage_conflict_coexpression" in df_out.loc[3, "triage_flags"]
    assert "CD20" in df_out.loc[3, "conflict_markers"]
    assert "subthreshold_weak_support" in df_out.loc[4, "triage_flags"]
    assert "low_probability" in df_out.loc[5, "triage_flags"]
    assert df_out.loc[5, "ensemble_label"] == "Unassigned"

    # Expert locks
    assert df_out.loc[6, "confidence_level"] == "HUMAN_VERIFIED"
    assert df_out.loc[6, "ensemble_label"] == "B cells"
    assert df_out.loc[6, "triage_flags"] == "none"
    assert df_out.loc[7, "confidence_level"] == "VERIFIED_UNASSIGNED"
    assert df_out.loc[7, "ensemble_label"] == "Unassigned"
    assert df_out.loc[7, "triage_flags"] == "none"


@pytest.mark.slow_regression
def test_stage4_graduation_decay_novel_class_and_dry_run(tmp_path):
    """Verify boundary-tie decay, dim-class decay, Novel_APC_Subset, and dry_run."""
    # 1. Pairwise boundary-tie graduation decay + dim-class decay
    prior_4 = _make_standard_prior()
    cal_df = pd.DataFrame(
        {
            "marker": ["CD3", "CD4", "CD8", "CD20", "CK"],
            "final_pos_threshold_z": [2.0, 2.0, 2.0, 2.0, 2.0],
            "soft_excl_anchor_z": [2.2, 2.2, 2.2, 2.2, 2.2],
            "scale_z": [0.5, 0.5, 0.5, 0.5, 0.5],
            "cofactor": [1.0, 1.0, 1.0, 1.0, 1.0],
        }
    )

    # Craft cells where CD4+ vs CD8+ T cells have a tiny positive similarity margin (~0.04)
    # and B cells vs Epithelial cells also have the same tiny similarity margin (~0.04).
    n_pair_rev = 30
    pair_rows = []
    for cid in range(1, n_pair_rev + 1):
        pair_rows.append(
            {
                "cell_id": cid,
                "CD3": np.sinh(3.0),
                "CD4": np.sinh(2.6),
                "CD8": np.sinh(2.5),
                "CD20": 0.1,
                "CK": 0.1,
                "review_status": "reviewed",
                "human_label": "CD4+ T cells",
            }
        )
    # Unreviewed test cells: one in taught pair (CD4/CD8), one in untaught pair (B/Epi)
    test_t_cid = 9001
    test_b_cid = 9002
    test_dim_cid = 9003
    n_dim_rev = 25
    dim_rows = []
    for offset in range(n_dim_rev):
        dim_rows.append(
            {
                "cell_id": 5000 + offset,
                "CD3": np.sinh(3.0),
                "CD4": np.sinh(1.80),  # below tau_z=2.0 -> prob_pos ~ 0.27 < 0.40
                "CD8": 0.1,
                "CD20": 0.1,
                "CK": 0.1,
                "review_status": "reviewed",
                "human_label": "CD4+ T cells",
            }
        )

    eval_rows = [
        {
            "cell_id": test_t_cid,
            "CD3": np.sinh(3.0),
            "CD4": np.sinh(2.55),
            "CD8": np.sinh(2.50),
            "CD20": 0.1,
            "CK": 0.1,
            "review_status": "pending",
            "human_label": "",
        },
        {
            "cell_id": test_b_cid,
            "CD3": 0.1,
            "CD4": 0.1,
            "CD8": 0.1,
            "CD20": np.sinh(2.55),
            "CK": np.sinh(2.50),
            "review_status": "pending",
            "human_label": "",
        },
        {
            "cell_id": test_dim_cid,
            "CD3": np.sinh(3.0),
            "CD4": np.sinh(1.80),
            "CD8": 0.1,
            "CD20": 0.1,
            "CK": 0.1,
            "review_status": "pending",
            "human_label": "",
        },
    ]
    full_eb = pd.DataFrame(pair_rows + dim_rows + eval_rows)
    reviewed_df = full_eb[full_eb["review_status"] == "reviewed"].copy()

    al_sup = compute_al_graduation_support(reviewed_df, full_eb, cal_df, prior_4)
    taught_pair = frozenset({"CD4+ T cells", "CD8+ T cells"})
    untaught_pair = frozenset({"B cells", "Epithelial cells"})
    assert al_sup["pair_counts"].get(taught_pair, 0.0) >= 30.0
    assert al_sup["pair_counts"].get(untaught_pair, 0.0) == 0.0
    assert al_sup["dim_class_counts"].get("CD4+ T cells", 0) == n_dim_rev

    # Evaluate the 3 unreviewed probe cells with and without AL graduation support
    eval_df = pd.DataFrame(eval_rows)
    le4 = LabelEncoder()
    le4.classes_ = np.array(list(prior_4.index), dtype=object)
    probe_probs = np.array(
        [
            [0.92, 0.04, 0.02, 0.02],  # CD4+ T cells
            [0.02, 0.02, 0.92, 0.04],  # B cells
            [0.92, 0.04, 0.02, 0.02],  # Dim CD4+ T cells
        ],
        dtype=float,
    )
    mock_models = {f"m{i}": _MockLinearModel(probe_probs) for i in range(4)}
    les4 = {k: le4 for k in mock_models}
    fmap4 = {k: list(prior_4.columns) for k in mock_models}

    # Verify prior_sim_margin is below MIN_SIMILARITY_MARGIN for both boundary cells
    cal_eval = apply_prior_calibrator(
        eval_df,
        {
            "markers": list(prior_4.columns),
            "cofactor": 1.0,
            "tau_z": dict(zip(cal_df["marker"], cal_df["final_pos_threshold_z"])),
            "excl_z": dict(zip(cal_df["marker"], cal_df["soft_excl_anchor_z"])),
            "scale_z": dict(zip(cal_df["marker"], cal_df["scale_z"])),
            "calibration_df": cal_df,
        },
    )
    p_scores, _ = compute_prior_similarity_scores(cal_eval, prior_4)
    margins_probe = np.partition(p_scores.to_numpy(), -2, axis=1)
    m_vals = margins_probe[:, -1] - margins_probe[:, -2]
    assert 0.01 < m_vals[0] < MIN_SIMILARITY_MARGIN
    assert 0.01 < m_vals[1] < MIN_SIMILARITY_MARGIN

    base_pred, _, _ = predict_ensemble_with_triage(
        eval_df, mock_models, les4, fmap4, cal_thresh_df=cal_df, prior=prior_4
    )
    assert "ambiguous_boundary_tie" in base_pred.loc[0, "triage_flags"]
    assert "ambiguous_boundary_tie" in base_pred.loc[1, "triage_flags"]
    assert "subthreshold_weak_support" in base_pred.loc[2, "triage_flags"]

    grad_pred, _, _ = predict_ensemble_with_triage(
        eval_df,
        mock_models,
        les4,
        fmap4,
        cal_thresh_df=cal_df,
        prior=prior_4,
        al_support=al_sup,
    )
    # Taught pair graduated to HIGH; untaught pair remains flagged; dim CD4+ graduated
    assert "ambiguous_boundary_tie" not in grad_pred.loc[0, "triage_flags"]
    assert grad_pred.loc[0, "confidence_level"] == "HIGH"
    assert "ambiguous_boundary_tie" in grad_pred.loc[1, "triage_flags"]
    assert grad_pred.loc[1, "confidence_level"] == "LOW"
    assert "subthreshold_weak_support" not in grad_pred.loc[2, "triage_flags"]
    assert grad_pred.loc[2, "confidence_level"] == "HIGH"

    # 2. Full Stage 4 Active Learning: Novel_APC_Subset + dry_run=True vs dry_run=False
    df_raw, prior = _make_multicore_cohort(n_per_core=70, n_cores=4, seed=123)
    cfg = HITLEnsembleConfig(min_cells_per_type=25)
    s1 = run_stage1_seed_selection(df_raw, prior, config=cfg, build_adata=True)
    hc_df = s1.df_eb[s1.df_eb["is_high_confidence"]].copy()
    s2 = train_stage2_models(
        hc_df,
        prior=prior,
        df_full=s1.df_clean,
        markers=s1.phenotyping_markers,
        mode="fast_preset",
        run_outer_cv=False,
        config=cfg,
    )
    base_corpus = hc_df.copy()
    base_corpus["label_source"] = "stage1_seed"
    base_corpus["sample_weight"] = 1.0

    non_seed_ids = s1.df_eb.loc[~s1.df_eb["is_high_confidence"], "cell_id"].iloc[:14].tolist()
    if len(non_seed_ids) < 14:
        non_seed_ids = s1.df_eb["cell_id"].iloc[:14].tolist()

    rev_novel = pd.DataFrame(
        {
            "cell_id": non_seed_ids,
            "review_status": ["reviewed"] * len(non_seed_ids),
            "human_label": ["Novel_APC_Subset"] * 10 + ["Unassigned"] * 4,
        }
    )

    dry_bundle = tmp_path / "dry_bundle"
    dry_h5ad = tmp_path / "dry.h5ad"
    dry_csv = tmp_path / "dry_conv.csv"
    al_dry = run_active_learning_round(
        base_corpus,
        rev_novel,
        s1.df_eb,
        s1.cal_thresh_df,
        prior,
        s2,
        config=cfg,
        dry_run=True,
        adata=s1.adata,
        model_save_dir=dry_bundle,
        adata_save_path=dry_h5ad,
        convergence_csv_path=dry_csv,
        scores_df=s1.scores_df,
    )
    assert al_dry.dry_run is True
    assert "Novel_APC_Subset" in al_dry.new_classes
    assert not dry_bundle.exists()
    assert not dry_h5ad.exists()
    assert not dry_csv.exists()

    live_bundle = tmp_path / "live_bundle"
    live_h5ad = tmp_path / "live.h5ad"
    live_csv = tmp_path / "live_conv.csv"
    al_live = run_active_learning_round(
        base_corpus,
        rev_novel,
        s1.df_eb,
        s1.cal_thresh_df,
        prior,
        s2,
        config=cfg,
        dry_run=False,
        adata=s1.adata,
        model_save_dir=live_bundle,
        adata_save_path=live_h5ad,
        convergence_csv_path=live_csv,
        scores_df=s1.scores_df,
    )
    assert al_live.dry_run is False
    assert al_live.round_num == 1
    assert "Novel_APC_Subset" in al_live.stage2_res.class_names
    assert "Novel_APC_Subset" in al_live.stage3_res.class_names
    assert live_bundle.is_dir()
    assert live_h5ad.is_file()
    assert live_csv.is_file()
    assert int((al_live.stage3_res.df_pred["confidence_level"] == "HUMAN_VERIFIED").sum()) == 10
    assert (
        int((al_live.stage3_res.df_pred["confidence_level"] == "VERIFIED_UNASSIGNED").sum()) == 4
    )

    # Verify Stage2Result template preserved immutability on adapter dry_run vs live
    adapter = HITLEnsemblePhenotyper(prior=prior, mode="fast_preset", min_cells_per_type=25)
    adapter.fit(df_raw, prior=prior)
    dry_res = adapter.run_active_learning(rev_novel, dry_run=True)
    assert dry_res.dry_run is True
    assert "Novel_APC_Subset" not in adapter.stage2_result_.class_names
    live_res = adapter.run_active_learning(rev_novel, dry_run=False)
    assert live_res.dry_run is False
    assert "Novel_APC_Subset" in adapter.stage2_result_.class_names
    assert len(adapter.convergence_df_) == 1


def test_stage3_triage_relief_pan_neg_toggle_and_microcluster_compression():
    """Verify 4 triage categories, unanimous relief, pan-neg toggle, and batch cluster click."""
    cal_df = pd.DataFrame(
        {
            "marker": ["CD3", "CD4", "CD20"],
            "final_pos_threshold_z": [2.0, 2.0, 2.0],
            "soft_excl_anchor_z": [2.1, 2.1, 2.1],
            "scale_z": [0.5, 0.5, 0.5],
            "cofactor": [1.0, 1.0, 1.0],
        }
    )

    # Row 0: Ensemble Disagreement (split 2 vs 2)
    # Row 1: Borderline / Subtype Tie (unanimous pred 0, narrow top2 prob margin 0.10 < 0.20)
    # Row 2: Co-Expression Conflict (T_Alpha with high CD20)
    # Row 3: Pan-Negative Unstained (all markers near 0)
    # Row 4: Unanimous 4/4 high-prob T_Alpha where CD3 & CD4 match T_Alpha and T_Beta closely
    #        (tests unanimous_prior_tie_relief=False vs True!)
    df_probe = pd.DataFrame(
        {
            "cell_id": [1, 2, 3, 4, 5],
            "CD3": [np.sinh(3.0), np.sinh(3.0), np.sinh(3.0), 0.1, np.sinh(2.8)],
            "CD4": [np.sinh(3.0), np.sinh(3.0), np.sinh(3.0), 0.1, np.sinh(2.8)],
            "CD20": [0.1, 0.1, np.sinh(3.2), 0.1, 0.1],
        }
    )
    p1 = np.array(
        [
            [0.60, 0.35, 0.05],
            [0.54, 0.44, 0.02],
            [0.92, 0.04, 0.04],
            [0.90, 0.05, 0.05],
            [0.92, 0.04, 0.04],
        ]
    )
    p2 = p1.copy()
    p3 = p1.copy()
    p4 = p1.copy()
    p3[0] = [0.35, 0.60, 0.05]
    p4[0] = [0.35, 0.60, 0.05]

    le = LabelEncoder()
    le.classes_ = np.array(["T_Alpha", "T_Beta", "B cells"], dtype=object)
    models = {
        "xgboost": _MockLinearModel(p1),
        "catboost": _MockLinearModel(p2),
        "lightgbm": _MockLinearModel(p3),
        "random_forest": _MockLinearModel(p4),
    }
    les = {k: le for k in models}
    fmap = {k: ["CD3", "CD4", "CD20"] for k in models}

    # With unanimous_prior_tie_relief=False, row 4 has prior tie between T_Alpha & T_Beta
    # Create exact prior tie between two identical-similarity classes via T_Beta having CD3=1,CD4=1
    prior_tie_df = pd.DataFrame(
        {
            "CD3": [1.0, 1.0, 0.0],
            "CD4": [1.0, 1.0, 0.0],
            "CD20": [0.0, 0.0, 1.0],
        },
        index=pd.Index(["T_Alpha", "T_Beta", "B cells"], name="CellTypes"),
    )

    df_no_relief, _, _ = predict_ensemble_with_triage(
        df_probe,
        models,
        les,
        fmap,
        cal_thresh_df=cal_df,
        prior=prior_tie_df,
        unanimous_prior_tie_relief=False,
    )
    assert df_no_relief.loc[0, "triage_category"] == "Ensemble Disagreement"
    assert df_no_relief.loc[1, "triage_category"] == "Borderline / Subtype Tie"
    assert df_no_relief.loc[2, "triage_category"] == "Co-Expression Conflict"
    assert df_no_relief.loc[3, "triage_category"] == "Pan-Negative Unstained"
    assert df_no_relief.loc[4, "confidence_level"] == "LOW"
    assert "ambiguous_boundary_tie" in df_no_relief.loc[4, "triage_flags"]

    df_relief, _, _ = predict_ensemble_with_triage(
        df_probe,
        models,
        les,
        fmap,
        cal_thresh_df=cal_df,
        prior=prior_tie_df,
        unanimous_prior_tie_relief=True,
    )
    assert df_relief.loc[4, "confidence_level"] == "HIGH"
    assert df_relief.loc[4, "triage_flags"] == "none"
    assert df_relief.loc[4, "triage_category"] == "High-Confidence Consensus"

    # auto_assign_pan_negative & reversible apply_pan_negative_auto_unassign toggle
    rev_auto = initialize_review_table(df_relief, auto_assign_pan_negative=True)
    assert rev_auto.loc[3, "review_status"] == "auto_unassigned"
    assert rev_auto.loc[3, "final_phenotype"] == "Unassigned"
    assert rev_auto.loc[0, "review_status"] == "pending"

    rev_restored = apply_pan_negative_auto_unassign(rev_auto, enabled=False)
    assert rev_restored.loc[3, "review_status"] == "pending"
    rev_re_auto = apply_pan_negative_auto_unassign(rev_restored, enabled=True)
    assert rev_re_auto.loc[3, "review_status"] == "auto_unassigned"

    # Micro-cluster compression on 60 synthetic LOW cells
    rng = np.random.default_rng(19)
    n_low = 60
    cats = [
        "Ensemble Disagreement",
        "Borderline / Subtype Tie",
        "Co-Expression Conflict",
        "Pan-Negative Unstained",
    ]
    cands = ["CD4+ T cells", "CD8+ T cells", "B cells", "Epithelial cells"]
    df_low = pd.DataFrame(
        {
            "cell_id": np.arange(1, n_low + 1),
            "file": [f"Sample_{(i % 3) + 1}" for i in range(n_low)],
            "voron_x": rng.uniform(10.0, 50.0, n_low),
            "voron_y": rng.uniform(10.0, 50.0, n_low),
            "CD3": rng.uniform(1.0, 25.0, n_low),
            "CD4": rng.uniform(1.0, 20.0, n_low),
            "CD20": rng.uniform(0.5, 22.0, n_low),
            "CK": rng.uniform(0.5, 22.0, n_low),
            "confidence_level": ["LOW"] * n_low,
            "review_status": ["pending"] * n_low,
            "triage_category": [cats[i % len(cats)] for i in range(n_low)],
            "candidate_label": [cands[i % len(cands)] for i in range(n_low)],
            "top2_candidates": [
                f"{cands[i % len(cands)]} (52.0%), {cands[(i + 1) % len(cands)]} (42.0%)"
                for i in range(n_low)
            ],
            "ensemble_label": [cands[i % len(cands)] for i in range(n_low)],
            "ensemble_confidence": rng.uniform(0.45, 0.72, n_low),
            "ensemble_agreement": rng.choice([0.50, 0.75], n_low),
            "top2_prob_margin": rng.uniform(0.05, 0.18, n_low),
            "max_conflict_score": rng.uniform(0.1, 1.8, n_low),
        }
    )
    clusters = build_hitl_micro_clusters(
        df_low,
        ["CD3", "CD4", "CD20", "CK"],
        target_total_clusters=16,
        n_prototypes=8,
        status_filter="pending",
    )
    assert 4 <= len(clusters) <= 16
    assert sum(mc.n_cells for mc in clusters) == n_low
    for mc in clusters:
        assert isinstance(mc, HITLMicroCluster)
        assert 1 <= len(mc.prototype_cell_ids) <= 8
        assert set(mc.prototype_cell_ids).issubset(set(mc.member_cell_ids))
        assert "(" in mc.marker_summary and "z)" in mc.marker_summary


def test_bio_expression_clustering_ties_resolution_and_badges():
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


def test_numeric_cluster_ids_nuclear_exclusion_and_focus_markers():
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


def _make_cd8_pd1_prior(*, wildcard_cd8_pd1: bool = False) -> pd.DataFrame:
    """Build a 6-class hierarchical prior covering CD8+ vs PD1+ CD8+ and Other T cells."""
    pd1_cd8_val = np.nan if wildcard_cd8_pd1 else 0.0
    data = {
        "CD45": [np.nan, np.nan, np.nan, np.nan, np.nan, 0.0],
        "CD3": [1.0, 1.0, 1.0, 1.0, 0.0, 0.0],
        "CD4": [1.0, 0.0, 0.0, np.nan, 0.0, 0.0],
        "CD8": [0.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        "PD-1": [np.nan, pd1_cd8_val, 1.0, np.nan, 0.0, np.nan],
        "CD20": [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        "CK": [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    }
    return pd.DataFrame(
        data,
        index=pd.Index(
            [
                "CD4+ T cells",
                "CD8+ T cells",
                "PD1+ CD8+ T cells",
                "Other T cells",
                "B cells",
                "Epithelial cells",
            ],
            name="CellTypes",
        ),
    )


def _make_multicore_r19_cohort(
    n_per_core: int = 90,
    n_cores: int = 4,
    *,
    dim_core_idx: int = 1,
    seed: int = 19,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generate a compact multi-core cohort with distinct CD8+ vs PD1+ CD8+ and Other T cells."""
    rng = np.random.default_rng(seed)
    prior = _make_cd8_pd1_prior(wildcard_cd8_pd1=False)
    # 5 core training/eval classes (keep Other T cells explicit too for 6-class coverage)
    class_cycle = (
        ["CD4+ T cells"] * 2
        + ["CD8+ T cells"] * 2
        + ["PD1+ CD8+ T cells"] * 2
        + ["Other T cells"] * 2
        + ["B cells"] * 2
        + ["Epithelial cells"] * 2
    )

    rows: List[Dict[str, Any]] = []
    for c_idx in range(n_cores):
        core_name = f"Core_{c_idx + 1}"
        gain = 0.62 if c_idx == dim_core_idx else 1.0
        for obj_num in range(1, n_per_core + 1):
            ct = class_cycle[(obj_num - 1) % len(class_cycle)]
            sig = prior.loc[ct]

            def _draw(marker: str, hi: float = 24.0, lo: float = 0.15) -> float:
                v = sig[marker]
                if v == 1.0:
                    val = rng.normal(hi, 1.8)
                elif v == 0.0:
                    val = max(0.0, rng.normal(lo, 0.10))
                else:
                    val = max(0.0, rng.normal(lo, 0.10))
                return max(0.0, float(val) * gain)

            rows.append(
                {
                    "ObjectNumber": obj_num,
                    "Image": core_name,
                    "Pos_X": float(10.0 + (obj_num % 12) * 16.0 + rng.normal(0.0, 0.5)),
                    "Pos_Y": float(10.0 + (obj_num // 12) * 16.0 + rng.normal(0.0, 0.5)),
                    "area": float(rng.uniform(75.0, 130.0)),
                    "sphericity": float(rng.uniform(0.70, 0.95)),
                    "elongation": float(rng.uniform(1.05, 1.65)),
                    "CD45_mean": _draw("CD45", hi=22.0),
                    "CD3_mean": _draw("CD3", hi=24.0),
                    "CD4_mean": _draw("CD4", hi=22.0),
                    "CD8_mean": _draw("CD8", hi=23.0),
                    "PD-1_mean": _draw("PD-1", hi=22.0, lo=0.05),
                    "CD20_mean": _draw("CD20", hi=25.0),
                    "CK_mean": _draw("CK", hi=28.0),
                    "GROUP": ct,
                }
            )
    return pd.DataFrame(rows), prior


@pytest.mark.slow_regression
def test_12class_prior_schema_and_config_ordering(iris_test_dir: Path):
    """Verify 12-class config constants and real prior_marker_info.xlsx lineage schema."""
    assert "Other T cells" in ORDERED_CELL_TYPES
    assert "Other Immune cells" in ORDERED_CELL_TYPES
    assert "Other T cells" not in NON_CELLTYPE_LABELS
    assert "Other Immune cells" not in NON_CELLTYPE_LABELS
    assert HITLEnsembleConfig().include_prior_features is False
    assert HITLEnsembleConfig().arcsinh_cofactor == pytest.approx(5.0)
    assert CLASS_WEIGHT_POWER == pytest.approx(0.25)
    assert MAX_CLASS_WEIGHT == pytest.approx(5.0)

    real_prior_xlsx = iris_test_dir / "prior_marker_info.xlsx"

    if not real_prior_xlsx.is_file():
        pytest.skip(f"Real prior file not found: {real_prior_xlsx}")

    raw_lineage = pd.read_excel(real_prior_xlsx, sheet_name="lineage")
    assert raw_lineage.shape == (12, 13)

    prior = load_prior_marker_info(real_prior_xlsx)
    assert prior.shape == (12, 12)
    assert not prior.index.has_duplicates
    assert "Other T cells" in prior.index
    assert "Other Immune cells" in prior.index
    assert set(prior.index).issubset(set(ORDERED_CELL_TYPES))
    assert set(prior.index).isdisjoint(set(NON_CELLTYPE_LABELS))

    assert float(prior.loc["Other T cells", "CD3"]) == 1.0
    assert float(prior.loc["Other T cells", "CD8"]) == 0.0
    assert float(prior.loc["Other T cells", "CD4"]) == 0.0
    assert float(prior.loc["Other Immune cells", "CD45"]) == 1.0
    assert float(prior.loc["Other Immune cells", "CD3"]) == 0.0

    _, _, encoded_classes = encode_labels(list(prior.index))
    assert len(encoded_classes) == 12
    assert "Other T cells" in encoded_classes
    assert "Other Immune cells" in encoded_classes


def test_stage1_zero_inflated_parent_tail_wildcard_raw_and_derived():
    """Verify zero-inflated Otsu+GMM, parent-tail, wildcard specialization, raw::, and derived."""
    # 1. Zero-inflated Otsu + GMM calibration separates dim tail from true positives
    rng = np.random.default_rng(1901)
    zi_zeros = rng.uniform(0.0, 0.04, size=2200)
    zi_dim = rng.normal(0.95, 0.18, size=600)
    zi_pos = rng.normal(3.2, 0.25, size=160)
    zi_pool = np.concatenate([zi_zeros, zi_dim, zi_pos])

    tied_only = _gmm_midpoint_1d(
        zi_pool, np.random.RandomState(42), 42, covariance_type="tied"
    )
    zi_tau = _fit_2comp_threshold(zi_pool, np.random.RandomState(42), 42)
    assert zi_tau > tied_only
    assert 1.5 < zi_tau < 2.8

    # 2. Parent-tail calibration: PD-1 GMM pool is conditioned on CD3+ and CD8+ parents
    n_cells = 1200
    prior_pt = _make_cd8_pd1_prior(wildcard_cd8_pd1=False)
    rows_pt: List[Dict[str, Any]] = []
    for i in range(n_cells):
        mod = i % 5
        if mod == 0:
            # CD8+ PD1-
            cd45, cd3, cd4, cd8, pd1, cd20, ck = 20.0, 22.0, 0.1, 20.0, 0.3, 0.1, 0.1
        elif mod == 1:
            # CD8+ PD1+
            cd45, cd3, cd4, cd8, pd1, cd20, ck = 20.0, 22.0, 0.1, 20.0, 25.0, 0.1, 0.1
        elif mod == 2:
            # CD4+ T cells
            cd45, cd3, cd4, cd8, pd1, cd20, ck = 20.0, 22.0, 20.0, 0.1, 0.0, 0.1, 0.1
        elif mod == 3:
            # B cells (CD3- CD8-, zero-inflated PD-1)
            cd45, cd3, cd4, cd8, pd1, cd20, ck = 20.0, 0.1, 0.1, 0.1, 0.0, 24.0, 0.1
        else:
            # Epithelial cells (CD3- CD8-, PD-1=NaN in prior)
            cd45, cd3, cd4, cd8, pd1, cd20, ck = 0.1, 0.1, 0.1, 0.1, 0.05, 0.1, 26.0
        rows_pt.append(
            {
                "cell_id": i,
                "file": f"Core_{(i % 3) + 1}",
                "CD45": max(0.0, cd45 + rng.normal(0.0, 0.05)),
                "CD3": max(0.0, cd3 + rng.normal(0.0, 0.05)),
                "CD4": max(0.0, cd4 + rng.normal(0.0, 0.05)),
                "CD8": max(0.0, cd8 + rng.normal(0.0, 0.05)),
                "PD-1": max(0.0, pd1),
                "CD20": max(0.0, cd20 + rng.normal(0.0, 0.05)),
                "CK": max(0.0, ck + rng.normal(0.0, 0.05)),
            }
        )
    df_pt = pd.DataFrame(rows_pt)
    cal_base = fit_prior_calibrator(df_pt, prior_pt, random_state=42)
    assert cal_base["parents"]["PD-1"] == ["CD3", "CD8"]
    cal_df_base = cal_base["calibration_df"].set_index("marker")
    assert cal_df_base.loc["PD-1", "parent_markers"] == "CD3,CD8"

    # Perturbing PD-1 on CK+ non-parent cells (CD3- CD8-) leaves PD-1 parent-tail GMM invariant
    df_pt_perturbed = df_pt.copy()
    ck_mask = df_pt_perturbed["CK"] > 10.0
    df_pt_perturbed.loc[ck_mask, "PD-1"] = 4.0
    cal_pert = fit_prior_calibrator(df_pt_perturbed, prior_pt, random_state=42)
    cal_df_pert = cal_pert["calibration_df"].set_index("marker")
    assert float(cal_df_pert.loc["PD-1", "gmm_threshold_z"]) == pytest.approx(
        float(cal_df_base.loc["PD-1", "gmm_threshold_z"]), abs=1e-12
    )

    # 3. Hierarchical wildcard specialization (CD8+ T cells PD-1=NaN vs PD1+ CD8+ T cells PD-1=1)
    prior_wc = _make_cd8_pd1_prior(wildcard_cd8_pd1=True)
    probe_df = pd.DataFrame(
        {
            "CD45": [np.sinh(3.0), np.sinh(3.0)],
            "CD3": [np.sinh(3.0), np.sinh(3.0)],
            "CD4": [0.1, 0.1],
            "CD8": [np.sinh(3.0), np.sinh(3.0)],
            "PD-1": [np.sinh(3.2), np.sinh(0.2)],
            "CD20": [0.1, 0.1],
            "CK": [0.1, 0.1],
        }
    )
    wc_cal_ref = {
        "markers": list(prior_wc.columns),
        "cofactor": 1.0,
        "tau_z": {m: 1.5 for m in prior_wc.columns},
        "excl_z": {m: 1.7 for m in prior_wc.columns},
        "scale_z": {m: 0.5 for m in prior_wc.columns},
        "calibration_df": pd.DataFrame(
            {
                "marker": list(prior_wc.columns),
                "final_pos_threshold_z": [1.5] * len(prior_wc.columns),
                "soft_excl_anchor_z": [1.7] * len(prior_wc.columns),
                "scale_z": [0.5] * len(prior_wc.columns),
                "cofactor": [1.0] * len(prior_wc.columns),
            }
        ),
    }
    wc_cal_res = apply_prior_calibrator(probe_df, wc_cal_ref)
    wc_scores, wc_valid = compute_prior_similarity_scores(wc_cal_res, prior_wc)

    # Row 0 (PD-1 high): PD1+ CD8+ T cells stays valid and beats attenuated parent CD8+ T cells
    assert bool(wc_valid.loc[0, "PD1+ CD8+ T cells"]) is True
    assert bool(wc_valid.loc[0, "CD8+ T cells"]) is False
    assert float(wc_scores.loc[0, "PD1+ CD8+ T cells"]) > float(
        wc_scores.loc[0, "CD8+ T cells"]
    )
    # Row 1 (PD-1 low): CD8+ T cells remains valid and wins
    assert bool(wc_valid.loc[1, "CD8+ T cells"]) is True
    assert bool(wc_valid.loc[1, "PD1+ CD8+ T cells"]) is False
    assert float(wc_scores.loc[1, "CD8+ T cells"]) > float(
        wc_scores.loc[1, "PD1+ CD8+ T cells"]
    )

    # 4. Multi-core Stage 1 disambiguation + raw::<m> preservation in apply_eb_core_aligner
    df_mc, prior_mc = _make_multicore_r19_cohort(
        n_per_core=96, n_cores=4, dim_core_idx=1, seed=1902
    )
    cfg = HITLEnsembleConfig(
        min_cells_per_type=18,
        min_cells_rare_boost=10,
        include_prior_features=True,
    )
    s1 = run_stage1_seed_selection(df_mc, prior_mc, config=cfg, build_adata=False)
    seeded_counts = s1.hc_labels.dropna().value_counts().to_dict()
    assert "CD8+ T cells" in seeded_counts
    assert "PD1+ CD8+ T cells" in seeded_counts
    assert "Other T cells" in seeded_counts

    hc_mask = s1.df_eb["is_high_confidence"]
    purity = float((s1.df_eb.loc[hc_mask, "hc_label"] == s1.df_eb.loc[hc_mask, "GROUP"]).mean())
    assert purity >= 0.90

    # Wildcard specialization on the same multi-core cohort (CD8+ T cells PD-1=NaN)
    s1_wc = run_stage1_seed_selection(df_mc, prior_wc, config=cfg, build_adata=False)
    wc_counts = s1_wc.hc_labels.dropna().value_counts().to_dict()
    assert "CD8+ T cells" in wc_counts
    assert "PD1+ CD8+ T cells" in wc_counts
    wc_mask = s1_wc.df_eb["is_high_confidence"]
    wc_purity = float(
        (s1_wc.df_eb.loc[wc_mask, "hc_label"] == s1_wc.df_eb.loc[wc_mask, "GROUP"]).mean()
    )
    assert wc_purity >= 0.90

    # raw::<m> preservation across dim core scaling and repeat aligner invocation
    dim_cd3_mask = (s1.df_eb["file"] == "Core_2") & (s1.df_eb["GROUP"] == "CD8+ T cells")
    assert dim_cd3_mask.any()
    for m in s1.phenotyping_markers:
        raw_col = f"raw::{m}"
        assert raw_col in s1.df_eb.columns
        np.testing.assert_allclose(
            s1.df_eb[raw_col].to_numpy(dtype=float),
            s1.df_clean[m].clip(lower=0.0).to_numpy(dtype=float),
            atol=1e-12,
        )
    assert np.all(
        s1.df_eb.loc[dim_cd3_mask, "CD3"].to_numpy(dtype=float)
        > s1.df_eb.loc[dim_cd3_mask, "raw::CD3"].to_numpy(dtype=float)
    )

    df_eb_twice, _ = apply_eb_core_aligner(s1.df_eb, s1.eb_aligner, config=cfg)
    for m in s1.phenotyping_markers:
        np.testing.assert_array_equal(
            df_eb_twice[f"raw::{m}"].to_numpy(dtype=float),
            s1.df_eb[f"raw::{m}"].to_numpy(dtype=float),
        )

    df_eb_empty, diag_empty = apply_eb_core_aligner(
        s1.df_clean.iloc[:0], s1.eb_aligner, config=cfg
    )
    assert len(df_eb_empty) == 0
    assert diag_empty.empty
    assert all(f"raw::{m}" in df_eb_empty.columns for m in s1.phenotyping_markers)

    # 5. compute_prior_derived_features determinism & ensure_derived_features reconstruction
    derived_a, cols_a = compute_prior_derived_features(
        s1.df_eb, prior_mc, s1.cal_thresh_df, cofactor=cfg.arcsinh_cofactor
    )
    derived_b, cols_b = compute_prior_derived_features(
        s1.df_eb, prior_mc, s1.cal_thresh_df, cofactor=cfg.arcsinh_cofactor
    )
    assert cols_a == cols_b
    assert "prior_sim_margin" in cols_a
    assert "prior_max_ratio" in cols_a
    assert all(is_derived_prior_feature(c) for c in cols_a)
    assert not is_derived_prior_feature("CD3")
    assert not is_derived_prior_feature("raw::CD3")

    derived_exact, _ = compute_prior_derived_features(
        s1.df_eb,
        prior_mc,
        s1.cal_thresh_df,
        cofactor=cfg.arcsinh_cofactor,
        cal_result=s1.cal_result,
        scores_df=s1.scores_df,
    )
    for col in cols_a:
        np.testing.assert_array_equal(derived_a[col], derived_b[col])
        assert col in s1.df_eb.columns
        np.testing.assert_allclose(
            s1.df_eb[col].to_numpy(dtype=float), derived_exact[col], atol=1e-12
        )
        np.testing.assert_allclose(
            s1.df_eb[col].to_numpy(dtype=float), derived_a[col], atol=5e-4
        )

    stripped = s1.df_eb.drop(
        columns=[c for c in s1.df_eb.columns if c.startswith("raw::") or is_derived_prior_feature(c)]
    )
    req_feats = [f"raw::{m}" for m in s1.phenotyping_markers] + cols_a
    reconstructed = ensure_derived_features(
        stripped,
        req_feats,
        prior=prior_mc,
        cal_thresh_df=s1.cal_thresh_df,
        cofactor=cfg.arcsinh_cofactor,
    )
    for col in cols_a:
        np.testing.assert_allclose(
            reconstructed[col].to_numpy(dtype=float), derived_a[col], atol=1e-12
        )
    # raw::<m> reconstructed from base marker matches eb-aligned marker values
    for m in s1.phenotyping_markers:
        np.testing.assert_allclose(
            reconstructed[f"raw::{m}"].to_numpy(dtype=float),
            s1.df_eb[m].clip(lower=0.0).to_numpy(dtype=float),
            atol=1e-12,
        )


@pytest.mark.slow_regression
def test_stage2_to_4_optuna_bundle_persistence_and_al_pruning_decay(tmp_path: Path):
    """Verify Optuna BO, bundle persistence (cal_thresh/prior/quality), and AL pruning+decay."""
    df_raw, prior = _make_multicore_r19_cohort(
        n_per_core=120, n_cores=4, dim_core_idx=1, seed=2026
    )
    cfg = HITLEnsembleConfig(
        model_names=("xgboost", "catboost"),
        optuna_n_trials=3,
        include_prior_features=True,
        min_cells_per_type=12,
        min_cells_rare_boost=8,
        n_cv_folds=2,
        boosting_max_rounds=100,
        early_stopping_rounds=20,
        random_state=42,
    )

    adapter = HITLEnsemblePhenotyper(
        prior=prior,
        config=cfg,
        mode="optuna",
        run_outer_cv=True,
    )
    adapter.fit(df_raw, prior=prior)

    s2 = adapter.stage2_result_
    assert s2 is not None
    assert s2.mode == "optuna"
    assert list(s2.models.keys()) == ["xgboost", "catboost"]
    assert list(s2.search_df["Search Method"]) == [
        "Bayesian (Optuna TPE)",
        "Bayesian (Optuna TPE)",
    ]
    assert list(s2.search_df["Evaluations"]) == [3, 3]
    assert s2.cal_thresh_df is not None and not s2.cal_thresh_df.empty
    assert s2.prior is not None and not s2.prior.empty
    assert any(f.startswith("prior_z::") for f in s2.feature_names)
    assert any(f.startswith("raw::") for f in s2.feature_names)
    assert all(
        np.isfinite(s2.model_qualities[m]) and s2.model_qualities[m] > 0.0
        for m in ("xgboost", "catboost")
    )

    pred_res = adapter.predict(df_raw)
    pred_res.validate()
    df_pred = adapter.stage3_result_.df_pred
    assert not df_pred["candidate_label"].isin(NON_CELLTYPE_LABELS).any()
    cand_acc = float((df_pred["candidate_label"] == df_pred["GROUP"]).mean())
    assert cand_acc >= 0.85

    # Save & load bundle persistence (cal_thresh_df.csv, prior_matrix.csv, model_qualities)
    bundle_dir = save_model_bundle(s2, tmp_path / "r19_optuna_bundle")
    assert (bundle_dir / "cal_thresh_df.csv").is_file()
    assert (bundle_dir / "prior_matrix.csv").is_file()

    s2_loaded = load_model_bundle(bundle_dir)
    assert list(s2_loaded.models.keys()) == ["xgboost", "catboost"]
    assert s2_loaded.cal_thresh_df is not None
    assert s2_loaded.prior is not None
    pd.testing.assert_frame_equal(
        s2_loaded.cal_thresh_df, s2.cal_thresh_df, check_dtype=False, atol=1e-4
    )
    pd.testing.assert_frame_equal(s2_loaded.prior, s2.prior, check_dtype=False)
    for mname in ("xgboost", "catboost"):
        assert s2_loaded.model_qualities[mname] == pytest.approx(
            s2.model_qualities[mname], rel=1e-6, abs=1e-6
        )

    # Adapter from_model_dir restores prior_ & cal_thresh_df_ and predicts on raw table
    reloaded = HITLEnsemblePhenotyper.from_model_dir(bundle_dir)
    assert reloaded.prior_ is not None
    assert reloaded.cal_thresh_df_ is not None
    raw_head = df_raw.head(36).copy()
    pred_reloaded = reloaded.predict(raw_head)
    pred_reloaded.validate()
    assert len(pred_reloaded.labels) == 36

    # Stage 4 AL round: cKDTree conflict pruning + class-adaptive seed trust decay
    s1_al = adapter.stage1_result_
    assert s1_al is not None
    df_eb = s1_al.df_eb
    clean_seeds = df_eb[
        df_eb["is_high_confidence"].fillna(False)
        & df_eb["hc_label"].isin(["CD8+ T cells", "B cells"])
    ].copy()
    clean_seeds["label_source"] = "stage1_seed"
    clean_seeds["sample_weight"] = 1.0

    # Craft 30 reviewed CD8+ T cells + 6 reviewed B cells (>= 30 total) and 1 conflicting seed
    cd8_pool = df_eb[df_eb["GROUP"] == "CD8+ T cells"].copy()
    b_pool = df_eb[df_eb["GROUP"] == "B cells"].copy()
    assert len(cd8_pool) >= 31
    assert len(b_pool) >= 6

    conflict_row = cd8_pool.iloc[[0]].copy()
    conflict_cid = int(conflict_row["cell_id"].iloc[0])
    # Ensure conflicting seed is not in reviewed set and has a wrong Stage 1 seed label
    conflict_row["hc_label"] = "CD4+ T cells"
    conflict_row["label_source"] = "stage1_seed"
    conflict_row["sample_weight"] = 1.0
    base_corpus = pd.concat(
        [clean_seeds[clean_seeds["cell_id"] != conflict_cid], conflict_row],
        ignore_index=True,
    )

    rev_cd8 = cd8_pool.iloc[1:31][["cell_id"]].copy()
    rev_cd8["review_status"] = "reviewed"
    rev_cd8["human_label"] = "CD8+ T cells"
    rev_b = b_pool.iloc[:6][["cell_id"]].copy()
    rev_b["review_status"] = "reviewed"
    rev_b["human_label"] = "B cells"
    reviewed_df = pd.concat([rev_cd8, rev_b], ignore_index=True)

    # Fit a clean 3-class template for AL round
    al_template = train_stage2_models(
        base_corpus,
        prior=prior,
        df_full=s1_al.df_clean,
        markers=s1_al.phenotyping_markers,
        model_names=("xgboost", "catboost"),
        mode="fast_preset",
        run_outer_cv=False,
        config=cfg,
        cal_thresh_df=s1_al.cal_thresh_df,
    )

    al_res = run_active_learning_round(
        base_corpus,
        reviewed_df,
        df_eb,
        s1_al.cal_thresh_df,
        prior,
        al_template,
        config=cfg,
        model_names=("xgboost", "catboost"),
        dry_run=True,
        scores_df=s1_al.scores_df,
        compute_evaluations=False,
    )

    merged = al_res.merged_corpus_df
    # Conflicting Stage 1 seed sitting inside the CD8+ reviewed neighborhood must be pruned
    assert conflict_cid not in set(merged["cell_id"].tolist())

    seed_rows = merged[merged["label_source"].astype(str) == "stage1_seed"]
    cd8_seeds = seed_rows[seed_rows["hc_label"] == "CD8+ T cells"]
    b_seeds = seed_rows[seed_rows["hc_label"] == "B cells"]
    assert len(cd8_seeds) > 0
    assert len(b_seeds) > 0

    # nh(CD8+)=30 -> decay_w = 1 / (1 + 0.02 * 30) = 0.625 < nh(B)=6 -> 0.8929
    expected_cd8_cap = 1.0 / (1.0 + 0.02 * 30.0)
    assert float(cd8_seeds["sample_weight"].max()) <= expected_cd8_cap + 1e-9
    assert float(cd8_seeds["sample_weight"].median()) < float(
        b_seeds["sample_weight"].median()
    )

    hv_rows = merged[merged["label_source"].astype(str) == "human_verified"]
    assert len(hv_rows) == 36
    assert np.allclose(
        hv_rows["sample_weight"].to_numpy(dtype=float),
        cfg.human_verified_sample_weight,
        atol=1e-9,
    )


class _DeterministicMockModel:
    """Minimal classifier stub returning fixed probabilities and predictions."""

    def __init__(self, probs: np.ndarray, preds: Optional[np.ndarray] = None) -> None:
        self._probs = np.asarray(probs, dtype=float)
        self._preds = (
            np.asarray(preds, dtype=int)
            if preds is not None
            else np.argmax(self._probs, axis=1).astype(int)
        )
        self.classes_ = np.arange(self._probs.shape[1], dtype=int)

    def predict_proba(self, X: Any) -> np.ndarray:
        return self._probs[: len(X)]

    def predict(self, X: Any) -> np.ndarray:
        return self._preds[: len(X)]


class _LabelEncoderStub:
    """Minimal label encoder stub exposing `.classes_`."""

    def __init__(self, classes: List[str]) -> None:
        self.classes_ = np.array(classes, dtype=object)


@pytest.mark.slow_regression
def test_stage1_to_4_spillover_triage_and_mature_al_cap() -> None:
    """Verify Stage 1 3-regime GMM + per-ctrl spillover, Stage 3 gating, and Stage 4 mature cap."""
    # 1. Stage 1: 3-regime GMM separates bimodal background spillover from bright positive cells
    rng = np.random.default_rng(20426)
    zeros = rng.uniform(0.0, 0.08, size=1800)
    spillover = rng.normal(1.25, 0.16, size=650)
    bright_pos = rng.normal(3.25, 0.22, size=150)
    pool = np.concatenate([zeros, spillover, bright_pos])

    gmm_2 = _gmm_midpoint_1d(pool, np.random.RandomState(42), 42, covariance_type="tied")
    tau_3 = _fit_2comp_threshold(pool, np.random.RandomState(42), 42)
    assert tau_3 > gmm_2
    assert 1.85 < tau_3 < 2.85

    # Per-control 85th-quantile spillover floor raises excl_z when a smaller negative
    # control (CD11c+) has elevated spillover masked by an abundant clean control (Epithelial)
    prior_sp = pd.DataFrame(
        {
            "CK": [1.0, 0.0, 0.0],
            "CD11c": [0.0, 1.0, 0.0],
            "CD68": [0.0, 0.0, 1.0],
        },
        index=pd.Index(["Epithelial cells", "CD11c+ cells", "Macrophages"], name="CellTypes"),
    )
    n_epi, n_cd11c, n_mac = 1800, 220, 700
    df_sp = pd.DataFrame(
        {
            "voron_x": np.concatenate(
                [
                    np.arange(n_epi, dtype=float) * 20.0,
                    50000.0 + np.arange(n_cd11c, dtype=float) * 20.0,
                    50000.0 + (np.arange(n_mac, dtype=float) % n_cd11c) * 20.0 + 6.0,
                ]
            ),
            "voron_y": np.concatenate(
                [
                    np.zeros(n_epi, dtype=float),
                    np.zeros(n_cd11c, dtype=float),
                    np.full(n_mac, 6.0, dtype=float),
                ]
            ),
            "CK": np.concatenate(
                [
                    rng.normal(35.0, 3.0, n_epi),
                    rng.uniform(0.3, 0.8, n_cd11c),
                    rng.uniform(0.3, 0.8, n_mac),
                ]
            ),
            "CD11c": np.concatenate(
                [
                    rng.uniform(0.3, 0.8, n_epi),
                    rng.normal(40.0, 4.0, n_cd11c),
                    rng.uniform(0.3, 0.8, n_mac),
                ]
            ),
            "CD68": np.concatenate(
                [
                    rng.uniform(0.4, 1.2, n_epi),
                    rng.normal(36.0, 2.0, n_cd11c),
                    rng.normal(75.0, 4.0, n_mac),
                ]
            ),
        }
    )
    cal_sp = fit_prior_calibrator(df_sp, prior_sp, random_state=42)
    cal_sp_idx = cal_sp["calibration_df"].set_index("marker")
    cd68_tau = float(cal_sp_idx.loc["CD68", "final_pos_threshold_z"])
    cd68_excl = float(cal_sp_idx.loc["CD68", "soft_excl_anchor_z"])
    cd68_scale = float(cal_sp_idx.loc["CD68", "scale_z"])
    assert cd68_tau < cd68_excl <= cd68_tau + 0.35 * cd68_scale + 1e-9

    # 2. Stage 3: wildcard_tie & borderline_single triage and AL graduation decay
    prior_triage = pd.DataFrame(
        {
            "CD68": [1.0, 0.0, 0.0, 0.0],
            "CD11c": [np.nan, 1.0, 0.0, 0.0],
            "CK": [0.0, 0.0, 1.0, 0.0],
            "CD3": [0.0, 0.0, 0.0, 1.0],
        },
        index=pd.Index(
            ["Macrophages", "CD11c+ cells", "Epithelial cells", "T cells"],
            name="CellTypes",
        ),
    )
    cal_thresh_df = pd.DataFrame(
        {
            "marker": ["CD68", "CD11c", "CK", "CD3"],
            "final_pos_threshold_z": [2.0, 2.0, 2.0, 2.0],
            "soft_excl_anchor_z": [2.5, 2.5, 2.5, 2.5],
            "scale_z": [0.8, 0.8, 0.8, 0.8],
            "pct_positive": [5.0, 6.0, 45.0, 25.0],
            "cofactor": [1.0, 1.0, 1.0, 1.0],
        }
    )
    # 4 probe cells:
    # 0: Macrophages with CD68 moderately positive (tau + 0.9*scale) and CD11c >= tau -> wildcard_tie
    # 1: Macrophages with CD68 borderline (tau + 0.50*scale < tau + 0.80*scale) -> borderline_single
    # 2: Epithelial (common pct=45% >= 16%, no wildcard sibling -> band 0.20) at tau + 0.50*scale -> HIGH
    # 3: Epithelial at tau + 0.10*scale (< tau + 0.20*scale) -> borderline_single
    probes = pd.DataFrame(
        {
            "cell_id": [1, 2, 3, 4],
            "file": ["Core_1"] * 4,
            "CD68": [
                float(np.sinh(2.0 + 0.9 * 0.8)),
                float(np.sinh(2.0 + 0.5 * 0.8)),
                0.05,
                0.05,
            ],
            "CD11c": [float(np.sinh(2.4)), 0.05, 0.05, 0.05],
            "CK": [
                0.05,
                0.05,
                float(np.sinh(2.0 + 0.5 * 0.8)),
                float(np.sinh(2.0 + 0.1 * 0.8)),
            ],
            "CD3": [0.05, 0.05, 0.05, 0.05],
        }
    )
    cls_order = ["CD11c+ cells", "Epithelial cells", "Macrophages", "T cells"]
    probs_mat = np.array(
        [
            [0.02, 0.01, 0.96, 0.01],
            [0.02, 0.01, 0.96, 0.01],
            [0.01, 0.97, 0.01, 0.01],
            [0.01, 0.97, 0.01, 0.01],
        ],
        dtype=float,
    )
    models = {
        "xgboost": _DeterministicMockModel(probs_mat),
        "catboost": _DeterministicMockModel(probs_mat),
    }
    encoders = {
        "xgboost": _LabelEncoderStub(cls_order),
        "catboost": _LabelEncoderStub(cls_order),
    }
    feats_map = {
        "xgboost": ["CD68", "CD11c", "CK", "CD3"],
        "catboost": ["CD68", "CD11c", "CK", "CD3"],
    }

    triage_no_al, _, _ = predict_ensemble_with_triage(
        probes,
        models,
        encoders,
        feats_map,
        cal_thresh_df=cal_thresh_df,
        prior=prior_triage,
        unanimous_prior_tie_relief=True,
    )
    assert triage_no_al.loc[0, "confidence_level"] == "LOW"
    assert "ambiguous_boundary_tie" in str(triage_no_al.loc[0, "triage_flags"])
    assert triage_no_al.loc[1, "confidence_level"] == "LOW"
    assert "subthreshold_weak_support" in str(triage_no_al.loc[1, "triage_flags"])
    assert triage_no_al.loc[2, "confidence_level"] == "HIGH"
    assert triage_no_al.loc[3, "confidence_level"] == "LOW"
    assert "subthreshold_weak_support" in str(triage_no_al.loc[3, "triage_flags"])

    # Compute Stage 4 AL graduation support from 25 dim borderline Macrophages reviews
    # + 20 extra wildcard boundary reviews (45 pairs total >= 40)
    rev_rows: List[Dict[str, Any]] = []
    eb_rows: List[Dict[str, Any]] = []
    for i in range(25):
        cid = 100 + i
        eb_rows.append(
            {
                "cell_id": cid,
                "file": "Core_1",
                "CD68": float(np.sinh(2.0 + 0.50 * 0.8)),
                "CD11c": float(np.sinh(2.1)),
                "CK": 0.05,
                "CD3": 0.05,
            }
        )
        rev_rows.append(
            {"cell_id": cid, "review_status": "reviewed", "human_label": "Macrophages"}
        )
    for i in range(20):
        cid = 200 + i
        eb_rows.append(
            {
                "cell_id": cid,
                "file": "Core_1",
                "CD68": float(np.sinh(2.0 + 0.90 * 0.8)),
                "CD11c": float(np.sinh(2.1)),
                "CK": 0.05,
                "CD3": 0.05,
            }
        )
        rev_rows.append(
            {"cell_id": cid, "review_status": "reviewed", "human_label": "Macrophages"}
        )

    al_support = compute_al_graduation_support(
        pd.DataFrame(rev_rows),
        pd.DataFrame(eb_rows),
        cal_thresh_df,
        prior_triage,
    )
    assert al_support["dim_class_counts"]["Macrophages"] == 25
    assert al_support["pair_counts"][frozenset({"Macrophages", "CD11c+ cells"})] >= 40.0

    # Keep probe cell_ids disjoint from reviewed human locks so triage decay is tested directly
    triage_with_al, _, _ = predict_ensemble_with_triage(
        probes,
        models,
        encoders,
        feats_map,
        cal_thresh_df=cal_thresh_df,
        prior=prior_triage,
        al_support=al_support,
        unanimous_prior_tie_relief=True,
    )
    assert triage_with_al.loc[0, "confidence_level"] == "HIGH"
    assert triage_with_al.loc[1, "confidence_level"] == "HIGH"

    # 3. Stage 4: _prepare_al_corpus mature AL seed-mass cap when len(ver_human_map) >= 100
    # even when a class has nh < 10 (both nh=2 and nh=0).
    markers_al = ["CD68", "CD3", "CD20", "CK", "aSMA"]
    seed_rows: List[Dict[str, Any]] = []
    full_rows: List[Dict[str, Any]] = []
    cid_counter = 1

    # 80 Macrophages seeds (nh=2) and 160 aSMA+ cells seeds (nh=0)
    for _ in range(80):
        row = {
            "cell_id": cid_counter,
            "file": "Core_1",
            "voron_x": 10.0,
            "voron_y": 10.0,
            "CD68": 30.0,
            "CD3": 0.0,
            "CD20": 0.0,
            "CK": 0.0,
            "aSMA": 0.0,
            "hc_label": "Macrophages",
            "label_source": "stage1_seed",
            "sample_weight": 1.0,
        }
        seed_rows.append(row)
        full_rows.append(dict(row))
        cid_counter += 1

    for _ in range(160):
        row = {
            "cell_id": cid_counter,
            "file": "Core_1",
            "voron_x": 20.0,
            "voron_y": 20.0,
            "CD68": 0.0,
            "CD3": 0.0,
            "CD20": 0.0,
            "CK": 0.0,
            "aSMA": 30.0,
            "hc_label": "aSMA+ cells",
            "label_source": "stage1_seed",
            "sample_weight": 1.0,
        }
        seed_rows.append(row)
        full_rows.append(dict(row))
        cid_counter += 1

    # Build 100 human-verified cells across 3 other classes + 2 Macrophages so k=7 kNN
    # never reaches 5/7 consensus against Macrophages or aSMA+ seeds (max 3/7 from any class).
    ver_map_100: Dict[int, str] = {}
    for _ in range(2):
        cid = cid_counter
        full_rows.append(
            {
                "cell_id": cid,
                "file": "Core_2",
                "voron_x": 30.0,
                "voron_y": 30.0,
                "CD68": 30.0,
                "CD3": 0.0,
                "CD20": 0.0,
                "CK": 0.0,
                "aSMA": 0.0,
            }
        )
        ver_map_100[cid] = "Macrophages"
        cid_counter += 1

    # 3 close-in + 31 outer for B (34), 2 close-in + 30 outer for Epi (32),
    # 2 close-in + 30 outer for CD8 (32) -> 2 + 34 + 32 + 32 = 100 total
    hv_specs = [
        ("B cells", 3, (0.0, 0.0, 10.0, 0.0, 0.0)),
        ("B cells", 31, (0.0, 0.0, 40.0, 0.0, 0.0)),
        ("Epithelial cells", 2, (0.0, 0.0, 0.0, 10.0, 0.0)),
        ("Epithelial cells", 30, (0.0, 0.0, 0.0, 40.0, 0.0)),
        ("CD8+ T cells", 2, (0.0, 10.0, 0.0, 0.0, 0.0)),
        ("CD8+ T cells", 30, (0.0, 40.0, 0.0, 0.0, 0.0)),
    ]
    for lbl, count, (v_68, v_3, v_20, v_ck, v_asma) in hv_specs:
        for _ in range(count):
            cid = cid_counter
            full_rows.append(
                {
                    "cell_id": cid,
                    "file": "Core_2",
                    "voron_x": 40.0,
                    "voron_y": 40.0,
                    "CD68": v_68,
                    "CD3": v_3,
                    "CD20": v_20,
                    "CK": v_ck,
                    "aSMA": v_asma,
                }
            )
            ver_map_100[cid] = lbl
            cid_counter += 1

    assert len(ver_map_100) == 100
    ver_map_99 = dict(list(ver_map_100.items())[:-1])

    cfg_al = HITLEnsembleConfig(human_verified_sample_weight=2.0)
    base_corpus_df = pd.DataFrame(seed_rows)
    full_eb_df = pd.DataFrame(full_rows)

    merged_99 = _prepare_al_corpus(
        base_corpus_df,
        full_eb_df,
        ver_map_99,
        set(),
        markers_al,
        cfg_al,
        marker_cols=markers_al,
    )
    merged_100 = _prepare_al_corpus(
        base_corpus_df,
        full_eb_df,
        ver_map_100,
        set(),
        markers_al,
        cfg_al,
        marker_cols=markers_al,
    )

    mac_99 = merged_99[
        (merged_99["label_source"] == "stage1_seed")
        & (merged_99["hc_label"] == "Macrophages")
    ]
    mac_100 = merged_100[
        (merged_100["label_source"] == "stage1_seed")
        & (merged_100["hc_label"] == "Macrophages")
    ]
    asma_100 = merged_100[
        (merged_100["label_source"] == "stage1_seed")
        & (merged_100["hc_label"] == "aSMA+ cells")
    ]

    assert len(mac_99) == 80
    assert len(mac_100) == 80
    assert len(asma_100) == 160

    # At len=100, Macrophages (nh=2 < 10) hits mature_al cap: 0.30 * 2.0 * 8 / 80 = 0.06
    expected_mac_cap = (0.30 * 2.0 * 8.0) / 80.0
    assert float(mac_100["sample_weight"].max()) <= expected_mac_cap + 1e-9
    assert float(mac_100["sample_weight"].sum()) <= 0.30 * 2.0 * 8.0 + 1e-9
    assert float(mac_100["sample_weight"].mean()) < 0.25 * float(mac_99["sample_weight"].mean())

    # Class with nh=0 and 160 seeds hits the 0.05 floor under mature_al (0.03 -> 0.05)
    assert float(asma_100["sample_weight"].max()) <= 0.05 + 1e-9


def test_umbrella_hierarchy_rare_gmm_wildcard_precedence_and_stage3_router() -> None:
    """Verify umbrella hierarchy, symmetric controls, rare GMM, Bayes prior, and Stage 3 router."""
    nan = np.nan
    prior = pd.DataFrame(
        {
            "CD45": [0.0, 0.0, 0.0, nan, nan, nan, nan, nan, nan, 1.0],
            "CD3": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0],
            "CD4": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, nan, 1.0, 0.0, 0.0],
            "CD20": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "CD56": [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "CD11c": [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, nan, 0.0, 0.0, 0.0],
            "CD68": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            "aSMA": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "CK": [0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "PD-L1": [nan, 0.0, 1.0, nan, nan, nan, nan, nan, nan, nan],
        },
        index=pd.Index(
            [
                "aSMA+ cells",
                "Epithelial cells",
                "PD-L1+ Tumour cells",
                "B cells",
                "CD56+ cells",
                "CD11c+ cells",
                "Macrophages",
                "CD4+ T cells",
                "Other T cells",
                "Other Immune cells",
            ],
            name="CellTypes",
        ),
    )

    # 1. Explicit + implicit umbrella hierarchy and symmetric negative controls
    hierarchy = _infer_prior_hierarchy(prior)
    assert "Epithelial cells" in hierarchy["PD-L1+ Tumour cells"]
    assert "Other T cells" in hierarchy["CD4+ T cells"]
    for immune_child in (
        "B cells",
        "CD56+ cells",
        "CD11c+ cells",
        "Macrophages",
        "CD4+ T cells",
        "Other T cells",
    ):
        assert "Other Immune cells" in hierarchy[immune_child]
        assert pd.isna(prior.loc[immune_child, "CD45"])
    assert "Other Immune cells" not in hierarchy["Epithelial cells"]
    assert "Other Immune cells" not in hierarchy["aSMA+ cells"]

    neg_ctrls = _symmetric_neg_ctrls(prior, list(prior.columns))
    for sub_m in ("CD20", "CD3", "CD4", "CD56", "CD11c", "CD68"):
        assert "CD45" not in neg_ctrls[sub_m]
        assert sub_m not in neg_ctrls["CD45"]
    assert "CK" in neg_ctrls["CD45"] and "aSMA" in neg_ctrls["CD45"]

    # 2. Low-range [0, 1] auto-adapted cofactor + already_arcsinh linear-photon EB gain
    rng = np.random.default_rng(202612)
    df_cytof = pd.DataFrame(
        {
            "cell_id": np.arange(200),
            "file": ["Core_1"] * 200,
            "CK": np.concatenate([rng.uniform(0.75, 1.15, 100), rng.uniform(0.0, 0.05, 100)]),
            "CD20": np.concatenate([rng.uniform(0.0, 0.05, 100), rng.uniform(0.75, 1.15, 100)]),
        },
    )
    df_cytof.attrs["intensity_scale"] = "raw_linear"
    prior_2 = pd.DataFrame(
        {"CK": [1.0, 0.0], "CD20": [0.0, 1.0]},
        index=pd.Index(["Epithelial cells", "B cells"], name="CellTypes"),
    )
    cal_cytof = fit_prior_calibrator(df_cytof, prior_2, cofactor=5.0, random_state=42)
    assert 0.2 <= float(cal_cytof["cofactor"]) < 1.0

    raw_eb = pd.DataFrame(
        {
            "cell_id": np.arange(300),
            "file": ["Ref_1"] * 100 + ["Ref_2"] * 100 + ["Hot_2x"] * 100,
            "CK": np.concatenate(
                [
                    rng.normal(200.0, 10.0, 50),
                    rng.uniform(0.5, 2.0, 50),
                    rng.normal(200.0, 10.0, 50),
                    rng.uniform(0.5, 2.0, 50),
                    rng.normal(400.0, 20.0, 50),
                    rng.uniform(1.0, 4.0, 50),
                ]
            ),
            "CD20": np.concatenate(
                [
                    rng.uniform(0.5, 2.0, 50),
                    rng.normal(180.0, 10.0, 50),
                    rng.uniform(0.5, 2.0, 50),
                    rng.normal(180.0, 10.0, 50),
                    rng.uniform(1.0, 4.0, 50),
                    rng.normal(360.0, 20.0, 50),
                ]
            ),
        }
    )
    z_eb = raw_eb.copy()
    z_eb[["CK", "CD20"]] = np.arcsinh(raw_eb[["CK", "CD20"]] / 5.0)
    aligner_z = fit_eb_core_aligner(
        z_eb.iloc[:200], prior_2, cofactor=5.0, already_arcsinh=True
    )
    aligned_z, diag_z = apply_eb_core_aligner(
        z_eb, aligner_z, cofactor=5.0, already_arcsinh=True
    )
    hot_gain = float(diag_z.set_index("file").loc["Hot_2x", "gain"])
    assert 0.45 <= hot_gain <= 0.65
    hot_lin = 5.0 * np.sinh(aligned_z.loc[aligned_z["file"] == "Hot_2x", "CK"].iloc[:50])
    assert float(np.median(hot_lin)) == pytest.approx(200.0 * hot_gain / 0.5, rel=0.15)

    # 3. Synthetic cohort: rare CD56 (0.6%), umbrella B/Other Immune, CD4+ T/Other T, Mac/DC
    rows: List[Dict[str, Any]] = []
    specs = [
        ("Epithelial cells", 1400, {"CK": 48.0}),
        ("PD-L1+ Tumour cells", 120, {"CK": 48.0, "PD-L1": 28.0}),
        ("aSMA+ cells", 500, {"aSMA": 52.0}),
        ("B cells", 320, {"CD45": 35.0, "CD20": 42.0}),
        ("CD4+ T cells", 360, {"CD45": 34.0, "CD3": 32.0, "CD4": 26.0}),
        ("Other T cells", 120, {"CD45": 32.0, "CD3": 32.0}),
        ("Macrophages", 140, {"CD45": 9.0, "CD68": 50.0}),
        ("Macrophages", 90, {"CD45": 11.0, "CD68": 48.0, "CD11c": 34.0}),
        ("CD11c+ cells", 110, {"CD45": 26.0, "CD11c": 36.0}),
        ("CD56+ cells", 28, {"CD45": 14.0, "CD56": 34.0}),
        ("Other Immune cells", 160, {"CD45": 34.0}),
        ("Unassigned", 900, {}),
    ]
    cid = 0
    for gt_lbl, n_cls, hi_map in specs:
        for _ in range(n_cls):
            row: Dict[str, Any] = {
                "cell_id": cid,
                "file": f"Core_{(cid % 2) + 1}",
                "voron_x": float((cid % 80) * 25),
                "voron_y": float((cid // 80) * 25),
                "GROUP": gt_lbl,
            }
            for mk in prior.columns:
                if mk in hi_map:
                    row[mk] = float(max(1.0, rng.normal(hi_map[mk], 3.0)))
                elif mk == "CD56":
                    # Skewed autofluorescence tail on CD56- cells that stays well below 34.0
                    row[mk] = float(rng.lognormal(0.35, 0.45))
                else:
                    row[mk] = float(rng.uniform(0.1, 1.8))
            rows.append(row)
            cid += 1
    df_cohort = pd.DataFrame(rows)

    pheno = HITLEnsemblePhenotyper(
        prior=prior,
        mode="fast_preset",
        sample_col="file",
        model_names=("random_forest",),
        min_cells_per_type=20,
        min_cells_rare_boost=12,
    )
    assert pheno.config.include_prior_features is False
    assert pheno.config.arcsinh_cofactor == pytest.approx(5.0)
    pheno.fit(df_cohort, sample_col="file")

    # Stage 2 models are de-leaked and carry exact Bayes seed->cohort prior adjustment
    assert not any(is_derived_prior_feature(f) for f in pheno.stage2_result_.feature_names)
    rf_cal = pheno.stage2_result_.models["random_forest"]
    assert rf_cal.train_priors_ is not None and rf_cal.target_priors_ is not None
    assert not np.allclose(rf_cal.train_priors_, rf_cal.target_priors_)

    # Explicit include_prior_features=True remains honored when requested
    s1_with_prior = run_stage1_seed_selection(
        df_cohort.iloc[:400],
        prior,
        config=HITLEnsembleConfig(include_prior_features=True, min_cells_per_type=10),
        build_adata=False,
    )
    assert any(is_derived_prior_feature(c) for c in s1_with_prior.df_eb.columns)

    pred_res = pheno.predict(df_cohort, sample_col="file")
    preds = pred_res.labels.to_numpy(dtype=str)
    gt = df_cohort["GROUP"].to_numpy(dtype=str)

    # Umbrella recovery: B cells and CD4+ T cells are not stolen by Other Immune / Other T
    assert float((preds[gt == "B cells"] == "B cells").mean()) >= 0.92
    assert float((preds[gt == "CD4+ T cells"] == "CD4+ T cells").mean()) >= 0.92
    assert float((preds[gt == "Other Immune cells"] == "Other Immune cells").mean()) >= 0.85

    # Rare CD56 precision & zero CK/aSMA/CD3 contamination
    cd56_pred = preds == "CD56+ cells"
    assert int(cd56_pred.sum()) <= 45
    assert float((gt[cd56_pred] == "CD56+ cells").mean()) >= 0.75
    assert not np.isin(gt[cd56_pred], ["Epithelial cells", "aSMA+ cells", "CD4+ T cells"]).any()

    # Asymmetric wildcard co-expression: CD68+ CD11c+ double-positive cells resolve to Macrophages
    dp_mac_mask = (gt == "Macrophages") & (df_cohort["CD11c"].to_numpy() > 20.0)
    assert float((preds[dp_mac_mask] == "Macrophages").mean()) >= 0.95
    assert int((preds == "CD11c+ cells").sum()) < int((preds == "Macrophages").sum())

    # 4. Stage 3 direct router verification + unreviewed_low_policy / auto_assign_pan_negative parity
    cal_df = pheno.cal_thresh_df_
    assert cal_df is not None
    cls_names = list(pheno.stage2_result_.class_names)
    le = LabelEncoder()
    le.classes_ = np.asarray(cls_names, dtype=object)

    # Craft 5 cells where tree mock predicts a biologically invalid top class:
    # 0: CD68+ CD11c+ predicted CD11c+ cells -> routed to Macrophages
    # 1: CK+ CD56+ CD45- predicted CD56+ cells -> routed to Epithelial cells
    # 2: CD3+ CD4- predicted CD4+ T cells -> routed to Other T cells
    # 3: CD45+ sub-lineage-negative predicted B cells -> routed to Other Immune cells
    # 4: Pan-negative predicted Epithelial cells -> routed to Unassigned (or kept when auto_assign=False)
    router_probes = pd.DataFrame(
        [
            {"cell_id": 1, "CD45": 10.0, "CD68": 55.0, "CD11c": 40.0},
            {"cell_id": 2, "CK": 55.0, "CD56": 38.0, "CD45": 0.2},
            {"cell_id": 3, "CD45": 35.0, "CD3": 38.0, "CD4": 0.2},
            {"cell_id": 4, "CD45": 38.0, "CD20": 0.2},
            {"cell_id": 5, "CD45": 0.2, "CK": 0.2},
        ]
    )
    for mk in prior.columns:
        if mk not in router_probes.columns:
            router_probes[mk] = 0.2
    for mf in ("area", "sphericity", "elongation"):
        router_probes[mf] = 1.0

    wrong_tops = [
        "CD11c+ cells",
        "CD56+ cells",
        "CD4+ T cells",
        "B cells",
        "Epithelial cells",
    ]
    p_router = np.full((5, len(cls_names)), 0.01 / max(len(cls_names) - 1, 1), dtype=float)
    for r_i, w_cls in enumerate(wrong_tops):
        p_router[r_i, cls_names.index(w_cls)] = 0.90
        # Give second-highest probability to ambiguous tie on row 4 for policy test
    p_router = p_router / p_router.sum(axis=1, keepdims=True)
    mock_m = {"m1": _MockLinearModel(p_router), "m2": _MockLinearModel(p_router)}
    les_r = {k: le for k in mock_m}
    fmap_r = {k: list(prior.columns) for k in mock_m}

    routed_df, _, _ = predict_ensemble_with_triage(
        router_probes,
        mock_m,
        les_r,
        fmap_r,
        cal_thresh_df=cal_df,
        prior=prior,
        auto_assign_pan_negative=True,
    )
    assert list(routed_df["ensemble_label"]) == [
        "Macrophages",
        "Epithelial cells",
        "Other T cells",
        "Other Immune cells",
        "Unassigned",
    ]

    no_pan_df, _, _ = predict_ensemble_with_triage(
        router_probes,
        mock_m,
        les_r,
        fmap_r,
        cal_thresh_df=cal_df,
        prior=prior,
        auto_assign_pan_negative=False,
        unreviewed_low_policy="ambiguous",
    )
    assert no_pan_df.loc[4, "ensemble_label"] == "Ambiguous"
    rev_amb_no_pan = initialize_review_table(
        no_pan_df,
        config=HITLEnsembleConfig(auto_assign_pan_negative=False, unreviewed_low_policy="ambiguous"),
    )
    assert rev_amb_no_pan.loc[4, "final_phenotype"] == "Ambiguous"
    rev_amb_pan = initialize_review_table(
        routed_df,
        config=HITLEnsembleConfig(auto_assign_pan_negative=True, unreviewed_low_policy="ambiguous"),
    )
    assert rev_amb_pan.loc[4, "final_phenotype"] == "Unassigned"


def test_bimodal_valley_guard_umbrella_coexpression_and_moderate_retention() -> None:
    """Verify clean bimodal valley guard, umbrella/conjunctive co-expression dominance, and Stage 3 moderate retention."""
    rng = np.random.default_rng(20261217)
    nan = np.nan
    prior = pd.DataFrame(
        {
            "CD45": [0.0, nan, nan, nan, nan, 1.0],
            "CD3": [0.0, 0.0, 0.0, 1.0, 1.0, 0.0],
            "CD4": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            "CD20": [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            "CD56": [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            "CD11c": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "CD68": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "CK": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        },
        index=pd.Index(
            [
                "Epithelial cells",
                "B cells",
                "CD56+ cells",
                "CD4+ T cells",
                "Other T cells",
                "Other Immune cells",
            ],
            name="CellTypes",
        ),
    )
    prior.loc["CD11c+ cells"] = [nan, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    prior.loc["Macrophages"] = [nan, 0.0, nan, 0.0, 0.0, nan, 1.0, 0.0]

    # 1. Clean abundant bimodal marker (20% positive with broad skewed mode) stays at the bimodal
    # valley rather than having a 3-GMM split the positive mode in half.
    abundant_pool = np.concatenate(
        [
            rng.uniform(0.0, 0.05, 1600),
            rng.normal(0.55, 0.14, 700),
            rng.normal(2.20, 0.45, 450),
            rng.normal(3.35, 0.25, 250),
        ]
    )
    tau_ab = _fit_2comp_threshold(abundant_pool, np.random.RandomState(42), 42)
    assert 0.90 <= tau_ab <= 1.85

    # 2. Umbrella dominance (CK+ CD56+ CD45- -> Epithelial, while CD45-dim NK with mild CK bleed
    # below excl_CK stays CD56+) + conjunctive 2-marker CD4+ T dominance over 1-marker CD11c+
    # + moderate single-lineage retention (0.85 * tau_CK, zero competing markers, high consensus -> LOW Epithelial).
    cal_df = pd.DataFrame(
        {
            "marker": list(prior.columns),
            "final_pos_threshold_z": [1.4, 1.3, 1.6, 1.5, 1.4, 1.5, 1.8, 1.4],
            "soft_excl_anchor_z": [1.5, 1.5, 1.8, 1.8, 1.4, 1.7, 1.8, 2.0],
            "scale_z": [1.0, 1.0, 0.9, 1.0, 0.9, 0.9, 1.0, 1.2],
            "pct_positive": [20.0, 18.0, 12.0, 9.0, 1.0, 4.0, 3.5, 36.0],
            "cofactor": [5.0] * len(prior.columns),
        }
    )
    def _to_raw(z: float) -> float:
        return float(np.sinh(z) * 5.0)

    probes = pd.DataFrame(
        [
            # 0: Neuroendocrine tumor CK >> excl_CK, CD56 >> tau_CD56, CD45 absent -> Epithelial cells
            {"cell_id": 10, "CK": _to_raw(2.9), "CD56": _to_raw(2.7), "CD45": _to_raw(0.1)},
            # 1: Tumor-infiltrating NK: CD56 bright, CD45 dim (0.8*tau), mild CK bleed (< excl_CK) -> CD56+ cells
            {"cell_id": 11, "CK": _to_raw(1.6), "CD56": _to_raw(2.8), "CD45": _to_raw(1.1)},
            # 2: CD3+ CD4+ T cell with CD11c spillover, mis-scored as CD11c+ -> routed to CD4+ T cells
            {"cell_id": 12, "CD45": _to_raw(2.2), "CD3": _to_raw(2.4), "CD4": _to_raw(2.5), "CD11c": _to_raw(1.9)},
            # 3: Moderate unconflicted Epithelial cell (Z_CK = 0.85 * tau_CK = 1.19), zero competing markers -> retained LOW
            {"cell_id": 13, "CK": _to_raw(1.19)},
            # 4: Moderate rare CD56 (Z_CD56 = 0.85 * tau_CD56 = 1.19, pct_positive=1.0%) -> NOT retained, routed Unassigned
            {"cell_id": 14, "CD56": _to_raw(1.19)},
        ]
    )
    for mk in prior.columns:
        if mk not in probes.columns:
            probes[mk] = 0.05
    probes = probes.fillna(0.05)

    cal_res = apply_prior_calibrator(
        probes,
        {
            "markers": list(prior.columns),
            "cofactor": 5.0,
            "tau_z": dict(zip(cal_df["marker"], cal_df["final_pos_threshold_z"])),
            "excl_z": dict(zip(cal_df["marker"], cal_df["soft_excl_anchor_z"])),
            "scale_z": dict(zip(cal_df["marker"], cal_df["scale_z"])),
            "calibration_df": cal_df,
        },
    )
    _, valid_s1 = compute_prior_similarity_scores(cal_res, prior)
    assert bool(valid_s1.loc[0, "Epithelial cells"]) and not bool(valid_s1.loc[0, "CD56+ cells"])
    assert bool(valid_s1.loc[1, "CD56+ cells"])
    assert bool(valid_s1.loc[2, "CD4+ T cells"]) and not bool(valid_s1.loc[2, "CD11c+ cells"])

    cls_names = sorted(str(c) for c in prior.index)
    le = LabelEncoder()
    le.classes_ = np.asarray(cls_names, dtype=object)
    top_preds = ["CD56+ cells", "CD56+ cells", "CD11c+ cells", "Epithelial cells", "CD56+ cells"]
    probs = np.full((len(probes), len(cls_names)), 0.02, dtype=float)
    for r_i, t_cls in enumerate(top_preds):
        probs[r_i, cls_names.index(t_cls)] = 0.86
    probs = probs / probs.sum(axis=1, keepdims=True)
    models = {"m1": _DeterministicMockModel(probs), "m2": _DeterministicMockModel(probs)}
    les = {k: le for k in models}
    fmap = {k: list(prior.columns) for k in models}

    out_df, _, _ = predict_ensemble_with_triage(
        probes, models, les, fmap, cal_thresh_df=cal_df, prior=prior
    )
    assert list(out_df["ensemble_label"]) == [
        "Epithelial cells",
        "CD56+ cells",
        "CD4+ T cells",
        "Epithelial cells",
        "Unassigned",
    ]
    assert out_df.loc[3, "confidence_level"] == "LOW"
    assert "subthreshold_weak_support" in str(out_df.loc[3, "triage_flags"])
    rev_df = initialize_review_table(out_df, config=HITLEnsembleConfig())
    assert rev_df.loc[3, "final_phenotype"] == "Epithelial cells"
    assert rev_df.loc[4, "final_phenotype"] == "Unassigned"


