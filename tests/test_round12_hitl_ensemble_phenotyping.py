"""Comprehensive Round 12 test suite for the 4-stage HITL Ensemble Phenotyping system.

Covers:
1. schema_bridge & adata_io (marker detection, role classification, regionprops morphology
   derivation, multi-sample ObjectNumber restarts, GatingHierarchyNode & fallback priors,
   .xlsx/.csv prior IO, and .h5ad AnnData round-trips).
2. stage1_seeds (hierarchical calibrator tau_z/excl_z/scale_z/parents, multi-core EB
   alignment + single-FOV & disabled-EB fallbacks, cosine similarity & stratified seeds).
3. stage2_models & adapter (XGBoost, CatBoost, LightGBM, Random Forest across fast_preset
   and optuna n_trials=2, TemperatureCalibrator T>=1.0, bundle save/load, lazy
   HITLEnsemblePhenotyper contract, and guarded real-artifact compatibility).
4. stage3_ensemble & stage4_active_learning (diversity/quality weighting, zero-vote guard,
   all 6 triage flags, HUMAN_VERIFIED/VERIFIED_UNASSIGNED locks, pairwise boundary-tie
   graduation decay, dim-class decay, Novel_APC_Subset discovery, and dry_run vs live).
5. PyQt5 GUI (PhenotyperPanelWidget 4x2 8-tab nav, context-aware pop-up routing, quick
   pipeline + 6-column propagation, PhenotyperDiagnosticDialog discovery,
   PriorMarkerMatrixWidget cycling, and HITLEnsembleStudioDialog Stage 1-5 + FOV crop +
   canvas jump + adjudication + AL retrain + PublicationPlotStudioDialog handoff).
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QComboBox
from sklearn.preprocessing import LabelEncoder

from iris_phenotyper.base import PhenotypingPredictionResult
from iris_phenotyper.hitl_ensemble import (
    MIN_SIMILARITY_MARGIN,
    MODEL_NAMES,
    HITLEnsembleConfig,
    HITLEnsemblePhenotyper,
    Stage2Result,
    TemperatureCalibrator,
    apply_eb_core_aligner,
    apply_prior_calibrator,
    build_initial_cohort_adata,
    build_prior_from_rules,
    classify_default_channel_roles,
    compute_al_graduation_support,
    compute_prior_similarity_scores,
    detect_available_markers,
    extract_dataframe_view,
    fit_eb_core_aligner,
    fit_prior_calibrator,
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
from iris_viewer.core.context import AppContext
from iris_viewer.core.state import ViewerAppState
from iris_viewer.widgets.phenotyping.diagnostics_dialog import PhenotyperDiagnosticDialog
from iris_viewer.widgets.phenotyping.ensemble_inspector_widgets import PriorMarkerMatrixWidget
from iris_viewer.widgets.phenotyping.ensemble_studio_dialog import HITLEnsembleStudioDialog
from iris_viewer.widgets.phenotyping.hierarchy import GatingHierarchyNode
from iris_viewer.widgets.phenotyping.panel import PhenotyperPanelWidget


class _DummySignal:
    def __init__(self) -> None:
        self._callbacks: List[Any] = []

    def connect(self, fn: Any) -> None:
        self._callbacks.append(fn)

    def emit(self, event: Any = None) -> None:
        for cb in list(self._callbacks):
            cb(event)


class _DummyLayer:
    def __init__(self, data: Any, name: str, layer_type: str = "image", **kwargs: Any) -> None:
        self.data = data
        self.name = name
        self.layer_type = layer_type
        self.visible = bool(kwargs.get("visible", True))
        self.scale = kwargs.get("scale", (1.0, 1.0))
        self.translate = kwargs.get("translate", (0.0, 0.0))
        self.metadata = dict(kwargs.get("metadata") or {})
        self.colormap = kwargs.get("colormap", "gray")
        self.contrast_limits = list(kwargs.get("contrast_limits", [0.0, 1.0]))
        self.gamma = float(kwargs.get("gamma", 1.0))
        self.opacity = float(kwargs.get("opacity", 1.0))
        self.blending = kwargs.get("blending", "translucent")
        self.interpolation2d = kwargs.get("interpolation2d", "nearest")
        self.edge_color = kwargs.get("edge_color", "#FFFFFF")
        self.edge_width = kwargs.get("edge_width", 1.0)
        self.face_color = kwargs.get("face_color", "transparent")
        self.mode = "pan_zoom"
        self.events = SimpleNamespace(
            data=_DummySignal(),
            visible=_DummySignal(),
            colormap=_DummySignal(),
            contrast_limits=_DummySignal(),
        )


class _FakeLayerList(list):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.selection = SimpleNamespace(active=None)

    def __contains__(self, item: Any) -> bool:
        if isinstance(item, str):
            return any(lyr.name == item for lyr in self)
        return super().__contains__(item)

    def __getitem__(self, item: Any) -> Any:
        if isinstance(item, str):
            for lyr in self:
                if lyr.name == item:
                    return lyr
            raise KeyError(item)
        return super().__getitem__(item)


class _FakeViewer:
    def __init__(self) -> None:
        self.layers = _FakeLayerList()
        self.camera = SimpleNamespace(center=(32.0, 32.0), zoom=1.0)
        self.grid = SimpleNamespace(enabled=False)
        self.mouse_drag_callbacks: List[Any] = []

    def add_points(self, data: Any, name: str = "Points", **kwargs: Any) -> _DummyLayer:
        lyr = _DummyLayer(data, name=name, layer_type="points", **kwargs)
        self.layers.append(lyr)
        return lyr

    def add_image(self, data: Any, name: str = "Image", **kwargs: Any) -> _DummyLayer:
        lyr = _DummyLayer(data, name=name, layer_type="image", **kwargs)
        self.layers.append(lyr)
        return lyr

    def add_shapes(self, data: Any, name: str = "Shapes", **kwargs: Any) -> _DummyLayer:
        lyr = _DummyLayer(data, name=name, layer_type="shapes", **kwargs)
        self.layers.append(lyr)
        return lyr

    def reset_view(self) -> None:
        pass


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


def _make_gui_scene(
    n_per_sample: int = 36,
    *,
    seed: int = 19,
) -> Tuple[pd.DataFrame, List[str], np.ndarray, np.ndarray, AppContext]:
    """Create a 2-sample GUI cohort plus (6, 64, 64) FOV image, mask, and fake viewer."""
    rng = np.random.default_rng(seed)
    rows: List[Dict[str, Any]] = []
    for s_idx, sample_name in enumerate(("Sample_A", "Sample_B")):
        for obj_num in range(1, n_per_sample + 1):
            bucket = (obj_num - 1) % 3
            grid_i = (obj_num - 1) % 6
            px = float(8 + (grid_i % 3) * 18)
            py = float(8 + (grid_i // 3) * 24)
            is_ambig = obj_num in (1, 2) and s_idx == 0
            cd3 = float(rng.normal(24.0, 2.0)) if bucket == 0 else float(rng.normal(0.4, 0.15))
            cd20 = float(rng.normal(24.0, 2.0)) if bucket == 1 else float(rng.normal(0.4, 0.15))
            ck = float(rng.normal(26.0, 2.0)) if bucket == 2 else float(rng.normal(0.4, 0.15))
            if is_ambig:
                cd3, cd20, ck = 14.0, 14.0, 0.4
            rows.append(
                {
                    "ObjectNumber": obj_num,
                    "Image": sample_name,
                    "Pos_X": px,
                    "Pos_Y": py,
                    "area": 100.0,
                    "perimeter": 36.0,
                    "major_axis_length": 12.0,
                    "minor_axis_length": 10.0,
                    "eccentricity": 0.5,
                    "DAPI_mean": 30.0,
                    "CD3_mean": max(0.05, cd3),
                    "CD20_mean": max(0.05, cd20),
                    "CK_mean": max(0.05, ck),
                    "Ref_CellType": ["T cells", "B cells", "Epithelial cells"][bucket],
                }
            )

    df = pd.DataFrame(rows)
    markers = ["DAPI", "CD3", "CD20", "CK"]
    img = rng.uniform(0.1, 1.0, size=(len(markers), 64, 64)).astype(np.float32)
    mask = np.zeros((64, 64), dtype=np.int32)
    for idx in range(6):
        r0 = 4 + (idx // 3) * 24
        c0 = 4 + (idx % 3) * 18
        mask[r0 : r0 + 10, c0 : c0 + 10] = idx + 1
        img[0, r0 : r0 + 10, c0 : c0 + 10] = 25.0
        img[1 + (idx % 3), r0 : r0 + 10, c0 : c0 + 10] = 20.0

    state = ViewerAppState()
    state.features_df = df
    state.master_df = df.copy()
    state.current_mapped_df = df.copy()
    state.resolved_dfs = {
        "Sample_A": df[df["Image"] == "Sample_A"].copy(),
        "Sample_B": df[df["Image"] == "Sample_B"].copy(),
    }
    state.markers = list(markers)
    state.raw_image = img
    state.current_mask = mask
    state.current_sample_name = "Sample_A"
    state.multi_sample_images = {"Sample_A": img, "Sample_B": img}
    state.masks_map = {"Sample_A": mask, "Sample_B": mask}

    combo_ref = QComboBox()
    combo_ref.addItems(["Ref_CellType"])
    cw = SimpleNamespace(combo_ref=combo_ref)
    viewer = _FakeViewer()
    ctx = AppContext(viewer=viewer, state=state, control_widget=cw)
    return df, markers, img, mask, ctx


# ---------------------------------------------------------------------------
# 1. schema_bridge & adata_io
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# 2. stage1_seeds
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# 3. stage2_models & adapter (plus guarded real-artifact test)
# ---------------------------------------------------------------------------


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
        assert cal_mdl.temperature_ >= 1.0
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

    # HITLEnsemblePhenotyper contract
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


def test_real_artifacts_legacy_temperature_calibrator_and_stage3_compat():
    """Verify legacy model_utils.TemperatureCalibrator unpickles and runs Stage 3."""
    models_dir = Path("/Users/wwu/Documents/cellphenotyping/IRIS/outputs/models")
    prior_path = Path("/Users/wwu/Documents/cellphenotyping/IRIS/data/prior_marker_info.xlsx")
    cohort_path = Path("/Users/wwu/Documents/cellphenotyping/IRIS/outputs/results/iris_cohort.h5ad")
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


# ---------------------------------------------------------------------------
# 4. stage3_ensemble & stage4_active_learning
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# 5. PyQt5 GUI (PhenotyperPanelWidget, Diagnostics, PriorMatrix, StudioDialog)
# ---------------------------------------------------------------------------


def test_phenotyper_panel_hitl_quick_pipeline_and_diagnostics_gui(qapp):
    """Verify 8-tab panel, header pop-out routing, 6-column propagation, and diagnostics."""
    df, markers, _, _, ctx = _make_gui_scene(n_per_sample=36)
    panel = PhenotyperPanelWidget(ctx=ctx)
    panel.set_data(df=df, markers=markers)

    # Verify 4x2 nav grid & HITL Ensemble at index 2
    assert len(panel.nav_buttons) == 4
    assert len(panel.dl_nav_buttons) == 4
    assert [b.text() for b in panel.nav_buttons] == [
        "Manual Gating",
        "Clustering",
        "HITL Ensemble",
        "ASTIR",
    ]
    assert [b.text() for b in panel.dl_nav_buttons] == [
        "MAPS",
        "STELLAR",
        "CellSighter",
        "Nimbus",
    ]
    assert panel.stack.count() == 8
    assert panel.btn_diagnostics_popout.text() == "\u2922 Pop-up Window"

    # Switch to tab 0 -> Pop-up opens PhenotyperDiagnosticDialog
    panel.all_nav_buttons[0].click()
    qapp.processEvents()
    diag_popup = panel.open_diagnostics_dialog()
    assert isinstance(diag_popup, PhenotyperDiagnosticDialog)
    diag_popup.close()

    # Switch to tab 2 -> Seed gating & run quick Stage 1-3 pipeline
    panel.btn_nav_hitl_ensemble.click()
    qapp.processEvents()
    assert panel.stack.currentIndex() == 2

    panel.btn_hitl_seed_gating.click()
    qapp.processEvents()
    assert "Populated" in panel.lbl_hitl_prior_status.text()

    panel.combo_hitl_mode.setCurrentText("Fast Calibrated Preset")
    panel.btn_run_hitl.click()
    qapp.processEvents()

    expected_cols = [
        "HITL_Ensemble_CellType",
        "HITL_Ensemble_CellType_Confidence",
        "HITL_Ensemble_CellType_Agreement",
        "HITL_Ensemble_CellType_ConfidenceLevel",
        "HITL_Ensemble_CellType_TriageReason",
        "HITL_Ensemble_CellType_IsLowConf",
    ]
    for col in expected_cols:
        assert col in df.columns
        assert col in ctx.state.master_df.columns
        assert col in ctx.state.current_mapped_df.columns
        assert col in ctx.state.resolved_dfs["Sample_A"].columns
    assert ctx.control_widget.combo_ref.findText("HITL_Ensemble_CellType") >= 0
    assert "HITL Ensemble applied" in panel.lbl_hitl_status.text()

    # PhenotyperDiagnosticDialog discovery of HITL_Ensemble_CellType & _IsLowConf
    diag = PhenotyperDiagnosticDialog(df=df, ctx=ctx)
    cat_cols = [diag.combo_conc_a.itemText(i) for i in range(diag.combo_conc_a.count())]
    conf_cols = [diag.combo_conf_col.itemText(i) for i in range(diag.combo_conf_col.count())]
    novel_cols = [diag.combo_novel_col.itemText(i) for i in range(diag.combo_novel_col.count())]
    assert "HITL_Ensemble_CellType" in cat_cols
    assert "HITL_Ensemble_CellType_Confidence" in conf_cols
    assert "HITL_Ensemble_CellType_IsLowConf" in novel_cols

    diag.combo_conf_col.setCurrentText("HITL_Ensemble_CellType_Confidence")
    diag.combo_novel_col.setCurrentText("HITL_Ensemble_CellType_IsLowConf")
    diag._render_confidence_tab()
    assert "Mean" in diag.lbl_conf_summary.text()

    # Context-aware header Pop-up on tab 2 opens HITLEnsembleStudioDialog
    studio_popup = panel.open_diagnostics_dialog()
    assert isinstance(studio_popup, HITLEnsembleStudioDialog)

    diag.close()
    panel.close()
    qapp.processEvents()


def test_hitl_studio_dialog_end_to_end_gui_and_pub_studio(qapp):
    """Verify PriorMatrixWidget cycling, Stage 1-4 Studio flow, FOV crop, jump, AL, & Studio."""
    # 1. PriorMarkerMatrixWidget cell cycling (1 -> 0 -> NaN -> 1)
    pmw = PriorMarkerMatrixWidget()
    init_prior = pd.DataFrame(
        {"CD3": [1.0, 0.0], "CD20": [0.0, 1.0]},
        index=pd.Index(["T cells", "B cells"], name="CellTypes"),
    )
    pmw.set_prior(init_prior, all_markers=["CD3", "CD20"])
    pmw._on_cell_clicked(0, 0)  # 1 -> 0
    assert pmw.get_prior().iloc[0, 0] == 0.0
    pmw._on_cell_clicked(0, 0)  # 0 -> NaN (Ignore)
    assert np.isnan(pmw.get_prior().iloc[0, 0])
    pmw._on_cell_clicked(0, 0)  # NaN -> 1
    assert pmw.get_prior().iloc[0, 0] == 1.0

    assert pmw.add_phenotype("NK cells") is True
    assert pmw.set_unset_to_zero() == 2
    assert (pmw.get_prior().loc["NK cells"] == 0.0).all()
    pmw.close()

    # 2. Full HITLEnsembleStudioDialog integrated with PhenotyperPanelWidget
    df, markers, _, _, ctx = _make_gui_scene(n_per_sample=45)
    panel = PhenotyperPanelWidget(ctx=ctx)
    panel.set_data(df=df, markers=markers)
    panel.btn_nav_hitl_ensemble.click()
    qapp.processEvents()

    studio = panel.open_ensemble_studio_dialog(stage_index=0)
    assert isinstance(studio, HITLEnsembleStudioDialog)
    assert studio.tabs.count() == 5

    # Seed prior & run Stage 1
    studio.seed_prior_from_gating()
    studio.spin_min_seeds.setValue(10)
    studio._on_run_stage1_clicked()
    qapp.processEvents()
    assert studio.stage1_res is not None
    assert studio.stage1_res.summary["n_seeds"] >= 15

    # Run Stage 2 (fast_preset, no outer CV for speed)
    studio.chk_outer_cv.setChecked(False)
    studio.combo_stage2_mode.setCurrentText("Fast Calibrated Preset")
    studio._on_run_stage2_clicked()
    qapp.processEvents()
    assert studio.stage2_res is not None
    assert studio.table_stage2_metrics.rowCount() == 4

    # Run Stage 3 (tight agreement / prob margin so some LOW cells enter queue)
    studio.spin_agree_thresh.setValue(0.80)
    studio.spin_top2_margin.setValue(0.30)
    studio._on_run_stage3_clicked()
    qapp.processEvents()
    assert studio.stage3_res is not None
    assert studio.df_working is not None

    # Switch to Stage 4 (tab index 3) and inspect queue + filters (Individual Cells mode)
    studio.show_stage_tab(3)
    qapp.processEvents()
    studio.combo_queue_mode.setCurrentText("Individual Cells")
    studio.combo_review_status.setCurrentText("All")
    studio.combo_review_sample.setCurrentText("Sample_A")
    studio.combo_review_sort.setCurrentText("Conflict Score")
    qapp.processEvents()
    assert studio.table_review_queue.rowCount() > 0

    # Verify Stage 4 Quantitative Profile, Locate on Slide, and native IRIS Canvas Patch Grid
    studio.table_review_queue.selectRow(0)
    studio._inspect_queue_row(0)
    qapp.processEvents()
    assert len(studio.stage4_quant_profile.fig.axes) == 2

    assert studio.btn_locate_on_slide.isEnabled() is True
    studio.btn_locate_on_slide.click()
    qapp.processEvents()
    selected_row = studio._resolve_active_cell_row()
    assert selected_row is not None
    assert selected_row.get("file") == "Sample_A"
    assert "HITL Selected Cell" in ctx.viewer.layers
    assert ctx.viewer.camera.zoom >= 4.0

    # Project All Micro-Clusters onto ctx.viewer and exit cleanly
    assert studio.show_on_iris_canvas("All Micro-Clusters") is True
    qapp.processEvents()
    assert studio.canvas_grid_ctrl.is_active is True
    assert studio.btn_exit_canvas_grid.isEnabled() is True
    assert any(lyr.name.startswith("Patch Grid - ") for lyr in ctx.viewer.layers)
    assert studio.exit_iris_canvas_grid() is True
    qapp.processEvents()
    assert studio.canvas_grid_ctrl.is_active is False
    assert not any(lyr.name.startswith("Patch Grid - ") for lyr in ctx.viewer.layers)
    assert "HITL Selected Cell" in ctx.viewer.layers

    # Adjudicate cells: Accept Candidate, Assign Runner-Up, Mark Unassigned, Novel Phenotype
    studio.table_review_queue.selectRow(0)
    studio.btn_accept_candidate.click()
    if studio.table_review_queue.rowCount() > 1:
        studio.table_review_queue.selectRow(1)
        studio.btn_assign_runner_up.click()
    if studio.table_review_queue.rowCount() > 2:
        studio.table_review_queue.selectRow(2)
        studio.btn_mark_unassigned.click()
    if studio.table_review_queue.rowCount() > 4:
        studio.table_review_queue.selectRow(3)
        studio.combo_adjudicate_label.setCurrentText("Novel_APC_Subset")
        studio.btn_apply_review_label.click()
        studio.table_review_queue.selectRow(4)
        studio.combo_adjudicate_label.setCurrentText("Novel_APC_Subset")
        studio.btn_apply_review_label.click()
    qapp.processEvents()

    reviewed_mask = studio.df_working["review_status"].astype(str) == "reviewed"
    assert int(reviewed_mask.sum()) >= 1

    # Run Iterative Active-Learning Retrain (live) & check convergence table
    studio.chk_al_dry_run.setChecked(False)
    studio.btn_run_al_retrain.click()
    qapp.processEvents()
    assert studio.review_round == 1
    assert len(studio.convergence_df) >= 2
    assert studio.table_conv_history.rowCount() >= 2

    # Open Figure Studio across tabs 0..4 and verify clean rendering
    for tab_idx in range(5):
        studio.show_stage_tab(tab_idx)
        qapp.processEvents()
        if tab_idx == 3 and studio.stage4_quant_profile._last_args is None:
            studio.combo_review_status.setCurrentText("All")
            if studio.table_review_queue.rowCount() > 0:
                studio._inspect_queue_row(0)
        pub = studio.open_publication_studio()
        assert pub is not None
        assert bool(pub.windowFlags() & Qt.Window)
        pub.close()

    panel.close()
    qapp.processEvents()
