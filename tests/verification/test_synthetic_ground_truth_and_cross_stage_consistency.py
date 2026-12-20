"""Cross-stage analytical oracle and end-to-end verification tests for IRIS.

Covers:
1. All 7 analytical synthetic phantoms via ``iris_common.synthetic_phantoms``
2. Subprocess headless CLI execution (``iris verify-ground-truth --json --strict``)
3. Dense & sparse AnnData ``.h5ad`` serialization round-trips
4. Live Qt Studio dialogs, Matplotlib Artists, FDR ``q_value`` significance brackets,
   diagnostics concordance, sample-balanced marker expression, manual gating,
   Source Data ``.xlsx`` workbooks, and ``run_spatial_batch_export`` parity (< 1e-9)
5. Headless ``napari.Viewer(show=False)`` spatial ROI/lumen & phenotype overlay parity
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

from iris_common.synthetic_phantoms import (
    build_phantom_1_subcellular_compartments,
    build_phantom_2_phenotyping_evaluation,
    build_phantom_3_density_and_rois,
    build_phantom_4_proportions_clr_diversity,
    build_phantom_5_spatial_interactions,
    build_phantom_6_cellular_neighborhoods,
    build_phantom_7_cohort_statistics_and_fdr,
    verify_all_synthetic_ground_truth,
    verify_h5ad_roundtrip_and_batch_export,
    verify_phantom_1_subcellular_compartments,
    verify_phantom_2_phenotyping_evaluation,
    verify_phantom_3_density_and_rois,
    verify_phantom_4_proportions_clr_diversity,
    verify_phantom_5_spatial_interactions,
    verify_phantom_6_cellular_neighborhoods,
    verify_phantom_7_cohort_statistics_and_fdr,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"


def _subproc_env() -> Dict[str, str]:
    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC_DIR}{os.pathsep}{existing_pp}" if existing_pp else str(SRC_DIR)
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    return env


def _collect_bar_heights(fig: Any) -> List[float]:
    heights: List[float] = []
    for ax in fig.axes:
        for patch in ax.patches:
            h = float(patch.get_height())
            if math.isfinite(h):
                heights.append(h)
    return heights


def _collect_axes_texts(fig: Any) -> List[str]:
    texts: List[str] = []
    for ax in fig.axes:
        for txt in ax.texts:
            s = txt.get_text().strip()
            if s:
                texts.append(s)
    return texts


def test_headless_phantoms_1_through_7_and_summary():
    """Every individual analytical phantom and unified suite runner must pass."""
    spec1 = build_phantom_1_subcellular_compartments()
    assert spec1["raw_image"].shape == (4, 96, 96)
    res1 = verify_phantom_1_subcellular_compartments(spec1)
    assert res1["passed"], f"phantom_1 failed checks: {[c for c in res1['checks'] if not c['passed']]}"

    for verifier in (
        verify_phantom_2_phenotyping_evaluation,
        verify_phantom_3_density_and_rois,
        verify_phantom_4_proportions_clr_diversity,
        verify_phantom_5_spatial_interactions,
        verify_phantom_6_cellular_neighborhoods,
        verify_phantom_7_cohort_statistics_and_fdr,
        verify_h5ad_roundtrip_and_batch_export,
    ):
        res = verifier()
        failed = [c for c in res["checks"] if not c["passed"]]
        assert res["passed"], f"{res['name']} failed checks: {failed}"

    summary = verify_all_synthetic_ground_truth(verbose=False)
    failed_all = [c for c in summary["checks"] if not c["passed"]]
    assert summary["all_passed"], f"Ground-truth failures: {failed_all}"
    assert summary["passed_count"] == summary["total_count"]
    assert summary["total_count"] >= 20


def test_iris_verify_ground_truth_cli_headless_isolation_and_json(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI ``iris verify-ground-truth --json --strict`` must run lazily without GUI/heavy deps."""
    probe_code = (
        "import sys; "
        "import iris_viewer.main as m; "
        "import iris_common.synthetic_phantoms as sp; "
        "forbidden = ('PyQt5', 'PyQt6', 'PySide2', 'PySide6', 'qtpy', 'napari', "
        "'matplotlib', 'torch', 'tensorflow'); "
        "loaded = [k for k in sys.modules if k.split('.')[0] in forbidden]; "
        "assert not loaded, f'Unexpected heavy/GUI imports: {loaded}'"
    )
    proc_iso = subprocess.run(
        [sys.executable, "-c", probe_code],
        env=_subproc_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )
    assert proc_iso.returncode == 0, f"stderr={proc_iso.stderr}\nstdout={proc_iso.stdout}"

    import iris_common.synthetic_phantoms as synth_mod
    from iris_viewer.main import main as iris_cli_main

    capsys.readouterr()
    with pytest.raises(SystemExit) as help_exc:
        iris_cli_main(["verify-ground-truth", "--help"])
    assert help_exc.value.code in (0, None)
    help_out = capsys.readouterr().out
    assert "--json" in help_out and "--strict" in help_out

    stub_report = {
        "all_passed": True,
        "passed_count": 50,
        "total_count": 50,
        "suites": [{"name": f"suite_{i}", "passed": True, "elapsed_s": 0.01} for i in range(8)],
        "checks": [],
        "elapsed_s": 0.08,
    }
    monkeypatch.setattr(synth_mod, "verify_all_synthetic_ground_truth", lambda verbose=False: stub_report)
    capsys.readouterr()
    rc_strict = iris_cli_main(["verify-ground-truth", "--strict"])
    assert rc_strict == 0
    assert "[PASS] 50/50 checks passed" in capsys.readouterr().out

    capsys.readouterr()
    rc = iris_cli_main(["verify-ground-truth", "--json", "--strict"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["all_passed"] is True
    assert payload["passed_count"] == payload["total_count"] == 50
    assert len(payload["suites"]) == 8


def test_h5ad_dense_and_sparse_roundtrip_fidelity(tmp_path: Path):
    """Dense & sparse .h5ad serialization must preserve Group, Sample, and categorical '' cleanly."""
    import scipy.sparse as sp

    from iris_common.anndata_io import (
        anndata_to_dataframe,
        read_spatial_anndata,
        write_spatial_anndata,
    )

    p4 = build_phantom_4_proportions_clr_diversity()
    df = p4["df"].copy()
    df["Sample"] = df["Image"]
    df["CD3_mean"] = np.linspace(1.0, 5.0, len(df))
    df["PanCK_mean"] = np.linspace(10.0, 20.0, len(df))
    df.loc[df["cell_type"] == "Unassigned", "cell_type"] = ""
    df["cell_type"] = pd.Categorical(
        df["cell_type"],
        categories=["CD8_T", "CD4_T", "Tumor", "B_cell", ""],
    )
    df["Group"] = pd.Categorical(df["Group"])
    df["Image"] = pd.Categorical(df["Image"])

    dense_path = tmp_path / "dense.h5ad"
    write_spatial_anndata(df, dense_path)
    ad_dense = read_spatial_anndata(dense_path)
    df_dense = anndata_to_dataframe(ad_dense)

    assert "Group" in df_dense.columns and "Sample" in df_dense.columns
    assert list(df_dense["Group"].astype(str)) == list(df["Group"].astype(str))
    assert int((ad_dense.obs["cell_type"].astype(str) == "").sum()) == 10
    assert int((ad_dense.obs["cell_type"].astype(str) == "nan").sum()) == 0
    cd3_col = "CD3" if "CD3" in df_dense.columns else "CD3_mean"
    assert np.allclose(df_dense[cd3_col].to_numpy(dtype=float), df["CD3_mean"].to_numpy(dtype=float), atol=1e-6)

    # Sparse X round-trip
    ad_sparse = ad_dense.copy()
    ad_sparse.X = sp.csr_matrix(ad_sparse.X)
    sparse_path = tmp_path / "sparse.h5ad"
    write_spatial_anndata(ad_sparse, sparse_path)
    ad_sparse_rt = read_spatial_anndata(sparse_path)
    assert sp.issparse(ad_sparse_rt.X)
    df_sparse_rt = anndata_to_dataframe(ad_sparse_rt)
    assert int((df_sparse_rt["cell_type"].astype(str) == "").sum()) == 10
    panck_col = "PanCK" if "PanCK" in df_sparse_rt.columns else "PanCK_mean"
    assert np.allclose(df_sparse_rt[panck_col].to_numpy(dtype=float), df["PanCK_mean"].to_numpy(dtype=float), atol=1e-6)


def test_publication_studio_fdr_brackets_q_vs_p():
    """Live draw_significance_brackets must use FDR q_value ('ns' for A vs C, '***'/'**' for A vs B)."""
    from matplotlib.figure import Figure

    from iris_common.engine.statistics import run_group_comparison
    from iris_common.widgets.publication_studio import PlotStyleConfig, draw_significance_brackets

    p7 = build_phantom_7_cohort_statistics_and_fdr()
    stats_list = run_group_comparison(
        p7["df"],
        "metric",
        "Group",
        test="mann_whitney",
        correction="fdr_bh",
        pairs=p7["expected"]["pairs_vs_a"],
    )

    # Default stars mode must honor q_value (Group_A vs Group_C: p<0.05 -> q>0.05 -> "ns")
    fig_q = Figure()
    ax_q = fig_q.add_subplot(111)
    x_pos = {"Group_A": 0.0, "Group_B": 1.0, "Group_C": 2.0, "Group_D": 3.0}
    y_max = {"Group_A": 20.0, "Group_B": 50.0, "Group_C": 22.0, "Group_D": 21.0}
    drawn_q = draw_significance_brackets(
        ax_q,
        stats_list,
        x_pos,
        y_max,
        config=PlotStyleConfig(p_display_mode="stars", hide_ns=False),
    )
    labels_q = {frozenset((d["group_a"], d["group_b"])): d["label"] for d in drawn_q}
    assert labels_q[frozenset(("Group_A", "Group_C"))] == "ns"
    assert labels_q[frozenset(("Group_A", "Group_B"))].startswith("***")

    # Explicit stars_p raw p-value mode preserves pre-FDR distinction
    fig_p = Figure()
    ax_p = fig_p.add_subplot(111)
    drawn_p = draw_significance_brackets(
        ax_p,
        stats_list,
        x_pos,
        y_max,
        config=PlotStyleConfig(p_display_mode="stars_p", hide_ns=False),
    )
    labels_p = {frozenset((d["group_a"], d["group_b"])): d["label"] for d in drawn_p}
    assert labels_p[frozenset(("Group_A", "Group_C"))] == "*"


def test_cross_stage_density_studio_widget_and_xlsx_oracle(qapp: Any, tmp_path: Path):
    """Engine -> CellDensityWidget -> CellDensityStudioDialog -> Source Data .xlsx must match < 1e-9."""
    from iris_analyzer.density import DensityResult, compute_cell_density
    from iris_analyzer.widgets.density_widget import CellDensityStudioDialog, CellDensityWidget
    from iris_common.engine.statistics import run_group_comparison

    p3 = build_phantom_3_density_and_rois()
    p7 = build_phantom_7_cohort_statistics_and_fdr()
    exp = p3["expected"]

    # Auto concave hull cohort via CellDensityWidget + Studio
    widget = CellDensityWidget()
    try:
        widget.set_data(
            p3["df_hull"],
            sample_col="Image",
            image_shapes=p3["image_shapes"],
            group_map=p3["group_map_hull"],
            scale_factor=1.0,
            scale_calibrated=True,
        )
        widget.spin_alpha.setValue(0.30)
        res_widget = widget.compute_density()
        assert res_widget is not None

        res_engine = compute_cell_density(
            p3["df_hull"],
            sample_col="Image",
            scale_factor=1.0,
            image_shapes=p3["image_shapes"],
            group_map=p3["group_map_hull"],
            alpha_ratio=0.30,
            unit="mm2",
        )

        # Cross-check dense S1 sample matches auto_concave_hull with 5 um outward cell-radius buffer
        expected_s1_buf_density = 9.0 / exp["S1_buffered_concave_hull_area_mm2"]
        w_s1 = res_widget.replicates_df[
            (res_widget.replicates_df["Image"] == "S1_dense")
            & (res_widget.replicates_df["cell_type"] == "Tumor")
        ].iloc[0]
        e_s1 = res_engine.replicates_df[
            (res_engine.replicates_df["Image"] == "S1_dense")
            & (res_engine.replicates_df["cell_type"] == "Tumor")
        ].iloc[0]
        assert np.isclose(w_s1["Density"], expected_s1_buf_density, rtol=1e-3)
        assert np.isclose(w_s1["Density"], e_s1["Density"], atol=1e-9)

        # Also check live Studio Tab 1 significance brackets honor FDR q_value ('ns' on A vs C!)
        fdr_stats = run_group_comparison(
            p7["df"],
            "metric",
            "Group",
            test="mann_whitney",
            correction="fdr_bh",
            pairs=p7["expected"]["pairs_vs_a"],
        ).to_dataframe()
        fdr_stats["cell_type"] = "Tumor"
        fdr_reps = p7["df"][["Image", "Group"]].drop_duplicates().copy()
        fdr_reps["Sample"] = fdr_reps["Image"]
        fdr_reps["ROI"] = "Whole Sample"
        fdr_reps["cell_type"] = "Tumor"
        fdr_reps["Count"] = p7["df"].groupby("Image")["metric"].mean().reindex(fdr_reps["Image"]).to_numpy()
        fdr_reps["Area_um2"] = 1000000.0
        fdr_reps["Area_mm2"] = 1.0
        fdr_reps["Density"] = fdr_reps["Count"]
        fdr_reps["Unit"] = "cells/mm2"
        fdr_res = DensityResult(
            summary_df=res_engine.summary_df.copy(),
            replicates_df=fdr_reps,
            roi_areas_df=res_engine.roi_areas_df.copy(),
            stats_df=fdr_stats,
            cell_types=["Tumor"],
            unit_label="cells/mm2",
            metadata={"unit": "mm2"},
        )

        dlg = CellDensityStudioDialog(res_engine)
        try:
            dlg.render_all_tabs()
            qapp.processEvents()
            heights = _collect_bar_heights(dlg.active_figure())
            assert any(np.isclose(h, expected_s1_buf_density, rtol=1e-3) for h in heights), (
                f"Expected ~{expected_s1_buf_density:.1f}/mm2 bar in Density Studio tab 0, got heights={heights}"
            )
            dlg.tabs.setCurrentIndex(1)
            qapp.processEvents()
            _ = dlg.active_figure()

            xlsx_path = tmp_path / "density_studio.xlsx"
            dlg.export_source_data_to_path(xlsx_path)
            sheets = pd.read_excel(xlsx_path, sheet_name=None)
            rep_sheet = sheets["Sample_Replicates"]
            merged_rep = pd.merge(
                rep_sheet,
                res_engine.replicates_df,
                on=["Image", "cell_type"],
                suffixes=("_xlsx", "_eng"),
            )
            assert np.allclose(merged_rep["Density_xlsx"], merged_rep["Density_eng"], atol=1e-9)
        finally:
            dlg.close()
            dlg.deleteLater()
            qapp.processEvents()

        # Verify live Studio Tab 1 renders 'ns' for Group_A vs Group_C despite raw p < 0.05
        dlg_fdr = CellDensityStudioDialog(fdr_res)
        try:
            if hasattr(dlg_fdr, "sidebar"):
                dlg_fdr.sidebar.chk_show_stats_brackets.setChecked(True)
                dlg_fdr.sidebar.chk_hide_ns.setChecked(False)
            if hasattr(dlg_fdr, "chk_stats_annotations"):
                dlg_fdr.chk_stats_annotations.setChecked(True)
            if hasattr(dlg_fdr, "chk_hide_ns"):
                dlg_fdr.chk_hide_ns.setChecked(False)
            dlg_fdr.tabs.setCurrentIndex(1)
            dlg_fdr.render_all_tabs()
            qapp.processEvents()
            tab1_texts = _collect_axes_texts(dlg_fdr.active_figure())
            assert any(t.startswith("***") for t in tab1_texts)
            assert "ns" in tab1_texts
        finally:
            dlg_fdr.close()
            dlg_fdr.deleteLater()
            qapp.processEvents()
    finally:
        widget.close()
        widget.deleteLater()
        qapp.processEvents()


def test_cross_stage_proportion_and_interaction_studios_and_xlsx(qapp: Any, tmp_path: Path):
    """Proportion & Interaction Studios + Widgets + XLSX exports must match Engine < 1e-9."""
    from iris_analyzer.interactions import (
        compute_nearest_neighbor_distances,
        run_pairwise_interactions,
    )
    from iris_analyzer.proportion import compute_cell_proportions
    from iris_analyzer.widgets.interactions_widget import (
        PairwiseInteractionStudioDialog,
        PairwiseInteractionsWidget,
    )
    from iris_analyzer.widgets.proportion_widget import (
        CellProportionStudioDialog,
        CellProportionWidget,
    )

    p4 = build_phantom_4_proportions_clr_diversity()
    p5 = build_phantom_5_spatial_interactions()

    # Proportions widget + Include Unassigned checkbox + Studio + XLSX
    p_widget = CellProportionWidget()
    try:
        p_widget.set_data(p4["df"], sample_col="Image")
        assert hasattr(p_widget, "chk_include_unassigned")
        p_widget.chk_include_unassigned.setChecked(False)
        res_prop = compute_cell_proportions(
            p4["df"],
            sample_col="Image",
            group_map=p4["group_map"],
            pseudocount=0.25,
            include_unassigned=False,
        )
        p_dlg = CellProportionStudioDialog(res_prop)
        try:
            p_dlg.render_all_tabs()
            qapp.processEvents()
            xlsx_p = tmp_path / "proportion_studio.xlsx"
            p_dlg.export_source_data_to_path(xlsx_p)
            p_sheets = pd.read_excel(xlsx_p, sheet_name=None)
            rep_s = p_sheets["Sample_Replicates"]
            s1_tumor = rep_s[(rep_s["Image"] == "S1") & (rep_s["cell_type"] == "Tumor")].iloc[0]
            assert np.isclose(float(s1_tumor["clr"]), p4["expected"]["s1_clr_eps_025"]["Tumor"], atol=1e-9)
            assert np.isclose(float(s1_tumor["percentage"]), 50.0, atol=1e-9)
        finally:
            p_dlg.close()
            p_dlg.deleteLater()
            qapp.processEvents()
    finally:
        p_widget.close()
        p_widget.deleteLater()
        qapp.processEvents()

    # Interactions + balanced NND Tab 5 + XLSX
    res_int = run_pairwise_interactions(
        p5["df_lattice"],
        sample_col="Image",
        mode="radius",
        radius_um=15.0,
        microns_per_pixel=1.0,
        n_permutations=50,
        method="classical",
        random_state=42,
    )
    res_nnd = compute_nearest_neighbor_distances(
        p5["df_nnd"],
        cell_type_col="cell_type",
        sample_col="Image",
        scale_factor=1.0,
        calibrated=True,
    )
    i_widget = PairwiseInteractionsWidget()
    try:
        i_widget.set_data(p5["df_nnd"], sample_col="Image")
        i_dlg = PairwiseInteractionStudioDialog(res_int, df=p5["df_nnd"])
        try:
            i_dlg.render_all_tabs()
            # Ensure balanced NND result matches expected 70.0
            assert np.isclose(float(res_nnd.pair_matrix.loc["SourceX", "TargetY"]), 70.0, atol=1e-9)
            xlsx_i = tmp_path / "interactions_studio.xlsx"
            i_dlg.export_source_data_to_path(xlsx_i)
            i_sheets = pd.read_excel(xlsx_i, sheet_name=None)
            sum_sheet = i_sheets["Summary_Data"]
            row_bb = sum_sheet[
                (sum_sheet["source_type"] == "DimerB") & (sum_sheet["target_type"] == "DimerB")
            ].iloc[0]
            obs_bb = float(row_bb["observed_count"])
            exp_bb = float(row_bb["expected_count"])
            expected_sym_lfc = math.log2((obs_bb + 0.5) / (exp_bb + 0.5))
            assert np.isclose(float(row_bb["log2_fc"]), expected_sym_lfc, atol=1e-9)
            assert np.isclose(
                float(row_bb["log2_fc"]),
                float(res_int.log2fc_matrix.loc["DimerB", "DimerB"]),
                atol=1e-9,
            )
            assert np.isclose(
                float(row_bb["log2_fc"]),
                p5["expected"]["dimer_bb_symmetric_log2fc"],
                atol=0.10,
            )
        finally:
            i_dlg.close()
            i_dlg.deleteLater()
            qapp.processEvents()
    finally:
        i_widget.close()
        i_widget.deleteLater()
        qapp.processEvents()


def test_cross_stage_neighborhood_rename_studio_and_diagnostics(qapp: Any, tmp_path: Path):
    """Neighborhood Studio rename parity, Diagnostics unannotated filtering, Marker balanced mean & gating."""
    import iris_analyzer.neighborhoods as cn_mod
    from iris_analyzer.widgets.neighborhoods_widget import CellularNeighborhoodStudioDialog
    from iris_viewer.widgets.marker_expression.dialog import MarkerExpressionDialog
    from iris_viewer.widgets.phenotyping.diagnostics_dialog import PhenotyperDiagnosticDialog
    from iris_viewer.widgets.phenotyping.sample_impact_dialog import SampleImpactDialog

    # 1. Neighborhood Studio after CN rename
    p6 = build_phantom_6_cellular_neighborhoods()
    cn_res = cn_mod.run_moving_window_cn(
        p6["df"],
        sample_col="Image",
        window_mode="knn",
        k_neighbors=6,
        n_niches=2,
        cluster_method="kmeans",
        compute_coordination=True,
        n_permutations=20,
        random_state=42,
    )
    tumor_cn = str(cn_res.log2_enrichment_df["Tumor"].idxmax())
    immune_cn = [str(x) for x in cn_res.log2_enrichment_df.index if str(x) != tumor_cn][0]
    rename_fn = cn_mod.rename_cellular_neighborhood_result
    renamed = rename_fn(cn_res, {immune_cn: "TLS Niche", tumor_cn: "Tumor Core"}) or cn_res

    cn_dlg = CellularNeighborhoodStudioDialog(renamed)
    try:
        cn_dlg.render_all_tabs()
        qapp.processEvents()
        xlsx_cn = tmp_path / "cn_studio.xlsx"
        cn_dlg.export_source_data_to_path(xlsx_cn)
        cn_sheets = pd.read_excel(xlsx_cn, sheet_name=None)
        rep_cn = cn_sheets["Sample_Replicates"]
        assert set(renamed.replicates_df["Cellular_Neighborhood"].astype(str).unique()) == {
            "TLS Niche",
            "Tumor Core",
        }
        assert set(rep_cn["Cellular_Neighborhood"].astype(str).unique()) == {"TLS Niche", "Tumor Core"}
    finally:
        cn_dlg.close()
        cn_dlg.deleteLater()
        qapp.processEvents()

    # 2. PhenotyperDiagnosticDialog concordance: filters unannotated "", NaN, "nan" gt, maps NaN pred
    p2 = build_phantom_2_phenotyping_evaluation()
    diag = PhenotyperDiagnosticDialog(p2["df_cohort"])
    try:
        conc = diag.compute_concordance("gt_label", "pred_label")
        assert conc["n_cells"] == p2["expected"]["filtered_annotated_count"]
        assert np.isclose(conc["accuracy"], p2["expected"]["annotated_nan_pred_expected_accuracy"], atol=1e-9)
    finally:
        diag.close()
        diag.deleteLater()
        qapp.processEvents()

    # 3. VIS-4 MarkerExpressionDialog sample-balanced cohort mean: (100 + 0)/2 = 50.0, NOT 99.01
    df_me = pd.DataFrame(
        {
            "Image": ["S1"] * 100 + ["S2"],
            "cell_type": ["T_cell"] * 101,
            "CD3_mean": [100.0] * 100 + [0.0],
        }
    )
    me_dlg = MarkerExpressionDialog(
        df_me,
        markers=["CD3"],
        celltype_col="cell_type",
        current_dataset="All Samples",
    )
    try:
        me_dlg.recompute_and_render()
        qapp.processEvents()
        assert me_dlg.cached_matrix is not None
        assert np.isclose(float(me_dlg.cached_matrix.loc["T_cell", "CD3"]), 50.0, atol=1e-9)
    finally:
        me_dlg.close()
        me_dlg.deleteLater()
        qapp.processEvents()

    # 4. SampleImpactDialog retains 0-parent-cell sample
    df_imp = pd.DataFrame(
        {
            "Image": ["S_full"] * 4 + ["S_empty"] * 4,
            "CD3_mean": [10.0, 20.0, 30.0, 40.0, 5.0, 5.0, 5.0, 5.0],
            "CD8_mean": [10.0, 20.0, 30.0, 40.0, 5.0, 5.0, 5.0, 5.0],
        }
    )
    pos_mask = np.array([True, True, False, False, False, False, False, False])
    parent_mask = np.array([True, True, True, True, False, False, False, False])
    imp_dlg = SampleImpactDialog()
    try:
        imp_dlg.update_distribution(
            df_imp,
            pos_mask,
            "CD3+CD8+",
            "CD3_mean",
            "CD8_mean",
            selected_samples=["S_full", "S_empty"],
            parent_mask=parent_mask,
            parent_label="Lymphocyte",
        )
        rows_dict = (
            getattr(imp_dlg, "current_stats", None)
            or getattr(imp_dlg, "last_rows", None)
            or getattr(imp_dlg, "_last_rows", None)
        )
        assert rows_dict is not None and len(rows_dict) > 0
        names = {r.get("sample") or r.get("Sample") for r in rows_dict}
        assert "S_empty" in names
    finally:
        imp_dlg.close()
        imp_dlg.deleteLater()
        qapp.processEvents()


def test_batch_export_dialog_parameter_parity_and_end_to_end_oracle(qapp: Any, tmp_path: Path):
    """IrisAnalyzerPanelWidget -> SpatialBatchExportDialog -> run_spatial_batch_export < 1e-9 parity."""
    from iris_analyzer.batch_export import SpatialBatchExportConfig, run_spatial_batch_export
    from iris_analyzer.density import compute_cell_density
    from iris_analyzer.proportion import compute_cell_proportions
    from iris_analyzer.widgets.analyzer_panel import IrisAnalyzerPanelWidget

    p4 = build_phantom_4_proportions_clr_diversity()
    df = p4["df"].copy()

    panel = IrisAnalyzerPanelWidget()
    try:
        panel.set_data(df, sample_col="Image")
        if hasattr(panel.proportion_widget, "spin_pseudocount"):
            panel.proportion_widget.spin_pseudocount.setValue(0.25)
        if hasattr(panel.proportion_widget, "chk_include_unassigned"):
            panel.proportion_widget.chk_include_unassigned.setChecked(True)
        if hasattr(panel.density_widget, "spin_alpha"):
            panel.density_widget.spin_alpha.setValue(0.50)
        if hasattr(panel.interactions_widget, "spin_permutations"):
            panel.interactions_widget.spin_permutations.setValue(250)

        dlg = panel.open_batch_export_dialog()
        try:
            dlg.edit_output_dir.setText(str(tmp_path / "dialog_export"))
            cfg_dialog = dlg.build_config()
            expected_pseudo = (
                float(panel.proportion_widget.spin_pseudocount.value())
                if hasattr(panel.proportion_widget, "spin_pseudocount")
                else 1e-4
            )
            assert np.isclose(getattr(cfg_dialog, "pseudocount"), expected_pseudo, atol=1e-9)
            assert bool(getattr(cfg_dialog, "include_unassigned")) is True
            assert np.isclose(getattr(cfg_dialog, "alpha_ratio"), 0.50, atol=1e-9)
            assert int(getattr(cfg_dialog, "n_permutations")) == 250
        finally:
            dlg.close()
            dlg.deleteLater()
            qapp.processEvents()
    finally:
        panel.close()
        panel.deleteLater()
        qapp.processEvents()

    exp_dir = tmp_path / "batch_parity"
    cfg = SpatialBatchExportConfig(
        output_dir=exp_dir,
        export_mode="results_only",
        run_density=True,
        run_proportions=True,
        run_interactions=True,
        run_neighborhoods=False,
        sample_col="Image",
        cell_type_col="cell_type",
        scale_factor=1.0,
        group_map=p4["group_map"],
        density_unit="mm2",
        pseudocount=0.25,
        include_unassigned=False,
        n_permutations=20,
    )
    bres = run_spatial_batch_export(df, cfg)
    assert not bres.errors
    assert bres.report_xlsx_path is not None and bres.report_xlsx_path.exists()

    tables_by_name = {p.name: p for p in bres.written_tables}
    eng_prop = compute_cell_proportions(
        df,
        sample_col="Image",
        group_map=p4["group_map"],
        pseudocount=0.25,
        include_unassigned=False,
    )
    eng_den = compute_cell_density(
        df,
        sample_col="Image",
        group_map=p4["group_map"],
        unit="mm2",
    )

    csv_clr = pd.read_csv(tables_by_name["clr_matrix.csv"], encoding="utf-8")
    merged_clr = pd.merge(csv_clr, eng_prop.clr_df, on="Image", suffixes=("_csv", "_eng"))
    assert np.allclose(merged_clr["B_cell_csv"], merged_clr["B_cell_eng"], atol=1e-9)
    assert np.allclose(merged_clr["Tumor_csv"], merged_clr["Tumor_eng"], atol=1e-9)

    csv_den = pd.read_csv(tables_by_name["density_replicates.csv"], encoding="utf-8")
    merged_den = pd.merge(csv_den, eng_den.replicates_df, on=["Image", "cell_type"], suffixes=("_csv", "_eng"))
    assert np.allclose(merged_den["Density_csv"], merged_den["Density_eng"], atol=1e-9)


def test_manual_gating_sample_scope_zscore_ddof1(qapp: Any):
    """ManualGatingWidget must respect active SampleScopeBar filtering cleanly and use ddof=1 SD."""
    from iris_common.widgets.sample_scope import SCOPE_ACTIVE, SCOPE_ALL, SCOPE_SELECTED
    from iris_viewer.core.context import AppContext
    from iris_viewer.core.state import ViewerAppState
    from iris_viewer.widgets.phenotyping.manual_gating import ManualGatingWidget

    df = pd.DataFrame(
        {
            "Image": ["S1"] * 4 + ["S2"] * 4,
            "DAPI_mean": [10.0, 20.0, 30.0, 40.0, 100.0, 200.0, 300.0, 400.0],
            "CD3_mean": [5.0, 10.0, 15.0, 20.0, 50.0, 60.0, 70.0, 80.0],
        }
    )
    state = ViewerAppState()
    state.master_df = df
    state.current_sample_name = "S1"
    ctx = AppContext(state=state)
    mg = ManualGatingWidget(ctx=ctx)
    try:
        mg.set_data(df, markers=["DAPI", "CD3"])
        mg.set_scope_samples(["S1", "S2"])
        mg.set_scope_samples(SCOPE_SELECTED, ["S1"], emit=True)
        if hasattr(mg, "scope_bar"):
            mg.scope_bar.set_scope_mode(SCOPE_ACTIVE, emit=True)
            mg.scope_bar.set_active_samples(["S1"], emit=True)
        qapp.processEvents()
        scoped = (
            mg.get_scoped_dataframe()
            if hasattr(mg, "get_scoped_dataframe")
            else mg._get_filtered_parent_data()
        )
        assert scoped is not None
        assert len(scoped) == 4
        assert set(scoped["Image"].astype(str).unique()) == {"S1"}

        # Sample-balanced core heterogeneity uses ddof=1 SD across samples:
        # Linear (Raw) with DAPI >= 25.0 and CD3 >= 12.0 -> S1=50.0% (2/4), S2=100.0% (4/4) -> 75.0% +/- 35.4%.
        mg.set_scope_samples(SCOPE_ALL, ["S1", "S2"], emit=True)
        mg.combo_scale.setCurrentText("Linear (Raw)")
        mg.combo_x.setCurrentText("DAPI")
        mg.combo_y.setCurrentText("CD3")
        mg.spin_tx.setValue(25.0)
        mg.spin_ty.setValue(12.0)
        mg._update_quality_readout()
        qapp.processEvents()
        hetero_text = mg.lbl_core_hetero.text()
        assert "75.0%" in hetero_text
        assert "35.4%" in hetero_text
    finally:
        mg.close()
        mg.deleteLater()
        qapp.processEvents()


def test_napari_spatial_overlays_voronoi_lumen_and_phenotypes(qapp: Any):
    """Napari Viewer(show=False) must render lumen-clipped Voronoi & DirectLabelColormap phenotypes."""
    import napari

    from iris_analyzer.density import compute_cell_density
    from iris_analyzer.graph import compute_clipped_voronoi_cells
    from iris_analyzer.widgets.density_widget import CellDensityWidget, SpatialCanvasContext
    from iris_viewer.app.services.multi_sample_service import MultiSampleService
    from iris_viewer.core.state import ViewerAppState

    p3 = build_phantom_3_density_and_rois()
    viewer = napari.Viewer(show=False)
    try:
        # 1. Verify lumen-clipped Voronoi preserves exclusion hole geometry and net areas
        v_res = compute_clipped_voronoi_cells(
            p3["df_roi"][p3["df_roi"]["Image"] == "S_lumen"].head(12),
            sample_col="Image",
            pixel_size_um=1.0,
            calibrated=True,
            max_cell_radius_um=250.0,
            rois=[p3["rois"][2]],
        )
        assert float(np.sum(v_res.areas_px2)) <= 120000.0 + 1e-6

        # 2. Verify CellDensityWidget renders Voronoi / density overlay cleanly in Napari
        d_widget = CellDensityWidget()
        try:
            d_ctx = SimpleNamespace(
                viewer=viewer,
                state=SimpleNamespace(
                    scale_factor=1.0,
                    scale_calibrated=True,
                    sample_layers_map={"S_lumen": []},
                    masks_map={},
                    multi_sample_images={},
                    current_sample_name="S_lumen",
                    selected_samples=["S_lumen"],
                ),
            )
            ctx = SpatialCanvasContext(
                active_samples=["S_lumen"],
                translations={"S_lumen": (0.0, 0.0)},
                scale_val=1.0,
                calibrated=True,
                clip_polygons_yx_by_sample={},
                image_shapes_by_sample={"S_lumen": (400, 400)},
            )
            assert ctx.active_samples == ["S_lumen"]
            d_widget.set_data(
                p3["df_roi"][p3["df_roi"]["Image"] == "S_lumen"],
                sample_col="Image",
                image_shapes={"S_lumen": (400, 400)},
                scale_factor=1.0,
                scale_calibrated=True,
                ctx=d_ctx,
            )
            d_widget.set_rois([p3["rois"][2]])
            d_res = compute_cell_density(
                p3["df_roi"][p3["df_roi"]["Image"] == "S_lumen"],
                sample_col="Image",
                rois=[p3["rois"][2]],
                unit="mm2",
            )
            assert d_res is not None
            d_widget.show_overlay_on_canvas()
            qapp.processEvents()
            assert len(viewer.layers) >= 1
        finally:
            d_widget.close()
            d_widget.deleteLater()
            qapp.processEvents()

        # 3. Verify MultiSampleService renders phenotypes without crashing across mask samples
        from iris_viewer.app.services.color_service import ColorService

        state = ViewerAppState()
        mask = np.zeros((32, 32), dtype=np.int32)
        mask[4:10, 4:10] = 1
        mask[16:22, 16:22] = 2
        state.masks_map = {"S1": mask}
        state.sample_layers_map = {"S1": []}
        state.master_df = pd.DataFrame(
            {
                "Image": ["S1", "S1"],
                "ObjectNumber": [1, 2],
                "Pos_X": [7.0, 19.0],
                "Pos_Y": [7.0, 19.0],
                "cell_type": ["Tumor", "T_cell"],
            }
        )
        ctx_p3 = SimpleNamespace(viewer=viewer, state=state)
        ctx_p3.color_service = ColorService(ctx_p3)
        ctx_p3.color_svc = ctx_p3.color_service
        svc = MultiSampleService(ctx_p3)
        svc.update_phenotypes_on_canvas()
        qapp.processEvents()
        assert len(viewer.layers) >= 2
    finally:
        viewer.close()
        qapp.processEvents()
