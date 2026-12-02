"""Strictly read-only end-to-end reproducibility verifier for IRIS benchmarks.

Performs four verification gates without modifying ``--data-dir``:
- Cohort & image integrity: pristine 29-column backups, (12, 12) lineage prior, cell/core counts, and 17-channel TIFF mask-bincount correlations across Blocks A/B/C.
- Workbook integrity & read-only IrisDataAdapter reload: 41-column workbooks (``Sheet1`` + ``Metrics_Summary``), 17-marker detection, zero unexpected nulls, and exact CSV alignment.
- Metric recomputation: exact agreement between saved prediction CSVs, ``cross_block_comparison.csv``, and Block A 6-method summaries.
- Live deterministic checks: Stage 1 GMM seeds, ASTIR seed=42, STELLAR Fold 0 seed=1, and optional 2-core live Nimbus V1.pt check.

Usage:
    python scripts/verify_reproducibility.py
    python scripts/verify_reproducibility.py --skip-live-inference
    python scripts/verify_reproducibility.py --json-out outputs/iris_verify.json
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import openpyxl
import pandas as pd

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from _cohort_utils import (
    APPENDED_COLS,
    BLOCK_A_METHOD_DIRS,
    HITL_SEED,
    OPTUNA_N_TRIALS,
    ORIGINAL_COL_COUNT,
    TECH_CHANNELS,
    compute_cohort_marker_z,
    default_benchmarks_dir,
    default_data_dir,
    evaluate_lineage_subset,
    evaluate_unassigned_recovery,
    get_block_specs,
    load_core_bbox_cropped,
    load_json,
    log_msg,
    resolve_fov_mask_ids_for_rows,
    resolve_nimbus_checkpoint,
    resolve_torch_device,
    verify_block_channel_order,
    write_json,
)
from sklearn.model_selection import GroupKFold

from iris_phenotyper.astir import ASTIRPhenotyper
from iris_phenotyper.hitl_ensemble import (
    HITLEnsembleConfig,
    run_stage1_seed_selection,
)
from iris_phenotyper.hitl_ensemble.schema_bridge import (
    clean_cell_features,
    load_prior_marker_info,
)
from iris_phenotyper.nimbus.pipeline import (
    compute_fov_channel_quantiles,
    load_nimbus_model,
    run_nimbus_on_arrays,
)
from iris_phenotyper.stellar import STELLARPhenotyper
from iris_viewer.io.data_adapter import IrisDataAdapter

_EXPECTED_BLOCK_TOTALS: Dict[str, int] = {
    "A": 163870,
    "B": 150808,
    "C": 176964,
}
_EXPECTED_BLOCK_LINEAGE: Dict[str, int] = {
    "A": 114948,
    "B": 96312,
    "C": 115215,
}
_EXPECTED_CORES: Dict[str, Tuple[int, int]] = {
    "A": (60, 58),
    "B": (62, 62),
    "C": (62, 62),
}


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Strictly read-only verification of IRIS cohort data, workbooks, and metrics."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=default_data_dir(),
        help="Path to TMA cohort directory (default: $IRIS_TEST_DIR or ../IRIS_Test).",
    )
    parser.add_argument(
        "--benchmarks-dir",
        type=Path,
        default=default_benchmarks_dir(),
        help="Path to external paper benchmarks directory (default: $IRIS_BENCHMARKS_DIR or ../IRIS_Benchmarks).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Torch compute device for live checks ('auto', 'mps', 'cuda', or 'cpu').",
    )
    parser.add_argument(
        "--skip-live-inference",
        action="store_true",
        help="Skip live in-memory Stage 1 / ASTIR / STELLAR / Nimbus determinism checks.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path outside --data-dir to write the JSON verification report.",
    )
    return parser


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _stream_verify_workbook_pair(
    block: str,
    upd_xlsx: Path,
    bk_xlsx: Path,
    expected_n: int,
    cores_imaged: List[str],
) -> Dict[str, Any]:
    """Stream-verify backup vs updated 41-col workbook without modifying either file."""
    wb_upd = None
    wb_bk = None
    try:
        wb_upd = openpyxl.load_workbook(upd_xlsx, read_only=True, data_only=True)
        wb_bk = openpyxl.load_workbook(bk_xlsx, read_only=True, data_only=True)
        assert wb_bk.sheetnames == ["Sheet1"], (
            f"Block {block} backup sheetnames {wb_bk.sheetnames} != ['Sheet1']"
        )
        assert wb_upd.sheetnames == ["Sheet1", "Metrics_Summary"], (
            f"Block {block} workbook sheetnames {wb_upd.sheetnames} != ['Sheet1', 'Metrics_Summary']"
        )
        ms_rows = list(wb_upd["Metrics_Summary"].iter_rows(min_row=1, max_row=5, values_only=True))
        assert len(ms_rows) >= 2, f"Block {block} Metrics_Summary is unexpectedly empty"

        ws_upd = wb_upd["Sheet1"]
        ws_bk = wb_bk["Sheet1"]
        upd_iter = ws_upd.iter_rows(values_only=True)
        bk_iter = ws_bk.iter_rows(values_only=True)

        bk_hdr = [c for c in next(bk_iter) if c is not None]
        upd_hdr = [c for c in next(upd_iter) if c is not None]
        assert len(bk_hdr) == ORIGINAL_COL_COUNT, (
            f"Block {block} backup header count {len(bk_hdr)} != {ORIGINAL_COL_COUNT}"
        )
        assert len(upd_hdr) == ORIGINAL_COL_COUNT + len(APPENDED_COLS), (
            f"Block {block} updated header count {len(upd_hdr)} != 41"
        )
        assert upd_hdr[:ORIGINAL_COL_COUNT] == bk_hdr, (
            f"Block {block} original 29 header columns differ from backup"
        )
        assert tuple(upd_hdr[ORIGINAL_COL_COUNT:]) == APPENDED_COLS, (
            f"Block {block} appended columns {upd_hdr[ORIGINAL_COL_COUNT:]} != {APPENDED_COLS}"
        )

        n_rows = 0
        appended_nulls = [0] * len(APPENDED_COLS)
        nimbus_blank_files: set[str] = set()

        for r_up, r_bk in zip(upd_iter, bk_iter):
            n_rows += 1
            if len(r_up) < 41:
                r_up = r_up + (None,) * (41 - len(r_up))
            assert r_up[:4] == r_bk[:4], (
                f"Block {block} row {n_rows} (file, x, y, GROUP) mismatch: {r_up[:4]} vs {r_bk[:4]}"
            )
            for j in range(12):
                val = r_up[29 + j]
                if val is None or (isinstance(val, str) and val.strip() == ""):
                    appended_nulls[j] += 1
                    if j in (10, 11):
                        nimbus_blank_files.add(str(r_up[0]))

        assert n_rows == expected_n, f"Block {block} row count {n_rows} != {expected_n}"
        assert next(upd_iter, None) is None, f"Block {block} updated Sheet1 has trailing rows"
        assert next(bk_iter, None) is None, f"Block {block} backup Sheet1 has trailing rows"

        if block == "A":
            assert appended_nulls[:10] == [0] * 10, (
                f"Block A unexpected nulls in cols 0..9: {appended_nulls[:10]}"
            )
            assert appended_nulls[10] == 16069 and appended_nulls[11] == 16069, (
                f"Block A Nimbus blank count mismatch: {appended_nulls[10:]}"
            )
            assert nimbus_blank_files == {"A1_r1c1_ALL_NM", "A1_r1c2_ALL_NM"}, (
                f"Block A Nimbus blanks outside unimaged cores: {nimbus_blank_files}"
            )
        else:
            assert appended_nulls == [0] * 12, (
                f"Block {block} unexpected nulls in appended cols: {appended_nulls}"
            )

        return {
            "n_rows": n_rows,
            "n_cols_backup": len(bk_hdr),
            "n_cols_updated": len(upd_hdr),
            "sheetnames_updated": list(wb_upd.sheetnames),
            "appended_nulls": appended_nulls,
            "imaged_cores_count": len(cores_imaged),
        }
    finally:
        if wb_upd is not None:
            wb_upd.close()
        if wb_bk is not None:
            wb_bk.close()


def _verify_workbook_csv_alignment(
    block: str,
    df_41: pd.DataFrame,
    block_dir: Path,
    cores_imaged: List[str],
) -> None:
    """Verify exact per-cell alignment between 41-col workbook and prediction CSVs."""
    file_arr = df_41["file"].astype(str).to_numpy()
    vx_arr = df_41["voron_x"].to_numpy(dtype=np.float64)
    vy_arr = df_41["voron_y"].to_numpy(dtype=np.float64)
    n_rows = len(df_41)

    def _check_coords(pred_df: pd.DataFrame, name: str) -> None:
        assert len(pred_df) == n_rows, f"Block {block} {name} rows {len(pred_df)} != {n_rows}"
        assert (pred_df["file"].astype(str).to_numpy() == file_arr).all(), (
            f"Block {block} {name} file mismatch vs workbook"
        )
        assert np.allclose(pred_df["voron_x"].to_numpy(dtype=np.float64), vx_arr), (
            f"Block {block} {name} voron_x mismatch vs workbook"
        )
        assert np.allclose(pred_df["voron_y"].to_numpy(dtype=np.float64), vy_arr), (
            f"Block {block} {name} voron_y mismatch vs workbook"
        )

    hitl_df = pd.read_csv(block_dir / "hitl_ensemble_predictions.csv")
    _check_coords(hitl_df, "hitl_ensemble")
    for wb_col, csv_col in (
        ("HITLEnsemble", "hitl_ensemble_label"),
        ("HITLEnsemble_OpenWorld", "hitl_ensemble_open_world_label"),
        ("HITLEnsemble_PriorOnly", "prior_only_label"),
    ):
        assert (df_41[wb_col].astype(str).to_numpy() == hitl_df[csv_col].astype(str).to_numpy()).all(), (
            f"Block {block} workbook {wb_col} differs from {csv_col}"
        )
    assert np.allclose(
        df_41["HITLEnsemble_Confidence"].to_numpy(dtype=np.float64),
        hitl_df["hitl_ensemble_confidence"].to_numpy(dtype=np.float64),
    )

    for m_key, wb_lbl, wb_conf in (
        ("maps", "MAPS", "MAPS_Confidence"),
        ("stellar", "STELLAR", "STELLAR_Confidence"),
        ("astir", "ASTIR", "ASTIR_Confidence"),
    ):
        m_df = pd.read_csv(block_dir / f"{m_key}_predictions.csv")
        _check_coords(m_df, m_key)
        assert (
            df_41[wb_lbl].astype(str).to_numpy() == m_df[f"{m_key}_label"].astype(str).to_numpy()
        ).all(), f"Block {block} workbook {wb_lbl} differs from {m_key}_predictions.csv"
        assert np.allclose(
            df_41[wb_conf].to_numpy(dtype=np.float64),
            m_df[f"{m_key}_confidence"].to_numpy(dtype=np.float64),
        )

    nim_df = pd.read_csv(block_dir / "nimbus_predictions.csv")
    if block == "A":
        matched = 0
        for core in cores_imaged:
            sub_idx = np.flatnonzero(file_arr == core)
            nim_sub = nim_df[nim_df["file"].astype(str) == core]
            assert len(nim_sub) == len(sub_idx)
            assert np.allclose(nim_sub["voron_x"].to_numpy(dtype=np.float64), vx_arr[sub_idx])
            assert np.allclose(nim_sub["voron_y"].to_numpy(dtype=np.float64), vy_arr[sub_idx])
            assert (
                df_41.iloc[sub_idx]["Nimbus"].astype(str).to_numpy()
                == nim_sub["nimbus_label"].astype(str).to_numpy()
            ).all()
            assert np.allclose(
                df_41.iloc[sub_idx]["Nimbus_Confidence"].to_numpy(dtype=np.float64),
                nim_sub["nimbus_confidence"].to_numpy(dtype=np.float64),
            )
            matched += len(sub_idx)
        assert matched == len(nim_df)
    else:
        _check_coords(nim_df, "nimbus")
        assert (
            df_41["Nimbus"].astype(str).to_numpy() == nim_df["nimbus_label"].astype(str).to_numpy()
        ).all()
        assert np.allclose(
            df_41["Nimbus_Confidence"].to_numpy(dtype=np.float64),
            nim_df["nimbus_confidence"].to_numpy(dtype=np.float64),
        )


def _recompute_block_and_pooled_metrics(
    data_dir: Path,
    prior_df: pd.DataFrame,
    lineage_classes: List[str],
    block_dfs: Dict[str, pd.DataFrame],
    block_z_dfs: Dict[str, pd.DataFrame],
) -> Dict[str, Any]:
    """Recompute Block A/B/C, Pooled_ABC, and Block A 6-method metrics from saved CSVs."""
    multi_dir = data_dir / "multi_block_abc"
    cbc_df = pd.read_csv(multi_dir / "cross_block_comparison.csv")
    assert set(cbc_df["block"]) == {"A", "B", "C", "Pooled_ABC"}

    pooled_true: Dict[str, List[np.ndarray]] = {
        m: []
        for m in ("HITLEnsemble", "MAPS", "STELLAR", "HITLEnsemble_PriorOnly", "ASTIR", "Nimbus")
    }
    pooled_pred: Dict[str, List[np.ndarray]] = {m: [] for m in pooled_true}
    pooled_un_z: Dict[str, List[pd.DataFrame]] = {m: [] for m in pooled_true}
    pooled_un_pred: Dict[str, List[np.ndarray]] = {m: [] for m in pooled_true}
    pooled_un_conf: Dict[str, List[np.ndarray]] = {m: [] for m in pooled_true}

    prior_cols = [str(c) for c in prior_df.columns]
    method_csv_specs = [
        ("HITLEnsemble", "hitl_ensemble_predictions.csv", "hitl_ensemble_label", "hitl_ensemble_open_world_label", "hitl_ensemble_confidence"),
        ("MAPS", "maps_predictions.csv", "maps_label", "maps_label", "maps_confidence"),
        ("STELLAR", "stellar_predictions.csv", "stellar_label", "stellar_label", "stellar_confidence"),
        ("HITLEnsemble_PriorOnly", "hitl_ensemble_predictions.csv", "prior_only_label", "prior_only_open_world_label", "prior_only_confidence"),
        ("ASTIR", "astir_predictions.csv", "astir_label", "astir_label", "astir_confidence"),
        ("Nimbus", "nimbus_predictions.csv", "nimbus_label", "nimbus_label", "nimbus_confidence"),
    ]

    recomputed_summary: Dict[str, Dict[str, Dict[str, float]]] = {}
    for blk in ("A", "B", "C"):
        bdir = multi_dir / f"block_{blk}"
        df_orig = block_dfs[blk]
        z_df = block_z_dfs[blk]
        recomputed_summary[blk] = {}

        # Build coordinate-aligned lookup for Nimbus on Block A (58 imaged cores)
        for m_name, fname, lbl_col, un_lbl_col, conf_col in method_csv_specs:
            pred_df = pd.read_csv(bdir / fname)
            if blk == "A" and m_name == "Nimbus":
                im_cores = set(pred_df["file"].astype(str).unique().tolist())
                df_eval_base = df_orig[df_orig["file"].astype(str).isin(im_cores)].reset_index(drop=True)
                # Ensure exact alignment by core order matching nimbus_predictions.csv
                chunks_df = [df_orig[df_orig["file"].astype(str) == c] for c in pred_df["file"].astype(str).unique()]
                chunks_z = [z_df.loc[c_df.index] for c_df in chunks_df]
                df_eval = pd.concat(chunks_df, ignore_index=True)
                z_eval = pd.concat(chunks_z, ignore_index=True)
                assert len(df_eval) == len(pred_df) and len(df_eval) == len(df_eval_base)
            else:
                df_eval = df_orig
                z_eval = z_df

            is_lin = df_eval["GROUP"].isin(lineage_classes).to_numpy()
            y_true = df_eval.loc[is_lin, "GROUP"].astype(str).to_numpy()
            y_pred = pred_df.loc[is_lin, lbl_col].astype(str).to_numpy()

            ev, _ = evaluate_lineage_subset(y_true, y_pred, lineage_classes)
            un_lbls = pred_df[un_lbl_col].astype(str).to_numpy(dtype=object)
            un_confs = pred_df[conf_col].to_numpy(dtype=float)
            un_rec = evaluate_unassigned_recovery(
                df_eval, z_eval, un_lbls, un_confs, prior_df, lineage_classes, group_filter="Unassigned"
            )

            row_match = cbc_df[(cbc_df["block"] == blk) & (cbc_df["method"] == m_name)]
            assert len(row_match) == 1, f"Missing row for ({blk}, {m_name}) in cross_block_comparison.csv"
            ref = row_match.iloc[0]

            assert int(ev["n_eval"]) == int(ref["n_eval"])
            for k_ev, k_csv in (
                ("accuracy", "accuracy"),
                ("balanced_accuracy", "balanced_accuracy"),
                ("macro_f1_12cls", "macro_f1_12cls"),
                ("weighted_f1", "weighted_f1"),
                ("cohens_kappa", "cohens_kappa"),
                ("assigned_to_lineage_fraction", "assigned_to_lineage_fraction"),
                ("assigned_only_accuracy", "assigned_only_accuracy"),
            ):
                assert np.isclose(float(ev[k_ev]), float(ref[k_csv]), atol=1e-9), (
                    f"{blk}/{m_name} {k_ev}: recomputed {ev[k_ev]} != saved {ref[k_csv]}"
                )
            assert np.isclose(
                float(un_rec["marker_coherence_delta_z"]),
                float(ref["unassigned_coherence_delta_z"]),
                atol=1e-9,
            )

            recomputed_summary[blk][m_name] = {
                "n_eval": int(ev["n_eval"]),
                "accuracy": float(ev["accuracy"]),
                "macro_f1_12cls": float(ev["macro_f1_12cls"]),
                "unassigned_delta_z": float(un_rec["marker_coherence_delta_z"]),
            }

            pooled_true[m_name].append(y_true)
            pooled_pred[m_name].append(y_pred)
            is_un = (df_eval["GROUP"].fillna("") == "Unassigned").to_numpy()
            pooled_un_z[m_name].append(z_eval.iloc[is_un][prior_cols])
            pooled_un_pred[m_name].append(un_lbls[is_un])
            pooled_un_conf[m_name].append(un_confs[is_un])

    # Pooled_ABC verification
    recomputed_summary["Pooled_ABC"] = {}
    for m_name in pooled_true:
        yt = np.concatenate(pooled_true[m_name])
        yp = np.concatenate(pooled_pred[m_name])
        expected_n = 312117 if m_name == "Nimbus" else 326475
        assert len(yt) == expected_n, f"Pooled {m_name} n_eval {len(yt)} != {expected_n}"

        ev_p, _ = evaluate_lineage_subset(yt, yp, lineage_classes)
        zu_df = pd.concat(pooled_un_z[m_name], ignore_index=True)
        zu_df["GROUP"] = "Unassigned"
        un_p = evaluate_unassigned_recovery(
            zu_df,
            zu_df[prior_cols],
            np.concatenate(pooled_un_pred[m_name]),
            np.concatenate(pooled_un_conf[m_name]),
            prior_df,
            lineage_classes,
            group_filter="Unassigned",
        )
        ref = cbc_df[(cbc_df["block"] == "Pooled_ABC") & (cbc_df["method"] == m_name)].iloc[0]
        assert int(ev_p["n_eval"]) == int(ref["n_eval"])
        for k_ev, k_csv in (
            ("accuracy", "accuracy"),
            ("balanced_accuracy", "balanced_accuracy"),
            ("macro_f1_12cls", "macro_f1_12cls"),
            ("weighted_f1", "weighted_f1"),
            ("cohens_kappa", "cohens_kappa"),
        ):
            assert np.isclose(float(ev_p[k_ev]), float(ref[k_csv]), atol=1e-9), (
                f"Pooled_ABC/{m_name} {k_ev}: {ev_p[k_ev]} != {ref[k_csv]}"
            )
        assert np.isclose(
            float(un_p["marker_coherence_delta_z"]),
            float(ref["unassigned_coherence_delta_z"]),
            atol=1e-9,
        )
        recomputed_summary["Pooled_ABC"][m_name] = {
            "n_eval": int(ev_p["n_eval"]),
            "accuracy": float(ev_p["accuracy"]),
            "macro_f1_12cls": float(ev_p["macro_f1_12cls"]),
            "unassigned_delta_z": float(un_p["marker_coherence_delta_z"]),
        }

    # Check exact benchmark milestones and rankings
    expected_benchmarks = {
        ("A", "HITLEnsemble"): (0.9953, 0.9464),
        ("B", "HITLEnsemble"): (0.9973, 0.9483),
        ("C", "HITLEnsemble"): (0.9963, 0.9508),
        ("Pooled_ABC", "HITLEnsemble"): (0.9963, 0.9497),
        ("Pooled_ABC", "HITLEnsemble_PriorOnly"): (0.8583, 0.7143),
    }
    for (blk, m_name), (exp_acc, exp_mf1) in expected_benchmarks.items():
        got = recomputed_summary[blk][m_name]
        assert abs(got["accuracy"] - exp_acc) < 1e-4, (
            f"{blk}/{m_name} accuracy {got['accuracy']:.4f} != {exp_acc:.4f}"
        )
        assert abs(got["macro_f1_12cls"] - exp_mf1) < 1e-4, (
            f"{blk}/{m_name} macro_f1 {got['macro_f1_12cls']:.4f} != {exp_mf1:.4f}"
        )

    for blk in ("A", "B", "C", "Pooled_ABC"):
        sub = cbc_df[cbc_df["block"] == blk]
        assert sub.sort_values("accuracy", ascending=False).iloc[0]["method"] == "HITLEnsemble"
        assert sub.sort_values("macro_f1_12cls", ascending=False).iloc[0]["method"] == (
            "HITLEnsemble"
        )
        zero_sub = sub[sub["method"].isin(["HITLEnsemble_PriorOnly", "ASTIR", "Nimbus"])]
        assert zero_sub.sort_values("accuracy", ascending=False).iloc[0]["method"] == (
            "HITLEnsemble_PriorOnly"
        )
        assert zero_sub.sort_values("macro_f1_12cls", ascending=False).iloc[0]["method"] == (
            "HITLEnsemble_PriorOnly"
        )

    # Block A 6-folder cross-method consistency & CellSighter Fold 0 recomputation
    cmp_bytes = []
    for folder in BLOCK_A_METHOD_DIRS:
        fdir = data_dir / folder
        assert fdir.is_dir(), f"Missing Block A method directory: {fdir}"
        cmp_path = fdir / "cross_method_comparison.csv"
        assert cmp_path.is_file(), f"Missing {cmp_path}"
        cmp_bytes.append(cmp_path.read_bytes())
    assert len(set(cmp_bytes)) == 1, "Block A cross_method_comparison.csv differs across folders"

    block_a_cmp = pd.read_csv(data_dir / "hitl_ensemble" / "cross_method_comparison.csv")
    cs_pred = pd.read_csv(data_dir / "cellsighter" / "cellsighter_predictions.csv")
    cs_lin = cs_pred["GROUP"].isin(lineage_classes).to_numpy()
    cs_ev, _ = evaluate_lineage_subset(
        cs_pred.loc[cs_lin, "GROUP"].astype(str).to_numpy(),
        cs_pred.loc[cs_lin, "cellsighter_label"].astype(str).to_numpy(),
        lineage_classes,
    )
    cs_ref = block_a_cmp[
        (block_a_cmp["comparison_scope"] == "primary_eval") & (block_a_cmp["method"] == "CellSighter")
    ].iloc[0]
    assert int(cs_ev["n_eval"]) == int(cs_ref["n_eval"]) == 19447
    assert np.isclose(float(cs_ev["accuracy"]), float(cs_ref["accuracy"]), atol=1e-9)
    assert np.isclose(float(cs_ev["macro_f1_12cls"]), float(cs_ref["macro_f1_12cls"]), atol=1e-9)
    recomputed_summary["BlockA_CellSighter_Fold0"] = {
        "n_eval": int(cs_ev["n_eval"]),
        "accuracy": float(cs_ev["accuracy"]),
        "macro_f1_12cls": float(cs_ev["macro_f1_12cls"]),
    }

    return recomputed_summary


def _run_live_deterministic_checks(
    data_dir: Path,
    benchmarks_dir: Path,
    df_a: pd.DataFrame,
    prior_df: pd.DataFrame,
    ch_names_17_a: List[str],
    cores_imaged_a: List[str],
    device: str,
) -> Dict[str, Any]:
    """Run live in-memory deterministic checks on Block A against saved outputs."""
    out: Dict[str, Any] = {}
    block_a_dir = data_dir / "multi_block_abc" / "block_A"
    lineage_classes = [str(c) for c in prior_df.index]
    bio_14 = [c for c in ch_names_17_a if c not in TECH_CHANNELS]

    # 1. Stage 1 3-regime GMM seed selection on Block A
    log_msg("Live check 1/4: Stage 1 3-regime GMM seed selection on Block A (seed=42)...")
    t0 = time.perf_counter()
    cfg = HITLEnsembleConfig(
        model_names=("xgboost", "catboost"),
        optuna_n_trials=OPTUNA_N_TRIALS,
        n_jobs=1,
        random_state=HITL_SEED,
        include_morphology=True,
        enable_eb_alignment=True,
        include_prior_features=True,
    )
    s1 = run_stage1_seed_selection(
        df_a.drop(columns=["GROUP"]),
        prior_df,
        config=cfg,
        enable_eb_alignment=True,
        build_adata=False,
    )
    live_seeds = int(s1.df_eb["is_high_confidence"].sum())
    saved_hitl_j = load_json(block_a_dir / "hitl_ensemble_metrics_summary.json")
    saved_seeds = int(
        saved_hitl_j["prior_only_zero_label"]["iris_test_protocol"]["stage1_hc_seeds"]
    )
    assert live_seeds == saved_seeds, (
        f"Live Stage 1 hc seeds {live_seeds} != saved {saved_seeds}"
    )
    assert int(s1.summary["n_classes_seeded"]) == 12

    hitl_pred_df = pd.read_csv(block_a_dir / "hitl_ensemble_predictions.csv")
    hc_mask = s1.df_eb["is_high_confidence"].to_numpy()
    seed_vs_po_agree = float(
        np.mean(
            s1.hc_labels[hc_mask].astype(str).to_numpy()
            == hitl_pred_df.loc[hc_mask, "prior_only_label"].astype(str).to_numpy()
        )
        * 100.0
    )
    assert seed_vs_po_agree >= 99.9, (
        f"Stage 1 seed vs saved prior_only agreement {seed_vs_po_agree:.2f}% < 99.9%"
    )
    out["stage1_3regime_gmm_seeds"] = {
        "passed": True,
        "live_hc_seeds": live_seeds,
        "saved_hc_seeds": saved_seeds,
        "n_classes_seeded": int(s1.summary["n_classes_seeded"]),
        "seed_vs_saved_prior_only_agreement_pct": seed_vs_po_agree,
        "elapsed_s": float(time.perf_counter() - t0),
    }
    log_msg(
        f"  Stage 1 check PASSED: seeds={live_seeds:,} == saved={saved_seeds:,} "
        f"(seed vs prior_only agree={seed_vs_po_agree:.2f}%)"
    )

    # 2. ASTIRPhenotyper (seed=42) on Block A
    log_msg("Live check 2/4: ASTIRPhenotyper on Block A (seed=42)...")
    t0 = time.perf_counter()
    astir_device = None if str(device).strip().lower() == "auto" else str(device).strip().lower()
    df_clean = clean_cell_features(
        df_a[bio_14 + ["file"]].copy(), markers=bio_14, morph_cols=()
    )
    astir = ASTIRPhenotyper(
        marker_config=prior_df,
        arcsinh_cofactor=5.0,
        threshold=0.5,
        max_epochs=100,
        batch_size=512,
        batch_col="file",
        random_seed=HITL_SEED,
        device=astir_device,
    )
    res_ast = astir.predict(df_clean)
    saved_ast = pd.read_csv(block_a_dir / "astir_predictions.csv")
    ast_agree = float(
        np.mean(
            res_ast.labels.astype(str).to_numpy() == saved_ast["astir_label"].astype(str).to_numpy()
        )
        * 100.0
    )
    assert ast_agree >= 99.9, f"ASTIR live agreement {ast_agree:.2f}% < 99.9%"
    out["astir_seed42"] = {
        "passed": True,
        "agreement_pct": ast_agree,
        "elapsed_s": float(time.perf_counter() - t0),
    }
    log_msg(f"  ASTIR check PASSED: agreement={ast_agree:.2f}%")
    del astir, res_ast, df_clean
    gc.collect()

    # 3. STELLARPhenotyper Fold 0 (seed=1) on Block A
    log_msg("Live check 3/4: STELLARPhenotyper Fold 0 on Block A (seed=1)...")
    t0 = time.perf_counter()
    stellar_device = "auto" if str(device).strip().lower() == "auto" else str(device).strip().lower()
    gkf = GroupKFold(n_splits=5)
    tr0, te0 = next(gkf.split(df_a, df_a["GROUP"].fillna("Unassigned").astype(str), df_a["file"]))
    df_tr0 = df_a.iloc[tr0][df_a.iloc[tr0]["GROUP"].isin(lineage_classes)].reset_index(drop=True)
    df_te0 = df_a.iloc[te0].reset_index(drop=True)
    stellar = STELLARPhenotyper(
        feature_columns=bio_14,
        x_col="voron_x",
        y_col="voron_y",
        region_col="file",
        label_col="GROUP",
        distance_thres=50.0,
        epochs=20,
        seed=1,
        device=stellar_device,
    )
    res_st = stellar.fit_predict(df_tr0, df_te0)
    saved_st = pd.read_csv(block_a_dir / "stellar_predictions.csv")
    st_agree = float(
        np.mean(
            res_st.labels.astype(str).to_numpy()
            == saved_st.iloc[te0]["stellar_label"].astype(str).to_numpy()
        )
        * 100.0
    )
    assert st_agree >= 99.9, f"STELLAR Fold 0 live agreement {st_agree:.2f}% < 99.9%"
    out["stellar_fold0_seed1"] = {
        "passed": True,
        "agreement_pct": st_agree,
        "n_test_cells": int(len(te0)),
        "elapsed_s": float(time.perf_counter() - t0),
    }
    log_msg(f"  STELLAR Fold 0 check PASSED: agreement={st_agree:.2f}%")
    del stellar, res_st
    gc.collect()

    # 4. 2-core live Nimbus V1.pt check (if V1.pt exists)
    nimbus_ckpt = resolve_nimbus_checkpoint(benchmarks_dir)
    if nimbus_ckpt.is_file():
        log_msg(f"Live check 4/4: 2-core live Nimbus V1.pt ({nimbus_ckpt.name})...")
        t0 = time.perf_counter()
        resolved_device = resolve_torch_device(device)
        image_dir_a = data_dir / "A1_OnetoManyCytoNooverlap"
        bio_idx = [i for i, c in enumerate(ch_names_17_a) if c not in TECH_CHANNELS]
        pos_cols = [f"nimbus_pos_{c}" for c in bio_14]

        rng = np.random.default_rng(42)
        n_cores = len(cores_imaged_a)
        subset_idx = (
            rng.choice(list(range(n_cores)), size=min(50, n_cores), replace=False).tolist()
            if n_cores > 50
            else list(range(n_cores))
        )
        per_ch_q: Dict[str, List[float]] = {ch: [] for ch in bio_14}
        for idx in subset_idx:
            core = cores_imaged_a[idx]
            img_c, _, _ = load_core_bbox_cropped(image_dir_a, core)
            for ci, ch in zip(bio_idx, bio_14):
                qv = compute_fov_channel_quantiles(img_c[ci], quantile=0.999)
                if qv is not None:
                    per_ch_q[ch].append(qv)
            del img_c
        norm_dict = {ch: float(np.mean(vals)) if vals else 1e-8 for ch, vals in per_ch_q.items()}

        model_valid, _, _ = load_nimbus_model(
            str(nimbus_ckpt), padding="valid", device=resolved_device
        )
        cached_nim = pd.read_csv(block_a_dir / "nimbus_predictions.csv")
        per_core_diffs: Dict[str, float] = {}
        for core in cores_imaged_a[:2]:
            img_c, comb_c, msk2 = load_core_bbox_cropped(image_dir_a, core)
            out_core = run_nimbus_on_arrays(
                [img_c[bio_idx]],
                [comb_c],
                channel_names=bio_14,
                fov_names=[core],
                normalization_dict=norm_dict,
                model=model_valid,
                dataset_magnification=20.0,
                model_magnification=10.0,
                input_shape=(1024, 1024),
                batch_size=8,
                test_time_aug=False,
                device=resolved_device,
            )
            pos_core = out_core.positivity_df
            pos_lookup = {
                int(cid): pos_core.loc[cid].to_numpy(dtype=np.float64) for cid in pos_core.index
            }
            sub = df_a[df_a["file"].astype(str) == core]
            resolved_ids = resolve_fov_mask_ids_for_rows(sub, msk2)
            live_mat = np.full((len(sub), len(bio_14)), np.nan, dtype=np.float64)
            for r_i, cid in enumerate(resolved_ids.tolist()):
                icid = int(cid)
                if icid > 0 and icid in pos_lookup:
                    live_mat[r_i] = pos_lookup[icid]
            cached_mat = cached_nim[cached_nim["file"].astype(str) == core][pos_cols].to_numpy(
                dtype=np.float64
            )
            valid_pair = np.isfinite(live_mat) & np.isfinite(cached_mat)
            per_core_diffs[core] = float(np.max(np.abs(live_mat[valid_pair] - cached_mat[valid_pair])))
            del img_c, comb_c, msk2, out_core
        del model_valid
        max_abs_diff = max(per_core_diffs.values())
        assert max_abs_diff < 1e-4, f"Live Nimbus 2-core max_abs_diff {max_abs_diff:.3e} >= 1e-4"
        out["nimbus_2core_live"] = {
            "passed": True,
            "checkpoint": nimbus_ckpt.name,
            "device": resolved_device,
            "per_core_max_abs_diff": per_core_diffs,
            "max_abs_diff": max_abs_diff,
            "elapsed_s": float(time.perf_counter() - t0),
        }
        log_msg(f"  Nimbus 2-core check PASSED: max_abs_diff={max_abs_diff:.3e} < 1e-4")
    else:
        log_msg(f"Live check 4/4 skipped: Nimbus checkpoint not found at {nimbus_ckpt}.")
        out["nimbus_2core_live"] = {
            "passed": True,
            "skipped": True,
            "reason": f"Checkpoint not present at {nimbus_ckpt.name}",
        }

    return out


def main(argv: Optional[List[str]] = None) -> int:
    """Execute all read-only reproducibility verification gates."""
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    data_dir = args.data_dir.expanduser().resolve()
    benchmarks_dir = args.benchmarks_dir.expanduser().resolve()
    if args.json_out is not None:
        json_out = args.json_out.expanduser().resolve()
        if _is_relative_to(json_out, data_dir):
            raise ValueError("--json-out must point outside --data-dir to keep cohort data read-only.")
    else:
        json_out = None

    if not data_dir.is_dir():
        raise FileNotFoundError(f"Cohort directory not found: {data_dir}")

    t_all0 = time.perf_counter()
    log_msg(f"Starting strictly read-only reproducibility audit on {data_dir}...")

    tmp_files = list(data_dir.glob("*.tmp.xlsx"))
    assert tmp_files == [], f"Unexpected leftover temp Excel files: {tmp_files}"

    prior_path = data_dir / "prior_marker_info.xlsx"
    prior_df = load_prior_marker_info(prior_path, sheet_name="lineage")
    assert prior_df.shape == (12, 12), f"Expected (12, 12) lineage prior, got {prior_df.shape}"
    assert "Other T cells" in prior_df.index and float(prior_df.loc["Other T cells", "CD4"]) == 0.0
    assert "FoxP3" not in prior_df.columns and "Ki67" not in prior_df.columns
    lineage_classes = [str(c) for c in prior_df.index]

    multi_dir = data_dir / "multi_block_abc"
    backup_dir = multi_dir / "original_backups"
    block_specs = get_block_specs(data_dir, output_root=multi_dir)

    gate_a: Dict[str, Any] = {"blocks": {}}
    gate_b: Dict[str, Any] = {"blocks": {}}
    block_dfs: Dict[str, pd.DataFrame] = {}
    block_z_dfs: Dict[str, pd.DataFrame] = {}
    block_ch17: Dict[str, List[str]] = {}
    block_imaged: Dict[str, List[str]] = {}

    tot_cells = 0
    tot_cores = 0
    tot_imaged = 0
    tot_lineage = 0

    for blk in ("A", "B", "C"):
        spec = block_specs[blk]
        upd_xlsx = data_dir / spec.workbook_name
        bk_xlsx = backup_dir / spec.workbook_name
        assert upd_xlsx.is_file(), f"Missing updated workbook: {upd_xlsx}"
        assert bk_xlsx.is_file(), f"Missing pristine backup: {bk_xlsx}"

        ch_names_17 = pd.read_excel(spec.channel_xlsx)["markers"].astype(str).tolist()
        assert len(ch_names_17) == 17
        bio_14 = [c for c in ch_names_17 if c not in TECH_CHANNELS]
        cores_imaged = sorted(
            p.name.replace("_image.tiff", "") for p in spec.image_dir.glob("*_image.tiff")
        )

        # Gate (b) streaming backup vs updated integrity check
        stream_info = _stream_verify_workbook_pair(
            blk, upd_xlsx, bk_xlsx, _EXPECTED_BLOCK_TOTALS[blk], cores_imaged
        )

        # Gate (b) read-only IrisDataAdapter reload check (17 markers, 41 cols preserved)
        log_msg(f"Block {blk}: reloading {upd_xlsx.name} via read-only IrisDataAdapter.from_file...")
        adapter = IrisDataAdapter.from_file(upd_xlsx)
        assert adapter.markers == ch_names_17, (
            f"Block {blk} IrisDataAdapter markers {adapter.markers} != {ch_names_17}"
        )
        assert len(adapter.markers) == 17
        for col in ("GROUP", "cell_type", *APPENDED_COLS):
            assert col in adapter.normalised.columns
            assert col not in adapter.markers

        df_41 = adapter._raw
        assert df_41.shape == (_EXPECTED_BLOCK_TOTALS[blk], 41)
        _verify_workbook_csv_alignment(blk, df_41, spec.out_dir, cores_imaged)

        df_orig = df_41.iloc[:, :ORIGINAL_COL_COUNT].copy()
        n_cores = int(df_orig["file"].nunique())
        n_lin = int(df_orig["GROUP"].isin(lineage_classes).sum())
        exp_cores, exp_imaged = _EXPECTED_CORES[blk]
        assert n_cores == exp_cores and len(cores_imaged) == exp_imaged
        assert n_lin == _EXPECTED_BLOCK_LINEAGE[blk]

        # Gate (a) empirical 17-channel TIFF correlation check
        ch_verify = verify_block_channel_order(spec, df_orig, ch_names_17, cores_imaged)

        tot_cells += len(df_orig)
        tot_cores += n_cores
        tot_imaged += len(cores_imaged)
        tot_lineage += n_lin

        block_dfs[blk] = df_orig
        block_z_dfs[blk] = compute_cohort_marker_z(df_orig, bio_14, cofactor=5.0)
        block_ch17[blk] = ch_names_17
        block_imaged[blk] = cores_imaged

        gate_a["blocks"][blk] = {
            "n_cells": len(df_orig),
            "n_cores": n_cores,
            "n_imaged_cores": len(cores_imaged),
            "n_lineage_cells": n_lin,
            "channel_order_min_r": ch_verify["min_pearson_r"],
            "channel_core_checked": ch_verify["core_checked"],
        }
        gate_b["blocks"][blk] = {
            **stream_info,
            "iris_data_adapter_markers": 17,
            "csv_alignment_verified": True,
        }

    assert tot_cells == 491642, f"Total cells {tot_cells} != 491,642"
    assert tot_cores == 184 and tot_imaged == 182
    assert tot_lineage == 326475, f"Total lineage cells {tot_lineage} != 326,475"
    gate_a["totals"] = {
        "total_cells": tot_cells,
        "total_cores": tot_cores,
        "total_imaged_cores": tot_imaged,
        "total_lineage_cells": tot_lineage,
        "prior_shape": list(prior_df.shape),
    }

    log_msg("Recomputing all Block A/B/C, Pooled_ABC, and Block A metrics from saved CSVs...")
    gate_c = _recompute_block_and_pooled_metrics(
        data_dir, prior_df, lineage_classes, block_dfs, block_z_dfs
    )

    if args.skip_live_inference:
        log_msg("Skipping live determinism checks (--skip-live-inference).")
        gate_d: Dict[str, Any] = {"skipped": True}
    else:
        gate_d = _run_live_deterministic_checks(
            data_dir=data_dir,
            benchmarks_dir=benchmarks_dir,
            df_a=block_dfs["A"],
            prior_df=prior_df,
            ch_names_17_a=block_ch17["A"],
            cores_imaged_a=block_imaged["A"],
            device=args.device,
        )

    report = {
        "status": "PASSED",
        "elapsed_s": float(time.perf_counter() - t_all0),
        "gate_a_cohort_and_channels": gate_a,
        "gate_b_workbook_and_adapter": gate_b,
        "gate_c_metric_recomputation": gate_c,
        "gate_d_live_determinism": gate_d,
    }
    if json_out is not None:
        write_json(json_out, report)
        log_msg(f"Wrote verification JSON report to {json_out}")

    log_msg(
        f"ALL VERIFICATION GATES PASSED in {report['elapsed_s']:.1f}s "
        f"(Pooled_ABC HITLEnsemble Acc={gate_c['Pooled_ABC']['HITLEnsemble']['accuracy']:.4f}, "
        f"MacroF1={gate_c['Pooled_ABC']['HITLEnsemble']['macro_f1_12cls']:.4f})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
