"""Reproduce Block A 12-class cohort phenotyping benchmarks across 6 methods.

- HITLEnsemble (60-core 5-fold leak-free active learning OOF + zero-label PriorOnly ablation)
- MAPS (60-core 5-fold GroupKFold OOF)
- STELLAR (60-core 5-fold GroupKFold spatial graph OOF)
- CellSighter (58-imaged-core Fold 0 GroupKFold holdout: 47 train -> 11 test cores)
- ASTIR (60-core unsupervised variational inference, batch_col='file', seed=42)
- Nimbus (2-core live V1.pt check or full 58-core inference -> 12-class panel + consensus)

Usage:
    python scripts/reproduce_block_a_benchmarks.py --device auto
    python scripts/reproduce_block_a_benchmarks.py --methods hitl_ensemble --n-jobs 6
    python scripts/reproduce_block_a_benchmarks.py --finalize-only
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from _cohort_utils import (
    BLOCK_A_METHOD_DIRS,
    HITL_SEED,
    OPTUNA_N_TRIALS,
    BlockSpec,
    default_benchmarks_dir,
    default_data_dir,
    finalize_block_a_outputs,
    load_block_context,
    load_upstream_benchmark_summaries,
    log_msg,
    resolve_nimbus_checkpoint,
    run_astir,
    run_cellsighter_fold0,
    run_hitl_ensemble,
    run_maps,
    run_nimbus,
    run_stellar,
)

from iris_phenotyper.hitl_ensemble.schema_bridge import load_prior_marker_info


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Reproduce 12-class Block A phenotyping benchmarks across 6 IRIS methods."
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
        "--output-dir",
        type=Path,
        default=None,
        help="Root directory for per-method output folders (default: <data-dir>).",
    )
    parser.add_argument(
        "--methods",
        type=str,
        default="nimbus,astir,maps,stellar,cellsighter,hitl_ensemble",
        help="Comma-separated subset of methods to execute.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Torch compute device ('auto', 'mps', 'cuda', or 'cpu').",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=6,
        help="Parallel jobs passed to HITLEnsembleConfig (default: 6).",
    )
    parser.add_argument(
        "--optuna-trials",
        type=int,
        default=OPTUNA_N_TRIALS,
        help="Number of Optuna trials per Stage 2 learner (default: 12).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=HITL_SEED,
        help="Random seed for HITL Ensemble and ASTIR (default: 42).",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Force full 58-core Nimbus inference instead of reusing verified cached positivity.",
    )
    parser.add_argument(
        "--finalize-only",
        action="store_true",
        help="Only rebuild cross_method_comparison.csv and HIGHLIGHTS_AND_TAKEAWAYS.md from saved JSONs.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Execute Block A 6-method benchmark reproduction CLI."""
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    data_dir = args.data_dir.expanduser().resolve()
    benchmarks_dir = args.benchmarks_dir.expanduser().resolve()
    output_dir = (args.output_dir if args.output_dir is not None else data_dir).expanduser().resolve()

    prior_path = data_dir / "prior_marker_info.xlsx"
    if not prior_path.is_file():
        raise FileNotFoundError(f"Missing prior marker workbook: {prior_path}")

    t_all0 = time.perf_counter()
    log_msg(f"Loading Block A cohort tables from {data_dir}...")
    prior_df = load_prior_marker_info(prior_path, sheet_name="lineage")
    assert prior_df.shape == (12, 12), f"Expected (12, 12) prior_df, got {prior_df.shape}"

    spec_a = BlockSpec(
        block="A",
        workbook_name="AOneCytoNoOverlap.xlsx",
        channel_xlsx=data_dir / "ES_TMA_BlockA_ChannelList.xlsx",
        image_dir=data_dir / "A1_OnetoManyCytoNooverlap",
        out_dir=output_dir,
    )
    ctx = load_block_context(spec_a, prior_df, data_dir=data_dir)

    if not args.finalize_only:
        upstream: Dict[str, Dict] = load_upstream_benchmark_summaries(benchmarks_dir)
        selected = [m.strip().lower() for m in args.methods.split(",") if m.strip()]
        valid_methods = set(BLOCK_A_METHOD_DIRS)
        unknown = [m for m in selected if m not in valid_methods]
        if unknown:
            raise ValueError(f"Unsupported method(s) in --methods: {unknown}")

        nimbus_ckpt = resolve_nimbus_checkpoint(benchmarks_dir)
        for method_key in selected:
            if method_key == "nimbus":
                out_cache = output_dir / "nimbus" / "nimbus_predictions.csv"
                data_cache = data_dir / "nimbus" / "nimbus_predictions.csv"
                cache_csv = out_cache if out_cache.exists() else (
                    data_cache if data_cache.exists() else None
                )
                run_nimbus(
                    ctx,
                    prior_df,
                    upstream.get("nimbus", {}),
                    out_dirs=[output_dir / "nimbus"],
                    nimbus_ckpt=nimbus_ckpt,
                    device=args.device,
                    fresh=bool(args.fresh),
                    cache_csv=cache_csv,
                    prior_path=prior_path,
                )
            elif method_key == "astir":
                run_astir(
                    ctx,
                    prior_df,
                    upstream.get("astir", {}),
                    out_dirs=[output_dir / "astir"],
                    device=args.device,
                    seed=args.seed,
                )
            elif method_key == "maps":
                run_maps(
                    ctx,
                    prior_df,
                    upstream.get("maps", {}),
                    out_dirs=[output_dir / "maps"],
                    device=args.device,
                )
            elif method_key == "stellar":
                run_stellar(
                    ctx,
                    prior_df,
                    upstream.get("stellar", {}),
                    out_dirs=[output_dir / "stellar"],
                    device=args.device,
                )
            elif method_key == "cellsighter":
                run_cellsighter_fold0(
                    ctx,
                    prior_df,
                    upstream.get("cellsighter", {}),
                    out_dirs=[output_dir / "cellsighter"],
                    device=args.device,
                )
            elif method_key == "hitl_ensemble":
                run_hitl_ensemble(
                    ctx,
                    prior_df,
                    out_dirs=[output_dir / "hitl_ensemble"],
                    n_jobs=args.n_jobs,
                    optuna_trials=args.optuna_trials,
                    seed=args.seed,
                )
            gc.collect()

    if all(
        (output_dir / k / f"{k}_metrics_summary.json").exists() for k in BLOCK_A_METHOD_DIRS
    ):
        finalize_block_a_outputs(
            spec_a,
            ctx["df"],
            ctx["imaged_mask"],
            ctx["lineage_classes"],
            output_root=output_dir,
        )
    else:
        log_msg("Skipping finalization because not all 6 method summaries exist yet.")

    log_msg(f"reproduce_block_a_benchmarks.py finished in {time.perf_counter() - t_all0:.1f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
