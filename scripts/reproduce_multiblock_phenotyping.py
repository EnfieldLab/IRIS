"""Reproduce Multi-Block (A, B, C) 12-class phenotyping and 41-column Excel integration.

- Evaluates 5 IRIS phenotyping methods across TMA Blocks A, B, and C using the 12-class ``lineage`` prior in ``prior_marker_info.xlsx``.
- Computes pooled cross-block metrics and optionally writes verified 41-column Excel workbooks safely into ``<output-dir>/excel_workbooks`` (unless ``--in-place-excel`` or ``--output-excel-dir`` is specified).

Usage:
    python scripts/reproduce_multiblock_phenotyping.py --block all --device auto
    python scripts/reproduce_multiblock_phenotyping.py --block B --methods nimbus,astir,maps,stellar,hitl_ensemble --n-jobs 3
    python scripts/reproduce_multiblock_phenotyping.py --finalize-all --output-excel-dir outputs/iris_excel
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path
from typing import List, Optional

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from _cohort_utils import (
    BLOCK_METHOD_KEYS,
    HITL_SEED,
    OPTUNA_N_TRIALS,
    check_excel_lock_files,
    default_benchmarks_dir,
    default_data_dir,
    finalize_all_multiblock,
    finalize_block_outputs,
    get_block_specs,
    load_block_context,
    load_upstream_benchmark_summaries,
    log_msg,
    refresh_block_a_saved_method,
    resolve_nimbus_checkpoint,
    run_astir,
    run_hitl_ensemble,
    run_maps,
    run_nimbus,
    run_stellar,
)

from iris_phenotyper.hitl_ensemble.schema_bridge import load_prior_marker_info


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Reproduce Multi-Block (A, B, C) phenotyping and 41-column Excel integration."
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
        help="Output root for multi-block artifacts (default: <data-dir>/multi_block_abc).",
    )
    parser.add_argument(
        "--block",
        choices=["A", "B", "C", "all"],
        default=None,
        help="TMA block(s) to evaluate (A, B, C, or all).",
    )
    parser.add_argument(
        "--methods",
        type=str,
        default="nimbus,astir,maps,stellar,hitl_ensemble",
        help="Comma-separated list of methods to run in order.",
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
        default=3,
        help="Parallel jobs passed to HITLEnsembleConfig (default: 3).",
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
        help="Recompute Block A methods cleanly instead of refreshing saved predictions/caches.",
    )
    parser.add_argument(
        "--finalize-all",
        action="store_true",
        help="Compute pooled ABC metrics and atomically write verified 41-column workbooks.",
    )
    parser.add_argument(
        "--skip-excel-write",
        action="store_true",
        help="Skip writing 41-column Excel workbooks during --finalize-all (CSV/MD only).",
    )
    parser.add_argument(
        "--output-excel-dir",
        type=Path,
        default=None,
        help="Directory for updated 41-column workbooks (default: <output-dir>/excel_workbooks unless --in-place-excel).",
    )
    parser.add_argument(
        "--in-place-excel",
        action="store_true",
        help="Write verified 41-column workbooks back into --data-dir (creates pristine 29-col backups first).",
    )
    parser.add_argument(
        "--mirror-block-a",
        "--mirror-round19",
        dest="mirror_block_a",
        action="store_true",
        help="Mirror Block A method deliverables back into <data-dir>/<method>/ (default: off).",
    )
    parser.add_argument(
        "--strict-paper",
        action="store_true",
        help="Assert exact paper cohort counts (326,475 pooled lineage / 312,117 Nimbus cells) during --finalize-all.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Execute Multi-Block (A, B, C) phenotyping and Excel integration CLI."""
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.block is None and not args.finalize_all:
        parser.error("Specify --block {A,B,C,all} and/or --finalize-all.")

    data_dir = args.data_dir.expanduser().resolve()
    benchmarks_dir = args.benchmarks_dir.expanduser().resolve()
    default_out = data_dir / "multi_block_abc"
    output_dir = (args.output_dir if args.output_dir is not None else default_out).expanduser().resolve()
    backup_dir = output_dir / "original_backups"

    mirror_block_a = bool(args.mirror_block_a)
    mirror_root = data_dir if mirror_block_a else None
    target_excel_dir = (
        args.output_excel_dir.expanduser().resolve()
        if args.output_excel_dir
        else (data_dir if args.in_place_excel else output_dir / "excel_workbooks")
    )

    if args.finalize_all and not args.skip_excel_write:
        locks = check_excel_lock_files(target_excel_dir)
        if locks:
            raise RuntimeError(
                f"Close active Excel lock file(s) in {target_excel_dir} before --finalize-all: "
                f"{[p.name for p in locks]}"
            )

    prior_path = data_dir / "prior_marker_info.xlsx"
    if not prior_path.is_file():
        raise FileNotFoundError(f"Missing prior marker workbook: {prior_path}")

    t_all0 = time.perf_counter()
    prior_df = load_prior_marker_info(prior_path, sheet_name="lineage")
    assert prior_df.shape == (12, 12), f"Expected (12, 12) prior_df, got {prior_df.shape}"

    block_specs = get_block_specs(data_dir, output_root=output_dir)
    blocks: List[str] = (
        ["A", "B", "C"] if args.block == "all" else ([args.block] if args.block else [])
    )

    if blocks:
        upstream = load_upstream_benchmark_summaries(benchmarks_dir)
        selected = [m.strip().lower() for m in args.methods.split(",") if m.strip()]
        valid_methods = set(BLOCK_METHOD_KEYS)
        unknown = [m for m in selected if m not in valid_methods]
        if unknown:
            raise ValueError(f"Unsupported method(s) in --methods: {unknown}")
        nimbus_ckpt = resolve_nimbus_checkpoint(benchmarks_dir)

        for b_key in blocks:
            spec = block_specs[b_key]
            spec.out_dir.mkdir(parents=True, exist_ok=True)
            ctx = load_block_context(spec, prior_df, data_dir=data_dir, backup_dir=backup_dir)

            for m_key in selected:
                out_dirs = [spec.out_dir]
                if spec.block == "A" and mirror_root is not None:
                    out_dirs.append(mirror_root / m_key)

                if m_key == "nimbus":
                    out_cache = spec.out_dir / "nimbus_predictions.csv"
                    block_a_cache = data_dir / "nimbus" / "nimbus_predictions.csv"
                    cache_csv = out_cache if out_cache.exists() else (
                        block_a_cache if block_a_cache.exists() else None
                    )
                    run_nimbus(
                        ctx,
                        prior_df,
                        upstream.get("nimbus", {}),
                        out_dirs=out_dirs,
                        nimbus_ckpt=nimbus_ckpt,
                        device=args.device,
                        fresh=bool(args.fresh),
                        cache_csv=cache_csv,
                        prior_path=prior_path,
                    )
                elif m_key == "astir":
                    run_astir(
                        ctx,
                        prior_df,
                        upstream.get("astir", {}),
                        out_dirs=out_dirs,
                        device=args.device,
                        seed=args.seed,
                    )
                elif m_key == "maps":
                    if (
                        spec.block == "A"
                        and not args.fresh
                        and (data_dir / "maps" / "maps_predictions.csv").exists()
                    ):
                        refresh_block_a_saved_method(
                            ctx,
                            "maps",
                            prior_df,
                            source_root=data_dir,
                            mirror_out_dirs=out_dirs,
                        )
                    else:
                        run_maps(
                            ctx,
                            prior_df,
                            upstream.get("maps", {}),
                            out_dirs=out_dirs,
                            device=args.device,
                        )
                elif m_key == "stellar":
                    if (
                        spec.block == "A"
                        and not args.fresh
                        and (data_dir / "stellar" / "stellar_predictions.csv").exists()
                    ):
                        refresh_block_a_saved_method(
                            ctx,
                            "stellar",
                            prior_df,
                            source_root=data_dir,
                            mirror_out_dirs=out_dirs,
                        )
                    else:
                        run_stellar(
                            ctx,
                            prior_df,
                            upstream.get("stellar", {}),
                            out_dirs=out_dirs,
                            device=args.device,
                        )
                elif m_key == "hitl_ensemble":
                    run_hitl_ensemble(
                        ctx,
                        prior_df,
                        out_dirs=out_dirs,
                        n_jobs=args.n_jobs,
                        optuna_trials=args.optuna_trials,
                        seed=args.seed,
                    )
                gc.collect()

            finalize_block_outputs(ctx, prior_df, mirror_block_a_root=mirror_root)
            del ctx
            gc.collect()

    if args.finalize_all:
        finalize_all_multiblock(
            data_dir=data_dir,
            output_root=output_dir,
            prior_df=prior_df,
            skip_excel_write=bool(args.skip_excel_write),
            output_excel_dir=target_excel_dir,
            in_place_excel=bool(args.in_place_excel),
            mirror_block_a=mirror_block_a,
            strict_paper=bool(args.strict_paper),
        )

    log_msg(f"reproduce_multiblock_phenotyping.py finished in {time.perf_counter() - t_all0:.1f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
