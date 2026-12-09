# IRIS Reproducible Cohort & Benchmark Scripts

Standalone, headless command-line scripts for reproducing all 12-class multiplexed TMA phenotyping benchmarks, validating the five `examples/` datasets, and running read-only verification checks without importing `qtpy` or `napari`. All scripts work cleanly on macOS, Linux, and Windows via either `python scripts/<name>.py` or `python -m scripts.<name>`.

## Portable Data & Benchmark Paths

All scripts resolve external cohort and paper-benchmark directories portably (no hardcoded user paths):

- **`--data-dir`** (`IRIS_TEST_DIR`): defaults to `../IRIS_Test` relative to the `IRIS` repository root.
- **`--benchmarks-dir`** (`IRIS_BENCHMARKS_DIR`): defaults to `../IRIS_Benchmarks` relative to the `IRIS` repository root (checks `IRIS_NIMBUS_CHECKPOINT`, `--benchmarks-dir`, `%LOCALAPPDATA%\iris\nimbus\V1.pt` on Windows, and `~/.cache/iris/nimbus/V1.pt`).
- **`--device auto`**: automatically selects `mps` (Apple Silicon) -> `cuda` -> `cpu` for PyTorch-backed methods (`Nimbus`, `CellSighter`, `MAPS`), while keeping `ASTIR` and `STELLAR` on `cuda` -> `cpu`.

```bash
# macOS / Linux
export IRIS_TEST_DIR=/path/to/IRIS_Test
export IRIS_BENCHMARKS_DIR=/path/to/IRIS_Benchmarks
```

```powershell
# Windows PowerShell
$env:IRIS_TEST_DIR = "C:\path\to\IRIS_Test"
$env:IRIS_BENCHMARKS_DIR = "C:\path\to\IRIS_Benchmarks"
```

## Scripts Overview

| Script | Purpose | Modifies `--data-dir`? |
| :--- | :--- | :--- |
| [`verify_reproducibility.py`](verify_reproducibility.py) | Strictly read-only integrity, `IrisDataAdapter` reload, metric recomputation, and live determinism audit | **Never** (read-only) |
| [`reproduce_block_a_benchmarks.py`](reproduce_block_a_benchmarks.py) | Block A 12-class 6-method benchmark (`HITLEnsemble`, `MAPS`, `STELLAR`, `CellSighter` Fold 0, `ASTIR`, `Nimbus`) | Writes to `--output-dir` |
| [`reproduce_multiblock_phenotyping.py`](reproduce_multiblock_phenotyping.py) | Multi-block A/B/C 5-method evaluation, pooled 184-core summary, and atomic 41-col Excel integration | Writes to `--output-dir` (safe `excel_workbooks/` subdir unless `--in-place-excel`) |
| [`run_examples_e2e_validation.py`](run_examples_e2e_validation.py) | End-to-end validation across all five `examples/` datasets (standardization, segmentation, features, phenotyping, spatial analyzers) | Writes standardized/validation outputs under `--examples-dir` (asserts raw inputs unchanged) |
| [`_cohort_utils.py`](_cohort_utils.py) | Shared headless utilities, pure-NumPy mask/centroid alignment, evaluators, runners, and Excel writers | Library module |

## 1. Read-Only End-to-End Verification

Verify cohort integrity, 17-channel empirical TIFF correlations, 41-column Excel workbook alignment, exact metric recomputation from saved prediction CSVs, and live in-memory determinism:

```bash
# Full read-only verification (with live determinism checks)
python scripts/verify_reproducibility.py \
  --data-dir "$IRIS_TEST_DIR" \
  --benchmarks-dir "$IRIS_BENCHMARKS_DIR" \
  --device auto \
  --json-out outputs/iris_verification_report.json

# Fast structural, alignment, and metric-recomputation audit (skip live inference)
python -m scripts.verify_reproducibility \
  --data-dir "$IRIS_TEST_DIR" \
  --benchmarks-dir "$IRIS_BENCHMARKS_DIR" \
  --skip-live-inference
```

`verify_reproducibility.py` strictly forbids writing inside `--data-dir` (`--json-out` raises an error if pointed inside `--data-dir`).

## 2. Reproduce Block A 6-Method Benchmarks

Runs `Nimbus`, `ASTIR`, `MAPS`, `STELLAR`, `CellSighter` (Fold 0: 47 train -> 11 test imaged cores), and `HITLEnsemble` (`HITLEnsemble_PriorOnly` + 5-fold leak-free active learning OOF + Fold 0 efficiency curve) on Block A (`163,870` cells across `60` TMA cores; `114,948` canonical 12-class lineage cells):

```bash
# Full Block A run to a standalone output directory
python scripts/reproduce_block_a_benchmarks.py \
  --data-dir "$IRIS_TEST_DIR" \
  --benchmarks-dir "$IRIS_BENCHMARKS_DIR" \
  --output-dir outputs/iris_block_a \
  --device auto \
  --n-jobs 6

# Force fresh 58-core Nimbus V1.pt inference instead of reusing verified cached positivity
python scripts/reproduce_block_a_benchmarks.py \
  --methods nimbus \
  --fresh \
  --output-dir outputs/iris_block_a

# Rebuild cross_method_comparison.csv and Markdown summaries from saved JSONs
python scripts/reproduce_block_a_benchmarks.py --output-dir outputs/iris_block_a --finalize-only
```

## 3. Reproduce Multi-Block (A, B, C) Phenotyping & Excel Integration

Evaluates all 5 full-cohort methods (`nimbus`, `astir`, `maps`, `stellar`, `hitl_ensemble`) across Block A (`60` cores, `163,870` cells), Block B (`62` cores, `150,808` cells), and Block C (`62` cores, `176,964` cells) totaling `491,642` cells (`326,475` canonical lineage cells), computes `Pooled_ABC` metrics, and atomically writes verified 41-column Excel workbooks (`Sheet1` + `Metrics_Summary`):

```bash
# Evaluate all blocks and write 41-column workbooks safely under <output-dir>/excel_workbooks
python scripts/reproduce_multiblock_phenotyping.py \
  --block all \
  --data-dir "$IRIS_TEST_DIR" \
  --benchmarks-dir "$IRIS_BENCHMARKS_DIR" \
  --output-dir outputs/iris_multiblock \
  --output-excel-dir outputs/iris_multiblock_excel \
  --finalize-all \
  --device auto \
  --n-jobs 3

# Recompute Block A cleanly (ignoring saved Block A predictions/caches)
python scripts/reproduce_multiblock_phenotyping.py \
  --block A \
  --fresh \
  --output-dir outputs/iris_multiblock \
  --skip-excel-write

# Finalize pooled CSV/Markdown summaries without modifying Excel workbooks
python scripts/reproduce_multiblock_phenotyping.py \
  --finalize-all \
  --skip-excel-write \
  --strict-paper \
  --data-dir "$IRIS_TEST_DIR" \
  --output-dir outputs/iris_multiblock
```

### CLI & Excel Safety Guards
- **Safe Non-Destructive Default**: Without `--in-place-excel` or `--output-excel-dir`, `--finalize-all` writes workbooks to `<output-dir>/excel_workbooks` instead of overwriting `--data-dir`. Pass `--in-place-excel` explicitly to update workbooks inside `--data-dir` (or `--mirror-block-a` / deprecated alias `--mirror-round19` to mirror Block A deliverables).
- **Dynamic Pooled Validation**: Pooled counts are computed dynamically from the loaded workbooks unless `--strict-paper` is passed to enforce exact `326,475` / `312,117` paper counts.
- **Pristine 29-Column Backups & Lock Guard**: Before in-place modification, pristine backups are preserved under `<output-dir>/original_backups/`, and writing fails fast if any `~$*OneCytoNoOverlap.xlsx` Excel lock file is open.

## 4. End-to-End Validation Across `examples/` Datasets

`scripts/run_examples_e2e_validation.py` runs an end-to-end headless validation pipeline across all five datasets under `examples/` while asserting that every raw input file retains identical `st_mtime_ns` and `st_size`:

```bash
python scripts/run_examples_e2e_validation.py --examples-dir examples
# Or as a module:
python -m scripts.run_examples_e2e_validation --examples-dir examples
```

The runner exercises raw/1-channel-per-TIFF discovery, channel standardization (never overwriting `*_image.tif`), InstanSeg full-image segmentation, StarDist/Cellpose crop validation, compartment-aware feature extraction, `HITLEnsemble` + Leiden phenotyping, all spatial analyzers (`compute_cell_density`, `compute_cell_proportions`, `run_pairwise_interactions`, `run_moving_window_cn`, `run_spatial_lda`), and persists `EXAMPLES_VALIDATION_SUMMARY.csv` and `EXAMPLES_VALIDATION_REPORT.md` inside `--examples-dir`.

## 5. Upstream Paper Benchmarks

Individual paper-reproduction drivers for the five published reference methods live inside `src/iris_phenotyper/<method>/reproduce_paper.py` and also respect `IRIS_BENCHMARKS_DIR`:

```bash
python -m iris_phenotyper.astir.reproduce_paper --help
python -m iris_phenotyper.maps.reproduce_paper --help
python -m iris_phenotyper.stellar.reproduce_paper --help
python -m iris_phenotyper.cellsighter.reproduce_paper --help
python -m iris_phenotyper.nimbus.reproduce_paper --help
```
