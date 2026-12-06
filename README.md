# IRIS: Interactive Refinement and Insights for Spatial Omics

[![Version 1.0.0](https://img.shields.io/badge/version-1.0.0-0ea5e9.svg)](pyproject.toml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-macOS%20%7C%20Linux%20%7C%20Windows-lightgrey.svg)]()
[![Framework: napari](https://img.shields.io/badge/napari-plugin-blueviolet.svg)](https://napari.org/)

**IRIS** (v1.0.0) is an interactive spatial biology platform for multiplexed tissue imaging (mIF, CODEX, MIBI, IMC) and spatial transcriptomics. Built as a modular multi-package architecture (`iris_common`, `iris_phenotyper`, `iris_analyzer`, and `iris_viewer`), IRIS unifies multi-backend segmentation, human-in-the-loop (HITL) single-cell phenotyping, downstream spatial analytics, multi-core tissue microarray (TMA) management, Figure Studio export, bidirectional Scanpy/Squidpy `.h5ad` interoperability, and reproducible headless CLI/benchmark pipelines.

<p align="center">
  <img src="image/iris_blink.gif" alt="IRIS Viewer Overview" width="700">
</p>

## Key Capabilities

### 1. Segmentation & Quality Control
- **Segmentation Models**: Modular pipeline (`SegmentationSequence`) with **Cellpose**, **StarDist**, **InstanSeg**, **CellSAM**, watershed fallback, and 1-to-1 nuclear-cytoplasm mask reconciliation.
- **Artifact QC & Curation**: Multi-scale tissue QC (`ArtifactQCPanelWidget`) to exclude fold/bubble/necrosis regions, paired with `SegmentationStudioDialog` and `CurationService` for multi-model disagreement inspection and contour editing.

### 2. Single-Cell Phenotyping
- **HITL Ensemble (`HITLEnsemblePhenotyper`)**: 4-stage semi-automated pipeline combining (1) prior-guided two-regime GMM marker calibration and composition-safe Empirical-Bayes core alignment, (2) Optuna Bayesian hyperparameter-tuned **XGBoost + CatBoost** classifiers (with optional LightGBM and Random Forest), (3) diversity-weighted probability pooling with 6-bit triage flags and confidence tiers (`HIGH`, `LOW`, `HUMAN_VERIFIED`, `VERIFIED_UNASSIGNED`, plus pan-negative `auto_unassigned`), and (4) interactive Stage 4 micro-cluster active learning (`HITLEnsembleStudioDialog`) plus the pan/zoom **IRIS Grid** (`IRISGridDialog`, `SpatialPatchGalleryWidget`) multi-tile patch mosaic.
- **Manual Gating Studio**: Interactive flow-cytometry-style biaxial, 1D histogram, and 3D trivariate gating (`ManualGatingWidget`, `GatingStudioDialog`) with polygon and rectangle gates, automated Otsu/valley thresholding, hierarchical gating trees, and cross-sample cohort yield analysis (`SampleImpactDialog`).
- **Unsupervised Clustering & Marker Profiling**: QThread-safe k-NN community detection (**Leiden**, **PhenoGraph**, **MiniBatchKMeans** via `iris_phenotyper.clustering`) paired with interactive heatmap profiling, hierarchical dendrograms, and row-level phenotype reassignment (`MarkerExpressionDialog`).
- **Integrated Reference Phenotypers**: Unified `PhenotyperMethodBase` adapters and headless pipelines for **ASTIR** (probabilistic Bayesian variational inference), **MAPS** (supervised tabular 4-layer feed-forward MLP with class-balanced sampling), **STELLAR** (GraphSAGE spatial graph neural network with cross-region transfer and open-world novelty detection), **CellSighter** (ResNet50 multi-channel image crop ensemble), and **Nimbus** (zero-shot Residual U-Net marker positivity prediction and consensus clustering).

### 3. `iris_analyzer` Spatial Analytics & Native Napari Controls
- **Cell Density & Tissue Masks**: Calibrated ROI and tissue density (`compute_cell_density`) across Nuclear Segmentation Mask and Voronoi Cell geometries, plus automated intensity- and mask-based tissue ROI masks with **Acellular Exclusion Holes** (`generate_intensity_tissue_mask_and_polygons`, `ROISpec`, concave hull).
- **Cell Proportions & Diversity**: Total, parent-lineage, and ROI-compartment proportions with adaptive Bayesian-multiplicative CLR transforms (`compute_cell_proportions`), cohort diversity indices (`compute_sample_diversity` for Shannon, Simpson, and Pielou), and **Local Shannon Diversity** (`compute_local_shannon_diversity`).
- **Pairwise Spatial Interactions**: Sparse-matrix permutation testing on $k$-NN, Delaunay, and radius spatial graphs with bi-directional **COZI Conditional Z-Score** (`run_cozi_interactions`), **Classical / Squidpy Total-Count Z-Score** (`run_pairwise_interactions`), **Conditional Cell Ratio (CCR)**, **Nearest-Neighbor Distance (NND)** (`compute_nearest_neighbor_distances`, Source -> Target), **Spatial Co-Occurrence** (`compute_spatial_co_occurrence`), and 1-/2-/3-layer concentric shell enrichment (`compute_concentric_neighbor_layers`).
- **Cellular Neighborhoods & Native Napari Sync**: **Moving Window** (`run_moving_window_cn`), ADMM-smoothed **Spatial-LDA** topics (`run_spatial_lda`), **COZI Neighbor Preference** (`run_cozi_neighborhood_cn`), and inter-CN coordination (`compute_inter_cn_coordination`) with live `Cellular_Neighborhood` sync into Viewer state/AnnData and **two-way Napari Layer Controls sync** (double-clicking Legend rows opens `dockLayerControls`, per-CN visibility, and synchronized `opacity`, `contour`, `blending`, and `colormap`).
- **Spatial Batch Export & Cohort Statistics**: Multi-group statistical testing (`run_group_comparison`) plus `SpatialBatchExportDialog` and `run_spatial_batch_export` supporting `results_only`, `figures_only`, and `both` export modes (multi-sheet `.xlsx`, module CSVs, `.h5ad`, `analysis_manifest.json`, and PDF/PNG/SVG/TIFF/EPS figures).

### 4. Multi-Sample TMA Cohort, Multi-Format I/O & AnnData Bridge
- **TMA Multi-Core Management**: Automated core/FOV discovery (`discover_sample_sources`), synchronized multi-sample canvas alignment (`MultiSampleComparisonWidget`, `MultiSampleService`), and batch processing across cohorts (`BatchService`).
- **Pyramidal Image Loading & Embedded Calibration**: Lazy Dask/Zarr-backed loading across pyramidal OME-TIFF, PerkinElmer QPTIFF (including `<Biomarker>` metadata probing), multi-page TIFF stacks, and 1-channel-per-TIFF folders (`load_multichannel_tiff`, `probe_panel_metadata`), with automatic embedded physical pixel size (`µm/px`) detection from OME-XML, ImageJ, and TIFF resolution tags.
- **Coordinate Normalization & Bidirectional `.h5ad` Support**: `IrisDataAdapter` and `ensure_canonical_dataframe` support `Auto (px / µm)`, `Pixels (px)`, and `Micrometers (µm)` coordinate normalization into canonical 0-based image pixel coordinates. Bidirectional Scanpy/Squidpy `.h5ad` I/O (`iris_common.anndata_io`, `PhenotypingPredictionResult.write_to_anndata`, and analyzer `.write_to_anndata()`) operates cleanly across Viewer, Phenotyper, and Spatial Analyzer for both dense proteomics compartment layers (`nuclear`, `cytoplasm`, `membrane`) and sparse `csr_matrix` spatial transcriptomics without densifying `adata.X`.
- **Multi-Format Exports**: Export across OME-TIFF, TIFF, PNG, NumPy (`.npy`/`.npz`), CSV, TSV, Excel (`.xlsx`), Apache Parquet (`.parquet`), JSON, and AnnData (`.h5ad`).

### 5. Figure Studio & Calibrated ROI Export
- **Figure Studio**: Interactive `FigureStudioDialog` (`PublicationPlotStudioDialog`) and `TabbedPublicationStudioDialog` for journal-ready Matplotlib styling, collision-free statistical significance brackets, high-DPI clipboard copy, Illustrator-compatible vector/raster export (PNG, TIFF, PDF, SVG, EPS, JPEG), and multi-sheet Excel Source Data workbooks.
- **Calibrated Canvas & ROI Capture**: Interactive canvas size presets, calibrated micrometer (`µm`) or pixel (`px`) scale bar overlay (`CanvasScaleBarOverlay`), canvas legend overlay (`CanvasLegendOverlay`), ROI preview/curation selection, and direct high-resolution canvas screenshot/clipboard capture.

### 6. Standalone Reproducible Cohort & Paper Benchmark Scripts
- **Portable Headless CLI (`scripts/`)**: Self-contained scripts for reproducing the 12-class Block A 6-method benchmark (`reproduce_block_a_benchmarks.py`), running the 3-block (184 TMA cores, 491,642 cells, 326,475 canonical lineage cells) phenotyping and 41-column Excel integration pipeline (`reproduce_multiblock_phenotyping.py`), running read-only verification (`verify_reproducibility.py`), and validating all five `examples/` datasets end-to-end (`run_examples_e2e_validation.py`).
- **Paper Benchmarks**: Dedicated per-method reproduction drivers (`src/iris_phenotyper/<method>/reproduce_paper.py`) for reproducing published ASTIR, MAPS, STELLAR, CellSighter, and Nimbus benchmarks.

## Multi-Block Benchmark Summary (12 Canonical Lineage Classes)

Evaluated across 184 TMA cores (491,642 total cells; 326,475 canonical 12-class lineage cells across Blocks A, B, and C; `Nimbus` evaluated on all 182 imaged cores totaling 312,117 lineage cells) using 5-fold core-disjoint `GroupKFold`:

| Cohort / Block | HITLEnsemble (Acc / Macro-F1) | MAPS (Acc / Macro-F1) | STELLAR (Acc / Macro-F1) | HITLEnsemble_PriorOnly (Acc / Macro-F1) | Nimbus (Acc / Macro-F1) | ASTIR (Acc / Macro-F1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Block A** (`60` cores, `N=114,948`) | **0.9953 / 0.9464** | 0.9805 / 0.9123 | 0.9597 / 0.8127 | **0.8816 / 0.6900** | 0.7855 / 0.6360 | 0.8454 / 0.5947 |
| **Block B** (`62` cores, `N=96,312`) | **0.9973 / 0.9483** | 0.9849 / 0.9329 | 0.9559 / 0.8454 | **0.8616 / 0.7105** | 0.7850 / 0.6684 | 0.7684 / 0.5173 |
| **Block C** (`62` cores, `N=115,215`) | **0.9963 / 0.9508** | 0.9821 / 0.9263 | 0.9384 / 0.8182 | **0.8324 / 0.7035** | 0.7681 / 0.5876 | 0.5717 / 0.4189 |
| **Pooled ABC** (`184` cores, `N=326,475`) | **0.9963 / 0.9497** | 0.9824 / 0.9268 | 0.9511 / 0.8353 | **0.8583 / 0.7143** | 0.7790 / 0.6238 | 0.7261 / 0.5044 |

On Block A Fold 0 (58 imaged cores, 11 held-out test cores, `N=19,447`), `CellSighter` achieved `0.8978 / 0.7666` compared with `0.9964 / 0.9358` for `HITLEnsemble`. See [`scripts/README.md`](scripts/README.md) for full reproduction and verification commands.

## Architectural Overview

```text
IRIS/
├── src/
│   ├── iris_common/           # Shared schema, AnnData I/O, domain types, group statistics, theme & Figure Studio
│   │   ├── engine/            # Cohort statistical testing (Mann-Whitney, Kruskal-Wallis, Tukey-Kramer, FDR)
│   │   └── widgets/           # Theme tokens, SampleScopeBar, FigureStudioDialog / TabbedPublicationStudioDialog
│   ├── iris_phenotyper/       # Headless phenotyping adapters, clustering, evaluation & paper benchmarks
│   │   ├── hitl_ensemble/     # 4-stage HITL Optuna ensemble (Stage 1-4 + AnnData I/O + schema bridge)
│   │   ├── astir/             # ASTIR variational inference pipeline & adapter
│   │   ├── maps/              # MAPS 4-layer MLP pipeline & adapter
│   │   ├── stellar/           # STELLAR GraphSAGE spatial GNN pipeline & adapter
│   │   ├── cellsighter/       # CellSighter ResNet50 image-crop pipeline & adapter
│   │   └── nimbus/            # Nimbus Residual U-Net positivity pipeline & adapter
│   ├── iris_analyzer/         # Downstream spatial analytics engines, batch export & dockable studio panels
│   │   └── widgets/           # Density, Proportion, Pairwise Interactions, Neighborhoods & SpatialBatchExportDialog
│   └── iris_viewer/           # Interactive napari desktop viewer, services, I/O & curation studio
│       ├── main.py            # CLI entrypoint (`iris` / `iris-viewer`, `info`, `inspect`, `analyze`, `setup-segmentation`)
│       ├── app/               # ViewerController & domain services (Image, MultiSample, Review, Batch, Curation)
│       ├── core/              # AppContext, ViewerAppState, layer conventions, property sync & session persistence
│       ├── engine/            # Segmentation backends, Artifact QC, Disagreement, Curation & Feature Extraction
│       ├── io/                # Lazy TIFF/OME-TIFF/QPTIFF loaders, exporters & IrisDataAdapter
│       └── widgets/           # Dockable control, segmentation, gating, IRIS Grid & marker expression panels
├── scripts/                   # Standalone headless cohort benchmark, examples & verification CLI scripts
└── tests/                     # Automated unit, integration, phenotyper, analyzer & GUI test suites
```

## Installation (macOS, Linux & Windows)

### Prerequisites
- Python `3.10` recommended (`>=3.10, <3.13`)
- Conda (`environment.yml`) or `venv` + `pip`
- Acceleration: Apple Silicon (`mps`, macOS), NVIDIA GPU (`cuda`, Linux/Windows), or multi-core CPU

### Option A: Conda (Recommended on macOS & Windows)
```bash
git clone https://github.com/EnfieldLab/IRIS.git
cd IRIS

conda env create -f environment.yml
conda activate iris
pip install -e . --no-deps
```

`environment.yml` creates a single turnkey Python `3.10` `conda-forge` environment containing the full verified IRIS stack out of the box: **Cellpose**, **InstanSeg**, **StarDist**, **Manual Gating**, **Clustering** (Leiden / PhenoGraph / MiniBatchKMeans), **HITL Ensemble** (`XGBoost`, `LightGBM`, `CatBoost`, `Optuna`, `imbalanced-learn`), and **Spatial Analyzer**, with native OpenMP (`llvm-openmp` on macOS) included. Install optional test/dev tools (`pip install -e ".[dev]"`) or optional non-PyPI **CellSAM** (`pip install git+https://github.com/vanvalenlab/cellSAM.git`) separately as needed.

### Option B: Virtual Environment + Pip (`macOS` / `Windows`)
```bash
git clone https://github.com/EnfieldLab/IRIS.git
cd IRIS
```

```bash
# macOS / Linux (Python 3.10 recommended)
python3.10 -m venv .venv
source .venv/bin/activate
pip install -e ".[all]"
```

```powershell
# Windows (PowerShell, Python 3.10 recommended)
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[all]"
```

*(macOS pip note: on fresh macOS environments, install OpenMP with `brew install libomp` so PyPI `xgboost` and `lightgbm` wheels load `@rpath/libomp.dylib` cleanly; Option A Conda already includes `llvm-openmp`.)*

*(Windows notes: if using CUDA GPUs, install the matching PyTorch CUDA wheel from `pytorch.org` before `pip install -e ".[segmentation]"` or `".[all]"`; IRIS sets safe OpenMP and TensorFlow GPU growth defaults automatically on both macOS and Windows, and resolves cached Nimbus weights via `IRIS_NIMBUS_CHECKPOINT` or `%LOCALAPPDATA%\iris\nimbus\V1.pt`.)*

### Optional Dependency Extras
| Extra | Command | Included Packages |
| :--- | :--- | :--- |
| **Core** | `pip install -e .` | napari, numpy, scipy, pandas, scikit-image, scikit-learn, matplotlib, tifffile, imagecodecs, zarr (`<3`), qtpy, dask, openpyxl, pyarrow, shapely, anndata, scanpy, umap-learn, python-igraph, leidenalg |
| **Segmentation** | `pip install -e ".[segmentation]"` | Unified suite: `cellpose>=3.1`, `instanseg-torch>=0.1.0`, `stardist>=0.9.2`, `csbdeep>=0.8.2`, `keras>=3.0`, `tensorflow>=2.16` (excluded on Windows ARM64), `torch>=2.0`, `torchvision`, `requests`, `tqdm` |
| **Segmentation (Individual)** | `pip install -e ".[cellpose]"`, `".[instanseg]"`, `".[stardist]"` | Install individual backends separately; optional non-PyPI **CellSAM** remains separate (`pip install git+https://github.com/vanvalenlab/cellSAM.git` + `.[cellsam]`) |
| **HITL Ensemble** | `pip install -e ".[hitl]"` | xgboost, catboost, lightgbm, optuna, imbalanced-learn |
| **Phenotyping** | `pip install -e ".[astir,maps,stellar,cellsighter,nimbus]"` | astir, torch, torchvision, opencv-python-headless, huggingface-hub, requests |
| **Spatial** | `pip install -e ".[spatial]"` | squidpy, scipy, scikit-learn |
| **All Features** | `pip install -e ".[all]"` | Full Cellpose/InstanSeg/StarDist segmentation, phenotyping, HITL (`imbalanced-learn` included), and spatial stack (CellSAM kept separate/optional) |
| **Development** | `pip install -e ".[dev]"` | pytest, pytest-qt, mypy, ruff, coverage, tomli (Python `<3.11`) |

### Segmentation Suite Setup & Platform Notes (Cellpose, InstanSeg, StarDist)
- **Unified Single Environment**: `conda env create -f environment.yml` or `pip install -e ".[segmentation]"` installs **Cellpose**, **InstanSeg**, and **StarDist** together in one environment. **CellSAM** remains optional and separate (`pip install git+https://github.com/vanvalenlab/cellSAM.git`).
- **macOS (Apple Silicon)**: Cellpose and InstanSeg automatically use `mps` acceleration under `--device auto` (or `--device mps`), and IRIS configures safe OpenMP defaults (`KMP_DUPLICATE_LIB_OK=TRUE`, `OMP_NUM_THREADS=1`) at startup.
- **Linux & Windows (NVIDIA CUDA)**: Install the matching PyTorch CUDA wheel from `pytorch.org` first before installing `.[segmentation]` or `.[all]`. IRIS automatically sets `TF_FORCE_GPU_ALLOW_GROWTH=true` so TensorFlow/StarDist shares GPU memory cleanly without starving PyTorch VRAM.
- **Windows Notes**: Install Microsoft C++ Build Tools if `pip` builds `stardist` from source (`sdist`). When extracting pretrained StarDist weights without Windows symlink privileges (`WinError 1314`), IRIS automatically falls back to directory copying. On Windows ARM64 (`win32` `ARM64`), TensorFlow/StarDist is excluded by environment marker: use an x64 Python environment if StarDist is required, while Cellpose and InstanSeg run natively.
- **Optional Cellpose `dinov3`**: The optional `dinov3` package is only required when running Cellpose `cpdino` or `cpdino-vitb`; default `cpsam_v2` and `cpsam` models work without `dinov3`.
- **Offline Workstations & Pre-Cached Weights**: Inspect installed backends with `iris setup-segmentation --check-only`, or pre-cache default pretrained weights (`cpsam_v2`, `fluorescence_nuclei_and_cells`, `2D_versatile_fluo`) and verify synthetic 64x64 inference ahead of time:
  ```bash
  iris setup-segmentation --download-weights --verify-inference
  ```

## Quickstart & CLI

IRIS exposes five CLI entry modes via `iris` (and alias `iris-viewer`):

```bash
# 1. Interactive Napari viewer (optional session .json, image dir, TIFF/QPTIFF, or table)
iris --version
iris
iris path/to/session.json
iris --image-dir path/to/images --annotation path/to/cells.h5ad --scale 0.325 --device auto

# 2. Headless system, compute, package & cache diagnostics
iris info

# 3. Headless dataset, TIFF/OME-TIFF/QPTIFF, table, or .h5ad inspection
iris inspect path/to/cohort_or_image_or_table.h5ad

# 4. Headless spatial batch analysis & export (Density, Proportions, Interactions, Neighborhoods)
iris analyze path/to/cells.h5ad -o outputs/spatial_batch \
  --export-mode both --interaction-method cozi --cn-method moving_window --scale 0.325

# 5. Headless segmentation backend check, weight pre-caching & 64x64 verification
iris setup-segmentation --check-only
iris setup-segmentation --download-weights --verify-inference
```

Common `iris` GUI startup flags include `--sample NAME[,NAME2]`, `--mask FILE`, `--mask-dir DIR`, `--marker-colors FILE`, `--celltype-colors FILE`, `--scale UM_PER_PX`, `--device {auto,mps,cuda,cpu}`, and logging flags (`--verbosity`, `-q`/`--quiet`, `--concise`, `--silent`, `--log-file PATH`). Run `iris --help`, `iris analyze --help`, or `iris setup-segmentation --help` for full option lists.

### End-to-End Interactive Workflow
1. **Load Image Data**: In **Control**, load pyramidal OME-TIFF, QPTIFF, multi-page TIFF, or 1-channel-per-TIFF folders; embedded pixel size (`µm/px`) is detected automatically, and external tables/AnnData (`.csv`, `.xlsx`, `.parquet`, `.h5ad`) support `Auto (px / µm)` coordinate normalization.
2. **Run Segmentation & QC**: In **Segmentation**, run **Cellpose**, **StarDist**, **InstanSeg**, **CellSAM**, or watershed fallback, mask artifacts in **Artifact QC**, curate disagreements in **Segmentation Studio**, and extract features.
3. **Phenotype Single Cells**: In **Phenotyper**, run **Manual Gating Studio**, unsupervised clustering (**Leiden** / **PhenoGraph** / **MiniBatchKMeans**), reference methods (**ASTIR**, **MAPS**, **STELLAR**, **CellSighter**, **Nimbus**), or **HITL Ensemble Studio** + **IRIS Grid**.
4. **Analyze Spatial Microenvironments**: In **Analyzer**, build tissue masks with acellular exclusion holes, compute calibrated densities, CLR/diversity proportions + Local Shannon Diversity, COZI/Classical/CCR/NND/Co-Occurrence interactions, and Moving Window / Spatial-LDA / COZI Neighbor Preference neighborhoods with native Napari controls sync.
5. **Export Figures & Tables**: Export curated masks (`.ome.tif`, `.tiff`), tables (`.csv`, `.xlsx`, `.parquet`, `.h5ad`), batch spatial reports (`SpatialBatchExportDialog`), and journal figures via **Figure Studio**.

## Reproducible Benchmarks & Verification (`scripts/`)

Standalone headless scripts in [`scripts/`](scripts/README.md) work portably via `python scripts/<name>.py` or `python -m scripts.<name>` on macOS, Linux, and Windows:

```bash
# macOS / Linux (or place IRIS_Test/ and IRIS_Benchmarks/ beside IRIS/)
export IRIS_TEST_DIR=/path/to/IRIS_Test
export IRIS_BENCHMARKS_DIR=/path/to/IRIS_Benchmarks

# 1. Read-only integrity, metric, and live determinism verification
python scripts/verify_reproducibility.py --data-dir "$IRIS_TEST_DIR" --benchmarks-dir "$IRIS_BENCHMARKS_DIR"

# 2. Reproduce Block A 12-class 6-method benchmarks
python scripts/reproduce_block_a_benchmarks.py --data-dir "$IRIS_TEST_DIR" --benchmarks-dir "$IRIS_BENCHMARKS_DIR" --output-dir outputs/block_a --device auto

# 3. Reproduce Blocks A, B, and C + pooled metrics + safe non-destructive 41-col Excel output
python scripts/reproduce_multiblock_phenotyping.py --block all --finalize-all --data-dir "$IRIS_TEST_DIR" --benchmarks-dir "$IRIS_BENCHMARKS_DIR" --output-dir outputs/multiblock --device auto

# 4. End-to-end validation across the five examples/ datasets (raw inputs preserved)
python scripts/run_examples_e2e_validation.py --examples-dir examples
```

```powershell
# Windows PowerShell equivalents
$env:IRIS_TEST_DIR = "C:\path\to\IRIS_Test"
$env:IRIS_BENCHMARKS_DIR = "C:\path\to\IRIS_Benchmarks"
python scripts\verify_reproducibility.py --data-dir "$env:IRIS_TEST_DIR" --benchmarks-dir "$env:IRIS_BENCHMARKS_DIR"
```

See [`scripts/README.md`](scripts/README.md) for all flags (`--in-place-excel`, `--output-excel-dir`, `--skip-excel-write`, `--strict-paper`, `--fresh`, `--skip-live-inference`, `--examples-dir`).

## Automated Test Suite

```bash
# macOS / Linux: main suite & segmentation backends suite
QT_API=pyqt5 pytest tests/ --ignore=tests/viewer/test_segmentation_backends_and_pipeline.py -v
QT_API=pyqt5 pytest tests/viewer/test_segmentation_backends_and_pipeline.py -v
```

```powershell
# Windows PowerShell
$env:QT_API = "pyqt5"
pytest tests/ --ignore=tests/viewer/test_segmentation_backends_and_pipeline.py -v
pytest tests/viewer/test_segmentation_backends_and_pipeline.py -v
```

## Citation

If you use IRIS in your research, please cite this software using the metadata in [`CITATION.cff`](CITATION.cff) (or via GitHub's "Cite this repository" button).
