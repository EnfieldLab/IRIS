# IRIS: Interactive Research Viewer for Integrated Spatial-omics

[![Version 1.0.0](https://img.shields.io/badge/version-1.0.0-0ea5e9.svg)](pyproject.toml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-macOS%20%7C%20Linux%20%7C%20Windows-lightgrey.svg)]()
[![Framework: napari](https://img.shields.io/badge/napari-plugin-blueviolet.svg)](https://napari.org/)

**IRIS** (v1.0.0) is an interactive, high-performance spatial biology platform for multiplexed tissue imaging (mIF, CODEX, MIBI, IMC). Built as a modular multi-package architecture (`iris_common`, `iris_phenotyper`, `iris_analyzer`, and `iris_viewer`), IRIS unifies multi-backend segmentation, human-in-the-loop (HITL) single-cell phenotyping, downstream spatial analytics, multi-core tissue microarray (TMA) management, publication-ready figure export, and reproducible headless benchmark pipelines.

<p align="center">
  <img src="image/iris_blink.gif" alt="IRIS Viewer Overview" width="700">
</p>

---

## Key Capabilities

### 1. Segmentation & Quality Control
- **Segmentation Models**: Modular pipeline (`SegmentationSequence`) with **Cellpose**, **StarDist**, **InstanSeg**, **CellSAM**, watershed fallback, and 1-to-1 nuclear-cytoplasm mask reconciliation.
- **Artifact QC & Curation**: Multi-scale tissue QC (`ArtifactQCPanelWidget`) to exclude fold/bubble/necrosis regions, paired with `SegmentationStudioDialog` and `CurationService` for multi-model disagreement inspection and contour editing.

### 2. Single-Cell Phenotyping
- **HITL Ensemble (`HITLEnsemblePhenotyper`)**: 4-stage semi-automated pipeline combining (1) prior-guided 3-regime GMM marker calibration and composition-safe Empirical-Bayes core alignment, (2) Optuna Bayesian hyperparameter-tuned **XGBoost + CatBoost** classifiers (with optional LightGBM and Random Forest), (3) diversity-weighted probability pooling and open-world `HIGH`/`MEDIUM`/`LOW` triage, and (4) interactive Stage 4 micro-cluster active learning (`HITLEnsembleStudioDialog`) plus the pan/zoom **IRIS Grid** (`IRISGridDialog`, `SpatialPatchGalleryWidget`) multi-tile patch mosaic.
- **Manual Gating Studio**: Interactive flow-cytometry-style biaxial, 1D histogram, and 3D trivariate gating (`ManualGatingWidget`, `GatingStudioDialog`) with polygon and rectangle gates, automated Otsu/valley thresholding, hierarchical gating trees, and cross-sample cohort yield analysis (`SampleImpactDialog`).
- **Unsupervised Clustering & Marker Profiling**: QThread-safe k-NN community detection (**Leiden**, **PhenoGraph**, **MiniBatchKMeans** via `iris_phenotyper.clustering`) paired with interactive heatmap, dot-plot, and UMAP inspection (`MarkerExpressionDialog`).
- **Integrated Reference Phenotypers**: Unified `PhenotyperMethodBase` adapters and headless pipelines for **ASTIR** (probabilistic Bayesian variational inference), **MAPS** (supervised tabular 4-layer feed-forward MLP with class-balanced sampling), **STELLAR** (GraphSAGE spatial graph neural network with cross-region transfer and open-world novelty detection), **CellSighter** (ResNet50 multi-channel image crop ensemble), and **Nimbus** (zero-shot Residual U-Net marker positivity prediction and consensus clustering).

### 3. `iris_analyzer` Spatial Analytics
- **Density, Proportions & Diversity**: Calibrated ROI/tissue density (`compute_cell_density`), total/parent/compartment proportions with CLR transforms (`compute_cell_proportions`), and Shannon/Simpson/Pielou diversity indices (`compute_sample_diversity`).
- **Spatial Graphs, Interactions & Microenvironments**: Fast sparse-matrix permutation tests (`run_pairwise_interactions` on $k$-NN/Delaunay/radius graphs), moving-window Cellular Neighborhoods (`run_moving_window_cn`), ADMM-smoothed **Spatial-LDA** topics (`run_spatial_lda`), and cohort group statistics (`run_group_comparison`).

### 4. Multi-Sample TMA Cohort & Multi-Format I/O
- **TMA Multi-Core Management**: Automated core/FOV discovery (`discover_image_files`), synchronized multi-sample canvas alignment (`MultiSampleComparisonWidget`, `MultiSampleService`), and batch processing across entire cohorts (`BatchService`).
- **Multi-Format I/O & Schema Bridge**: Lazy Dask-backed multi-channel TIFF / OME-TIFF loading with OME-XML channel name probing (`load_multichannel_tiff`, `probe_ome_channel_names`), schema-normalized cohort ingestion (`IrisDataAdapter`, `IrisPhenotypeMapper`), and exports across OME-TIFF, TIFF, PNG, NumPy (`.npy`/`.npz`), CSV, TSV, Excel (`.xlsx`), Apache Parquet, JSON, and AnnData (`.h5ad`).

### 5. Publication Figure Studio & Calibrated ROI Export
- **Publication Figure Studio**: Interactive `PublicationPlotStudioDialog` and `TabbedPublicationStudioDialog` for journal-ready Matplotlib styling, collision-free statistical significance brackets, high-DPI clipboard copy, Illustrator-compatible vector/raster export (PNG, TIFF, PDF, SVG, JPEG), and multi-sheet Excel Source Data workbooks.
- **Calibrated Canvas & ROI Capture**: Interactive canvas size presets, calibrated micrometer (`µm`) or pixel (`px`) scale bar overlay (`CanvasScaleBarOverlay`), canvas legend overlay (`CanvasLegendOverlay`), ROI preview/curation selection, and direct high-resolution canvas screenshot/clipboard capture.

### 6. Standalone Reproducible Cohort & Paper Benchmark Scripts
- **Portable Headless CLI (`scripts/`)**: Self-contained scripts for reproducing the 12-class Block A 6-method benchmark (`reproduce_block_a_benchmarks.py`), running the 3-block (184 TMA cores, 491,642 cells, 326,475 canonical lineage cells) phenotyping & 41-column Excel integration pipeline (`reproduce_multiblock_phenotyping.py`), and running read-only verification (`verify_reproducibility.py`).
- **Paper Benchmarks**: Dedicated per-method reproduction drivers (`src/iris_phenotyper/<method>/reproduce_paper.py`) for reproducing published ASTIR, MAPS, STELLAR, CellSighter, and Nimbus benchmarks.

---

## Multi-Block Benchmark Summary (12 Canonical Lineage Classes)

Evaluated across 184 TMA cores (491,642 total cells; 326,475 canonical 12-class lineage cells across Blocks A, B, and C; `Nimbus` evaluated on all 182 imaged cores totaling 312,117 lineage cells) using 5-fold core-disjoint `GroupKFold`:

| Cohort / Block | HITLEnsemble (Acc / Macro-F1) | MAPS (Acc / Macro-F1) | STELLAR (Acc / Macro-F1) | HITLEnsemble_PriorOnly (Acc / Macro-F1) | Nimbus (Acc / Macro-F1) | ASTIR (Acc / Macro-F1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Block A** (`60` cores, `N=114,948`) | **0.9953 / 0.9464** | 0.9805 / 0.9123 | 0.9597 / 0.8127 | **0.8816 / 0.6900** | 0.7855 / 0.6360 | 0.8454 / 0.5947 |
| **Block B** (`62` cores, `N=96,312`) | **0.9973 / 0.9483** | 0.9849 / 0.9329 | 0.9559 / 0.8454 | **0.8616 / 0.7105** | 0.7850 / 0.6684 | 0.7684 / 0.5173 |
| **Block C** (`62` cores, `N=115,215`) | **0.9963 / 0.9508** | 0.9821 / 0.9263 | 0.9384 / 0.8182 | **0.8324 / 0.7035** | 0.7681 / 0.5876 | 0.5717 / 0.4189 |
| **Pooled ABC** (`184` cores, `N=326,475`) | **0.9963 / 0.9497** | 0.9824 / 0.9268 | 0.9511 / 0.8353 | **0.8583 / 0.7143** | 0.7790 / 0.6238 | 0.7261 / 0.5044 |

On Block A Fold 0 (58 imaged cores, 11 held-out test cores, `N=19,447`), `CellSighter` achieved `0.8978 / 0.7666` compared with `0.9964 / 0.9358` for `HITLEnsemble`. See [`scripts/README.md`](scripts/README.md) for full reproduction and verification commands.

---

## Architectural Overview

```text
IRIS/
├── src/
│   ├── iris_common/           # Shared schema, domain types, group statistics, theme & Publication Studio
│   │   ├── engine/            # Cohort statistical testing (Mann-Whitney, Kruskal-Wallis, FDR)
│   │   └── widgets/           # Theme tokens, SampleScopeBar, PublicationPlotStudioDialog
│   ├── iris_phenotyper/       # Headless phenotyping adapters, clustering, evaluation & paper benchmarks
│   │   ├── hitl_ensemble/     # 4-stage HITL Optuna ensemble (Stage 1-4 + AnnData I/O + schema bridge)
│   │   ├── astir/             # ASTIR variational inference pipeline & adapter
│   │   ├── maps/              # MAPS 4-layer MLP pipeline & adapter
│   │   ├── stellar/           # STELLAR GraphSAGE spatial GNN pipeline & adapter
│   │   ├── cellsighter/       # CellSighter ResNet50 image-crop pipeline & adapter
│   │   └── nimbus/            # Nimbus Residual U-Net positivity pipeline & adapter
│   ├── iris_analyzer/         # Downstream spatial analytics engines & dockable studio panels
│   │   └── widgets/           # Density, Proportion, Pairwise Interactions & Cellular Neighborhood UIs
│   └── iris_viewer/           # Interactive napari desktop viewer, services, I/O & curation studio
│       ├── main.py            # CLI entrypoint (`iris` / `iris-viewer`)
│       ├── app/               # ViewerController & domain services (Image, MultiSample, Review, Batch, Curation)
│       ├── core/              # AppContext, ViewerAppState, layer conventions & session persistence
│       ├── engine/            # Segmentation backends, Artifact QC, Disagreement, Curation & Feature Extraction
│       ├── io/                # Lazy TIFF/OME-TIFF loaders, exporters & IrisDataAdapter
│       └── widgets/           # Dockable control, segmentation, gating, IRIS Grid & marker expression panels
├── scripts/                   # Standalone headless cohort benchmark & verification CLI scripts
└── tests/                     # Automated unit, integration, phenotyper, analyzer & GUI test suites
```

---

## Installation (macOS, Linux & Windows)

### Prerequisites
- Python >= 3.10 (< 3.13 recommended)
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

### Option B: Virtual Environment + Pip (`macOS` / `Windows`)
```bash
git clone https://github.com/EnfieldLab/IRIS.git
cd IRIS
python -m venv .venv
```

```bash
# macOS / Linux
source .venv/bin/activate
pip install -e ".[all]"
```

```powershell
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
pip install -e ".[all]"
```

*(Windows notes: if using CUDA GPUs, install the matching PyTorch CUDA wheel from `pytorch.org` before `pip install -e ".[hitl]"`; IRIS sets safe OpenMP defaults automatically on both macOS and Windows, and resolves cached Nimbus weights via `IRIS_NIMBUS_CHECKPOINT` or `%LOCALAPPDATA%\iris\nimbus\V1.pt`.)*

### Optional Dependency Extras
| Extra | Command | Included Packages |
| :--- | :--- | :--- |
| **Core** | `pip install -e .` | napari, numpy, scipy, pandas, scikit-image, scikit-learn, tifffile, dask, openpyxl, shapely, anndata, scanpy, umap-learn, python-igraph, leidenalg |
| **HITL Ensemble** | `pip install -e ".[hitl]"` | xgboost, catboost, lightgbm, optuna |
| **Segmentation** | `pip install -e ".[cellpose,stardist,instanseg,cellsam]"` | cellpose, stardist, csbdeep, tensorflow, instanseg-torch, cellSAM, torch |
| **Phenotyping** | `pip install -e ".[astir,maps,stellar,cellsighter,nimbus]"` | astir, torch, torchvision, opencv-python, huggingface-hub, requests |
| **Spatial** | `pip install -e ".[spatial]"` | squidpy, scipy, scikit-learn |
| **All Features** | `pip install -e ".[all]"` | Full segmentation, phenotyping, HITL, and spatial stack |
| **Development** | `pip install -e ".[dev]"` | pytest, pytest-qt, mypy, ruff |

---

## Quickstart & CLI

Launch the interactive desktop application (`iris` / `iris-viewer`):

```bash
iris --version                 # Show installed version (1.0.0)
iris                           # Launch interactive napari viewer
iris path/to/session.json      # Launch and auto-load a saved session JSON
```

### End-to-End Interactive Workflow
1. **Load Image Data**: In **Control**, load multi-channel TIFF / OME-TIFF images or TMA folders, tune contrast/colors, and set calibration (`µm/px`).
2. **Run Segmentation & QC**: In **Segmentation**, run **Cellpose**, **StarDist**, **InstanSeg**, **CellSAM**, or watershed fallback, mask artifacts in **Artifact QC**, curate disagreements in **Segmentation Studio**, and extract features.
3. **Phenotype Single Cells**: In **Phenotyper**, run **Manual Gating Studio**, unsupervised clustering (**Leiden** / **PhenoGraph** / **KMeans**), reference methods (**ASTIR**, **MAPS**, **STELLAR**, **CellSighter**, **Nimbus**), or **HITL Ensemble Studio** + **IRIS Grid**.
4. **Analyze Spatial Microenvironments**: In **Analyzer**, quantify densities, CLR/diversity proportions, SpMM interactions, Cellular Neighborhoods, and Spatial-LDA topics across cohort groups.
5. **Export Figures & Tables**: Export curated masks (`.ome.tif`, `.tiff`), tables (`.csv`, `.xlsx`, `.parquet`, `.h5ad`), and journal figures via **Publication Figure Studio**.

---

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
```

```powershell
# Windows PowerShell equivalents
$env:IRIS_TEST_DIR = "C:\path\to\IRIS_Test"
$env:IRIS_BENCHMARKS_DIR = "C:\path\to\IRIS_Benchmarks"
python scripts\verify_reproducibility.py --data-dir "$env:IRIS_TEST_DIR" --benchmarks-dir "$env:IRIS_BENCHMARKS_DIR"
```

See [`scripts/README.md`](scripts/README.md) for all flags (`--in-place-excel`, `--output-excel-dir`, `--skip-excel-write`, `--strict-paper`, `--fresh`, `--skip-live-inference`).

---

## Automated Test Suite

```bash
# macOS / Linux: main suite & segmentation backends suite
QT_API=pyqt5 pytest tests/ --ignore=tests/test_segmentation_backends.py -v
QT_API=pyqt5 pytest tests/test_segmentation_backends.py -v
```

```powershell
# Windows PowerShell
$env:QT_API = "pyqt5"
pytest tests/ --ignore=tests/test_segmentation_backends.py -v
pytest tests/test_segmentation_backends.py -v
```
