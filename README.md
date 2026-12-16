# IRIS: Interactive Research viewer for Integrated Spatial-omics

[![Version 1.0.0](https://img.shields.io/badge/version-1.0.0-0ea5e9.svg)](pyproject.toml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-macOS%20%7C%20Windows-lightgrey.svg)]()
[![Backbone: napari](https://img.shields.io/badge/napari-backbone-blueviolet.svg)](https://napari.org/)

**IRIS** (`v1.0.0`) is a standalone desktop application and modular Python spatial biology platform for **multiplexed tissue imaging** (`mIF`, `CODEX`, `MIBI`, `IMC`), using **napari** as its interactive visualization backbone (not currently packaged as a napari plugin). Built as a modular multi-package architecture (`iris_common`, `iris_phenotyper`, `iris_analyzer`, and `iris_viewer`), IRIS unifies multi-backend segmentation, human-in-the-loop (HITL) single-cell phenotyping, downstream spatial analytics, multi-core tissue microarray (TMA) management, Figure Studio export, bidirectional Scanpy/Squidpy `.h5ad` interoperability, and headless CLI diagnostics and spatial analysis pipelines.

<p align="center">
  <img src="image/iris_blink.gif" alt="IRIS Viewer Overview" width="700">
</p>

## Installation (macOS & Windows)

### Prerequisites
- Python `3.10` recommended (`>=3.10, <3.13`)
- Conda (`environment.yml`) or `venv` + `pip`
- Acceleration: Apple Silicon (`mps`, macOS), NVIDIA GPU (`cuda`, Windows), or multi-core CPU

### Option A: Conda (Recommended on macOS & Windows)
```bash
git clone https://github.com/EnfieldLab/IRIS.git
cd IRIS

conda env create -f environment.yml
conda activate iris
pip install -e . --no-deps
```

`environment.yml` creates a single turnkey Python `3.10` `conda-forge` environment containing the full verified IRIS stack out of the box: **Cellpose**, **InstanSeg**, **StarDist**, **Manual Gating**, **Clustering** (Leiden / PhenoGraph / MiniBatchKMeans), **HITL Ensemble** (`XGBoost`, `LightGBM`, `CatBoost`, `Optuna`, `imbalanced-learn`), and **Spatial Analyzer**, with native OpenMP included. Install optional test/dev tools (`pip install -e ".[dev]"`) or optional non-PyPI **CellSAM** (`pip install git+https://github.com/vanvalenlab/cellSAM.git`) separately as needed.

### Option B: Virtual Environment + Pip (macOS & Windows)
```bash
git clone https://github.com/EnfieldLab/IRIS.git
cd IRIS
```

```bash
# macOS (Python 3.10 recommended)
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

*(macOS pip note: on fresh macOS environments, install OpenMP with `brew install libomp` so PyPI `xgboost` and `lightgbm` wheels load `@rpath/libomp.dylib` cleanly, while Option A Conda already handles OpenMP dependencies via `conda-forge`; IRIS also pins `scipy` (`>=1.14.1,<1.15`) on macOS across `conda-forge` and `pip` so Mach-O extensions load cleanly under `dyld` across older (Monterey–Sequoia) and newer (15.6+ / Tahoe) macOS releases.)*

*(Windows notes: if using CUDA GPUs, install the matching PyTorch CUDA wheel from `pytorch.org` before `pip install -e ".[segmentation]"` or `".[all]"`; IRIS sets safe OpenMP and TensorFlow GPU growth defaults automatically on both macOS and Windows, and resolves cached Nimbus weights via `IRIS_NIMBUS_CHECKPOINT` or `%LOCALAPPDATA%\iris\nimbus\V1.pt`.)*

### Optional Dependency Extras
| Extra | Command | Included Packages |
| :--- | :--- | :--- |
| **Core** | `pip install -e .` | napari, numpy, scipy (`>=1.14.1,<1.15` on macOS; `>=1.14.0` elsewhere), pandas, scikit-image, scikit-learn, matplotlib, tifffile, imagecodecs, zarr (`>=2.16,<3`), qtpy, PyQt6 (`>=6.5`), dask, openpyxl, pyarrow, shapely, anndata (`>=0.10,<0.12`), scanpy, umap-learn, python-igraph, leidenalg |
| **Segmentation** | `pip install -e ".[segmentation]"` | Unified suite: `cellpose>=3.1`, `instanseg-torch>=0.1.0`, `stardist>=0.9.2`, `csbdeep>=0.8.2`, `keras>=3.0`, `tensorflow>=2.16` (excluded on Windows ARM64), `torch>=2.0`, `torchvision`, `requests`, `tqdm` |
| **Segmentation (Individual)** | `pip install -e ".[cellpose]"`, `".[instanseg]"`, `".[stardist]"` | Install individual backends separately; optional non-PyPI **CellSAM** remains separate (`pip install git+https://github.com/vanvalenlab/cellSAM.git` + `.[cellsam]`) |
| **HITL Ensemble** | `pip install -e ".[hitl]"` | xgboost, catboost, lightgbm, optuna, imbalanced-learn |
| **Phenotyping** | `pip install -e ".[astir,maps,stellar,cellsighter,nimbus]"` | astir, torch, torchvision, opencv-python-headless (`>=4.8.0`), huggingface-hub (`>=0.20.0`), requests |
| **Spatial** | `pip install -e ".[spatial]"` | squidpy (`>=1.3.0`), scipy, scikit-learn |
| **All Features** | `pip install -e ".[all]"` | Full Cellpose/InstanSeg/StarDist segmentation, phenotyping, HITL (`imbalanced-learn` included), and spatial stack (CellSAM kept separate/optional) |
| **Development** | `pip install -e ".[dev]"` | pytest, pytest-qt, mypy, ruff, coverage, tomli (Python `<3.11`) |

### Segmentation Suite Setup & Platform Notes (Cellpose, InstanSeg, StarDist)
- **Unified Single Environment**: `conda env create -f environment.yml` or `pip install -e ".[segmentation]"` installs **Cellpose**, **InstanSeg**, and **StarDist** together in one environment. **CellSAM** remains optional and separate (`pip install git+https://github.com/vanvalenlab/cellSAM.git`).
- **macOS (Apple Silicon)**: Cellpose and InstanSeg automatically use `mps` acceleration under `--device auto` (or `--device mps`), and IRIS configures safe OpenMP defaults (`KMP_DUPLICATE_LIB_OK=TRUE`, `OMP_NUM_THREADS=1`) at startup.
- **Windows (NVIDIA CUDA)**: Install the matching PyTorch CUDA wheel from `pytorch.org` first before installing `.[segmentation]` or `.[all]`. IRIS automatically sets `TF_FORCE_GPU_ALLOW_GROWTH=true` so TensorFlow/StarDist shares GPU memory cleanly without starving PyTorch VRAM.
- **Windows Notes**: Install Microsoft C++ Build Tools if `pip` builds `stardist` from source (`sdist`). When extracting pretrained StarDist weights without Windows symlink privileges (`WinError 1314`), IRIS automatically falls back to directory copying. On Windows ARM64 (`win32` `ARM64`), TensorFlow/StarDist is excluded by environment marker: use an x64 Python environment if StarDist is required, while Cellpose and InstanSeg run natively.
- **Optional Cellpose `dinov3`**: The optional `dinov3` package is only required when running Cellpose `cpdino` or `cpdino-vitb`; default `cpsam_v2` and `cpsam` models work without `dinov3`.
- **Offline Workstations & Pre-Cached Weights**: Inspect installed backends with `iris setup-segmentation --check-only`, or pre-cache default pretrained weights (`cpsam_v2`, `fluorescence_nuclei_and_cells`, `2D_versatile_fluo`) and verify synthetic `64x64` inference ahead of time with `iris setup-segmentation --download-weights --verify-inference`.

## CLI Diagnostics & Launching the Desktop Viewer

### 1. Verify Installation & Pre-Cache Segmentation Weights
After activating your environment, verify the IRIS CLI, hardware acceleration, package readiness, and default segmentation weights (`Cellpose`, `InstanSeg`, `StarDist`) without opening a GUI window:

```bash
iris --version
iris info
iris setup-segmentation --check-only
iris setup-segmentation --download-weights --verify-inference
```

Expected output on an Apple Silicon macOS environment with cached segmentation weights:

```text
(iris) $ iris --version
IRIS 1.0.0

(iris) $ iris info
IRIS 1.0.0 Runtime Info
System: macOS 24.5.0 (arm64) | Python 3.10.20
Hardware: 12 CPU cores | RAM 48.0 GB
PyTorch: 2.14.0 | CUDA: unavailable | MPS: available | Device Pref: auto
Runtime: QT_API=pyqt6 | Log Verbosity=detailed | Log File=none
Optional Packages:
  - napari: installed (0.7.1)
  - cellpose: installed (4.2.1.1)
  - stardist: installed (0.9.2)
  - instanseg: installed (0.1.1)
  - tensorflow: installed (2.21.0)
  - keras: installed (3.12.4)
  - cellsam: not installed
  - astir: not installed
  - torch_geometric (stellar): not installed
  - nimbus_inference: not installed
Segmentation Suite (Cellpose / InstanSeg / StarDist):
  - Cellpose: installed (4.2.1.1) | default=cpsam_v2 (weights cached)
    note: Optional 'dinov3' not installed (cpsam_v2/cpsam ready; cpdino models require dinov3)
  - InstanSeg: installed (0.1.1) | default=fluorescence_nuclei_and_cells (weights cached)
  - StarDist: installed (0.9.2) | default=2D_versatile_fluo (weights cached)
Cache Directories:
  - CELLPOSE_LOCAL_MODELS_PATH: ~/.cache/iris/cellpose
  - INSTANSEG_MODEL_PATH: ~/.cache/iris/instanseg_models
  - INSTANSEG_BIOIMAGEIO_PATH: ~/.cache/iris/bioimageio
  - TORCH_HOME: ~/.cache/iris/torch
  - HF_HOME: ~/.cache/iris/huggingface
  - KERAS_HOME: ~/.keras

(iris) $ iris setup-segmentation --check-only
IRIS Segmentation Setup (device=auto):
  - Cellpose: installed (4.2.1.1) | default=cpsam_v2 (weights cached)
    weights: ~/.cache/iris/cellpose/cpsam_v2
    note: Optional 'dinov3' not installed (cpsam_v2/cpsam ready; cpdino models require dinov3)
  - InstanSeg: installed (0.1.1) | default=fluorescence_nuclei_and_cells (weights cached)
    weights: ~/.cache/iris/bioimageio/fluorescence_nuclei_and_cells/0.1.1/instanseg.pt
  - StarDist: installed (0.9.2) | default=2D_versatile_fluo (weights cached)
    weights: ~/.keras/models/StarDist2D/2D_versatile_fluo/2D_versatile_fluo/config.json

(iris) $ iris setup-segmentation --download-weights --verify-inference
IRIS Segmentation Setup (device=auto):
  - Cellpose: installed (4.2.1.1) | default=cpsam_v2 (weights cached) | download=ok | inference=ok (device=mps, nuclei=2)
    weights: ~/.cache/iris/cellpose/cpsam_v2
    note: Optional 'dinov3' not installed (cpsam_v2/cpsam ready; cpdino models require dinov3)
  - InstanSeg: installed (0.1.1) | default=fluorescence_nuclei_and_cells (weights cached) | download=ok | inference=ok (device=mps, nuclei=2)
    weights: ~/.cache/iris/bioimageio/fluorescence_nuclei_and_cells/0.1.1/instanseg.pt
  - StarDist: installed (0.9.2) | default=2D_versatile_fluo (weights cached) | download=ok | inference=ok (device=cpu, nuclei=2)
    weights: ~/.keras/models/StarDist2D/2D_versatile_fluo/2D_versatile_fluo/config.json
```

*(On Windows, default cache paths resolve under `%LOCALAPPDATA%\iris\` and `%USERPROFILE%\.keras\`, or under `IRIS_DATA_DIR` when set; NVIDIA CUDA systems report `device=cuda` during verification.)*

### 2. Initiating & Launching the Desktop Viewer
Activate the `iris` Conda environment (`conda activate iris` on macOS or Windows) or your `.venv` (`source .venv/bin/activate` on macOS; `.\.venv\Scripts\Activate.ps1` on Windows PowerShell), then launch the standalone **napari**-backed IRIS Desktop Viewer via `iris` (or alias `iris-viewer`):

```bash
# Activate environment (Conda on macOS/Windows, or .venv on macOS)
conda activate iris
# source .venv/bin/activate

# 1. Launch empty Desktop Viewer, single image, .h5ad, or resume a saved session
iris
iris-viewer
iris path/to/session.json
iris path/to/slide.ome.tiff
iris path/to/cohort.h5ad

# 2. Launch with an image directory, single-cell annotations, calibrated scale, and device
iris --image-dir path/to/images --annotation path/to/cells.h5ad --scale 0.325 --device auto

# 3. Headless dataset, TIFF/SVS/QPTIFF, table, or .h5ad inspection (optional --json)
iris inspect path/to/cohort_or_image_or_table.h5ad --json
iris info --json

# 4. Headless spatial batch analysis & export (Density, Proportions, Interactions, Neighborhoods)
iris analyze path/to/cells.h5ad -o outputs/spatial_batch \
  --export-mode both --interaction-method cozi --cn-method moving_window \
  --coordinate-units auto --scale 0.325

# 5. Install or uninstall native desktop/application launcher shortcuts (macOS IRIS.app / Windows .lnk)
iris install-shortcut --desktop
iris install-shortcut --dry-run --json
iris install-shortcut --uninstall
```

```powershell
# Windows PowerShell activation, Desktop/Start-Menu shortcut install, & Desktop Viewer launch
conda activate iris
# or for venv: .\.venv\Scripts\Activate.ps1
iris install-shortcut
iris
```

Common `iris` GUI startup flags include `--sample NAME[,NAME2]`, `--mask FILE`, `--mask-dir DIR`, `--marker-colors FILE`, `--celltype-colors FILE`, `--scale UM_PER_PX`, `--device {auto,mps,cuda,cpu}`, and logging flags (`--verbosity {detailed,concise,warn,error,silent}`, `-q`/`--quiet`, `--concise`, `--silent`, `--log-file PATH`). IRIS detects `PyQt6` cleanly by default or respects `QT_API=pyqt6` (`$env:QT_API = "pyqt6"` in Windows PowerShell). Run `iris --help`, `iris info --help`, `iris inspect --help`, `iris analyze --help`, `iris setup-segmentation --help`, or `iris install-shortcut --help` for full option lists. Use `iris install-shortcut` (or `Help -> Install Desktop / App Shortcut...` in the viewer menu bar) to create a native macOS `~/Applications/IRIS.app` bundle (with optional `--desktop` symlink) or Windows Start Menu / Desktop `.lnk` shortcuts (`--no-desktop` to omit Desktop).

### 3. End-to-End Interactive Workflow
1. **Load Image Data**: In **Control**, load pyramidal OME-TIFF, QPTIFF, SVS/BTF, multi-page TIFF, or 1-channel-per-TIFF folders; embedded pixel size (`µm/px`) is normalized automatically (`PixelSizeXUnit` `"px"`/`"pixel"` stays uncalibrated; read-only raw folders transparently route `.iris_*` and `iris_masks` sidecars under `IRIS_DATA_DIR/workspaces/`), and external tables/AnnData (`.csv`, `.xlsx`, `.parquet`, `.h5ad`) support `Auto (px / µm)` coordinate normalization.
2. **Run Segmentation & QC**: In **Segmentation**, run **Cellpose**, **StarDist**, **InstanSeg**, **CellSAM**, or watershed fallback, mask artifacts in **Artifact QC**, curate disagreements in **Segmentation Studio**, and extract features.
3. **Phenotype Single Cells**: In **Phenotyper**, run **Manual Gating Studio**, unsupervised clustering (**Leiden** / **PhenoGraph** / **MiniBatchKMeans**), reference methods (**ASTIR**, **MAPS**, **STELLAR**, **CellSighter**, **Nimbus**), or **HITL Ensemble Studio** + **IRIS Grid**.
4. **Analyze Spatial Microenvironments**: In **Analyzer**, build tissue masks with acellular exclusion holes, compute calibrated densities, CLR/diversity proportions + Local Shannon Diversity, COZI/Classical/CCR/NND/Co-Occurrence interactions, and Moving Window / Spatial-LDA / COZI Neighbor Preference neighborhoods with native napari controls sync.
5. **Export Figures & Tables**: Export curated masks (`.ome.tif`, `.tiff`), tables (`.csv`, `.xlsx`, `.parquet`, `.h5ad`), batch spatial reports (`SpatialBatchExportDialog`), and journal figures via **Figure Studio**.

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
- **Coordinate Normalization & Bidirectional `.h5ad` Support**: `IrisDataAdapter` and `ensure_canonical_dataframe` support `Auto (px / µm)`, `Pixels (px)`, and `Micrometers (µm)` coordinate normalization into canonical 0-based image pixel coordinates. Bidirectional Scanpy/Squidpy `.h5ad` I/O (`iris_common.anndata_io`, `PhenotypingPredictionResult.write_to_anndata`, and analyzer `.write_to_anndata()`) works cleanly across Viewer, Phenotyper, and Spatial Analyzer for multiplexed imaging single-cell compartment layers (`nuclear`, `cytoplasm`, `membrane`) across both dense and sparse `AnnData` matrices without unnecessary densification.
- **Multi-Format Exports**: Export across OME-TIFF, TIFF, PNG, NumPy (`.npy`/`.npz`), CSV, TSV, Excel (`.xlsx`), Apache Parquet (`.parquet`), JSON, and AnnData (`.h5ad`).

### 5. Figure Studio & ROI Export
- **Figure Studio**: Interactive `FigureStudioDialog` (`PublicationPlotStudioDialog`) and `TabbedPublicationStudioDialog` for journal-ready Matplotlib styling, collision-free statistical significance brackets, high-DPI clipboard copy, Illustrator-compatible vector/raster export (PNG, TIFF, PDF, SVG, EPS, JPEG), and multi-sheet Excel Source Data workbooks.
- **Calibrated Canvas & ROI Screenshot**: Interactive canvas size presets, calibrated micrometer (`µm`) or pixel (`px`) scale bar overlay (`CanvasScaleBarOverlay`), canvas legend overlay (`CanvasLegendOverlay`), ROI preview/curation selection, and direct high-resolution canvas screenshot/clipboard capture.

## Architectural Overview

```text
IRIS/
├── src/
│   ├── iris_common/           # Shared schema, AnnData I/O, domain types, group statistics, theme & Figure Studio
│   │   ├── engine/            # Cohort statistical testing (Mann-Whitney, Kruskal-Wallis, Tukey-Kramer, FDR)
│   │   └── widgets/           # Theme tokens, SampleScopeBar, FigureStudioDialog / TabbedPublicationStudioDialog
│   ├── iris_phenotyper/       # Headless phenotyping adapters, clustering & evaluation
│   │   ├── hitl_ensemble/     # 4-stage HITL Optuna ensemble (Stage 1-4 + AnnData I/O + schema bridge)
│   │   ├── astir/             # ASTIR variational inference pipeline & adapter
│   │   ├── maps/              # MAPS 4-layer MLP pipeline & adapter
│   │   ├── stellar/           # STELLAR GraphSAGE spatial GNN pipeline & adapter
│   │   ├── cellsighter/       # CellSighter ResNet50 image-crop pipeline & adapter
│   │   └── nimbus/            # Nimbus Residual U-Net positivity pipeline & adapter
│   ├── iris_analyzer/         # Downstream spatial analytics engines, batch export & dockable studio panels
│   │   └── widgets/           # Density, Proportion, Pairwise Interactions, Neighborhoods & SpatialBatchExportDialog
│   └── iris_viewer/           # Interactive napari desktop viewer, services, I/O & curation studio
│       ├── main.py            # CLI entrypoint (`iris` / `iris-viewer`, `info`, `inspect`, `analyze`, `setup-segmentation`, `install-shortcut`)
│       ├── app/               # ViewerController & domain services (Image, MultiSample, Review, Batch, Curation)
│       ├── core/              # AppContext, ViewerAppState, layer conventions, property sync & session persistence
│       ├── engine/            # Segmentation backends, Artifact QC, Disagreement, Curation & Feature Extraction
│       ├── io/                # Lazy TIFF/OME-TIFF/QPTIFF loaders, exporters & IrisDataAdapter
│       └── widgets/           # Dockable control, segmentation, gating, IRIS Grid & marker expression panels
└── tests/                     # Automated unit, integration, phenotyper, analyzer & GUI test suites
```

## Automated Test Suite

```bash
# macOS: CI-scoped suite & full segmentation backends suite
QT_API=pyqt6 pytest --ignore=tests/phenotyper/test_astir.py --ignore=tests/phenotyper/test_maps.py --ignore=tests/phenotyper/test_stellar.py --ignore=tests/phenotyper/test_cellsighter.py --ignore=tests/phenotyper/test_nimbus.py -m "not external_phenotyper" -v
QT_API=pyqt6 pytest tests/viewer/test_segmentation_backends_and_pipeline.py -v
```

```powershell
# Windows PowerShell: CI-scoped suite & full segmentation backends suite
$env:QT_API = "pyqt6"
pytest --ignore=tests/phenotyper/test_astir.py --ignore=tests/phenotyper/test_maps.py --ignore=tests/phenotyper/test_stellar.py --ignore=tests/phenotyper/test_cellsighter.py --ignore=tests/phenotyper/test_nimbus.py -m "not external_phenotyper" -v
pytest tests/viewer/test_segmentation_backends_and_pipeline.py -v
```
