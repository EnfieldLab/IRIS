# HITL Ensemble Phenotyper (`iris_phenotyper.hitl_ensemble`)

Semi-automated 4-stage **Human-in-the-Loop (HITL) Ensemble** phenotyping pipeline for multiplexed spatial proteomics, exposed through the standardized `HITLEnsemblePhenotyper(PhenotyperMethodBase)` adapter.

## 4-Stage Pipeline Architecture

1. **Stage 1 -- Prior-Guided Calibration, EB Core Alignment & Seed Selection (`stage1_seeds.py`)**:
   - Self-calibrating two-regime marker positivity thresholding (`fit_prior_calibrator` / `apply_prior_calibrator`) over raw/arcsinh marker intensities.
   - Composition-safe Empirical-Bayes (EB) core-to-core illumination recovery and isolated negative-control background alignment (`fit_eb_core_aligner` / `apply_eb_core_aligner`).
   - Signed prior similarity scoring and conservative stratified seed selection (`select_high_confidence_cells`) plus leak-free core-grouped outer CV splits (`build_leakfree_outer_cv_splits`).
2. **Stage 2 -- Core-Grouped Model Training, HPO & Temperature Calibration (`stage2_models.py`)**:
   - Defaults to **Optuna TPE + MedianPruner Bayesian Optimization** (`mode="optuna"`) over **XGBoost + CatBoost** (`DEFAULT_MODEL_NAMES = ("xgboost", "catboost")`), while supporting all 4 model families (`MODEL_NAMES = ("xgboost", "catboost", "lightgbm", "random_forest")`) and `"fast_preset"` / `"random_search"` / `"grid_search"` modes.
   - Stratified core-grouped cross-validation with sample/class weighting, prior-derived feature augmentation (`include_prior_features=True`, `ensure_derived_features`), and 1-parameter out-of-fold `TemperatureCalibrator` post-hoc calibration.
3. **Stage 3 -- Diversity-Weighted Ensemble Inference, Conflict Gate & Triage (`stage3_ensemble.py`)**:
   - Quality-weighted linear opinion pooling with zero-vote collapse guard (`predict_ensemble_with_triage`), 6-bit triage flags, co-expression conflict gate, coupled sub-threshold gate, pan-negative auto-unassign (`review_status="auto_unassigned"`), active-learning graduation decay, and confidence tiers (`HIGH`, `LOW`, `HUMAN_VERIFIED`, `VERIFIED_UNASSIGNED`).
4. **Stage 4 -- Active Learning Graduation & Iterative Retraining (`stage4_active_learning.py`)**:
   - Builds Leiden expression micro-clusters (`build_hitl_micro_clusters` via `iris_phenotyper.clustering.run_leiden`), computes boundary-tie & dim-class graduation decay support, and iteratively retrains and recalibrates the ensemble using expert annotations without catastrophic forgetting (`run_active_learning_round`).

## Canonical 12-Class Lineage Prior

`ORDERED_CELL_TYPES` matches the canonical 12-class `lineage` matrix defined across the 12 core lineage markers (`CD45`, `CD3`, `CD4`, `CD8`, `CD20`, `CD56`, `CD11c`, `CD68`, `aSMA`, `CK`, `PD-L1`, `PD-1`; `FoxP3` and `Ki67` are excluded from lineage gating as functional-state channels):

- Structural / Tumor: `aSMA+ cells`, `Epithelial cells`, `PD-L1+ Tumour cells`
- Lymphoid & Myeloid: `B cells`, `CD56+ cells`, `CD11c+ cells`, `Macrophages`
- T-Cell Subsets & Residual: `CD4+ T cells`, `CD8+ T cells`, `PD1+ CD8+ T cells`, `Other T cells`, `Other Immune cells`

## Usage

```python
from iris_phenotyper.hitl_ensemble import (
    DEFAULT_MODEL_NAMES,
    HITLEnsembleConfig,
    HITLEnsemblePhenotyper,
    ensure_derived_features,
)

cfg = HITLEnsembleConfig()  # model_names=('xgboost', 'catboost'), include_prior_features=True
pheno = HITLEnsemblePhenotyper(prior="prior_marker_info.xlsx", config=cfg)  # mode='optuna'
pheno.fit(cohort_df)
result = pheno.predict(cohort_df)
result.validate()
```

## Multi-Block Cohort Benchmark Summary (Blocks A, B, and C)

Evaluated across a 3-block TMA proteomics cohort totaling **491,642 cells across 184 cores** (182/184 imaged; Block A `163,870` cells / `60` cores, Block B `150,808` cells / `62` cores, Block C `176,964` cells / `62` cores), yielding **326,475 canonical 12-class lineage cells** alongside `148,930` `Unassigned` and `16,237` `NaN` cells (`Pooled_ABC`). Metrics below reflect the 5-fold core-grouped OOF evaluation across Stages 1-4:

| Method | Cohort | Evaluated Cells | Accuracy | Balanced Acc | Macro F1 | Cohen's Kappa | ROC-AUC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **HITLEnsemble** | Block A | 114,948 | **0.9953** | 0.9424 | **0.9464** | **0.9936** | **0.9997** |
| **MAPS** | Block A | 114,948 | 0.9805 | **0.9516** | 0.9123 | 0.9731 | 0.9994 |
| **STELLAR** | Block A | 114,948 | 0.9597 | 0.7999 | 0.8127 | 0.9441 | 0.9967 |
| **ASTIR** | Block A | 114,948 | 0.8454 | 0.6796 | 0.5947 | 0.8530 | 0.9359 |
| **HITLEnsemble** | Block B | 96,312 | **0.9973** | 0.9441 | **0.9483** | **0.9964** | **0.9998** |
| **HITLEnsemble** | Block C | 115,215 | **0.9963** | 0.9486 | **0.9508** | **0.9949** | **0.9998** |
| **HITLEnsemble** | **Pooled_ABC** | **326,475** | **0.9963** | 0.9457 | **0.9497** | **0.9949** | -- |
| **MAPS** | Pooled_ABC | 326,475 | 0.9824 | **0.9559** | 0.9268 | 0.9759 | -- |
| **STELLAR** | Pooled_ABC | 326,475 | 0.9511 | 0.8343 | 0.8353 | 0.9329 | -- |
| **HITLEnsemble (PriorOnly)** | Pooled_ABC | 326,475 | 0.8583 | 0.8262 | 0.7143 | 0.8102 | -- |
| **Nimbus** | Pooled_ABC (imaged) | 312,117 | 0.7790 | 0.6449 | 0.6238 | 0.7891 | -- |
| **ASTIR** | Pooled_ABC | 326,475 | 0.7261 | 0.6636 | 0.5044 | 0.6901 | -- |

- **Biological Unassigned Separation (`Pooled_ABC`)**: `14.51%` Unassigned lineage rate with marker z-score contrast `Delta-Z = +2.0574` (`+2.1009` Block A, `+2.3806` Block B, `+1.8076` Block C).
- **Fold-0 Active Learning Efficiency (Block A, `N_eval = 25,590`)**: accuracy / Macro-F1 progresses from `0.8127` / `0.6076` at 0% review to `0.9569` / `0.7803` at 10% (`132/2021` micro-clusters), `0.9747` / `0.8531` at 25% (`363/2021`), `0.9891` / `0.9006` at 50% (`768/2021`), and `0.9938` / `0.9479` at 100% (`2021/2021`).

## Module Layout

- `config.py`: Panel constants (`ORDERED_CELL_TYPES`, `ORDERED_MARKERS`), `MODEL_NAMES`, `DEFAULT_MODEL_NAMES`, `HITLEnsembleConfig`
- `schema_bridge.py`: Cohort column normalization, prior Excel/CSV/rule loading, and default channel-role classification
- `adata_io.py`: Headless `.h5ad` cohort persistence (`build_initial_cohort_adata`, `load_cohort_adata`, `save_cohort_adata`, `update_adata_stage1`, `update_adata_stage3`)
- `stage1_seeds.py`: Marker calibration, EB core aligner, prior scoring, seed selection, and core-grouped CV splits
- `stage2_models.py`: Multi-family model builders, Optuna/random/grid HPO, temperature calibration, and `ensure_derived_features`
- `stage3_ensemble.py`: Diversity-weighted ensemble inference, triage flagging, conflict gate, and review locks
- `stage4_active_learning.py`: Micro-cluster construction, graduation decay, and Stage 4 retraining
- `evaluation.py`: Classification metrics, calibration diagnostics, certainty-tier summaries, and pairwise model agreement
- `adapter.py`: `HITLEnsemblePhenotyper` `PhenotyperMethodBase` wrapper
