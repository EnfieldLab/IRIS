"""HITL Ensemble Configuration.

Centralized constants, model defaults, and tunable dataclass configuration for
the 4-stage semi-automated Human-in-the-Loop (HITL) ensemble phenotyper.
"""
from __future__ import annotations

import sys
from dataclasses import asdict, dataclass, fields
from typing import Any, Dict, Mapping, Tuple

# Core panel & feature definitions
MODEL_NAMES: Tuple[str, ...] = ("xgboost", "catboost", "lightgbm", "random_forest")
DEFAULT_MODEL_NAMES: Tuple[str, ...] = ("xgboost", "catboost")

TECHNICAL_CHANNEL_ALIASES: Tuple[str, ...] = (
    "DAPI",
    "Hoechst",
    "Hoechst33342",
    "TRITC",
    "Cy5",
    "Autofluorescence",
    "AF",
)

DEFAULT_EXCLUDED_FUNCTIONAL: Tuple[str, ...] = ("Ki67",)

MORPHOLOGICAL_FEATURES: Tuple[str, ...] = ("area", "sphericity", "elongation")

NON_CELLTYPE_LABELS: Tuple[str, ...] = (
    "Unassigned",
    "Unknown",
    "Unresolved",
    "",
)

MANUAL_GATING_COL: str = "GROUP"
GROUP_COL: str = "file"
INCLUDE_MORPHOLOGY: bool = True

DEFAULT_PROTEIN_MARKERS: Tuple[str, ...] = (
    "CD3",
    "FoxP3",
    "CD4",
    "CD8",
    "CD20",
    "CD56",
    "CD11c",
    "CD68",
    "aSMA",
    "PD-L1",
    "CD45",
    "PD-1",
    "CK",
)

ORDERED_MARKERS: Tuple[str, ...] = (
    "CD3",
    "CD4",
    "FoxP3",
    "CD8",
    "CD20",
    "CD56",
    "CD11c",
    "CD68",
    "CD45",
    "aSMA",
    "CK",
    "PD-L1",
    "PD-1",
)

ORDERED_CELL_TYPES: Tuple[str, ...] = (
    "aSMA+ cells",
    "Epithelial cells",
    "PD-L1+ Tumour cells",
    "B cells",
    "CD56+ cells",
    "CD11c+ cells",
    "Macrophages",
    "CD4+ T cells",
    "CD8+ T cells",
    "PD1+ CD8+ T cells",
    "Other T cells",
    "Other Immune cells",
)

# Self-calibrating seed selection & EB core alignment parameters
ARCSINH_COFACTOR: float = 1.0
SOFT_EXCLUSION_WEIGHT: float = 0.5
SPILLOVER_QUANTILE: float = 0.90
MIN_SIMILARITY_MARGIN: float = 0.08
COSINE_SIM_TOP_PERCENTILE: int = 22
MIN_CELLS_PER_TYPE: int = 250
MIN_CELLS_RARE_BOOST: int = 50

EB_NEIGHBOR_RADIUS_MULT: float = 2.5
EB_BG_SHRINKAGE_KAPPA: float = 100.0
EB_GAIN_SHRINKAGE_KAPPA: float = 400.0
EB_MIN_CORE_GAIN_RATIO: float = 0.78
EB_BG_DEADZONE_Z: float = 0.20
EB_MAX_BG_SHIFT_Z: float = 1.60

# Core-grouped CV & model calibration parameters
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.2
N_CV_FOLDS: int = 5
N_JOBS: int = 1 if sys.platform in ("darwin", "win32") else 3
IMBALANCE_STRATEGY: str = "class_weight"
CLASS_WEIGHT_POWER: float = 0.25
MAX_CLASS_WEIGHT: float = 5.0
RANDOM_SEARCH_N_ITER: int = 10
OPTUNA_N_TRIALS: int = 25
BOOSTING_MAX_ROUNDS: int = 800
EARLY_STOPPING_ROUNDS: int = 30
OVERFIT_GAP_THRESHOLD: float = 0.03
TEMP_CAL_SMOOTHING: float = 1e-2

# Ensemble consensus, conflict gate & active learning parameters
ENSEMBLE_AGREEMENT_THRESHOLD: float = 0.75
MIN_PREDICTION_PROBABILITY: float = 0.50
MIN_TOP2_PROB_MARGIN: float = 0.20
PAN_NEGATIVE_RATIO_THRESHOLD: float = 0.85
CONFLICT_VIOLATION_THRESHOLD: float = 1.00
SUBTHRESH_TERM_PROB_FLOOR: float = 0.40
SUBTHRESH_ALL_PROB_FLOOR: float = 0.10
SUBTHRESH_CONFLICT_MAX: float = 0.20
AL_PAIR_DECAY_N0: float = 25.0
AL_DIM_CLASS_DECAY_N0: float = 15.0
HUMAN_VERIFIED_SAMPLE_WEIGHT: float = 2.0
MIN_UNASSIGNED_CLASS_SAMPLES: int = 30

TRIAGE_CATEGORIES: Tuple[str, ...] = (
    "Ensemble Disagreement",
    "Borderline / Subtype Tie",
    "Co-Expression Conflict",
    "Pan-Negative Unstained",
)

# Canonical model base defaults
BASE_DEFAULTS_MAP: Dict[str, Dict[str, Any]] = {
    "xgboost": {
        "n_estimators": BOOSTING_MAX_ROUNDS,
        "max_depth": 4,
        "learning_rate": 0.06,
        "min_child_weight": 10,
        "subsample": 0.80,
        "colsample_bytree": 0.80,
        "gamma": 0.3,
        "reg_alpha": 0.05,
        "reg_lambda": 2.0,
    },
    "catboost": {
        "iterations": 600,
        "depth": 5,
        "learning_rate": 0.08,
        "l2_leaf_reg": 5.0,
        "bagging_temperature": 0.8,
        "random_strength": 1.2,
    },
    "lightgbm": {
        "n_estimators": BOOSTING_MAX_ROUNDS,
        "num_leaves": 24,
        "max_depth": 5,
        "learning_rate": 0.06,
        "min_child_samples": 30,
        "subsample": 0.80,
        "colsample_bytree": 0.80,
        "reg_alpha": 0.05,
        "reg_lambda": 2.0,
    },
    "random_forest": {
        "n_estimators": 250,
        "max_depth": 11,
        "min_samples_split": 12,
        "min_samples_leaf": 5,
        "max_features": "sqrt",
    },
}


@dataclass
class HITLEnsembleConfig:
    """Tunable configuration container for all 4 stages of the HITL ensemble."""

    # General feature & model selection
    include_morphology: bool = INCLUDE_MORPHOLOGY
    include_prior_features: bool = True
    enable_eb_alignment: bool = True
    model_names: Tuple[str, ...] = DEFAULT_MODEL_NAMES

    # Stage 1: Calibration & Seed Selection
    arcsinh_cofactor: float = ARCSINH_COFACTOR
    soft_exclusion_weight: float = SOFT_EXCLUSION_WEIGHT
    spillover_quantile: float = SPILLOVER_QUANTILE
    min_similarity_margin: float = MIN_SIMILARITY_MARGIN
    cosine_sim_top_percentile: int = COSINE_SIM_TOP_PERCENTILE
    min_cells_per_type: int = MIN_CELLS_PER_TYPE
    min_cells_rare_boost: int = MIN_CELLS_RARE_BOOST
    n_intensity_bins: int = 5

    # Stage 1: Empirical-Bayes Core Alignment
    eb_neighbor_radius_mult: float = EB_NEIGHBOR_RADIUS_MULT
    eb_bg_shrinkage_kappa: float = EB_BG_SHRINKAGE_KAPPA
    eb_gain_shrinkage_kappa: float = EB_GAIN_SHRINKAGE_KAPPA
    eb_min_core_gain_ratio: float = EB_MIN_CORE_GAIN_RATIO
    eb_bg_deadzone_z: float = EB_BG_DEADZONE_Z
    eb_max_bg_shift_z: float = EB_MAX_BG_SHIFT_Z

    # Stage 2: Cross-Validation, Optimization & Calibration
    random_state: int = RANDOM_STATE
    test_size: float = TEST_SIZE
    n_cv_folds: int = N_CV_FOLDS
    n_jobs: int = N_JOBS
    imbalance_strategy: str = IMBALANCE_STRATEGY
    class_weight_power: float = CLASS_WEIGHT_POWER
    max_class_weight: float = MAX_CLASS_WEIGHT
    random_search_n_iter: int = RANDOM_SEARCH_N_ITER
    optuna_n_trials: int = OPTUNA_N_TRIALS
    boosting_max_rounds: int = BOOSTING_MAX_ROUNDS
    early_stopping_rounds: int = EARLY_STOPPING_ROUNDS
    overfit_gap_threshold: float = OVERFIT_GAP_THRESHOLD
    temp_cal_smoothing: float = TEMP_CAL_SMOOTHING

    # Stage 3 & 4: Ensemble Consensus, Conflict Gate & Active Learning
    ensemble_agreement_threshold: float = ENSEMBLE_AGREEMENT_THRESHOLD
    min_prediction_probability: float = MIN_PREDICTION_PROBABILITY
    min_top2_prob_margin: float = MIN_TOP2_PROB_MARGIN
    pan_negative_ratio_threshold: float = PAN_NEGATIVE_RATIO_THRESHOLD
    conflict_violation_threshold: float = CONFLICT_VIOLATION_THRESHOLD
    subthresh_term_prob_floor: float = SUBTHRESH_TERM_PROB_FLOOR
    subthresh_all_prob_floor: float = SUBTHRESH_ALL_PROB_FLOOR
    subthresh_conflict_max: float = SUBTHRESH_CONFLICT_MAX
    al_pair_decay_n0: float = AL_PAIR_DECAY_N0
    al_dim_class_decay_n0: float = AL_DIM_CLASS_DECAY_N0
    human_verified_sample_weight: float = HUMAN_VERIFIED_SAMPLE_WEIGHT
    min_unassigned_class_samples: int = MIN_UNASSIGNED_CLASS_SAMPLES
    unanimous_prior_tie_relief: bool = True
    auto_assign_pan_negative: bool = True
    micro_cluster_target_k: int = 60

    def to_dict(self) -> Dict[str, Any]:
        """Serialize configuration to a plain dictionary."""
        out = asdict(self)
        out["model_names"] = list(self.model_names)
        return out

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "HITLEnsembleConfig":
        """Construct a configuration instance from a mapping, ignoring unknown keys."""
        valid = {f.name: f for f in fields(cls)}
        kwargs: Dict[str, Any] = {}
        for k, v in d.items():
            if k not in valid:
                continue
            if k == "model_names" and v is not None:
                kwargs[k] = tuple(str(x) for x in v)
            elif k in (
                "include_prior_features",
                "unanimous_prior_tie_relief",
                "auto_assign_pan_negative",
            ):
                if v is not None:
                    kwargs[k] = bool(v)
            elif k == "micro_cluster_target_k":
                if v is not None:
                    kwargs[k] = int(v)
            else:
                kwargs[k] = v
        return cls(**kwargs)


__all__ = [
    "AL_DIM_CLASS_DECAY_N0",
    "AL_PAIR_DECAY_N0",
    "ARCSINH_COFACTOR",
    "BASE_DEFAULTS_MAP",
    "BOOSTING_MAX_ROUNDS",
    "CLASS_WEIGHT_POWER",
    "CONFLICT_VIOLATION_THRESHOLD",
    "COSINE_SIM_TOP_PERCENTILE",
    "DEFAULT_EXCLUDED_FUNCTIONAL",
    "DEFAULT_MODEL_NAMES",
    "DEFAULT_PROTEIN_MARKERS",
    "EARLY_STOPPING_ROUNDS",
    "EB_BG_DEADZONE_Z",
    "EB_BG_SHRINKAGE_KAPPA",
    "EB_GAIN_SHRINKAGE_KAPPA",
    "EB_MAX_BG_SHIFT_Z",
    "EB_MIN_CORE_GAIN_RATIO",
    "EB_NEIGHBOR_RADIUS_MULT",
    "ENSEMBLE_AGREEMENT_THRESHOLD",
    "GROUP_COL",
    "HUMAN_VERIFIED_SAMPLE_WEIGHT",
    "HITLEnsembleConfig",
    "IMBALANCE_STRATEGY",
    "INCLUDE_MORPHOLOGY",
    "MANUAL_GATING_COL",
    "MAX_CLASS_WEIGHT",
    "MIN_CELLS_PER_TYPE",
    "MIN_CELLS_RARE_BOOST",
    "MIN_PREDICTION_PROBABILITY",
    "MIN_SIMILARITY_MARGIN",
    "MIN_TOP2_PROB_MARGIN",
    "MIN_UNASSIGNED_CLASS_SAMPLES",
    "MODEL_NAMES",
    "MORPHOLOGICAL_FEATURES",
    "NON_CELLTYPE_LABELS",
    "N_CV_FOLDS",
    "N_JOBS",
    "OPTUNA_N_TRIALS",
    "ORDERED_CELL_TYPES",
    "ORDERED_MARKERS",
    "OVERFIT_GAP_THRESHOLD",
    "PAN_NEGATIVE_RATIO_THRESHOLD",
    "RANDOM_SEARCH_N_ITER",
    "RANDOM_STATE",
    "SOFT_EXCLUSION_WEIGHT",
    "SPILLOVER_QUANTILE",
    "SUBTHRESH_ALL_PROB_FLOOR",
    "SUBTHRESH_CONFLICT_MAX",
    "SUBTHRESH_TERM_PROB_FLOOR",
    "TECHNICAL_CHANNEL_ALIASES",
    "TEMP_CAL_SMOOTHING",
    "TEST_SIZE",
    "TRIAGE_CATEGORIES",
]
