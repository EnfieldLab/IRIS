"""
Stage 2: Core-Grouped Model Training, Search & Temperature Calibration
======================================================================
Multi-family model construction (XGBoost, CatBoost, LightGBM, Random Forest),
leak-free resampling, 3-paradigm hyperparameter search (Grid, Random, Optuna TPE),
5-fold core-grouped outer CV, 1-parameter temperature calibration, and checkpoint IO.
"""
from __future__ import annotations

import itertools
import sys
import time
import warnings
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.metrics import balanced_accuracy_score, f1_score, log_loss, make_scorer
from sklearn.model_selection import (
    ShuffleSplit,
    StratifiedGroupKFold,
    StratifiedKFold,
    StratifiedShuffleSplit,
    train_test_split,
)
from sklearn.preprocessing import LabelEncoder, StandardScaler

from .config import (
    BASE_DEFAULTS_MAP,
    CLASS_WEIGHT_POWER,
    DEFAULT_PROTEIN_MARKERS,
    EARLY_STOPPING_ROUNDS,
    GROUP_COL,
    IMBALANCE_STRATEGY,
    INCLUDE_MORPHOLOGY,
    MAX_CLASS_WEIGHT,
    MODEL_NAMES,
    MORPHOLOGICAL_FEATURES,
    N_CV_FOLDS,
    N_JOBS,
    OPTUNA_N_TRIALS,
    ORDERED_CELL_TYPES,
    RANDOM_SEARCH_N_ITER,
    RANDOM_STATE,
    TEMP_CAL_SMOOTHING,
    TEST_SIZE,
    HITLEnsembleConfig,
)
from .evaluation import compute_all_metrics, evaluate_against_manual_gating
from .schema_bridge import detect_available_markers
from .stage1_seeds import build_leakfree_outer_cv_splits

warnings.filterwarnings("ignore", category=UserWarning)

SCORING = {
    "balanced_accuracy": make_scorer(balanced_accuracy_score),
    "macro_f1": make_scorer(f1_score, average="macro", zero_division=0),
    "weighted_f1": make_scorer(f1_score, average="weighted", zero_division=0),
}


@dataclass
class Stage2Result:
    """Container for fitted Stage 2 calibrated models, encoders, and diagnostics."""

    models: Dict[str, Any]
    raw_models: Dict[str, Any]
    label_encoders: Dict[str, LabelEncoder]
    feature_names_map: Dict[str, List[str]]
    best_params_map: Dict[str, Dict[str, Any]]
    best_strategies: Dict[str, str]
    model_qualities: Dict[str, float]
    metrics_df: pd.DataFrame
    fold_df: pd.DataFrame
    search_df: pd.DataFrame
    per_class_reports: Dict[str, pd.DataFrame]
    feature_importances: Dict[str, np.ndarray]
    class_names: List[str]
    feature_names: List[str]
    phenotyping_markers: List[str]
    include_morphology: bool
    mode: str
    temperatures: Dict[str, float] = field(default_factory=dict)
    train_summary: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    val_predictions: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    oof_predictions: Dict[str, Dict[str, Any]] = field(default_factory=dict)


def _as_1d_int(preds: Any) -> np.ndarray:
    """Normalize model predictions (handling 2D probability or column outputs)."""
    arr = np.asarray(preds)
    if arr.ndim == 2 and arr.shape[1] > 1:
        return np.argmax(arr, axis=1).astype(int)
    return arr.ravel().astype(int)


def prepare_features(
    df: pd.DataFrame,
    include_morphology: bool = INCLUDE_MORPHOLOGY,
    markers: Optional[Sequence[str]] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """Build ordered model feature matrix (protein markers + optional morphology)."""
    if markers is None:
        canon = [m for m in DEFAULT_PROTEIN_MARKERS if m in df.columns]
        marker_list = canon if canon else detect_available_markers(df)
    else:
        marker_list = [str(m) for m in markers]

    morph_cols = (
        [m for m in MORPHOLOGICAL_FEATURES if m in df.columns]
        if include_morphology
        else []
    )
    feature_cols = list(marker_list) + morph_cols
    return df[feature_cols].copy(), feature_cols


def encode_labels(
    y_series: Union[pd.Series, Sequence[Any], np.ndarray],
    class_order: Optional[Sequence[str]] = None,
) -> Tuple[np.ndarray, LabelEncoder, List[str]]:
    """Encode string phenotypes to integers preserving biological lineage ordering."""
    order_ref = list(class_order) if class_order is not None else list(ORDERED_CELL_TYPES)
    vals = y_series.to_numpy() if hasattr(y_series, "to_numpy") else np.asarray(y_series)
    str_vals = [str(v) for v in vals]
    unique_y = set(str_vals)
    ordered_classes = [c for c in order_ref if c in unique_y] + sorted(unique_y - set(order_ref))

    le = LabelEncoder()
    le.classes_ = np.array(ordered_classes, dtype=object)
    class_to_idx = {cls: idx for idx, cls in enumerate(ordered_classes)}
    y_encoded = np.array([class_to_idx[y] for y in str_vals], dtype=int)
    return y_encoded, le, ordered_classes


def compute_class_weights(
    y_encoded: Union[Sequence[int], np.ndarray],
    class_names: Sequence[str],
    power: float = CLASS_WEIGHT_POWER,
    max_weight: float = MAX_CLASS_WEIGHT,
) -> Tuple[Dict[int, float], np.ndarray]:
    """Compute moderated, capped inverse-frequency class weights from ``y_encoded``."""
    y_arr = np.asarray(y_encoded, dtype=int)
    counts = Counter(y_arr)
    total = len(y_arr)
    n_present = max(len(counts), 1)
    weight_dict = {
        idx: (
            min((total / (n_present * counts[idx])) ** power, max_weight)
            if counts.get(idx, 0) > 0
            else 1.0
        )
        for idx in range(len(class_names))
    }
    sample_weights = np.array([weight_dict[int(y)] for y in y_arr], dtype=float)
    return weight_dict, sample_weights


def split_train_test(
    X: pd.DataFrame,
    y: np.ndarray,
    groups: Optional[Sequence[Any]] = None,
    test_size: Optional[float] = None,
    random_state: Optional[int] = None,
) -> Tuple[Any, ...]:
    """Core-grouped 80/20 split when ``groups`` has >= 2 unique groups, else stratified split."""
    rs = RANDOM_STATE if random_state is None else random_state
    if groups is not None:
        g_arr = np.asarray(groups)
        n_groups = len(np.unique(g_arr))
        if n_groups >= 2:
            n_classes = len(np.unique(y))
            n_splits = min(N_CV_FOLDS, n_groups)
            sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=rs)
            chosen = None
            for train_idx, test_idx in sgkf.split(X, y, groups=g_arr):
                if chosen is None:
                    chosen = (train_idx, test_idx)
                if (
                    len(np.unique(y[train_idx])) == n_classes
                    and len(np.unique(y[test_idx])) == n_classes
                ):
                    chosen = (train_idx, test_idx)
                    break
            if chosen is not None:
                tr, te = chosen
                return X.iloc[tr], X.iloc[te], y[tr], y[te], g_arr[tr], g_arr[te]

    ts = test_size or TEST_SIZE
    min_cnt = min(Counter(y).values()) if len(y) > 0 else 0
    strat = y if min_cnt >= 2 and int(round(len(y) * ts)) >= len(np.unique(y)) else None
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=ts, random_state=rs, stratify=strat)
    if groups is not None:
        g_arr = np.asarray(groups)
        tr_pos = X.index.get_indexer(X_tr.index)
        te_pos = X.index.get_indexer(X_te.index)
        return X_tr, X_te, y_tr, y_te, g_arr[tr_pos], g_arr[te_pos]
    return X_tr, X_te, y_tr, y_te


def _ensure_all_classes_in_sub(
    y_train: np.ndarray,
    sub_idx: np.ndarray,
    cal_idx: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Move one sample per missing class from ``cal_idx`` into ``sub_idx`` if needed."""
    all_cls = set(np.unique(y_train).tolist())
    sub_cls = set(np.unique(y_train[sub_idx]).tolist()) if len(sub_idx) > 0 else set()
    missing = sorted(all_cls - sub_cls)
    if not missing or len(cal_idx) == 0:
        return np.sort(sub_idx), np.sort(cal_idx)

    sub_list = sub_idx.tolist()
    cal_arr = np.asarray(cal_idx, dtype=int)
    keep_cal = np.ones(len(cal_arr), dtype=bool)
    for cls in missing:
        hits = np.flatnonzero(y_train[cal_arr] == cls)
        if len(hits) > 0:
            sub_list.append(int(cal_arr[hits[0]]))
            keep_cal[hits[0]] = False
    return np.sort(np.asarray(sub_list, dtype=int)), np.sort(cal_arr[keep_cal])


def split_subtrain_calibration(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    groups_train: Optional[Sequence[Any]] = None,
    n_classes: Optional[int] = None,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Carve a calibration fold out of ``X_train`` (group-disjoint when >= 2 groups exist)."""
    y_arr = np.asarray(y_train, dtype=int)
    eff_n_classes = int(n_classes) if n_classes is not None else len(np.unique(y_arr))
    g_arr = (
        np.asarray(groups_train)
        if groups_train is not None
        else np.zeros(len(y_arr), dtype=int)
    )

    if len(y_arr) < 4:
        empty_idx = np.array([], dtype=int)
        all_idx = np.arange(len(y_arr), dtype=int)
        return (
            X_train.iloc[all_idx],
            X_train.iloc[empty_idx],
            y_arr[all_idx],
            y_arr[empty_idx],
            g_arr[all_idx],
            g_arr[empty_idx],
        )

    unique_groups = len(np.unique(g_arr))
    if groups_train is not None and unique_groups >= 2:
        n_splits = min(N_CV_FOLDS, unique_groups)
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state + 1)
        best_pair: Optional[Tuple[np.ndarray, np.ndarray]] = None
        best_score = (-1, -1)
        for sub_idx, cal_idx in sgkf.split(X_train, y_arr, groups=g_arr):
            n_sub = len(np.unique(y_arr[sub_idx]))
            n_cal = len(np.unique(y_arr[cal_idx]))
            if n_sub == eff_n_classes and n_cal == eff_n_classes:
                return (
                    X_train.iloc[sub_idx],
                    X_train.iloc[cal_idx],
                    y_arr[sub_idx],
                    y_arr[cal_idx],
                    g_arr[sub_idx],
                    g_arr[cal_idx],
                )
            score = (1 if n_sub == eff_n_classes else 0, n_sub + n_cal)
            if score > best_score:
                best_score = score
                best_pair = (sub_idx, cal_idx)
        if best_pair is not None and best_score[0] == 1:
            sub_idx, cal_idx = best_pair
            return (
                X_train.iloc[sub_idx],
                X_train.iloc[cal_idx],
                y_arr[sub_idx],
                y_arr[cal_idx],
                g_arr[sub_idx],
                g_arr[cal_idx],
            )

    min_cnt = min(Counter(y_arr).values())
    n_cal_approx = max(1, int(round(0.2 * len(y_arr))))
    if min_cnt >= 2 and n_cal_approx >= len(np.unique(y_arr)):
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=random_state + 1)
        sub_idx, cal_idx = next(sss.split(X_train, y_arr))
    else:
        ss = ShuffleSplit(n_splits=1, test_size=0.2, random_state=random_state + 1)
        sub_idx, cal_idx = next(ss.split(X_train))

    sub_idx, cal_idx = _ensure_all_classes_in_sub(y_arr, sub_idx, cal_idx)
    return (
        X_train.iloc[sub_idx],
        X_train.iloc[cal_idx],
        y_arr[sub_idx],
        y_arr[cal_idx],
        g_arr[sub_idx],
        g_arr[cal_idx],
    )


def get_cv_splitter(
    groups: Optional[Sequence[Any]] = None,
    y: Optional[np.ndarray] = None,
    n_splits: int = N_CV_FOLDS,
    random_state: int = RANDOM_STATE,
) -> Any:
    """Return ``StratifiedGroupKFold`` when >= 2 groups exist, else ``StratifiedKFold``."""
    eff_splits = max(2, int(n_splits))
    if y is not None and len(y) > 0:
        min_cnt = min(Counter(y).values())
        eff_splits = max(2, min(eff_splits, len(y), max(2, min_cnt)))

    if groups is not None:
        unique_g = len(np.unique(groups))
        if unique_g >= 2:
            return StratifiedGroupKFold(
                n_splits=min(eff_splits, unique_g),
                shuffle=True,
                random_state=random_state,
            )
    return StratifiedKFold(n_splits=eff_splits, shuffle=True, random_state=random_state)


def apply_resampling(
    X_train: Any,
    y_train: np.ndarray,
    strategy: str = "smote",
    random_state: int = RANDOM_STATE,
) -> Tuple[Any, np.ndarray]:
    """Apply class-imbalance resampling to training fold ONLY."""
    if strategy in ("none", "class_weight", "balanced_subsample", "balanced_bagging"):
        return X_train, y_train

    counts = Counter(y_train)
    min_count = min(counts.values())
    k = min(5, min_count - 1) if min_count > 1 else 1
    is_df = isinstance(X_train, pd.DataFrame)
    cols = X_train.columns if is_df else None
    X_arr = X_train.to_numpy() if is_df else np.asarray(X_train)

    try:
        from imblearn.over_sampling import SMOTE
        from imblearn.pipeline import Pipeline as ImbPipeline
        from imblearn.under_sampling import RandomUnderSampler

        if strategy == "undersample":
            sampler = RandomUnderSampler(random_state=random_state)
            X_res, y_res = sampler.fit_resample(X_arr, y_train)
        elif strategy == "smote":
            target_n = int(np.percentile(list(counts.values()), 75))
            over_strategy = {cls: max(c, target_n) for cls, c in counts.items()}
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X_arr)
            X_res_s, y_res = SMOTE(
                sampling_strategy=over_strategy, random_state=random_state, k_neighbors=k
            ).fit_resample(X_scaled, y_train)
            X_res = scaler.inverse_transform(X_res_s)
        elif strategy == "combined":
            med_n = int(np.median(list(counts.values())))
            cap_n = max(med_n, int(1.5 * med_n))
            over_strategy = {cls: max(c, med_n) for cls, c in counts.items()}
            under_strategy = {cls: min(max(c, med_n), cap_n) for cls, c in counts.items()}
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X_arr)
            pipe = ImbPipeline(
                [
                    (
                        "smote",
                        SMOTE(
                            sampling_strategy=over_strategy,
                            random_state=random_state,
                            k_neighbors=k,
                        ),
                    ),
                    (
                        "undersample",
                        RandomUnderSampler(
                            sampling_strategy=under_strategy, random_state=random_state
                        ),
                    ),
                ]
            )
            X_res_s, y_res = pipe.fit_resample(X_scaled, y_train)
            X_res = scaler.inverse_transform(X_res_s)
        else:
            raise ValueError(f"Unknown resampling strategy: {strategy}")
    except (ImportError, ValueError):
        return X_train, y_train

    if is_df:
        X_res = pd.DataFrame(X_res, columns=cols)
    return X_res, y_res


def compute_sample_weights_for_fit(
    y_tr: Union[Sequence[int], np.ndarray],
    y_val: Optional[Union[Sequence[int], np.ndarray]] = None,
    base_sample_weight: Optional[Union[Sequence[float], np.ndarray]] = None,
    power: float = CLASS_WEIGHT_POWER,
    max_weight: float = MAX_CLASS_WEIGHT,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Compute moderated, capped inverse-frequency weights from ``y_tr`` only."""
    y_tr_arr = np.asarray(y_tr, dtype=int)
    counts = Counter(y_tr_arr)
    total = len(y_tr_arr)
    n_present = max(len(counts), 1)
    cw_map = {
        cls: min((total / (n_present * cnt)) ** power, max_weight)
        for cls, cnt in counts.items()
    }
    sw_tr = np.array([cw_map[int(y)] for y in y_tr_arr], dtype=float)
    if base_sample_weight is not None:
        sw_tr = np.minimum(sw_tr * np.asarray(base_sample_weight, dtype=float), max_weight * 2.5)

    sw_val = None
    if y_val is not None:
        y_val_arr = np.asarray(y_val, dtype=int)
        sw_val = np.array([cw_map.get(int(y), 1.0) for y in y_val_arr], dtype=float)
    return sw_tr, sw_val


def _detect_family(model: Any) -> str:
    """Detect model library family for early-stopping dispatch."""
    mod = type(model).__module__
    if "xgboost" in mod:
        return "xgboost"
    if "lightgbm" in mod:
        return "lightgbm"
    if "catboost" in mod:
        return "catboost"
    return "sklearn"


def fit_with_strategy(
    model: Any,
    X_tr: Any,
    y_tr: np.ndarray,
    strategy: str = IMBALANCE_STRATEGY,
    X_val: Any = None,
    y_val: Optional[np.ndarray] = None,
    sample_weight: Optional[np.ndarray] = None,
    early_stopping_rounds: Optional[int] = EARLY_STOPPING_ROUNDS,
) -> Tuple[Any, Optional[int]]:
    """Fit ``model`` on ``(X_tr, y_tr)`` with fold-local weights and optional early stopping."""
    if strategy == "class_weight":
        sw_fit, sw_val = compute_sample_weights_for_fit(
            y_tr, y_val=y_val, base_sample_weight=sample_weight
        )
        X_fit, y_fit = X_tr, y_tr
    elif strategy in ("none", "balanced_subsample"):
        X_fit, y_fit = X_tr, y_tr
        sw_fit, sw_val = sample_weight, None
    elif strategy == "balanced_bagging":
        X_fit, y_fit = X_tr, y_tr
        sw_fit, sw_val = None, None
    else:
        X_fit, y_fit = apply_resampling(X_tr, y_tr, strategy=strategy)
        sw_fit, sw_val = None, None

    family = _detect_family(model)
    best_iter: Optional[int] = None
    has_val = X_val is not None and y_val is not None and len(X_val) > 0
    use_es = bool(has_val and early_stopping_rounds and family != "sklearn")

    if use_es and family == "xgboost":
        model.set_params(early_stopping_rounds=early_stopping_rounds)
        model.fit(
            X_fit,
            y_fit,
            sample_weight=sw_fit,
            eval_set=[(X_val, y_val)],
            sample_weight_eval_set=([sw_val] if sw_val is not None else None),
            verbose=False,
        )
        if getattr(model, "best_iteration", None) is not None:
            best_iter = int(model.best_iteration) + 1
    elif family == "xgboost":
        model.set_params(early_stopping_rounds=None)
        model.fit(X_fit, y_fit, sample_weight=sw_fit, verbose=False)
    elif use_es and family == "lightgbm":
        import lightgbm as lgb

        model.fit(
            X_fit,
            y_fit,
            sample_weight=sw_fit,
            eval_X=X_val,
            eval_y=y_val,
            eval_sample_weight=([sw_val] if sw_val is not None else None),
            callbacks=[lgb.early_stopping(early_stopping_rounds, min_delta=1e-4, verbose=False)],
        )
        if getattr(model, "best_iteration_", None):
            best_iter = int(model.best_iteration_)
    elif family == "catboost":
        import catboost as cb

        train_pool = cb.Pool(X_fit, y_fit, weight=sw_fit)
        if use_es:
            val_pool = cb.Pool(X_val, y_val, weight=sw_val)
            model.fit(
                train_pool,
                eval_set=val_pool,
                early_stopping_rounds=early_stopping_rounds,
                verbose=False,
            )
            bi = model.get_best_iteration()
            if bi is not None and bi >= 0:
                best_iter = int(bi) + 1
        else:
            model.fit(train_pool, verbose=False)
    else:
        model.fit(X_fit, y_fit, **({"sample_weight": sw_fit} if sw_fit is not None else {}))

    return model, best_iter


def build_model(
    model_name: str,
    params: Mapping[str, Any],
    strategy: str = IMBALANCE_STRATEGY,
    n_classes: int = 13,
    *,
    random_state: int = RANDOM_STATE,
    n_jobs: int = N_JOBS,
) -> Any:
    """Construct an unfitted estimator for any of the 4 HITL ensemble model families."""
    p = dict(params)
    if model_name == "xgboost":
        import xgboost as xgb

        is_binary = int(n_classes) == 2
        p.update(
            {
                "objective": "binary:logistic" if is_binary else "multi:softprob",
                "eval_metric": "logloss" if is_binary else "mlogloss",
                "tree_method": "hist",
                "max_delta_step": 1,
                "random_state": random_state,
                "n_jobs": n_jobs,
                "verbosity": 0,
            }
        )
        if int(n_classes) >= 3:
            p["num_class"] = int(n_classes)
        return xgb.XGBClassifier(**p)

    if model_name == "catboost":
        import catboost as cb

        p.update(
            {
                "loss_function": "MultiClass",
                "eval_metric": "MultiClass",
                "od_type": "IncToDec",
                "od_pval": 1e-3,
                "random_seed": random_state,
                "thread_count": n_jobs,
                "verbose": 0,
                "allow_writing_files": False,
            }
        )
        return cb.CatBoostClassifier(**p)

    if model_name == "lightgbm":
        import lightgbm as lgb

        if p.get("subsample", 1.0) < 1.0:
            p.setdefault("subsample_freq", 1)
        p.update(
            {
                "objective": "multiclass",
                "num_class": max(int(n_classes), 2),
                "random_state": random_state,
                "n_jobs": n_jobs,
                "verbose": -1,
            }
        )
        return lgb.LGBMClassifier(**p)

    if model_name == "random_forest":
        from sklearn.ensemble import RandomForestClassifier

        if strategy == "balanced_bagging":
            from imblearn.ensemble import BalancedBaggingClassifier
            from sklearn.tree import DecisionTreeClassifier

            base_tree = DecisionTreeClassifier(
                max_depth=p.get("max_depth", 16),
                min_samples_split=p.get("min_samples_split", 4),
                min_samples_leaf=p.get("min_samples_leaf", 2),
                max_features=p.get("max_features", "sqrt"),
                random_state=random_state,
            )
            return BalancedBaggingClassifier(
                estimator=base_tree,
                n_estimators=p.get("n_estimators", 150),
                n_jobs=n_jobs,
                random_state=random_state,
            )
        if strategy == "balanced_subsample":
            p["class_weight"] = "balanced_subsample"
        p.update({"random_state": random_state, "n_jobs": n_jobs})
        return RandomForestClassifier(**p)

    raise ValueError(f"Unknown model_name: {model_name}")


def cross_validate_with_resampling(
    model_or_fn: Any,
    X: pd.DataFrame,
    y: np.ndarray,
    groups: Optional[Sequence[Any]] = None,
    resampling: str = IMBALANCE_STRATEGY,
    cv: Any = None,
    sample_weight: Optional[np.ndarray] = None,
    use_early_stopping: bool = True,
    early_stopping_rounds: int = EARLY_STOPPING_ROUNDS,
    trial: Any = None,
) -> Dict[str, Any]:
    """Core-grouped CV applying resampling/weights strictly inside each training fold."""
    y_arr = np.asarray(y, dtype=int)
    n_total_classes = len(np.unique(y_arr))

    use_groups = groups is not None and len(np.unique(groups)) >= 2
    eff_cv = cv or get_cv_splitter(groups=(groups if use_groups else None), y=y_arr)
    is_callable = callable(model_or_fn)

    if use_groups and isinstance(eff_cv, StratifiedGroupKFold):
        folds = list(eff_cv.split(X, y_arr, groups))
        # Fall back to StratifiedKFold if any grouped fold loses a training class
        if any(len(np.unique(y_arr[tr_idx])) < n_total_classes for tr_idx, _ in folds):
            fallback_cv = get_cv_splitter(groups=None, y=y_arr)
            folds = list(fallback_cv.split(X, y_arr))
    else:
        folds = list(eff_cv.split(X, y_arr))

    val_ba, val_f1, val_wf1, tr_ba, reg_scores, best_iters = [], [], [], [], [], []
    for fold_idx, (tr_idx, val_idx) in enumerate(folds):
        X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
        y_tr, y_val = y_arr[tr_idx], y_arr[val_idx]
        sw_base = sample_weight[tr_idx] if sample_weight is not None else None

        mdl = model_or_fn() if is_callable else clone(model_or_fn)
        es_rounds = early_stopping_rounds if use_early_stopping else None
        mdl, bi = fit_with_strategy(
            mdl,
            X_tr,
            y_tr,
            strategy=resampling,
            X_val=X_val,
            y_val=y_val,
            sample_weight=sw_base,
            early_stopping_rounds=es_rounds,
        )
        if bi is not None:
            best_iters.append(bi)

        y_val_pred = _as_1d_int(mdl.predict(X_val))
        y_tr_pred = _as_1d_int(mdl.predict(X_tr))

        v_ba = float(balanced_accuracy_score(y_val, y_val_pred))
        v_f1 = float(f1_score(y_val, y_val_pred, average="macro", zero_division=0))
        v_wf1 = float(f1_score(y_val, y_val_pred, average="weighted", zero_division=0))
        t_ba = float(balanced_accuracy_score(y_tr, y_tr_pred))
        gap_pen = 1.5 * max(0.0, (t_ba - v_ba) - 0.015)
        reg = 0.5 * v_ba + 0.5 * v_f1 - gap_pen

        val_ba.append(v_ba)
        val_f1.append(v_f1)
        val_wf1.append(v_wf1)
        tr_ba.append(t_ba)
        reg_scores.append(reg)

        if trial is not None:
            import optuna

            trial.report(float(np.mean(reg_scores)), step=fold_idx)
            if fold_idx >= 1 and trial.should_prune():
                raise optuna.TrialPruned()

    return {
        "test_balanced_accuracy": np.array(val_ba),
        "test_macro_f1": np.array(val_f1),
        "test_weighted_f1": np.array(val_wf1),
        "train_balanced_accuracy": np.array(tr_ba),
        "reg_score": np.array(reg_scores),
        "best_iterations": best_iters,
    }


def benchmark_feature_sets(
    build_model_fn: Callable[[], Any],
    X_markers: pd.DataFrame,
    X_with_morph: pd.DataFrame,
    y_train: np.ndarray,
    groups_train: Optional[Sequence[Any]],
    resampling: str = IMBALANCE_STRATEGY,
) -> pd.DataFrame:
    """Compare protein markers alone vs. protein markers + morphological features."""
    rows = []
    n_mk = X_markers.shape[1]
    n_all = X_with_morph.shape[1]
    for label, X_feat in [
        (f"{n_mk} Markers Only", X_markers),
        (f"{n_all} Markers + Morphology", X_with_morph),
    ]:
        t0 = time.time()
        res = cross_validate_with_resampling(
            build_model_fn,
            X_feat,
            y_train,
            groups=groups_train,
            resampling=resampling,
            use_early_stopping=True,
        )
        rows.append(
            {
                "feature_set": label,
                "n_features": int(X_feat.shape[1]),
                "cv_balanced_accuracy": float(res["test_balanced_accuracy"].mean()),
                "cv_ba_std": float(res["test_balanced_accuracy"].std()),
                "cv_macro_f1": float(res["test_macro_f1"].mean()),
                "cv_train_val_gap": float(
                    (res["train_balanced_accuracy"] - res["test_balanced_accuracy"]).mean()
                ),
                "elapsed_sec": round(time.time() - t0, 1),
            }
        )
    return pd.DataFrame(rows)


def find_best_resampling(
    build_model_for_strategy_fn: Callable[[str], Any],
    X: pd.DataFrame,
    y: np.ndarray,
    groups: Optional[Sequence[Any]] = None,
    strategies: Optional[Sequence[str]] = None,
    sample_weight: Optional[np.ndarray] = None,
    use_early_stopping: bool = True,
) -> Tuple[str, Dict[str, Dict[str, float]]]:
    """Compare imbalance strategies via leak-free cross-validation."""
    strat_list = list(strategies or ("none", "class_weight", "smote", "undersample", "combined"))
    scores: Dict[str, Dict[str, float]] = {}

    for strategy in strat_list:
        try:
            res = cross_validate_with_resampling(
                lambda s=strategy: build_model_for_strategy_fn(s),
                X,
                y,
                groups=groups,
                resampling=strategy,
                sample_weight=sample_weight,
                use_early_stopping=use_early_stopping,
            )
            mean_ba = float(res["test_balanced_accuracy"].mean())
            std_ba = float(res["test_balanced_accuracy"].std())
            mean_f1 = float(res["test_macro_f1"].mean())
            gap = float((res["train_balanced_accuracy"] - res["test_balanced_accuracy"]).mean())
            scores[strategy] = {
                "balanced_accuracy": mean_ba,
                "balanced_accuracy_std": std_ba,
                "macro_f1": mean_f1,
                "train_val_gap": gap,
                "composite_score": 0.5 * mean_ba + 0.5 * mean_f1 - 1.5 * max(0.0, gap - 0.015),
            }
        except Exception:
            scores[strategy] = {
                "balanced_accuracy": 0.0,
                "macro_f1": 0.0,
                "composite_score": -1.0,
            }

    best_strategy = max(scores, key=lambda s: scores[s]["composite_score"])
    return best_strategy, scores


def _eval_candidate(
    build_model_fn: Callable[[Mapping[str, Any]], Any],
    params: Mapping[str, Any],
    X: pd.DataFrame,
    y: np.ndarray,
    groups: Optional[Sequence[Any]],
    resampling: str,
    use_early_stopping: bool,
    trial: Any = None,
) -> Dict[str, Any]:
    res = cross_validate_with_resampling(
        lambda: build_model_fn(params),
        X,
        y,
        groups=groups,
        resampling=resampling,
        use_early_stopping=use_early_stopping,
        trial=trial,
    )
    return {
        "reg_score": float(res["reg_score"].mean()),
        "cv_ba": float(res["test_balanced_accuracy"].mean()),
        "cv_f1": float(res["test_macro_f1"].mean()),
        "cv_gap": float((res["train_balanced_accuracy"] - res["test_balanced_accuracy"]).mean()),
        "median_best_iter": int(np.median(res["best_iterations"]))
        if res["best_iterations"]
        else None,
    }


def run_grid_search(
    build_model_fn: Callable[[Mapping[str, Any]], Any],
    param_grid: Mapping[str, Sequence[Any]],
    X: pd.DataFrame,
    y: np.ndarray,
    groups: Optional[Sequence[Any]],
    resampling: str,
    use_early_stopping: bool = True,
) -> Dict[str, Any]:
    """Deterministic Grid Search over key structural hyperparameters."""
    t0 = time.time()
    keys = list(param_grid.keys())
    combos = [dict(zip(keys, vals)) for vals in itertools.product(*[param_grid[k] for k in keys])]
    best_record: Optional[Dict[str, Any]] = None
    best_params: Optional[Dict[str, Any]] = None
    for params in combos:
        rec = _eval_candidate(build_model_fn, params, X, y, groups, resampling, use_early_stopping)
        if best_record is None or rec["reg_score"] > best_record["reg_score"]:
            best_record, best_params = rec, dict(params)
    elapsed = round(time.time() - t0, 1)
    assert best_record is not None and best_params is not None
    return {
        "method": "Grid Search",
        "n_evals": len(combos),
        "elapsed_sec": elapsed,
        "best_params": best_params,
        **best_record,
    }


def run_random_search(
    build_model_fn: Callable[[Mapping[str, Any]], Any],
    sample_params_fn: Callable[[np.random.RandomState], Dict[str, Any]],
    X: pd.DataFrame,
    y: np.ndarray,
    groups: Optional[Sequence[Any]],
    resampling: str,
    n_iter: int = RANDOM_SEARCH_N_ITER,
    use_early_stopping: bool = True,
    random_state: int = RANDOM_STATE,
) -> Dict[str, Any]:
    """Randomized Search over continuous/discrete parameter distributions."""
    t0 = time.time()
    rng = np.random.RandomState(random_state)
    best_record: Optional[Dict[str, Any]] = None
    best_params: Optional[Dict[str, Any]] = None
    for _ in range(max(1, int(n_iter))):
        params = sample_params_fn(rng)
        rec = _eval_candidate(build_model_fn, params, X, y, groups, resampling, use_early_stopping)
        if best_record is None or rec["reg_score"] > best_record["reg_score"]:
            best_record, best_params = rec, dict(params)
    elapsed = round(time.time() - t0, 1)
    assert best_record is not None and best_params is not None
    return {
        "method": "Random Search",
        "n_evals": int(n_iter),
        "elapsed_sec": elapsed,
        "best_params": best_params,
        **best_record,
    }


def run_bayesian_search(
    build_model_fn: Callable[[Mapping[str, Any]], Any],
    suggest_params_fn: Callable[[Any], Dict[str, Any]],
    X: pd.DataFrame,
    y: np.ndarray,
    groups: Optional[Sequence[Any]],
    resampling: str,
    n_trials: int = OPTUNA_N_TRIALS,
    seed_params: Optional[Mapping[str, Any]] = None,
    use_early_stopping: bool = True,
    study_name: str = "optuna_bo",
    random_state: int = RANDOM_STATE,
    callbacks: Optional[Sequence[Callable[[Any, Any], None]]] = None,
) -> Dict[str, Any]:
    """Bayesian Optimization (Optuna TPE + MedianPruner) with warm-start seed trial."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    t0 = time.time()
    study = optuna.create_study(
        study_name=study_name,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=random_state),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1),
    )
    if seed_params:
        study.enqueue_trial(dict(seed_params))

    def objective(trial: Any) -> float:
        params = suggest_params_fn(trial)
        rec = _eval_candidate(
            build_model_fn,
            params,
            X,
            y,
            groups,
            resampling,
            use_early_stopping,
            trial=trial,
        )
        trial.set_user_attr("metrics", rec)
        return float(rec["reg_score"])

    study.optimize(
        objective,
        n_trials=max(1, int(n_trials)),
        callbacks=list(callbacks) if callbacks else None,
        show_progress_bar=False,
    )
    best_trial = study.best_trial
    best_rec = best_trial.user_attrs["metrics"]
    elapsed = round(time.time() - t0, 1)
    return {
        "method": "Bayesian (Optuna TPE)",
        "n_evals": int(n_trials),
        "elapsed_sec": elapsed,
        "best_params": dict(best_trial.params),
        **best_rec,
    }


def summarize_search_results(
    results_list: Sequence[Mapping[str, Any]],
) -> Tuple[pd.DataFrame, Mapping[str, Any]]:
    """Format search summaries and pick the overall winner by ``reg_score``."""
    rows = [
        {
            "Search Method": r["method"],
            "Evaluations": r["n_evals"],
            "Reg Score": round(float(r["reg_score"]), 4),
            "CV Balanced Acc": round(float(r["cv_ba"]), 4),
            "CV Macro F1": round(float(r["cv_f1"]), 4),
            "CV Train-Val Gap": round(float(r["cv_gap"]), 4),
            "Median Best Iter": r.get("median_best_iter"),
            "Runtime (s)": r["elapsed_sec"],
        }
        for r in results_list
    ]
    summary_df = pd.DataFrame(rows)
    winner = max(results_list, key=lambda r: float(r["reg_score"]))
    return summary_df, winner


def get_optuna_suggest_fn(model_name: str) -> Callable[[Any], Dict[str, Any]]:
    """Return the canonical Optuna parameter suggestion function for ``model_name``."""
    if model_name == "xgboost":
        return lambda trial: {
            "max_depth": trial.suggest_int("max_depth", 3, 6),
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.15, log=True),
            "min_child_weight": trial.suggest_int("min_child_weight", 6, 25),
            "subsample": trial.suggest_float("subsample", 0.65, 0.90),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 0.90),
            "gamma": trial.suggest_float("gamma", 0.1, 2.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.01, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1.0, 10.0, log=True),
        }
    if model_name == "catboost":
        return lambda trial: {
            "depth": trial.suggest_int("depth", 4, 6),
            "learning_rate": trial.suggest_float("learning_rate", 0.04, 0.16, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 2.0, 15.0, log=True),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0.2, 2.5),
            "random_strength": trial.suggest_float("random_strength", 0.5, 3.0),
        }
    if model_name == "lightgbm":
        return lambda trial: {
            "max_depth": trial.suggest_int("max_depth", 4, 7),
            "num_leaves": trial.suggest_int("num_leaves", 15, 42),
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.15, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 60),
            "subsample": trial.suggest_float("subsample", 0.65, 0.90),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 0.90),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.01, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1.0, 10.0, log=True),
        }
    if model_name == "random_forest":
        return lambda trial: {
            "n_estimators": trial.suggest_int("n_estimators", 200, 400),
            "max_depth": trial.suggest_int("max_depth", 8, 14),
            "min_samples_split": trial.suggest_int("min_samples_split", 8, 25),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 4, 15),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.5]),
        }
    raise ValueError(f"Unknown model_name: {model_name}")


def get_random_sample_fn(model_name: str) -> Callable[[np.random.RandomState], Dict[str, Any]]:
    """Return a random hyperparameter sampler matching ``model_name``."""
    if model_name == "xgboost":
        return lambda rng: {
            "max_depth": int(rng.randint(3, 7)),
            "learning_rate": float(np.exp(rng.uniform(np.log(0.03), np.log(0.15)))),
            "min_child_weight": int(rng.randint(6, 26)),
            "subsample": float(rng.uniform(0.65, 0.90)),
            "colsample_bytree": float(rng.uniform(0.65, 0.90)),
            "gamma": float(rng.uniform(0.1, 2.0)),
            "reg_alpha": float(np.exp(rng.uniform(np.log(0.01), np.log(5.0)))),
            "reg_lambda": float(np.exp(rng.uniform(np.log(1.0), np.log(10.0)))),
        }
    if model_name == "catboost":
        return lambda rng: {
            "depth": int(rng.randint(4, 7)),
            "learning_rate": float(np.exp(rng.uniform(np.log(0.04), np.log(0.16)))),
            "l2_leaf_reg": float(np.exp(rng.uniform(np.log(2.0), np.log(15.0)))),
            "bagging_temperature": float(rng.uniform(0.2, 2.5)),
            "random_strength": float(rng.uniform(0.5, 3.0)),
        }
    if model_name == "lightgbm":
        return lambda rng: {
            "max_depth": int(rng.randint(4, 8)),
            "num_leaves": int(rng.randint(15, 43)),
            "learning_rate": float(np.exp(rng.uniform(np.log(0.03), np.log(0.15)))),
            "min_child_samples": int(rng.randint(20, 61)),
            "subsample": float(rng.uniform(0.65, 0.90)),
            "colsample_bytree": float(rng.uniform(0.65, 0.90)),
            "reg_alpha": float(np.exp(rng.uniform(np.log(0.01), np.log(5.0)))),
            "reg_lambda": float(np.exp(rng.uniform(np.log(1.0), np.log(10.0)))),
        }
    if model_name == "random_forest":
        return lambda rng: {
            "n_estimators": int(rng.randint(200, 401)),
            "max_depth": int(rng.randint(8, 15)),
            "min_samples_split": int(rng.randint(8, 26)),
            "min_samples_leaf": int(rng.randint(4, 16)),
            "max_features": ["sqrt", "log2", 0.5][int(rng.randint(0, 3))],
        }
    raise ValueError(f"Unknown model_name: {model_name}")


def get_default_param_grid(model_name: str) -> Dict[str, List[Any]]:
    """Return a compact grid-search dictionary for ``model_name``."""
    if model_name == "xgboost":
        return {
            "max_depth": [3, 4, 5],
            "learning_rate": [0.05, 0.08],
            "min_child_weight": [8, 15],
        }
    if model_name == "catboost":
        return {
            "depth": [4, 5, 6],
            "learning_rate": [0.06, 0.10],
            "l2_leaf_reg": [3.0, 8.0],
        }
    if model_name == "lightgbm":
        return {
            "max_depth": [4, 5, 6],
            "num_leaves": [16, 24, 32],
            "learning_rate": [0.05, 0.08],
        }
    if model_name == "random_forest":
        return {
            "n_estimators": [200, 300],
            "max_depth": [10, 12],
            "min_samples_leaf": [4, 8],
        }
    raise ValueError(f"Unknown model_name: {model_name}")


class TemperatureCalibrator(BaseEstimator, ClassifierMixin):
    """Regularized 1-parameter temperature scaling on smoothed log-probabilities."""

    def __init__(self, base_model: Any, smoothing: float = TEMP_CAL_SMOOTHING) -> None:
        self.base_model = base_model
        self.smoothing = smoothing

    def _smoothed_log_probs(self, X: Any) -> np.ndarray:
        raw = np.asarray(self.base_model.predict_proba(X), dtype=float)
        n_classes = raw.shape[1]
        p_smooth = (1.0 - self.smoothing) * raw + (self.smoothing / max(n_classes, 1))
        return np.log(np.clip(p_smooth, 1e-12, 1.0))

    def fit(self, X_cal: Any, y_cal: np.ndarray) -> "TemperatureCalibrator":
        y_arr = np.asarray(y_cal, dtype=int)
        if X_cal is None or len(X_cal) == 0:
            base_classes = getattr(self.base_model, "classes_", None)
            n_cls = len(base_classes) if base_classes is not None else 1
            self.classes_ = np.arange(n_cls, dtype=int)
            self.temperature_ = 1.0
            self.cal_log_loss_ = float("nan")
            return self

        log_p = self._smoothed_log_probs(X_cal)
        n_classes = log_p.shape[1]
        self.classes_ = np.arange(n_classes, dtype=int)
        if n_classes < 2:
            self.temperature_ = 1.0
            self.cal_log_loss_ = 0.0
            return self

        res = minimize_scalar(
            lambda T: log_loss(y_arr, softmax(log_p / T, axis=1), labels=list(self.classes_)),
            bounds=(1.0, 5.0),
            method="bounded",
        )
        self.temperature_ = float(res.x)
        self.cal_log_loss_ = float(res.fun)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        return softmax(self._smoothed_log_probs(X) / self.temperature_, axis=1)

    def predict(self, X: Any) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


VectorPlattCalibrator = TemperatureCalibrator


def calibrate_model(
    fitted_model: Any,
    X_cal: Any,
    y_cal: np.ndarray,
    method: str = "temperature",
) -> TemperatureCalibrator:
    """Fit 1-parameter ``TemperatureCalibrator`` strictly on ``(X_cal, y_cal)``."""
    _ = method
    cal_model = TemperatureCalibrator(fitted_model)
    cal_model.fit(X_cal, y_cal)
    return cal_model


def extract_feature_importances(model: Any) -> Optional[np.ndarray]:
    """Extract normalized feature importances from raw or calibrated estimators."""
    base = getattr(model, "base_model", model)
    if hasattr(base, "feature_importances_"):
        return np.asarray(base.feature_importances_, dtype=float)
    if hasattr(base, "get_feature_importance"):
        return np.asarray(base.get_feature_importance(), dtype=float)
    if hasattr(base, "estimators_"):
        imps = []
        for est in base.estimators_:
            inner = est.steps[-1][1] if hasattr(est, "steps") else est
            if hasattr(inner, "feature_importances_"):
                imps.append(inner.feature_importances_)
        if imps:
            return np.mean(imps, axis=0)
    return None


def run_leakfree_outer_cv(
    model_name: str,
    best_params: Mapping[str, Any],
    best_strategy: str,
    outer_splits: Sequence[Mapping[str, Any]],
    class_names: Sequence[str],
    prior_classes: Sequence[str],
    include_morphology: bool = INCLUDE_MORPHOLOGY,
    markers: Optional[Sequence[str]] = None,
    *,
    config: Optional[HITLEnsembleConfig] = None,
    fold_callback: Optional[Callable[[int, int], None]] = None,
) -> Dict[str, Any]:
    """Evaluate ``model_name`` across leak-free outer core-grouped splits."""
    cfg = config or HITLEnsembleConfig()
    use_es = model_name != "random_forest"
    fold_rows: List[Dict[str, Any]] = []
    oof_y_true, oof_y_pred, oof_y_prob = [], [], []
    oof_gated_dfs, oof_gated_preds = [], []
    oof_unk_dfs, oof_unk_preds = [], []
    n_splits = max(len(outer_splits), 1)

    for fold_idx, sp in enumerate(outer_splits):
        if fold_callback is not None:
            fold_callback(fold_idx, n_splits)
        hc_tr = sp["hc_train_df"].reset_index(drop=True)
        hc_te = sp["hc_test_df"].reset_index(drop=True)
        df_te_cores = sp["df_test_cores"]
        if len(hc_tr) == 0 or len(hc_te) == 0:
            continue

        tr_classes = set(hc_tr["hc_label"].astype(str).unique())
        te_classes = set(hc_te["hc_label"].astype(str).unique())
        if len(tr_classes) < len(class_names) or not te_classes.issubset(tr_classes):
            continue

        X_tr, _ = prepare_features(hc_tr, include_morphology=include_morphology, markers=markers)
        y_tr, le, _ = encode_labels(hc_tr["hc_label"], class_order=class_names)
        g_tr = hc_tr[GROUP_COL].to_numpy() if GROUP_COL in hc_tr.columns else None

        X_te, _ = prepare_features(hc_te, include_morphology=include_morphology, markers=markers)
        y_te, _, _ = encode_labels(hc_te["hc_label"], class_order=class_names)

        X_sub, X_cal, y_sub, y_cal, _, _ = split_subtrain_calibration(
            X_tr, y_tr, g_tr, n_classes=len(class_names), random_state=cfg.random_state
        )
        mdl = build_model(
            model_name,
            best_params,
            strategy=best_strategy,
            n_classes=len(class_names),
            random_state=cfg.random_state,
            n_jobs=cfg.n_jobs,
        )
        mdl, _ = fit_with_strategy(
            mdl,
            X_sub,
            y_sub,
            strategy=best_strategy,
            X_val=X_cal,
            y_val=y_cal,
            early_stopping_rounds=(cfg.early_stopping_rounds if use_es else None),
        )
        cal_mdl = calibrate_model(mdl, X_cal, y_cal)

        train_ba = float(balanced_accuracy_score(y_sub, _as_1d_int(mdl.predict(X_sub))))
        cal_ba = (
            float(balanced_accuracy_score(y_cal, _as_1d_int(mdl.predict(X_cal))))
            if len(y_cal) > 0
            else train_ba
        )
        train_cal_gap = train_ba - cal_ba

        y_pred = cal_mdl.predict(X_te)
        y_prob = cal_mdl.predict_proba(X_te)
        f_met, _ = compute_all_metrics(y_te, y_pred, y_prob, class_names, model_name=model_name)

        X_core, _ = prepare_features(
            df_te_cores, include_morphology=include_morphology, markers=markers
        )
        core_preds = le.inverse_transform(cal_mdl.predict(X_core))
        core_pred_s = pd.Series(core_preds, index=df_te_cores.index)
        mg_sum, _ = evaluate_against_manual_gating(
            df_te_cores, core_pred_s, prior_classes, model_name=model_name
        )

        seed_ids_te = set(hc_te["cell_id"])
        df_te_unknown = df_te_cores[~df_te_cores["cell_id"].isin(seed_ids_te)]
        unk_preds = core_pred_s.loc[df_te_unknown.index]
        unk_sum, _ = evaluate_against_manual_gating(
            df_te_unknown, unk_preds, prior_classes, model_name=model_name
        )

        oof_y_true.append(y_te)
        oof_y_pred.append(y_pred)
        oof_y_prob.append(y_prob)
        oof_gated_dfs.append(df_te_cores)
        oof_gated_preds.append(core_pred_s)
        oof_unk_dfs.append(df_te_unknown)
        oof_unk_preds.append(unk_preds)

        fold_rows.append(
            {
                "fold": sp["fold"],
                "n_test_cores": len(sp["test_cores"]),
                "n_test_seeds": len(y_te),
                "temperature": round(cal_mdl.temperature_, 3),
                "train_ba": train_ba,
                "cal_ba": cal_ba,
                "train_cal_gap": train_cal_gap,
                "seed_ba": f_met["balanced_accuracy"],
                "seed_macro_f1": f_met["macro_f1"],
                "seed_log_loss": f_met["log_loss"],
                "seed_brier": f_met["brier_score"],
                "seed_ece": f_met["ece"],
                "n_gated_eval": mg_sum["n_gated_eval"],
                "gated_exact": mg_sum["exact_concordance"],
                "gated_lineage": mg_sum["lineage_concordance"],
                "gated_broad_lineage": mg_sum["broad_lineage_concordance"],
                "gated_lineage_ba": mg_sum["lineage_balanced_accuracy"],
                "n_unknown_gated_eval": unk_sum["n_gated_eval"],
                "unknown_gated_exact": unk_sum["exact_concordance"],
                "unknown_gated_lineage": unk_sum["lineage_concordance"],
                "unknown_gated_lineage_ba": unk_sum["lineage_balanced_accuracy"],
            }
        )

    if not fold_rows:
        return {
            "fold_df": pd.DataFrame(),
            "oof_metrics": {"model": model_name},
            "oof_report_df": pd.DataFrame(),
            "oof_gated_per_class": pd.DataFrame(),
            "oof_y_true": np.array([], dtype=int),
            "oof_y_pred": np.array([], dtype=int),
        }

    oof_y_true_arr = np.concatenate(oof_y_true)
    oof_y_pred_arr = np.concatenate(oof_y_pred)
    oof_y_prob_arr = np.vstack(oof_y_prob)
    oof_metrics, oof_report_df = compute_all_metrics(
        oof_y_true_arr, oof_y_pred_arr, oof_y_prob_arr, class_names, model_name=model_name
    )

    df_all_oof_cores = pd.concat(oof_gated_dfs, ignore_index=True)
    s_all_oof_preds = pd.Series(
        np.concatenate([p.to_numpy() for p in oof_gated_preds]), index=df_all_oof_cores.index
    )
    pooled_mg, pooled_mg_per_cls = evaluate_against_manual_gating(
        df_all_oof_cores, s_all_oof_preds, prior_classes, model_name=model_name
    )
    oof_metrics["oof_gated_exact_concordance"] = pooled_mg["exact_concordance"]
    oof_metrics["oof_gated_lineage_concordance"] = pooled_mg["lineage_concordance"]
    oof_metrics["oof_gated_broad_concordance"] = pooled_mg["broad_lineage_concordance"]
    oof_metrics["oof_gated_lineage_ba"] = pooled_mg["lineage_balanced_accuracy"]

    df_all_unk = pd.concat(oof_unk_dfs, ignore_index=True)
    s_all_unk_preds = pd.Series(
        np.concatenate([p.to_numpy() for p in oof_unk_preds]), index=df_all_unk.index
    )
    pooled_unk, _ = evaluate_against_manual_gating(
        df_all_unk, s_all_unk_preds, prior_classes, model_name=model_name
    )
    oof_metrics["oof_unknown_exact_concordance"] = pooled_unk["exact_concordance"]
    oof_metrics["oof_unknown_lineage_concordance"] = pooled_unk["lineage_concordance"]
    oof_metrics["oof_unknown_broad_concordance"] = pooled_unk["broad_lineage_concordance"]
    oof_metrics["oof_unknown_lineage_ba"] = pooled_unk["lineage_balanced_accuracy"]

    return {
        "fold_df": pd.DataFrame(fold_rows),
        "oof_metrics": oof_metrics,
        "oof_report_df": oof_report_df,
        "oof_gated_per_class": pooled_mg_per_cls,
        "oof_y_true": oof_y_true_arr,
        "oof_y_pred": oof_y_pred_arr,
    }


def _select_hyperparams_for_model(
    model_name: str,
    mode: str,
    X_sel: pd.DataFrame,
    y_sel: np.ndarray,
    g_sel: Optional[np.ndarray],
    n_classes: int,
    strategy: str,
    cfg: HITLEnsembleConfig,
    *,
    optuna_callbacks: Optional[Sequence[Callable[[Any, Any], None]]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run preset or search mode to obtain best hyperparameters and a search record."""
    base_defaults = dict(BASE_DEFAULTS_MAP[model_name])
    use_es = model_name != "random_forest"

    if mode == "fast_preset":
        return base_defaults, {
            "model": model_name,
            "Search Method": "Fast Preset",
            "Evaluations": 1,
            "Reg Score": float("nan"),
            "CV Balanced Acc": float("nan"),
            "CV Macro F1": float("nan"),
            "CV Train-Val Gap": float("nan"),
            "Median Best Iter": None,
            "Runtime (s)": 0.0,
        }

    def build_for_search(params: Mapping[str, Any]) -> Any:
        merged = {**base_defaults, **params}
        return build_model(
            model_name,
            merged,
            strategy=strategy,
            n_classes=n_classes,
            random_state=cfg.random_state,
            n_jobs=cfg.n_jobs,
        )

    if mode == "optuna":
        rec = run_bayesian_search(
            build_for_search,
            get_optuna_suggest_fn(model_name),
            X_sel,
            y_sel,
            g_sel,
            resampling=strategy,
            n_trials=cfg.optuna_n_trials,
            seed_params=base_defaults,
            use_early_stopping=use_es,
            study_name=f"{model_name}_opt",
            random_state=cfg.random_state,
            callbacks=optuna_callbacks,
        )
    elif mode == "random_search":
        rec = run_random_search(
            build_for_search,
            get_random_sample_fn(model_name),
            X_sel,
            y_sel,
            g_sel,
            resampling=strategy,
            n_iter=cfg.random_search_n_iter,
            use_early_stopping=use_es,
            random_state=cfg.random_state,
        )
    elif mode == "grid_search":
        rec = run_grid_search(
            build_for_search,
            get_default_param_grid(model_name),
            X_sel,
            y_sel,
            g_sel,
            resampling=strategy,
            use_early_stopping=use_es,
        )
    else:
        raise ValueError(
            f"Unsupported Stage 2 mode {mode!r}; expected one of "
            "('fast_preset', 'optuna', 'random_search', 'grid_search')."
        )

    summary_df, winner = summarize_search_results([rec])
    best_params = {**base_defaults, **winner["best_params"]}
    search_row = summary_df.iloc[0].to_dict()
    search_row["model"] = model_name
    return best_params, search_row


def train_stage2_models(
    hc_df: pd.DataFrame,
    *,
    prior: Optional[pd.DataFrame] = None,
    df_full: Optional[pd.DataFrame] = None,
    outer_splits: Optional[List[Dict[str, Any]]] = None,
    markers: Optional[Sequence[str]] = None,
    model_names: Optional[Sequence[str]] = None,
    mode: str = "fast_preset",
    run_outer_cv: bool = True,
    config: Optional[HITLEnsembleConfig] = None,
    progress_callback: Optional[Callable[[str, str, float], None]] = None,
) -> Stage2Result:
    """Train, optionally optimize/outer-CV, and temperature-calibrate all selected base models."""
    cfg = config or HITLEnsembleConfig()
    if mode not in ("fast_preset", "optuna", "random_search", "grid_search"):
        raise ValueError(
            f"Invalid mode {mode!r}; expected 'fast_preset', 'optuna', "
            "'random_search', or 'grid_search'."
        )

    hc_valid = hc_df[hc_df["hc_label"].notna()].reset_index(drop=True)
    if len(hc_valid) == 0:
        raise ValueError("No high-confidence seed cells available for Stage 2 training.")

    if markers is not None:
        pheno_markers = [str(m) for m in markers]
    elif prior is not None:
        pheno_markers = [str(m) for m in prior.columns if str(m) in hc_valid.columns]
    else:
        canon = [m for m in DEFAULT_PROTEIN_MARKERS if m in hc_valid.columns]
        pheno_markers = canon if canon else detect_available_markers(hc_valid)

    selected_models = list(model_names or cfg.model_names or MODEL_NAMES)
    for m in selected_models:
        if m not in BASE_DEFAULTS_MAP:
            raise ValueError(f"Unsupported model name {m!r}; expected subset of {MODEL_NAMES}.")

    if prior is not None:
        class_order = [c for c in ORDERED_CELL_TYPES if c in prior.index] + [
            str(c) for c in prior.index if c not in ORDERED_CELL_TYPES
        ]
    else:
        class_order = list(ORDERED_CELL_TYPES)

    X_all, feature_names = prepare_features(
        hc_valid, include_morphology=cfg.include_morphology, markers=pheno_markers
    )
    y_all, label_encoder, class_names = encode_labels(
        hc_valid["hc_label"], class_order=class_order
    )
    g_all = hc_valid[GROUP_COL].to_numpy() if GROUP_COL in hc_valid.columns else None

    if run_outer_cv and outer_splits is None and df_full is not None and prior is not None:
        n_cores = int(df_full[GROUP_COL].nunique()) if GROUP_COL in df_full.columns else 1
        if n_cores >= 2 and len(hc_valid) >= 40:
            outer_splits, _ = build_leakfree_outer_cv_splits(
                df_full,
                prior,
                group_col=GROUP_COL,
                n_splits=cfg.n_cv_folds,
                random_state=cfg.random_state,
                enable_eb_alignment=cfg.enable_eb_alignment,
                config=cfg,
            )

    if outer_splits and len(outer_splits) > 0 and len(outer_splits[0]["hc_train_df"]) > 0:
        sel_df = outer_splits[0]["hc_train_df"].reset_index(drop=True)
        if set(sel_df["hc_label"].astype(str).unique()) == set(class_names):
            X_sel, _ = prepare_features(
                sel_df, include_morphology=cfg.include_morphology, markers=pheno_markers
            )
            y_sel, _, _ = encode_labels(sel_df["hc_label"], class_order=class_names)
            g_sel = sel_df[GROUP_COL].to_numpy() if GROUP_COL in sel_df.columns else None
        else:
            X_sel, y_sel, g_sel = X_all, y_all, g_all
    else:
        X_sel, y_sel, g_sel = X_all, y_all, g_all

    X_sub, X_cal, y_sub, y_cal, _, _ = split_subtrain_calibration(
        X_all,
        y_all,
        g_all,
        n_classes=len(class_names),
        random_state=cfg.random_state,
    )

    models_out: Dict[str, Any] = {}
    raw_models_out: Dict[str, Any] = {}
    encoders_out: Dict[str, LabelEncoder] = {}
    feats_out: Dict[str, List[str]] = {}
    best_params_map: Dict[str, Dict[str, Any]] = {}
    best_strategies: Dict[str, str] = {}
    model_qualities: Dict[str, float] = {}
    per_class_reports: Dict[str, pd.DataFrame] = {}
    importances_map: Dict[str, np.ndarray] = {}
    temperatures: Dict[str, float] = {}
    train_summary: Dict[str, Dict[str, Any]] = {}
    val_predictions: Dict[str, Dict[str, Any]] = {}
    oof_predictions: Dict[str, Dict[str, Any]] = {}
    metric_rows: List[Dict[str, Any]] = []
    fold_dfs: List[pd.DataFrame] = []
    search_rows: List[Dict[str, Any]] = []

    prior_classes = list(prior.index) if prior is not None else list(class_names)
    total_models = max(len(selected_models), 1)
    class_str_list = [str(c) for c in class_names]

    for m_idx, mname in enumerate(selected_models):
        base = m_idx / total_models
        span = 1.0 / total_models
        if progress_callback is not None:
            progress_callback(mname, "Training / HPO", base + 0.05 * span)

        optuna_cbs: Optional[List[Callable[[Any, Any], None]]] = None
        if mode == "optuna" and int(cfg.optuna_n_trials) > 0 and progress_callback is not None:
            n_trials = int(cfg.optuna_n_trials)

            def _optuna_cb(
                _study: Any,
                trial: Any,
                _mn: str = mname,
                _b: float = base,
                _s: float = span,
                _nt: int = n_trials,
            ) -> None:
                frac = _b + (0.05 + 0.45 * ((trial.number + 1) / _nt)) * _s
                progress_callback(_mn, f"HPO trial {trial.number + 1}/{_nt}", frac)

            optuna_cbs = [_optuna_cb]

        best_params, search_row = _select_hyperparams_for_model(
            mname,
            mode,
            X_sel,
            y_sel,
            g_sel,
            len(class_names),
            cfg.imbalance_strategy,
            cfg,
            optuna_callbacks=optuna_cbs,
        )
        search_rows.append(search_row)

        use_es = mname != "random_forest"
        final_raw = build_model(
            mname,
            best_params,
            strategy=cfg.imbalance_strategy,
            n_classes=len(class_names),
            random_state=cfg.random_state,
            n_jobs=cfg.n_jobs,
        )
        final_raw, best_iter = fit_with_strategy(
            final_raw,
            X_sub,
            y_sub,
            strategy=cfg.imbalance_strategy,
            X_val=X_cal,
            y_val=y_cal,
            early_stopping_rounds=(cfg.early_stopping_rounds if use_es else None),
        )
        if progress_callback is not None:
            progress_callback(mname, "Calibrating", base + 0.60 * span)
        cal_model = calibrate_model(final_raw, X_cal, y_cal)

        train_ba = float(balanced_accuracy_score(y_sub, _as_1d_int(final_raw.predict(X_sub))))
        cal_ba = (
            float(balanced_accuracy_score(y_cal, _as_1d_int(final_raw.predict(X_cal))))
            if len(y_cal) > 0
            else train_ba
        )
        gap = train_ba - cal_ba
        temp_val = float(getattr(cal_model, "temperature_", 1.0))

        cal_pred: Optional[np.ndarray] = None
        cal_prob: Optional[np.ndarray] = None
        if len(y_cal) > 0:
            cal_pred = _as_1d_int(cal_model.predict(X_cal))
            cal_prob = cal_model.predict_proba(X_cal)
            val_predictions[mname] = {
                "y_true": np.asarray(
                    label_encoder.inverse_transform(np.asarray(y_cal, dtype=int)), dtype=str
                ),
                "y_pred": np.asarray(label_encoder.inverse_transform(cal_pred), dtype=str),
                "classes": list(class_str_list),
            }

        oof_metrics: Dict[str, Any] = {"model": mname}
        if run_outer_cv and outer_splits:
            fold_cb: Optional[Callable[[int, int], None]] = None
            if progress_callback is not None:

                def _fold_cb(
                    fold_idx: int,
                    n_splits: int,
                    _mn: str = mname,
                    _b: float = base,
                    _s: float = span,
                ) -> None:
                    frac = _b + (0.70 + 0.25 * ((fold_idx + 1) / max(n_splits, 1))) * _s
                    progress_callback(_mn, f"Outer CV {fold_idx + 1}/{n_splits}", frac)

                fold_cb = _fold_cb

            oof_res = run_leakfree_outer_cv(
                mname,
                best_params,
                cfg.imbalance_strategy,
                outer_splits,
                class_names,
                prior_classes,
                include_morphology=cfg.include_morphology,
                markers=pheno_markers,
                config=cfg,
                fold_callback=fold_cb,
            )
            if not oof_res["fold_df"].empty:
                f_df = oof_res["fold_df"].copy()
                f_df["model"] = mname
                fold_dfs.append(f_df)
                oof_metrics = dict(oof_res["oof_metrics"])
                per_class_reports[mname] = oof_res["oof_report_df"]
                oof_yt = np.asarray(oof_res["oof_y_true"], dtype=int)
                oof_yp = np.asarray(oof_res["oof_y_pred"], dtype=int)
                if len(oof_yt) > 0:
                    cls_arr = np.asarray(class_str_list, dtype=object)
                    oof_predictions[mname] = {
                        "y_true": np.asarray(cls_arr[oof_yt], dtype=str),
                        "y_pred": np.asarray(cls_arr[oof_yp], dtype=str),
                        "classes": list(class_str_list),
                    }

        if len(y_cal) > 0 and mname not in per_class_reports and cal_pred is not None:
            cal_met, cal_rep = compute_all_metrics(
                y_cal, cal_pred, cal_prob, class_names, model_name=mname
            )
            for k, v in cal_met.items():
                oof_metrics.setdefault(k, v)
            per_class_reports[mname] = cal_rep

        unk_lin = oof_metrics.get("oof_unknown_lineage_concordance")
        if unk_lin is not None and not np.isnan(unk_lin):
            quality = float(unk_lin)
        else:
            seed_ba = oof_metrics.get("balanced_accuracy")
            quality = float(seed_ba) if (seed_ba is not None and not np.isnan(seed_ba)) else cal_ba
        if np.isnan(quality) or quality <= 0.0:
            quality = 1.0

        oof_metrics["temperature"] = round(temp_val, 4)
        oof_metrics["best_strategy"] = cfg.imbalance_strategy
        oof_metrics["search_winner"] = search_row["Search Method"]
        oof_metrics["best_iter"] = best_iter
        oof_metrics["train_ba"] = round(train_ba, 4)
        oof_metrics["cal_ba"] = round(cal_ba, 4)
        oof_metrics["train_cal_gap"] = round(gap, 4)

        imp = extract_feature_importances(final_raw)
        if imp is not None:
            importances_map[mname] = imp

        models_out[mname] = cal_model
        raw_models_out[mname] = final_raw
        encoders_out[mname] = label_encoder
        feats_out[mname] = list(feature_names)
        best_params_map[mname] = best_params
        best_strategies[mname] = cfg.imbalance_strategy
        model_qualities[mname] = quality
        temperatures[mname] = temp_val
        train_summary[mname] = {
            "model_name": mname,
            "best_strategy": cfg.imbalance_strategy,
            "best_params": best_params,
            "include_morphology": cfg.include_morphology,
            "search_method": search_row["Search Method"],
            "best_iter": best_iter,
            "temperature": temp_val,
            "oof_gated_lineage_concordance": float(
                oof_metrics.get("oof_gated_lineage_concordance", float("nan"))
            ),
            "oof_unknown_lineage_concordance": float(
                oof_metrics.get("oof_unknown_lineage_concordance", float("nan"))
            ),
            "train_ba": train_ba,
            "cal_ba": cal_ba,
            "train_cal_gap": gap,
        }
        metric_rows.append(oof_metrics)

        if progress_callback is not None:
            progress_callback(mname, "Done", (m_idx + 1) / total_models)

    return Stage2Result(
        models=models_out,
        raw_models=raw_models_out,
        label_encoders=encoders_out,
        feature_names_map=feats_out,
        best_params_map=best_params_map,
        best_strategies=best_strategies,
        model_qualities=model_qualities,
        metrics_df=pd.DataFrame(metric_rows),
        fold_df=pd.concat(fold_dfs, ignore_index=True) if fold_dfs else pd.DataFrame(),
        search_df=pd.DataFrame(search_rows),
        per_class_reports=per_class_reports,
        feature_importances=importances_map,
        class_names=list(class_names),
        feature_names=list(feature_names),
        phenotyping_markers=list(pheno_markers),
        include_morphology=bool(cfg.include_morphology),
        mode=mode,
        temperatures=temperatures,
        train_summary=train_summary,
        val_predictions=val_predictions,
        oof_predictions=oof_predictions,
    )


def save_model_bundle(stage2_res: Stage2Result, save_dir: Union[str, Path]) -> Path:
    """Persist trained Stage 2 models, encoders, feature lists, and metadata to ``save_dir``."""
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for mname, model in stage2_res.models.items():
        joblib.dump(model, out_dir / f"{mname}_model.joblib")
        joblib.dump(stage2_res.label_encoders[mname], out_dir / f"{mname}_label_encoder.joblib")
        joblib.dump(
            stage2_res.feature_names_map[mname], out_dir / f"{mname}_feature_names.joblib"
        )
        meta = dict(stage2_res.train_summary.get(mname, {}))
        if not meta:
            meta = {
                "model_name": mname,
                "best_strategy": stage2_res.best_strategies.get(mname, IMBALANCE_STRATEGY),
                "best_params": stage2_res.best_params_map.get(mname, {}),
                "include_morphology": stage2_res.include_morphology,
                "temperature": float(getattr(model, "temperature_", 1.0)),
            }
        joblib.dump(meta, out_dir / f"{mname}_best_params.joblib")

    if not stage2_res.metrics_df.empty:
        stage2_res.metrics_df.to_csv(out_dir / "stage2_metrics.csv", index=False)

    return out_dir


def load_model_bundle(
    load_dir: Union[str, Path],
    model_names: Optional[Sequence[str]] = None,
) -> Stage2Result:
    """Load a saved Stage 2 model bundle (compatible with legacy ``model_utils`` pickles)."""
    src_dir = Path(load_dir)
    if not src_dir.exists():
        raise FileNotFoundError(f"Model directory not found: {src_dir}")

    if model_names is not None:
        selected = list(model_names)
    else:
        selected = [m for m in MODEL_NAMES if (src_dir / f"{m}_model.joblib").exists()]
        if not selected:
            selected = [
                p.stem.replace("_model", "")
                for p in sorted(src_dir.glob("*_model.joblib"))
            ]
    if not selected:
        raise FileNotFoundError(f"No '*_model.joblib' checkpoints found in {src_dir}")

    models_out: Dict[str, Any] = {}
    raw_models_out: Dict[str, Any] = {}
    encoders_out: Dict[str, LabelEncoder] = {}
    feats_out: Dict[str, List[str]] = {}
    best_params_map: Dict[str, Dict[str, Any]] = {}
    best_strategies: Dict[str, str] = {}
    model_qualities: Dict[str, float] = {}
    temperatures: Dict[str, float] = {}
    train_summary: Dict[str, Dict[str, Any]] = {}
    importances_map: Dict[str, np.ndarray] = {}
    metric_rows: List[Dict[str, Any]] = []

    prev_mu = sys.modules.get("model_utils")
    sys.modules.setdefault("model_utils", sys.modules[__name__])
    try:
        for mname in selected:
            mdl = joblib.load(src_dir / f"{mname}_model.joblib")
            le = joblib.load(src_dir / f"{mname}_label_encoder.joblib")
            feats = list(joblib.load(src_dir / f"{mname}_feature_names.joblib"))
            bp_path = src_dir / f"{mname}_best_params.joblib"
            bp = joblib.load(bp_path) if bp_path.exists() else {}

            models_out[mname] = mdl
            raw_models_out[mname] = getattr(mdl, "base_model", mdl)
            encoders_out[mname] = le
            feats_out[mname] = feats
            best_params_map[mname] = dict(bp.get("best_params", BASE_DEFAULTS_MAP.get(mname, {})))
            best_strategies[mname] = str(bp.get("best_strategy", IMBALANCE_STRATEGY))
            temp_val = float(bp.get("temperature", getattr(mdl, "temperature_", 1.0)))
            temperatures[mname] = temp_val

            unk_lin = bp.get("oof_unknown_lineage_concordance")
            quality = float(unk_lin) if (unk_lin is not None and not np.isnan(unk_lin)) else 1.0
            model_qualities[mname] = quality
            train_summary[mname] = dict(bp)

            imp = extract_feature_importances(mdl)
            if imp is not None:
                importances_map[mname] = imp

            metric_rows.append(
                {
                    "model": mname,
                    "temperature": temp_val,
                    "best_strategy": best_strategies[mname],
                    "oof_unknown_lineage_concordance": unk_lin,
                    "oof_gated_lineage_concordance": bp.get("oof_gated_lineage_concordance"),
                    "train_ba": bp.get("train_ba"),
                    "cal_ba": bp.get("cal_ba"),
                }
            )
    finally:
        if prev_mu is None:
            sys.modules.pop("model_utils", None)

    ref_name = selected[0]
    ref_classes = list(encoders_out[ref_name].classes_)
    ref_feats = list(feats_out[ref_name])
    morph_set = set(MORPHOLOGICAL_FEATURES)
    pheno_markers = [f for f in ref_feats if f not in morph_set]
    include_morphology = any(f in morph_set for f in ref_feats)

    metrics_csv = src_dir / "stage2_metrics.csv"
    metrics_df = pd.read_csv(metrics_csv) if metrics_csv.exists() else pd.DataFrame(metric_rows)

    return Stage2Result(
        models=models_out,
        raw_models=raw_models_out,
        label_encoders=encoders_out,
        feature_names_map=feats_out,
        best_params_map=best_params_map,
        best_strategies=best_strategies,
        model_qualities=model_qualities,
        metrics_df=metrics_df,
        fold_df=pd.DataFrame(),
        search_df=pd.DataFrame(),
        per_class_reports={},
        feature_importances=importances_map,
        class_names=ref_classes,
        feature_names=ref_feats,
        phenotyping_markers=pheno_markers,
        include_morphology=include_morphology,
        mode="loaded",
        temperatures=temperatures,
        train_summary=train_summary,
    )


__all__ = [
    "SCORING",
    "Stage2Result",
    "TemperatureCalibrator",
    "VectorPlattCalibrator",
    "apply_resampling",
    "benchmark_feature_sets",
    "build_model",
    "calibrate_model",
    "compute_class_weights",
    "compute_sample_weights_for_fit",
    "cross_validate_with_resampling",
    "encode_labels",
    "extract_feature_importances",
    "find_best_resampling",
    "fit_with_strategy",
    "get_cv_splitter",
    "get_default_param_grid",
    "get_optuna_suggest_fn",
    "get_random_sample_fn",
    "load_model_bundle",
    "prepare_features",
    "run_bayesian_search",
    "run_grid_search",
    "run_leakfree_outer_cv",
    "run_random_search",
    "save_model_bundle",
    "split_subtrain_calibration",
    "split_train_test",
    "summarize_search_results",
    "train_stage2_models",
]
