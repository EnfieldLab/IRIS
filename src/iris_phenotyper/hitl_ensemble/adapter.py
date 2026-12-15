"""IRIS Phenotyper Adapter for HITL Ensemble.

Wraps the 4-stage semi-automated Human-in-the-Loop ensemble phenotyping
pipeline behind ``PhenotyperMethodBase`` and emits canonical
``PhenotypingPredictionResult`` objects.
"""
from __future__ import annotations

import importlib
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Union

import numpy as np
import pandas as pd

from iris_phenotyper.base import PhenotyperMethodBase, PhenotypingPredictionResult

from .config import GROUP_COL, MODEL_NAMES, HITLEnsembleConfig
from .schema_bridge import (
    build_prior_from_rules,
    classify_default_channel_roles,
    detect_available_markers,
    load_prior_marker_info,
    prepare_cohort_dataframe,
)
from .stage1_seeds import (
    Stage1Result,
    _resolve_cofactor,
    apply_eb_core_aligner,
    apply_prior_calibrator,
    build_effective_cv_groups,
    run_stage1_seed_selection,
)
from .stage2_models import (
    _MODEL_PACKAGE_MAP,
    Stage2Result,
    is_model_backend_available,
    load_model_bundle,
    save_model_bundle,
    train_stage2_models,
)
from .stage3_ensemble import Stage3Result, run_stage3_ensemble
from .stage4_active_learning import ActiveLearningRoundResult, run_active_learning_round


class HITLEnsemblePhenotyper(PhenotyperMethodBase):
    """IRIS phenotyping adapter for the 4-stage HITL multi-model ensemble."""

    name: str = "HITLEnsemble"
    input_modality: str = "tabular"
    requires_training: bool = True

    def __init__(
        self,
        *,
        prior: Optional[Union[str, Path, pd.DataFrame, Sequence[Any]]] = None,
        config: Optional[HITLEnsembleConfig] = None,
        model_dir: Optional[Union[str, Path]] = None,
        mode: str = "optuna",
        run_outer_cv: bool = False,
        include_morphology: bool = True,
        enable_eb_alignment: bool = True,
        model_names: Optional[Sequence[str]] = None,
        arcsinh_cofactor: Optional[float] = None,
        cofactor: Optional[float] = None,
        random_state: Optional[int] = None,
        seed: Optional[int] = None,
        sample_col: Optional[str] = None,
        cell_type_col: Optional[str] = None,
        label_col: Optional[str] = None,
        **config_overrides: Any,
    ) -> None:
        """Initialize the HITL ensemble phenotyper and optionally load saved models."""
        if config is not None:
            cfg_dict = config.to_dict()
        else:
            cfg_dict = HITLEnsembleConfig().to_dict()
            if "arcsinh_cofactor" not in config_overrides and arcsinh_cofactor is None and cofactor is None:
                cfg_dict["arcsinh_cofactor"] = 5.0

        cfg_dict["include_morphology"] = bool(include_morphology)
        cfg_dict["enable_eb_alignment"] = bool(enable_eb_alignment)
        if model_names is not None:
            cfg_dict["model_names"] = tuple(str(m) for m in model_names)

        cfg_dict.update(config_overrides)
        eff_cf_override = arcsinh_cofactor if arcsinh_cofactor is not None else cofactor
        if eff_cf_override is not None:
            cfg_dict["arcsinh_cofactor"] = max(float(eff_cf_override), 1e-4)
        eff_seed_override = seed if seed is not None else random_state
        if eff_seed_override is not None:
            cfg_dict["random_state"] = int(eff_seed_override)

        self.config: HITLEnsembleConfig = HITLEnsembleConfig.from_dict(cfg_dict)
        self.mode: str = str(mode)
        self.run_outer_cv: bool = bool(run_outer_cv)
        self.model_dir: Optional[Path] = Path(model_dir) if model_dir is not None else None
        self.sample_col: Optional[str] = sample_col
        self.gating_col: Optional[str] = cell_type_col if cell_type_col is not None else label_col

        self.prior_input: Optional[Union[str, Path, pd.DataFrame, Sequence[Any]]] = prior
        self.prior_: Optional[pd.DataFrame] = None
        self.stage1_result_: Optional[Stage1Result] = None
        self.stage2_result_: Optional[Stage2Result] = None
        self.stage3_result_: Optional[Stage3Result] = None
        self.cal_thresh_df_: Optional[pd.DataFrame] = None
        self.convergence_df_: pd.DataFrame = pd.DataFrame()

        if self.model_dir is not None and self.model_dir.exists():
            req_models = tuple(str(m) for m in model_names) if model_names is not None else None
            self.stage2_result_ = load_model_bundle(
                self.model_dir, model_names=req_models
            )
            if model_names is None and self.stage2_result_.models:
                self.config.model_names = tuple(self.stage2_result_.models.keys())
            if self.cal_thresh_df_ is None and self.stage2_result_.cal_thresh_df is not None:
                self.cal_thresh_df_ = self.stage2_result_.cal_thresh_df
            if self.prior_ is None and self.stage2_result_.prior is not None:
                self.prior_ = self.stage2_result_.prior

    def is_available(self) -> bool:
        """Return True if core scientific dependencies and selected backends are importable."""
        for pkg in ("numpy", "pandas", "scipy", "sklearn", "anndata"):
            try:
                importlib.import_module(pkg)
            except (ImportError, OSError, Exception):
                return False
        for mname in self.config.model_names or MODEL_NAMES:
            if mname in _MODEL_PACKAGE_MAP and not is_model_backend_available(mname):
                return False
        return True

    def get_default_params(self) -> Dict[str, Any]:
        """Return default configuration dictionary for the HITL ensemble."""
        params = self.config.to_dict()
        params["mode"] = self.mode
        params["run_outer_cv"] = self.run_outer_cv
        return params

    @staticmethod
    def _resolve_prior(
        prior_src: Any,
        df: pd.DataFrame,
        markers: Optional[Sequence[str]],
    ) -> pd.DataFrame:
        if prior_src is None:
            avail = list(markers) if markers is not None else detect_available_markers(df)
            roles = classify_default_channel_roles(avail)
            pheno = [m for m in avail if roles.get(m) == "phenotyping"] or avail
            return build_prior_from_rules([], pheno)

        if isinstance(prior_src, pd.DataFrame):
            return load_prior_marker_info(prior_src, markers=markers)
        if isinstance(prior_src, (str, Path)):
            return load_prior_marker_info(prior_src, markers=markers)

        avail = list(markers) if markers is not None else detect_available_markers(df)
        roles = classify_default_channel_roles(avail)
        pheno = [m for m in avail if roles.get(m) == "phenotyping"] or avail
        return build_prior_from_rules(prior_src, pheno)

    def fit(
        self,
        df: pd.DataFrame,
        prior: Optional[Union[str, Path, pd.DataFrame, Sequence[Any]]] = None,
        *,
        markers: Optional[Sequence[str]] = None,
        sample_col: Optional[str] = None,
        gating_col: Optional[str] = None,
        cell_type_col: Optional[str] = None,
        label_col: Optional[str] = None,
        functional_markers: Optional[Sequence[str]] = None,
        build_adata: bool = False,
        mode: Optional[str] = None,
        run_outer_cv: Optional[bool] = None,
        progress_callback: Optional[Callable[[str, str, float], None]] = None,
        arcsinh_cofactor: Optional[float] = None,
        cofactor: Optional[float] = None,
        random_state: Optional[int] = None,
        seed: Optional[int] = None,
        **kwargs: Any,
    ) -> "HITLEnsemblePhenotyper":
        """Run Stage 1 seed selection and Stage 2 multi-model calibrated training."""
        if df is None or df.empty:
            raise ValueError("Cannot fit HITLEnsemblePhenotyper on an empty DataFrame.")

        eff_sample_col = sample_col if sample_col is not None else (kwargs.get("group_col") or self.sample_col)
        eff_gating_col = (
            cell_type_col
            if cell_type_col is not None
            else (label_col if label_col is not None else (gating_col or self.gating_col))
        )
        eff_cf = _resolve_cofactor(cofactor, arcsinh_cofactor=arcsinh_cofactor, config=self.config)
        eff_seed = int(
            seed
            if seed is not None
            else (random_state if random_state is not None else self.config.random_state)
        )
        fit_cfg = self.config
        if eff_cf != self.config.arcsinh_cofactor or eff_seed != self.config.random_state:
            fit_cfg = HITLEnsembleConfig(
                **{**self.config.to_dict(), "arcsinh_cofactor": eff_cf, "random_state": eff_seed}
            )

        prior_arg = prior if prior is not None else kwargs.get("rules", self.prior_input)
        resolved_prior = self._resolve_prior(prior_arg, df, markers)
        pheno_markers = [str(m) for m in resolved_prior.columns]

        df_clean, _ = prepare_cohort_dataframe(
            df,
            markers=pheno_markers,
            sample_col=eff_sample_col,
            gating_col=eff_gating_col,
            include_morphology=fit_cfg.include_morphology,
            extra_passthrough_cols=([fit_cfg.cv_group_col] if fit_cfg.cv_group_col else None),
        )
        if functional_markers is None:
            avail = detect_available_markers(df)
            roles = classify_default_channel_roles(avail)
            func_list = [
                m for m in avail if roles.get(m) == "functional_state" and m not in pheno_markers
            ]
        else:
            func_list = list(functional_markers)

        stage1_res = run_stage1_seed_selection(
            df if eff_sample_col is None and eff_gating_col is None else df_clean,
            resolved_prior,
            config=fit_cfg,
            enable_eb_alignment=fit_cfg.enable_eb_alignment,
            functional_markers=func_list,
            build_adata=build_adata,
            cofactor=eff_cf,
            random_state=eff_seed,
        )

        hc_df = stage1_res.df_eb[stage1_res.df_eb["is_high_confidence"]].copy()
        eff_mode = mode or self.mode
        eff_outer_cv = self.run_outer_cv if run_outer_cv is None else bool(run_outer_cv)

        eff_groups = build_effective_cv_groups(
            stage1_res.df_clean, group_col=GROUP_COL, cv_group_col=fit_cfg.cv_group_col
        )
        n_groups = int(len(pd.unique(eff_groups))) if len(eff_groups) > 0 else 1
        stage2_res = train_stage2_models(
            hc_df,
            prior=resolved_prior,
            df_full=stage1_res.df_eb,
            markers=pheno_markers,
            model_names=fit_cfg.model_names,
            mode=eff_mode,
            run_outer_cv=eff_outer_cv,
            config=fit_cfg,
            progress_callback=progress_callback,
            cal_thresh_df=(None if n_groups >= 3 else stage1_res.cal_thresh_df),
        )

        self.prior_ = resolved_prior
        self.stage1_result_ = stage1_res
        self.stage2_result_ = stage2_res
        self.cal_thresh_df_ = (
            stage2_res.cal_thresh_df
            if stage2_res.cal_thresh_df is not None
            else stage1_res.cal_thresh_df
        )
        return self

    def _resolve_trained_model_names(self) -> List[str]:
        """Return configured model names present in ``stage2_result_``, or all trained keys."""
        assert self.stage2_result_ is not None
        trained = tuple(self.stage2_result_.models.keys())
        eff = [m for m in (self.config.model_names or trained) if m in self.stage2_result_.models]
        return eff or list(trained)

    def predict(
        self,
        df: pd.DataFrame,
        *,
        sample_col: Optional[str] = None,
        gating_col: Optional[str] = None,
        cell_type_col: Optional[str] = None,
        label_col: Optional[str] = None,
        al_support: Optional[Mapping[str, Any]] = None,
        verified_unassigned_ids: Optional[Set[Any]] = None,
        arcsinh_cofactor: Optional[float] = None,
        cofactor: Optional[float] = None,
        **kwargs: Any,
    ) -> PhenotypingPredictionResult:
        """Predict cell types, probabilities, and triage flags using the fitted ensemble."""
        if self.stage2_result_ is None:
            raise RuntimeError("HITLEnsemblePhenotyper must be fitted or loaded before predict().")

        eff_sample_col = sample_col if sample_col is not None else (kwargs.get("group_col") or self.sample_col)
        eff_gating_col = (
            cell_type_col
            if cell_type_col is not None
            else (label_col if label_col is not None else (gating_col or self.gating_col))
        )
        eff_cf = _resolve_cofactor(cofactor, arcsinh_cofactor=arcsinh_cofactor, config=self.config)
        pred_cfg = self.config
        if eff_cf != self.config.arcsinh_cofactor:
            pred_cfg = HITLEnsembleConfig(**{**self.config.to_dict(), "arcsinh_cofactor": eff_cf})

        if self.cal_thresh_df_ is None and self.stage2_result_.cal_thresh_df is not None:
            self.cal_thresh_df_ = self.stage2_result_.cal_thresh_df
        if self.prior_ is None and self.stage2_result_.prior is not None:
            self.prior_ = self.stage2_result_.prior
        if self.prior_ is None and self.prior_input is not None:
            self.prior_ = self._resolve_prior(
                self.prior_input, df, self.stage2_result_.phenotyping_markers
            )

        object_ids = self.extract_object_ids(df)
        class_names = list(self.stage2_result_.class_names)

        if df.empty:
            empty_labels = pd.Series(pd.Index([], dtype=object), index=object_ids, name="cell_type")
            empty_probs = pd.DataFrame(
                np.empty((0, len(class_names)), dtype=float),
                index=object_ids,
                columns=class_names,
            )
            empty_conf = pd.Series(np.empty((0,), dtype=float), index=object_ids, name="confidence")
            empty_novel = pd.Series(np.empty((0,), dtype=bool), index=object_ids, name="is_novel")
            res = PhenotypingPredictionResult(
                method_name=self.name,
                labels=empty_labels,
                probabilities=empty_probs,
                confidence=empty_conf,
                is_novel=empty_novel,
                metadata={"n_cells": 0},
            )
            res.validate()
            return res

        t0 = time.time()
        df_clean, _ = prepare_cohort_dataframe(
            df,
            markers=self.stage2_result_.phenotyping_markers,
            sample_col=eff_sample_col,
            gating_col=eff_gating_col,
            include_morphology=self.stage2_result_.include_morphology,
        )

        skip_eb = bool(kwargs.get("skip_eb_alignment", False))
        if (
            not skip_eb
            and pred_cfg.enable_eb_alignment
            and self.stage1_result_ is not None
            and self.stage1_result_.eb_aligner is not None
        ):
            df_eval, _ = apply_eb_core_aligner(
                df_clean, self.stage1_result_.eb_aligner, cofactor=eff_cf, config=pred_cfg
            )
        else:
            df_eval = df_clean

        scores_df = None
        if self.stage1_result_ is not None and len(df_eval) == len(self.stage1_result_.scores_df):
            scores_df = self.stage1_result_.scores_df

        eff_models = self._resolve_trained_model_names()

        stage3_res = run_stage3_ensemble(
            df_eval,
            self.stage2_result_,
            cal_thresh_df=self.cal_thresh_df_,
            prior=self.prior_,
            scores_df=scores_df,
            model_names=eff_models,
            config=pred_cfg,
            al_support=al_support,
            verified_unassigned_ids=verified_unassigned_ids,
            compute_evaluations=bool(kwargs.get("compute_evaluations", False)),
            cofactor=eff_cf,
        )
        self.stage3_result_ = stage3_res
        elapsed = time.time() - t0

        df_pred = stage3_res.df_pred
        probs = np.clip(stage3_res.ensemble_probs.astype(float), 0.0, 1.0)
        labels_s = pd.Series(
            df_pred["ensemble_label"].astype(str).to_numpy(),
            index=object_ids,
            name="cell_type",
        )
        probs_df = pd.DataFrame(probs, index=object_ids, columns=stage3_res.class_names)
        conf_s = pd.Series(
            np.clip(df_pred["ensemble_confidence"].to_numpy(dtype=float), 0.0, 1.0),
            index=object_ids,
            name="confidence",
        )
        is_novel_s = pd.Series(
            (df_pred["confidence_level"].astype(str) == "LOW").to_numpy(dtype=bool),
            index=object_ids,
            name="is_novel",
        )

        marker_positivity: Optional[pd.DataFrame] = None
        if self.stage1_result_ is not None and self.stage1_result_.cal_ref is not None:
            cal_res = apply_prior_calibrator(df_eval, self.stage1_result_.cal_ref)
            pos_mat = np.clip(cal_res["prob_pos"].to_numpy(dtype=float), 0.0, 1.0)
            marker_positivity = pd.DataFrame(
                pos_mat, index=object_ids, columns=list(cal_res["prob_pos"].columns)
            )

        conf_counts = df_pred["confidence_level"].astype(str).value_counts().to_dict()
        result = PhenotypingPredictionResult(
            method_name=self.name,
            labels=labels_s,
            probabilities=probs_df,
            confidence=conf_s,
            is_novel=is_novel_s,
            marker_positivity=marker_positivity,
            metadata={
                "ensemble_weights": dict(stage3_res.ensemble_weights),
                "confidence_breakdown": {str(k): int(v) for k, v in conf_counts.items()},
                "n_cells": int(len(df_pred)),
                "feature_names": list(stage3_res.feature_names),
                "inference_time_sec": elapsed,
            },
        )
        result.validate()
        return result

    def run_active_learning(
        self,
        reviewed_df: pd.DataFrame,
        *,
        dry_run: bool = False,
        round_num: Optional[int] = None,
        model_save_dir: Optional[Union[str, Path]] = None,
        adata_save_path: Optional[Union[str, Path]] = None,
    ) -> ActiveLearningRoundResult:
        """Execute a Stage 4 active-learning retraining round using reviewed cells."""
        if self.stage1_result_ is None or self.stage2_result_ is None:
            raise RuntimeError("fit() must be called before run_active_learning().")

        df_eb = self.stage1_result_.df_eb
        base_corpus_df = df_eb[df_eb["is_high_confidence"].fillna(False)].copy()
        base_corpus_df["label_source"] = "stage1_seed"
        base_corpus_df["sample_weight"] = 1.0

        eff_al_models = self._resolve_trained_model_names()

        al_res = run_active_learning_round(
            base_corpus_df,
            reviewed_df,
            df_eb,
            self.cal_thresh_df_,
            self.prior_,
            self.stage2_result_,
            config=self.config,
            model_names=eff_al_models,
            dry_run=dry_run,
            adata=(self.stage1_result_.adata if not dry_run else None),
            round_num=round_num,
            convergence_df=self.convergence_df_,
            model_save_dir=model_save_dir,
            adata_save_path=adata_save_path,
            scores_df=self.stage1_result_.scores_df,
        )
        if not dry_run:
            self.stage2_result_ = al_res.stage2_res
            self.stage3_result_ = al_res.stage3_res
            self.convergence_df_ = al_res.convergence_df
        return al_res

    def save(self, model_dir: Union[str, Path]) -> Path:
        """Save trained Stage 2 model bundle to ``model_dir``."""
        if self.stage2_result_ is None:
            raise RuntimeError("Cannot save HITLEnsemblePhenotyper before fit() or load().")
        out = save_model_bundle(self.stage2_result_, model_dir)
        self.model_dir = out
        return out

    @classmethod
    def from_model_dir(
        cls,
        model_dir: Union[str, Path],
        *,
        prior: Optional[Union[str, Path, pd.DataFrame]] = None,
        model_names: Optional[Sequence[str]] = None,
    ) -> "HITLEnsemblePhenotyper":
        """Construct a ready-to-predict ``HITLEnsemblePhenotyper`` from a saved model folder."""
        return cls(prior=prior, model_dir=model_dir, model_names=model_names)


__all__ = ["HITLEnsemblePhenotyper"]
