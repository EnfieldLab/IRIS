"""Ensemble Voting Engine for Viewer Phenotyping Backends.

- Merges per-cell probability predictions via ``soft_vote``, ``weighted_majority``, or ``borda_count``.
- Outputs ``final_cell_type``, ``cell_type_confidence``, and per-method breakdowns.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import pandas as pd

# Type aliases

# Per-method predictions:  method_name → {cell_id → {cell_type → probability}}
Predictions = Dict[str, Dict[int, Dict[str, float]]]

# Ensemble output tuple
EnsembleResult = Tuple[
    Dict[int, str],         # cell_id → final_cell_type
    Dict[int, float],       # cell_id → confidence (inter-method agreement)
    Dict[int, Dict],        # cell_id → {method_name: assigned_type}
]


class PhenotypingEnsemble:
    """Ensemble voter for cell type predictions.

    Args:
        method_weights: Optional mapping of method name to positive weight for
            ``weighted_majority`` and ``soft_vote`` (defaults to 1.0 per method).
        min_probability_threshold: Minimum per-cell winning probability required
            before labeling a cell ``"Unresolved"`` (default 0.30).
    """

    UNRESOLVED_LABEL: str = "Unresolved"

    def __init__(
        self,
        method_weights: Optional[Dict[str, float]] = None,
        min_probability_threshold: float = 0.30,
    ) -> None:
        self.method_weights = method_weights or {}
        self.min_probability_threshold = min_probability_threshold

    # Main API

    def vote(
        self,
        predictions: Predictions,
        strategy: str = "soft_vote",
    ) -> EnsembleResult:
        """Aggregate predictions from all backends into a final cell type call.

        Args:
            predictions: Mapping ``{method_name: {cell_id: {cell_type: probability}}}``.
            strategy: Voting strategy (``"soft_vote"``, ``"weighted_majority"``, or
                ``"borda_count"``).

        Returns:
            Tuple ``(final_types, confidences, per_method)`` mapping ``cell_id``
            to final label, confidence score in ``[0, 1]``, and per-method labels.
        """
        if not predictions:
            raise ValueError("No predictions provided to the ensemble.")

        strategy_fn = {
            "soft_vote":         self._soft_vote,
            "weighted_majority": self._weighted_majority,
            "borda_count":       self._borda_count,
        }.get(strategy)

        if strategy_fn is None:
            raise ValueError(
                f"Unknown strategy '{strategy}'. "
                f"Choose from: soft_vote, weighted_majority, borda_count."
            )

        return strategy_fn(predictions)

    # Strategies

    def _soft_vote(self, predictions: Predictions) -> EnsembleResult:
        """
        Weighted average of posterior probabilities.

        P(type|cell) = Σ_m  w_m · P_m(type|cell)  / Σ_m w_m

        where w_m is the weight for method m (default 1.0).
        """
        all_cell_ids = self._all_cell_ids(predictions)
        method_names = list(predictions.keys())

        final_types: Dict[int, str] = {}
        confidences: Dict[int, float] = {}
        per_method: Dict[int, Dict] = {}

        for cell_id in all_cell_ids:
            all_types = self._all_cell_types_for_cell(predictions, cell_id)
            if not all_types:
                final_types[cell_id] = self.UNRESOLVED_LABEL
                confidences[cell_id] = 0.0
                per_method[cell_id] = {}
                continue

            # Weighted average over methods
            agg: Dict[str, float] = {t: 0.0 for t in all_types}
            total_weight = 0.0
            method_calls: Dict[str, str] = {}

            for m_name in method_names:
                cell_probs = predictions[m_name].get(cell_id, {})
                if not cell_probs:
                    continue
                w = self.method_weights.get(m_name, 1.0)
                for t, p in cell_probs.items():
                    agg[t] = agg.get(t, 0.0) + w * p
                total_weight += w

                # Record what this method called (argmax)
                method_calls[m_name] = max(cell_probs, key=cell_probs.get)

            if total_weight == 0:
                final_types[cell_id] = self.UNRESOLVED_LABEL
                confidences[cell_id] = 0.0
                per_method[cell_id] = {}
                continue

            for t in agg:
                agg[t] /= total_weight

            total_prob = sum(max(0.0, float(v)) for v in agg.values())
            if total_prob > 0.0:
                for t in agg:
                    agg[t] = max(0.0, float(agg[t])) / total_prob

            winner = max(agg, key=agg.get)
            winning_prob = min(1.0, max(0.0, float(agg[winner])))

            if winning_prob < self.min_probability_threshold:
                winner = self.UNRESOLVED_LABEL

            final_types[cell_id] = winner
            confidences[cell_id] = float(winning_prob)
            per_method[cell_id] = method_calls

        return final_types, confidences, per_method

    def _weighted_majority(self, predictions: Predictions) -> EnsembleResult:
        """
        Winner-take-all with user-assigned weights.

        Each method casts a weighted vote for its argmax type.
        Confidence = fraction of total weight held by the winning type.
        """
        all_cell_ids = self._all_cell_ids(predictions)
        method_names = list(predictions.keys())

        final_types: Dict[int, str] = {}
        confidences: Dict[int, float] = {}
        per_method: Dict[int, Dict] = {}

        for cell_id in all_cell_ids:
            vote_tally: Dict[str, float] = {}
            method_calls: Dict[str, str] = {}
            total_weight = 0.0

            for m_name in method_names:
                cell_probs = predictions[m_name].get(cell_id, {})
                if not cell_probs:
                    continue
                w = self.method_weights.get(m_name, 1.0)
                winner_type = max(cell_probs, key=cell_probs.get)
                vote_tally[winner_type] = vote_tally.get(winner_type, 0.0) + w
                method_calls[m_name] = winner_type
                total_weight += w

            if not vote_tally or total_weight == 0:
                final_types[cell_id] = self.UNRESOLVED_LABEL
                confidences[cell_id] = 0.0
                per_method[cell_id] = {}
                continue

            winner = max(vote_tally, key=vote_tally.get)
            conf = vote_tally[winner] / total_weight

            if conf < self.min_probability_threshold:
                winner = self.UNRESOLVED_LABEL

            final_types[cell_id] = winner
            confidences[cell_id] = float(conf)
            per_method[cell_id] = method_calls

        return final_types, confidences, per_method

    def _borda_count(self, predictions: Predictions) -> EnsembleResult:
        """
        Rank-based Borda count aggregation normalized into [0, 1].

        Each method ranks cell types by descending probability. A cell type
        receives ``(N_types - 1 - rank)`` Borda points per method (or ``1.0``
        when ``N_types == 1``), normalized by ``total_weight * max(N_types - 1, 1)``.
        """
        all_cell_ids = self._all_cell_ids(predictions)
        method_names = list(predictions.keys())

        final_types: Dict[int, str] = {}
        confidences: Dict[int, float] = {}
        per_method: Dict[int, Dict] = {}

        for cell_id in all_cell_ids:
            all_types = self._all_cell_types_for_cell(predictions, cell_id)
            if not all_types:
                final_types[cell_id] = self.UNRESOLVED_LABEL
                confidences[cell_id] = 0.0
                per_method[cell_id] = {}
                continue

            n_types = len(all_types)
            max_points_per_method = max(n_types - 1, 1)
            borda_scores: Dict[str, float] = {t: 0.0 for t in all_types}
            method_calls: Dict[str, str] = {}
            total_weight = 0.0

            for m_name in method_names:
                cell_probs = predictions[m_name].get(cell_id, {})
                if not cell_probs:
                    continue
                w = float(self.method_weights.get(m_name, 1.0))
                ranked = sorted(cell_probs, key=cell_probs.get, reverse=True)
                for rank, ct in enumerate(ranked):
                    pts = float(max(n_types - 1 - rank, 0)) if n_types > 1 else 1.0
                    borda_scores[ct] = borda_scores.get(ct, 0.0) + w * pts
                method_calls[m_name] = ranked[0]
                total_weight += w

            if not method_calls or total_weight <= 0.0:
                final_types[cell_id] = self.UNRESOLVED_LABEL
                confidences[cell_id] = 0.0
                per_method[cell_id] = {}
                continue

            denom = total_weight * float(max_points_per_method)
            norm_scores = {
                ct: float(min(1.0, max(0.0, score / denom)))
                for ct, score in borda_scores.items()
            }
            winner = max(norm_scores, key=norm_scores.get)
            conf = norm_scores[winner]

            final_types[cell_id] = winner
            confidences[cell_id] = float(conf)
            per_method[cell_id] = method_calls

        return final_types, confidences, per_method

    # Utilities

    @staticmethod
    def _all_cell_ids(predictions: Predictions) -> List[int]:
        ids: set = set()
        for method_preds in predictions.values():
            ids.update(method_preds.keys())
        return sorted(ids)

    @staticmethod
    def _all_cell_types_for_cell(
        predictions: Predictions, cell_id: int
    ) -> List[str]:
        types: set = set()
        for method_preds in predictions.values():
            types.update(method_preds.get(cell_id, {}).keys())
        return sorted(types)

    # Post-processing helpers

    def results_to_dataframe(
        self,
        features: pd.DataFrame,
        final_types: Dict[int, str],
        confidences: Dict[int, float],
        per_method: Dict[int, Dict],
    ) -> pd.DataFrame:
        """
        Merge ensemble results back into the features DataFrame.

        Adds columns:
          ``cell_type``             — final assigned label
          ``cell_type_confidence``  — inter-method agreement [0, 1]
          ``<method>_cell_type``    — per-method call (one column per method)

        Returns a copy of *features* with the new columns appended.
        """
        df = features.copy()
        cell_ids = (
            df["ObjectNumber"].astype(int).tolist()
            if "ObjectNumber" in df.columns
            else [int(i) for i in df.index]
        )

        df["cell_type"] = [
            final_types.get(cid, self.UNRESOLVED_LABEL) for cid in cell_ids
        ]
        df["cell_type_confidence"] = [
            float(confidences.get(cid, 0.0)) for cid in cell_ids
        ]

        # Per-method breakdown columns
        all_methods: set[str] = set()
        for breakdown in per_method.values():
            all_methods.update(breakdown.keys())
        for m_name in sorted(all_methods):
            df[f"{m_name}_cell_type"] = [
                per_method.get(cid, {}).get(m_name, "") for cid in cell_ids
            ]

        return df
