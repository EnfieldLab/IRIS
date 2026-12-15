"""IRIS Phenotyper.

Unified package for single-cell phenotyping methods, standardized prediction
contracts, and benchmark evaluation utilities.
"""
from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from .base import PhenotyperMethodBase, PhenotypingPredictionResult
from .evaluation import EvaluationResult, evaluate_predictions, format_benchmark_report

if TYPE_CHECKING:
    from .astir import ASTIRPhenotyper
    from .cellsighter import CellSighterPhenotyper
    from .clustering import (
        build_jaccard_connectivities,
        build_knn_indices_and_distances,
        build_umap_connectivities,
        run_leiden,
        run_minibatch_kmeans,
        run_phenograph,
    )
    from .gating import GateDefinition, GatingHierarchyEngine, compute_auto_threshold
    from .hitl_ensemble import HITLEnsemblePhenotyper
    from .maps import MAPSPhenotyper
    from .nimbus import NimbusPhenotyper
    from .stellar import STELLARPhenotyper

__version__ = "1.0.0"

_LAZY_ADAPTER_SUBPACKAGES = {
    "MAPSPhenotyper": "iris_phenotyper.maps",
    "STELLARPhenotyper": "iris_phenotyper.stellar",
    "CellSighterPhenotyper": "iris_phenotyper.cellsighter",
    "ASTIRPhenotyper": "iris_phenotyper.astir",
    "NimbusPhenotyper": "iris_phenotyper.nimbus",
    "HITLEnsemblePhenotyper": "iris_phenotyper.hitl_ensemble",
}

_LAZY_CLUSTERING_EXPORTS = {
    "build_jaccard_connectivities": "iris_phenotyper.clustering",
    "build_knn_indices_and_distances": "iris_phenotyper.clustering",
    "build_umap_connectivities": "iris_phenotyper.clustering",
    "run_leiden": "iris_phenotyper.clustering",
    "run_minibatch_kmeans": "iris_phenotyper.clustering",
    "run_phenograph": "iris_phenotyper.clustering",
}


_LAZY_GATING_EXPORTS = {
    "GateDefinition": "iris_phenotyper.gating",
    "GatingHierarchyEngine": "iris_phenotyper.gating",
    "compute_auto_threshold": "iris_phenotyper.gating",
}


def __getattr__(name: str) -> Any:
    """Lazily resolve phenotyper adapters, clustering, and gating helpers on access."""
    target_module = (
        _LAZY_ADAPTER_SUBPACKAGES.get(name)
        or _LAZY_CLUSTERING_EXPORTS.get(name)
        or _LAZY_GATING_EXPORTS.get(name)
    )
    if target_module is not None:
        module = importlib.import_module(target_module)
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Return sorted public and module attributes including lazy exports."""
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "__version__",
    "PhenotypingPredictionResult",
    "PhenotyperMethodBase",
    "EvaluationResult",
    "evaluate_predictions",
    "format_benchmark_report",
    "MAPSPhenotyper",
    "STELLARPhenotyper",
    "CellSighterPhenotyper",
    "ASTIRPhenotyper",
    "NimbusPhenotyper",
    "HITLEnsemblePhenotyper",
    "build_jaccard_connectivities",
    "build_knn_indices_and_distances",
    "build_umap_connectivities",
    "run_leiden",
    "run_minibatch_kmeans",
    "run_phenograph",
    "GateDefinition",
    "GatingHierarchyEngine",
    "compute_auto_threshold",
]
