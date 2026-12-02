"""IRIS Common statistical analysis engine exports.

- ``run_group_comparison``: sample-aggregated pairwise and omnibus cohort comparisons
- ``adjust_p_values`` / ``format_significance``: multiple-testing correction and star/numeric formatting
- ``StatTestResult`` / ``ComparisonResultList``: structured results with tidy DataFrame serialization
"""
from __future__ import annotations

from .statistics import (
    VALID_CORRECTIONS,
    VALID_TESTS,
    ComparisonResultList,
    StatTestResult,
    adjust_p_values,
    format_significance,
    results_to_dataframe,
    run_group_comparison,
)

__all__ = [
    "StatTestResult",
    "ComparisonResultList",
    "VALID_TESTS",
    "VALID_CORRECTIONS",
    "adjust_p_values",
    "format_significance",
    "results_to_dataframe",
    "run_group_comparison",
]
