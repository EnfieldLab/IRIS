"""IRIS Common shared schema, types, logging, statistics, and studio utilities.

- ``schema``: canonical columns (``Image``, ``ObjectNumber``, ``Pos_X``, ``Pos_Y``, ``cell_type``) and alias lookup
- ``types``: ``MarkerPanel``, ``CellTypeRule``, ``CellTypePanel``, and ``BoundingBox`` dataclasses
- ``logging``: prefixed terminal logging (``iris_log``, ``log_info``, ``log_warn``, ``log_error``)
- ``engine``: sample-aware hypothesis testing, multiple-testing adjustment, and significance formatting
- ``widgets``: lazy-loaded Qt themes, ``SampleScopeBar``, and Figure Studio exporters
"""
from __future__ import annotations

from .logging import (
    ALLOWED_MODULES,
    VALID_VERBOSITY_LEVELS,
    format_iris_log,
    get_log_file,
    get_log_verbosity,
    iris_log,
    log_error,
    log_info,
    log_warn,
    resolve_iris_module,
    set_log_file,
    set_log_verbosity,
)
from .schema import (
    COL_CELL_ID,
    COL_CELL_TYPE,
    COL_SAMPLE,
    COL_X,
    COL_Y,
    ensure_canonical_dataframe,
    find_sample_column,
    resolve_marker_column,
)
from .types import BoundingBox, CellTypePanel, CellTypeRule, MarkerPanel

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "ALLOWED_MODULES",
    "VALID_VERBOSITY_LEVELS",
    "resolve_iris_module",
    "format_iris_log",
    "set_log_verbosity",
    "get_log_verbosity",
    "set_log_file",
    "get_log_file",
    "iris_log",
    "log_info",
    "log_warn",
    "log_error",
    "COL_SAMPLE",
    "COL_CELL_ID",
    "COL_X",
    "COL_Y",
    "COL_CELL_TYPE",
    "find_sample_column",
    "resolve_marker_column",
    "ensure_canonical_dataframe",
    "MarkerPanel",
    "CellTypeRule",
    "CellTypePanel",
    "BoundingBox",
]
