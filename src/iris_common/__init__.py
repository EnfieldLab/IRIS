"""IRIS Common shared schema, AnnData I/O, types, logging, statistics, and studio utilities.

- ``anndata_io``: Scanpy/Squidpy-compatible AnnData conversions and ``.h5ad`` persistence
- ``schema``: canonical columns (``Image``, ``ObjectNumber``, ``Pos_X``, ``Pos_Y``, ``cell_type``), ``CANONICAL_CELLTYPE_PALETTE``, and alias lookup
- ``types``: ``MarkerPanel``, ``CellTypeRule``, ``CellTypePanel``, and ``BoundingBox`` dataclasses
- ``logging``: prefixed terminal logging (``iris_log``, ``log_info``, ``log_warn``, ``log_error``)
- ``engine``: sample-aware hypothesis testing, multiple-testing adjustment, and significance formatting
- ``widgets``: lazy-loaded Qt themes, ``SampleScopeBar``, and Figure Studio exporters
"""
from __future__ import annotations

import os
import sys
import threading
import types as _types

from ._win32_qt_dll_guard import (
    preload_windows_system32_icu,
    preload_windows_torch_runtime_dlls,
    sync_pytest_qt_api_env,
)


def _should_skip_import_isolation() -> bool:
    """Return True when iris_common should avoid throttling notebook or multithreaded hosts."""
    if os.environ.get("IRIS_ALLOW_MULTITHREAD") == "1":
        return True
    if "ipykernel" in sys.modules and os.environ.get("IRIS_SINGLE_THREAD") != "1":
        return True
    return False


def _configure_iris_common_env(*, respect_notebook_env: bool = False) -> None:
    """Set single-thread OpenMP, Numba workqueue, and Win32 DLL preload defaults."""
    if not (respect_notebook_env and _should_skip_import_isolation()):
        if sys.platform in ("darwin", "win32"):
            os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
            os.environ.setdefault("OMP_NUM_THREADS", "1")
            os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")
            os.environ.setdefault("NUMBA_NUM_THREADS", "1")
            nb_cfg = sys.modules.get("numba.core.config")
            if nb_cfg is not None:
                nb_par = sys.modules.get("numba.np.ufunc.parallel")
                if not bool(getattr(nb_par, "_is_initialized", False)):
                    reload_fn = getattr(nb_cfg, "reload_config", None)
                    if callable(reload_fn):
                        try:
                            reload_fn()
                        except RuntimeError:
                            pass
    preload_windows_system32_icu()
    if sys.platform == "win32":
        try:
            threading.stack_size(8 * 1024 * 1024)
        except (ValueError, RuntimeError):
            pass
        preload_windows_torch_runtime_dlls()


_configure_iris_common_env(respect_notebook_env=True)

from .anndata_io import (
    anndata_to_dataframe,
    dataframe_to_anndata,
    is_anndata,
    read_spatial_anndata,
    sanitize_df_for_h5ad,
    sync_dataframe_to_anndata,
    write_spatial_anndata,
)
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
    CANONICAL_CELLTYPE_PALETTE,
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


def install_umap_parametric_isolation_stub() -> None:
    """Prevent ``umap`` from eagerly importing ``tensorflow`` in-process alongside PyTorch."""
    if "umap.parametric_umap" in sys.modules or "tensorflow" in sys.modules:
        return
    stub = _types.ModuleType("umap.parametric_umap")

    class _DisabledParametricUMAP:
        def __init__(self, *args: object, **kwargs: object) -> None:
            raise ImportError(
                "umap.parametric_umap is disabled in-process to isolate TensorFlow from PyTorch."
            )

    def _disabled_load_parametric_umap(*args: object, **kwargs: object) -> object:
        raise ImportError(
            "umap.parametric_umap is disabled in-process to isolate TensorFlow from PyTorch."
        )

    stub.ParametricUMAP = _DisabledParametricUMAP  # type: ignore[attr-defined]
    stub.load_ParametricUMAP = _disabled_load_parametric_umap  # type: ignore[attr-defined]
    sys.modules["umap.parametric_umap"] = stub


if not _should_skip_import_isolation():
    install_umap_parametric_isolation_stub()

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "_configure_iris_common_env",
    "install_umap_parametric_isolation_stub",
    "preload_windows_system32_icu",
    "preload_windows_torch_runtime_dlls",
    "sync_pytest_qt_api_env",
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
    "CANONICAL_CELLTYPE_PALETTE",
    "COL_SAMPLE",
    "COL_CELL_ID",
    "COL_X",
    "COL_Y",
    "COL_CELL_TYPE",
    "find_sample_column",
    "resolve_marker_column",
    "ensure_canonical_dataframe",
    "is_anndata",
    "sanitize_df_for_h5ad",
    "anndata_to_dataframe",
    "dataframe_to_anndata",
    "sync_dataframe_to_anndata",
    "read_spatial_anndata",
    "write_spatial_anndata",
    "MarkerPanel",
    "CellTypeRule",
    "CellTypePanel",
    "BoundingBox",
]
