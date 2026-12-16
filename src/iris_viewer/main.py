"""CLI entry point and headless diagnostics for the IRIS spatial-omics viewer.

- Configures cross-platform OpenMP, TensorFlow/Keras, UTF-8 streams, Qt binding, and caches
- Provides headless ``iris info``, ``iris inspect``, ``iris analyze``,
  ``iris setup-segmentation``, ``iris verify-ground-truth``, and
  ``iris install-shortcut`` commands without importing Qt or napari
- Launches the napari desktop viewer and applies CLI workspace/logging startup flags
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import importlib.metadata
import importlib.util
import json
import math
import multiprocessing
import os
import platform
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, TextIO, Tuple

from iris_common import preload_windows_system32_icu
from iris_common.logging import (
    VALID_VERBOSITY_LEVELS,
    get_log_file,
    get_log_verbosity,
    log_error,
    log_warn,
    set_log_file,
    set_log_verbosity,
)
from iris_viewer import __version__

_TIFF_SUFFIXES: Tuple[str, ...] = (
    ".ome.tiff",
    ".ome.tif",
    ".qptiff",
    ".tiff",
    ".tif",
    ".svs",
    ".btf",
)
_TABLE_SUFFIXES: Tuple[str, ...] = (".csv", ".tsv", ".xlsx", ".xls", ".xlsm", ".parquet")
_VALUE_OPTIONS = frozenset(
    {
        "--verbosity",
        "--log-file",
        "--image-dir",
        "--sample",
        "--mask",
        "--mask-dir",
        "--annotation",
        "--marker-colors",
        "--celltype-colors",
        "--scale",
        "--device",
        "--inspect",
    }
)


def _setenv(var: str, default: Path) -> None:
    """Set an environment variable default and create its directory if missing."""
    if var not in os.environ:
        default.mkdir(parents=True, exist_ok=True)
        os.environ[var] = str(default)


def _configure_runtime_env() -> None:
    """Configure Qt, OpenMP, UTF-8 streams, and model-cache paths before launch."""
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except Exception:
                pass

    if sys.platform in ("darwin", "win32"):
        for env_key, env_val in (
            ("KMP_DUPLICATE_LIB_OK", "TRUE"),
            ("OMP_NUM_THREADS", "1"),
            ("MKL_NUM_THREADS", "1"),
            ("OPENBLAS_NUM_THREADS", "1"),
            ("VECLIB_MAXIMUM_THREADS", "1"),
            ("NUMEXPR_NUM_THREADS", "1"),
            ("NUMBA_THREADING_LAYER", "workqueue"),
            ("NUMBA_NUM_THREADS", "1"),
        ):
            os.environ.setdefault(env_key, env_val)

    if sys.platform == "win32":
        try:
            threading.stack_size(8 * 1024 * 1024)
        except (ValueError, RuntimeError):
            pass
        conda_lib_bin = Path(sys.executable).parent / "Library" / "bin"
        if conda_lib_bin.is_dir():
            lib_bin_str = str(conda_lib_bin)
            add_dll_fn = getattr(os, "add_dll_directory", None)
            if callable(add_dll_fn):
                try:
                    add_dll_fn(lib_bin_str)
                except OSError:
                    pass
            cur_path = os.environ.get("PATH", "")
            if lib_bin_str.lower() not in cur_path.lower():
                os.environ["PATH"] = (
                    f"{lib_bin_str}{os.pathsep}{cur_path}" if cur_path else lib_bin_str
                )

    if "matplotlib.pyplot" not in sys.modules:
        os.environ.setdefault("MPLBACKEND", "Agg")

    os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

    preload_windows_system32_icu()

    if "QT_API" not in os.environ:
        detected_qt = "pyqt6"
        for mod_name, api_name in (
            ("PyQt6", "pyqt6"),
            ("PySide6", "pyside6"),
            ("PyQt5", "pyqt5"),
            ("PySide2", "pyside2"),
        ):
            try:
                if importlib.util.find_spec(mod_name) is not None:
                    detected_qt = api_name
                    break
            except Exception:
                continue
        os.environ["QT_API"] = detected_qt

    iris_data_dir = os.environ.get("IRIS_DATA_DIR", "").strip()
    if iris_data_dir:
        user_cache_dir = Path(iris_data_dir).expanduser()
        has_iris_data_dir = True
    elif sys.platform == "win32" and os.environ.get("LOCALAPPDATA"):
        user_cache_dir = Path(os.environ["LOCALAPPDATA"]) / "iris"
        has_iris_data_dir = False
    else:
        user_cache_dir = Path.home() / ".cache" / "iris"
        has_iris_data_dir = False

    pkg_data_dir = Path(__file__).parent / "data"
    bioimageio_dir = (
        pkg_data_dir / "bioimageio"
        if (pkg_data_dir / "bioimageio").exists()
        else user_cache_dir / "bioimageio"
    )

    _setenv("CELLPOSE_LOCAL_MODELS_PATH", user_cache_dir / "cellpose")
    _setenv("INSTANSEG_MODEL_PATH", user_cache_dir / "instanseg_models")
    _setenv("INSTANSEG_BIOIMAGEIO_PATH", bioimageio_dir)
    _setenv("TORCH_HOME", user_cache_dir / "torch")
    _setenv("HF_HOME", user_cache_dir / "huggingface")

    if has_iris_data_dir and (
        "KERAS_HOME" not in os.environ or not os.environ["KERAS_HOME"].strip()
    ):
        keras_dir = user_cache_dir / "keras"
        try:
            keras_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        os.environ["KERAS_HOME"] = str(keras_dir)


def _cli_write(text: str, *, stream: Optional[TextIO] = None) -> None:
    """Write a line to stdout or stderr without invoking bare ``print()``."""
    target = sys.stdout if stream is None else stream
    if target is None:
        return
    line = f"{text}\n"
    try:
        target.write(line)
    except UnicodeEncodeError:
        enc = getattr(target, "encoding", None) or "ascii"
        try:
            safe = line.encode(enc, errors="replace").decode(enc, errors="replace")
        except LookupError:
            safe = line.encode("ascii", errors="replace").decode("ascii")
        target.write(safe)
    flush_fn = getattr(target, "flush", None)
    if callable(flush_fn):
        flush_fn()


def _detect_total_ram_gb() -> Optional[float]:
    """Return total physical RAM in GiB via psutil, Windows API, or POSIX sysconf."""
    try:
        if sys.modules.get("psutil", object()) is not None:
            import psutil  # type: ignore[import-untyped]

            total = float(psutil.virtual_memory().total)
            if total > 0:
                return total / float(1024**3)
    except Exception:
        pass
    try:
        if sys.platform == "win32":

            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
                return float(stat.ullTotalPhys) / float(1024**3)
        elif hasattr(os, "sysconf"):
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                return float(pages * page_size) / float(1024**3)
    except Exception:
        pass
    return None


def _probe_optional_package(
    module_names: Sequence[str],
    dist_names: Sequence[str],
) -> Tuple[bool, Optional[str]]:
    """Inspect package availability and version without importing GUI/heavy modules."""
    if module_names and all(
        mod in sys.modules and sys.modules[mod] is None for mod in module_names
    ):
        return False, None

    found = False
    for mod in module_names:
        if mod in sys.modules and sys.modules[mod] is not None:
            found = True
            break
        if mod in sys.modules and sys.modules[mod] is None:
            continue
        try:
            if importlib.util.find_spec(mod) is not None:
                found = True
                break
        except Exception:
            continue

    version_str: Optional[str] = None
    for dist in dist_names:
        try:
            version_str = importlib.metadata.version(dist)
            break
        except importlib.metadata.PackageNotFoundError:
            continue
        except Exception:
            continue

    if not found and version_str is None:
        return False, None
    return True, version_str


def collect_runtime_info() -> Dict[str, Any]:
    """Collect headless runtime, hardware, PyTorch, package, and cache diagnostics."""
    _configure_runtime_env()

    os_name = {
        "darwin": "macOS",
        "win32": "Windows",
        "linux": "Linux",
    }.get(sys.platform, platform.system() or sys.platform)

    torch_info: Dict[str, Any] = {
        "available": False,
        "version": None,
        "cuda_available": False,
        "cuda_device_name": "",
        "mps_available": False,
    }
    if not ("torch" in sys.modules and sys.modules["torch"] is None):
        try:
            import torch

            cuda_avail = bool(torch.cuda.is_available())
            cuda_name = ""
            if cuda_avail:
                try:
                    cuda_name = str(torch.cuda.get_device_name(0) or "")
                except Exception:
                    cuda_name = ""
            mps_mod = getattr(getattr(torch, "backends", None), "mps", None)
            mps_avail = bool(mps_mod is not None and mps_mod.is_available())
            torch_info = {
                "available": True,
                "version": str(getattr(torch, "__version__", "") or "unknown"),
                "cuda_available": cuda_avail,
                "cuda_device_name": cuda_name,
                "mps_available": mps_avail,
            }
        except Exception:
            pass

    package_specs = (
        ("napari", ("napari",), ("napari",)),
        ("cellpose", ("cellpose",), ("cellpose",)),
        ("stardist", ("stardist",), ("stardist",)),
        ("instanseg", ("instanseg",), ("instanseg-torch", "instanseg")),
        ("tensorflow", ("tensorflow",), ("tensorflow",)),
        ("keras", ("keras",), ("keras",)),
        ("cellsam", ("cellSAM", "cellsam"), ("cellSAM", "cellsam")),
        ("astir", ("astir",), ("astir",)),
        ("torch_geometric (stellar)", ("torch_geometric",), ("torch_geometric", "torch-geometric")),
        ("nimbus_inference", ("nimbus_inference",), ("nimbus-inference", "nimbus_inference")),
    )
    packages: Dict[str, Tuple[bool, Optional[str]]] = {}
    for label, mod_names, dist_names in package_specs:
        packages[label] = _probe_optional_package(mod_names, dist_names)

    segmentation_backends: Dict[str, Any] = {}
    try:
        from iris_viewer.engine.segmentation import diagnose_segmentation_backends

        diag = diagnose_segmentation_backends()
        if isinstance(diag, dict):
            segmentation_backends = diag
    except Exception:
        segmentation_backends = {}

    cache_dirs = {
        "CELLPOSE_LOCAL_MODELS_PATH": os.environ.get("CELLPOSE_LOCAL_MODELS_PATH", ""),
        "INSTANSEG_MODEL_PATH": os.environ.get("INSTANSEG_MODEL_PATH", ""),
        "INSTANSEG_BIOIMAGEIO_PATH": os.environ.get("INSTANSEG_BIOIMAGEIO_PATH", ""),
        "TORCH_HOME": os.environ.get("TORCH_HOME", ""),
        "HF_HOME": os.environ.get("HF_HOME", ""),
        "KERAS_HOME": os.environ.get("KERAS_HOME", "").strip()
        or str(Path.home() / ".keras"),
    }
    if os.environ.get("IRIS_DATA_DIR", "").strip():
        cache_dirs["IRIS_DATA_DIR"] = os.environ["IRIS_DATA_DIR"]

    return {
        "version": __version__,
        "os_name": os_name,
        "os_release": platform.release(),
        "arch": platform.machine() or "unknown",
        "python_version": platform.python_version(),
        "cpu_cores": os.cpu_count(),
        "ram_gb": _detect_total_ram_gb(),
        "torch": torch_info,
        "packages": packages,
        "segmentation_backends": segmentation_backends,
        "cache_dirs": cache_dirs,
        "qt_api": os.environ.get("QT_API", ""),
        "compute_device": os.environ.get("IRIS_COMPUTE_DEVICE", "auto"),
        "log_verbosity": get_log_verbosity(),
        "log_file": get_log_file(),
    }


_SEGMENTATION_SUITE_KEYS: Tuple[str, ...] = ("cellpose", "instanseg", "stardist")
_DEFAULT_BACKEND_INSTALL_HINTS: Dict[str, str] = {
    "cellpose": 'pip install -e ".[cellpose]"',
    "instanseg": 'pip install -e ".[instanseg]"',
    "stardist": 'pip install -e ".[stardist]"',
}


def _ordered_segmentation_keys(
    mapping: Dict[str, Any], requested: Optional[Sequence[str]] = None
) -> List[str]:
    """Return segmentation backend keys in canonical or requested order."""
    if requested:
        return [str(k) for k in requested]
    keys = [k for k in _SEGMENTATION_SUITE_KEYS if k in mapping]
    for k in mapping:
        if k not in keys:
            keys.append(str(k))
    return keys


def _format_backend_readiness_text(key: str, entry: Dict[str, Any]) -> Tuple[str, str]:
    """Return ``(display_name, status_summary)`` for a segmentation diagnostics entry."""
    disp_name = str(entry.get("name") or key)
    if entry.get("available"):
        ver = entry.get("version")
        ver_txt = f"installed ({ver})" if ver else "installed"
        default_model = str(entry.get("default_model") or "default")
        weight_txt = "weights cached" if entry.get("weights_cached") else "auto-download on run"
        return disp_name, f"{ver_txt} | default={default_model} ({weight_txt})"
    hint = str(entry.get("install_hint") or _DEFAULT_BACKEND_INSTALL_HINTS.get(key, "")).strip()
    status_txt = f"not installed | {hint}" if hint else "not installed"
    return disp_name, status_txt


def _write_backend_notes(entry: Dict[str, Any]) -> None:
    """Emit any diagnostic notes attached to a segmentation backend entry."""
    notes = entry.get("notes") or []
    if isinstance(notes, (list, tuple)):
        for note in notes:
            note_txt = str(note).strip()
            if note_txt:
                _cli_write(f"    note: {note_txt}")


def _run_iris_info(*, use_json: bool = False) -> int:
    """Print headless runtime, compute, package, and cache diagnostics and return 0."""
    real_stdout = sys.stdout
    with (
        contextlib.redirect_stdout(sys.stderr)
        if use_json
        else contextlib.nullcontext()
    ):
        info = collect_runtime_info()
    if use_json:
        _cli_write(json.dumps(info, indent=2, default=str), stream=real_stdout)
        return 0

    ram_gb = info["ram_gb"]
    ram_txt = f"{ram_gb:.1f} GB" if ram_gb is not None else "Unknown"
    cpu_txt = str(info["cpu_cores"]) if info["cpu_cores"] is not None else "Unknown"

    _cli_write(f"IRIS {info['version']} Runtime Info")
    _cli_write(
        f"System: {info['os_name']} {info['os_release']} ({info['arch']}) | "
        f"Python {info['python_version']}"
    )
    _cli_write(f"Hardware: {cpu_txt} CPU cores | RAM {ram_txt}")

    t_info = info["torch"]
    if t_info["available"]:
        cuda_txt = (
            f"available ({t_info['cuda_device_name'] or 'GPU'})"
            if t_info["cuda_available"]
            else "unavailable"
        )
        mps_txt = "available" if t_info["mps_available"] else "unavailable"
        _cli_write(
            f"PyTorch: {t_info['version']} | CUDA: {cuda_txt} | MPS: {mps_txt} | "
            f"Device Pref: {info['compute_device']}"
        )
    else:
        _cli_write(f"PyTorch: not installed | Device Pref: {info['compute_device']}")

    log_file_txt = str(info["log_file"]) if info["log_file"] is not None else "none"
    _cli_write(
        f"Runtime: QT_API={info['qt_api']} | Log Verbosity={info['log_verbosity']} | "
        f"Log File={log_file_txt}"
    )

    _cli_write("Optional Packages:")
    for pkg_label, (avail, ver) in info["packages"].items():
        if avail:
            status = f"installed ({ver})" if ver else "installed"
        else:
            status = "not installed"
        _cli_write(f"  - {pkg_label}: {status}")

    seg_backends = info.get("segmentation_backends") or {}
    _cli_write("Segmentation Suite (Cellpose / InstanSeg / StarDist):")
    if isinstance(seg_backends, dict) and seg_backends:
        for key in _ordered_segmentation_keys(seg_backends):
            entry = seg_backends.get(key)
            if not isinstance(entry, dict):
                continue
            disp_name, status_txt = _format_backend_readiness_text(key, entry)
            _cli_write(f"  - {disp_name}: {status_txt}")
            _write_backend_notes(entry)
    else:
        _cli_write("  - diagnostics unavailable")

    _cli_write("Cache Directories:")
    for env_key, dir_val in info["cache_dirs"].items():
        _cli_write(f"  - {env_key}: {dir_val}")

    return 0


def _detect_phenotype_columns(df: Any, markers: Sequence[str]) -> List[str]:
    """Identify candidate categorical phenotype columns in a normalized table."""
    import pandas as pd

    from iris_viewer.io.data_adapter import (
        _CELLTYPE_ALIASES,
        _COORD_X_ALIASES,
        _COORD_Y_ALIASES,
        _ID_ALIASES,
        _MORPH_COLS,
        _SAMPLE_ALIASES,
    )

    excluded_exact = (
        _COORD_X_ALIASES
        | _COORD_Y_ALIASES
        | _ID_ALIASES
        | _SAMPLE_ALIASES
        | _MORPH_COLS
        | {"dna_amount", "integrated_dna", "unnamed: 0", "index", "annotated_region"}
    )
    excluded_tokens = (
        "_confidence",
        "_prob",
        "_probability",
        "_nimbus_positivity",
        "nimbus_pos_",
        "_mean",
        "_median",
        "_min",
        "_max",
        "_sum",
        "_nuc_",
        "_cyto_",
        "_mem_",
        "_nc_ratio",
    )
    priority_cols = (
        "cell_type",
        "Verified_CellType",
        "CellType",
        "GROUP",
        "Phenotype",
        "Label",
        "HITLEnsemble",
        "HITLEnsemble_OpenWorld",
        "HITLEnsemble_PriorOnly",
        "MAPS",
        "STELLAR",
        "ASTIR",
        "Nimbus",
        "Manual_Gate",
        "Cellular_Neighborhood",
    )
    marker_lower = {str(m).strip().lower() for m in markers}
    candidates: List[str] = []
    for col in df.columns:
        col_str = str(col)
        cl = col_str.strip().lower()
        if cl in excluded_exact or cl in marker_lower or cl.startswith("unnamed"):
            continue
        if cl in {"cellular_neighborhood", "manual_gate", "verified_celltype", "cell_type", "group"}:
            candidates.append(col_str)
            continue
        if any(tok in cl for tok in excluded_tokens):
            continue
        series = df[col]
        if pd.api.types.is_bool_dtype(series) or pd.api.types.is_float_dtype(series):
            continue
        if pd.api.types.is_integer_dtype(series):
            if cl in _CELLTYPE_ALIASES or "celltype" in cl or "cluster" in cl or "niche" in cl:
                candidates.append(col_str)
            continue
        candidates.append(col_str)

    def _rank(col_name: str, idx: int) -> Tuple[int, int]:
        cl = col_name.lower()
        for p_idx, p_name in enumerate(priority_cols):
            if cl == p_name.lower():
                return (0, p_idx)
        if cl.startswith("hitlensemble") or cl.startswith("hitl_ensemble"):
            return (1, idx)
        if any(cl.startswith(p) for p in ("maps", "stellar", "astir", "nimbus")):
            return (2, idx)
        if cl in _CELLTYPE_ALIASES or "celltype" in cl or "phenotype" in cl:
            return (3, idx)
        return (4, idx)

    ranked = sorted(enumerate(candidates), key=lambda item: _rank(item[1], item[0]))
    return [col_name for _, col_name in ranked]


def _format_preview_list(items: Sequence[str], *, max_items: int = 20) -> str:
    """Format a bounded comma-separated list for CLI inspection summaries."""
    if not items:
        return "none"
    if len(items) <= max_items:
        return ", ".join(items)
    shown = ", ".join(items[:max_items])
    return f"{shown}, ... (+{len(items) - max_items} more)"


def _inspect_table_target(target_path: Path, *, use_json: bool = False) -> int:
    """Inspect a CSV/TSV/XLSX/Parquet spatial table via ``IrisDataAdapter``."""
    import pandas as pd

    from iris_viewer.io.data_adapter import _NULL_STRINGS, IrisDataAdapter

    real_stdout = sys.stdout
    suffix = target_path.suffix.lower()
    with (
        contextlib.redirect_stdout(sys.stderr)
        if use_json
        else contextlib.nullcontext()
    ):
        try:
            try:
                adapter = IrisDataAdapter.from_file(target_path)
            except ValueError as exc:
                if "Unsupported file format" in str(exc) and suffix == ".tsv":
                    adapter = IrisDataAdapter(pd.read_csv(target_path, sep="\t"))
                elif "Unsupported file format" in str(exc) and suffix == ".parquet":
                    adapter = IrisDataAdapter(pd.read_parquet(target_path))
                else:
                    raise
        except Exception as exc:
            _cli_write(f"Error: Failed to parse table '{target_path}': {exc}", stream=sys.stderr)
            return 1

        df = adapter.normalised
        n_cells = len(df)
        if "Image" in df.columns:
            samples = [
                s
                for s in df["Image"].dropna().astype(str).str.strip().unique().tolist()
                if s and s.lower() not in _NULL_STRINGS
            ]
        else:
            samples = []

        markers = [str(m) for m in (adapter.markers or [])]
        pheno_cols = _detect_phenotype_columns(df, markers)
        top_counts: Dict[str, int] = {}
        if pheno_cols:
            primary_col = pheno_cols[0]
            raw_vals = df[primary_col].where(df[primary_col].notna(), "").astype(str).str.strip()
            clean_vals = raw_vals[~raw_vals.str.lower().isin(_NULL_STRINGS)]
            top_counts = {str(k): int(v) for k, v in clean_vals.value_counts().head(10).items()}

    if use_json:
        payload = {
            "target": str(target_path),
            "format": f"{suffix.lstrip('.').upper()} table",
            "cells": int(n_cells),
            "samples": samples,
            "markers": markers,
            "phenotype_columns": pheno_cols,
            "top_cell_types": top_counts,
        }
        _cli_write(json.dumps(payload, indent=2, default=str), stream=real_stdout)
        return 0

    _cli_write(f"Target: {target_path}")
    _cli_write(f"Format: {suffix.lstrip('.').upper()} table")
    _cli_write(f"Cells: {n_cells:,}")
    _cli_write(f"Samples ({len(samples)}): {_format_preview_list(samples)}")
    _cli_write(f"Markers ({len(markers)}): {_format_preview_list(markers)}")
    _cli_write(f"Phenotype Columns ({len(pheno_cols)}): {_format_preview_list(pheno_cols)}")

    if pheno_cols:
        primary_col = pheno_cols[0]
        _cli_write(f"Top Cell Types ({primary_col}):")
        if not top_counts:
            _cli_write("  - none")
        else:
            for label, cnt in top_counts.items():
                _cli_write(f"  - {label}: {int(cnt):,}")
    return 0


def _inspect_h5ad_target(target_path: Path, *, use_json: bool = False) -> int:
    """Inspect a Scanpy/Squidpy-compatible ``.h5ad`` AnnData file headlessly."""
    import scipy.sparse as sp

    from iris_common.anndata_io import read_spatial_anndata
    from iris_common.schema import find_sample_column
    from iris_viewer.io.data_adapter import _NULL_STRINGS

    real_stdout = sys.stdout
    with (
        contextlib.redirect_stdout(sys.stderr)
        if use_json
        else contextlib.nullcontext()
    ):
        try:
            adata = read_spatial_anndata(target_path)
        except Exception as exc:
            _cli_write(f"Error: Failed to parse H5AD '{target_path}': {exc}", stream=sys.stderr)
            return 1

        obs = adata.obs
        n_cells = int(adata.n_obs)
        var_names = [str(v) for v in adata.var_names]
        obs_cols = [str(c) for c in obs.columns]
        obsm_keys = [str(k) for k in adata.obsm.keys()] if hasattr(adata, "obsm") else []
        layer_keys = [str(k) for k in adata.layers.keys()] if hasattr(adata, "layers") else []
        uns_keys = [str(k) for k in adata.uns.keys()] if hasattr(adata, "uns") else []

        if adata.X is None:
            matrix_desc = "none"
        elif sp.issparse(adata.X):
            matrix_desc = f"sparse ({type(adata.X).__name__}, nnz={int(adata.X.nnz):,})"
        else:
            matrix_desc = f"dense ({getattr(adata.X, 'dtype', 'unknown')})"

        s_col = find_sample_column(obs)
        if s_col and s_col in obs.columns:
            samples = [
                s
                for s in obs[s_col].dropna().astype(str).str.strip().unique().tolist()
                if s and s.lower() not in _NULL_STRINGS
            ]
        else:
            samples = []

        pheno_cols = _detect_phenotype_columns(obs, var_names)
        iris_meta = adata.uns.get("iris") if hasattr(adata, "uns") else None
        top_counts: Dict[str, int] = {}
        if pheno_cols:
            primary_col = pheno_cols[0]
            raw_vals = obs[primary_col].where(obs[primary_col].notna(), "").astype(str).str.strip()
            clean_vals = raw_vals[~raw_vals.str.lower().isin(_NULL_STRINGS)]
            top_counts = {str(k): int(v) for k, v in clean_vals.value_counts().head(10).items()}

    if use_json:
        payload: Dict[str, Any] = {
            "target": str(target_path),
            "format": "H5AD (AnnData)",
            "cells": n_cells,
            "features": var_names,
            "matrix_x": matrix_desc,
            "samples": samples,
            "obs_columns": obs_cols,
            "obsm_keys": obsm_keys,
            "layers": layer_keys,
            "uns_keys": uns_keys,
            "phenotype_columns": pheno_cols,
            "top_cell_types": top_counts,
        }
        if isinstance(iris_meta, dict):
            payload["iris_metadata"] = {
                "modality": iris_meta.get("modality"),
                "scale_factor": iris_meta.get("scale_factor"),
                "scale_calibrated": bool(iris_meta.get("scale_calibrated", False)),
            }
        _cli_write(json.dumps(payload, indent=2, default=str), stream=real_stdout)
        return 0

    _cli_write(f"Target: {target_path}")
    _cli_write("Format: H5AD (AnnData)")
    _cli_write(f"Cells: {n_cells:,}")
    _cli_write(f"Features ({len(var_names)}): {_format_preview_list(var_names)}")
    _cli_write(f"Matrix X: {matrix_desc}")
    _cli_write(f"Samples ({len(samples)}): {_format_preview_list(samples)}")
    _cli_write(f"Obs Columns ({len(obs_cols)}): {_format_preview_list(obs_cols)}")
    _cli_write(f"Obsm Keys ({len(obsm_keys)}): {_format_preview_list(obsm_keys)}")
    _cli_write(f"Layers ({len(layer_keys)}): {_format_preview_list(layer_keys)}")
    _cli_write(f"Uns Keys ({len(uns_keys)}): {_format_preview_list(uns_keys)}")
    _cli_write(f"Phenotype Columns ({len(pheno_cols)}): {_format_preview_list(pheno_cols)}")

    if isinstance(iris_meta, dict):
        modality = iris_meta.get("modality")
        px_size = iris_meta.get("scale_factor")
        calibrated = iris_meta.get("scale_calibrated")
        if modality:
            _cli_write(f"Modality: {modality}")
        if px_size is not None:
            cal_txt = f"{float(px_size):.4g} um/px" if calibrated else f"uncalibrated ({px_size})"
            _cli_write(f"Pixel Size: {cal_txt}")

    if pheno_cols:
        primary_col = pheno_cols[0]
        _cli_write(f"Top Cell Types ({primary_col}):")
        if not top_counts:
            _cli_write("  - none")
        else:
            for label, cnt in top_counts.items():
                _cli_write(f"  - {label}: {int(cnt):,}")
    return 0


def _find_direct_companion_masks(image_path: Path, sample_stem: str) -> List[Path]:
    """Return companion mask paths directly alongside *image_path*."""
    found: List[Path] = []
    seen: set[Path] = set()
    stems = [sample_stem]
    raw_stem = image_path.stem
    if raw_stem and raw_stem not in stems:
        stems.append(raw_stem)
    for stem in stems:
        for sfx in (
            "_mask.tiff",
            "_mask.tif",
            "_segmentation_mask.tiff",
            "_segmentation_mask.tif",
        ):
            cand = image_path.with_name(f"{stem}{sfx}")
            if cand.is_file():
                try:
                    resolved = cand.resolve()
                except OSError:
                    resolved = cand
                if resolved not in seen:
                    seen.add(resolved)
                    found.append(cand)
    return found


def _format_companion_mask_labels(
    saved_entry: Optional[Dict[str, Path]],
    image_path: Path,
    sample_stem: str,
) -> List[str]:
    """Build deduplicated companion and saved-pipeline mask labels for a sample."""
    labels: List[str] = []
    seen_paths: set[Path] = set()

    if saved_entry:
        for label, mpath in saved_entry.items():
            path_obj = Path(mpath)
            try:
                resolved = path_obj.resolve()
            except OSError:
                resolved = path_obj
            if resolved in seen_paths:
                continue
            seen_paths.add(resolved)
            display = path_obj.name if label == "Saved Mask" else str(label)
            if display not in labels:
                labels.append(display)

    for cand in _find_direct_companion_masks(image_path, sample_stem):
        try:
            resolved = cand.resolve()
        except OSError:
            resolved = cand
        if resolved in seen_paths:
            continue
        seen_paths.add(resolved)
        if cand.name not in labels:
            labels.append(cand.name)

    return labels


def _inspect_directory_target(target_path: Path, *, use_json: bool = False) -> int:
    """Inspect a cohort/image directory using headless sample and mask discovery."""
    from iris_viewer.io.loaders import (
        _probe_tiff_shape_and_channels,
        discover_sample_sources,
        probe_panel_metadata,
    )
    from iris_viewer.io.mask_store import discover_saved_masks_in_directory

    real_stdout = sys.stdout
    with (
        contextlib.redirect_stdout(sys.stderr)
        if use_json
        else contextlib.nullcontext()
    ):
        sources = discover_sample_sources(target_path)
        if not sources:
            _cli_write(
                f"Error: No supported TIFF/QPTIFF samples found in directory: {target_path}",
                stream=sys.stderr,
            )
            return 1

        sample_names = list(sources.keys())
        saved_masks = discover_saved_masks_in_directory(target_path, sample_names=sample_names)
        sample_entries: List[Dict[str, Any]] = []
        for sample_name in sample_names:
            src = sources[sample_name]
            inspect_path = (
                src.channel_paths[0]
                if (src.channel_paths and not src.is_standardized)
                else src.primary_path
            )
            probed = _probe_tiff_shape_and_channels(inspect_path)
            meta = probe_panel_metadata(src, directory=target_path)
            n_ch = int(meta.get("num_channels") or (len(src.channel_paths) if src.channel_paths else 1))
            ch_names = [str(c) for c in (meta.get("channel_names") or [])]
            px_um = meta.get("pixel_size_um")
            hw = probed[1] if probed is not None else None
            mask_labels = _format_companion_mask_labels(
                saved_masks.get(sample_name),
                src.primary_path,
                sample_name,
            )
            sample_entries.append(
                {
                    "sample": sample_name,
                    "shape": [n_ch, int(hw[0]), int(hw[1])] if hw is not None else None,
                    "num_channels": n_ch,
                    "channel_names": ch_names,
                    "pixel_size_um": float(px_um) if px_um else None,
                    "companion_masks": mask_labels,
                }
            )

    if use_json:
        payload = {
            "target": str(target_path),
            "format": "directory",
            "samples": sample_entries,
        }
        _cli_write(json.dumps(payload, indent=2, default=str), stream=real_stdout)
        return 0

    _cli_write(f"Target: {target_path}")
    _cli_write(f"Samples ({len(sample_names)}): {_format_preview_list(sample_names)}")

    for entry in sample_entries:
        sample_name = entry["sample"]
        n_ch = entry["num_channels"]
        hw = entry["shape"][1:] if entry["shape"] is not None else None
        shape_txt = f"{n_ch} x {hw[0]} x {hw[1]}" if hw is not None else f"{n_ch} ch (unknown HxW)"
        mask_labels = entry["companion_masks"]
        mask_txt = f"yes ({', '.join(mask_labels)})" if mask_labels else "no"
        ch_names = entry["channel_names"]
        ch_txt = _format_preview_list(ch_names, max_items=12) if ch_names else "unnamed"
        px_um = entry["pixel_size_um"]
        px_txt = f" | {float(px_um):.4g} um/px" if px_um else ""
        _cli_write(
            f"  - {sample_name}: shape={shape_txt} | channels={n_ch} ({ch_txt}){px_txt} | "
            f"companion_mask={mask_txt}"
        )

    return 0


def _inspect_tiff_target(target_path: Path, *, use_json: bool = False) -> int:
    """Inspect a single TIFF, OME-TIFF, SVS, or QPTIFF image file."""
    from iris_viewer.io.loaders import (
        _probe_tiff_shape_and_channels,
        _strip_image_suffix,
        probe_panel_metadata,
    )
    from iris_viewer.io.mask_store import discover_saved_masks_in_directory

    real_stdout = sys.stdout
    with (
        contextlib.redirect_stdout(sys.stderr)
        if use_json
        else contextlib.nullcontext()
    ):
        probed = _probe_tiff_shape_and_channels(target_path)
        if probed is None:
            _cli_write(
                f"Error: Invalid or unreadable TIFF/QPTIFF file: {target_path}",
                stream=sys.stderr,
            )
            return 1

        n_ch, (height, width) = probed
        meta = probe_panel_metadata(target_path, directory=None, scan_directory=False)
        sample_stem = _strip_image_suffix(target_path.name)
        saved_masks = discover_saved_masks_in_directory(
            target_path.parent, sample_names=[sample_stem]
        )

        mask_labels = _format_companion_mask_labels(
            saved_masks.get(sample_stem),
            target_path,
            sample_stem,
        )

        ch_names = [str(c) for c in (meta.get("channel_names") or [])]
        px_um = meta.get("pixel_size_um")
        num_ch = int(meta.get("num_channels") or n_ch)

    if use_json:
        payload = {
            "target": str(target_path),
            "format": "TIFF",
            "sample": sample_stem,
            "shape": [num_ch, int(height), int(width)],
            "num_channels": num_ch,
            "channel_names": ch_names,
            "pixel_size_um": float(px_um) if px_um else None,
            "is_rgb": bool(meta.get("is_rgb", False)),
            "companion_masks": mask_labels,
        }
        _cli_write(json.dumps(payload, indent=2, default=str), stream=real_stdout)
        return 0

    _cli_write(f"Target: {target_path}")
    _cli_write(f"Sample: {sample_stem}")
    _cli_write(f"Shape: {num_ch} x {height} x {width} (C x H x W)")
    _cli_write(
        f"Channels ({num_ch}): {_format_preview_list(ch_names) if ch_names else 'unnamed'}"
    )
    _cli_write(f"Pixel Size: {float(px_um):.4g} um/px" if px_um else "Pixel Size: uncalibrated")
    _cli_write(
        f"Companion Mask: {'yes (' + ', '.join(mask_labels) + ')' if mask_labels else 'no'}"
    )
    return 0


def _run_iris_inspect(target: Optional[str], *, use_json: bool = False) -> int:
    """Inspect a dataset directory, TIFF/QPTIFF image, or tabular annotation file."""
    if not target or not str(target).strip():
        _cli_write("Error: Missing target path for inspect.", stream=sys.stderr)
        return 1

    target_path = Path(str(target).strip()).expanduser()
    if not target_path.exists():
        _cli_write(f"Error: Path does not exist: {target_path}", stream=sys.stderr)
        return 1

    if target_path.is_dir():
        return _inspect_directory_target(target_path, use_json=use_json)

    if target_path.is_file():
        lower = target_path.name.lower()
        suffix = target_path.suffix.lower()
        if suffix == ".h5ad":
            return _inspect_h5ad_target(target_path, use_json=use_json)
        if suffix in _TABLE_SUFFIXES:
            return _inspect_table_target(target_path, use_json=use_json)
        if lower.endswith(_TIFF_SUFFIXES):
            return _inspect_tiff_target(target_path, use_json=use_json)
        _cli_write(
            f"Error: Unsupported file type for inspect: {target_path}",
            stream=sys.stderr,
        )
        return 1

    _cli_write(f"Error: Invalid target path: {target_path}", stream=sys.stderr)
    return 1


def _normalize_cli_argv(raw_argv: Sequence[str]) -> List[str]:
    """Translate ``info`` and ``inspect`` subcommands into flag options cleanly."""
    normalized: List[str] = []
    expect_value = False
    subcommand_done = False

    for token in raw_argv:
        if subcommand_done:
            normalized.append(token)
            continue
        if token == "--":
            normalized.append(token)
            subcommand_done = True
            continue
        if expect_value:
            normalized.append(token)
            expect_value = False
            continue
        if token in _VALUE_OPTIONS:
            normalized.append(token)
            expect_value = True
            continue
        if token.startswith("-"):
            normalized.append(token)
            continue
        if token == "info":
            normalized.append("--info")
            subcommand_done = True
            continue
        if token == "inspect":
            normalized.append("--inspect")
            subcommand_done = True
            continue
        normalized.append(token)
        subcommand_done = True

    return normalized


def _add_cli_logging_arguments(parser: argparse.ArgumentParser) -> None:
    """Attach standard terminal verbosity and log-file CLI flags to *parser*."""
    parser.add_argument(
        "--verbosity",
        choices=VALID_VERBOSITY_LEVELS,
        default=None,
        help="Set terminal log verbosity level.",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Set terminal log verbosity to 'warn'.",
    )
    parser.add_argument(
        "--concise",
        action="store_true",
        help="Set terminal log verbosity to 'concise'.",
    )
    parser.add_argument(
        "--silent",
        action="store_true",
        help="Suppress all terminal and file logging.",
    )
    parser.add_argument(
        "--log-file",
        default=None,
        metavar="PATH",
        help="Append terminal logs to UTF-8 file PATH.",
    )


def build_info_parser() -> argparse.ArgumentParser:
    """Create the argument parser for headless ``iris info``."""
    parser = argparse.ArgumentParser(
        prog="iris info",
        description="Inspect OS, CPU, RAM, PyTorch/MPS/CUDA, packages, and caches.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit runtime and environment diagnostics as JSON.",
    )
    _add_cli_logging_arguments(parser)
    return parser


def build_inspect_parser() -> argparse.ArgumentParser:
    """Create the argument parser for headless ``iris inspect``."""
    parser = argparse.ArgumentParser(
        prog="iris inspect",
        description="Inspect a dataset directory, TIFF/SVS/QPTIFF image, cell table, or .h5ad.",
    )
    parser.add_argument(
        "target",
        nargs="?",
        default=None,
        metavar="TARGET",
        help="Path to an image directory, TIFF/SVS/QPTIFF image, CSV/TSV/XLSX/Parquet table, or .h5ad file.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured dataset inspection diagnostics as JSON.",
    )
    _add_cli_logging_arguments(parser)
    return parser


def build_cli_parser() -> argparse.ArgumentParser:
    """Create the IRIS CLI argument parser supporting headless commands and GUI flags."""
    parser = argparse.ArgumentParser(
        prog="iris",
        description=(
            "IRIS (Interactive Research viewer for Integrated Spatial-omics) "
            "desktop application and headless dataset diagnostics."
        ),
        epilog=(
            "Headless Commands:\n"
            "  iris info                 Inspect OS, CPU, RAM, PyTorch/MPS/CUDA, packages, and caches\n"
            "  iris inspect <target>     Inspect an image directory, TIFF/SVS/QPTIFF, CSV/TSV/XLSX/Parquet, or .h5ad\n"
            "  iris analyze <input>      Run headless spatial batch analysis and export tables/figures\n"
            "  iris setup-segmentation   Check, pre-cache weights, and verify Cellpose/InstanSeg/StarDist\n"
            "  iris verify-ground-truth  Run the 8 deterministic analytical ground-truth verification phantoms\n"
            "  iris install-shortcut     Install or remove native macOS IRIS.app / Windows Start Menu shortcuts"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"IRIS {__version__}",
    )
    parser.add_argument(
        "--info",
        action="store_true",
        help="Print headless runtime, compute, package, and cache diagnostics and exit.",
    )
    parser.add_argument(
        "--inspect",
        nargs="?",
        const="",
        default=None,
        metavar="TARGET",
        help="Inspect a dataset directory, TIFF/SVS/QPTIFF image, cell table, or .h5ad and exit.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON output for headless info/inspect commands.",
    )
    parser.add_argument(
        "target",
        nargs="?",
        default=None,
        help="Optional session .json file, image directory, TIFF/SVS/QPTIFF, table, or .h5ad file to load on startup.",
    )
    _add_cli_logging_arguments(parser)
    parser.add_argument(
        "--image-dir",
        default=None,
        metavar="DIR",
        help="Image directory to discover and load on startup.",
    )
    parser.add_argument(
        "--sample",
        action="append",
        default=None,
        metavar="NAME[,NAME2]",
        help="Sample name (or comma-separated list) to display on startup.",
    )
    parser.add_argument(
        "--mask",
        default=None,
        metavar="FILE",
        help="Segmentation mask TIFF file to load on startup.",
    )
    parser.add_argument(
        "--mask-dir",
        default=None,
        metavar="DIR",
        help="Saved or external masks directory to load on startup.",
    )
    parser.add_argument(
        "--annotation",
        default=None,
        metavar="FILE",
        help="Cell annotation CSV/TSV/XLSX/Parquet/.h5ad file to load on startup.",
    )
    parser.add_argument(
        "--marker-colors",
        default=None,
        metavar="FILE",
        help="Marker color map CSV/XLSX file to apply on startup.",
    )
    parser.add_argument(
        "--celltype-colors",
        default=None,
        metavar="FILE",
        help="Cell-type color map CSV/XLSX file to apply on startup.",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=None,
        help="Physical pixel scale (um/px) to apply on startup.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "mps", "cuda", "cpu"),
        default=None,
        help="Preferred compute device for segmentation and phenotyping.",
    )
    return parser


def _resolve_cli_verbosity(args: Any) -> Optional[str]:
    """Resolve effective verbosity override from parsed CLI arguments."""
    explicit = getattr(args, "verbosity", None)
    if explicit is not None:
        return str(explicit)
    if getattr(args, "silent", False):
        return "silent"
    if getattr(args, "quiet", False):
        return "warn"
    if getattr(args, "concise", False):
        return "concise"
    return None


def _apply_cli_logging_options(args: Any) -> None:
    """Apply terminal verbosity and log-file CLI flags before GUI construction."""
    verbosity = _resolve_cli_verbosity(args)
    if verbosity is not None:
        set_log_verbosity(verbosity)
    log_file = getattr(args, "log_file", None)
    if log_file:
        set_log_file(log_file)


def _parse_sample_names(raw_sample_arg: Any) -> List[str]:
    """Normalize comma-separated or repeated ``--sample`` values into unique names."""
    if not raw_sample_arg:
        return []
    items = [raw_sample_arg] if isinstance(raw_sample_arg, str) else list(raw_sample_arg)
    out: List[str] = []
    seen: set[str] = set()
    for item in items:
        for part in str(item).split(","):
            name = part.strip()
            if name and name not in seen:
                seen.add(name)
                out.append(name)
    return out


def _call_optional_show_dialog(fn: Any, filepath: str) -> None:
    """Invoke a service loader with ``show_dialog=False``, falling back for 1-arg mocks."""
    try:
        fn(filepath, show_dialog=False)
    except TypeError:
        fn(filepath)


def _cancel_pending_workers(controller: Any) -> None:
    """Disconnect and stop in-flight single-sample workers before sample switching."""
    workers = getattr(controller, "_active_workers", None)
    if not isinstance(workers, list) or not workers:
        return
    for worker in list(workers):
        for sig_name in ("returned", "errored"):
            sig = getattr(worker, sig_name, None)
            if sig is not None and hasattr(sig, "disconnect"):
                try:
                    sig.disconnect()
                except Exception:
                    pass
        if hasattr(worker, "quit"):
            try:
                worker.quit()
            except Exception:
                pass
    workers.clear()


def _reset_partial_single_sample_state(controller: Any) -> None:
    """Clear partial single-sample layers/state before loading a multi-sample canvas."""
    viewer = getattr(controller, "viewer", None)
    if viewer is not None and hasattr(viewer, "layers") and hasattr(viewer.layers, "clear"):
        viewer.layers.clear()

    lw = getattr(controller, "legend_widget", None)
    if lw is not None and hasattr(lw, "clear"):
        lw.clear()

    added_entries = getattr(controller, "added_legend_entries", None)
    if hasattr(added_entries, "clear"):
        added_entries.clear()

    multi_svc = getattr(controller, "multi_sample_svc", None)
    added_master = getattr(multi_svc, "_added_master_legends", None)
    if hasattr(added_master, "clear"):
        added_master.clear()

    state = getattr(controller, "state", None)
    if state is not None:
        for attr in ("sample_layers_map", "masks_map", "segmentation_results"):
            coll = getattr(state, attr, None)
            if hasattr(coll, "clear"):
                coll.clear()
        for attr in ("current_mask", "cytoplasm_mask", "raw_image"):
            if hasattr(state, attr):
                setattr(state, attr, None)


def _prepopulate_markers_from_dir(
    controller: Any,
    image_dir: Path,
    *,
    implied_tiff_path: Optional[Path] = None,
    allow_auto_scale: bool = False,
) -> None:
    """Populate empty markers (and embedded OME pixel scale if uncalibrated)."""
    state = getattr(controller, "state", None)
    need_markers = state is not None and not getattr(state, "markers", None)
    need_scale = bool(
        allow_auto_scale
        and state is not None
        and not bool(getattr(state, "scale_calibrated", False))
    )
    if state is None or (not need_markers and not need_scale):
        return
    try:
        from iris_viewer.io.loaders import (
            deduplicate_marker_names,
            discover_sample_sources,
            probe_panel_metadata,
        )

        sources = discover_sample_sources(image_dir)
        meta: Optional[Dict[str, Any]] = None
        if implied_tiff_path is not None:
            meta = probe_panel_metadata(implied_tiff_path, directory=image_dir)
        elif sources:
            first_key = sorted(sources.keys())[0]
            meta = probe_panel_metadata(sources[first_key], directory=image_dir)
        if not meta:
            return
        if need_markers:
            probed = [str(m) for m in (meta.get("channel_names") or []) if str(m).strip()]
            if probed:
                state.markers = deduplicate_marker_names(probed)
            else:
                n_ch = max(1, int(meta.get("num_channels") or 1))
                state.markers = [f"Ch_{idx + 1}" for idx in range(n_ch)]
        if need_scale:
            px_um = meta.get("pixel_size_um")
            if px_um is not None:
                try:
                    mpp = float(px_um)
                    if math.isfinite(mpp) and mpp > 0.0:
                        _apply_scale_option(controller, mpp)
                except (TypeError, ValueError):
                    pass
    except Exception:
        pass


def _resolve_sample_for_tiff(controller: Any, tiff_path: Path) -> str:
    """Resolve the discovered sample name matching *tiff_path*, or strip its suffix."""
    state = getattr(controller, "state", None)
    try:
        resolved_target = tiff_path.resolve()
    except OSError:
        resolved_target = tiff_path

    if state is not None:
        sources = getattr(state, "sample_sources", None)
        if isinstance(sources, dict):
            for sample_name, src in sources.items():
                primary = getattr(src, "primary_path", None)
                if primary is not None:
                    try:
                        if Path(primary).resolve() == resolved_target:
                            return str(sample_name)
                    except OSError:
                        if Path(primary) == tiff_path:
                            return str(sample_name)

        file_map = getattr(state, "file_map", None)
        if isinstance(file_map, dict):
            for sample_name, path_val in file_map.items():
                try:
                    if Path(path_val).resolve() == resolved_target:
                        return str(sample_name)
                except OSError:
                    if Path(path_val) == tiff_path:
                        return str(sample_name)

    from iris_viewer.io.loaders import _strip_image_suffix

    return _strip_image_suffix(tiff_path.name)


def _apply_scale_option(controller: Any, scale_val: float) -> None:
    """Apply physical micrometer scale calibration across state, control widget, and layers."""
    if not math.isfinite(scale_val) or scale_val <= 0.0:
        log_warn("IRIS-Viewer", "CLI", f"Ignoring invalid scale factor: {scale_val!r}")
        return
    state = getattr(controller, "state", None)
    if state is not None:
        if hasattr(state, "set_scale_calibration"):
            state.set_scale_calibration(scale_val, True)
        else:
            state.scale_factor = scale_val
            state.scale_calibrated = True

    cw = getattr(controller, "control_widget", None)
    if cw is not None and hasattr(cw, "set_scale_calibration"):
        cw.set_scale_calibration(scale_val, True, emit=True)
    elif hasattr(controller, "_propagate_scale_calibration"):
        controller._propagate_scale_calibration(scale_val, True)
    elif hasattr(controller, "image_svc") and hasattr(controller.image_svc, "update_scale"):
        controller.image_svc.update_scale(scale_val)


def _apply_device_option(controller: Any, device: str) -> None:
    """Apply compute device preference into environment, state, and control widget."""
    norm = str(device or "auto").strip().lower()
    os.environ["IRIS_COMPUTE_DEVICE"] = norm
    state = getattr(controller, "state", None)
    if state is not None and hasattr(state, "compute_device"):
        state.compute_device = norm
    if hasattr(controller, "_on_compute_device_changed"):
        controller._on_compute_device_changed(norm)
    cw = getattr(controller, "control_widget", None)
    if cw is not None and hasattr(cw, "set_compute_device"):
        try:
            cw.set_compute_device(norm, emit=False)
        except TypeError:
            cw.set_compute_device(norm)


def _launch_single_file_tiff(
    controller: Any,
    tiff_path: Path,
    *,
    allow_auto_scale: bool = True,
) -> Optional[str]:
    """Configure viewer state for a single TIFF/SVS/QPTIFF without scanning sibling directory files."""
    from iris_viewer.io.loaders import (
        deduplicate_marker_names,
        discover_single_file_sample_source,
        probe_panel_metadata,
    )

    try:
        src = discover_single_file_sample_source(tiff_path)
    except Exception as exc:
        log_error("IRIS-Viewer", "CLI", f"Failed to open image '{tiff_path}': {exc}")
        return None
    sample_name = str(src.sample_name)
    sources = {sample_name: src}
    meta = probe_panel_metadata(src, directory=None, scan_directory=False)

    state = getattr(controller, "state", None)
    if state is not None:
        state.image_dir = tiff_path.parent
        state._directory_loaded_once = True
        state.file_map = {sample_name: tiff_path}
        state.sample_sources = sources

        if not getattr(state, "markers", None):
            probed = [str(m) for m in (meta.get("channel_names") or []) if str(m).strip()]
            if probed:
                state.markers = deduplicate_marker_names(probed)
            elif meta.get("is_rgb"):
                state.markers = ["Red", "Green", "Blue"]
            else:
                n_ch = max(1, int(meta.get("num_channels") or 1))
                state.markers = [f"Ch_{idx + 1}" for idx in range(n_ch)]

        if allow_auto_scale and not bool(getattr(state, "scale_calibrated", False)):
            px_um = meta.get("pixel_size_um")
            if px_um is not None:
                try:
                    mpp = float(px_um)
                    if math.isfinite(mpp) and mpp > 0.0:
                        _apply_scale_option(controller, mpp)
                except (TypeError, ValueError):
                    pass

        markers_list = list(getattr(state, "markers", []) or [])
        sp = getattr(controller, "segmentation_panel", None)
        if sp is not None:
            if hasattr(sp, "update_channel_dropdowns") and markers_list:
                sp.update_channel_dropdowns(markers_list)
            if hasattr(sp, "sync_sample_scope"):
                sp.sync_sample_scope([sample_name], active_samples=[sample_name])
        for panel_attr in ("expression_widget", "phenotyper_panel"):
            pnl = getattr(controller, panel_attr, None)
            if pnl is not None and hasattr(pnl, "set_data") and markers_list:
                pnl.set_data(markers=markers_list)

    cw = getattr(controller, "control_widget", None)
    if cw is not None:
        if hasattr(cw, "lbl_dir_path"):
            cw.lbl_dir_path.setText(str(tiff_path))
        if hasattr(cw, "update_sample_list"):
            cw.update_sample_list([sample_name])
    comp = getattr(controller, "comparison_widget", None)
    if comp is not None and hasattr(comp, "update_sample_list"):
        comp.update_sample_list([sample_name])

    return sample_name


def apply_cli_launch_options(controller: Any, args: Any) -> None:
    """Apply parsed CLI workspace and logging options onto *controller* deterministically."""
    _apply_cli_logging_options(args)

    device = getattr(args, "device", None)
    if device:
        _apply_device_option(controller, str(device))

    implied_image_dir: Optional[Path] = None
    implied_tiff_path: Optional[Path] = None
    implied_annotation: Optional[Path] = None

    raw_target = getattr(args, "target", None) or getattr(args, "session", None)
    if raw_target:
        target_path = Path(str(raw_target)).expanduser()
        lower_name = target_path.name.lower()
        if target_path.is_file() and target_path.suffix.lower() == ".json":
            try:
                controller._load_session(target_path)
            except Exception as exc:
                log_error("IRIS-Viewer", "CLI", f"Failed to load session '{target_path}': {exc}")
        elif target_path.is_dir():
            implied_image_dir = target_path
        elif target_path.is_file() and lower_name.endswith(_TIFF_SUFFIXES):
            implied_tiff_path = target_path
        elif target_path.is_file() and (
            target_path.suffix.lower() in _TABLE_SUFFIXES
            or target_path.suffix.lower() == ".h5ad"
        ):
            implied_annotation = target_path
        else:
            log_warn("IRIS-Viewer", "CLI", f"Launch target not found or unsupported: {target_path}")

    raw_scale = getattr(args, "scale", None)
    if raw_scale is not None:
        _apply_scale_option(controller, float(raw_scale))

    marker_colors_arg = getattr(args, "marker_colors", None)
    if marker_colors_arg:
        mc_path = Path(str(marker_colors_arg)).expanduser()
        if mc_path.is_file():
            color_svc = getattr(controller, "color_svc", None)
            if color_svc is not None and hasattr(color_svc, "load_channel_colors"):
                _call_optional_show_dialog(color_svc.load_channel_colors, str(mc_path))
        else:
            log_warn("IRIS-Viewer", "CLI", f"Marker colors file not found: {mc_path}")

    celltype_colors_arg = getattr(args, "celltype_colors", None)
    if celltype_colors_arg:
        cc_path = Path(str(celltype_colors_arg)).expanduser()
        if cc_path.is_file():
            color_svc = getattr(controller, "color_svc", None)
            if color_svc is not None and hasattr(color_svc, "load_celltype_colors"):
                _call_optional_show_dialog(color_svc.load_celltype_colors, str(cc_path))
        else:
            log_warn("IRIS-Viewer", "CLI", f"Cell-type colors file not found: {cc_path}")

    single_file_sample: Optional[str] = None
    explicit_image_dir = getattr(args, "image_dir", None)
    raw_image_dir = explicit_image_dir or implied_image_dir
    if raw_image_dir:
        img_dir_path = Path(str(raw_image_dir)).expanduser()
        if img_dir_path.is_dir():
            _prepopulate_markers_from_dir(
                controller,
                img_dir_path,
                implied_tiff_path=implied_tiff_path,
                allow_auto_scale=(raw_scale is None),
            )
            cw = getattr(controller, "control_widget", None)
            if cw is not None and hasattr(cw, "lbl_dir_path"):
                cw.lbl_dir_path.setText(str(img_dir_path))
            image_svc = getattr(controller, "image_svc", None)
            if image_svc is not None and hasattr(image_svc, "on_load_directory"):
                image_svc.on_load_directory(str(img_dir_path))
        else:
            log_warn("IRIS-Viewer", "CLI", f"Image directory not found: {img_dir_path}")
    elif implied_tiff_path is not None and implied_tiff_path.is_file():
        single_file_sample = _launch_single_file_tiff(
            controller,
            implied_tiff_path,
            allow_auto_scale=(raw_scale is None),
        )

    mask_dir_arg = getattr(args, "mask_dir", None)
    if mask_dir_arg:
        mask_dir_path = Path(str(mask_dir_arg)).expanduser()
        if mask_dir_path.is_dir():
            if hasattr(controller, "_on_load_saved_masks_requested"):
                controller._on_load_saved_masks_requested(mask_dir_path)
        else:
            log_warn("IRIS-Viewer", "CLI", f"Mask directory not found: {mask_dir_path}")

    raw_annotation = getattr(args, "annotation", None) or implied_annotation
    if raw_annotation:
        anno_path = Path(str(raw_annotation)).expanduser()
        if anno_path.is_file():
            anno_svc = getattr(controller, "annotation_svc", None)
            if anno_svc is not None and hasattr(anno_svc, "load_annotation_file"):
                _call_optional_show_dialog(anno_svc.load_annotation_file, str(anno_path))
            state = getattr(controller, "state", None)
            if state is not None and getattr(state, "annotation_path", None) is None:
                state.annotation_path = anno_path
        else:
            log_warn("IRIS-Viewer", "CLI", f"Annotation file not found: {anno_path}")

    requested_samples = _parse_sample_names(getattr(args, "sample", None))
    if not requested_samples and single_file_sample:
        requested_samples = [single_file_sample]
    elif not requested_samples and implied_tiff_path is not None:
        requested_samples = [_resolve_sample_for_tiff(controller, implied_tiff_path)]

    if requested_samples:
        state = getattr(controller, "state", None)
        file_map = getattr(state, "file_map", None) if state is not None else None
        if isinstance(file_map, dict) and file_map:
            valid_samples = [s for s in requested_samples if s in file_map]
            missing_samples = [s for s in requested_samples if s not in file_map]
            if missing_samples:
                log_warn(
                    "IRIS-Viewer",
                    "CLI",
                    f"Requested sample(s) not found in image directory: {', '.join(missing_samples)}",
                )
        else:
            valid_samples = list(requested_samples)

        if len(valid_samples) > 1:
            _cancel_pending_workers(controller)
            if not getattr(state, "multi_sample_images", None):
                _reset_partial_single_sample_state(controller)
            if state is not None and hasattr(state, "active_canvas_samples"):
                state.active_canvas_samples = list(valid_samples)
            comp = getattr(controller, "comparison_widget", None)
            if comp is not None and hasattr(comp, "list_samples"):
                n_items = comp.list_samples.count()
                if isinstance(n_items, int) and n_items > 0:
                    try:
                        from qtpy.QtCore import Qt

                        target_set = set(valid_samples)
                        comp.list_samples.blockSignals(True)
                        for idx in range(n_items):
                            item = comp.list_samples.item(idx)
                            item.setCheckState(
                                Qt.Checked if item.text() in target_set else Qt.Unchecked
                            )
                        comp.list_samples.blockSignals(False)
                    except Exception:
                        pass
            sp = getattr(controller, "segmentation_panel", None)
            if (
                sp is not None
                and hasattr(sp, "sync_sample_scope")
                and isinstance(file_map, dict)
                and file_map
            ):
                sp.sync_sample_scope(sorted(file_map.keys()), active_samples=valid_samples)
            multi_svc = getattr(controller, "multi_sample_svc", None)
            if multi_svc is not None and hasattr(multi_svc, "add_samples_to_canvas"):
                multi_svc.add_samples_to_canvas(valid_samples)
        elif len(valid_samples) == 1:
            target_sample = valid_samples[0]
            current_sample = getattr(state, "current_sample_name", None) if state is not None else None
            if current_sample != target_sample:
                _cancel_pending_workers(controller)
                cw = getattr(controller, "control_widget", None)
                if cw is not None and hasattr(cw, "combo_sample"):
                    idx = cw.combo_sample.findText(target_sample)
                    if isinstance(idx, int) and idx >= 0:
                        cw.combo_sample.blockSignals(True)
                        cw.combo_sample.setCurrentIndex(idx)
                        cw.combo_sample.blockSignals(False)
                image_svc = getattr(controller, "image_svc", None)
                if image_svc is not None and hasattr(image_svc, "on_sample_selected"):
                    image_svc.on_sample_selected(target_sample)

    mask_arg = getattr(args, "mask", None)
    if mask_arg:
        mask_path = Path(str(mask_arg)).expanduser()
        if mask_path.is_file():
            image_svc = getattr(controller, "image_svc", None)
            if image_svc is not None and hasattr(image_svc, "on_load_existing_mask"):
                image_svc.on_load_existing_mask(str(mask_path))
        else:
            log_warn("IRIS-Viewer", "CLI", f"Mask file not found: {mask_path}")


def _extract_subcommand_argv(
    raw_argv: Sequence[str],
    subcommand: str,
) -> Optional[List[str]]:
    """Return remaining arguments when the first CLI command token matches *subcommand*."""
    expect_value = False
    for idx, token in enumerate(raw_argv):
        if token == "--":
            return None
        if expect_value:
            expect_value = False
            continue
        if token in _VALUE_OPTIONS:
            expect_value = True
            continue
        if token.startswith("-"):
            continue
        if token == subcommand:
            return list(raw_argv[:idx]) + list(raw_argv[idx + 1 :])
        return None
    return None


def _extract_info_subcommand_argv(raw_argv: Sequence[str]) -> Optional[List[str]]:
    """Return remaining arguments when the first CLI command token is ``info``."""
    return _extract_subcommand_argv(raw_argv, "info")


def _extract_inspect_subcommand_argv(raw_argv: Sequence[str]) -> Optional[List[str]]:
    """Return remaining arguments when the first CLI command token is ``inspect``."""
    return _extract_subcommand_argv(raw_argv, "inspect")


def _extract_analyze_subcommand_argv(raw_argv: Sequence[str]) -> Optional[List[str]]:
    """Return remaining arguments when the first CLI command token is ``analyze``."""
    return _extract_subcommand_argv(raw_argv, "analyze")


def _extract_setup_segmentation_subcommand_argv(
    raw_argv: Sequence[str],
) -> Optional[List[str]]:
    """Return remaining arguments when the first CLI command token is ``setup-segmentation``."""
    return _extract_subcommand_argv(raw_argv, "setup-segmentation")


def _extract_verify_ground_truth_subcommand_argv(
    raw_argv: Sequence[str],
) -> Optional[List[str]]:
    """Return remaining arguments when the first CLI command token is ``verify-ground-truth``."""
    return _extract_subcommand_argv(raw_argv, "verify-ground-truth")


def _extract_install_shortcut_subcommand_argv(
    raw_argv: Sequence[str],
) -> Optional[List[str]]:
    """Return remaining arguments when the first CLI command token is ``install-shortcut``."""
    return _extract_subcommand_argv(raw_argv, "install-shortcut")


def build_setup_segmentation_parser() -> argparse.ArgumentParser:
    """Create the argument parser for headless ``iris setup-segmentation``."""
    parser = argparse.ArgumentParser(
        prog="iris setup-segmentation",
        description=(
            "Check segmentation backend readiness, pre-cache default pretrained weights, "
            "and optionally verify 64x64 inference for Cellpose, InstanSeg, and StarDist."
        ),
    )
    parser.add_argument(
        "--models",
        default=None,
        metavar="MODELS",
        help=(
            "Comma-separated subset of segmentation backends "
            "(cellpose,instanseg,stardist). Default: all three."
        ),
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Inspect backend readiness and cached weights without downloading.",
    )
    parser.add_argument(
        "--download-weights",
        action="store_true",
        help="Download and cache default pretrained weights for available backends.",
    )
    parser.add_argument(
        "--verify-inference",
        action="store_true",
        help="Run synthetic 64x64 inference verification on available backends.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Return exit code 1 if any requested segmentation backend is unavailable.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "mps", "cuda", "cpu"),
        default="auto",
        help="Compute device for weight setup and verification (default: auto).",
    )
    _add_cli_logging_arguments(parser)
    return parser


def _parse_segmentation_models_arg(raw_models: Any) -> Optional[List[str]]:
    """Parse ``--models`` comma-separated names into deduplicated lowercase tokens."""
    if raw_models is None:
        return None
    tokens = list(raw_models) if isinstance(raw_models, (list, tuple)) else [str(raw_models)]
    out: List[str] = []
    for tok in tokens:
        for part in str(tok).split(","):
            cleaned = part.strip().lower()
            if cleaned and cleaned not in out:
                out.append(cleaned)
    return out


def _run_iris_setup_segmentation(args: Any) -> int:
    """Execute headless ``iris setup-segmentation`` without importing Qt or napari."""
    allowed_cli_models = (*_SEGMENTATION_SUITE_KEYS, "cellsam")
    parsed_models = _parse_segmentation_models_arg(getattr(args, "models", None))
    if parsed_models is not None:
        if not parsed_models:
            _cli_write(
                f"Error: Empty --models specification. Expected subset of {allowed_cli_models}.",
                stream=sys.stderr,
            )
            return 1
        invalid = [m for m in parsed_models if m not in allowed_cli_models]
        if invalid:
            _cli_write(
                f"Error: Unsupported segmentation model(s) {invalid!r}. "
                f"Expected subset of {allowed_cli_models}.",
                stream=sys.stderr,
            )
            return 1

    _configure_runtime_env()

    check_only = bool(getattr(args, "check_only", False))
    download_weights = False if check_only else bool(getattr(args, "download_weights", False))
    verify_inference = bool(getattr(args, "verify_inference", False))
    device = str(getattr(args, "device", "auto") or "auto")

    try:
        from iris_viewer.engine.segmentation import setup_segmentation_models

        results = setup_segmentation_models(
            models=parsed_models,
            download_weights=download_weights,
            verify_inference=verify_inference,
            device=device,
        )
    except ValueError as exc:
        _cli_write(f"Error: {exc}", stream=sys.stderr)
        return 1
    except Exception as exc:
        _cli_write(f"Error: Segmentation setup failed: {exc}", stream=sys.stderr)
        return 1

    if not isinstance(results, dict):
        _cli_write("Error: Invalid segmentation setup diagnostics payload.", stream=sys.stderr)
        return 1

    target_keys = _ordered_segmentation_keys(results, requested=parsed_models)
    _cli_write(f"IRIS Segmentation Setup (device={device}):")

    any_unavailable = False
    any_download_error = False
    any_inference_error = False

    for key in target_keys:
        entry = results.get(key)
        if not isinstance(entry, dict):
            any_unavailable = True
            hint = _DEFAULT_BACKEND_INSTALL_HINTS.get(key, 'pip install -e ".[segmentation]"')
            _cli_write(f"  - {key}: not installed | {hint}")
            continue

        disp_name, status_txt = _format_backend_readiness_text(key, entry)
        if not entry.get("available"):
            any_unavailable = True
            _cli_write(f"  - {disp_name}: {status_txt}")
            _write_backend_notes(entry)
            continue

        parts = [status_txt]
        if "downloaded" in entry:
            if entry.get("downloaded"):
                parts.append("download=ok")
            else:
                any_download_error = True
                err = entry.get("download_error") or entry.get("error") or "download failed"
                parts.append(f"download=FAILED ({err})")
        if "inference_ok" in entry:
            if entry.get("inference_ok"):
                dev_used = entry.get("device_used") or device
                nuclei = entry.get("detected_nuclei")
                nuc_txt = f", nuclei={nuclei}" if nuclei is not None else ""
                parts.append(f"inference=ok (device={dev_used}{nuc_txt})")
            else:
                any_inference_error = True
                err = entry.get("inference_error") or entry.get("error") or "inference failed"
                parts.append(f"inference=FAILED ({err})")
        elif entry.get("error"):
            if download_weights:
                any_download_error = True
            if verify_inference:
                any_inference_error = True
            parts.append(f"error={entry['error']}")

        _cli_write(f"  - {disp_name}: {' | '.join(parts)}")
        weights_path = entry.get("weights_path")
        if weights_path:
            _cli_write(f"    weights: {weights_path}")
        _write_backend_notes(entry)

    if any_unavailable:
        _cli_write('Install all three backends with: pip install -e ".[segmentation]"')

    if any_download_error or any_inference_error:
        return 1
    if getattr(args, "strict", False) and any_unavailable:
        return 1
    return 0


def build_analyze_parser() -> argparse.ArgumentParser:
    """Create the argument parser for headless ``iris analyze`` batch spatial pipelines."""
    parser = argparse.ArgumentParser(
        prog="iris analyze",
        description=(
            "Run headless spatial analysis (Density, Proportions, Interactions, "
            "Cellular Neighborhoods) on a single-cell table or .h5ad AnnData file."
        ),
    )
    parser.add_argument(
        "input_path",
        metavar="INPUT",
        help="Input single-cell CSV/TSV/XLSX/Parquet table or .h5ad AnnData file.",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        default="iris_spatial_export",
        metavar="DIR",
        help="Output directory for exported tables, manifest, AnnData, and figures.",
    )
    parser.add_argument(
        "--export-mode",
        choices=("results_only", "figures_only", "both"),
        default="results_only",
        help="Artifacts to export (default: results_only).",
    )
    parser.add_argument(
        "--modules",
        nargs="+",
        default=None,
        metavar="MOD",
        help="Subset of spatial modules to run (density, proportions, interactions, neighborhoods).",
    )
    parser.add_argument(
        "--interaction-method",
        choices=("cozi", "classical"),
        default="cozi",
        help="Pairwise spatial interaction statistics method (default: cozi).",
    )
    parser.add_argument(
        "--cn-method",
        choices=("moving_window", "cozi", "spatial_lda"),
        default="moving_window",
        help="Cellular neighborhood discovery algorithm (default: moving_window).",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=None,
        metavar="UM_PER_PX",
        help="Physical pixel scale (um/px); marks measurements as physically calibrated.",
    )
    parser.add_argument(
        "--coordinate-units",
        choices=("auto", "px", "um"),
        default="auto",
        help="Coordinate unit mode for spatial coordinates ('auto', 'px', or 'um'; default: auto).",
    )
    parser.add_argument(
        "--celltype-col",
        default=None,
        metavar="COL",
        help="Phenotype / cell-type column name in the input table or AnnData obs.",
    )
    parser.add_argument(
        "--sample-col",
        default=None,
        metavar="COL",
        help="Optional sample identifier column name.",
    )
    parser.add_argument(
        "--donor-col",
        "--replicate-col",
        dest="donor_col",
        default=None,
        metavar="COL",
        help="Optional biological replicate (patient/donor) identifier column name for cluster-aware statistics.",
    )
    parser.add_argument(
        "--group-col",
        default=None,
        metavar="COL",
        help="Optional cohort comparison group column name.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for permutation testing and neighborhood clustering (default: 42).",
    )
    parser.add_argument(
        "--stat-test",
        default="mann_whitney",
        choices=(
            "mann_whitney",
            "welch_t",
            "student_t",
            "wilcoxon_paired",
            "ttest_paired",
            "kruskal",
            "anova",
        ),
        help="Cohort statistical comparison test (default: mann_whitney).",
    )
    parser.add_argument(
        "--figure-formats",
        nargs="+",
        default=("pdf", "png", "svg"),
        metavar="FMT",
        help="Figure export formats when export-mode includes figures (default: pdf png svg).",
    )
    parser.add_argument(
        "--figure-theme",
        default="Classic White",
        help="Headless Matplotlib figure theme preset (default: Classic White).",
    )
    parser.add_argument(
        "--figure-dpi",
        type=int,
        default=300,
        help="Raster DPI for exported figures (default: 300).",
    )
    parser.add_argument(
        "--no-h5ad",
        action="store_true",
        help="Omit single-cell .h5ad export when writing results.",
    )
    _add_cli_logging_arguments(parser)
    return parser


def _parse_comma_list_tokens(raw_tokens: Optional[Sequence[str]]) -> Optional[List[str]]:
    if not raw_tokens:
        return None
    out: List[str] = []
    for tok in raw_tokens:
        for part in str(tok).split(","):
            cleaned = part.strip().lower().lstrip(".")
            if cleaned and cleaned not in out:
                out.append(cleaned)
    return out or None


def _run_iris_analyze(args: Any) -> int:
    """Execute headless ``iris analyze`` spatial pipeline without importing Qt or napari."""
    import json

    import pandas as pd

    from iris_analyzer.batch_export import (
        VALID_MODULES,
        SpatialBatchExportConfig,
        run_spatial_batch_export,
    )
    from iris_common.schema import resolve_data_scale_calibration

    in_path = Path(str(args.input_path)).expanduser()
    if not in_path.is_file():
        _cli_write(f"Error: Input file not found: {in_path}", stream=sys.stderr)
        return 1

    modules = _parse_comma_list_tokens(args.modules)
    if modules is not None:
        invalid = [m for m in modules if m not in VALID_MODULES]
        if invalid:
            _cli_write(
                f"Error: Unsupported module(s) {invalid!r}. Expected subset of {VALID_MODULES}.",
                stream=sys.stderr,
            )
            return 1

    if args.scale is not None and (not math.isfinite(float(args.scale)) or float(args.scale) <= 0.0):
        _cli_write("Error: --scale must be a positive finite number.", stream=sys.stderr)
        return 1

    suffix = in_path.suffix.lower()
    inferred_ct_col = "cell_type"

    cli_mpp = (
        float(args.scale)
        if args.scale is not None and math.isfinite(float(args.scale)) and float(args.scale) > 0.0
        else None
    )
    cli_units = str(getattr(args, "coordinate_units", "auto") or "auto")

    try:
        if suffix == ".h5ad":
            from iris_common.anndata_io import read_spatial_anndata

            data_obj: Any = read_spatial_anndata(
                in_path,
                coordinate_units=cli_units,
                microns_per_pixel=cli_mpp,
            )
            pheno_cols = _detect_phenotype_columns(
                data_obj.obs, [str(v) for v in data_obj.var_names]
            )
            if pheno_cols:
                inferred_ct_col = pheno_cols[0]
        elif suffix in _TABLE_SUFFIXES:
            from iris_viewer.io.data_adapter import IrisDataAdapter

            try:
                adapter = IrisDataAdapter.from_file(
                    in_path,
                    coordinate_units=cli_units,
                    microns_per_pixel=cli_mpp,
                )
            except ValueError as exc:
                if "Unsupported file format" in str(exc) and suffix == ".tsv":
                    adapter = IrisDataAdapter(
                        pd.read_csv(in_path, sep="\t"),
                        coordinate_units=cli_units,
                        microns_per_pixel=cli_mpp,
                    )
                elif "Unsupported file format" in str(exc) and suffix == ".parquet":
                    adapter = IrisDataAdapter(
                        pd.read_parquet(in_path),
                        coordinate_units=cli_units,
                        microns_per_pixel=cli_mpp,
                    )
                else:
                    raise
            data_obj = adapter.normalised
            if (
                getattr(adapter, "effective_coordinate_unit", "px") == "um"
                and not getattr(adapter, "coordinates_converted_from_um", False)
            ):
                data_obj.attrs["coordinate_units"] = "um"
            pheno_cols = _detect_phenotype_columns(
                data_obj, [str(m) for m in (adapter.markers or [])]
            )
            if pheno_cols:
                inferred_ct_col = pheno_cols[0]
        else:
            _cli_write(
                f"Error: Unsupported input file type '{in_path.suffix}' for analyze.",
                stream=sys.stderr,
            )
            return 1
    except Exception as exc:
        _cli_write(f"Error: Failed to load input '{in_path}': {exc}", stream=sys.stderr)
        return 1

    explicit_cal = (
        True
        if (args.scale is not None or cli_units.strip().lower() in ("um", "\u00b5m"))
        else None
    )
    scale_val, scale_cal, _ = resolve_data_scale_calibration(
        data_obj,
        scale_factor=cli_mpp,
        scale_calibrated=explicit_cal,
    )
    celltype_col = str(args.celltype_col).strip() if args.celltype_col else inferred_ct_col
    fig_formats = _parse_comma_list_tokens(args.figure_formats) or ["pdf", "png", "svg"]
    donor_col_val = (
        str(args.donor_col).strip() if getattr(args, "donor_col", None) else None
    )
    group_col_val = (
        str(args.group_col).strip() if getattr(args, "group_col", None) else None
    )
    seed_val = int(getattr(args, "seed", 42) if getattr(args, "seed", None) is not None else 42)
    stat_test_val = str(getattr(args, "stat_test", "mann_whitney") or "mann_whitney")

    try:
        cfg = SpatialBatchExportConfig(
            output_dir=Path(str(args.output_dir)).expanduser(),
            export_mode=str(args.export_mode),
            modules=modules,
            cell_type_col=celltype_col,
            sample_col=str(args.sample_col).strip() if args.sample_col else None,
            donor_col=donor_col_val,
            group_col=group_col_val,
            scale_factor=scale_val,
            scale_calibrated=scale_cal,
            coordinate_units=cli_units,
            stat_test=stat_test_val,
            random_state=seed_val,
            interaction_method=str(args.interaction_method),
            cn_method=str(args.cn_method),
            figure_formats=tuple(fig_formats),
            figure_theme=str(args.figure_theme),
            figure_dpi=int(args.figure_dpi),
            dataset_name=in_path.stem,
        )
        res = run_spatial_batch_export(data_obj, cfg)
    except Exception as exc:
        _cli_write(f"Error: Spatial batch analysis failed: {exc}", stream=sys.stderr)
        return 1

    if getattr(args, "no_h5ad", False) and res.written_single_cell:
        kept_sc: List[Path] = []
        removed_names: set[str] = set()
        for p in res.written_single_cell:
            if p.suffix.lower() == ".h5ad":
                p.unlink(missing_ok=True)
                removed_names.add(str(p))
            else:
                kept_sc.append(p)
        res.written_single_cell = kept_sc
        if res.manifest_path is not None and res.manifest_path.is_file() and removed_names:
            try:
                manifest = json.loads(res.manifest_path.read_text(encoding="utf-8"))
                if isinstance(manifest, dict) and isinstance(manifest.get("single_cell_files"), list):
                    manifest["single_cell_files"] = [
                        f for f in manifest["single_cell_files"] if not str(f).endswith(".h5ad")
                    ]
                    res.manifest_path.write_text(
                        json.dumps(manifest, indent=2), encoding="utf-8"
                    )
            except Exception:
                pass

    n_tbl = len(res.written_tables) + len(res.written_single_cell)
    n_fig = len(res.written_figures)
    _cli_write(f"IRIS Spatial Analysis Complete: {res.output_dir}")
    _cli_write(f"Export Mode: {res.export_mode}")
    _cli_write(f"Modules: {', '.join(cfg.selected_modules)}")
    _cli_write(f"Cell-Type Column: {celltype_col}")
    _cli_write(
        f"Scale: {scale_val:.4g} um/px ({'calibrated' if scale_cal else 'uncalibrated'})"
    )
    _cli_write(f"Tables Written: {n_tbl}")
    _cli_write(f"Figures Written: {n_fig}")
    if res.report_xlsx_path is not None:
        _cli_write(f"Workbook: {res.report_xlsx_path}")
    if res.manifest_path is not None:
        _cli_write(f"Manifest: {res.manifest_path}")
    for mod_name, err_msg in res.errors.items():
        _cli_write(f"Warning [{mod_name}]: {err_msg}", stream=sys.stderr)
    return 1 if res.errors else 0


def build_verify_ground_truth_parser() -> argparse.ArgumentParser:
    """Create the argument parser for headless ``iris verify-ground-truth``."""
    parser = argparse.ArgumentParser(
        prog="iris verify-ground-truth",
        description=(
            "Run the deterministic analytical ground-truth phantom suite across "
            "feature extraction, phenotyping evaluation, density, proportions, "
            "interactions, neighborhoods, statistics, AnnData .h5ad round-trip, "
            "and spatial batch export."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit the complete structured verification report as JSON.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Enforce strict zero-failure and non-empty check count exit semantics.",
    )
    _add_cli_logging_arguments(parser)
    return parser


def _run_iris_verify_ground_truth(args: Any) -> int:
    """Execute ``iris verify-ground-truth`` cleanly without Qt or napari imports."""
    from iris_common.synthetic_phantoms import verify_all_synthetic_ground_truth

    use_json = bool(getattr(args, "json", False))
    use_strict = bool(getattr(args, "strict", False))
    verbosity = _resolve_cli_verbosity(args)
    verbose_mode = bool(verbosity is not None and not use_json)

    real_stdout = sys.stdout
    with (
        contextlib.redirect_stdout(sys.stderr)
        if use_json
        else contextlib.nullcontext()
    ):
        report = verify_all_synthetic_ground_truth(verbose=verbose_mode)

    if use_json:
        _cli_write(json.dumps(report, indent=2, default=str), stream=real_stdout)
    else:
        _cli_write("IRIS Analytical Ground-Truth Verification")
        for suite in report.get("suites", []):
            badge = "PASS" if suite.get("passed") else "FAIL"
            _cli_write(
                f"  [{badge}] {suite.get('name')} ({float(suite.get('elapsed_s', 0.0)):.3f}s)"
            )
        for item in report.get("checks", []):
            if not item.get("passed") or verbose_mode:
                badge = "PASS" if item.get("passed") else "FAIL"
                _cli_write(
                    f"    [{badge}] {item.get('suite')}::{item.get('name')}: {item.get('detail')}"
                )
        summary_badge = "PASS" if report.get("all_passed") else "FAIL"
        _cli_write(
            f"[{summary_badge}] {report.get('passed_count', 0)}/{report.get('total_count', 0)} "
            f"checks passed in {float(report.get('elapsed_s', 0.0)):.3f}s"
        )

    all_passed = bool(report.get("all_passed", False))
    if use_strict:
        total = int(report.get("total_count", 0))
        passed = int(report.get("passed_count", 0))
        return 0 if (all_passed and total > 0 and passed == total) else 1
    return 0 if all_passed else 1


def build_install_shortcut_parser() -> argparse.ArgumentParser:
    """Create the argument parser for headless ``iris install-shortcut``."""
    parser = argparse.ArgumentParser(
        prog="iris install-shortcut",
        description=(
            "Install or uninstall the native macOS IRIS.app launcher or "
            "Windows Start Menu / Desktop shortcuts bound to this Python environment."
        ),
    )
    desk_group = parser.add_mutually_exclusive_group()
    desk_group.add_argument(
        "--desktop",
        dest="desktop",
        action="store_true",
        default=None,
        help="Create a Desktop shortcut/symlink in addition to Applications / Start Menu.",
    )
    desk_group.add_argument(
        "--no-desktop",
        dest="desktop",
        action="store_false",
        help="Do not create a Desktop shortcut/symlink.",
    )
    parser.add_argument(
        "--uninstall",
        action="store_true",
        help="Remove installed IRIS desktop/application shortcuts and icon files.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview planned shortcut paths and actions without writing to disk.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured shortcut installation results as JSON.",
    )
    _add_cli_logging_arguments(parser)
    return parser


def _run_iris_install_shortcut(args: Any) -> int:
    """Execute headless ``iris install-shortcut`` without importing Qt or napari."""
    from iris_viewer.shortcut_installer import install_desktop_shortcut

    use_json = bool(getattr(args, "json", False))
    real_stdout = sys.stdout
    try:
        with (
            contextlib.redirect_stdout(sys.stderr)
            if use_json
            else contextlib.nullcontext()
        ):
            result = install_desktop_shortcut(
                desktop=getattr(args, "desktop", None),
                uninstall=bool(getattr(args, "uninstall", False)),
                dry_run=bool(getattr(args, "dry_run", False)),
            )
    except Exception as exc:
        _cli_write(f"Error: Shortcut installation failed: {exc}", stream=sys.stderr)
        return 1

    if use_json:
        _cli_write(json.dumps(result, indent=2, default=str), stream=real_stdout)
        return 0

    action_txt = str(result.get("action", "install"))
    dry_suffix = " (dry-run)" if result.get("dry_run") else ""
    _cli_write(
        f"IRIS Shortcut {action_txt.title()}{dry_suffix} [{result.get('platform')}]:"
    )
    if action_txt == "uninstall":
        removed = result.get("removed_paths") or []
        if removed:
            for item in removed:
                _cli_write(f"  - removed: {item}")
        else:
            _cli_write("  - no existing IRIS shortcut artifacts found")
    else:
        for item in result.get("installed_paths") or []:
            _cli_write(f"  - {item}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Parse CLI arguments, handle headless commands, or launch the IRIS viewer."""
    multiprocessing.freeze_support()

    raw_argv = list(sys.argv[1:] if argv is None else argv)

    info_argv = _extract_info_subcommand_argv(raw_argv)
    if info_argv is not None:
        info_parser = build_info_parser()
        info_args = info_parser.parse_args(info_argv)
        _apply_cli_logging_options(info_args)
        return _run_iris_info(use_json=bool(getattr(info_args, "json", False)))

    inspect_argv = _extract_inspect_subcommand_argv(raw_argv)
    if inspect_argv is not None:
        inspect_parser = build_inspect_parser()
        inspect_args = inspect_parser.parse_args(inspect_argv)
        _apply_cli_logging_options(inspect_args)
        return _run_iris_inspect(
            inspect_args.target,
            use_json=bool(getattr(inspect_args, "json", False)),
        )

    analyze_argv = _extract_analyze_subcommand_argv(raw_argv)
    if analyze_argv is not None:
        analyze_parser = build_analyze_parser()
        analyze_args = analyze_parser.parse_args(analyze_argv)
        _apply_cli_logging_options(analyze_args)
        return _run_iris_analyze(analyze_args)

    setup_seg_argv = _extract_setup_segmentation_subcommand_argv(raw_argv)
    if setup_seg_argv is not None:
        setup_seg_parser = build_setup_segmentation_parser()
        setup_seg_args = setup_seg_parser.parse_args(setup_seg_argv)
        _apply_cli_logging_options(setup_seg_args)
        return _run_iris_setup_segmentation(setup_seg_args)

    verify_gt_argv = _extract_verify_ground_truth_subcommand_argv(raw_argv)
    if verify_gt_argv is not None:
        verify_gt_parser = build_verify_ground_truth_parser()
        verify_gt_args = verify_gt_parser.parse_args(verify_gt_argv)
        _apply_cli_logging_options(verify_gt_args)
        return _run_iris_verify_ground_truth(verify_gt_args)

    install_shortcut_argv = _extract_install_shortcut_subcommand_argv(raw_argv)
    if install_shortcut_argv is not None:
        install_shortcut_parser = build_install_shortcut_parser()
        install_shortcut_args = install_shortcut_parser.parse_args(install_shortcut_argv)
        _apply_cli_logging_options(install_shortcut_args)
        return _run_iris_install_shortcut(install_shortcut_args)

    parser = build_cli_parser()
    args = parser.parse_args(_normalize_cli_argv(raw_argv))

    _apply_cli_logging_options(args)
    use_json = bool(getattr(args, "json", False))

    if args.info:
        return _run_iris_info(use_json=use_json)

    if args.inspect is not None:
        inspect_target = args.inspect if args.inspect else args.target
        return _run_iris_inspect(inspect_target, use_json=use_json)

    _configure_runtime_env()

    from iris_viewer.app.menubar import (
        apply_iris_runtime_branding,
        install_iris_menubar_and_docks,
    )

    apply_iris_runtime_branding()
    import napari

    from iris_viewer.app.controller import ViewerController

    controller = ViewerController()
    if getattr(controller, "_iris_menubar", None) is None:
        install_iris_menubar_and_docks(controller)
    apply_cli_launch_options(controller, args)

    napari.run()
    return 0


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
