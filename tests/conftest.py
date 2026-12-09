"""Shared pytest configuration, Qt application fixture, and portable data paths."""
from __future__ import annotations

import gc
import importlib.util
import os
import sys
import threading
from pathlib import Path

if "QT_API" not in os.environ:
    _detected_qt = "pyqt5"
    for _mod_name, _api_name in (
        ("PyQt5", "pyqt5"),
        ("PyQt6", "pyqt6"),
        ("PySide6", "pyside6"),
        ("PySide2", "pyside2"),
    ):
        try:
            if importlib.util.find_spec(_mod_name) is not None:
                _detected_qt = _api_name
                break
        except Exception:
            continue
    os.environ["QT_API"] = _detected_qt

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))


def _configure_test_omp_numba_env() -> None:
    """Set OpenMP/Numba defaults, preload Win32 DLL guards, and sync PYTEST_QT_API."""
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
    from iris_common import _win32_qt_dll_guard

    _win32_qt_dll_guard.preload_windows_system32_icu()
    preload_torch = getattr(
        _win32_qt_dll_guard, "preload_windows_torch_runtime_dlls", None
    )
    if sys.platform == "win32" and callable(preload_torch):
        preload_torch()
    _win32_qt_dll_guard.sync_pytest_qt_api_env()


_configure_test_omp_numba_env()
if sys.platform == "win32":
    try:
        threading.stack_size(4 * 1024 * 1024)
    except (ValueError, RuntimeError):
        pass

import pytest

from iris_common import install_umap_parametric_isolation_stub

install_umap_parametric_isolation_stub()


@pytest.fixture(autouse=True)
def _cleanup_qt_and_gc_between_tests():
    """Close orphaned top-level Qt widgets, flush C++ DeferredDelete, and run GC."""
    yield
    if not any(
        mod in sys.modules
        for mod in (
            "qtpy.QtWidgets",
            "PyQt6.QtWidgets",
            "PyQt5.QtWidgets",
            "PySide6.QtWidgets",
            "PySide2.QtWidgets",
        )
    ):
        return
    try:
        from qtpy.QtCore import QCoreApplication, QEvent
        from qtpy.QtWidgets import QApplication
    except Exception:
        return
    app = QApplication.instance()
    if app is None:
        return
    if "matplotlib.pyplot" in sys.modules:
        try:
            sys.modules["matplotlib.pyplot"].close("all")
        except Exception:
            pass
    ev_type = getattr(QEvent, "DeferredDelete", None) or QEvent.Type.DeferredDelete
    for _ in range(2):
        for widget in list(app.topLevelWidgets()):
            try:
                widget.close()
                widget.deleteLater()
            except RuntimeError:
                pass
        app.processEvents()
        QCoreApplication.sendPostedEvents(None, ev_type)
        app.processEvents()
    gc.collect()
    QCoreApplication.sendPostedEvents(None, ev_type)
    app.processEvents()


@pytest.fixture(scope="session")
def qapp():
    """Return the shared Qt QApplication instance for GUI tests."""
    from qtpy.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Return the root directory of the IRIS repository."""
    return _REPO_ROOT


@pytest.fixture(scope="session")
def iris_test_dir() -> Path:
    """Return the external IRIS_Test cohort directory (env override supported)."""
    env_val = os.environ.get("IRIS_TEST_DIR", "").strip()
    if env_val:
        return Path(env_val)
    return _REPO_ROOT.parent / "IRIS_Test"


@pytest.fixture(scope="session")
def iris_benchmarks_dir() -> Path:
    """Return the external IRIS_Benchmarks directory (env override supported)."""
    env_val = os.environ.get("IRIS_BENCHMARKS_DIR", "").strip()
    if env_val:
        return Path(env_val)
    return _REPO_ROOT.parent / "IRIS_Benchmarks"
