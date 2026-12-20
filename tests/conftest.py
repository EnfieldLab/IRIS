"""Shared pytest configuration, Qt application fixture, and portable data paths."""
from __future__ import annotations

import ast
import gc
import importlib.util
import os
import sys
import threading
from pathlib import Path

if "QT_API" not in os.environ:
    _detected_qt = "pyqt6"
    for _mod_name, _api_name in (
        ("PyQt6", "pyqt6"),
        ("PySide6", "pyside6"),
        ("PyQt5", "pyqt5"),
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

_MODULE_MARKERS: tuple[str, ...] = (
    "mod_core",
    "mod_segmentation",
    "mod_phenotyping",
    "mod_spatial",
    "mod_viewer",
)
_EXTERNAL_PHENOTYPER_FILES: frozenset[str] = frozenset(
    {
        "test_astir.py",
        "test_cellsighter.py",
        "test_maps.py",
        "test_nimbus.py",
        "test_stellar.py",
    }
)
_FILE_MODULE_MARKER: dict[str, str] = {
    "tests/common/test_tissue_classifier_hitl_export_and_sequential_segmentation.py": (
        "mod_segmentation"
    ),
    "tests/common/test_multiblock_hitl_and_spatial_reproducibility.py": "mod_phenotyping",
    "tests/common/test_publication_studio.py": "mod_spatial",
    "tests/viewer/test_data_adapter.py": "mod_core",
    "tests/viewer/test_multiformat_and_single_channel_loaders.py": "mod_core",
    "tests/viewer/test_segmentation_backends_and_pipeline.py": "mod_segmentation",
    "tests/viewer/test_segmentation_curation_and_studio.py": "mod_segmentation",
    "tests/viewer/test_artifact_qc_and_calibration.py": "mod_segmentation",
    "tests/viewer/test_manual_gating_and_phenotyper_gui.py": "mod_phenotyping",
    "tests/viewer/test_hitl_studio_and_canvas_grid.py": "mod_phenotyping",
}


def _resolve_module_marker(rel_posix: str) -> str:
    """Resolve deterministic 5-module CI suite marker for *rel_posix* with directory fallback."""
    mapped = _FILE_MODULE_MARKER.get(rel_posix)
    if mapped is not None:
        return mapped
    if rel_posix.startswith("tests/viewer/"):
        return "mod_viewer"
    if rel_posix.startswith(("tests/analyzer/", "tests/verification/")):
        return "mod_spatial"
    if rel_posix.startswith("tests/phenotyper/"):
        return "mod_phenotyping"
    return "mod_core"


def pytest_ignore_collect(collection_path: Path, config: pytest.Config) -> bool | None:
    """Skip importing external deep-phenotyper test files when deselected via -m."""
    if collection_path.name in _EXTERNAL_PHENOTYPER_FILES:
        markexpr = str(getattr(config.option, "markexpr", "") or "")
        if "not external_phenotyper" in markexpr:
            return True
    return None


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Assign every collected test item to exactly one of the 5 modular CI suites."""
    _ = config
    for item in items:
        item_path = Path(str(getattr(item, "path", item.fspath))).resolve()
        if item_path.name in _EXTERNAL_PHENOTYPER_FILES and not any(
            m.name == "external_phenotyper" for m in item.iter_markers()
        ):
            item.add_marker(pytest.mark.external_phenotyper)
        if any(m.name in _MODULE_MARKERS for m in item.iter_markers()):
            continue
        try:
            rel_posix = item_path.relative_to(_REPO_ROOT).as_posix()
        except ValueError:
            rel_posix = item_path.name
        item.add_marker(getattr(pytest.mark, _resolve_module_marker(rel_posix)))


@pytest.fixture(autouse=True)
def _cleanup_qt_and_gc_between_tests():
    """Close orphaned top-level Qt widgets, flush C++ DeferredDelete, and run smart GC."""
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
        gc.collect(0)
        return
    try:
        from qtpy.QtCore import QCoreApplication, QEvent
        from qtpy.QtWidgets import QApplication, QDialog, QMainWindow
    except Exception:
        gc.collect(0)
        return
    app = QApplication.instance()
    if app is None:
        gc.collect(0)
        return
    if "matplotlib.pyplot" in sys.modules:
        try:
            sys.modules["matplotlib.pyplot"].close("all")
        except Exception:
            pass
    ev_type = getattr(QEvent, "DeferredDelete", None) or QEvent.Type.DeferredDelete
    closed_window = False
    for _ in range(2):
        for widget in list(app.topLevelWidgets()):
            try:
                if bool(widget.property("_iris_keep_alive")):
                    continue
                if isinstance(widget, (QMainWindow, QDialog)) or widget.isVisible():
                    closed_window = True
                widget.close()
                widget.deleteLater()
            except RuntimeError:
                pass
        app.processEvents()
        QCoreApplication.sendPostedEvents(None, ev_type)
        app.processEvents()
    if closed_window:
        gc.collect()
        QCoreApplication.sendPostedEvents(None, ev_type)
        app.processEvents()
    else:
        gc.collect(0)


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
def repo_ast_cache(repo_root: Path) -> tuple[tuple[Path, str, ast.Module], ...]:
    """Parse and cache (path, text, ast_tree) once per session for src/, tests/, and scripts/."""
    py_files = (
        sorted((repo_root / "src").rglob("*.py"))
        + sorted((repo_root / "tests").rglob("*.py"))
        + sorted((repo_root / "scripts").rglob("*.py"))
    )
    cached: list[tuple[Path, str, ast.Module]] = []
    for py_path in py_files:
        text = py_path.read_text(encoding="utf-8")
        cached.append((py_path, text, ast.parse(text, filename=str(py_path))))
    return tuple(cached)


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
