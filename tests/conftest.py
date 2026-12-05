"""Shared pytest configuration, Qt application fixture, and portable data paths."""
from __future__ import annotations

import importlib.util
import os
import sys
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
if sys.platform in ("darwin", "win32"):
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]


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
