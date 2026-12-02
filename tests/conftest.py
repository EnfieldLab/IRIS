"""Shared pytest configuration, Qt application fixture, and portable data paths."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_API", "pyqt5")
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
