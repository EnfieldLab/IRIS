"""Cross-platform compatibility, Windows runtime simulation, and packaging verification tests."""
from __future__ import annotations

import ast
import ctypes
import importlib
import importlib.machinery
import importlib.metadata
import importlib.util
import io
import json
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path, PureWindowsPath
from typing import Any, List, Tuple

import numpy as np
import openpyxl
import pandas as pd
import pytest
import scipy
import yaml
from packaging.requirements import Requirement
from packaging.version import Version

try:
    import tomllib
except ImportError:  # pragma: no cover - Python 3.10 fallback
    import tomli as tomllib

from iris_analyzer import (
    SpatialBatchExportConfig,
    compute_cell_density,
    compute_cell_proportions,
    run_cozi_interactions,
    run_moving_window_cn,
    run_spatial_batch_export,
)
from iris_common import install_umap_parametric_isolation_stub
from iris_common.anndata_io import read_spatial_anndata, write_spatial_anndata
from iris_common.logging import iris_log
from iris_common.schema import ensure_canonical_dataframe
from iris_common.types import CellTypePanel, CellTypeRule, MarkerPanel
from iris_common.widgets.publication_studio import (
    append_excel_sheets,
    export_source_data_excel,
)
from iris_phenotyper import (
    HITLEnsemblePhenotyper,
    PhenotypingPredictionResult,
    build_knn_indices_and_distances,
    build_umap_connectivities,
    run_leiden,
)
from iris_phenotyper.hitl_ensemble import build_prior_from_rules
from iris_phenotyper.hitl_ensemble.stage2_models import (
    TemperatureCalibrator,
    _clamp_estimator_omp_threads,
    build_model,
)
from iris_viewer.app.services.multi_sample_service import get_sample_sub_df
from iris_viewer.core.state import ViewerAppState
from iris_viewer.engine.segmentation import (
    _build_setup_subprocess_env,
    configure_segmentation_env,
    diagnose_segmentation_backends,
)
from iris_viewer.engine.segmentation.stardist_backend import _load_stardist_pretrained_safe
from iris_viewer.io.loaders import discover_image_files
from iris_viewer.main import _configure_runtime_env, collect_runtime_info

_POSIX_MODULES = frozenset(
    {"fcntl", "pwd", "grp", "resource", "termios", "pty", "posix", "posixpath"}
)
_POSIX_OS_ATTRS = frozenset(
    {
        "uname",
        "fork",
        "geteuid",
        "getuid",
        "getegid",
        "getgid",
        "getgroups",
        "getpgid",
        "getpgrp",
        "getsid",
        "setsid",
        "setuid",
        "seteuid",
        "setgid",
        "setegid",
        "chown",
        "fchown",
        "lchown",
        "chroot",
        "fchmod",
        "lchmod",
        "mkfifo",
        "mknod",
        "statvfs",
        "fstatvfs",
        "forkpty",
        "killpg",
        "nice",
        "wait",
        "wait3",
        "wait4",
        "WIFEXITED",
        "WEXITSTATUS",
        "sched_getaffinity",
    }
)
_EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")
_DIVIDER_RE = re.compile(r"^\s*#\s*(?:-{3,}|={3,}|~{3,}|\u2500{3,}|\u2550{3,})\s*$")
_UNDERLINE_RE = re.compile(r"^\s*(?:-{3,}|={3,}|~{3,}|\u2500{3,}|\u2550{3,})\s*$")
_USER_HOME_RE = re.compile(r"/" + r"Users/[A-Za-z0-9_.-]+")

_RUNTIME_ENV_KEYS: Tuple[str, ...] = (
    "IRIS_DATA_DIR",
    "KERAS_HOME",
    "MPLBACKEND",
    "KMP_DUPLICATE_LIB_OK",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_THREADING_LAYER",
    "NUMBA_NUM_THREADS",
    "CELLPOSE_LOCAL_MODELS_PATH",
    "INSTANSEG_MODEL_PATH",
    "INSTANSEG_BIOIMAGEIO_PATH",
    "TORCH_HOME",
    "HF_HOME",
)
_SINGLE_THREAD_ENV_KEYS: Tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
)
_HOST_OMP_SUBPROCESS_VERIFIED: bool = False


def _is_binary_open_call(node: ast.Call) -> bool:
    """Return True when an ``open(...)`` call specifies a binary file mode."""
    mode_val = ""
    if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant):
        if isinstance(node.args[1].value, str):
            mode_val = node.args[1].value
    for kw in node.keywords:
        if kw.arg == "mode" and isinstance(kw.value, ast.Constant):
            if isinstance(kw.value.value, str):
                mode_val = kw.value.value
    return "b" in mode_val


def _has_open_encoding(node: ast.Call) -> bool:
    """Return True when an ``open(...)`` call explicitly specifies ``encoding``."""
    return any(kw.arg == "encoding" for kw in node.keywords) or len(node.args) >= 4


def _clear_runtime_env_vars(monkeypatch: pytest.MonkeyPatch, *, keep_mpl: bool = False) -> None:
    """Remove runtime cache and threading env overrides for clean environment simulation."""
    for var in _RUNTIME_ENV_KEYS:
        if keep_mpl and var == "MPLBACKEND":
            continue
        monkeypatch.delenv(var, raising=False)


def _make_synthetic_pe32plus_exe(exe_path: Path, initial_stack_reserve: int) -> Tuple[Path, int]:
    """Create a minimal PE32+ executable header file for stack-reserve patch testing."""
    pe_offset = 0x80
    opt_offset = pe_offset + 24
    stack_offset = opt_offset + 72
    buf = bytearray(1024)
    buf[0:2] = b"MZ"
    struct.pack_into("<I", buf, 0x3C, pe_offset)
    buf[pe_offset : pe_offset + 4] = b"PE\x00\x00"
    struct.pack_into("<H", buf, opt_offset, 0x020B)
    struct.pack_into("<Q", buf, stack_offset, initial_stack_reserve)
    exe_path.write_bytes(bytes(buf))
    return exe_path, stack_offset


def _patch_pe32plus_stack_reserve(
    exe_path: Path,
    target_stack: int = 8 * 1024 * 1024,
) -> Tuple[int, int]:
    """Validate PE32+ magic and patch ``SizeOfStackReserve`` at ``peOffset + 24 + 72``."""
    data = bytearray(exe_path.read_bytes())
    pe_offset = struct.unpack_from("<I", data, 0x3C)[0]
    if data[pe_offset : pe_offset + 4] != b"PE\x00\x00":
        raise ValueError(f"Invalid PE signature in {exe_path}")
    opt_offset = pe_offset + 24
    magic = struct.unpack_from("<H", data, opt_offset)[0]
    if magic != 0x020B:
        raise ValueError(f"Expected PE32+ (0x020B), got 0x{magic:04X}")
    stack_offset = opt_offset + 72
    before = struct.unpack_from("<Q", data, stack_offset)[0]
    struct.pack_into("<Q", data, stack_offset, target_stack)
    exe_path.write_bytes(bytes(data))
    after = struct.unpack_from("<Q", exe_path.read_bytes(), stack_offset)[0]
    if after != target_stack:
        raise AssertionError(f"Failed to verify SizeOfStackReserve update: {after} != {target_stack}")
    return before, after


def _make_readiness_cohort(
    n_per_core: int = 60,
    n_cores: int = 4,
    seed: int = 42,
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """Build deterministic multi-sample single-cell cohort data with 4 lineage phenotypes."""
    rng = np.random.default_rng(seed)
    markers = ["CD3", "CD4", "CD8", "CD20", "CK"]
    cell_types = ["CD4+ T cells", "CD8+ T cells", "B cells", "Epithelial cells"]
    profiles = {
        "CD4+ T cells": (24.0, 22.0, 0.5, 0.5, 0.5),
        "CD8+ T cells": (24.0, 0.5, 22.0, 0.5, 0.5),
        "B cells": (0.5, 0.5, 0.5, 26.0, 0.5),
        "Epithelial cells": (0.5, 0.5, 0.5, 0.5, 28.0),
    }

    rows: List[dict[str, Any]] = []
    for c_idx in range(n_cores):
        sample_name = f"Core_{c_idx + 1}"
        for obj_id in range(1, n_per_core + 1):
            ct = cell_types[(obj_id - 1) % len(cell_types)]
            sig = profiles[ct]
            rows.append(
                {
                    "Image": sample_name,
                    "ObjectNumber": obj_id,
                    "Pos_X": float(15.0 + (obj_id % 10) * 18.0 + rng.normal(0.0, 1.0)),
                    "Pos_Y": float(15.0 + (obj_id // 10) * 18.0 + rng.normal(0.0, 1.0)),
                    "area": float(rng.uniform(70.0, 140.0)),
                    "perimeter": float(rng.uniform(32.0, 44.0)),
                    "major_axis_length": float(rng.uniform(11.0, 16.0)),
                    "minor_axis_length": float(rng.uniform(7.5, 10.5)),
                    "eccentricity": float(rng.uniform(0.3, 0.75)),
                    "DAPI_mean": float(rng.normal(30.0, 3.0)),
                    "CD3_mean": max(0.05, float(rng.normal(sig[0], 2.0))),
                    "CD4_mean": max(0.05, float(rng.normal(sig[1], 2.0))),
                    "CD8_mean": max(0.05, float(rng.normal(sig[2], 2.0))),
                    "CD20_mean": max(0.05, float(rng.normal(sig[3], 2.0))),
                    "CK_mean": max(0.05, float(rng.normal(sig[4], 2.0))),
                }
            )
    return pd.DataFrame(rows), markers, cell_types


def _run_gating_clustering_hitl_pipeline(
    raw_df: pd.DataFrame,
    markers: List[str],
    cell_types: List[str],
) -> Tuple[pd.DataFrame, CellTypePanel, PhenotypingPredictionResult]:
    """Run canonicalization, Manual Gating panel setup, kNN/UMAP/Leiden, and HITL Ensemble."""
    canon_df = ensure_canonical_dataframe(raw_df, include_markers=True)
    assert {"Image", "ObjectNumber", "Pos_X", "Pos_Y"}.issubset(canon_df.columns)
    assert len(canon_df) == len(raw_df)

    marker_panel = MarkerPanel(markers=markers, nuclear_channel=0)
    panel = CellTypePanel(
        rules=[
            CellTypeRule("CD4+ T cells", markers_positive=["CD3", "CD4"]),
            CellTypeRule("CD8+ T cells", markers_positive=["CD3", "CD8"]),
            CellTypeRule("B cells", markers_positive=["CD20"]),
            CellTypeRule("Epithelial cells", markers_positive=["CK"]),
        ]
    )
    assert panel.cell_types == cell_types
    astir_dict = panel.to_astir_dict(marker_panel)
    assert set(astir_dict["cell_types"].keys()) == set(cell_types)
    anchor_df = panel.to_celesta_anchor_matrix(marker_panel)
    assert anchor_df.loc["CD4+ T cells", "CD3"] == 1

    prior = build_prior_from_rules(panel, markers)
    assert list(prior.index) == cell_types

    feat_mat = canon_df[[f"{m}_mean" for m in markers]].to_numpy(dtype=np.float32)
    knn_idx, knn_dist = build_knn_indices_and_distances(feat_mat, n_neighbors=10)
    assert knn_idx.shape == (len(canon_df), 10)
    assert knn_dist.shape == (len(canon_df), 10)
    umap_conn = build_umap_connectivities(knn_idx, knn_dist)
    assert umap_conn.shape == (len(canon_df), len(canon_df))
    assert float((umap_conn - umap_conn.T).power(2).sum()) < 1e-8
    leiden_labels = run_leiden(feat_mat, n_neighbors=10, resolution=0.6, random_state=42)
    assert leiden_labels.shape == (len(canon_df),)
    assert len(np.unique(leiden_labels)) >= 2

    adapter = HITLEnsemblePhenotyper(
        prior=prior,
        mode="fast_preset",
        run_outer_cv=False,
        model_names=("xgboost", "lightgbm", "catboost"),
        min_cells_per_type=20,
        imbalance_strategy="smote",
        boosting_max_rounds=60,
        early_stopping_rounds=10,
    )
    assert adapter.is_available() is True
    adapter.fit(raw_df, prior=prior)
    pred = adapter.predict(raw_df)
    pred.validate()
    assert len(pred.labels) == len(canon_df)
    assert set(cell_types).issubset(set(pred.labels.astype(str).unique()))

    canon_df = canon_df.copy()
    canon_df["cell_type"] = pred.labels.to_numpy()
    canon_df["leiden_cluster"] = leiden_labels
    return canon_df, panel, pred


def test_static_cross_platform_ast_and_hygiene_audit(
    repo_root: Path,
    repo_ast_cache: tuple[tuple[Path, str, ast.Module], ...],
) -> None:
    """Audit src/, scripts/, and tests/ for POSIX-only APIs, encoding, OpenMP guards, and hygiene."""
    src_root = repo_root / "src"
    scripts_root = repo_root / "scripts"

    posix_hits: List[str] = []
    missing_encoding_hits: List[str] = []
    darwin_only_hits: List[str] = []
    user_path_hits: List[str] = []
    divider_hits: List[str] = []
    underline_hits: List[str] = []
    emoji_hits: List[str] = []

    for py_path, text, tree in repo_ast_cache:
        rel = str(py_path.relative_to(repo_root))
        is_src_or_script = src_root in py_path.parents or scripts_root in py_path.parents

        if _EMOJI_RE.search(text):
            emoji_hits.append(rel)
        if _USER_HOME_RE.search(text):
            user_path_hits.append(rel)

        for lineno, line in enumerate(text.splitlines(), start=1):
            if _DIVIDER_RE.match(line):
                divider_hits.append(f"{rel}:{lineno}")

        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                doc = ast.get_docstring(node, clean=False)
                if doc:
                    for doc_line in doc.splitlines():
                        if _UNDERLINE_RE.match(doc_line):
                            underline_hits.append(f"{rel}:{getattr(node, 'lineno', 1)}")
                            break

            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in _POSIX_MODULES:
                        posix_hits.append(f"{rel}:{node.lineno}:{alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[0] in _POSIX_MODULES:
                    posix_hits.append(f"{rel}:{node.lineno}:{node.module}")
                if node.module == "os":
                    for alias in node.names:
                        if alias.name in _POSIX_OS_ATTRS:
                            posix_hits.append(f"{rel}:{node.lineno}:os.{alias.name}")
                if node.module == "signal":
                    for alias in node.names:
                        if alias.name == "SIGKILL":
                            posix_hits.append(f"{rel}:{node.lineno}:signal.SIGKILL")
            elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                if node.value.id == "os" and node.attr in _POSIX_OS_ATTRS:
                    posix_hits.append(f"{rel}:{node.lineno}:os.{node.attr}")
                if node.value.id == "signal" and node.attr == "SIGKILL":
                    posix_hits.append(f"{rel}:{node.lineno}:signal.SIGKILL")

            if is_src_or_script and isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Attribute) and func.attr in ("read_text", "write_text"):
                    if not any(kw.arg == "encoding" for kw in node.keywords):
                        missing_encoding_hits.append(f"{rel}:{node.lineno}:{func.attr}")
                elif isinstance(func, ast.Name) and func.id == "open":
                    if not _is_binary_open_call(node) and not _has_open_encoding(node):
                        missing_encoding_hits.append(f"{rel}:{node.lineno}:open")

            if isinstance(node, ast.Compare):
                is_platform_cmp = any(
                    isinstance(n, ast.Attribute)
                    and isinstance(n.value, ast.Name)
                    and n.value.id == "sys"
                    and n.attr == "platform"
                    for n in ast.walk(node)
                )
                if is_platform_cmp:
                    str_consts = {
                        c.value
                        for c in ast.walk(node)
                        if isinstance(c, ast.Constant) and isinstance(c.value, str)
                    }
                    if "darwin" in str_consts and "win32" not in str_consts:
                        darwin_only_hits.append(f"{rel}:{node.lineno}")

    assert posix_hits == [], f"POSIX-only imports/attrs found: {posix_hits}"
    assert missing_encoding_hits == [], f"Text I/O missing encoding=: {missing_encoding_hits}"
    assert darwin_only_hits == [], f"darwin-only platform guards: {darwin_only_hits}"
    assert user_path_hits == [], f"Hardcoded /Users/ paths found: {user_path_hits}"
    assert divider_hits == [], f"Comment dividers found: {divider_hits}"
    assert underline_hits == [], f"Docstring underlines found: {underline_hits}"
    assert emoji_hits == [], f"Emojis found: {emoji_hits}"


def test_core_module_docstrings_have_no_boilerplate(repo_root: Path) -> None:
    """Verify iris_analyzer and iris_common core docstrings avoid verbose boilerplate."""
    core_files = [
        repo_root / "src" / "iris_analyzer" / "__init__.py",
        repo_root / "src" / "iris_analyzer" / "density.py",
        repo_root / "src" / "iris_analyzer" / "proportion.py",
        repo_root / "src" / "iris_analyzer" / "graph.py",
        repo_root / "src" / "iris_analyzer" / "interactions.py",
        repo_root / "src" / "iris_analyzer" / "neighborhoods.py",
        repo_root / "src" / "iris_common" / "__init__.py",
        repo_root / "src" / "iris_common" / "logging.py",
        repo_root / "src" / "iris_common" / "schema.py",
        repo_root / "src" / "iris_common" / "engine" / "statistics.py",
    ]
    banned_phrases = ("Exposes the headless", "Headless-safe")
    hits: List[str] = []
    for fpath in core_files:
        text = fpath.read_text(encoding="utf-8")
        for phrase in banned_phrases:
            if phrase.lower() in text.lower():
                hits.append(f"{fpath.relative_to(repo_root)}:{phrase}")
    assert hits == [], f"Found boilerplate docstring phrases: {hits}"


def test_iris_log_unicode_safe_on_strict_cp1252_and_ascii_streams() -> None:
    """Verify iris_log never raises UnicodeEncodeError on strict cp1252 or ascii consoles."""
    msg = "Scale 0.325 \u00b5m/px \u2014 A \u2194 B (100 \u00b5m\u00b2)"

    for enc in ("cp1252", "ascii"):
        raw_buf = io.BytesIO()
        stream = io.TextIOWrapper(raw_buf, encoding=enc, errors="strict", write_through=True)
        returned = iris_log("IRIS-Analyzer", "Density", msg, file=stream)
        assert returned == f"[IRIS-Analyzer] [Density] {msg}"
        decoded = raw_buf.getvalue().decode(enc, errors="strict")
        assert "[IRIS-Analyzer] [Density] Scale 0.325" in decoded


def test_configure_runtime_env_simulated_windows(monkeypatch, tmp_path: Path) -> None:
    """Verify _configure_runtime_env sets OpenMP guards and LOCALAPPDATA caches on win32."""
    local_app = tmp_path / "LocalAppData"
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("LOCALAPPDATA", str(local_app))
    _clear_runtime_env_vars(monkeypatch, keep_mpl=True)

    _configure_runtime_env()

    assert os.environ["KMP_DUPLICATE_LIB_OK"] == "TRUE"
    assert os.environ["OMP_NUM_THREADS"] == "1"
    expected_root = local_app / "iris"
    assert Path(os.environ["CELLPOSE_LOCAL_MODELS_PATH"]) == expected_root / "cellpose"
    assert Path(os.environ["INSTANSEG_MODEL_PATH"]) == expected_root / "instanseg_models"
    assert Path(os.environ["TORCH_HOME"]) == expected_root / "torch"
    assert Path(os.environ["HF_HOME"]) == expected_root / "huggingface"
    assert Path(os.environ["CELLPOSE_LOCAL_MODELS_PATH"]).is_dir()


def test_discover_image_files_ignores_office_and_os_artifacts(tmp_path: Path) -> None:
    """Verify discover_image_files skips Excel ~$ locks, .DS_Store, Thumbs.db, and desktop.ini."""
    (tmp_path / "Sample_image.tiff").write_bytes(b"TIFF")
    (tmp_path / "~$Sample_image.tiff").write_bytes(b"LOCK")
    (tmp_path / ".DS_Store").write_bytes(b"MAC")
    (tmp_path / "Thumbs.db").write_bytes(b"WIN")
    (tmp_path / "desktop.ini").write_text("[.ShellClassInfo]\n", encoding="utf-8")

    discovered = discover_image_files(tmp_path)
    assert list(discovered.keys()) == ["Sample"]
    assert discovered["Sample"].name == "Sample_image.tiff"


def test_get_sample_sub_df_exact_tma_rxcx_boundary() -> None:
    """Verify r1c1 never collides with r1c10 in get_sample_sub_df."""
    df = pd.DataFrame(
        {
            "Image": [
                "A1_r1c1_ALL_NM_image.tiff",
                "A1_r1c1_ALL_NM_image.tiff",
                "A1_r1c10_ALL_NM_image.tiff",
                "A1_r1c10_ALL_NM_image.tiff",
                "A1_r1c10_ALL_NM_image.tiff",
            ],
            "Pos_X": [10.0, 20.0, 30.0, 40.0, 50.0],
            "Pos_Y": [15.0, 25.0, 35.0, 45.0, 55.0],
        }
    )

    sub_r1c1 = get_sample_sub_df(df, "r1c1")
    sub_r1c10 = get_sample_sub_df(df, "r1c10")
    sub_full_1 = get_sample_sub_df(df, "A1_r1c1_ALL_NM")
    sub_full_10 = get_sample_sub_df(df, "A1_r1c10_ALL_NM")

    assert len(sub_r1c1) == 2
    assert set(sub_r1c1["Image"]) == {"A1_r1c1_ALL_NM_image.tiff"}
    assert len(sub_r1c10) == 3
    assert set(sub_r1c10["Image"]) == {"A1_r1c10_ALL_NM_image.tiff"}
    assert len(sub_full_1) == 2
    assert len(sub_full_10) == 3


def test_excel_exports_leave_zero_leaked_file_handles(tmp_path: Path) -> None:
    """Verify export_source_data_excel and append_excel_sheets allow immediate replace and unlink."""
    summary_df = pd.DataFrame({"Group": ["A", "B"], "Mean": [1.5, 2.5]})
    extra_df = pd.DataFrame({"Sample": ["S1"], "Area_um2": [1000.0]})

    out_path = export_source_data_excel(
        tmp_path / "source.xlsx",
        summary_df=summary_df,
    )
    append_excel_sheets(out_path, {"ROI_Areas": extra_df})

    wb = openpyxl.load_workbook(out_path, read_only=True)
    try:
        assert "Summary_Data" in wb.sheetnames
        assert "ROI_Areas" in wb.sheetnames
    finally:
        wb.close()

    moved_path = tmp_path / "moved_source.xlsx"
    os.replace(out_path, moved_path)
    assert moved_path.is_file()
    assert not out_path.exists()
    moved_path.unlink()
    assert not moved_path.exists()


def test_packaging_configs_and_ci_workflow_valid(repo_root: Path) -> None:
    """Validate pyproject.toml, requirements.txt, environment.yml, and .github/workflows/ci.yml."""
    pyproject_data = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    project = pyproject_data["project"]
    assert project["version"] == "1.0.0"
    assert (
        project["entry-points"]["pytest11"]["iris_win32_qt_guard"]
        == "iris_common._win32_qt_dll_guard"
    )
    assert "qt_api" not in pyproject_data["tool"]["pytest"]["ini_options"]

    core_reqs = [Requirement(spec) for spec in project["dependencies"]]
    assert any(r.name.lower() == "napari" for r in core_reqs)
    zarr_core = [r for r in core_reqs if r.name.lower() == "zarr"]
    assert len(zarr_core) == 1
    assert zarr_core[0].specifier.contains(Version("2.16"))
    assert not zarr_core[0].specifier.contains(Version("2.15"))
    assert zarr_core[0].specifier.contains(Version("2.18.3"))
    assert not zarr_core[0].specifier.contains(Version("3.0.0"))
    pyqt6_core = [r for r in core_reqs if r.name.lower() == "pyqt6"]
    assert len(pyqt6_core) == 1
    assert pyqt6_core[0].specifier.contains(Version("6.5"))
    assert not pyqt6_core[0].specifier.contains(Version("6.4"))

    def _assert_scipy_platform_pins(reqs: List[Requirement]) -> None:
        scipy_reqs = [r for r in reqs if r.name.lower() == "scipy"]
        assert len(scipy_reqs) == 2
        for py_ver in ("3.10", "3.11", "3.12"):
            darwin_env = {"sys_platform": "darwin", "python_version": py_ver}
            darwin_active = [
                r for r in scipy_reqs if r.marker is None or r.marker.evaluate(darwin_env)
            ]
            assert darwin_active
            assert all(r.specifier.contains(Version("1.14.1")) for r in darwin_active)
            for rejected in ("1.13.1", "1.15.0", "1.15.3", "1.16.3", "1.17.1", "1.18.1"):
                assert not all(r.specifier.contains(Version(rejected)) for r in darwin_active)
        for non_darwin in ("win32", "linux"):
            other_env = {"sys_platform": non_darwin, "python_version": "3.10"}
            other_active = [
                r for r in scipy_reqs if r.marker is None or r.marker.evaluate(other_env)
            ]
            assert other_active
            for accepted in ("1.14.0", "1.14.1", "1.15.3"):
                assert all(r.specifier.contains(Version(accepted)) for r in other_active)
            assert not all(r.specifier.contains(Version("1.13.1")) for r in other_active)

    _assert_scipy_platform_pins(core_reqs)

    extras = project["optional-dependencies"]
    hitl_names = {Requirement(spec).name.lower() for spec in extras["hitl"]}
    assert {
        "xgboost",
        "catboost",
        "lightgbm",
        "optuna",
        "imbalanced-learn",
    }.issubset(hitl_names)

    all_reqs = [Requirement(spec) for spec in extras["all"]]
    all_names = {r.name.lower() for r in all_reqs}
    assert {
        "opencv-python-headless",
        "tqdm",
        "requests",
        "imbalanced-learn",
    }.issubset(all_names)
    assert "astir" not in all_names
    assert "squidpy" not in all_names
    assert "cellsam" not in all_names

    for seg_extra in ("instanseg", "segmentation"):
        seg_names = {Requirement(spec).name.lower() for spec in extras[seg_extra]}
        assert {"requests", "tqdm"}.issubset(seg_names)

    dev_names = {Requirement(spec).name.lower() for spec in extras["dev"]}
    assert "tomli" in dev_names

    cs_names = {Requirement(spec).name.lower() for spec in extras["cellsighter"]}
    assert "opencv-python-headless" in cs_names

    tf_reqs = [r for r in all_reqs if r.name.lower() == "tensorflow"]
    assert len(tf_reqs) == 1
    assert tf_reqs[0].marker is not None
    assert "win32" in str(tf_reqs[0].marker) and "ARM64" in str(tf_reqs[0].marker)

    for group_specs in extras.values():
        for spec in group_specs:
            Requirement(spec)

    req_lines = (repo_root / "requirements.txt").read_text(encoding="utf-8").splitlines()
    parsed_reqs: List[Requirement] = []
    for raw in req_lines:
        stripped = raw.strip()
        if not stripped or stripped.startswith("#") or stripped == "-e .":
            continue
        parsed_reqs.append(Requirement(stripped))
    assert len(parsed_reqs) >= 15
    req_zarr = [r for r in parsed_reqs if r.name.lower() == "zarr"]
    assert len(req_zarr) == 1
    assert req_zarr[0].specifier.contains(Version("2.16"))
    assert not req_zarr[0].specifier.contains(Version("2.15"))
    assert not req_zarr[0].specifier.contains(Version("3.0.0"))
    req_pyqt6 = [r for r in parsed_reqs if r.name.lower() == "pyqt6"]
    assert len(req_pyqt6) == 1
    assert req_pyqt6[0].specifier.contains(Version("6.5"))
    _assert_scipy_platform_pins(parsed_reqs)

    env_text = (repo_root / "environment.yml").read_text(encoding="utf-8")
    assert not any(line.strip() == "---" for line in env_text.splitlines())
    env_cfg = yaml.safe_load(env_text)
    assert env_cfg["name"] == "iris"
    assert env_cfg["channels"] == ["conda-forge", "nodefaults"]
    conda_deps = env_cfg["dependencies"]
    str_deps = [d for d in conda_deps if isinstance(d, str)]
    for expected_dep in (
        "python=3.10",
        "pip",
        "scipy>=1.14.1,<1.15",
        "shapely>=2.0",
        "openpyxl>=3.1",
        "anndata>=0.10,<0.12",
        "pyarrow>=12.0",
        "imagecodecs",
        "zarr>=2.16,<3",
        "xgboost>=2.0",
        "lightgbm>=4.0",
        "imbalanced-learn>=0.11",
    ):
        assert expected_dep in str_deps

    readme_text = (repo_root / "README.md").read_text(encoding="utf-8")
    assert "scipy (`>=1.14.1,<1.15` on macOS; `>=1.14.0` elsewhere)" in readme_text
    assert "zarr (`>=2.16,<3`)" in readme_text
    assert "PyQt6 (`>=6.5`)" in readme_text

    if platform.system() == "Darwin" and shutil.which("otool"):
        assert scipy.__file__ is not None
        so_files = sorted(Path(scipy.__file__).resolve().parent.rglob("*.so"))
        assert so_files
        otool_proc = subprocess.run(
            ["otool", "-l", *[str(p) for p in so_files]],
            check=True,
            capture_output=True,
            text=True,
        )
        bad_thread_bss: List[str] = []
        current_so = ""
        otool_lines = otool_proc.stdout.splitlines()
        for idx, line in enumerate(otool_lines):
            if not line.startswith((" ", "\t")) and line.endswith(":"):
                current_so = line[:-1]
            elif line.strip() == "sectname __thread_bss":
                offset_val: int | None = None
                for field in otool_lines[idx + 1 : idx + 12]:
                    stripped_field = field.strip()
                    if not field.startswith((" ", "\t")) or stripped_field.startswith(
                        ("Section", "Load command")
                    ):
                        break
                    if stripped_field.startswith("offset "):
                        offset_val = int(stripped_field.split()[1], 0)
                        break
                assert offset_val is not None, f"Missing offset in __thread_bss of {current_so}"
                if offset_val != 0:
                    bad_thread_bss.append(f"{current_so}:offset={offset_val}")
        assert bad_thread_bss == [], f"Non-zero Mach-O __thread_bss offsets: {bad_thread_bss}"

    pip_blocks = [d["pip"] for d in conda_deps if isinstance(d, dict) and "pip" in d]
    assert len(pip_blocks) == 1
    pip_specs = pip_blocks[0]
    assert "-r requirements.txt" in pip_specs
    pip_reqs = [Requirement(s) for s in pip_specs if s != "-r requirements.txt"]
    pip_names = {r.name.lower() for r in pip_reqs}
    assert {
        "torch",
        "torchvision",
        "cellpose",
        "instanseg-torch",
        "stardist",
        "csbdeep",
        "keras",
        "tensorflow",
        "catboost",
        "optuna",
        "opencv-python-headless",
        "requests",
        "tqdm",
    }.issubset(pip_names)

    ci_text = (repo_root / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert not any(line.strip() == "---" for line in ci_text.splitlines())
    ci_cfg = yaml.safe_load(ci_text)
    ci_on = ci_cfg.get("on") if "on" in ci_cfg else ci_cfg.get(True, {})
    push_branches = ci_on.get("push", {}).get("branches", [])
    assert "main" in push_branches
    assert "feat/**" in push_branches
    pr_branches = ci_on.get("pull_request", {}).get("branches", [])
    assert "main" in pr_branches
    assert "workflow_dispatch" in ci_on

    concurrency = ci_cfg.get("concurrency", {})
    assert concurrency.get("cancel-in-progress") is True
    assert "github.workflow" in str(concurrency.get("group", ""))

    jobs = ci_cfg["jobs"]
    lint_steps = "\n".join(step.get("run", "") for step in jobs["lint"]["steps"])
    assert "ruff check src tests scripts" in lint_steps
    assert "Users/" in lint_steps

    changes_job = jobs["changes"]
    assert changes_job.get("runs-on") == "ubuntu-latest"
    assert changes_job.get("outputs", {}).get("code") == "${{ steps.filter.outputs.code }}"
    changes_steps = changes_job["steps"]
    assert changes_steps[0].get("uses", "").startswith("actions/checkout@")
    assert changes_steps[0].get("with", {}).get("fetch-depth") == 0
    filter_steps = [step for step in changes_steps if step.get("id") == "filter"]
    assert len(filter_steps) == 1

    test_job = jobs["test"]
    test_needs = test_job.get("needs", [])
    if isinstance(test_needs, str):
        test_needs = [test_needs]
    assert {"lint", "changes"}.issubset(set(test_needs))
    test_if = str(test_job.get("if", ""))
    assert "needs.changes.outputs.code" in test_if
    assert "workflow_dispatch" in test_if
    matrix = test_job["strategy"]["matrix"]
    assert {"macos-latest", "windows-latest"}.issubset(matrix["os"])
    assert matrix["python-version"] == ["3.10"]
    assert test_job.get("defaults", {}).get("run", {}).get("shell") == "bash -el {0}"

    test_env = test_job["env"]
    assert test_env.get("QT_QPA_PLATFORM") != "offscreen"
    assert test_env.get("QT_API") == "pyqt6"
    assert test_env.get("PYTEST_QT_API") == "pyqt6"
    assert test_env.get("MPLBACKEND") == "Agg"
    assert test_env.get("KMP_DUPLICATE_LIB_OK") == "TRUE"
    assert test_env.get("NUMBA_THREADING_LAYER") == "workqueue"
    for thread_var in _SINGLE_THREAD_ENV_KEYS:
        assert test_env.get(thread_var) == "1"
    assert test_env.get("PYTHONUTF8") == "1"
    assert test_env.get("PYTHONFAULTHANDLER") == "1"
    assert test_env.get("PYTHONUNBUFFERED") == "1"

    test_steps = test_job["steps"]
    uses_steps = [step.get("uses", "") for step in test_steps]
    mamba_steps = [
        step for step in test_steps if step.get("uses", "").startswith("mamba-org/setup-micromamba")
    ]
    assert len(mamba_steps) == 1
    assert mamba_steps[0]["with"]["environment-file"] == "environment.yml"
    assert mamba_steps[0]["with"]["environment-name"] == "iris"
    assert mamba_steps[0]["with"]["init-shell"] == "bash"
    assert any(u.startswith("pyvista/setup-headless-display-action") for u in uses_steps)
    seg_cache_steps = [step for step in test_steps if step.get("id") == "seg-cache"]
    assert len(seg_cache_steps) == 1
    assert any(
        step.get("uses", "").startswith("actions/cache@")
        and "pip_iris" in str(step.get("with", {}).get("path", ""))
        for step in test_steps
    )

    test_runs = "\n".join(step.get("run", "") for step in test_steps)
    assert "Set-DisplayResolution" not in test_runs
    assert "PIP_CACHE_DIR=" in test_runs
    install_lines = [
        line for line in test_runs.splitlines() if "pip install" in line and "-e" in line
    ]
    assert install_lines, "Expected editable pip install step in jobs.test"
    install_cmd = "\n".join(install_lines)
    assert "hitl" in install_cmd
    assert "segmentation" in install_cmd
    assert "dev" in install_cmd
    assert "cellsighter" not in install_cmd
    assert "nimbus" not in install_cmd

    assert "--download-weights" in test_runs
    assert "--check-only" in test_runs
    assert "SizeOfStackReserve" in test_runs
    assert "PyQt6.QtCore" in test_runs
    assert "GITHUB_STEP_SUMMARY" in test_runs
    assert "test_segmentation_backends_and_pipeline.py" not in test_runs
    pytest_line_re = re.compile(r"^\s*(?:python(?:3)?\s+-m\s+)?pytest(?:\s|$)")
    pytest_lines = [
        line for line in test_runs.splitlines() if pytest_line_re.match(line)
    ]
    assert len(pytest_lines) == 5, f"Expected 5 modular pytest steps, got {len(pytest_lines)}"
    pytest_cmd = "\n".join(pytest_lines)
    assert "python -m pytest" in pytest_cmd
    assert "not external_phenotyper" in pytest_cmd
    assert "not slow_regression" in pytest_cmd
    for mod_marker in (
        "mod_core",
        "mod_segmentation",
        "mod_phenotyping",
        "mod_spatial",
        "mod_viewer",
    ):
        assert mod_marker in pytest_cmd

    pytest_markers = (
        pyproject_data.get("tool", {})
        .get("pytest", {})
        .get("ini_options", {})
        .get("markers", [])
    )
    for expected_marker in (
        "external_phenotyper:",
        "slow_regression:",
        "mod_core:",
        "mod_segmentation:",
        "mod_phenotyping:",
        "mod_spatial:",
        "mod_viewer:",
    ):
        assert any(str(m).startswith(expected_marker) for m in pytest_markers)


def test_ci_changes_filter_docs_only_vs_code(repo_root: Path, tmp_path: Path) -> None:
    """Verify CI jobs.changes filter script and jobs.lint doc hygiene script directly."""
    import textwrap

    ci_cfg = yaml.safe_load((repo_root / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    filter_step = next(
        s for s in ci_cfg["jobs"]["changes"]["steps"] if s.get("id") == "filter"
    )
    raw_run = filter_step["run"]
    filter_py = textwrap.dedent(
        raw_run.split("python3 - <<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
    )

    git_repo = tmp_path / "repo"
    git_repo.mkdir()

    def _git(*args: str) -> str:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(git_repo),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        return proc.stdout.strip()

    _git("init")
    _git("config", "user.name", "IRIS CI Test")
    _git("config", "user.email", "iris-ci@example.com")

    (git_repo / "src").mkdir()
    (git_repo / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")
    (git_repo / "README.md").write_text("# IRIS\n", encoding="utf-8")
    _git("add", ".")
    _git("commit", "-m", "initial commit")
    c1 = _git("rev-parse", "HEAD")

    def _run_filter(
        event_name: str,
        *,
        pr_base: str = "",
        push_before: str = "",
    ) -> str:
        out_file = tmp_path / f"gh_out_{event_name}_{pr_base[:6]}_{push_before[:6]}.txt"
        out_file.write_text("", encoding="utf-8")
        env = dict(os.environ)
        env["EVENT_NAME"] = event_name
        env["PR_BASE_SHA"] = pr_base
        env["PUSH_BEFORE_SHA"] = push_before
        env["GITHUB_OUTPUT"] = str(out_file)
        subprocess.run(
            [sys.executable, "-c", filter_py],
            cwd=str(git_repo),
            env=env,
            check=True,
        )
        lines = [ln.strip() for ln in out_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert lines and lines[-1].startswith("code=")
        return lines[-1].split("=", 1)[1]

    # Root commit with no reachable before/HEAD~1 falls back safely to code=true
    assert _run_filter("push", push_before="0" * 40) == "true"

    # Docs-only push touching md, docs/, CITATION.cff, .gitignore, LICENSE* -> code=false
    (git_repo / "docs" / "nested").mkdir(parents=True)
    (git_repo / "docs" / "nested" / "notes.txt").write_text("notes\n", encoding="utf-8")
    (git_repo / "README.md").write_text("# IRIS updated\n", encoding="utf-8")
    (git_repo / "CITATION.cff").write_text("cff-version: 1.2.0\n", encoding="utf-8")
    (git_repo / ".gitignore").write_text("*.pyc\n", encoding="utf-8")
    (git_repo / "LICENSE.txt").write_text("MIT\n", encoding="utf-8")
    _git("add", ".")
    _git("commit", "-m", "docs only update")
    c2 = _git("rev-parse", "HEAD")
    assert _run_filter("push", push_before=c1) == "false"
    assert _run_filter("push", push_before="0" * 40) == "false"

    # Mixed PR changing src/app.py and README.md -> code=true
    (git_repo / "src" / "app.py").write_text("x = 2\n", encoding="utf-8")
    (git_repo / "README.md").write_text("# IRIS v2\n", encoding="utf-8")
    _git("add", ".")
    _git("commit", "-m", "code and docs update")
    c3 = _git("rev-parse", "HEAD")
    assert _run_filter("pull_request", pr_base=c2) == "true"

    # Docs-only PR after code commit -> code=false, while workflow_dispatch -> code=true
    (git_repo / "docs" / "guide.md").write_text("# Guide\n", encoding="utf-8")
    _git("add", ".")
    _git("commit", "-m", "pr docs only")
    assert _run_filter("pull_request", pr_base=c3) == "false"
    assert _run_filter("workflow_dispatch", pr_base=c3) == "true"

    # Verify the lint Markdown/YAML hygiene step passes on the current repository
    hygiene_step = next(
        s for s in ci_cfg["jobs"]["lint"]["steps"] if "hygiene" in str(s.get("name", "")).lower()
    )
    hygiene_py = textwrap.dedent(
        hygiene_step["run"].split("python - <<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
    )
    subprocess.run(
        [sys.executable, "-c", hygiene_py],
        cwd=str(repo_root),
        check=True,
    )


def _verify_numba_and_hitl_omp_guards(
    monkeypatch: pytest.MonkeyPatch,
    repo_root: Path,
    platform_name: str,
) -> None:
    """Verify Numba, BLAS/OMP, and HITL N_JOBS / eff_omp_jobs guards for *platform_name*."""
    global _HOST_OMP_SUBPROCESS_VERIFIED
    if platform.system() in ("Darwin", "Windows") and not _HOST_OMP_SUBPROCESS_VERIFIED:
        sub_env = dict(os.environ)
        for var in _RUNTIME_ENV_KEYS:
            sub_env.pop(var, None)
        sub_env.pop("QT_QPA_PLATFORM", None)
        sub_env["PYTHONPATH"] = str(repo_root / "src") + os.pathsep + sub_env.get("PYTHONPATH", "")

        conftest_path = str(repo_root / "tests" / "conftest.py")
        batched_probe = "\n".join(
            [
                "import importlib.util, os, sys",
                "import iris_common",
                "assert os.environ['KMP_DUPLICATE_LIB_OK'] == 'TRUE'",
                "assert os.environ['OMP_NUM_THREADS'] == '1'",
                "assert os.environ['NUMBA_THREADING_LAYER'] == 'workqueue'",
                "assert os.environ['NUMBA_NUM_THREADS'] == '1'",
                "assert 'torch' not in sys.modules",
                (
                    "spec = importlib.util.spec_from_file_location("
                    "'_iris_conftest_probe', sys.argv[1])"
                ),
                "mod = importlib.util.module_from_spec(spec)",
                "spec.loader.exec_module(mod)",
                "assert os.environ['KMP_DUPLICATE_LIB_OK'] == 'TRUE'",
                "assert os.environ['OMP_NUM_THREADS'] == '1'",
                "assert os.environ['NUMBA_THREADING_LAYER'] == 'workqueue'",
                "assert os.environ['NUMBA_NUM_THREADS'] == '1'",
                "assert os.environ.get('QT_QPA_PLATFORM') != 'offscreen'",
                "assert 'torch' not in sys.modules",
                "import iris_viewer.engine.segmentation.base",
                "assert os.environ['KMP_DUPLICATE_LIB_OK'] == 'TRUE'",
                "assert os.environ['OMP_NUM_THREADS'] == '1'",
                "assert os.environ['NUMBA_THREADING_LAYER'] == 'workqueue'",
                "assert os.environ['NUMBA_NUM_THREADS'] == '1'",
                "assert os.environ['MPLBACKEND'] == 'Agg'",
                "from iris_viewer.main import _configure_runtime_env",
                "from iris_viewer.engine.segmentation import configure_segmentation_env",
                "_configure_runtime_env()",
                "configure_segmentation_env()",
                "assert os.environ['MPLBACKEND'] == 'Agg'",
                "assert os.environ['NUMBA_THREADING_LAYER'] == 'workqueue'",
                f"for k in {_SINGLE_THREAD_ENV_KEYS!r}:",
                "    assert os.environ[k] == '1', (k, os.environ.get(k))",
                "import iris_phenotyper.hitl_ensemble.config as cfg",
                "assert cfg.N_JOBS == 1, cfg.N_JOBS",
                "print('OK')",
            ]
        )
        proc = subprocess.run(
            [sys.executable, "-c", batched_probe, conftest_path],
            capture_output=True,
            text=True,
            env=sub_env,
            check=True,
        )
        assert "OK" in proc.stdout, f"Subprocess probe failed: {proc.stderr}"
        _HOST_OMP_SUBPROCESS_VERIFIED = True

    import iris_common
    import iris_phenotyper.hitl_ensemble.config as hitl_cfg
    from iris_viewer.engine.segmentation.base import _apply_headless_segmentation_env_defaults

    for _backend_pkg in ("xgboost", "lightgbm"):
        importlib.import_module(_backend_pkg)

    orig_cfg_cls = hitl_cfg.HITLEnsembleConfig
    with monkeypatch.context() as mp:
        try:
            _clear_runtime_env_vars(mp, keep_mpl=True)
            mp.setattr(sys, "platform", "linux")
            iris_common._configure_iris_common_env()
            _apply_headless_segmentation_env_defaults()
            assert "OMP_NUM_THREADS" not in os.environ
            assert "NUMBA_THREADING_LAYER" not in os.environ
            assert importlib.reload(hitl_cfg).N_JOBS == 3

            _clear_runtime_env_vars(mp, keep_mpl=True)
            mp.setattr(sys, "platform", platform_name)
            iris_common._configure_iris_common_env()
            assert os.environ["KMP_DUPLICATE_LIB_OK"] == "TRUE"
            assert os.environ["OMP_NUM_THREADS"] == "1"
            assert os.environ["NUMBA_THREADING_LAYER"] == "workqueue"
            assert os.environ["NUMBA_NUM_THREADS"] == "1"

            _clear_runtime_env_vars(mp, keep_mpl=True)
            _apply_headless_segmentation_env_defaults()
            assert os.environ["NUMBA_THREADING_LAYER"] == "workqueue"
            for thread_var in _SINGLE_THREAD_ENV_KEYS:
                assert os.environ[thread_var] == "1"
            assert importlib.reload(hitl_cfg).N_JOBS == 1
        finally:
            hitl_cfg.HITLEnsembleConfig = orig_cfg_cls

        mp.setenv("OMP_NUM_THREADS", "1")
        mp.delenv("NUMBA_THREADING_LAYER", raising=False)
        mp.delenv("NUMBA_NUM_THREADS", raising=False)
        child_env = _build_setup_subprocess_env()
        assert child_env["NUMBA_THREADING_LAYER"] == "workqueue"
        assert child_env["NUMBA_NUM_THREADS"] == "1"
        for thread_var in _SINGLE_THREAD_ENV_KEYS:
            assert child_env[thread_var] == "1"

        mp.setattr(sys, "platform", platform_name)
        mp.setenv("OMP_NUM_THREADS", "1")
        for fam in ("xgboost", "lightgbm"):
            mdl_guarded = build_model(fam, {}, n_classes=4, n_jobs=3)
            assert mdl_guarded.get_params()["n_jobs"] == 1

        mp.setenv("OMP_NUM_THREADS", "4")
        for fam in ("xgboost", "lightgbm"):
            mdl_multi = build_model(fam, {}, n_classes=4, n_jobs=3)
            assert mdl_multi.get_params()["n_jobs"] == 3

        mp.setattr(sys, "platform", "linux")
        mp.setenv("OMP_NUM_THREADS", "1")
        for fam in ("xgboost", "lightgbm"):
            mdl_linux = build_model(fam, {}, n_classes=4, n_jobs=3)
            assert mdl_linux.get_params()["n_jobs"] == 3

        mp.setattr(sys, "platform", platform_name)
        mp.setenv("OMP_NUM_THREADS", "1")
        xgb_mdl = build_model("xgboost", {}, n_classes=4, n_jobs=1)
        xgb_mdl.n_jobs = 3
        cal_xgb = TemperatureCalibrator(xgb_mdl)
        _clamp_estimator_omp_threads(cal_xgb)
        assert xgb_mdl.n_jobs == 1

        rng_lgb = np.random.default_rng(0)
        X_tiny = rng_lgb.normal(size=(12, 3)).astype(np.float32)
        y_tiny = np.array([0, 1] * 6, dtype=int)
        lgb_mdl = build_model(
            "lightgbm",
            {"n_estimators": 2, "max_depth": 2, "min_child_samples": 2},
            n_classes=2,
            n_jobs=1,
        )
        lgb_mdl.fit(X_tiny, y_tiny)
        lgb_mdl.n_jobs = 3
        lgb_mdl._other_params["num_threads"] = 3
        lgb_mdl._Booster.params["num_threads"] = 3
        cal_lgb = TemperatureCalibrator(lgb_mdl)
        _clamp_estimator_omp_threads(cal_lgb)
        assert lgb_mdl.n_jobs == 1
        assert lgb_mdl._other_params["num_threads"] == 1
        assert lgb_mdl._Booster.params["num_threads"] == 1

        lgb_mdl.n_jobs = 3
        lgb_mdl._other_params["num_threads"] = 3
        lgb_mdl._Booster.params["num_threads"] = 3
        probs = cal_lgb._smoothed_log_probs(X_tiny[:4])
        assert probs.shape == (4, 2)
        assert lgb_mdl.n_jobs == 1
        assert lgb_mdl._other_params["num_threads"] == 1
        assert lgb_mdl._Booster.params["num_threads"] == 1

    importlib.reload(hitl_cfg)
    hitl_cfg.HITLEnsembleConfig = orig_cfg_cls


def test_macos_py310_environment_and_iris_functional_readiness(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    repo_root: Path,
) -> None:
    """Verify Python 3.10 macOS env guards, diagnostics, TF isolation, and headless IRIS workflow."""
    assert sys.version_info[:2] == (3, 10)

    fake_home = tmp_path / "mac_home"
    fake_home.mkdir()
    custom_iris_dir = tmp_path / "custom_iris_cache"
    plt_loaded = "matplotlib.pyplot" in sys.modules
    with monkeypatch.context() as mp:
        mp.setattr(sys, "platform", "darwin")
        mp.setenv("HOME", str(fake_home))
        mp.setenv("USERPROFILE", str(fake_home))
        mp.setattr(Path, "home", classmethod(lambda cls: fake_home))
        _clear_runtime_env_vars(mp, keep_mpl=plt_loaded)

        _configure_runtime_env()
        seg_env = configure_segmentation_env()

        assert os.environ["KMP_DUPLICATE_LIB_OK"] == "TRUE"
        assert os.environ["NUMBA_THREADING_LAYER"] == "workqueue"
        for var in _SINGLE_THREAD_ENV_KEYS:
            assert os.environ[var] == "1"
        if not plt_loaded:
            assert os.environ["MPLBACKEND"] == "Agg"

        expected_cache = fake_home / ".cache" / "iris"
        assert Path(seg_env["CELLPOSE_LOCAL_MODELS_PATH"]) == expected_cache / "cellpose"
        assert Path(seg_env["INSTANSEG_MODEL_PATH"]) == expected_cache / "instanseg_models"
        assert Path(seg_env["TORCH_HOME"]) == expected_cache / "torch"
        assert Path(seg_env["HF_HOME"]) == expected_cache / "huggingface"

        _clear_runtime_env_vars(mp, keep_mpl=True)
        mp.setenv("IRIS_DATA_DIR", str(custom_iris_dir))
        seg_env_custom = configure_segmentation_env()
        assert Path(seg_env_custom["KERAS_HOME"]) == custom_iris_dir / "keras"
        assert (custom_iris_dir / "keras").is_dir()

    _verify_numba_and_hitl_omp_guards(monkeypatch, repo_root, "darwin")

    runtime_info = collect_runtime_info()
    assert runtime_info["os_name"] in ("macOS", "Windows", "Linux")
    assert runtime_info["python_version"].startswith("3.10.")
    assert {"cellpose", "instanseg", "stardist"}.issubset(
        runtime_info["segmentation_backends"].keys()
    )
    assert "KERAS_HOME" in runtime_info["cache_dirs"]
    diag = diagnose_segmentation_backends()
    assert {"cellpose", "instanseg", "stardist"}.issubset(diag.keys())
    assert "tensorflow" not in sys.modules

    with monkeypatch.context() as mp:
        if "torch" not in sys.modules:
            mp.setitem(sys.modules, "torch", None)
        mp.setattr(sys, "platform", "darwin")
        mp.setenv("IRIS_DATA_DIR", str(custom_iris_dir))
        assert collect_runtime_info()["os_name"] == "macOS"

    install_umap_parametric_isolation_stub()
    import anndata as ad
    import scanpy as sc
    import umap

    rng = np.random.default_rng(7)
    assert callable(umap.UMAP)
    tiny_adata = ad.AnnData(rng.normal(size=(40, 5)).astype(np.float32))
    sc.pp.neighbors(tiny_adata, n_neighbors=8, use_rep="X")
    assert "connectivities" in tiny_adata.obsp
    assert "tensorflow" not in sys.modules

    raw_df, markers, cell_types = _make_readiness_cohort(n_per_core=24, n_cores=3, seed=42)
    pheno_df, _panel, _pred = _run_gating_clustering_hitl_pipeline(raw_df, markers, cell_types)

    h5_path = write_spatial_anndata(pheno_df, tmp_path / "macos_cohort.h5ad")
    adata_roundtrip = read_spatial_anndata(h5_path)
    assert adata_roundtrip.n_obs == len(pheno_df)

    dens_res = compute_cell_density(adata_roundtrip, scale_factor=0.5)
    assert not dens_res.summary_df.empty
    prop_res = compute_cell_proportions(adata_roundtrip, scale_factor=0.5)
    assert not prop_res.summary_df.empty
    cozi_res = run_cozi_interactions(adata_roundtrip, n_permutations=10, microns_per_pixel=0.5)
    assert not cozi_res.pairwise_df.empty
    cn_res = run_moving_window_cn(
        adata_roundtrip,
        k_neighbors=8,
        n_niches=3,
        n_permutations=10,
        microns_per_pixel=0.5,
    )
    assert cn_res.centers.shape[0] >= 2
    assert "Cellular_Neighborhood" in cn_res.updated_df.columns
    assert "tensorflow" not in sys.modules


def test_windows_py310_environment_and_iris_functional_readiness(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    repo_root: Path,
) -> None:
    """Verify Python 3.10 Windows env, PE stack patch, StarDist fallback, and IRIS workflow."""
    assert sys.version_info[:2] == (3, 10)

    local_app = tmp_path / "LocalAppData"
    custom_win_dir = tmp_path / "win_iris_data"
    with monkeypatch.context() as mp:
        mp.setattr(sys, "platform", "win32")
        mp.setenv("LOCALAPPDATA", str(local_app))
        _clear_runtime_env_vars(mp, keep_mpl=True)

        _configure_runtime_env()
        seg_env = configure_segmentation_env()

        assert os.environ["KMP_DUPLICATE_LIB_OK"] == "TRUE"
        assert os.environ["NUMBA_THREADING_LAYER"] == "workqueue"
        for var in _SINGLE_THREAD_ENV_KEYS:
            assert os.environ[var] == "1"
        assert os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] == "true"
        assert os.environ["TF_CPP_MIN_LOG_LEVEL"] == "2"
        win_root = local_app / "iris"
        assert Path(seg_env["CELLPOSE_LOCAL_MODELS_PATH"]) == win_root / "cellpose"
        assert Path(seg_env["INSTANSEG_MODEL_PATH"]) == win_root / "instanseg_models"
        assert Path(seg_env["TORCH_HOME"]) == win_root / "torch"
        assert Path(seg_env["HF_HOME"]) == win_root / "huggingface"

        _clear_runtime_env_vars(mp, keep_mpl=True)
        mp.setenv("IRIS_DATA_DIR", str(custom_win_dir))
        seg_env_custom = configure_segmentation_env()
        assert Path(seg_env_custom["KERAS_HOME"]) == custom_win_dir / "keras"

    _verify_numba_and_hitl_omp_guards(monkeypatch, repo_root, "win32")

    from iris_common._win32_qt_dll_guard import (
        LOAD_LIBRARY_SEARCH_SYSTEM32,
        preload_windows_system32_icu,
        preload_windows_torch_runtime_dlls,
        sync_pytest_qt_api_env,
    )

    with monkeypatch.context() as mp:
        mp.setattr(sys, "platform", "win32")
        unmocked_icu = preload_windows_system32_icu()
        assert isinstance(unmocked_icu, list)
        unmocked_torch_dlls = preload_windows_torch_runtime_dlls()
        assert isinstance(unmocked_torch_dlls, tuple)

        win_dll_calls: List[Tuple[str, bool]] = []
        load_lib_calls: List[Tuple[str, Any, int]] = []

        class _FakeLoadLibraryExW:
            def __init__(self) -> None:
                self.argtypes: Any = None
                self.restype: Any = None

            def __call__(self, dll_name: str, file_handle: Any, flags: int) -> int:
                load_lib_calls.append((dll_name, file_handle, flags))
                return 0x1000 + len(load_lib_calls)

        class _FakeKernel32:
            def __init__(self) -> None:
                self.LoadLibraryExW = _FakeLoadLibraryExW()

        fake_kernel32 = _FakeKernel32()

        def _fake_win_dll_factory(name: str, use_last_error: bool = False) -> _FakeKernel32:
            win_dll_calls.append((name, use_last_error))
            return fake_kernel32

        preloaded_icu = preload_windows_system32_icu(win_dll_factory=_fake_win_dll_factory)
        assert win_dll_calls == [("kernel32", True)]
        assert fake_kernel32.LoadLibraryExW.argtypes == [
            ctypes.c_wchar_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
        ]
        assert fake_kernel32.LoadLibraryExW.restype == ctypes.c_void_p
        assert LOAD_LIBRARY_SEARCH_SYSTEM32 == 0x00000800
        assert load_lib_calls == [
            ("icu.dll", None, 0x00000800),
            ("icuuc.dll", None, 0x00000800),
            ("icuin.dll", None, 0x00000800),
        ]
        assert preloaded_icu == ["icu.dll", "icuuc.dll", "icuin.dll"]

        for qt_api_val in ("pyqt5", "pyqt6"):
            mp.delenv("PYTEST_QT_API", raising=False)
            mp.setenv("QT_API", qt_api_val)
            assert sync_pytest_qt_api_env() == qt_api_val
            assert os.environ.get("PYTEST_QT_API") == qt_api_val

    pytest11_eps = {
        ep.name: ep.value for ep in importlib.metadata.entry_points(group="pytest11")
    }
    assert pytest11_eps.get("iris_win32_qt_guard") == "iris_common._win32_qt_dll_guard"

    if "PyQt5" in sys.modules:
        pyqt6_probe = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import iris_common, PyQt6.QtCore, PyQt6.QtWidgets; "
                    "assert PyQt6.QtCore.QT_VERSION_STR.startswith('6.'); "
                    "assert hasattr(PyQt6.QtWidgets, 'QApplication')"
                ),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert pyqt6_probe.returncode == 0
    else:
        import PyQt6.QtCore
        import PyQt6.QtWidgets

        assert PyQt6.QtCore.QT_VERSION_STR.startswith("6.")
        assert hasattr(PyQt6.QtWidgets, "QApplication")

    pe_path, stack_offset = _make_synthetic_pe32plus_exe(
        tmp_path / "python_sim.exe", initial_stack_reserve=2 * 1024 * 1024
    )
    before_stack, after_stack = _patch_pe32plus_stack_reserve(pe_path, target_stack=8 * 1024 * 1024)
    assert before_stack == 2 * 1024 * 1024
    assert after_stack == 8 * 1024 * 1024
    assert struct.unpack_from("<Q", pe_path.read_bytes(), stack_offset)[0] == 8388608

    bad_pe = tmp_path / "bad_sig.exe"
    bad_pe.write_bytes(b"\x00" * 512)
    with pytest.raises(ValueError, match="Invalid PE signature"):
        _patch_pe32plus_stack_reserve(bad_pe)

    raw_buf = io.BytesIO()
    cp_stream = io.TextIOWrapper(raw_buf, encoding="cp1252", errors="strict", write_through=True)
    iris_log("IRIS-Viewer", "Session", "Windows 0.325 \u00b5m/px \u2014 OK", file=cp_stream)
    assert "[IRIS-Viewer] [Session]" in raw_buf.getvalue().decode("cp1252", errors="strict")

    win_state = ViewerAppState()
    win_state.image_dir = PureWindowsPath(r"C:\IRIS\Cohort\images")  # type: ignore[assignment]
    win_state.saved_masks_dir = PureWindowsPath(r"C:\IRIS\Cohort\masks")  # type: ignore[assignment]
    win_state.annotation_path = PureWindowsPath(r"C:\IRIS\Cohort\cells.h5ad")  # type: ignore[assignment]
    win_state.markers = ["DAPI", "CD3", "CK"]
    session_dict = win_state.to_session_dict()
    assert session_dict["image_dir"] == r"C:\IRIS\Cohort\images"
    assert session_dict["saved_masks_dir"] == r"C:\IRIS\Cohort\masks"
    assert session_dict["annotation_path"] == r"C:\IRIS\Cohort\cells.h5ad"
    encoded_session = json.dumps(session_dict)
    restored_state = ViewerAppState.from_session_dict(json.loads(encoded_session))
    assert restored_state.markers == ["DAPI", "CD3", "CK"]
    assert restored_state.image_dir is not None

    win_keras = tmp_path / "win_keras_home"
    sd_base = win_keras / "models" / "StarDist2D" / "2D_versatile_fluo"
    sd_extracted = sd_base / "2D_versatile_fluo_extracted"
    sd_extracted.mkdir(parents=True)
    (sd_extracted / "config.json").write_text('{"n_channel_in": 1}', encoding="utf-8")
    (sd_extracted / "weights_best.h5").write_bytes(b"win_sd_weights")

    class _FakeStarDist2D:
        def __init__(self, config: Any, name: Any = None, basedir: Any = None) -> None:
            self.init_args = (config, name, basedir)

        @classmethod
        def from_pretrained(cls, _name: str) -> Any:
            raise OSError("WinError 1314: A required privilege is not held by the client")

    with monkeypatch.context() as mp:
        mp.setattr(sys, "platform", "win32")
        mp.setenv("KERAS_HOME", str(win_keras))
        recovered = _load_stardist_pretrained_safe(_FakeStarDist2D, "2D_versatile_fluo")
    assert (sd_base / "2D_versatile_fluo" / "config.json").is_file()
    assert recovered.init_args == (None, "2D_versatile_fluo", str(sd_base))

    win_ws = tmp_path / "win_workspace"
    win_ws.mkdir()
    raw_df, markers, cell_types = _make_readiness_cohort(n_per_core=24, n_cores=3, seed=101)
    pheno_df, _panel, _pred = _run_gating_clustering_hitl_pipeline(raw_df, markers, cell_types)

    h5_path = write_spatial_anndata(pheno_df, win_ws / "win_cohort.h5ad")
    adata_win = read_spatial_anndata(h5_path)
    assert adata_win.n_obs == len(pheno_df)

    xlsx_path = export_source_data_excel(
        win_ws / "win_source.xlsx",
        summary_df=pd.DataFrame({"Sample": ["Core_1"], "Cells": [len(pheno_df)]}),
    )
    append_excel_sheets(xlsx_path, {"Extra": pd.DataFrame({"Status": ["OK"]})})
    moved_xlsx = win_ws / "win_source_moved.xlsx"
    os.replace(xlsx_path, moved_xlsx)
    assert moved_xlsx.is_file()
    moved_xlsx.unlink()
    assert not moved_xlsx.exists()

    batch_out = win_ws / "spatial_batch_results"
    batch_res = run_spatial_batch_export(
        adata_win,
        SpatialBatchExportConfig(
            output_dir=batch_out,
            export_mode="results_only",
            scale_factor=0.5,
            scale_calibrated=True,
            n_permutations=10,
            cn_k=8,
            cn_n_niches=3,
        ),
    )
    assert batch_res.errors == {}
    assert batch_res.report_xlsx_path is not None and batch_res.report_xlsx_path.is_file()
    assert batch_res.manifest_path is not None and batch_res.manifest_path.is_file()
    assert batch_res.written_figures == []

    replaced_report = win_ws / "replaced_report.xlsx"
    os.replace(batch_res.report_xlsx_path, replaced_report)
    assert replaced_report.is_file()
    replaced_report.unlink()
    assert not replaced_report.exists()
    assert "tensorflow" not in sys.modules


def test_preload_windows_torch_runtime_dlls_guard(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    repo_root: Path,
) -> None:
    """Verify Win32 PyTorch DLL preloading order, idempotency, and zero torch import."""
    import iris_common
    from iris_common import _win32_qt_dll_guard as guard

    assert "preload_windows_torch_runtime_dlls" in iris_common.__all__
    assert "preload_windows_torch_runtime_dlls" in guard.__all__

    expected_order = (
        "vcruntime140.dll",
        "vcruntime140_1.dll",
        "msvcp140.dll",
        "msvcp140_1.dll",
        "concrt140.dll",
        "libiomp5md.dll",
        "libiompstubs5md.dll",
        "uv.dll",
        "c10.dll",
        "asmjit.dll",
        "fbgemm.dll",
        "torch_cpu.dll",
        "shm.dll",
    )

    monkeypatch.setattr(guard, "_WIN32_TORCH_DLL_DIR_HANDLES", {})
    monkeypatch.setattr(guard, "_PRELOADED_WIN32_TORCH_HANDLES", {})

    find_spec_calls: List[str] = []
    add_dll_calls: List[str] = []
    windll_calls: List[str] = []
    orig_find_spec = importlib.util.find_spec

    for non_win in ("darwin", "linux"):
        monkeypatch.setattr(sys, "platform", non_win)
        monkeypatch.setattr(
            importlib.util,
            "find_spec",
            lambda name, *args, **kwargs: (
                find_spec_calls.append(name) or orig_find_spec(name, *args, **kwargs)
            ),
        )
        assert guard.preload_windows_torch_runtime_dlls() == ()
    assert find_spec_calls == []

    monkeypatch.setattr(sys, "platform", "win32")

    class _FakeWinDLL:
        def __init__(self, path: str) -> None:
            windll_calls.append(path)
            self.path = path

    monkeypatch.setattr(ctypes, "WinDLL", _FakeWinDLL, raising=False)
    monkeypatch.setattr(
        os,
        "add_dll_directory",
        lambda path: add_dll_calls.append(path) or f"cookie:{path}",
        raising=False,
    )

    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a, **kw: None)
    assert guard.preload_windows_torch_runtime_dlls() == ()
    assert add_dll_calls == []
    assert windll_calls == []

    def _halted_find_spec(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "torch":
            raise ModuleNotFoundError("import of torch halted; None in sys.modules")
        return orig_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", _halted_find_spec)
    assert guard.preload_windows_torch_runtime_dlls() == ()

    empty_torch = tmp_path / "missing_lib" / "torch"
    empty_torch.mkdir(parents=True)
    missing_lib_spec = importlib.machinery.ModuleSpec(
        name="torch",
        loader=None,
        origin=str(empty_torch / "__init__.py"),
    )
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a, **kw: missing_lib_spec if name == "torch" else orig_find_spec(name, *a, **kw),
    )
    assert guard.preload_windows_torch_runtime_dlls() == ()

    torch_pkg = tmp_path / "site_a" / "torch"
    torch_lib = torch_pkg / "lib"
    torch_lib.mkdir(parents=True)
    for dll_name in expected_order:
        (torch_lib / dll_name).write_bytes(b"MZ")

    origin_spec = importlib.machinery.ModuleSpec(
        name="torch",
        loader=None,
        origin=str(torch_pkg / "__init__.py"),
    )
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a, **kw: origin_spec if name == "torch" else orig_find_spec(name, *a, **kw),
    )

    torch_was_loaded = "torch" in sys.modules
    loaded = guard.preload_windows_torch_runtime_dlls()
    assert loaded == expected_order
    assert add_dll_calls == [str(torch_lib)]
    assert windll_calls == [str(torch_lib / name) for name in expected_order]
    assert guard._WIN32_TORCH_DLL_DIR_HANDLES.get(str(torch_lib)) == f"cookie:{torch_lib}"
    if not torch_was_loaded:
        assert "torch" not in sys.modules

    loaded_again = guard.preload_windows_torch_runtime_dlls()
    assert loaded_again == expected_order
    assert len(add_dll_calls) == 1
    assert len(windll_calls) == len(expected_order)

    torch_pkg_b = tmp_path / "site_b" / "torch"
    torch_lib_b = torch_pkg_b / "lib"
    torch_lib_b.mkdir(parents=True)
    subset_dlls = ("libiomp5md.dll", "c10.dll", "asmjit.dll", "torch_cpu.dll", "shm.dll")
    for dll_name in subset_dlls:
        (torch_lib_b / dll_name).write_bytes(b"MZ")

    search_spec = importlib.machinery.ModuleSpec(
        name="torch",
        loader=None,
        origin=None,
        is_package=True,
    )
    search_spec.submodule_search_locations = [str(torch_pkg_b)]
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a, **kw: search_spec if name == "torch" else orig_find_spec(name, *a, **kw),
    )

    partial_calls: List[str] = []

    class _PartialFailWinDLL:
        def __init__(self, path: str) -> None:
            partial_calls.append(Path(path).name)
            if Path(path).name == "asmjit.dll":
                raise OSError("simulated WinError 126")

    monkeypatch.setattr(ctypes, "WinDLL", _PartialFailWinDLL, raising=False)
    monkeypatch.setattr(guard, "_WIN32_TORCH_DLL_DIR_HANDLES", {})
    monkeypatch.setattr(guard, "_PRELOADED_WIN32_TORCH_HANDLES", {})

    partial_loaded = guard.preload_windows_torch_runtime_dlls()
    assert partial_calls == list(subset_dlls)
    assert partial_loaded == ("libiomp5md.dll", "c10.dll", "torch_cpu.dll", "shm.dll")

    sub_env = dict(os.environ)
    sub_env["PYTHONPATH"] = str(repo_root / "src") + os.pathsep + sub_env.get("PYTHONPATH", "")
    probe_code = "\n".join(
        [
            "import ctypes, importlib.machinery, importlib.util, os, sys",
            "from pathlib import Path",
            "import iris_common",
            "from iris_common import preload_windows_torch_runtime_dlls",
            "assert 'torch' not in sys.modules",
            "torch_lib = Path(sys.argv[1])",
            "spec = importlib.machinery.ModuleSpec(",
            "    'torch', None, origin=str(torch_lib.parent / '__init__.py')",
            ")",
            "orig_find_spec = importlib.util.find_spec",
            "importlib.util.find_spec = (",
            "    lambda n, *a, **k: spec if n == 'torch' else orig_find_spec(n, *a, **k)",
            ")",
            "loaded_paths = []",
            "class _StubWinDLL:",
            "    def __init__(self, path): loaded_paths.append(Path(path).name)",
            "ctypes.WinDLL = _StubWinDLL",
            "os.add_dll_directory = lambda p: f'cookie:{p}'",
            "sys.platform = 'win32'",
            "res = preload_windows_torch_runtime_dlls()",
            "assert 'torch' not in sys.modules",
            "assert res[-3:] == ('fbgemm.dll', 'torch_cpu.dll', 'shm.dll'), res",
            "assert tuple(loaded_paths) == res",
            "print('TORCH_GUARD_SUBPROCESS_OK')",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe_code, str(torch_lib)],
        capture_output=True,
        text=True,
        env=sub_env,
        check=True,
    )
    assert "TORCH_GUARD_SUBPROCESS_OK" in proc.stdout
