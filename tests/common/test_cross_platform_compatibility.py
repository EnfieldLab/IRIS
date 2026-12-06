"""Cross-platform compatibility, Windows runtime simulation, and packaging verification tests."""
from __future__ import annotations

import ast
import io
import os
import re
import sys
from pathlib import Path
from typing import List

import openpyxl
import pandas as pd
import yaml
from packaging.requirements import Requirement

try:
    import tomllib
except ImportError:  # pragma: no cover - Python 3.10 fallback
    import tomli as tomllib

from iris_common.logging import iris_log
from iris_common.widgets.publication_studio import (
    append_excel_sheets,
    export_source_data_excel,
)
from iris_viewer.app.services.multi_sample_service import get_sample_sub_df
from iris_viewer.io.loaders import discover_image_files
from iris_viewer.main import _configure_runtime_env

_POSIX_MODULES = frozenset(
    {"fcntl", "pwd", "grp", "resource", "termios", "pty", "posix", "posixpath"}
)
_POSIX_OS_ATTRS = frozenset({"uname", "fork"})
_EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")
_DIVIDER_RE = re.compile(r"^\s*#\s*(?:-{3,}|={3,}|~{3,}|\u2500{3,}|\u2550{3,})\s*$")
_UNDERLINE_RE = re.compile(r"^\s*(?:-{3,}|={3,}|~{3,}|\u2500{3,}|\u2550{3,})\s*$")
_USER_HOME_RE = re.compile(r"/" + r"Users/[A-Za-z0-9_.-]+")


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


def test_static_cross_platform_ast_and_hygiene_audit(repo_root: Path) -> None:
    """Audit src/, scripts/, and tests/ for POSIX-only APIs, encoding, OpenMP guards, and hygiene."""
    src_and_scripts = sorted((repo_root / "src").rglob("*.py")) + sorted(
        (repo_root / "scripts").rglob("*.py")
    )
    all_py = src_and_scripts + sorted((repo_root / "tests").rglob("*.py"))

    posix_hits: List[str] = []
    missing_encoding_hits: List[str] = []
    darwin_only_hits: List[str] = []
    user_path_hits: List[str] = []
    divider_hits: List[str] = []
    underline_hits: List[str] = []
    emoji_hits: List[str] = []

    for py_path in all_py:
        rel = str(py_path.relative_to(repo_root))
        is_src_or_script = py_path in src_and_scripts
        text = py_path.read_text(encoding="utf-8")

        if _EMOJI_RE.search(text):
            emoji_hits.append(rel)
        if _USER_HOME_RE.search(text):
            user_path_hits.append(rel)

        for lineno, line in enumerate(text.splitlines(), start=1):
            if _DIVIDER_RE.match(line):
                divider_hits.append(f"{rel}:{lineno}")

        tree = ast.parse(text, filename=str(py_path))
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
    for var in (
        "IRIS_DATA_DIR",
        "KMP_DUPLICATE_LIB_OK",
        "OMP_NUM_THREADS",
        "CELLPOSE_LOCAL_MODELS_PATH",
        "INSTANSEG_MODEL_PATH",
        "INSTANSEG_BIOIMAGEIO_PATH",
        "TORCH_HOME",
        "HF_HOME",
    ):
        monkeypatch.delenv(var, raising=False)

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

    core_reqs = [Requirement(spec) for spec in project["dependencies"]]
    assert any(r.name.lower() == "napari" for r in core_reqs)

    extras = project["optional-dependencies"]
    all_reqs = [Requirement(spec) for spec in extras["all"]]
    all_names = {r.name.lower() for r in all_reqs}
    assert "opencv-python-headless" in all_names
    assert "tqdm" in all_names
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
    parsed_req_lines = 0
    for raw in req_lines:
        stripped = raw.strip()
        if not stripped or stripped.startswith("#") or stripped == "-e .":
            continue
        Requirement(stripped)
        parsed_req_lines += 1
    assert parsed_req_lines >= 15

    env_cfg = yaml.safe_load((repo_root / "environment.yml").read_text(encoding="utf-8"))
    assert env_cfg["name"] == "iris"
    assert "dependencies" in env_cfg

    ci_cfg = yaml.safe_load(
        (repo_root / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    )
    jobs = ci_cfg["jobs"]
    lint_steps = "\n".join(step.get("run", "") for step in jobs["lint"]["steps"])
    assert "ruff check src tests scripts" in lint_steps

    test_job = jobs["test"]
    matrix_os = test_job["strategy"]["matrix"]["os"]
    assert "macos-latest" in matrix_os
    assert "windows-latest" in matrix_os
    test_env = test_job["env"]
    assert test_env.get("QT_QPA_PLATFORM") != "offscreen"
    assert test_env.get("QT_API") in ("pyqt5", "pyqt6")
    assert test_env.get("OMP_NUM_THREADS") == "1"
    assert test_env.get("PYTHONUTF8") == "1"

    test_steps = test_job["steps"]
    uses_steps = [step.get("uses", "") for step in test_steps]
    assert any(u.startswith("pyvista/setup-headless-display-action") for u in uses_steps)

    test_runs = "\n".join(step.get("run", "") for step in test_steps)
    install_lines = [
        line for line in test_runs.splitlines() if "pip install" in line and "-e" in line
    ]
    assert install_lines, "Expected editable pip install step in jobs.test"
    install_cmd = "\n".join(install_lines)
    assert "hitl" in install_cmd
    assert "segmentation" in install_cmd
    assert "cellsighter" not in install_cmd
    assert "nimbus" not in install_cmd

    assert "libomp" in test_runs
    assert "--verify-inference" in test_runs
    assert "SizeOfStackReserve" in test_runs
    assert "test_segmentation_backends_and_pipeline.py" not in test_runs
    pytest_line_re = re.compile(r"^\s*(?:python(?:3)?\s+-m\s+)?pytest(?:\s|$)")
    pytest_lines = [
        line for line in test_runs.splitlines() if pytest_line_re.match(line)
    ]
    assert pytest_lines, "Expected pytest run step in jobs.test"
    pytest_cmd = "\n".join(pytest_lines)
    assert "not external_phenotyper" in pytest_cmd
    for pheno_test in (
        "tests/phenotyper/test_astir.py",
        "tests/phenotyper/test_maps.py",
        "tests/phenotyper/test_stellar.py",
        "tests/phenotyper/test_cellsighter.py",
        "tests/phenotyper/test_nimbus.py",
    ):
        assert f"--ignore={pheno_test}" in pytest_cmd

    pytest_markers = (
        pyproject_data.get("tool", {})
        .get("pytest", {})
        .get("ini_options", {})
        .get("markers", [])
    )
    assert any(str(m).startswith("external_phenotyper:") for m in pytest_markers)
