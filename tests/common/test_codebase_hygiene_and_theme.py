"""Consolidated repository hygiene, headless AST purity, CLI, logging, and theme tests."""
from __future__ import annotations

import ast
import importlib
import importlib.metadata
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List

import pandas as pd
import pytest
import yaml
from qtpy.QtCore import QtMsgType, qInstallMessageHandler
from qtpy.QtWidgets import QGroupBox, QLabel, QPushButton

from iris_analyzer.widgets import (
    CellDensityStudioDialog,
    CellDensityWidget,
    CellProportionStudioDialog,
    CellProportionWidget,
    CellularNeighborhoodStudioDialog,
    CellularNeighborhoodsWidget,
    IrisAnalyzerPanelWidget,
    PairwiseInteractionStudioDialog,
    PairwiseInteractionsWidget,
)
from iris_common import (
    ALLOWED_MODULES,
    format_iris_log,
    iris_log,
    log_error,
    log_info,
    log_warn,
)
from iris_common import (
    __version__ as COMMON_VERSION,
)
from iris_common.widgets import (
    BUTTON_CTA,
    BUTTON_PRIMARY,
    BUTTON_STUDIO,
    COLOR_CARD_BG,
    COLOR_CARD_BORDER,
    COLOR_INFO,
    DIALOG_DARK_THEME,
    PUBLICATION_RC_PRESETS,
    SHARED_DARK_THEME,
    SampleScopeBar,
    segmented_nav_button_style,
)
from iris_common.widgets.publication_studio import (
    SCIENTIFIC_PALETTES,
    THEME_PRESETS,
    FigureStudioDialog,
    FigureStyleSidebar,
    PlotStyleConfig,
    PublicationPlotStudioDialog,
    PublicationStyleSidebar,
    get_palette_colors,
)
from iris_viewer import __version__ as VIEWER_VERSION
from iris_viewer.app.controller import ViewerController
from iris_viewer.core.context import AppContext
from iris_viewer.core.state import ViewerAppState
from iris_viewer.widgets.artifact_qc_panel import ArtifactQCPanelWidget
from iris_viewer.widgets.config_dialogs import ViewerPanelConfigDialog
from iris_viewer.widgets.disagreement_panel import DisagreementPanelWidget
from iris_viewer.widgets.feature_panel import FeaturePanelWidget
from iris_viewer.widgets.image_control import ImageControlWidget
from iris_viewer.widgets.legend import ViewerLegendWidget
from iris_viewer.widgets.marker_expression import (
    IrisMarkerExpressionWidget,
    MarkerExpressionDialog,
)
from iris_viewer.widgets.phenotyping import (
    GatingStudioDialog,
    PhenotyperPanelWidget,
    SampleImpactDialog,
)
from iris_viewer.widgets.phenotyping.diagnostics_dialog import PhenotyperDiagnosticDialog
from iris_viewer.widgets.segmentation_panel import PipelineBuilderWidget, SegmentationPanelWidget
from iris_viewer.widgets.segmentation_studio_dialog import SegmentationStudioDialog

_EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")
_DIVIDER_RE = re.compile(r"^\s*#\s*(?:-{3,}|={3,}|~{3,}|\u2500{3,}|\u2550{3,})\s*$")
_UNDERLINE_RE = re.compile(r"^\s*(?:-{3,}|={3,}|~{3,}|\u2500{3,}|\u2550{3,})\s*$")
_FORBIDDEN_HOME_RE = re.compile(r"/" + r"Users/[A-Za-z0-9_.-]+")
_GUI_IMPORT_TOKENS = ("qtpy", "pyqt", "pyside", "napari")


def _make_sample_cohort_df() -> pd.DataFrame:
    rows = []
    specs = [
        ("SampleA", [(20, 20), (20, 60), (60, 20), (60, 60), (40, 40)], "Tumor", 5.0, 0.2),
        ("SampleB", [(22, 22), (22, 62), (62, 22), (62, 62), (42, 42)], "CD8_T", 0.3, 6.0),
        ("SampleC", [(24, 24), (24, 64), (64, 24), (64, 64), (44, 44)], "B_Cell", 1.5, 1.5),
    ]
    cid = 1
    for sample, coords, ctype, cd3_val, cd20_val in specs:
        for idx, (y, x) in enumerate(coords, start=1):
            rows.append(
                {
                    "Image": sample,
                    "ObjectNumber": idx,
                    "Global_ID": cid,
                    "Pos_Y": float(y),
                    "Pos_X": float(x),
                    "cell_type": ctype if idx % 2 == 1 else "Stroma",
                    "Ref_CellType": ctype if idx % 2 == 1 else "Stroma",
                    "CD3_mean": cd3_val + 0.1 * idx,
                    "CD20_mean": cd20_val + 0.1 * idx,
                    "PanCK_mean": 4.0 if ctype == "Tumor" else 0.4,
                    "DAPI_mean": 8.0 + 0.2 * idx,
                }
            )
            cid += 1
    return pd.DataFrame(rows)


def _iter_import_targets(node: ast.AST) -> List[str]:
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if isinstance(node, ast.ImportFrom) and node.module:
        return [node.module]
    return []


def test_static_hygiene_emojis_dividers_underlines_and_paths(
    repo_root: Path,
    repo_ast_cache: tuple[tuple[Path, str, ast.Module], ...],
) -> None:
    """Single consolidated scan across src/, tests/, scripts/, README, and metadata files."""
    md_files = [
        p
        for p in (
            [
                repo_root / "README.md",
                repo_root / "scripts" / "README.md",
                repo_root / "src" / "iris_phenotyper" / "README.md",
            ]
            + sorted((repo_root / "src" / "iris_phenotyper").glob("*/README.md"))
        )
        if p.is_file()
    ]
    config_files = [
        p
        for p in (
            repo_root / "CITATION.cff",
            repo_root / "pyproject.toml",
            repo_root / "requirements.txt",
            repo_root / "environment.yml",
            repo_root / ".github" / "workflows" / "ci.yml",
        )
        if p.is_file()
    ]

    emoji_hits: List[str] = []
    divider_hits: List[str] = []
    underline_hits: List[str] = []
    hardcoded_user_hits: List[str] = []
    md_rule_hits: List[str] = []

    for py_path, text, tree in repo_ast_cache:
        rel = str(py_path.relative_to(repo_root))
        if _EMOJI_RE.search(text):
            emoji_hits.append(rel)
        if _FORBIDDEN_HOME_RE.search(text):
            hardcoded_user_hits.append(rel)
        for lineno, line in enumerate(text.splitlines(), start=1):
            if _DIVIDER_RE.match(line):
                divider_hits.append(f"{rel}:{lineno}")

        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                doc = ast.get_docstring(node, clean=False)
                if doc:
                    for doc_line in doc.splitlines():
                        if _UNDERLINE_RE.match(doc_line):
                            line_ref = getattr(node, "lineno", 1)
                            underline_hits.append(f"{rel}:{line_ref}")
                            break

    for md_path in md_files:
        rel = str(md_path.relative_to(repo_root))
        text = md_path.read_text(encoding="utf-8")
        if _EMOJI_RE.search(text):
            emoji_hits.append(rel)
        if _FORBIDDEN_HOME_RE.search(text):
            hardcoded_user_hits.append(rel)
        in_fence = False
        for lineno, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if stripped.startswith("```"):
                in_fence = not in_fence
                continue
            if not in_fence and _UNDERLINE_RE.match(line):
                md_rule_hits.append(f"{rel}:{lineno}")

    for cfg_path in config_files:
        rel = str(cfg_path.relative_to(repo_root))
        text = cfg_path.read_text(encoding="utf-8")
        if _EMOJI_RE.search(text):
            emoji_hits.append(rel)
        if _FORBIDDEN_HOME_RE.search(text):
            hardcoded_user_hits.append(rel)
        for lineno, line in enumerate(text.splitlines(), start=1):
            if _DIVIDER_RE.match(line) or _UNDERLINE_RE.match(line):
                divider_hits.append(f"{rel}:{lineno}")

    assert emoji_hits == [], f"Unexpected emoji characters in: {emoji_hits}"
    assert divider_hits == [], f"Unexpected comment dividers in: {divider_hits}"
    assert underline_hits == [], f"Unexpected docstring underlines in: {underline_hits}"
    assert md_rule_hits == [], f"Unexpected markdown horizontal rules in: {md_rule_hits}"
    assert hardcoded_user_hits == [], f"Hardcoded user path in: {hardcoded_user_hits}"


def test_headless_ast_and_subprocess_isolation(
    repo_root: Path,
    repo_ast_cache: tuple[tuple[Path, str, ast.Module], ...],
) -> None:
    """Verify headless engine, phenotyper, analyzer, common, io, state, and script AST purity."""
    src_root = repo_root / "src"
    ast_by_path = {py_path: tree for py_path, _text, tree in repo_ast_cache}

    # Modules strictly forbidden from importing Qt/Napari anywhere in their AST
    strict_headless = (
        [p for p in sorted((src_root / "iris_common").rglob("*.py")) if "widgets" not in p.parts]
        + sorted((src_root / "iris_phenotyper").rglob("*.py"))
        + [p for p in sorted((src_root / "iris_analyzer").rglob("*.py")) if "widgets" not in p.parts]
        + [
            p
            for p in sorted((src_root / "iris_viewer" / "engine").rglob("*.py"))
            if p.name != "pipeline.py"
        ]
        + sorted((src_root / "iris_viewer" / "io").rglob("*.py"))
        + [src_root / "iris_viewer" / "core" / "state.py"]
        + sorted((repo_root / "scripts").glob("*.py"))
    )

    ast_violations: List[str] = []
    for fpath in strict_headless:
        tree = ast_by_path.get(fpath) or ast.parse(
            fpath.read_text(encoding="utf-8"), filename=str(fpath)
        )
        for node in ast.walk(tree):
            for mod_name in _iter_import_targets(node):
                if any(tok in mod_name.lower() for tok in (*_GUI_IMPORT_TOKENS, "backend_qt")):
                    ast_violations.append(f"{fpath.relative_to(repo_root)}:{node.lineno}:{mod_name}")

    # Engine modules (including pipeline.py) must never import Qt/Napari at module top level
    for fpath in sorted((src_root / "iris_viewer" / "engine").rglob("*.py")):
        tree = ast_by_path.get(fpath) or ast.parse(
            fpath.read_text(encoding="utf-8"), filename=str(fpath)
        )
        for node in tree.body:
            for mod_name in _iter_import_targets(node):
                if any(tok in mod_name.lower() for tok in _GUI_IMPORT_TOKENS):
                    ast_violations.append(
                        f"top-level {fpath.relative_to(repo_root)}:{node.lineno}:{mod_name}"
                    )

    assert ast_violations == [], f"Headless AST violations: {ast_violations}"

    # Runtime subprocess isolation checks with napari blocked
    env = dict(os.environ)
    env["PYTHONPATH"] = str(src_root) + os.pathsep + env.get("PYTHONPATH", "")
    code = (
        "import sys\n"
        "sys.modules['napari'] = None\n"
        "sys.modules['napari.qt'] = None\n"
        "import iris_common\n"
        "import iris_phenotyper\n"
        "import iris_analyzer\n"
        "import iris_viewer.main\n"
        "for mod in ('qtpy', 'PyQt5', 'PyQt6', 'PySide2', 'PySide6', 'torch', 'tensorflow'):\n"
        "    assert mod not in sys.modules, f'Unexpected import on startup: {mod}'\n"
        "assert sys.modules.get('napari') is None\n"
        "import iris_viewer.engine\n"
        "import iris_viewer.engine.pipeline\n"
        "import iris_viewer.engine.curation\n"
        "import iris_viewer.io.data_adapter\n"
        "svc = iris_viewer.engine.pipeline.PipelineService()\n"
        "for mod in ('qtpy', 'torch', 'tensorflow'):\n"
        "    assert mod not in sys.modules, f'Engine eagerly imported {mod}'\n"
        "import importlib.util\n"
        "assert (importlib.util.find_spec('stardist') is None) or ('StarDist' in svc.get_available_methods())\n"
        "assert iris_viewer.engine.curation.FINAL_CURATED_MASK_NAME == 'Final Curated Mask'\n"
        "print('HEADLESS_ISOLATION_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert "HEADLESS_ISOLATION_OK" in proc.stdout


def test_version_parity_cli_entrypoint_and_dead_assets_removed(repo_root: Path) -> None:
    """Verify unified 1.0.0 version, CLI flags without GUI launch, and dead module cleanup."""
    import iris_analyzer
    import iris_phenotyper

    assert COMMON_VERSION == "1.0.0"
    assert iris_phenotyper.__version__ == "1.0.0"
    assert iris_analyzer.__version__ == "1.0.0"
    assert VIEWER_VERSION == "1.0.0"

    pyproject_text = (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(r'(?m)^version\s*=\s*"1\.0\.0"', pyproject_text)
    scripts_section = pyproject_text.split("[project.scripts]", 1)[1].split("\n[", 1)[0]
    assert re.search(r'(?m)^\s*iris\s*=\s*"iris_viewer\.main:main"', scripts_section)
    assert re.search(r'(?m)^\s*iris-viewer\s*=\s*"iris_viewer\.main:main"', scripts_section)

    console_eps = importlib.metadata.entry_points(group="console_scripts")
    ep_names = {ep.name: ep.value for ep in console_eps}
    assert ep_names.get("iris") == "iris_viewer.main:main"
    assert ep_names.get("iris-viewer") == "iris_viewer.main:main"

    import contextlib
    import io

    from iris_viewer.main import main as iris_cli_main

    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root / "src") + os.pathsep + env.get("PYTHONPATH", "")

    ver_proc = subprocess.run(
        [sys.executable, "-m", "iris_viewer.main", "--version"],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert ver_proc.returncode == 0
    assert "IRIS 1.0.0" in ver_proc.stdout

    for cli_flag, expected_token in (
        ("--version", "IRIS 1.0.0"),
        ("--help", "--version"),
    ):
        stdout_buf = io.StringIO()
        with contextlib.redirect_stdout(stdout_buf), pytest.raises(SystemExit) as exc_info:
            iris_cli_main([cli_flag])
        assert exc_info.value.code in (0, None)
        assert expected_token in stdout_buf.getvalue()

    exe_dir = Path(sys.executable).parent
    iris_candidates = [
        exe_dir / "iris",
        exe_dir / "iris.exe",
        exe_dir / "Scripts" / "iris.exe",
        exe_dir / "Scripts" / "iris",
    ]
    which_iris = shutil.which("iris")
    if which_iris:
        iris_candidates.append(Path(which_iris))
    iris_bin = next((p for p in iris_candidates if p.is_file()), None)
    assert iris_bin is not None, f"Could not locate iris CLI executable in: {iris_candidates}"
    iris_ep = next((ep for ep in console_eps if ep.name == "iris"), None)
    assert iris_ep is not None and iris_ep.load() is iris_cli_main

    # Legacy dead assets and deleted iris_common.app / iris_common.io subpackages
    assert not (repo_root / "image" / "iris_blink_old.gif").exists()
    assert not (repo_root / "src" / "iris_common" / "app").exists()
    assert not (repo_root / "src" / "iris_common" / "io").exists()
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("iris_common.app")
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("iris_common.io")

    # Citation CFF metadata & pyproject.toml publication URLs
    cff_path = repo_root / "CITATION.cff"
    if cff_path.is_file():
        cff_data = yaml.safe_load(cff_path.read_text(encoding="utf-8"))
        assert isinstance(cff_data, dict)
        assert cff_data.get("cff-version") == "1.2.0"
        assert cff_data.get("type") == "software"
        assert cff_data.get("title") == "IRIS: Interactive Refinement and Insights for Spatial Omics"
        assert str(cff_data.get("version")) == "1.0.0"
        assert cff_data.get("license") == "MIT"
        assert cff_data.get("repository-code") == "https://github.com/EnfieldLab/IRIS"
        expected_authors = [
            "Willie Wu",
            "Wyatt W. Anderson",
            "Fumiya Inaba",
            "Paul Gallagher",
            "Kouther Noureddine",
            "Evelyn Fitzsimons",
            "Richard Xiang",
            "Julia R. Naso",
            "Spencer D. Martin",
            "Anna McGuire",
            "Martial Guillaud",
            "Calum MacAulay",
            "Katey S. S. Enfield",
        ]
        parsed_authors = [
            f"{entry['given-names']} {entry['family-names']}"
            for entry in cff_data.get("authors", [])
        ]
        assert parsed_authors == expected_authors
    assert "[project.urls]" in pyproject_text
    assert 'Repository = "https://github.com/EnfieldLab/IRIS"' in pyproject_text
    assert "E722" not in pyproject_text


def test_canonical_3_module_terminal_logging(
    qapp,
    capsys,
    monkeypatch,
    repo_root: Path,
    repo_ast_cache: tuple[tuple[Path, str, ast.Module], ...],
) -> None:
    """Verify strict 3-module logging API, live emissions, and AST zero stray print()."""
    assert ALLOWED_MODULES == ("IRIS-Viewer", "IRIS-Phenotyper", "IRIS-Analyzer")

    with pytest.raises(ValueError, match="Unknown IRIS module"):
        format_iris_log("Pipeline", "Step", "bad prefix")
    with pytest.raises(ValueError, match="Unknown IRIS module"):
        iris_log("IRIS-Unknown", "Sub", "bad prefix")

    assert format_iris_log("viewer", "Segmentation", "ok") == "[IRIS-Viewer] [Segmentation] ok"
    assert format_iris_log("phenotyper", "ASTIR", "fit") == "[IRIS-Phenotyper] [ASTIR] fit"
    assert format_iris_log("analyzer", "Density", "run") == "[IRIS-Analyzer] [Density] run"

    flush_calls = []
    orig_print = print

    def _spy_print(*args, **kwargs):
        flush_calls.append(kwargs.get("flush"))
        return orig_print(*args, **kwargs)

    monkeypatch.setattr("builtins.print", _spy_print)
    capsys.readouterr()
    log_info("IRIS-Viewer", "ImageLoader", "Loaded")
    log_warn("IRIS-Phenotyper", "Nimbus", "Warn msg")
    log_error("IRIS-Analyzer", "Interactions", "Err msg")
    out = capsys.readouterr().out
    assert flush_calls == [True, True, True]
    pattern = re.compile(r"^\[(IRIS-Viewer|IRIS-Phenotyper|IRIS-Analyzer)\] \[[^\]]+\] ")
    for line in out.strip().splitlines():
        assert pattern.match(line), f"Non-canonical log line: {line!r}"

    df = _make_sample_cohort_df()
    capsys.readouterr()
    iris_log("IRIS-Viewer", "Features", "Extracted test features")
    ap = IrisAnalyzerPanelWidget()
    try:
        ap.set_data(df, markers=["CD3", "CD20"], celltype_col="cell_type")
        ap.density_widget.compute_density()
        ap.proportion_widget.compute_proportions()
        ap.interactions_widget.run_analysis()
        ap.neighborhoods_widget.extract_neighborhoods(sync=True)

        pp = PhenotyperPanelWidget()
        try:
            st = ViewerAppState()
            st.master_df = df.copy()
            st.markers = ["CD3", "CD20"]
            pp.ctx = AppContext(viewer=None, state=st)
            pp.set_data(st.master_df, markers=["CD3", "CD20"])
            pp._run_clustering()
        finally:
            pp.close()
    finally:
        ap.close()
        qapp.processEvents()

    live_lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]
    assert any(ln.startswith("[IRIS-Viewer] [") for ln in live_lines)
    assert any(ln.startswith("[IRIS-Phenotyper] [") for ln in live_lines)
    assert any(ln.startswith("[IRIS-Analyzer] [") for ln in live_lines)
    for ln in live_lines:
        assert pattern.match(ln), f"Unexpected terminal prefix: {ln!r}"

    allowed_print_rel = {
        "src/iris_common/logging.py",
        *{
            str(p.relative_to(repo_root)).replace("\\", "/")
            for p in (repo_root / "src" / "iris_phenotyper").glob("*/reproduce_paper.py")
        },
    }
    src_root = repo_root / "src"
    stray_prints: List[str] = []
    for fpath, _text, tree in repo_ast_cache:
        if src_root not in fpath.parents:
            continue
        rel = str(fpath.relative_to(repo_root)).replace("\\", "/")
        if rel in allowed_print_rel:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id == "print":
                    stray_prints.append(f"{rel}:{node.lineno}")
    assert stray_prints == [], f"Stray print() calls in src/: {stray_prints}"


def test_theme_tokens_branding_qgroupbox_and_zero_qss_warnings(
    qapp,
    repo_root: Path,
    repo_ast_cache: tuple[tuple[Path, str, ast.Module], ...],
) -> None:
    """Verify theme tokens, zero branding, UI titles, empty QGroupBox titles, and zero QSS errors."""
    expected_themes = ("IRIS Dark", "Classic White", "Boxed White", "Minimal Grid")
    assert tuple(THEME_PRESETS.keys()) == expected_themes
    assert tuple(PUBLICATION_RC_PRESETS.keys()) == expected_themes

    for key in list(THEME_PRESETS.keys()) + list(PUBLICATION_RC_PRESETS.keys()):
        for banned in ("Nature", "Cell Press", "Lancet"):
            assert banned not in key

    assert "Vibrant" in SCIENTIFIC_PALETTES
    assert "Clinical Blue" in SCIENTIFIC_PALETTES
    for key in SCIENTIFIC_PALETTES.keys():
        for banned in ("Nature NPG", "Lancet"):
            assert banned not in key

    assert PlotStyleConfig.from_theme("Publication White (Nature)").theme == "Classic White"
    assert PlotStyleConfig.from_theme("Cell Press Boxed").theme == "Boxed White"
    assert get_palette_colors("Nature NPG", 4) == SCIENTIFIC_PALETTES["Vibrant"][:4]
    assert get_palette_colors("Lancet", 4) == SCIENTIFIC_PALETTES["Clinical Blue"][:4]

    assert COLOR_CARD_BG == "#232832"
    assert COLOR_CARD_BORDER == "#3c4352"
    assert COLOR_INFO == "#44AAFF"
    assert isinstance(segmented_nav_button_style(True), str)
    assert isinstance(segmented_nav_button_style(False), str)
    for token in ("#1f232b", "#232832", "#3c4352"):
        assert token in SHARED_DARK_THEME
        assert token in DIALOG_DARK_THEME
    assert "#3A6A9A" in BUTTON_PRIMARY
    assert "#2D5F8B" in BUTTON_STUDIO
    assert "#2D6A4F" in BUTTON_CTA
    assert FigureStudioDialog is PublicationPlotStudioDialog
    assert FigureStyleSidebar is PublicationStyleSidebar

    # AST check for concatenated QSS selectors across all src/ modules
    src_root = repo_root / "src"
    ctrl_path = src_root / "iris_viewer" / "app" / "controller.py"
    ctrl_tree = None
    bad_qss: List[str] = []
    for py_path, _text, tree in repo_ast_cache:
        if src_root not in py_path.parents:
            continue
        if py_path == ctrl_path:
            ctrl_tree = tree
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                text = node.value
            elif isinstance(node, ast.JoinedStr):
                text = "".join(
                    part.value
                    for part in node.values
                    if isinstance(part, ast.Constant) and isinstance(part.value, str)
                )
            else:
                continue
            if re.search(r"\}(?:QPushButton|QToolButton|QLabel|QComboBox|QTabBar)", text):
                bad_qss.append(f"{py_path.relative_to(repo_root)}:{node.lineno}")
    assert bad_qss == [], f"Found concatenated QSS rules: {bad_qss}"
    assert callable(ViewerController)
    assert ctrl_tree is not None
    viewer_titles = [
        kw.value.value
        for node in ast.walk(ctrl_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "Viewer"
        for kw in node.keywords
        if kw.arg == "title"
        and isinstance(kw.value, ast.Constant)
        and isinstance(kw.value.value, str)
    ]
    assert viewer_titles == ["IRIS"], f"Expected Viewer(title='IRIS'), got {viewer_titles}"

    # Runtime QGroupBox, QSS parse warning, and zero legacy branding sweep
    qss_warnings: List[str] = []

    def _msg_handler(mode, _ctx, message):
        if mode in (QtMsgType.QtWarningMsg, QtMsgType.QtCriticalMsg):
            lower = str(message).lower()
            if "could not parse stylesheet" in lower or "stylesheet" in lower:
                qss_warnings.append(str(message))

    prev_handler = qInstallMessageHandler(_msg_handler)
    cohort_df = _make_sample_cohort_df()
    widgets_to_close = []
    try:
        nw = CellularNeighborhoodsWidget()
        widgets_to_close.append(nw)
        method_items = [nw.combo_method.itemText(i) for i in range(nw.combo_method.count())]
        assert method_items == ["Moving Window", "Spatial-LDA", "COZI Neighbor Preference"]
        for item in method_items:
            assert "Nolan Lab" not in item
            assert "Calico" not in item
        nw.set_method("Spatial-LDA (Calico)")
        assert nw.combo_method.currentText() == "Spatial-LDA"
        nw.set_method("COZI")
        assert nw.combo_method.currentText() == "COZI Neighbor Preference"
        nw.set_method("Moving Window (Nolan Lab)")
        assert nw.combo_method.currentText() == "Moving Window"

        pub_dlg = FigureStudioDialog(plot_fn=lambda fig, cfg: None)
        seg_studio = SegmentationStudioDialog()
        pheno_panel = PhenotyperPanelWidget()
        pheno_diag = PhenotyperDiagnosticDialog()
        gating_studio = GatingStudioDialog()
        impact_dlg = SampleImpactDialog()
        expr_widget = IrisMarkerExpressionWidget()
        expr_dlg = MarkerExpressionDialog(
            df=cohort_df,
            markers=["CD3", "CD20", "PanCK"],
            celltype_col="cell_type",
        )
        ctrl_w = ImageControlWidget()
        seg_panel = SegmentationPanelWidget()
        dis_panel = DisagreementPanelWidget()
        dis_panel.update_available_methods(["Cellpose", "StarDist", "InstanSeg"], active_method="Cellpose")
        pb_widget = PipelineBuilderWidget()
        pb_widget.update_channel_dropdowns(["DAPI", "PanCK"])
        feat_panel = FeaturePanelWidget()
        artifact_panel = ArtifactQCPanelWidget()
        analyzer_panel = IrisAnalyzerPanelWidget()
        den_w = CellDensityWidget()
        prop_w = CellProportionWidget()
        inter_w = PairwiseInteractionsWidget()
        scope_bar = SampleScopeBar()
        legend_w = ViewerLegendWidget(None)
        legend_w.create_channel_group("Tumor", ["DAPI"])
        panel_cfg_dlg = ViewerPanelConfigDialog(num_channels=3)

        widgets_to_close.extend(
            [
                pub_dlg,
                seg_studio,
                pheno_panel,
                pheno_diag,
                gating_studio,
                impact_dlg,
                expr_widget,
                expr_dlg,
                ctrl_w,
                seg_panel,
                dis_panel,
                pb_widget,
                feat_panel,
                artifact_panel,
                analyzer_panel,
                den_w,
                prop_w,
                inter_w,
                scope_bar,
                legend_w,
                panel_cfg_dlg,
            ]
        )

        # SegmentationPanelWidget root margins unified to 10px
        seg_margins = seg_panel.layout().contentsMargins()
        assert (
            seg_margins.left(),
            seg_margins.top(),
            seg_margins.right(),
            seg_margins.bottom(),
        ) == (10, 10, 10, 10)

        assert pub_dlg.windowTitle() == "IRIS Figure Studio"
        assert seg_studio.windowTitle() == "Segmentation Disagreement QC"
        assert seg_studio.btn_publication_studio.text() == "Figure Studio"
        assert pheno_diag.btn_pub_studio.text() == "Figure Studio"
        assert expr_dlg.btn_pub_studio.text() == "Figure Studio"
        assert panel_cfg_dlg.windowTitle() == "IRIS \u2014 Marker Panel Configuration"

        analyzer_panel.set_data(cohort_df, markers=["CD3", "CD20"], celltype_col="cell_type")
        analyzer_panel.density_widget.compute_density()
        den_studio = analyzer_panel.density_widget.open_popup_window()
        analyzer_panel.proportion_widget.compute_proportions()
        prop_studio = analyzer_panel.proportion_widget.open_popup_window()
        analyzer_panel.interactions_widget.run_analysis()
        inter_studio = analyzer_panel.interactions_widget.open_popup_window()
        analyzer_panel.neighborhoods_widget.extract_neighborhoods(sync=True)
        nb_studio = analyzer_panel.neighborhoods_widget.open_popup_window()
        widgets_to_close.extend([den_studio, prop_studio, inter_studio, nb_studio])

        assert isinstance(den_studio, CellDensityStudioDialog)
        assert isinstance(prop_studio, CellProportionStudioDialog)
        assert isinstance(inter_studio, PairwiseInteractionStudioDialog)
        assert isinstance(nb_studio, CellularNeighborhoodStudioDialog)
        for sd in (den_studio, prop_studio, inter_studio, nb_studio):
            assert "Figure Studio" in sd.windowTitle()
            assert "Publication Studio" not in sd.windowTitle()

        for w in widgets_to_close:
            w.show()
            for box in w.findChildren(QGroupBox):
                assert box.title() == "", f"{type(w).__name__} has QGroupBox title {box.title()!r}"
            for btn in w.findChildren(QPushButton):
                assert "Publication Studio" not in btn.text()
                for banned in ("Nature", "Cell Press", "Lancet", "Nolan Lab", "Calico"):
                    assert banned not in btn.text()
            if isinstance(w, ImageControlWidget):
                for btn in w.findChildren(QPushButton):
                    assert "..." not in btn.text() and "\u2026" not in btn.text()

        for lbl in pheno_panel.findChildren(QLabel):
            txt = lbl.text()
            assert "\u2713" not in txt
            assert "\u26a0" not in txt
            assert "Nature Communications" not in txt

        qapp.processEvents()
    finally:
        for w in reversed(widgets_to_close):
            try:
                w.close()
            except Exception:
                pass
        qapp.processEvents()
        qInstallMessageHandler(prev_handler)

    assert qss_warnings == [], f"Qt QSS warnings emitted: {qss_warnings}"
