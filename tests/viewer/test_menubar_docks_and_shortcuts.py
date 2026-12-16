"""Tests for IRIS desktop shortcuts, runtime branding, dock recovery, and pure-Qt menu bar."""
from __future__ import annotations

import json
import os
import plistlib
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest
from PIL import Image
from qtpy.QtCore import Qt
from qtpy.QtGui import QAction
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QApplication, QDockWidget, QFileDialog, QMenu, QMessageBox

from iris_viewer import __version__
from iris_viewer.app.controller import ViewerController
from iris_viewer.app.menubar import (
    IRIS_DOCK_SPECS,
    IrisMenuBar,
    apply_iris_runtime_branding,
    install_iris_menubar_and_docks,
)
from iris_viewer.main import build_cli_parser, build_install_shortcut_parser
from iris_viewer.main import main as iris_cli_main
from iris_viewer.shortcut_installer import (
    generate_iris_app_icon_image,
    install_desktop_shortcut,
    write_macos_icns,
    write_windows_ico,
)


def _find_action(menu: QMenu, text: str) -> QAction:
    target = text.replace("&", "").strip().lower()
    for act in menu.actions():
        clean = act.text().replace("&", "").strip().lower()
        if clean == target:
            return act
        sub = act.menu()
        if sub is not None and clean == target:
            return act
    raise AssertionError(f"Action {text!r} not found in menu {menu.title()!r}")


def _find_submenu(menu: QMenu, title: str) -> QMenu:
    target = title.replace("&", "").strip().lower()
    for act in menu.actions():
        sub = act.menu()
        if sub is not None:
            clean = act.text().replace("&", "").strip().lower()
            if clean == target:
                return sub
    raise AssertionError(f"Submenu {title!r} not found in menu {menu.title()!r}")


def _close_controller(ctrl: ViewerController, qapp: Any) -> None:
    for worker in list(getattr(ctrl, "_active_workers", [])):
        try:
            worker.quit()
        except Exception:
            pass
    try:
        ctrl.viewer.close()
    except Exception:
        pass
    qapp.processEvents()


def test_icon_generation_gif_fallback_icns_and_ico(tmp_path: Path, monkeypatch) -> None:
    """Verify squircle icon artwork from iris_blink.gif, missing-GIF fallback, ICNS, and ICO."""
    img_gif = generate_iris_app_icon_image(256)
    assert img_gif.size == (256, 256)
    assert img_gif.mode == "RGBA"
    assert img_gif.getpixel((0, 0)) == (0, 0, 0, 0)
    assert img_gif.getpixel((128, 1)) == (56, 189, 248, 255)

    missing_gif = tmp_path / "missing_iris_blink.gif"
    img_fallback_arg = generate_iris_app_icon_image(256, gif_path=missing_gif)
    assert img_fallback_arg.size == (256, 256)
    assert img_fallback_arg.getpixel((0, 0)) == (0, 0, 0, 0)
    assert img_fallback_arg.getpixel((128, 1)) == (56, 189, 248, 255)
    assert img_fallback_arg.getpixel((128, 128)) == (2, 6, 23, 255)

    px_set = {img_fallback_arg.getpixel((x, y))[:3] for x in range(60, 196, 2) for y in range(60, 196, 2)}
    assert (14, 165, 233) in px_set
    assert (224, 242, 254) in px_set

    monkeypatch.setattr("iris_viewer.shortcut_installer.resolve_iris_blink_gif_path", lambda: None)
    img_fallback_patch = generate_iris_app_icon_image(128)
    assert img_fallback_patch.size == (128, 128)
    assert img_fallback_patch.getpixel((64, 64)) == (2, 6, 23, 255)

    icns_path = write_macos_icns(tmp_path / "icons" / "iris.icns")
    assert icns_path.is_file() and icns_path.stat().st_size > 0
    with Image.open(icns_path) as opened_icns:
        assert opened_icns.format == "ICNS"

    ico_path = write_windows_ico(tmp_path / "icons" / "iris.ico")
    assert ico_path.is_file() and ico_path.stat().st_size > 0
    with Image.open(ico_path) as opened_ico:
        assert opened_ico.format == "ICO"
        assert set(opened_ico.info.get("sizes") or set()) == {
            (16, 16),
            (32, 32),
            (48, 48),
            (64, 64),
            (128, 128),
            (256, 256),
        }


def test_macos_shortcut_install_desktop_and_uninstall(tmp_path: Path, monkeypatch) -> None:
    """Verify macOS IRIS.app bundle contents, conda launcher, desktop symlink, and uninstall."""
    home = tmp_path / "home with spaces"
    conda_env = tmp_path / "conda env"
    (conda_env / "conda-meta").mkdir(parents=True)
    py_bin = conda_env / "bin" / "python"
    py_bin.parent.mkdir(parents=True)
    py_bin.write_text("", encoding="utf-8")

    dry = install_desktop_shortcut(
        target_platform="darwin",
        home_dir=home,
        python_executable=py_bin,
        desktop=True,
        dry_run=True,
    )
    assert dry["dry_run"] is True
    assert dry["platform"] == "darwin"
    assert not (home / "Applications" / "IRIS.app").exists()
    assert not (home / "Desktop" / "IRIS.app").exists()

    res_no_desk = install_desktop_shortcut(
        target_platform="darwin",
        home_dir=home,
        python_executable=py_bin,
    )
    app_dir = home / "Applications" / "IRIS.app"
    plist_file = app_dir / "Contents" / "Info.plist"
    icns_file = app_dir / "Contents" / "Resources" / "iris.icns"
    launcher_file = app_dir / "Contents" / "MacOS" / "iris-launcher"
    desktop_link = home / "Desktop" / "IRIS.app"

    assert res_no_desk["desktop"] is False
    assert app_dir.is_dir()
    assert plist_file.is_file()
    assert icns_file.is_file()
    assert launcher_file.is_file()
    assert (launcher_file.stat().st_mode & 0o111) != 0
    assert not desktop_link.exists()

    plist_data = plistlib.loads(plist_file.read_bytes())
    assert plist_data == {
        "CFBundleName": "IRIS",
        "CFBundleDisplayName": "IRIS",
        "CFBundleIdentifier": "org.enfieldlab.iris",
        "CFBundleVersion": __version__,
        "CFBundleShortVersionString": __version__,
        "CFBundlePackageType": "APPL",
        "CFBundleExecutable": "iris-launcher",
        "CFBundleIconFile": "iris",
        "NSHighResolutionCapable": True,
    }

    launcher_text = launcher_file.read_text(encoding="utf-8")
    assert launcher_text.startswith("#!/bin/sh\n")
    assert f'export PATH="{py_bin.parent}:$PATH"' in launcher_text
    assert f'export CONDA_PREFIX="{conda_env}"' in launcher_text
    assert f'exec "{py_bin}" -m iris_viewer.main "$@"' in launcher_text

    res_with_desk = install_desktop_shortcut(
        target_platform="darwin",
        home_dir=home,
        python_executable=py_bin,
        desktop=True,
    )
    assert res_with_desk["desktop"] is True
    assert desktop_link.is_symlink()
    assert desktop_link.resolve() == app_dir.resolve()

    # Non-conda venv without CONDA_PREFIX still produces clean launcher
    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    venv_py = tmp_path / "venv" / "bin" / "python"
    venv_py.parent.mkdir(parents=True)
    venv_py.write_text("", encoding="utf-8")
    install_desktop_shortcut(
        target_platform="darwin",
        home_dir=home,
        python_executable=venv_py,
        desktop=True,
    )
    assert "CONDA_PREFIX" not in launcher_file.read_text(encoding="utf-8")

    # Uninstall removes both desktop symlink and Applications/IRIS.app
    uninst = install_desktop_shortcut(
        target_platform="darwin",
        home_dir=home,
        uninstall=True,
    )
    assert uninst["action"] == "uninstall"
    assert not desktop_link.exists() and not desktop_link.is_symlink()
    assert not app_dir.exists()


def test_windows_shortcut_install_quoting_and_uninstall(tmp_path: Path) -> None:
    """Verify Windows .ico, pythonw.exe resolution, env-var PowerShell .lnk, and uninstall."""
    root = tmp_path / "O'Connor Lab" / "User Profile"
    appdata = root / "AppData" / "Roaming"
    localappdata = root / "AppData" / "Local"
    py_dir = root / "Conda Env's"
    py_dir.mkdir(parents=True)
    py_exe = py_dir / "python.exe"
    pyw_exe = py_dir / "pythonw.exe"
    py_exe.write_text("", encoding="utf-8")
    pyw_exe.write_text("", encoding="utf-8")

    recorded: List[Dict[str, Any]] = []

    def _fake_runner(cmd: List[str], **kwargs: Any) -> None:
        env = kwargs.get("env") or {}
        lnk = Path(env["IRIS_LNK_PATH"])
        lnk.parent.mkdir(parents=True, exist_ok=True)
        lnk.write_text("shortcut", encoding="utf-8")
        recorded.append({"cmd": cmd, "env": dict(env)})

    res = install_desktop_shortcut(
        target_platform="win32",
        home_dir=root,
        appdata_dir=appdata,
        localappdata_dir=localappdata,
        python_executable=py_exe,
        runner=_fake_runner,
    )
    assert res["platform"] == "win32"
    assert res["desktop"] is True
    assert res["target_executable"] == str(pyw_exe)
    ico_path = localappdata / "iris" / "iris.ico"
    start_lnk = appdata / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "IRIS.lnk"
    desk_lnk = root / "Desktop" / "IRIS.lnk"
    assert ico_path.is_file()
    assert start_lnk.is_file()
    assert desk_lnk.is_file()
    assert len(recorded) == 2

    for call in recorded:
        assert call["cmd"][:3] == ["powershell.exe", "-NoProfile", "-NonInteractive"]
        cmd_str = call["cmd"][4]
        assert "$env:IRIS_LNK_PATH" in cmd_str
        assert "$env:IRIS_TARGET_EXE" in cmd_str
        assert "O'Connor" not in cmd_str
        assert call["env"]["IRIS_TARGET_EXE"] == str(pyw_exe)
        assert call["env"]["IRIS_TARGET_ARGS"] == "-m iris_viewer.main"
        assert call["env"]["IRIS_ICON_PATH"] == str(ico_path)
        assert call["env"]["IRIS_WORKDIR"] == str(root)

    # Without pythonw.exe and with desktop=False, falls back to python.exe and omits Desktop .lnk
    pyw_exe.unlink()
    desk_lnk.unlink()
    recorded.clear()
    res_no_desk = install_desktop_shortcut(
        target_platform="win32",
        home_dir=root,
        appdata_dir=appdata,
        localappdata_dir=localappdata,
        python_executable=py_exe,
        desktop=False,
        runner=_fake_runner,
    )
    assert res_no_desk["desktop"] is False
    assert res_no_desk["target_executable"] == str(py_exe)
    assert len(recorded) == 1
    assert not desk_lnk.exists()

    # Recreate desktop shortcut then test uninstall cleans up all three files
    desk_lnk.write_text("shortcut", encoding="utf-8")
    uninst = install_desktop_shortcut(
        target_platform="win32",
        home_dir=root,
        appdata_dir=appdata,
        localappdata_dir=localappdata,
        uninstall=True,
    )
    assert uninst["action"] == "uninstall"
    assert not start_lnk.exists()
    assert not desk_lnk.exists()
    assert not ico_path.exists()


def test_cli_install_shortcut_headless_json_and_isolation(repo_root: Path, capsys) -> None:
    """Verify iris install-shortcut CLI flags, JSON output, and strict headless isolation."""
    help_text = build_cli_parser().format_help()
    assert "install-shortcut" in help_text

    sub_parser = build_install_shortcut_parser()
    parsed = sub_parser.parse_args(["--desktop", "--dry-run", "--json"])
    assert parsed.desktop is True
    assert parsed.dry_run is True
    assert parsed.json is True

    parsed_no_desk = sub_parser.parse_args(["--no-desktop", "--uninstall"])
    assert parsed_no_desk.desktop is False
    assert parsed_no_desk.uninstall is True

    with pytest.raises(SystemExit):
        sub_parser.parse_args(["--desktop", "--no-desktop"])
    with pytest.raises(ValueError, match="Unsupported platform"):
        install_desktop_shortcut(target_platform="linux")

    rc = iris_cli_main(["install-shortcut", "--dry-run", "--json"])
    assert rc == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["action"] == "install"
    assert payload["dry_run"] is True
    assert payload["platform"] in ("darwin", "win32")

    probe = (
        "import json, sys; "
        "sys.modules['napari'] = None; "
        "sys.modules['qtpy'] = None; "
        "sys.modules['PyQt5'] = None; "
        "sys.modules['PyQt6'] = None; "
        "sys.modules['torch'] = None; "
        "sys.modules['tensorflow'] = None; "
        "from iris_viewer.main import main; "
        "rc = main(['install-shortcut', '--dry-run', '--json']); "
        "assert rc == 0; "
        "assert sys.modules['napari'] is None; "
        "assert sys.modules['qtpy'] is None; "
        "assert sys.modules['PyQt6'] is None"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src") + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    parsed_sub = json.loads(proc.stdout)
    assert parsed_sub["dry_run"] is True


def test_runtime_branding_safe_when_qapp_exists(qapp, repo_root: Path) -> None:
    """Verify apply_iris_runtime_branding no-ops safely with qapp and brands fresh QApplication."""
    assert QApplication.instance() is qapp
    apply_iris_runtime_branding()
    assert QApplication.instance() is qapp

    probe = (
        "from qtpy.QtWidgets import QApplication; "
        "from iris_viewer.app.menubar import apply_iris_runtime_branding; "
        "assert QApplication.instance() is None; "
        "apply_iris_runtime_branding(); "
        "app = QApplication.instance(); "
        "assert app is not None; "
        "assert app.applicationName() == 'IRIS'; "
        "assert app.applicationDisplayName() == 'IRIS'; "
        "assert app.organizationName() == 'EnfieldLab'; "
        "assert not app.windowIcon().isNull()"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src") + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_menubar_non_destructive_docks_layout_recovery_and_rebuild(
    qapp, tmp_path: Path, monkeypatch
) -> None:
    """Verify pure-Qt menu bar persistence, dock close/recovery, File/Analysis/Help actions."""
    ctrl = ViewerController()
    try:
        menubar = install_iris_menubar_and_docks(ctrl)
        assert isinstance(menubar, IrisMenuBar)
        assert install_iris_menubar_and_docks(ctrl) is menubar
        qapp.processEvents()

        qt = ctrl.viewer.window._qt_window
        win = ctrl.viewer.window
        assert not qt.windowIcon().isNull()
        assert not qapp.windowIcon().isNull()

        # Hidden Napari default menus and pure-Qt menu persistence across QModelMenu.rebuild()
        for hidden_attr in ("file_menu", "plugins_menu", "window_menu", "help_menu"):
            assert not getattr(win, hidden_attr).menuAction().isVisible()
        assert win.view_menu.menuAction().isVisible()

        win.view_menu.rebuild()
        win.file_menu.rebuild()

        visible_menus = [a.menu() for a in qt.menuBar().actions() if a.isVisible() and a.menu() is not None]
        for custom_menu in (menubar.file_menu, menubar.panels_menu, menubar.analysis_menu, menubar.help_menu):
            assert custom_menu in visible_menus
        assert visible_menus.index(win.view_menu) < visible_menus.index(menubar.help_menu)

        # All 7 IRIS docks bind non-destructive destroyOnClose = dock.close
        docks = menubar.bind_all_docks()
        assert set(docks.keys()) == {spec[0] for spec in IRIS_DOCK_SPECS}
        for name, dock in docks.items():
            assert dock.destroyOnClose == dock.close
            dock.destroyOnClose()
            qapp.processEvents()
            assert dock.isHidden(), f"Dock {name} should hide instead of destroying"
            assert dock.widget() is not None
            assert not menubar.panel_actions[name].isChecked()

        # Panels toggles recover hidden docks cleanly
        for name in docks:
            menubar.panel_actions[name].trigger()
            qapp.processEvents()
            assert not docks[name].isHidden()
            assert menubar.panel_actions[name].isChecked()

        # Toggle one off then test Show All IRIS Panels recovers it
        menubar.panel_actions["Analyzer"].trigger()
        qapp.processEvents()
        assert docks["Analyzer"].isHidden()
        _find_action(menubar.panels_menu, "Show All IRIS Panels").trigger()
        qapp.processEvents()
        for name in docks:
            assert not docks[name].isHidden()
            assert menubar.panel_actions[name].isChecked()

        # Advanced Napari Docks submenu sync
        adv_sub = _find_submenu(menubar.panels_menu, "Advanced Napari Docks")
        adv_sub.aboutToShow.emit()
        assert _find_action(adv_sub, "Layer List").isChecked()
        assert not _find_action(adv_sub, "Console").isChecked()

        # Float + programmatic remove_dock_widget + Restore Default IRIS Layout
        docks["Phenotyper"].setFloating(True)
        docks["Expression"].close()
        win.remove_dock_widget(docks["Control"])
        win.remove_dock_widget(docks["Legend"])
        qapp.processEvents()

        recovered = _find_action(menubar.panels_menu, "Restore Default IRIS Layout")
        recovered.trigger()
        qapp.processEvents()

        restored_docks = menubar.bind_all_docks()
        assert set(restored_docks.keys()) == {spec[0] for spec in IRIS_DOCK_SPECS}
        left_area = getattr(Qt, "LeftDockWidgetArea", None) or Qt.DockWidgetArea.LeftDockWidgetArea
        right_area = getattr(Qt, "RightDockWidgetArea", None) or Qt.DockWidgetArea.RightDockWidgetArea
        for name, dock in restored_docks.items():
            assert dock.destroyOnClose == dock.close
            assert not dock.isFloating()
            assert not dock.isHidden()
            expected_area = left_area if name == "Legend" else right_area
            assert qt.dockWidgetArea(dock) == expected_area

        right_tabbed = set(qt.tabifiedDockWidgets(restored_docks["Control"]))
        for name in ("Canvas", "Segmentation", "Phenotyper", "Expression", "Analyzer"):
            assert restored_docks[name] in right_tabbed

        layer_list_docks = [
            d for d in qt.findChildren(QDockWidget) if d.windowTitle().lower() == "layer list"
        ]
        assert layer_list_docks
        assert restored_docks["Legend"] in qt.tabifiedDockWidgets(layer_list_docks[0])

        # Reset Canvas View inside pure Panels QMenu
        reset_calls: List[bool] = []
        monkeypatch.setattr(type(ctrl.viewer), "reset_view", lambda _self: reset_calls.append(True))
        _find_action(menubar.panels_menu, "Reset Canvas View").trigger()
        assert reset_calls == [True]

        # File menu wiring
        file_calls: List[str] = []
        for slot_name in (
            "_on_load_dir_clicked",
            "_on_load_file_clicked",
            "_on_load_mask_clicked",
            "_on_load_mask_dir_clicked",
            "_on_load_anno_clicked",
            "_on_load_marker_color_clicked",
            "_on_load_celltype_color_clicked",
            "_on_export_mask_clicked",
            "_on_export_features_clicked",
            "_on_export_confidence_clicked",
            "_on_export_phenotypes_clicked",
        ):
            monkeypatch.setattr(
                ctrl.control_widget,
                slot_name,
                lambda s=slot_name: file_calls.append(s),
            )
        monkeypatch.setattr(ctrl, "_load_session", lambda: file_calls.append("_load_session"))
        monkeypatch.setattr(ctrl, "_save_session", lambda: file_calls.append("_save_session"))

        shot_out = tmp_path / "canvas_shot.png"
        monkeypatch.setattr(
            QFileDialog,
            "getSaveFileName",
            staticmethod(lambda *_a, **_kw: (str(shot_out), "PNG Image (*.png)")),
        )
        screenshot_calls: List[Dict[str, Any]] = []
        monkeypatch.setattr(
            type(ctrl.viewer),
            "screenshot",
            lambda _self, **kw: screenshot_calls.append(dict(kw)),
        )
        quit_calls: List[str] = []
        monkeypatch.setattr(qt, "close", lambda quit_app=False: quit_calls.append(f"close:{quit_app}") or True)
        monkeypatch.setattr(qapp, "quit", lambda: quit_calls.append("quit"))

        for label in (
            "Open Image Directory...",
            "Open Single Image...",
            "Load Segmentation Mask...",
            "Load Saved Mask Directory...",
            "Load Cell Table / AnnData...",
            "Load Marker Colors...",
            "Load Cell-Type Colors...",
            "Load Session...",
            "Save Session...",
            "Export Mask...",
            "Export Features...",
            "Export Disagreement...",
            "Export Phenotypes...",
            "Save Canvas Screenshot...",
            "Quit IRIS",
        ):
            _find_action(menubar.file_menu, label).trigger()

        assert len(file_calls) == 13
        assert screenshot_calls == [{"path": str(shot_out), "canvas_only": True}]
        assert "close:True" in quit_calls and "quit" in quit_calls

        # Window-wide keyboard shortcuts fire from canvas/dock focus even after Napari QModelMenu rebuild
        if hasattr(win, "file_menu") and hasattr(win.file_menu, "rebuild"):
            win.file_menu.rebuild()
        file_calls.clear()
        qt.show()
        QApplication.setActiveWindow(qt)
        qt.activateWindow()
        ctrl.control_widget.setFocus()
        qapp.processEvents()
        QTest.keyClick(ctrl.control_widget, Qt.Key_O, Qt.ControlModifier)
        QTest.keyClick(ctrl.control_widget, Qt.Key_S, Qt.ControlModifier)
        assert "_on_load_file_clicked" in file_calls
        assert "_save_session" in file_calls

        # Deleted C++ qt_window guard in _quit_iris must never raise RuntimeError
        class _DeletedQtWindow:
            def close(self, **_kw: Any) -> bool:
                raise RuntimeError("wrapped C/C++ object of type _QtMainWindow has been deleted")

            def isVisible(self) -> bool:
                raise RuntimeError("wrapped C/C++ object has been deleted")

        orig_qt_win = menubar.qt_window
        try:
            menubar.qt_window = _DeletedQtWindow()
            menubar._quit_iris()
        finally:
            menubar.qt_window = orig_qt_win

        # Headless _cli_write must safely no-op when sys.stdout is None (Windows pythonw.exe)
        from iris_viewer.main import _cli_write

        monkeypatch.setattr(sys, "stdout", None)
        _cli_write("pythonw_safe")

        # Analysis menu wiring
        studio_calls: List[str] = []
        monkeypatch.setattr(
            ctrl.segmentation_panel,
            "open_studio_dialog",
            lambda: studio_calls.append("seg_studio"),
        )
        monkeypatch.setattr(
            ctrl.phenotyper_panel.manual_gating,
            "open_popup_window",
            lambda: studio_calls.append("gating_studio"),
        )
        monkeypatch.setattr(
            ctrl.phenotyper_panel,
            "open_ensemble_studio_dialog",
            lambda: studio_calls.append("hitl_studio"),
        )
        monkeypatch.setattr(
            ctrl.phenotyper_panel,
            "open_phenotyping_diagnostics",
            lambda: studio_calls.append("pheno_diag"),
        )
        monkeypatch.setattr(
            ctrl.marker_widget,
            "open_popup_window",
            lambda: studio_calls.append("expr_studio"),
        )
        monkeypatch.setattr(
            ctrl.analyzer_panel,
            "open_popup_window",
            lambda: studio_calls.append("analyzer_studio"),
        )
        monkeypatch.setattr(
            ctrl.analyzer_panel,
            "open_batch_export_dialog",
            lambda: studio_calls.append("batch_export"),
        )

        seg_sub = _find_submenu(menubar.analysis_menu, "Segmentation")
        _find_action(seg_sub, "Review").trigger()
        assert ctrl.segmentation_panel.stack.currentIndex() == 2
        _find_action(seg_sub, "Segmentation Disagreement QC...").trigger()

        pheno_sub = _find_submenu(menubar.analysis_menu, "Phenotyper")
        _find_action(pheno_sub, "Clustering").trigger()
        assert ctrl.phenotyper_panel.stack.currentIndex() == 1
        _find_action(pheno_sub, "Manual Gating Studio...").trigger()
        _find_action(pheno_sub, "HITL Ensemble Studio...").trigger()
        _find_action(pheno_sub, "Phenotyping Diagnostics...").trigger()

        expr_sub = _find_submenu(menubar.analysis_menu, "Expression")
        _find_action(expr_sub, "Marker Expression Studio...").trigger()

        ana_sub = _find_submenu(menubar.analysis_menu, "Spatial Analyzer")
        _find_action(ana_sub, "Interactions").trigger()
        assert ctrl.analyzer_panel.stack.currentIndex() == 2
        _find_action(ana_sub, "Figure Studio...").trigger()
        _find_action(ana_sub, "Spatial Batch Export...").trigger()

        assert studio_calls == [
            "seg_studio",
            "gating_studio",
            "hitl_studio",
            "pheno_diag",
            "expr_studio",
            "analyzer_studio",
            "batch_export",
        ]

        # Help menu wiring
        _find_action(menubar.help_menu, "About IRIS").trigger()
        assert menubar.about_dialog is not None and menubar.about_dialog.isVisible()
        menubar.about_dialog.close()

        monkeypatch.setattr(
            "iris_viewer.main.collect_runtime_info",
            lambda: {
                "version": __version__,
                "os_name": "macOS",
                "os_release": "24.0",
                "arch": "arm64",
                "python_version": "3.10.0",
                "cpu_cores": 8,
                "ram_gb": 16.0,
                "torch": {"available": False},
                "packages": {"napari": (True, "0.7.1")},
                "segmentation_backends": {},
                "cache_dirs": {"TORCH_HOME": str(tmp_path / "torch")},
                "qt_api": "pyqt6",
                "compute_device": "auto",
                "log_verbosity": "detailed",
                "log_file": None,
            },
        )
        _find_action(menubar.help_menu, "System & Runtime Diagnostics...").trigger()
        assert menubar.diagnostics_dialog is not None and menubar.diagnostics_dialog.isVisible()
        diag_text = menubar.diagnostics_dialog._diag_editor.toPlainText()
        assert "IRIS" in diag_text and "napari: installed (0.7.1)" in diag_text
        from qtpy.QtWidgets import QPushButton

        copy_btns = [
            b for b in menubar.diagnostics_dialog.findChildren(QPushButton) if b.text() == "Copy"
        ]
        assert len(copy_btns) == 1
        copy_btns[0].click()
        assert QApplication.clipboard().text() == diag_text
        menubar.diagnostics_dialog.close()

        info_msgs: List[str] = []
        monkeypatch.setattr(
            "iris_viewer.shortcut_installer.install_desktop_shortcut",
            lambda **kw: {
                "platform": "darwin",
                "app_bundle": str(tmp_path / "IRIS.app"),
                "desktop_shortcut": str(tmp_path / "Desktop" / "IRIS.app"),
                **kw,
            },
        )
        monkeypatch.setattr(
            QMessageBox,
            "information",
            staticmethod(lambda _p, title, msg: info_msgs.append(f"{title}: {msg}")),
        )
        _find_action(menubar.help_menu, "Install Desktop / App Shortcut...").trigger()
        assert len(info_msgs) == 1 and "IRIS.app" in info_msgs[0]
    finally:
        _close_controller(ctrl, qapp)
