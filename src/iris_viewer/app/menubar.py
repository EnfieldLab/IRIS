"""Runtime desktop branding, non-destructive dock recovery, and pure-Qt IRIS menu bar."""
from __future__ import annotations

import ctypes
import ctypes.util
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from qtpy.QtCore import Qt
from qtpy.QtGui import QAction, QIcon, QImage, QKeySequence, QPixmap
from qtpy.QtWidgets import (
    QApplication,
    QDialog,
    QDockWidget,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from iris_common.logging import log_warn
from iris_common.widgets.theme import (
    BUTTON_PRIMARY,
    BUTTON_SECONDARY,
    COLOR_CARD_BORDER,
    COLOR_MUTED,
    COLOR_TEXT_HEADER,
    COLOR_WELL_BG,
    DIALOG_DARK_THEME,
    SECTION_TITLE_STYLE,
)
from iris_viewer import __version__

IRIS_DOCK_SPECS: Tuple[Tuple[str, str, Tuple[str, ...]], ...] = (
    ("Legend", "left", ("legend_widget",)),
    ("Control", "right", ("control_widget",)),
    ("Canvas", "right", ("comparison_widget", "multi_sample_widget")),
    ("Segmentation", "right", ("segmentation_panel",)),
    ("Phenotyper", "right", ("phenotyper_panel",)),
    ("Expression", "right", ("marker_widget", "expression_widget")),
    ("Analyzer", "right", ("analyzer_panel",)),
)

NAPARI_DEFAULT_MENU_ATTRS: Tuple[str, ...] = (
    "file_menu",
    "view_menu",
    "layers_menu",
    "plugins_menu",
    "window_menu",
    "help_menu",
    "_debug_menu",
)

_NAPARI_HIDDEN_VIEWER_BUTTONS: Tuple[str, ...] = (
    "ndisplayButton",
    "rollDimsButton",
    "transposeDimsButton",
    "gridViewButton",
    "consoleButton",
)

_NAPARI_HIDDEN_LAYER_BUTTONS: Tuple[str, ...] = (
    "deleteButton",
    "newLabelsButton",
    "newPointsButton",
    "newShapesButton",
)

_NAPARI_UNBOUND_ACTIONS: Tuple[str, ...] = (
    "napari:toggle_ndisplay",
    "napari:roll_axes",
    "napari:transpose_axes",
    "napari:rotate_layers",
    "napari:toggle_grid",
    "napari:toggle_theme",
    "napari:toggle_console_visibility",
    "napari:show_shortcuts",
    "napari:delete_selected_layers",
    "napari:toggle_unselected_visibility",
    "napari:show_only_layer_above",
    "napari:show_only_layer_below",
    "napari:activate_image_transform_mode",
    "napari:orient_plane_normal_along_x",
    "napari:orient_plane_normal_along_y",
    "napari:orient_plane_normal_along_z",
    "napari:orient_plane_normal_along_view_direction",
    "napari:activate_labels_erase_mode",
    "napari:activate_labels_paint_mode",
    "napari:activate_labels_polygon_mode",
    "napari:activate_labels_fill_mode",
    "napari:activate_labels_transform_mode",
    "napari:new_label",
    "napari:activate_points_add_mode",
    "napari:activate_points_transform_mode",
    "napari:delete_selected_points",
    "napari:activate_shapes_transform_mode",
)

_NAPARI_UNBOUND_APP_COMMANDS: Tuple[str, ...] = (
    "napari.window.view.toggle_command_palette",
    "napari.window.debug.start_trace_dialog",
    "napari.window.debug.stop_trace",
    "napari.window.file.show_preferences_dialog",
)

_VIEWER_BLOCKED_FUNCS = frozenset(
    {
        "toggle_ndisplay",
        "roll_axes",
        "transpose_axes",
        "rotate_layers",
        "toggle_grid",
        "toggle_theme",
        "toggle_console_visibility",
        "show_shortcuts",
        "delete_selected_layers",
        "toggle_unselected_visibility",
        "show_only_layer_above",
        "show_only_layer_below",
    }
)

_SCALE_BAR_POSITION_SPECS: Tuple[Tuple[str, str], ...] = (
    ("Bottom-Right", "bottom_right"),
    ("Bottom-Left", "bottom_left"),
    ("Top-Right", "top_right"),
    ("Top-Left", "top_left"),
)

_MASK_DISPLAY_SPECS: Tuple[Tuple[str, str], ...] = (
    ("Filled", "filled"),
    ("Outline", "outline"),
)


_QAPP_REF: Optional[QApplication] = None


class _ProcessSerialNumber(ctypes.Structure):
    _fields_ = [
        ("highLongOfPSN", ctypes.c_uint32),
        ("lowLongOfPSN", ctypes.c_uint32),
    ]


def _set_macos_process_name(name: str = "IRIS") -> None:
    """Set macOS Carbon/AppKit process name via ``CPSSetProcessName`` best-effort."""
    if not {"darwin": True, "win32": False}.get(sys.platform, False):
        return
    try:
        lib_path = ctypes.util.find_library("ApplicationServices")
        if not lib_path:
            return
        app_services = ctypes.CDLL(lib_path)
        cps_set = getattr(app_services, "CPSSetProcessName", None)
        if cps_set is None:
            return
        cps_set.argtypes = [ctypes.POINTER(_ProcessSerialNumber), ctypes.c_char_p]
        cps_set.restype = ctypes.c_int32
        psn = _ProcessSerialNumber(0, 2)
        cps_set(ctypes.byref(psn), name.encode("utf-8"))
    except Exception:
        pass


def _set_windows_app_user_model_id(app_id: str) -> None:
    """Assign Windows taskbar AppUserModelID best-effort."""
    if sys.platform != "win32":
        return
    try:
        windll = getattr(ctypes, "windll", None)
        if windll is not None and hasattr(windll, "shell32"):
            windll.shell32.SetCurrentProcessExplicitAppUserModelID(app_id)
    except Exception:
        pass


def build_iris_qicon(size: int = 256) -> QIcon:
    """Build a crisp ``QIcon`` from the headless Pillow IRIS squircle artwork."""
    from iris_viewer.shortcut_installer import generate_iris_app_icon_image

    pil_img = generate_iris_app_icon_image(size=size).convert("RGBA")
    raw = pil_img.tobytes("raw", "RGBA")
    rgba_fmt = getattr(QImage, "Format_RGBA8888", None)
    if rgba_fmt is None:
        rgba_fmt = QImage.Format.Format_RGBA8888
    qimg = QImage(
        raw,
        pil_img.width,
        pil_img.height,
        pil_img.width * 4,
        rgba_fmt,
    ).copy()
    return QIcon(QPixmap.fromImage(qimg))


def apply_iris_runtime_branding() -> None:
    """Configure Windows AppUserModelID, Qt QApplication branding, and macOS menu title."""
    global _QAPP_REF
    _set_windows_app_user_model_id(f"EnfieldLab.IRIS.Viewer.{__version__}")

    app = QApplication.instance()
    if app is None:
        try:
            import qtpy

            if getattr(qtpy, "PYQT5", False):
                aa_scale = getattr(Qt.ApplicationAttribute, "AA_EnableHighDpiScaling", None)
                aa_pixmap = getattr(Qt.ApplicationAttribute, "AA_UseHighDpiPixmaps", None)
                if aa_scale is not None:
                    QApplication.setAttribute(aa_scale)
                if aa_pixmap is not None:
                    QApplication.setAttribute(aa_pixmap)
        except Exception:
            pass

        app = QApplication(["IRIS", *sys.argv[1:]])
        _QAPP_REF = app
        app.setApplicationName("IRIS")
        app.setApplicationDisplayName("IRIS")
        app.setApplicationVersion(__version__)
        app.setOrganizationName("EnfieldLab")
        app.setOrganizationDomain("enfieldlab.org")
        try:
            app.setWindowIcon(build_iris_qicon(256))
        except Exception:
            pass
        try:
            from napari._qt.qt_event_filters import QtToolTipEventFilter

            app.installEventFilter(QtToolTipEventFilter(app))
        except Exception:
            pass

    _set_macos_process_name("IRIS")


def format_runtime_diagnostics_text(info: Dict[str, Any]) -> str:
    """Format ``collect_runtime_info()`` dictionary into clean diagnostic lines."""
    ram_gb = info.get("ram_gb")
    ram_txt = f"{float(ram_gb):.1f} GB" if ram_gb is not None else "Unknown"
    cpu_cores = info.get("cpu_cores")
    cpu_txt = str(cpu_cores) if cpu_cores is not None else "Unknown"
    lines: List[str] = [
        f"IRIS {info.get('version', __version__)} System & Runtime Diagnostics",
        (
            f"System: {info.get('os_name', '')} {info.get('os_release', '')} "
            f"({info.get('arch', 'unknown')}) | Python {info.get('python_version', '')}"
        ),
        f"Hardware: {cpu_txt} CPU cores | RAM {ram_txt}",
    ]
    t_info = info.get("torch") or {}
    if t_info.get("available"):
        cuda_txt = (
            f"available ({t_info.get('cuda_device_name') or 'GPU'})"
            if t_info.get("cuda_available")
            else "unavailable"
        )
        mps_txt = "available" if t_info.get("mps_available") else "unavailable"
        lines.append(
            f"PyTorch: {t_info.get('version', 'unknown')} | CUDA: {cuda_txt} | "
            f"MPS: {mps_txt} | Device Pref: {info.get('compute_device', 'auto')}"
        )
    else:
        lines.append(
            f"PyTorch: not installed | Device Pref: {info.get('compute_device', 'auto')}"
        )

    lines.append(
        f"Runtime: QT_API={info.get('qt_api', '')} | "
        f"Log Verbosity={info.get('log_verbosity', '')} | "
        f"Log File={info.get('log_file') or 'none'}"
    )
    lines.append("")
    lines.append("Optional Packages:")
    for pkg_label, entry in (info.get("packages") or {}).items():
        if isinstance(entry, (tuple, list)) and len(entry) == 2:
            avail, ver = entry
            status = (
                f"installed ({ver})"
                if (avail and ver)
                else ("installed" if avail else "not installed")
            )
        else:
            status = str(entry)
        lines.append(f"  - {pkg_label}: {status}")

    seg_backends = info.get("segmentation_backends") or {}
    if isinstance(seg_backends, dict) and seg_backends:
        lines.append("")
        lines.append("Segmentation Backends:")
        for key, entry in seg_backends.items():
            if not isinstance(entry, dict):
                continue
            disp = str(entry.get("name") or key)
            if entry.get("available"):
                ver = entry.get("version")
                ver_txt = f"installed ({ver})" if ver else "installed"
                model = entry.get("default_model") or "default"
                cached = (
                    "weights cached"
                    if entry.get("weights_cached")
                    else "auto-download on run"
                )
                lines.append(f"  - {disp}: {ver_txt} | default={model} ({cached})")
            else:
                lines.append(f"  - {disp}: not installed")

    cache_dirs = info.get("cache_dirs") or {}
    if isinstance(cache_dirs, dict) and cache_dirs:
        lines.append("")
        lines.append("Cache Directories:")
        for env_key, dir_val in cache_dirs.items():
            lines.append(f"  - {env_key}: {dir_val}")

    return "\n".join(lines)


def format_ground_truth_verification_text(report: Dict[str, Any]) -> str:
    """Format ``verify_all_synthetic_ground_truth()`` report into readable text."""
    suites = list(report.get("suites") or [])
    checks = list(report.get("checks") or [])
    passed = int(report.get("passed_count", 0))
    total = int(report.get("total_count", len(checks)))
    elapsed = float(report.get("elapsed_s", 0.0))
    overall = "PASS" if report.get("all_passed") else "FAIL"

    lines: List[str] = [
        f"IRIS {__version__} Analytical Ground-Truth Verification",
        f"[{overall}] {passed}/{total} checks passed across {len(suites)} suites in {elapsed:.3f}s",
        "",
        "Suites:",
    ]
    for suite in suites:
        s_badge = "PASS" if suite.get("passed") else "FAIL"
        lines.append(
            f"  [{s_badge}] {suite.get('name', '')} ({float(suite.get('elapsed_s', 0.0)):.3f}s)"
        )
    if checks:
        lines.append("")
        lines.append("Checks:")
        for item in checks:
            c_badge = "PASS" if item.get("passed") else "FAIL"
            lines.append(
                f"  [{c_badge}] {item.get('suite', '')}::{item.get('name', '')}: "
                f"{item.get('detail', '')}"
            )
    return "\n".join(lines)


def _resolve_no_role() -> Any:
    role_enum = getattr(QAction, "MenuRole", None)
    return role_enum.NoRole if role_enum is not None else QAction.NoRole


def _normalize_sb_pos_key(value: Any) -> str:
    norm = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    return norm if norm in {"bottom_left", "bottom_right", "top_left", "top_right"} else "bottom_left"


def _scrub_keymap_dict(
    keymap: Any,
    *,
    blocked_keys_upper: frozenset[str] = frozenset(),
    blocked_funcs: frozenset[str] = frozenset(),
) -> None:
    if not isinstance(keymap, dict) or not keymap:
        return
    for key, fn in list(keymap.items()):
        key_txt = str(key).strip().upper()
        fn_name = str(getattr(fn, "__name__", "") or "")
        if key_txt in blocked_keys_upper or fn_name in blocked_funcs:
            keymap.pop(key, None)


def _resolve_controller_widget(
    controller: Any, attr_names: Sequence[str]
) -> Optional[QWidget]:
    for attr in attr_names:
        widget = getattr(controller, attr, None)
        if widget is not None:
            return widget
    return None


def _is_dock_alive_for_widget(
    dock: Any, qt_window: Any, inner_widget: Optional[QWidget]
) -> bool:
    if dock is None or not isinstance(dock, QDockWidget):
        return False
    try:
        if inner_widget is not None:
            if dock.widget() is not inner_widget:
                return False
        if dock.parent() is not qt_window and dock not in qt_window.findChildren(QDockWidget):
            return False
        _ = dock.isHidden()
        return True
    except RuntimeError:
        return False


def _find_live_iris_dock(
    controller: Any,
    name: str,
    widget_attrs: Sequence[str],
) -> Optional[QDockWidget]:
    viewer = getattr(controller, "viewer", None)
    window = getattr(viewer, "window", None) if viewer is not None else None
    qt_window = getattr(window, "_qt_window", None) if window is not None else None
    if qt_window is None:
        return None

    inner_widget = _resolve_controller_widget(controller, widget_attrs)
    candidates: List[Any] = []

    iris_docks = getattr(controller, "_iris_docks", None)
    if isinstance(iris_docks, dict) and name in iris_docks:
        candidates.append(iris_docks[name])

    wrapped = getattr(window, "_wrapped_dock_widgets", None)
    if isinstance(wrapped, dict) and name in wrapped:
        candidates.append(wrapped[name])

    for child in qt_window.findChildren(QDockWidget):
        try:
            title_match = child.windowTitle() == name or getattr(child, "name", None) == name
            widget_match = inner_widget is not None and child.widget() is inner_widget
            if title_match or widget_match:
                candidates.append(child)
        except RuntimeError:
            continue

    for cand in candidates:
        if _is_dock_alive_for_widget(cand, qt_window, inner_widget):
            return cand
    return None


def _bind_non_destructive_close(dock: QDockWidget) -> None:
    """Replace Napari's destructive ``destroyOnClose`` with ``dock.close``."""
    dock.destroyOnClose = dock.close


class IrisMenuBar:
    """Pure-Qt top menu bar, workspace chrome guards, recoverable docks, and Help dialogs."""

    def __init__(self, controller: Any) -> None:
        self.controller = controller
        self.viewer = controller.viewer
        self.window = self.viewer.window
        self.qt_window = self.window._qt_window
        self.menu_bar = self.qt_window.menuBar()
        self._initial_clear_canvas = getattr(
            getattr(controller, "multi_sample_svc", None), "clear_canvas", None
        )

        self.panel_actions: Dict[str, QAction] = {}
        self.napari_dock_actions: Dict[str, QAction] = {}
        self.view_actions: Dict[str, QAction] = {}
        self.scale_bar_pos_actions: Dict[str, QAction] = {}
        self.mask_display_actions: Dict[str, QAction] = {}

        self.about_dialog: Optional[QDialog] = None
        self.diagnostics_dialog: Optional[QDialog] = None
        self.ground_truth_dialog: Optional[QDialog] = None

        self.file_menu = QMenu("&File", self.qt_window)
        self.view_menu = QMenu("&View", self.qt_window)
        self.panels_menu = QMenu("&Panels", self.qt_window)
        self.analysis_menu = QMenu("&Analysis", self.qt_window)
        self.help_menu = QMenu("&Help", self.qt_window)

        self._apply_window_icon()
        self.bind_all_docks()
        self._apply_workspace_chrome_hygiene()
        self._hide_napari_inspector_docks()
        self._unbind_destructive_napari_shortcuts()
        self._build_menus()
        self._bind_live_view_state_signals()

    def _apply_window_icon(self) -> None:
        try:
            icon = build_iris_qicon(256)
        except Exception:
            return
        app = QApplication.instance()
        if app is not None:
            app.setWindowIcon(icon)
        self.qt_window.setWindowIcon(icon)

    def _shortcut_context(self) -> Qt.ShortcutContext:
        ctx_enum = getattr(Qt, "ShortcutContext", None)
        if ctx_enum is not None:
            return ctx_enum.WindowShortcut
        return Qt.WindowShortcut  # type: ignore[return-value]

    def _add_menu_action(
        self,
        menu: QMenu,
        text: str,
        callback: Optional[Callable[..., Any]] = None,
        *,
        shortcut: Optional[str] = None,
        shortcuts: Optional[Sequence[str]] = None,
        checkable: bool = False,
        use_triggered_for_checkable: bool = False,
        role: Optional[Any] = None,
    ) -> QAction:
        action = QAction(text, menu)
        if checkable:
            action.setCheckable(True)
        if shortcuts:
            action.setShortcuts([QKeySequence(s) for s in shortcuts])
            action.setShortcutContext(self._shortcut_context())
            if self.qt_window is not None and hasattr(self.qt_window, "addAction"):
                self.qt_window.addAction(action)
        elif shortcut:
            action.setShortcut(QKeySequence(shortcut))
            action.setShortcutContext(self._shortcut_context())
            if self.qt_window is not None and hasattr(self.qt_window, "addAction"):
                self.qt_window.addAction(action)
        if role is not None:
            action.setMenuRole(role)
        if callback is not None:
            if checkable and not use_triggered_for_checkable:
                action.toggled.connect(callback)
            else:
                action.triggered.connect(lambda _checked=False, fn=callback: fn())
        menu.addAction(action)
        return action

    def _iris_menus(self) -> Tuple[QMenu, ...]:
        return (
            self.file_menu,
            self.view_menu,
            self.panels_menu,
            self.analysis_menu,
            self.help_menu,
        )

    def _silence_napari_menu(self, napari_menu: Any) -> None:
        """Recursively silence a Napari QModelMenu, strip roles/shortcuts, and detach from menuBar."""
        if napari_menu is None:
            return
        no_role = _resolve_no_role()
        seen: set[int] = set()

        def _silence_tree(menu_obj: Any) -> None:
            if menu_obj is None or id(menu_obj) in seen:
                return
            seen.add(id(menu_obj))
            try:
                m_act = menu_obj.menuAction()
            except RuntimeError:
                return
            if m_act is not None:
                m_act.setMenuRole(no_role)
                m_act.setShortcut(QKeySequence())
                if hasattr(m_act, "setShortcuts"):
                    m_act.setShortcuts([])
                m_act.setEnabled(False)
                m_act.setVisible(False)
            for act in list(menu_obj.actions()):
                try:
                    if not act.isSeparator():
                        act.setMenuRole(no_role)
                        act.setShortcut(QKeySequence())
                        if hasattr(act, "setShortcuts"):
                            act.setShortcuts([])
                        act.setEnabled(False)
                        act.setVisible(False)
                    sub = act.menu()
                except RuntimeError:
                    continue
                if sub is not None:
                    _silence_tree(sub)

        _silence_tree(napari_menu)
        try:
            top_act = napari_menu.menuAction()
            if top_act is not None:
                top_act.setVisible(False)
                if self.menu_bar is not None:
                    self.menu_bar.removeAction(top_act)
        except RuntimeError:
            pass

    def _disable_napari_menubar_toggle_shortcut(self) -> None:
        for owner in (self.window, self.qt_window):
            sc = getattr(owner, "_main_menu_shortcut", None) if owner is not None else None
            if sc is None:
                continue
            try:
                if hasattr(sc, "setEnabled"):
                    sc.setEnabled(False)
                if hasattr(sc, "setKey"):
                    sc.setKey(QKeySequence())
            except RuntimeError:
                continue

    def _hide_napari_default_menus(self) -> None:
        self._disable_napari_menubar_toggle_shortcut()
        iris_set = set(self._iris_menus())
        target_menus: List[Any] = []

        for attr in NAPARI_DEFAULT_MENU_ATTRS:
            napari_menu = getattr(self.window, attr, None)
            if napari_menu is not None and napari_menu not in iris_set and napari_menu not in target_menus:
                target_menus.append(napari_menu)

        if self.menu_bar is not None:
            for act in list(self.menu_bar.actions()):
                try:
                    sub = act.menu()
                except RuntimeError:
                    continue
                if sub is not None:
                    if sub not in iris_set and sub not in target_menus:
                        target_menus.append(sub)
                else:
                    act.setVisible(False)
                    self.menu_bar.removeAction(act)

        for napari_menu in target_menus:
            self._silence_napari_menu(napari_menu)
            orig_rebuild = getattr(napari_menu, "rebuild", None)
            if callable(orig_rebuild) and not getattr(
                napari_menu, "_iris_rebuild_wrapped", False
            ):

                def _wrapped_rebuild(
                    *args: Any,
                    _orig: Any = orig_rebuild,
                    _menu: Any = napari_menu,
                    **kwargs: Any,
                ) -> Any:
                    res = _orig(*args, **kwargs)
                    self._silence_napari_menu(_menu)
                    return res

                napari_menu.rebuild = _wrapped_rebuild
                napari_menu._iris_rebuild_wrapped = True

            about_sig = getattr(napari_menu, "aboutToShow", None)
            if (
                about_sig is not None
                and hasattr(about_sig, "connect")
                and not getattr(napari_menu, "_iris_about_to_show_silenced", False)
            ):

                def _on_about_to_show(_menu: Any = napari_menu) -> None:
                    self._silence_napari_menu(_menu)
                    if _menu is getattr(self.window, "plugins_menu", None):
                        win_menu = getattr(self.window, "window_menu", None)
                        if win_menu is not None:
                            self._silence_napari_menu(win_menu)

                about_sig.connect(_on_about_to_show)
                napari_menu._iris_about_to_show_silenced = True

    def _apply_workspace_chrome_hygiene(self) -> None:
        """Hide destructive Napari viewer/layer buttons and status-bar clutter."""
        qt_viewer = getattr(self.window, "_qt_viewer", None)
        if qt_viewer is not None:
            viewer_buttons = getattr(qt_viewer, "viewerButtons", None)
            if viewer_buttons is not None:
                for btn_attr in _NAPARI_HIDDEN_VIEWER_BUTTONS:
                    btn = getattr(viewer_buttons, btn_attr, None)
                    if btn is not None:
                        try:
                            btn.setEnabled(False)
                            btn.setVisible(False)
                            btn.hide()
                        except RuntimeError:
                            continue

            layer_buttons = getattr(qt_viewer, "layerButtons", None)
            if layer_buttons is not None:
                for btn_attr in _NAPARI_HIDDEN_LAYER_BUTTONS:
                    btn = getattr(layer_buttons, btn_attr, None)
                    if btn is not None:
                        try:
                            btn.setEnabled(False)
                            btn.setVisible(False)
                            btn.hide()
                        except RuntimeError:
                            continue

        if self.qt_window is not None and hasattr(self.qt_window, "statusBar"):
            try:
                status_bar = self.qt_window.statusBar()
            except RuntimeError:
                status_bar = None
            if status_bar is not None:
                if hasattr(status_bar, "setHelpText"):
                    status_bar.setHelpText = lambda _txt="": None
                for sb_attr in ("_activity_item", "_help"):
                    item = getattr(status_bar, sb_attr, None)
                    if item is not None:
                        try:
                            if hasattr(item, "clear"):
                                item.clear()
                            item.setVisible(False)
                            item.hide()
                            item.setVisible = lambda _vis=False: None
                        except RuntimeError:
                            continue

    def _hide_napari_inspector_docks(self) -> None:
        """Close Napari's raw Layer Controls, Layer List, and Console docks, sizing Legend cleanly."""
        left_area = getattr(Qt, "LeftDockWidgetArea", None) or Qt.DockWidgetArea.LeftDockWidgetArea
        horiz = getattr(Qt, "Horizontal", None) or Qt.Orientation.Horizontal

        for dock_attr in ("dockLayerControls", "dockLayerList", "dockConsole"):
            dock = self._resolve_napari_dock(dock_attr)
            if dock is None:
                continue
            try:
                _bind_non_destructive_close(dock)
                if dock.isFloating():
                    dock.setFloating(False)
                if dock_attr in ("dockLayerControls", "dockLayerList") and self.qt_window is not None:
                    self.qt_window.addDockWidget(left_area, dock)
                dock.close()
                dock.hide()
            except RuntimeError:
                continue

        legend_dock = _find_live_iris_dock(self.controller, "Legend", ("legend_widget",))
        if legend_dock is not None:
            try:
                legend_dock.setMinimumWidth(185)
                self.qt_window.resizeDocks([legend_dock], [260], horiz)
                legend_dock.show()
                legend_dock.raise_()
            except Exception:
                pass

    def _scrub_layer_instance_keymap(self, layer: Any) -> None:
        if layer is None:
            return
        try:
            from napari.layers import Image, Labels, Points, Shapes
        except Exception:
            return
        km = getattr(layer, "keymap", None)
        if not isinstance(km, dict) or not km:
            return
        if isinstance(layer, Labels):
            _scrub_keymap_dict(
                km,
                blocked_keys_upper=frozenset({"1", "2", "3", "4", "7", "E", "P", "F", "M"}),
                blocked_funcs=frozenset(
                    {
                        "activate_labels_erase_mode",
                        "activate_labels_paint_mode",
                        "activate_labels_polygon_mode",
                        "activate_labels_fill_mode",
                        "activate_labels_transform_mode",
                        "new_label",
                    }
                ),
            )
        elif isinstance(layer, Points):
            _scrub_keymap_dict(
                km,
                blocked_keys_upper=frozenset({"1", "2", "5", "P", "DELETE", "BACKSPACE"}),
                blocked_funcs=frozenset(
                    {
                        "activate_points_add_mode",
                        "activate_points_transform_mode",
                        "delete_selected_points",
                    }
                ),
            )
        elif isinstance(layer, Shapes):
            _scrub_keymap_dict(
                km,
                blocked_keys_upper=frozenset({"7"}),
                blocked_funcs=frozenset({"activate_shapes_transform_mode"}),
            )
        elif isinstance(layer, Image):
            _scrub_keymap_dict(
                km,
                blocked_keys_upper=frozenset({"2", "X", "Y", "Z", "O"}),
                blocked_funcs=frozenset(
                    {
                        "activate_image_transform_mode",
                        "orient_plane_normal_along_x",
                        "orient_plane_normal_along_y",
                        "orient_plane_normal_along_z",
                        "orient_plane_normal_along_view_direction",
                    }
                ),
            )

    def _unbind_destructive_napari_shortcuts(self) -> None:
        """Unbind 2D-breaking viewer/layer shortcuts while preserving Space, C, and Shapes ROI tools."""
        try:
            from napari.utils.action_manager import action_manager

            actions_map = getattr(action_manager, "_actions", {}) or {}
            shortcuts_map = getattr(action_manager, "_shortcuts", {})
            for act_name in _NAPARI_UNBOUND_ACTIONS:
                try:
                    if act_name in actions_map:
                        action_manager.unbind_shortcut(act_name)
                    elif isinstance(shortcuts_map, dict):
                        shortcuts_map.pop(act_name, None)
                    if isinstance(shortcuts_map, dict):
                        shortcuts_map.pop(act_name, None)
                except Exception:
                    continue
        except Exception:
            pass

        try:
            from napari._app_model import get_app_model

            app = get_app_model()
            kb_reg = getattr(app, "keybindings", None)
            raw_map = getattr(kb_reg, "_keymap", None)
            if isinstance(raw_map, dict):
                blocked_cmds = set(_NAPARI_UNBOUND_APP_COMMANDS)
                removed_any = False
                for key_int in list(raw_map.keys()):
                    entries = raw_map.get(key_int)
                    if not isinstance(entries, list):
                        continue
                    kept = [
                        e for e in entries if getattr(e, "command_id", None) not in blocked_cmds
                    ]
                    if len(kept) != len(entries):
                        removed_any = True
                        if kept:
                            raw_map[key_int] = kept
                        else:
                            raw_map.pop(key_int, None)
                if removed_any and hasattr(kb_reg, "unregistered"):
                    kb_reg.unregistered.emit()
        except Exception:
            pass

        try:
            from napari.utils.key_bindings import USER_KEYMAP

            _scrub_keymap_dict(USER_KEYMAP, blocked_funcs=_VIEWER_BLOCKED_FUNCS)
        except Exception:
            pass

        try:
            _scrub_keymap_dict(
                getattr(self.viewer, "keymap", None),
                blocked_funcs=_VIEWER_BLOCKED_FUNCS,
            )
            for cls in type(self.viewer).__mro__:
                _scrub_keymap_dict(
                    cls.__dict__.get("class_keymap"),
                    blocked_funcs=_VIEWER_BLOCKED_FUNCS,
                )
        except Exception:
            pass

        try:
            from napari.layers import Image, Labels, Points, Shapes

            layer_specs = (
                (
                    Image,
                    frozenset({"2", "X", "Y", "Z", "O"}),
                    frozenset(
                        {
                            "activate_image_transform_mode",
                            "orient_plane_normal_along_x",
                            "orient_plane_normal_along_y",
                            "orient_plane_normal_along_z",
                            "orient_plane_normal_along_view_direction",
                        }
                    ),
                ),
                (
                    Labels,
                    frozenset({"1", "2", "3", "4", "7", "E", "P", "F", "M"}),
                    frozenset(
                        {
                            "activate_labels_erase_mode",
                            "activate_labels_paint_mode",
                            "activate_labels_polygon_mode",
                            "activate_labels_fill_mode",
                            "activate_labels_transform_mode",
                            "new_label",
                        }
                    ),
                ),
                (
                    Points,
                    frozenset({"1", "2", "5", "P", "DELETE", "BACKSPACE"}),
                    frozenset(
                        {
                            "activate_points_add_mode",
                            "activate_points_transform_mode",
                            "delete_selected_points",
                        }
                    ),
                ),
                (
                    Shapes,
                    frozenset({"7"}),
                    frozenset({"activate_shapes_transform_mode"}),
                ),
            )
            for layer_cls, blocked_keys, blocked_funcs in layer_specs:
                _scrub_keymap_dict(
                    layer_cls.__dict__.get("class_keymap"),
                    blocked_keys_upper=blocked_keys,
                    blocked_funcs=blocked_funcs,
                )
                for base_cls in layer_cls.__mro__[1:]:
                    _scrub_keymap_dict(
                        base_cls.__dict__.get("class_keymap"),
                        blocked_funcs=blocked_funcs,
                    )

            layers_list = getattr(self.viewer, "layers", None)
            if layers_list is not None:
                for existing_layer in list(layers_list):
                    self._scrub_layer_instance_keymap(existing_layer)
                events = getattr(layers_list, "events", None)
                inserted = getattr(events, "inserted", None)
                if (
                    inserted is not None
                    and hasattr(inserted, "connect")
                    and not getattr(layers_list, "_iris_keymap_scrub_bound", False)
                ):
                    inserted.connect(
                        lambda ev: self._scrub_layer_instance_keymap(
                            getattr(ev, "value", None)
                        )
                    )
                    layers_list._iris_keymap_scrub_bound = True
        except Exception:
            pass

    def _build_menus(self) -> None:
        self._hide_napari_default_menus()
        self._populate_file_menu()
        self._populate_view_menu()
        self._populate_panels_menu()
        self._populate_analysis_menu()
        self._populate_help_menu()

        for menu in self._iris_menus():
            self.menu_bar.addMenu(menu)

        self._sync_view_actions()
        self._sync_panel_actions()
        self._sync_napari_dock_actions()

    def _populate_file_menu(self) -> None:
        def _cw_call(slot_name: str) -> Callable[[], None]:
            def _invoke() -> None:
                cw = getattr(self.controller, "control_widget", None)
                if cw is not None and hasattr(cw, slot_name):
                    getattr(cw, slot_name)()

            return _invoke

        self._add_menu_action(
            self.file_menu,
            "Open Image Directory...",
            _cw_call("_on_load_dir_clicked"),
            shortcut="Ctrl+Shift+O",
        )
        self._add_menu_action(
            self.file_menu,
            "Open Single Image...",
            _cw_call("_on_load_file_clicked"),
            shortcut="Ctrl+O",
        )
        self.file_menu.addSeparator()
        self._add_menu_action(
            self.file_menu,
            "Load Segmentation Mask...",
            _cw_call("_on_load_mask_clicked"),
        )
        self._add_menu_action(
            self.file_menu,
            "Load Saved Mask Directory...",
            _cw_call("_on_load_mask_dir_clicked"),
        )
        self._add_menu_action(
            self.file_menu,
            "Load Cell Table / AnnData...",
            _cw_call("_on_load_anno_clicked"),
        )
        self.file_menu.addSeparator()
        self._add_menu_action(
            self.file_menu,
            "Load Marker Colors...",
            _cw_call("_on_load_marker_color_clicked"),
        )
        self._add_menu_action(
            self.file_menu,
            "Load Cell-Type Colors...",
            _cw_call("_on_load_celltype_color_clicked"),
        )
        self.file_menu.addSeparator()
        self._add_menu_action(
            self.file_menu,
            "Load Session...",
            lambda: self.controller._load_session(),
            shortcut="Ctrl+Shift+L",
        )
        self._add_menu_action(
            self.file_menu,
            "Save Session...",
            lambda: self.controller._save_session(),
            shortcut="Ctrl+S",
        )
        self.file_menu.addSeparator()
        self._add_menu_action(
            self.file_menu,
            "Export Mask...",
            _cw_call("_on_export_mask_clicked"),
        )
        self._add_menu_action(
            self.file_menu,
            "Export Features...",
            _cw_call("_on_export_features_clicked"),
        )
        self._add_menu_action(
            self.file_menu,
            "Export Disagreement...",
            _cw_call("_on_export_confidence_clicked"),
        )
        self._add_menu_action(
            self.file_menu,
            "Export Phenotypes...",
            _cw_call("_on_export_phenotypes_clicked"),
        )
        self.file_menu.addSeparator()
        self._add_menu_action(
            self.file_menu,
            "Copy Canvas to Clipboard",
            _cw_call("_on_copy_canvas_clicked"),
            shortcut="Alt+C",
        )
        self._add_menu_action(
            self.file_menu,
            "Save Canvas Screenshot...",
            self._save_canvas_screenshot,
            shortcuts=("Ctrl+Shift+S", "Alt+S"),
        )
        self._add_menu_action(
            self.file_menu,
            "Save Full Viewer Screenshot...",
            _cw_call("_on_save_viewer_clicked"),
        )
        self.file_menu.addSeparator()

        quit_role = getattr(QAction, "MenuRole", None)
        role_val = quit_role.QuitRole if quit_role is not None else QAction.QuitRole
        self._add_menu_action(
            self.file_menu,
            "Quit IRIS",
            self._quit_iris,
            shortcut="Ctrl+Q",
            role=role_val,
        )

    def _populate_view_menu(self) -> None:
        self._add_menu_action(
            self.view_menu,
            "Fit / Reset Canvas View",
            self.reset_canvas_view,
            shortcut="Ctrl+0",
        )
        self._add_menu_action(
            self.view_menu,
            "Zoom In",
            self._zoom_in,
            shortcut="Ctrl+=",
        )
        self._add_menu_action(
            self.view_menu,
            "Zoom Out",
            self._zoom_out,
            shortcut="Ctrl+-",
        )
        self.view_actions["lock_camera"] = self._add_menu_action(
            self.view_menu,
            "Lock Camera View",
            self._on_lock_camera_action_toggled,
            shortcut="Ctrl+L",
            checkable=True,
        )

        self.view_menu.addSeparator()
        self.view_actions["canvas_legend"] = self._add_menu_action(
            self.view_menu,
            "Show On-Canvas Legend",
            lambda checked: self._set_control_checkbox("chk_canvas_legend", checked),
            checkable=True,
        )
        self.view_actions["scale_bar"] = self._add_menu_action(
            self.view_menu,
            "Show Scale Bar",
            lambda checked: self._set_control_checkbox("chk_show_scalebar", checked),
            checkable=True,
        )
        self.view_actions["scale_bar_label"] = self._add_menu_action(
            self.view_menu,
            "Show Scale Bar Label",
            lambda checked: self._set_control_checkbox("chk_show_scalebar_text", checked),
            checkable=True,
        )

        sb_pos_menu = QMenu("Scale Bar Position", self.view_menu)
        for label, pos_key in _SCALE_BAR_POSITION_SPECS:
            act = self._add_menu_action(
                sb_pos_menu,
                label,
                lambda disp=label: self._set_scale_bar_position(disp),
                checkable=True,
                use_triggered_for_checkable=True,
            )
            self.scale_bar_pos_actions[pos_key] = act
        sb_pos_menu.aboutToShow.connect(self._sync_view_actions)
        self.view_menu.addMenu(sb_pos_menu)

        self.view_actions["outer_contours"] = self._add_menu_action(
            self.view_menu,
            "Show Cell Outer Contours",
            self._on_outer_contours_action_toggled,
            checkable=True,
        )

        mask_menu = QMenu("Mask Display", self.view_menu)
        for label, mode_key in _MASK_DISPLAY_SPECS:
            act = self._add_menu_action(
                mask_menu,
                label,
                lambda key=mode_key: self._set_mask_display_mode(key),
                checkable=True,
                use_triggered_for_checkable=True,
            )
            self.mask_display_actions[mode_key] = act
        mask_menu.aboutToShow.connect(self._sync_view_actions)
        self.view_menu.addMenu(mask_menu)

        self.view_menu.addSeparator()
        self._add_menu_action(
            self.view_menu,
            "Clear Canvas",
            self._clear_canvas,
        )
        self._add_menu_action(
            self.view_menu,
            "Auto-Detect Tissue Boundary",
            self._auto_detect_tissue_boundary,
        )
        self._add_menu_action(
            self.view_menu,
            "Save Tissue Boundary",
            self._save_tissue_boundary,
        )

        self.view_menu.addSeparator()
        fs_shortcut = {"darwin": "Meta+Ctrl+F", "win32": "F11"}.get(sys.platform, "F11")
        self.view_actions["fullscreen"] = self._add_menu_action(
            self.view_menu,
            "Toggle Full Screen",
            self._toggle_fullscreen_action,
            shortcut=fs_shortcut,
            checkable=True,
            use_triggered_for_checkable=True,
        )
        self.view_menu.aboutToShow.connect(self._sync_view_actions)

    def _populate_panels_menu(self) -> None:
        for name, _area, _attrs in IRIS_DOCK_SPECS:
            act = self._add_menu_action(
                self.panels_menu,
                name,
                lambda checked, dock_name=name: self._on_panel_toggled(dock_name, checked),
                checkable=True,
            )
            self.panel_actions[name] = act

        self.panels_menu.addSeparator()
        self._add_menu_action(
            self.panels_menu,
            "Show All IRIS Panels",
            self.show_all_iris_panels,
        )
        self._add_menu_action(
            self.panels_menu,
            "Restore Default IRIS Layout",
            self.restore_default_layout,
        )
        self._add_menu_action(
            self.panels_menu,
            "Reset Canvas View",
            self.reset_canvas_view,
        )
        self.panels_menu.addSeparator()

        inspector_menu = QMenu("Inspector Docks", self.panels_menu)
        for label, attr in (
            ("Layer Controls", "dockLayerControls"),
            ("Layer List", "dockLayerList"),
        ):
            act = self._add_menu_action(
                inspector_menu,
                label,
                lambda checked, dock_attr=attr: self._on_napari_dock_toggled(dock_attr, checked),
                checkable=True,
            )
            self.napari_dock_actions[attr] = act
        inspector_menu.aboutToShow.connect(self._sync_napari_dock_actions)
        self.panels_menu.addMenu(inspector_menu)
        self.panels_menu.aboutToShow.connect(self._sync_panel_actions)

    def _populate_analysis_menu(self) -> None:
        seg_menu = QMenu("Segmentation", self.analysis_menu)
        for label, idx in (
            ("Tissue QC", 0),
            ("Segment", 1),
            ("Review", 2),
            ("Features", 3),
        ):
            self._add_menu_action(
                seg_menu,
                label,
                lambda sub_idx=idx: self._open_subpanel(
                    "Segmentation", "segmentation_panel", sub_idx
                ),
            )
        seg_menu.addSeparator()
        self._add_menu_action(
            seg_menu,
            "Segmentation Disagreement QC...",
            lambda: self._open_studio(
                "Segmentation", "segmentation_panel", ("open_studio_dialog",)
            ),
        )
        self._add_menu_action(
            seg_menu,
            "Compute Model Disagreement",
            self._trigger_compute_disagreement,
        )
        self._add_menu_action(
            seg_menu,
            "Extract Cell Features",
            self._trigger_extract_features,
        )
        self.analysis_menu.addMenu(seg_menu)

        pheno_menu = QMenu("Phenotyper", self.analysis_menu)
        for label, idx in (
            ("Manual Gating", 0),
            ("Clustering", 1),
            ("HITL Ensemble", 2),
            ("ASTIR", 3),
            ("MAPS", 4),
            ("STELLAR", 5),
            ("CellSighter", 6),
            ("Nimbus", 7),
        ):
            self._add_menu_action(
                pheno_menu,
                label,
                lambda sub_idx=idx: self._open_subpanel(
                    "Phenotyper", "phenotyper_panel", sub_idx
                ),
            )
        pheno_menu.addSeparator()
        self._add_menu_action(
            pheno_menu,
            "Manual Gating Studio...",
            lambda: self._open_subpanel_and_studio(
                "Phenotyper", "phenotyper_panel", 0, ("manual_gating", "open_popup_window")
            ),
        )
        self._add_menu_action(
            pheno_menu,
            "Cohort Gating Impact...",
            lambda: self._open_subpanel_and_studio(
                "Phenotyper", "phenotyper_panel", 0, ("manual_gating", "open_impact_window")
            ),
        )
        self._add_menu_action(
            pheno_menu,
            "HITL Ensemble Studio...",
            lambda: self._open_subpanel_and_studio(
                "Phenotyper", "phenotyper_panel", 2, ("open_ensemble_studio_dialog",)
            ),
        )
        self._add_menu_action(
            pheno_menu,
            "Phenotyping Diagnostics...",
            lambda: self._open_studio(
                "Phenotyper", "phenotyper_panel", ("open_phenotyping_diagnostics",)
            ),
        )
        self.analysis_menu.addMenu(pheno_menu)

        expr_menu = QMenu("Expression", self.analysis_menu)
        self._add_menu_action(
            expr_menu,
            "Show Expression Panel",
            lambda: self._focus_dock("Expression"),
        )
        self._add_menu_action(
            expr_menu,
            "Marker Expression Studio...",
            lambda: self._open_studio(
                "Expression",
                ("marker_widget", "expression_widget"),
                ("open_popup_window",),
            ),
        )
        self._add_menu_action(
            expr_menu,
            "Choose Sample Subsets...",
            lambda: self._open_studio(
                "Expression",
                ("marker_widget", "expression_widget"),
                ("_open_subset_dialog",),
            ),
        )
        self.analysis_menu.addMenu(expr_menu)

        analyzer_menu = QMenu("Spatial Analyzer", self.analysis_menu)
        for label, idx in (
            ("Density", 0),
            ("Proportions", 1),
            ("Interactions", 2),
            ("Neighborhoods", 3),
        ):
            self._add_menu_action(
                analyzer_menu,
                label,
                lambda sub_idx=idx: self._open_subpanel("Analyzer", "analyzer_panel", sub_idx),
            )
        analyzer_menu.addSeparator()
        self._add_menu_action(
            analyzer_menu,
            "Publication Figure Studio...",
            lambda: self._open_studio("Analyzer", "analyzer_panel", ("open_popup_window",)),
        )
        self._add_menu_action(
            analyzer_menu,
            "Spatial Batch Export...",
            lambda: self._open_studio(
                "Analyzer", "analyzer_panel", ("open_batch_export_dialog",)
            ),
        )
        self.analysis_menu.addMenu(analyzer_menu)

        self.analysis_menu.addSeparator()
        self._add_menu_action(
            self.analysis_menu,
            "Batch Process All Samples...",
            self._trigger_batch_processing,
        )

    def _populate_help_menu(self) -> None:
        role_enum = getattr(QAction, "MenuRole", None)
        about_role = role_enum.AboutRole if role_enum is not None else QAction.AboutRole
        self._add_menu_action(
            self.help_menu,
            "About IRIS",
            self.show_about_dialog,
            role=about_role,
        )
        self._add_menu_action(
            self.help_menu,
            "System && Runtime Diagnostics...",
            self.show_diagnostics_dialog,
        )
        self._add_menu_action(
            self.help_menu,
            "Verify Analytical Ground Truth...",
            self.show_ground_truth_verification_dialog,
        )
        self.help_menu.addSeparator()
        self._add_menu_action(
            self.help_menu,
            "Install Desktop / App Shortcut...",
            self.install_shortcut_interactive,
        )

    def _bind_live_view_state_signals(self) -> None:
        cw = getattr(self.controller, "control_widget", None)
        lw = getattr(self.controller, "legend_widget", None)

        for widget, attr in (
            (lw, "chk_lock_camera"),
            (cw, "chk_canvas_legend"),
            (cw, "chk_show_scalebar"),
            (cw, "chk_show_scalebar_text"),
            (lw, "chk_outer_contour"),
        ):
            chk = getattr(widget, attr, None) if widget is not None else None
            sig = getattr(chk, "toggled", None)
            if sig is not None and hasattr(sig, "connect"):
                sig.connect(lambda _c: self._sync_view_actions())

        combo_pos = getattr(cw, "combo_sb_pos", None) if cw is not None else None
        if combo_pos is not None and hasattr(combo_pos, "currentIndexChanged"):
            combo_pos.currentIndexChanged.connect(lambda _idx: self._sync_view_actions())

        if lw is not None:
            outer_sig = getattr(lw, "outerContourChanged", None)
            if outer_sig is not None and hasattr(outer_sig, "connect"):
                outer_sig.connect(lambda *_a: self._sync_view_actions())
            for btn_attr in ("btn_mask_filled", "btn_mask_outline"):
                btn = getattr(lw, btn_attr, None)
                if btn is not None and hasattr(btn, "clicked"):
                    btn.clicked.connect(lambda _c=False: self._sync_view_actions())

    @staticmethod
    def _set_action_checked_silent(action: Optional[QAction], checked: bool) -> None:
        if action is None:
            return
        action.blockSignals(True)
        action.setChecked(bool(checked))
        action.blockSignals(False)

    def _is_camera_locked(self) -> bool:
        lw = getattr(self.controller, "legend_widget", None)
        chk = getattr(lw, "chk_lock_camera", None) if lw is not None else None
        if chk is None:
            cw = getattr(self.controller, "control_widget", None)
            chk = getattr(cw, "chk_lock_camera", None) if cw is not None else None
        if chk is not None and bool(chk.isChecked()):
            return True
        cam = getattr(self.viewer, "camera", None)
        if cam is not None and (
            not bool(getattr(cam, "mouse_zoom", True))
            or not bool(getattr(cam, "mouse_pan", True))
        ):
            return True
        return False

    def _sync_view_actions(self) -> None:
        cw = getattr(self.controller, "control_widget", None)
        lw = getattr(self.controller, "legend_widget", None)

        self._set_action_checked_silent(
            self.view_actions.get("lock_camera"),
            self._is_camera_locked(),
        )
        for key, attr in (
            ("canvas_legend", "chk_canvas_legend"),
            ("scale_bar", "chk_show_scalebar"),
            ("scale_bar_label", "chk_show_scalebar_text"),
        ):
            chk = getattr(cw, attr, None) if cw is not None else None
            self._set_action_checked_silent(
                self.view_actions.get(key),
                bool(chk is not None and chk.isChecked()),
            )

        cur_pos = "bottom_left"
        combo_pos = getattr(cw, "combo_sb_pos", None) if cw is not None else None
        if combo_pos is not None:
            cur_pos = _normalize_sb_pos_key(
                combo_pos.currentData() or combo_pos.currentText()
            )
        for pos_key, act in self.scale_bar_pos_actions.items():
            self._set_action_checked_silent(act, pos_key == cur_pos)

        chk_outer = getattr(lw, "chk_outer_contour", None) if lw is not None else None
        self._set_action_checked_silent(
            self.view_actions.get("outer_contours"),
            bool(chk_outer is not None and chk_outer.isChecked()),
        )

        mask_mode = str(getattr(lw, "_mask_render_mode", "filled") or "filled").strip().lower()
        if mask_mode not in ("filled", "outline"):
            mask_mode = "filled"
        for mode_key, act in self.mask_display_actions.items():
            self._set_action_checked_silent(act, mode_key == mask_mode)

        is_fs = False
        if self.qt_window is not None and hasattr(self.qt_window, "isFullScreen"):
            try:
                is_fs = bool(self.qt_window.isFullScreen())
            except RuntimeError:
                is_fs = False
        self._set_action_checked_silent(self.view_actions.get("fullscreen"), is_fs)

    def _zoom_in(self) -> None:
        if self._is_camera_locked():
            return
        cam = getattr(self.viewer, "camera", None)
        if cam is not None and hasattr(cam, "zoom"):
            cam.zoom = float(cam.zoom) * 1.5

    def _zoom_out(self) -> None:
        if self._is_camera_locked():
            return
        cam = getattr(self.viewer, "camera", None)
        if cam is not None and hasattr(cam, "zoom"):
            cam.zoom = float(cam.zoom) / 1.5

    def _on_lock_camera_action_toggled(self, checked: bool) -> None:
        target = bool(checked)
        lw = getattr(self.controller, "legend_widget", None)
        chk = getattr(lw, "chk_lock_camera", None) if lw is not None else None
        if chk is None:
            cw = getattr(self.controller, "control_widget", None)
            chk = getattr(cw, "chk_lock_camera", None) if cw is not None else None
        if chk is not None and bool(chk.isChecked()) != target:
            chk.setChecked(target)
        cam = getattr(self.viewer, "camera", None)
        cam_locked = cam is not None and not bool(getattr(cam, "mouse_zoom", True))
        if cam_locked != target and hasattr(self.controller, "_toggle_view_lock"):
            self.controller._toggle_view_lock(target)
        self._sync_view_actions()

    def _set_control_checkbox(self, attr_name: str, checked: bool) -> None:
        cw = getattr(self.controller, "control_widget", None)
        chk = getattr(cw, attr_name, None) if cw is not None else None
        if chk is not None and bool(chk.isChecked()) != bool(checked):
            chk.setChecked(bool(checked))
        self._sync_view_actions()

    def _set_scale_bar_position(self, display_label: str) -> None:
        cw = getattr(self.controller, "control_widget", None)
        combo_pos = getattr(cw, "combo_sb_pos", None) if cw is not None else None
        if combo_pos is not None:
            combo_pos.setCurrentText(display_label)
        self._sync_view_actions()

    def _on_outer_contours_action_toggled(self, checked: bool) -> None:
        lw = getattr(self.controller, "legend_widget", None)
        if lw is not None:
            if hasattr(lw, "set_outer_contour_state"):
                color = str(getattr(lw, "_outer_contour_color", "#111111") or "#111111")
                spin_w = getattr(lw, "spin_outer_contour_width", None)
                width = int(spin_w.value()) if spin_w is not None else 1
                lw.set_outer_contour_state(bool(checked), color=color, width=width, emit=True)
            elif hasattr(lw, "chk_outer_contour"):
                lw.chk_outer_contour.setChecked(bool(checked))
        self._sync_view_actions()

    def _set_mask_display_mode(self, mode_key: str) -> None:
        lw = getattr(self.controller, "legend_widget", None)
        if lw is not None and hasattr(lw, "set_mask_render_mode"):
            lw.set_mask_render_mode(mode_key)
        self._sync_view_actions()

    def _clear_canvas(self) -> None:
        comp = getattr(self.controller, "comparison_widget", None)
        ms_svc = getattr(self.controller, "multi_sample_svc", None)
        cur_cc = getattr(ms_svc, "clear_canvas", None) if ms_svc is not None else None
        if (
            comp is not None
            and hasattr(comp, "clearCanvasTriggered")
            and cur_cc == self._initial_clear_canvas
        ):
            comp.clearCanvasTriggered.emit()
        elif callable(cur_cc):
            cur_cc()

    def _auto_detect_tissue_boundary(self) -> None:
        b_svc = getattr(self.controller, "boundary_svc", None)
        fn = getattr(b_svc, "auto_segment_boundary", None) if b_svc is not None else None
        if callable(fn):
            fn()

    def _save_tissue_boundary(self) -> None:
        b_svc = getattr(self.controller, "boundary_svc", None)
        fn = getattr(b_svc, "save_sample_boundaries", None) if b_svc is not None else None
        if callable(fn):
            fn()

    def _toggle_fullscreen_action(self) -> None:
        toggle_fn = getattr(self.window, "_toggle_fullscreen", None)
        if callable(toggle_fn):
            toggle_fn()
        elif self.qt_window is not None:
            try:
                if self.qt_window.isFullScreen():
                    self.qt_window.showNormal()
                else:
                    self.qt_window.showFullScreen()
            except RuntimeError:
                pass
        self._sync_view_actions()

    def _trigger_compute_disagreement(self) -> None:
        self._open_subpanel("Segmentation", "segmentation_panel", 2)
        fn = getattr(self.controller, "_compute_disagreement", None)
        if callable(fn):
            fn()

    def _trigger_extract_features(self) -> None:
        self._open_subpanel("Segmentation", "segmentation_panel", 3)
        fp = getattr(self.controller, "feature_panel", None)
        fn = getattr(fp, "_emit_extract_signal", None) if fp is not None else None
        if callable(fn):
            fn()

    def _trigger_batch_processing(self) -> None:
        b_svc = getattr(self.controller, "batch_svc", None)
        fn = getattr(b_svc, "run_batch_processing", None) if b_svc is not None else None
        if callable(fn):
            fn()

    def _ensure_dock(self, name: str) -> Optional[QDockWidget]:
        spec = next((item for item in IRIS_DOCK_SPECS if item[0] == name), None)
        if spec is None:
            return None
        _, area, widget_attrs = spec
        dock = _find_live_iris_dock(self.controller, name, widget_attrs)
        inner_widget = _resolve_controller_widget(self.controller, widget_attrs)
        if dock is None and inner_widget is not None:
            dock = self.window.add_dock_widget(inner_widget, name=name, area=area)
            inner_widget.show()
            if name == "Legend" and hasattr(self.controller, "_legend_dock_wrapper"):
                self.controller._legend_dock_wrapper = dock
        if dock is not None:
            _bind_non_destructive_close(dock)
            if isinstance(getattr(self.controller, "_iris_docks", None), dict):
                self.controller._iris_docks[name] = dock
            self._connect_dock_visibility(dock)
        return dock

    def _connect_dock_visibility(self, dock: QDockWidget) -> None:
        if getattr(dock, "_iris_vis_bound", False):
            return
        dock._iris_vis_bound = True  # type: ignore[attr-defined]
        dock.visibilityChanged.connect(lambda _vis: self._sync_panel_actions())

    def bind_all_docks(self) -> Dict[str, QDockWidget]:
        """Bind non-destructive ``destroyOnClose = dock.close`` across all 7 IRIS docks."""
        found: Dict[str, QDockWidget] = {}
        for name, _area, widget_attrs in IRIS_DOCK_SPECS:
            dock = _find_live_iris_dock(self.controller, name, widget_attrs)
            if dock is not None:
                _bind_non_destructive_close(dock)
                self._connect_dock_visibility(dock)
                found[name] = dock
        return found

    def _sync_panel_actions(self) -> None:
        for name, _area, widget_attrs in IRIS_DOCK_SPECS:
            act = self.panel_actions.get(name)
            if act is None:
                continue
            dock = _find_live_iris_dock(self.controller, name, widget_attrs)
            is_open = bool(dock is not None and not dock.isHidden())
            self._set_action_checked_silent(act, is_open)

    def _resolve_napari_dock(self, dock_attr: str) -> Optional[QDockWidget]:
        qt_viewer = getattr(self.window, "_qt_viewer", None)
        if qt_viewer is None:
            return None
        private_attr_map = {
            "dockLayerList": "_dockLayerList",
            "dockLayerControls": "_dockLayerControls",
            "dockConsole": "_dockConsole",
        }
        priv_name = private_attr_map.get(dock_attr, dock_attr)
        dock = getattr(qt_viewer, priv_name, None)
        if dock is None and dock_attr != "dockConsole":
            dock = getattr(qt_viewer, dock_attr, None)
        if isinstance(dock, QDockWidget):
            _bind_non_destructive_close(dock)
            if not getattr(dock, "_iris_vis_bound", False):
                dock._iris_vis_bound = True  # type: ignore[attr-defined]
                dock.visibilityChanged.connect(lambda _vis: self._sync_napari_dock_actions())
            return dock
        return None

    def _sync_napari_dock_actions(self) -> None:
        for attr, act in self.napari_dock_actions.items():
            dock = self._resolve_napari_dock(attr)
            is_open = bool(isinstance(dock, QDockWidget) and not dock.isHidden())
            self._set_action_checked_silent(act, is_open)

    def _on_panel_toggled(self, name: str, checked: bool) -> None:
        if checked:
            self._focus_dock(name)
        else:
            spec = next((item for item in IRIS_DOCK_SPECS if item[0] == name), None)
            if spec is not None:
                dock = _find_live_iris_dock(self.controller, name, spec[2])
                if dock is not None:
                    dock.close()
        self._sync_panel_actions()

    def _on_napari_dock_toggled(self, dock_attr: str, checked: bool) -> None:
        dock = self._resolve_napari_dock(dock_attr)
        if dock is not None:
            if checked:
                dock.setVisible(True)
                dock.show()
                dock.raise_()
            else:
                dock.close()
        self._sync_napari_dock_actions()

    def _focus_dock(self, name: str) -> Optional[QDockWidget]:
        dock = self._ensure_dock(name)
        if dock is not None:
            inner = dock.widget()
            if inner is not None:
                inner.show()
            dock.show()
            dock.raise_()
        self._sync_panel_actions()
        return dock

    def _open_subpanel(self, dock_name: str, panel_attr: str, idx: int) -> None:
        self._focus_dock(dock_name)
        panel = getattr(self.controller, panel_attr, None)
        if panel is not None and hasattr(panel, "_switch_sub_panel"):
            panel._switch_sub_panel(idx)

    def _resolve_target_panel(self, panel_attrs: Any) -> Any:
        if isinstance(panel_attrs, str):
            return getattr(self.controller, panel_attrs, None)
        if isinstance(panel_attrs, Iterable):
            for attr in panel_attrs:
                obj = getattr(self.controller, attr, None)
                if obj is not None:
                    return obj
        return None

    def _open_studio(
        self,
        dock_name: str,
        panel_attrs: Any,
        opener_chain: Sequence[str],
    ) -> Any:
        self._focus_dock(dock_name)
        target = self._resolve_target_panel(panel_attrs)
        for attr in opener_chain[:-1]:
            if target is None:
                return None
            target = getattr(target, attr, None)
        if target is None:
            return None
        fn = getattr(target, opener_chain[-1], None)
        if callable(fn):
            return fn()
        return None

    def _open_subpanel_and_studio(
        self,
        dock_name: str,
        panel_attr: str,
        idx: int,
        opener_chain: Sequence[str],
    ) -> Any:
        self._open_subpanel(dock_name, panel_attr, idx)
        return self._open_studio(dock_name, panel_attr, opener_chain)

    def show_all_iris_panels(self) -> Dict[str, QDockWidget]:
        """Recover and show all 7 IRIS docks."""
        docks: Dict[str, QDockWidget] = {}
        for name, _area, _attrs in IRIS_DOCK_SPECS:
            dock = self._ensure_dock(name)
            if dock is not None:
                inner = dock.widget()
                if inner is not None:
                    inner.show()
                dock.show()
                docks[name] = dock
        if "Legend" in docks:
            docks["Legend"].raise_()
        if "Control" in docks:
            docks["Control"].raise_()
        self._sync_panel_actions()
        return docks

    def restore_default_layout(self) -> Dict[str, QDockWidget]:
        """Recover any removed docks, hide raw Napari docks, and restore IRIS tabification."""
        left_area = getattr(Qt, "LeftDockWidgetArea", None) or Qt.DockWidgetArea.LeftDockWidgetArea
        right_area = getattr(Qt, "RightDockWidgetArea", None) or Qt.DockWidgetArea.RightDockWidgetArea
        horiz = getattr(Qt, "Horizontal", None) or Qt.Orientation.Horizontal

        docks: Dict[str, QDockWidget] = {}
        for name, area, _attrs in IRIS_DOCK_SPECS:
            dock = self._ensure_dock(name)
            if dock is None:
                continue
            _bind_non_destructive_close(dock)
            if dock.isFloating():
                dock.setFloating(False)
            qt_area = left_area if area == "left" else right_area
            self.qt_window.addDockWidget(qt_area, dock)
            inner = dock.widget()
            if inner is not None:
                inner.show()
            dock.show()
            docks[name] = dock

        self._apply_workspace_chrome_hygiene()
        self._hide_napari_inspector_docks()

        legend_dock = docks.get("Legend")
        if legend_dock is not None:
            try:
                legend_dock.setMinimumWidth(185)
                self.qt_window.resizeDocks([legend_dock], [260], horiz)
            except Exception:
                pass
            legend_dock.show()
            legend_dock.raise_()

        right_names = (
            "Control",
            "Canvas",
            "Segmentation",
            "Phenotyper",
            "Expression",
            "Analyzer",
        )
        right_docks = [docks[n] for n in right_names if n in docks]
        for prev_dock, next_dock in zip(right_docks, right_docks[1:]):
            self.qt_window.tabifyDockWidget(prev_dock, next_dock)
        if right_docks:
            right_docks[0].raise_()

        self._sync_panel_actions()
        self._sync_napari_dock_actions()
        return docks

    def reset_canvas_view(self) -> None:
        """Reset napari camera view to fit active canvas layers."""
        if hasattr(self.viewer, "reset_view"):
            self.viewer.reset_view()

    def _save_canvas_screenshot(self) -> Optional[Path]:
        selected_path, _ = QFileDialog.getSaveFileName(
            self.qt_window,
            "Save Canvas Screenshot",
            "iris_canvas.png",
            "PNG Image (*.png);;TIFF Image (*.tiff *.tif);;JPEG Image (*.jpg *.jpeg);;All Files (*)",
        )
        if not selected_path:
            return None
        out_path = Path(selected_path)
        if not out_path.suffix:
            out_path = out_path.with_suffix(".png")
        try:
            self.viewer.screenshot(path=str(out_path), canvas_only=True)
        except Exception as exc:
            log_warn("IRIS-Viewer", "MenuBar", f"Failed to save canvas screenshot: {exc}")
            QMessageBox.warning(
                self.qt_window,
                "Save Canvas Screenshot",
                f"Failed to save screenshot:\n{exc}",
            )
            return None
        return out_path

    def _quit_iris(self) -> None:
        closed_res: Any = True
        still_visible = False
        try:
            if hasattr(self.qt_window, "close"):
                try:
                    closed_res = self.qt_window.close(quit_app=True)
                except TypeError:
                    closed_res = self.qt_window.close()
            try:
                still_visible = bool(self.qt_window.isVisible())
            except RuntimeError:
                still_visible = False
        except RuntimeError:
            closed_res = True
            still_visible = False

        app = QApplication.instance()
        if app is not None and closed_res is not False and (
            closed_res is True or not still_visible
        ):
            app.quit()

    def _build_readonly_report_dialog(
        self,
        *,
        window_title: str,
        heading_text: str,
        editor_attr: str,
        status_attr: str,
    ) -> QDialog:
        dlg = QDialog(self.qt_window)
        dlg.setWindowTitle(window_title)
        dlg.setStyleSheet(DIALOG_DARK_THEME)
        dlg.resize(680, 500)

        layout = QVBoxLayout(dlg)
        layout.setContentsMargins(16, 16, 16, 14)
        layout.setSpacing(10)

        hdr = QLabel(heading_text, dlg)
        hdr.setStyleSheet(SECTION_TITLE_STYLE)
        layout.addWidget(hdr)

        editor = QPlainTextEdit(dlg)
        editor.setReadOnly(True)
        editor.setStyleSheet(
            f"background-color: {COLOR_WELL_BG}; color: {COLOR_TEXT_HEADER}; "
            f"border: 1px solid {COLOR_CARD_BORDER}; border-radius: 4px; "
            "font-family: monospace; font-size: 11px; padding: 8px;"
        )
        layout.addWidget(editor, 1)

        btn_row = QHBoxLayout()
        status_lbl = QLabel("", dlg)
        status_lbl.setStyleSheet(f"color: {COLOR_MUTED}; font-size: 11px;")
        btn_row.addWidget(status_lbl)
        btn_row.addStretch(1)

        btn_copy = QPushButton("Copy", dlg)
        btn_copy.setStyleSheet(BUTTON_SECONDARY)

        def _copy_report() -> None:
            cb = QApplication.clipboard()
            if cb is not None:
                cb.setText(editor.toPlainText())
                status_lbl.setText("Copied to clipboard.")

        btn_copy.clicked.connect(_copy_report)
        btn_row.addWidget(btn_copy)

        btn_close = QPushButton("Close", dlg)
        btn_close.setStyleSheet(BUTTON_PRIMARY)
        btn_close.clicked.connect(dlg.close)
        btn_row.addWidget(btn_close)
        layout.addLayout(btn_row)

        setattr(dlg, editor_attr, editor)
        setattr(dlg, status_attr, status_lbl)
        return dlg

    def show_about_dialog(self) -> QDialog:
        """Display the dark-themed About IRIS dialog."""
        if self.about_dialog is None:
            dlg = QDialog(self.qt_window)
            dlg.setWindowTitle("About IRIS")
            dlg.setStyleSheet(DIALOG_DARK_THEME)
            dlg.setMinimumWidth(420)

            layout = QVBoxLayout(dlg)
            layout.setContentsMargins(20, 20, 20, 16)
            layout.setSpacing(12)

            header = QHBoxLayout()
            header.setSpacing(14)

            icon_lbl = QLabel(dlg)
            try:
                pix = build_iris_qicon(96).pixmap(72, 72)
                icon_lbl.setPixmap(pix)
            except Exception:
                pass
            header.addWidget(icon_lbl)

            text_col = QVBoxLayout()
            text_col.setSpacing(4)
            title_lbl = QLabel(f"IRIS {__version__}", dlg)
            title_lbl.setStyleSheet(SECTION_TITLE_STYLE)
            text_col.addWidget(title_lbl)

            sub_lbl = QLabel(
                "Interactive Research viewer for Integrated Spatial-omics",
                dlg,
            )
            sub_lbl.setWordWrap(True)
            sub_lbl.setStyleSheet(f"color: {COLOR_TEXT_HEADER}; font-size: 12px;")
            text_col.addWidget(sub_lbl)

            meta_lbl = QLabel("EnfieldLab | MIT License | Napari Desktop Viewer", dlg)
            meta_lbl.setStyleSheet(f"color: {COLOR_MUTED}; font-size: 11px;")
            text_col.addWidget(meta_lbl)
            header.addLayout(text_col, 1)
            layout.addLayout(header)

            btn_row = QHBoxLayout()
            btn_row.addStretch(1)
            btn_ok = QPushButton("Close", dlg)
            btn_ok.setStyleSheet(BUTTON_PRIMARY)
            btn_ok.clicked.connect(dlg.close)
            btn_row.addWidget(btn_ok)
            layout.addLayout(btn_row)

            self.about_dialog = dlg

        self.about_dialog.show()
        self.about_dialog.raise_()
        self.about_dialog.activateWindow()
        return self.about_dialog

    def show_diagnostics_dialog(self) -> QDialog:
        """Display read-only System & Runtime Diagnostics with clipboard copy."""
        from iris_viewer.main import collect_runtime_info

        info = collect_runtime_info()
        report_text = format_runtime_diagnostics_text(info)

        if self.diagnostics_dialog is None:
            self.diagnostics_dialog = self._build_readonly_report_dialog(
                window_title="IRIS System & Runtime Diagnostics",
                heading_text="System & Runtime Diagnostics",
                editor_attr="_diag_editor",
                status_attr="_diag_status",
            )

        self.diagnostics_dialog._diag_editor.setPlainText(report_text)  # type: ignore[attr-defined]
        self.diagnostics_dialog._diag_status.setText("")  # type: ignore[attr-defined]
        self.diagnostics_dialog.show()
        self.diagnostics_dialog.raise_()
        self.diagnostics_dialog.activateWindow()
        return self.diagnostics_dialog

    def show_ground_truth_verification_dialog(self) -> QDialog:
        """Run analytical ground-truth verification phantoms and display the 50-check report."""
        from iris_common.synthetic_phantoms import verify_all_synthetic_ground_truth

        report = verify_all_synthetic_ground_truth()
        report_text = format_ground_truth_verification_text(report)

        if self.ground_truth_dialog is None:
            self.ground_truth_dialog = self._build_readonly_report_dialog(
                window_title="IRIS Analytical Ground-Truth Verification",
                heading_text="Analytical Ground-Truth Verification",
                editor_attr="_gt_editor",
                status_attr="_gt_status",
            )

        self.ground_truth_dialog._gt_editor.setPlainText(report_text)  # type: ignore[attr-defined]
        self.ground_truth_dialog._gt_status.setText("")  # type: ignore[attr-defined]
        self.ground_truth_dialog._gt_report = report  # type: ignore[attr-defined]
        self.ground_truth_dialog.show()
        self.ground_truth_dialog.raise_()
        self.ground_truth_dialog.activateWindow()
        return self.ground_truth_dialog

    def install_shortcut_interactive(self) -> Optional[Dict[str, Any]]:
        """Install native desktop/app shortcut via ``shortcut_installer`` and report result."""
        from iris_viewer.shortcut_installer import install_desktop_shortcut

        try:
            result = install_desktop_shortcut(desktop=True)
        except Exception as exc:
            QMessageBox.warning(
                self.qt_window,
                "IRIS Shortcut Installation Failed",
                f"Could not install IRIS shortcut:\n{exc}",
            )
            return None

        lines = [f"Installed IRIS launcher ({result.get('platform')}):"]
        if result.get("app_bundle"):
            lines.append(f"App Bundle: {result['app_bundle']}")
        if result.get("start_menu_shortcut"):
            lines.append(f"Start Menu: {result['start_menu_shortcut']}")
        if result.get("desktop_shortcut"):
            lines.append(f"Desktop Shortcut: {result['desktop_shortcut']}")
        QMessageBox.information(
            self.qt_window,
            "IRIS Shortcut Installed",
            "\n".join(lines),
        )
        return result


def install_iris_menubar_and_docks(controller: Any) -> IrisMenuBar:
    """Idempotently install the pure-Qt IRIS menu bar and non-destructive dock hooks."""
    existing = getattr(controller, "_iris_menubar", None) or getattr(
        controller, "iris_menubar", None
    )
    qt_win = getattr(getattr(getattr(controller, "viewer", None), "window", None), "_qt_window", None)
    if isinstance(existing, IrisMenuBar) and existing.qt_window is qt_win:
        controller._iris_menubar = existing
        controller.iris_menubar = existing
        if qt_win is not None and qt_win.windowIcon().isNull():
            existing._apply_window_icon()
        existing.bind_all_docks()
        existing._hide_napari_default_menus()
        existing._apply_workspace_chrome_hygiene()
        existing._unbind_destructive_napari_shortcuts()
        existing._sync_view_actions()
        existing._sync_panel_actions()
        existing._sync_napari_dock_actions()
        return existing

    menubar = IrisMenuBar(controller)
    controller._iris_menubar = menubar
    controller.iris_menubar = menubar
    if qt_win is not None:
        qt_win._iris_menubar = menubar
    return menubar
