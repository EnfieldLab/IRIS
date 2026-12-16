"""IRIS shared dark Qt themes, color tokens, and Matplotlib publication presets.

- ``SHARED_DARK_THEME`` / ``DIALOG_DARK_THEME``: unified Control-geometry dark QSS palettes
- ``PUBLICATION_RC_PRESETS``: Matplotlib rcParams presets for dark and white journal themes
- ``configure_independent_window`` / ``configure_tab_widget`` / ``create_section_card``: Qt window and card helpers
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple

if TYPE_CHECKING:
    DataComboBox: Any

_DARK_THEME_BODY = """
    QWidget {
        color: #E0E0E0;
        font-size: 12px;
    }
    QDialog {
        background-color: #1f232b;
        color: #E0E0E0;
        font-size: 12px;
    }
    QGroupBox {
        background-color: #232832;
        border: 1px solid #3c4352;
        border-radius: 8px;
        margin-top: 2px;
        padding: 6px;
        color: #E0E0E0;
    }
    QGroupBox::title {
        subcontrol-origin: margin;
        subcontrol-position: top left;
        background-color: #232832;
        color: #F0F2F5;
        font-size: 12px;
        font-weight: bold;
        padding: 0px 6px;
        left: 10px;
    }
    QLabel {
        color: #E0E0E0;
        font-size: 12px;
        background-color: transparent;
    }
    QStackedWidget {
        background-color: transparent;
    }
    QPushButton {
        background-color: #3A6A9A;
        color: white;
        font-weight: bold;
        border-radius: 4px;
        padding: 5px 10px;
        border: none;
        font-size: 12px;
    }
    QPushButton:hover {
        background-color: #4A7FBA;
    }
    QPushButton:disabled {
        background-color: #2A3A4A;
        color: #777777;
    }
    QPushButton:pressed {
        background-color: #2A5A7A;
    }
    QComboBox {
        background-color: #2A2E39;
        color: #F0F2F5;
        border: 1px solid #4B5364;
        border-radius: 4px;
        padding: 3px 6px;
        min-height: 22px;
        font-size: 12px;
    }
    QComboBox::drop-down {
        border: none;
    }
    QComboBox QAbstractItemView {
        background-color: #161b22;
        color: #e6edf3;
        border: 1px solid #4B5364;
        selection-background-color: #1f6feb;
        selection-color: #ffffff;
        outline: 0;
    }
    QComboBox QAbstractItemView::item {
        background-color: #161b22;
        color: #e6edf3;
        padding: 4px 8px;
    }
    QComboBox QAbstractItemView::item:hover,
    QComboBox QAbstractItemView::item:selected {
        background-color: #1f6feb;
        color: #ffffff;
    }
    QSpinBox, QDoubleSpinBox {
        background-color: #2A2E39;
        color: #F0F2F5;
        border: 1px solid #4B5364;
        border-radius: 4px;
        min-height: 22px;
        padding: 1px 4px;
        font-size: 12px;
    }
    QLineEdit {
        background-color: #2A2E39;
        color: #F0F2F5;
        border: 1px solid #4B5364;
        border-radius: 4px;
        padding: 3px 6px;
        min-height: 22px;
        font-size: 12px;
    }
    QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus {
        border: 1px solid #4B82B5;
    }
    QCheckBox {
        color: #E0E0E0;
        font-size: 12px;
        spacing: 5px;
        background-color: transparent;
    }
    QCheckBox::indicator {
        width: 14px;
        height: 14px;
        border-radius: 3px;
    }
    QCheckBox::indicator:unchecked {
        border: 1px solid #4B5364;
        background-color: #2A2E39;
    }
    QCheckBox::indicator:checked {
        border: 1px solid #3A6A9A;
        background-color: #3A6A9A;
    }
    QSlider::groove:horizontal {
        border: 1px solid #3c4352;
        height: 6px;
        background: #2A2E39;
        border-radius: 3px;
    }
    QSlider::handle:horizontal {
        background: #3A6A9A;
        border: 1px solid #4B82B5;
        width: 14px;
        margin: -4px 0;
        border-radius: 7px;
    }
    QSlider::handle:horizontal:hover {
        background: #4A7FBA;
    }
    QProgressBar {
        border: 1px solid #4B5364;
        border-radius: 4px;
        text-align: center;
        background-color: #14161d;
        color: #F0F2F5;
        height: 18px;
    }
    QProgressBar::chunk {
        background-color: #3A6A9A;
        border-radius: 3px;
    }
    QScrollArea {
        border: none;
        background-color: transparent;
    }
    QScrollArea > QWidget,
    QScrollArea > QWidget > QWidget {
        background-color: transparent;
    }
    QTabWidget::pane {
        border: 1px solid #3c4352;
        border-radius: 4px;
        background-color: #14161d;
    }
    QTabBar::tab {
        background-color: #2A2E39;
        color: #C8D0DC;
        padding: 6px 14px;
        border: 1px solid #3c4352;
        border-bottom: none;
        border-top-left-radius: 4px;
        border-top-right-radius: 4px;
        font-weight: bold;
    }
    QTabBar::tab:hover {
        background-color: #343A48;
        color: #F0F2F5;
    }
    QTabBar::tab:selected {
        background-color: #14161d;
        color: #FFFFFF;
        border-top: 2px solid #3A6A9A;
    }
    QTabBar::scroller {
        width: 24px;
    }
    QTableWidget, QTreeWidget {
        background-color: #1b1f27;
        alternate-background-color: #222732;
        color: #E0E0E0;
        gridline-color: #333842;
        border: 1px solid #3c4352;
        border-radius: 6px;
    }
    QTableWidget::item {
        color: #E0E0E0;
        background-color: #1b1f27;
        padding: 4px;
    }
    QTableWidget::item:alternate {
        background-color: #222732;
        color: #E0E0E0;
    }
    QTableWidget::item:selected, QTreeWidget::item:selected {
        background-color: #3A6A9A;
        color: #FFFFFF;
    }
    QHeaderView::section {
        background-color: #2A2E39;
        color: #F0F2F5;
        padding: 4px 6px;
        border: 1px solid #3c4352;
        font-weight: bold;
    }
    QListWidget {
        background-color: #1b1f27;
        color: #E0E0E0;
        border: 1px solid #3c4352;
        border-radius: 6px;
        font-size: 12px;
    }
    QListWidget::item {
        padding: 4px;
        border-bottom: 1px solid #2A2E39;
    }
    QListWidget::item:hover {
        background-color: #2A2E39;
    }
    QListWidget::item:selected {
        background-color: #3A6A9A;
        color: #FFFFFF;
    }
    QMenu {
        background-color: #161b22;
        color: #e6edf3;
        border: 1px solid #4B5364;
        border-radius: 4px;
        padding: 4px;
    }
    QMenu::item {
        background-color: transparent;
        color: #e6edf3;
        padding: 5px 18px 5px 8px;
        border-radius: 3px;
    }
    QMenu::item:selected {
        background-color: #1f6feb;
        color: #ffffff;
    }
    QMenu::separator {
        height: 1px;
        background-color: #3c4352;
        margin: 4px 6px;
    }
    QToolTip {
        background-color: #161b22;
        color: #e6edf3;
        border: 1px solid #4B5364;
        border-radius: 4px;
        padding: 4px 6px;
        font-size: 12px;
    }
    QFrame[frameShape="4"] {
        color: #3c4352;
        background-color: #3c4352;
        max-height: 1px;
    }
    QSplitter::handle {
        background-color: #2A2E39;
    }
"""

SHARED_DARK_THEME = _DARK_THEME_BODY

DIALOG_DARK_THEME = (
    "\n    /* IRIS unified dialog palette (canonicalized from legacy #1a1d24 to #1f232b) */"
    + _DARK_THEME_BODY
)

POPOUT_BUTTON_STYLE = """
    QPushButton {
        background-color: #2D5F8B;
        color: white;
        font-weight: bold;
        border: 1px solid #4B82B5;
        border-radius: 4px;
        padding: 3px 8px;
        font-size: 11px;
    }
    QPushButton:hover {
        background-color: #3D75A8;
    }
    QPushButton:disabled {
        background-color: #2A3A4A;
        color: #777777;
        border-color: #3c4352;
    }
"""

COLOR_PRIMARY = "#3A6A9A"
COLOR_PRIMARY_HOVER = "#4A7FBA"
COLOR_STUDIO = "#2D5F8B"
COLOR_STUDIO_BORDER = "#4B82B5"
COLOR_STUDIO_HOVER = "#3D75A8"
COLOR_CTA = "#2D6A4F"
COLOR_CTA_BORDER = "#40916C"
COLOR_CTA_HOVER = "#40916C"
COLOR_DANGER = "#CC4444"
COLOR_DANGER_BASE = "#8B3A3A"
COLOR_SUCCESS = "#2D6A4F"
COLOR_INFO = "#44AAFF"
COLOR_WARNING = "#CCAA44"
COLOR_MUTED = "#9AA4B2"
COLOR_CARD_BG = "#232832"
COLOR_CARD_BORDER = "#3c4352"
COLOR_WELL_BG = "#14161d"
COLOR_INPUT_BG = "#2A2E39"
COLOR_INPUT_BORDER = "#4B5364"
COLOR_TEXT_HEADER = "#E0E0E0"

CONFIDENCE_HIGH_COLOR = "#44AA66"
CONFIDENCE_MEDIUM_COLOR = "#CCAA44"
CONFIDENCE_LOW_COLOR = "#CC4444"

STATUS_STYLES: Dict[str, str] = {
    "Idle": "color: #9AA4B2; font-style: italic;",
    "Queued": "color: #CCAA44; font-weight: bold;",
    "Running": "color: #44AAFF; font-weight: bold;",
    "Done": "color: #44AA66; font-weight: bold;",
    "Failed": "color: #CC4444; font-weight: bold;",
}

SECTION_TITLE_STYLE = (
    "color: #E0E0E0; font-size: 14px; font-weight: bold; "
    "margin: 0px; padding: 0px; background-color: transparent;"
)

SECTION_SUBTITLE_STYLE = (
    "color: #9AA4B2; font-size: 11px; font-style: italic; "
    "margin: 0px; padding: 0px; background-color: transparent;"
)

BUTTON_PRIMARY = """
    QPushButton {
        background-color: #3A6A9A;
        color: white;
        font-weight: bold;
        border-radius: 4px;
        padding: 5px 10px;
        border: none;
    }
    QPushButton:hover { background-color: #4A7FBA; }
    QPushButton:disabled { background-color: #2A3A4A; color: #777777; }
"""

BUTTON_STUDIO = """
    QPushButton {
        background-color: #2D5F8B;
        color: white;
        font-weight: bold;
        border: 1px solid #4B82B5;
        border-radius: 4px;
        padding: 5px 12px;
    }
    QPushButton:hover { background-color: #3D75A8; }
    QPushButton:disabled { background-color: #2A3A4A; color: #777777; border-color: #3c4352; }
"""

BUTTON_CTA = """
    QPushButton {
        background-color: #2D6A4F;
        color: white;
        font-weight: bold;
        border: 1px solid #40916C;
        border-radius: 4px;
        padding: 5px 12px;
    }
    QPushButton:hover { background-color: #40916C; }
    QPushButton:disabled { background-color: #2A3A4A; color: #777777; border-color: #3c4352; }
"""

BUTTON_SECONDARY = """
    QPushButton {
        background-color: #2D333F;
        color: #E0E0E0;
        font-weight: bold;
        border-radius: 4px;
        padding: 5px 10px;
        border: 1px solid #444C5C;
    }
    QPushButton:hover { background-color: #3D4454; }
    QPushButton:disabled { background-color: #2A3A4A; color: #777777; border-color: #3c4352; }
"""

BUTTON_DANGER = """
    QPushButton {
        background-color: #8B3A3A;
        color: white;
        font-weight: bold;
        border: 1px solid #CC4444;
        border-radius: 4px;
        padding: 5px 10px;
    }
    QPushButton:hover { background-color: #CC4444; }
    QPushButton:disabled { background-color: #2A3A4A; color: #777777; border-color: #3c4352; }
"""

BUTTON_SUCCESS = """
    QPushButton {
        background-color: #2D6A4F;
        color: white;
        font-weight: bold;
        border-radius: 4px;
        padding: 5px 10px;
        border: none;
    }
    QPushButton:hover { background-color: #40916C; }
    QPushButton:disabled { background-color: #2A3A4A; color: #777777; }
"""

DEFAULT_MARKER_COLORS: Dict[str, str] = {
    "DAPI": "blue",
    "HOECHST": "blue",
    "ASMA": "green",
    "SMA": "green",
    "ACTA2": "green",
    "CD45": "purple",
    "PTPRC": "purple",
    "CK": "red",
    "PANCK": "red",
    "KRT": "red",
    "CD3": "cyan",
    "CD4": "magenta",
    "CD8": "yellow",
    "CD20": "orange",
    "CD68": "bop orange",
    "CD163": "bop purple",
    "PDL1": "bop blue",
    "KI67": "gray",
    "MKI67": "gray",
}

DEFAULT_CELLTYPE_PALETTE: list[str] = [
    "#4477EE",
    "#44AA44",
    "#EE4444",
    "#FFAA22",
    "#AA44EE",
    "#22AACC",
    "#FF6688",
    "#88CC44",
    "#AA8822",
    "#44CCAA",
    "#CC4488",
    "#6688FF",
    "#FFCC44",
    "#44DDFF",
    "#FF8844",
]

PUBLICATION_RC_PRESETS: Dict[str, Dict[str, Any]] = {
    "IRIS Dark": {
        "figure.facecolor": "#1f232b",
        "axes.facecolor": "#1a1d24",
        "axes.edgecolor": "#777777",
        "axes.labelcolor": "#E0E0E0",
        "axes.titlecolor": "#FFFFFF",
        "xtick.color": "#CCCCCC",
        "ytick.color": "#CCCCCC",
        "text.color": "#E0E0E0",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.dpi": 300,
    },
    "Classic White": {
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "axes.edgecolor": "#000000",
        "axes.linewidth": 0.8,
        "axes.labelcolor": "#000000",
        "axes.titlecolor": "#000000",
        "xtick.color": "#000000",
        "ytick.color": "#000000",
        "text.color": "#000000",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 9,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.dpi": 600,
    },
    "Boxed White": {
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "axes.edgecolor": "#111111",
        "axes.linewidth": 0.9,
        "axes.labelcolor": "#111111",
        "axes.titlecolor": "#111111",
        "xtick.color": "#111111",
        "ytick.color": "#111111",
        "text.color": "#111111",
        "axes.spines.top": True,
        "axes.spines.right": True,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 9,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.dpi": 600,
    },
    "Minimal Grid": {
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.75,
        "axes.grid": True,
        "grid.color": "#E0E0E0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.dpi": 300,
    },
}


def segmented_nav_button_style(active: bool) -> str:
    """Return canonical 28px-height segmented sub-tab button QSS for *active* state."""
    if active:
        return (
            "QPushButton { "
            f"background-color: {COLOR_PRIMARY}; color: #FFFFFF; font-weight: bold; "
            f"border: 1px solid {COLOR_STUDIO_BORDER}; border-radius: 4px; "
            "padding: 4px 6px; min-height: 18px; font-size: 11px; "
            "}"
        )
    return (
        "QPushButton { "
        f"background-color: {COLOR_INPUT_BG}; color: {COLOR_MUTED}; font-weight: bold; "
        f"border: 1px solid {COLOR_CARD_BORDER}; border-radius: 4px; "
        "padding: 4px 6px; min-height: 18px; font-size: 11px; "
        "} "
        "QPushButton:hover { background-color: #343A48; color: #F0F2F5; }"
    )


_DARK_TOOLTIP_QSS = (
    "QToolTip {"
    " background-color: #161b22;"
    " color: #e6edf3;"
    " border: 1px solid #4B5364;"
    " border-radius: 4px;"
    " padding: 4px 6px;"
    " font-size: 12px;"
    "}"
)


def apply_dark_tooltip_theme(app: Any = None) -> None:
    """Configure global dark QPalette and idempotent app QSS for QToolTip popups."""
    try:
        from qtpy.QtGui import QColor, QPalette
        from qtpy.QtWidgets import QApplication, QToolTip
    except Exception:
        return

    if app is None:
        app = QApplication.instance()

    bg = QColor("#161b22")
    fg = QColor("#e6edf3")
    pal = QToolTip.palette()
    for grp_name in ("Active", "Inactive", "Disabled"):
        grp = getattr(QPalette, grp_name, None)
        if grp is None and hasattr(QPalette, "ColorGroup"):
            grp = getattr(QPalette.ColorGroup, grp_name, None)
        for role_name, col in (
            ("ToolTipBase", bg),
            ("ToolTipText", fg),
            ("Window", bg),
            ("WindowText", fg),
            ("Base", bg),
            ("Text", fg),
        ):
            role = getattr(QPalette, role_name, None)
            if role is None and hasattr(QPalette, "ColorRole"):
                role = getattr(QPalette.ColorRole, role_name, None)
            if role is not None:
                if grp is not None:
                    pal.setColor(grp, role, col)
                else:
                    pal.setColor(role, col)
    try:
        QToolTip.setPalette(pal)
    except Exception:
        pass

    if app is not None and hasattr(app, "styleSheet") and hasattr(app, "setStyleSheet"):
        cur_qss = str(app.styleSheet() or "")
        if "QToolTip" not in cur_qss:
            sep = "\n" if cur_qss and not cur_qss.endswith("\n") else ""
            app.setStyleSheet(f"{cur_qss}{sep}{_DARK_TOOLTIP_QSS}")


def _clamp_window_to_available_screen(dialog: Any) -> None:
    """Clamp *dialog* geometry to 92% of the target QScreen availableGeometry and center it."""
    try:
        from qtpy.QtWidgets import QApplication
    except Exception:
        return

    screen = None
    screen_fn = getattr(dialog, "screen", None)
    if callable(screen_fn):
        try:
            screen = screen_fn()
        except Exception:
            screen = None
    if screen is None:
        app = QApplication.instance()
        if app is not None and hasattr(app, "primaryScreen"):
            screen = app.primaryScreen()
    if screen is None or not hasattr(screen, "availableGeometry"):
        return

    avail = screen.availableGeometry()
    if not avail.isValid() or avail.width() <= 0 or avail.height() <= 0:
        return

    max_w = max(320, int(avail.width() * 0.92))
    max_h = max(240, int(avail.height() * 0.92))

    if hasattr(dialog, "minimumWidth") and int(dialog.minimumWidth()) > max_w:
        dialog.setMinimumWidth(max_w)
    if hasattr(dialog, "minimumHeight") and int(dialog.minimumHeight()) > max_h:
        dialog.setMinimumHeight(max_h)

    cur_w = int(dialog.width()) if hasattr(dialog, "width") else 0
    cur_h = int(dialog.height()) if hasattr(dialog, "height") else 0
    new_w = min(cur_w, max_w) if cur_w > 0 else max_w
    new_h = min(cur_h, max_h) if cur_h > 0 else max_h
    if (new_w != cur_w or new_h != cur_h) and hasattr(dialog, "resize"):
        dialog.resize(new_w, new_h)

    if hasattr(dialog, "move"):
        w_eff = int(dialog.width()) if hasattr(dialog, "width") else new_w
        h_eff = int(dialog.height()) if hasattr(dialog, "height") else new_h
        cx = int(avail.x()) + max(0, (int(avail.width()) - w_eff) // 2)
        cy = int(avail.y()) + max(0, (int(avail.height()) - h_eff) // 2)
        dialog.move(cx, cy)


def configure_independent_window(dialog: Any) -> Any:
    """Apply ``Qt.Window`` flag, dark tooltips, and laptop-safe screen geometry clamping."""
    from qtpy.QtCore import QEvent, QObject, Qt

    apply_dark_tooltip_theme()
    dialog.setWindowFlags(dialog.windowFlags() | Qt.Window)
    _clamp_window_to_available_screen(dialog)

    if not getattr(dialog, "_iris_screen_clamp_installed", False) and hasattr(
        dialog, "installEventFilter"
    ):
        class _FirstShowClampFilter(QObject):
            def __init__(self, parent_dlg: Any) -> None:
                super().__init__(parent_dlg)
                self._clamped_on_show = False

            def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802
                if (
                    obj is dialog
                    and not self._clamped_on_show
                    and event.type() == QEvent.Show
                ):
                    self._clamped_on_show = True
                    _clamp_window_to_available_screen(dialog)
                return super().eventFilter(obj, event)

        filt = _FirstShowClampFilter(dialog)
        dialog._iris_screen_clamp_filter = filt
        dialog._iris_screen_clamp_installed = True
        dialog.installEventFilter(filt)

    return dialog


def configure_tab_widget(tab_widget: Any) -> Any:
    """Prevent QTabBar word truncation/elision and sync bold font metrics."""
    from qtpy.QtCore import Qt

    bar = tab_widget.tabBar()
    if bar is not None:
        bar.setElideMode(Qt.ElideNone)
        bar.setExpanding(False)
        bar.setUsesScrollButtons(True)
        font = bar.font()
        font.setBold(True)
        bar.setFont(font)
    return tab_widget


def style_section_header(label: Any, *, subtitle: bool = False) -> Any:
    """Apply canonical IRIS section-card header or muted subtitle styling to a QLabel."""
    label.setStyleSheet(SECTION_SUBTITLE_STYLE if subtitle else SECTION_TITLE_STYLE)
    return label


def configure_dark_combobox(combo: Any) -> Any:
    """Apply dark palette and styled item delegate to a QComboBox popup view (macOS-safe)."""
    if combo is None:
        return combo
    try:
        from qtpy.QtGui import QColor, QPalette
        from qtpy.QtWidgets import QStyledItemDelegate
    except Exception:
        return combo

    bg = QColor("#161b22")
    sel_bg = QColor("#1f6feb")
    fg = QColor("#e6edf3")
    sel_fg = QColor("#ffffff")
    border_col = QColor("#4B5364")

    try:
        delegate = QStyledItemDelegate(combo)
        combo.setItemDelegate(delegate)
    except Exception:
        pass

    pal = QPalette()
    for grp_name in ("Active", "Inactive", "Disabled"):
        grp = getattr(QPalette, grp_name, None)
        if grp is None and hasattr(QPalette, "ColorGroup"):
            grp = getattr(QPalette.ColorGroup, grp_name, None)
        args_bg = (grp, QPalette.Base, bg) if grp is not None else (QPalette.Base, bg)
        pal.setColor(*args_bg)
        for role_name, col in (
            ("Window", bg),
            ("AlternateBase", bg),
            ("Button", bg),
            ("Text", fg),
            ("WindowText", fg),
            ("ButtonText", fg),
            ("Highlight", sel_bg),
            ("HighlightedText", sel_fg),
            ("Mid", border_col),
        ):
            role = getattr(QPalette, role_name, None)
            if role is not None:
                if grp is not None:
                    pal.setColor(grp, role, col)
                else:
                    pal.setColor(role, col)

    try:
        combo.setPalette(pal)
    except Exception:
        pass

    view = combo.view() if hasattr(combo, "view") and callable(combo.view) else None
    if view is not None:
        try:
            view.setPalette(pal)
            view.setAutoFillBackground(True)
            view.setStyleSheet(
                "QAbstractItemView {"
                " background-color: #161b22;"
                " color: #e6edf3;"
                " border: 1px solid #4B5364;"
                " selection-background-color: #1f6feb;"
                " selection-color: #ffffff;"
                " outline: 0;"
                "}"
            )
            parent_win = view.parentWidget()
            if parent_win is not None:
                parent_win.setPalette(pal)
                parent_win.setAutoFillBackground(True)
        except Exception:
            pass
    return combo


def configure_dark_comboboxes(root: Any) -> None:
    """Apply dark popup styling to every ``QComboBox`` descendant of *root*."""
    if root is None:
        return
    try:
        from qtpy.QtWidgets import QComboBox
    except Exception:
        return
    if isinstance(root, QComboBox):
        configure_dark_combobox(root)
    find_fn = getattr(root, "findChildren", None)
    if callable(find_fn):
        for combo in find_fn(QComboBox):
            configure_dark_combobox(combo)


def create_section_card(
    title: str = "",
    subtitle: str = "",
    parent: Optional[Any] = None,
    *,
    margins: Tuple[int, int, int, int] = (10, 6, 10, 10),
    spacing: int = 8,
) -> Tuple[Any, Any]:
    """Create an untitled ``QGroupBox`` card with Control-reference spacing and headers."""
    from qtpy.QtWidgets import QGroupBox, QLabel, QVBoxLayout

    card = QGroupBox(parent)
    layout = QVBoxLayout(card)
    layout.setContentsMargins(*margins)
    layout.setSpacing(spacing)

    if title:
        lbl_title = QLabel(title, card)
        style_section_header(lbl_title, subtitle=False)
        layout.addWidget(lbl_title)
    if subtitle:
        lbl_sub = QLabel(subtitle, card)
        style_section_header(lbl_sub, subtitle=True)
        lbl_sub.setWordWrap(True)
        layout.addWidget(lbl_sub)

    return card, layout


_DATA_COMBO_CLS: Optional[Any] = None


def __getattr__(name: str) -> Any:
    global _DATA_COMBO_CLS
    if name == "DataComboBox":
        if _DATA_COMBO_CLS is None:
            from qtpy.QtWidgets import QComboBox

            class DataComboBox(QComboBox):
                """QComboBox displaying human-readable labels backed by raw key ``userData``."""

                def setCurrentText(self, text: str) -> None:
                    raw = str(text or "").strip()
                    idx = self.findText(raw)
                    if idx < 0:
                        idx = self.findData(raw)
                    if idx < 0:
                        low = raw.lower()
                        for i in range(self.count()):
                            if (
                                self.itemText(i).strip().lower() == low
                                or str(self.itemData(i) or "").strip().lower() == low
                            ):
                                idx = i
                                break
                    if idx >= 0:
                        self.setCurrentIndex(idx)
                    else:
                        super().setCurrentText(text)

            DataComboBox.__module__ = __name__
            _DATA_COMBO_CLS = DataComboBox
        return _DATA_COMBO_CLS
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "SHARED_DARK_THEME",
    "DIALOG_DARK_THEME",
    "POPOUT_BUTTON_STYLE",
    "PUBLICATION_RC_PRESETS",
    "SECTION_TITLE_STYLE",
    "SECTION_SUBTITLE_STYLE",
    "COLOR_PRIMARY",
    "COLOR_PRIMARY_HOVER",
    "COLOR_STUDIO",
    "COLOR_STUDIO_BORDER",
    "COLOR_STUDIO_HOVER",
    "COLOR_CTA",
    "COLOR_CTA_BORDER",
    "COLOR_CTA_HOVER",
    "COLOR_DANGER",
    "COLOR_DANGER_BASE",
    "COLOR_SUCCESS",
    "COLOR_INFO",
    "COLOR_WARNING",
    "COLOR_MUTED",
    "COLOR_CARD_BG",
    "COLOR_CARD_BORDER",
    "COLOR_WELL_BG",
    "COLOR_INPUT_BG",
    "COLOR_INPUT_BORDER",
    "COLOR_TEXT_HEADER",
    "CONFIDENCE_HIGH_COLOR",
    "CONFIDENCE_MEDIUM_COLOR",
    "CONFIDENCE_LOW_COLOR",
    "STATUS_STYLES",
    "BUTTON_PRIMARY",
    "BUTTON_STUDIO",
    "BUTTON_CTA",
    "BUTTON_SECONDARY",
    "BUTTON_DANGER",
    "BUTTON_SUCCESS",
    "DEFAULT_MARKER_COLORS",
    "DEFAULT_CELLTYPE_PALETTE",
    "segmented_nav_button_style",
    "apply_dark_tooltip_theme",
    "configure_independent_window",
    "configure_tab_widget",
    "configure_dark_combobox",
    "configure_dark_comboboxes",
    "style_section_header",
    "create_section_card",
    "DataComboBox",
]
