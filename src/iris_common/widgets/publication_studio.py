"""IRIS Figure Studio styling, export, and Source Data Excel utilities.

- ``PlotStyleConfig`` & ``THEME_PRESETS``: theme, font fallback, palette, tick rotation, and physical sizing
- ``apply_plot_style`` & ``draw_significance_brackets``: axes styling, heatmap/scatter colormaps, and stacked significance brackets
- ``export_publication_figure`` & ``export_source_data_excel``: TrueType PDF/SVG/EPS/TIFF/PNG and formatted ``.xlsx`` export
- ``PublicationStyleSidebar``, ``PublicationPlotStudioDialog``, & ``TabbedPublicationStudioDialog``: interactive Qt Figure Studios
"""
from __future__ import annotations

import copy
import io
import json
import logging
import re
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Literal, Optional, Sequence, Tuple, Union

import matplotlib
import matplotlib.axes
import matplotlib.category as mcategory
import matplotlib.colors as mcolors
import matplotlib.font_manager as mfont_manager
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import openpyxl
import pandas as pd
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from qtpy.QtCore import Qt, QTimer, Signal
from qtpy.QtGui import QColor, QImage
from qtpy.QtWidgets import (
    QApplication,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

try:
    from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
except ImportError:
    try:
        from matplotlib.backends.backend_qt5agg import (
            NavigationToolbar2QT as NavigationToolbar,
        )
    except ImportError:
        NavigationToolbar = None

from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from iris_common.logging import iris_log
from iris_common.plotting import (
    DEFAULT_DPI_OPTIONS,
    DEFAULT_FONT_FAMILIES,
    FIGURE_SIZE_PRESETS,
    LEGACY_PRESET_ALIASES,
    PUBLICATION_PRESETS,
)
from iris_common.widgets.theme import (
    BUTTON_CTA,
    BUTTON_STUDIO,
    COLOR_MUTED,
    DIALOG_DARK_THEME,
    configure_dark_combobox,
    configure_independent_window,
    configure_tab_widget,
    create_section_card,
    style_section_header,
)

logger = logging.getLogger(__name__)

ThemeType = Literal[
    "IRIS Dark",
    "Classic White",
    "Boxed White",
    "Minimal Grid",
]
GridModeType = Literal["None", "Y-Axis", "X-Axis", "Both"]
PDisplayModeType = Literal["stars", "stars_p", "p_value", "q_value"]

_LEGACY_THEME_ALIASES: Dict[str, str] = {
    "Publication White (Nature)": LEGACY_PRESET_ALIASES.get(
        "Publication White (Nature)", "Classic White"
    ),
    "Cell Press Boxed": LEGACY_PRESET_ALIASES.get("Cell Press Boxed", "Boxed White"),
}

_LEGACY_PALETTE_ALIASES: Dict[str, str] = {
    "Nature NPG": "Vibrant",
    "Lancet": "Clinical Blue",
    "JCO": "Clinical Blue",
    "Viridis": "viridis",
}

FONT_FAMILIES: Tuple[str, ...] = DEFAULT_FONT_FAMILIES
DPI_OPTIONS: Tuple[int, ...] = DEFAULT_DPI_OPTIONS
GRID_MODES: Tuple[GridModeType, ...] = ("None", "Y-Axis", "X-Axis", "Both")
GRID_LINESTYLES: Tuple[str, ...] = ("--", "-", ":", "-.")
P_DISPLAY_MODES: Tuple[PDisplayModeType, ...] = ("stars", "stars_p", "p_value", "q_value")

SIZE_PRESETS: Dict[str, Optional[Tuple[float, float]]] = FIGURE_SIZE_PRESETS


def _sample_cmap_hex(cmap_name: str, n: int = 8) -> List[str]:
    """Sample *n* evenly spaced hex colors from a Matplotlib colormap."""
    cmap = plt.colormaps.get_cmap(cmap_name)
    low, high = (0.08, 0.92) if cmap_name == "viridis" else (0.05, 0.95)
    return [mcolors.to_hex(cmap(pos)) for pos in np.linspace(low, high, n)]


def _discrete_cmap_hex(cmap_name: str) -> List[str]:
    """Extract discrete hex colors from a Matplotlib qualitative colormap."""
    cmap = plt.colormaps.get_cmap(cmap_name)
    colors = getattr(cmap, "colors", None)
    if colors is not None:
        return [mcolors.to_hex(c) for c in colors]
    return _sample_cmap_hex(cmap_name, 8)


SCIENTIFIC_PALETTES: Dict[str, List[str]] = {
    "Okabe-Ito": [
        "#E69F00",
        "#56B4E9",
        "#009E73",
        "#F0E442",
        "#0072B2",
        "#D55E00",
        "#CC79A7",
        "#000000",
    ],
    "Vibrant": [
        "#E64B35",
        "#4DBBD5",
        "#00A087",
        "#3C5488",
        "#F39B7F",
        "#8491B4",
        "#91D1C2",
        "#DC0000",
        "#7E6148",
        "#B09C85",
    ],
    "Clinical Blue": [
        "#00468B",
        "#ED0000",
        "#42B540",
        "#0099B4",
        "#925E9F",
        "#FDAF91",
        "#AD002A",
        "#ADB6B6",
        "#1B1919",
    ],
    "Set2": _discrete_cmap_hex("Set2"),
    "Paired": _discrete_cmap_hex("Paired"),
    "viridis": _sample_cmap_hex("viridis", 8),
    "tab10": _discrete_cmap_hex("tab10"),
}

HEATMAP_COLORMAPS: Tuple[str, ...] = (
    "Auto",
    "viridis",
    "magma",
    "inferno",
    "plasma",
    "cividis",
    "YlGnBu",
    "YlOrRd",
    "Blues",
    "Greens",
    "Reds",
    "PuBuGn",
    "RdBu_r",
    "coolwarm",
    "bwr",
    "Spectral_r",
)

THEME_PRESETS: Dict[str, Dict[str, Any]] = PUBLICATION_PRESETS

STUDIO_DARK_STYLESHEET = DIALOG_DARK_THEME


@dataclass
class PlotStyleConfig:
    """Configuration controlling typography, palette, axes, dimensions, and export."""

    theme: ThemeType = "IRIS Dark"
    font_family: str = "Arial"
    title_size: float = 12.0
    label_size: float = 11.0
    tick_size: float = 10.0
    legend_size: float = 9.0
    stat_size: float = 9.0
    bold_title: bool = True
    bold_labels: bool = False
    tick_rotation: Optional[int] = None
    title: str = ""
    xlabel: str = ""
    ylabel: str = ""
    legend_title: str = ""
    custom_labels: Dict[str, str] = field(default_factory=dict)
    custom_colors: Dict[str, str] = field(default_factory=dict)
    panel_labels: Dict[str, Dict[str, str]] = field(default_factory=dict)
    palette_name: str = "Okabe-Ito"
    cmap_name: str = "Auto"
    despine_top: bool = True
    despine_right: bool = True
    spine_linewidth: float = 1.0
    grid_mode: GridModeType = "None"
    grid_linestyle: str = "--"
    grid_alpha: float = 0.35
    width_mm: float = 183.0
    height_mm: float = 120.0
    size_preset: str = "Double Column (183 mm)"
    dpi: int = 300
    transparent: bool = False
    show_stats_brackets: bool = True
    hide_ns: bool = True
    p_display_mode: PDisplayModeType = "stars"

    def __post_init__(self) -> None:
        if self.theme in _LEGACY_THEME_ALIASES:
            self.theme = _LEGACY_THEME_ALIASES[self.theme]  # type: ignore[assignment]
        if self.palette_name in _LEGACY_PALETTE_ALIASES:
            self.palette_name = _LEGACY_PALETTE_ALIASES[self.palette_name]
        if not self.cmap_name:
            self.cmap_name = "Auto"
        if self.tick_rotation is not None:
            rot = int(self.tick_rotation)
            self.tick_rotation = None if rot < 0 else rot

    @property
    def size_inches(self) -> Tuple[float, float]:
        """Return target physical figure size in inches."""
        return (float(self.width_mm) / 25.4, float(self.height_mm) / 25.4)

    def copy(self) -> PlotStyleConfig:
        """Return an independent deep copy of this configuration."""
        return copy.deepcopy(self)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize configuration fields into a plain dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> PlotStyleConfig:
        """Reconstruct a ``PlotStyleConfig`` from a serialized dictionary."""
        valid_fields = {f.name for f in fields(cls)}
        kwargs: Dict[str, Any] = {}
        for k, v in (data or {}).items():
            if k not in valid_fields:
                continue
            if k == "tick_rotation":
                if v is None or (isinstance(v, str) and v.strip().lower() in ("", "auto", "none")):
                    kwargs[k] = None
                else:
                    rot = int(v)
                    kwargs[k] = None if rot < 0 else rot
            elif k in ("custom_labels", "custom_colors"):
                kwargs[k] = dict(v) if isinstance(v, dict) else {}
            elif k == "panel_labels":
                if isinstance(v, dict):
                    kwargs[k] = {
                        str(pk): {str(lk): str(lv) for lk, lv in pv.items()}
                        for pk, pv in v.items()
                        if isinstance(pv, dict)
                    }
                else:
                    kwargs[k] = {}
            else:
                kwargs[k] = v
        return cls(**kwargs)

    @classmethod
    def from_theme(cls, theme: str, **overrides: Any) -> PlotStyleConfig:
        """Construct a configuration initialized with defaults from *theme*."""
        canonical_theme = _LEGACY_THEME_ALIASES.get(theme, theme)
        preset = THEME_PRESETS.get(canonical_theme, THEME_PRESETS["IRIS Dark"])
        kwargs: Dict[str, Any] = {
            "theme": canonical_theme,
            "font_family": preset["font_family"],
            "despine_top": preset["despine_top"],
            "despine_right": preset["despine_right"],
            "spine_linewidth": preset["spine_linewidth"],
            "grid_mode": preset["grid_mode"],
            "grid_linestyle": preset["grid_linestyle"],
            "grid_alpha": preset["grid_alpha"],
        }
        kwargs.update(overrides)
        return cls(**kwargs)


def get_palette_colors(palette_name: str, n: Optional[int] = None) -> List[str]:
    """Return hex colors for *palette_name*, cycling or sampling to length *n*."""
    canonical = _LEGACY_PALETTE_ALIASES.get(palette_name, palette_name)
    cmap_map = {"viridis": "viridis", "RdBu_r": "RdBu_r", "coolwarm": "coolwarm"}
    if n is not None and n > 0 and canonical in cmap_map:
        return _sample_cmap_hex(cmap_map[canonical], n)

    base = SCIENTIFIC_PALETTES.get(canonical)
    if base is None:
        if canonical in plt.colormaps:
            return _sample_cmap_hex(canonical, n or 8)
        base = SCIENTIFIC_PALETTES["Okabe-Ito"]

    if n is None:
        return list(base)
    if n <= 0:
        return []
    return [base[i % len(base)] for i in range(n)]


def resolve_category_colors(
    categories: Sequence[str],
    config: PlotStyleConfig,
) -> Dict[str, str]:
    """Map each category name to its custom override color or palette color."""
    palette = get_palette_colors(config.palette_name, len(categories))
    resolved: Dict[str, str] = {}
    for idx, cat in enumerate(categories):
        resolved[cat] = config.custom_colors.get(cat, palette[idx])
    return resolved


def _is_font_available(family: str) -> bool:
    """Return True if *family* resolves in Matplotlib without default fallback."""
    try:
        mfont_manager.findfont(
            mfont_manager.FontProperties(family=family),
            fallback_to_default=False,
        )
        return True
    except Exception:
        return False


def _resolve_font_chain(requested: str) -> Tuple[str, List[str]]:
    """Resolve *requested* font family to an installed font and fallback chain."""
    req = str(requested or "Arial").strip() or "Arial"
    if req == "Times New Roman":
        candidates = ["Times New Roman", "Liberation Serif", "DejaVu Serif"]
        default_fallback = "DejaVu Serif"
    elif req == "Helvetica":
        candidates = ["Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"]
        default_fallback = "DejaVu Sans"
    elif req == "Arial":
        candidates = ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"]
        default_fallback = "DejaVu Sans"
    else:
        candidates = [req, "Arial", "Liberation Sans", "DejaVu Sans"]
        default_fallback = "DejaVu Sans"

    available = [c for c in dict.fromkeys(candidates) if _is_font_available(c)]
    if not available:
        available = [default_fallback]
    elif default_fallback not in available:
        available.append(default_fallback)
    return available[0], available


def _build_rc_params(config: PlotStyleConfig) -> Dict[str, Any]:
    """Build Matplotlib rcParams context dictionary for Illustrator-safe export."""
    effective_font, fallback_chain = _resolve_font_chain(config.font_family)
    rc_params: Dict[str, Any] = {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }
    if config.font_family == "Times New Roman" or effective_font.endswith("Serif"):
        rc_params["font.family"] = "serif"
        rc_params["font.serif"] = fallback_chain
    else:
        rc_params["font.family"] = "sans-serif"
        rc_params["font.sans-serif"] = fallback_chain
    return rc_params


def _normalize_axes(
    fig: Figure,
    ax: Union[matplotlib.axes.Axes, Iterable[matplotlib.axes.Axes], None],
) -> List[matplotlib.axes.Axes]:
    """Normalize an Axes object, iterable of Axes, or None to a flat list."""
    if ax is None:
        return list(fig.axes)
    if isinstance(ax, matplotlib.axes.Axes):
        return [ax]
    if isinstance(ax, np.ndarray):
        return [a for a in ax.ravel() if isinstance(a, matplotlib.axes.Axes)]
    return [a for a in ax if isinstance(a, matplotlib.axes.Axes)]


def _is_colorbar_axis(axis: Any) -> bool:
    """Return True if *axis* is a Matplotlib colorbar axis rather than a plot panel."""
    if axis is None:
        return False
    if getattr(axis, "_colorbar", None) is not None:
        return True
    if getattr(axis, "_colorbar_info", None) is not None:
        return True
    get_lbl = getattr(axis, "get_label", None)
    if callable(get_lbl) and str(get_lbl() or "") == "<colorbar>":
        return True
    return False


def _extract_figure_panel_defaults(
    figure: Figure,
    axes: Optional[Sequence[Any]] = None,
) -> List[Dict[str, str]]:
    """Capture default title, axis labels, and legend title for each non-colorbar plot axis."""
    target_axes = _normalize_axes(figure, axes)
    defaults: List[Dict[str, str]] = []
    for axis in target_axes:
        if _is_colorbar_axis(axis):
            continue
        title_txt = (
            getattr(axis, "_iris_orig_title", "")
            if getattr(axis, "_iris_studio_overrode_title", False)
            else (axis.get_title() or axis.get_title(loc="left") or axis.get_title(loc="right"))
        )
        xlabel_txt = (
            getattr(axis, "_iris_orig_xlabel", "")
            if getattr(axis, "_iris_studio_overrode_xlabel", False)
            else axis.get_xlabel()
        )
        ylabel_txt = (
            getattr(axis, "_iris_orig_ylabel", "")
            if getattr(axis, "_iris_studio_overrode_ylabel", False)
            else axis.get_ylabel()
        )
        leg = axis.get_legend()
        if getattr(axis, "_iris_studio_overrode_legend_title", False):
            leg_title_txt = getattr(axis, "_iris_orig_legend_title", "")
        elif leg is not None and leg.get_title() is not None:
            leg_title_txt = leg.get_title().get_text()
        else:
            leg_title_txt = ""
        defaults.append(
            {
                "title": str(title_txt or "").strip(),
                "xlabel": str(xlabel_txt or "").strip(),
                "ylabel": str(ylabel_txt or "").strip(),
                "legend_title": str(leg_title_txt or "").strip(),
            }
        )
    return defaults


def _wrap_safe_cursor_data(artist: Any) -> None:
    """Wrap artist.format_cursor_data once to guard against singular norm OverflowError."""
    if artist is None or getattr(artist, "_iris_safe_cursor_wrapped", False):
        return
    orig_fn = getattr(artist, "format_cursor_data", None)
    if not callable(orig_fn):
        return

    def _safe_format_cursor_data(data: Any) -> str:
        try:
            return str(orig_fn(data))
        except (OverflowError, ValueError, ZeroDivisionError, FloatingPointError, TypeError):
            try:
                if np.ma.getmask(data):
                    return "[]"
            except Exception:
                pass
            try:
                arr = np.asarray(data)
                if arr.ndim == 0 or arr.size == 1:
                    val = float(arr.item())
                    if np.isfinite(val):
                        return f"[{val:.3g}]"
            except Exception:
                pass
            return "[]"

    artist.format_cursor_data = _safe_format_cursor_data
    setattr(artist, "_iris_safe_cursor_wrapped", True)


def _apply_safe_tight_layout(figure: Figure) -> None:
    """Run tight_layout reserving top space if a figure super-title is active."""
    if not figure.axes or figure.get_constrained_layout():
        return
    try:
        has_suptitle = bool(str(figure.get_suptitle() or "").strip())
        if has_suptitle:
            figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
        else:
            figure.tight_layout()
    except Exception:
        pass


class _CustomLabelFormatter(mticker.Formatter):
    """Wrap an existing Matplotlib formatter to apply reversible custom label overrides."""

    def __init__(self, base_formatter: mticker.Formatter, label_map: Dict[str, str]) -> None:
        self.base_formatter = base_formatter
        self.label_map = dict(label_map)

    def set_axis(self, axis: Any) -> None:
        super().set_axis(axis)
        self.base_formatter.set_axis(axis)

    def set_locs(self, locs: Sequence[float]) -> None:
        super().set_locs(locs)
        self.base_formatter.set_locs(locs)

    def get_offset(self) -> str:
        return self.base_formatter.get_offset()

    def __call__(self, x: float, pos: Optional[int] = None) -> str:
        raw = self.base_formatter(x, pos)
        return self.label_map.get(raw, raw)

    def format_ticks(self, values: Sequence[float]) -> List[str]:
        raw_list = self.base_formatter.format_ticks(values)
        return [self.label_map.get(raw, raw) for raw in raw_list]


def _sync_axis_formatter_labels(
    axis_obj: Any,
    custom_labels: Dict[str, str],
) -> List[str]:
    """Apply or revert *custom_labels* via axis formatter and return original tick strings."""
    cur_fmt = axis_obj.get_major_formatter()
    if isinstance(cur_fmt, _CustomLabelFormatter):
        base_fmt = cur_fmt.base_formatter
    else:
        base_fmt = cur_fmt

    locs = axis_obj.get_majorticklocs()
    orig_labels = list(base_fmt.format_ticks(locs)) if len(locs) else []

    if custom_labels:
        if isinstance(cur_fmt, _CustomLabelFormatter):
            cur_fmt.label_map = dict(custom_labels)
        else:
            axis_obj.set_major_formatter(_CustomLabelFormatter(base_fmt, custom_labels))
    elif isinstance(cur_fmt, _CustomLabelFormatter):
        axis_obj.set_major_formatter(base_fmt)

    return orig_labels


def _apply_custom_label_text(
    text_obj: matplotlib.text.Text,
    custom_labels: Dict[str, str],
) -> str:
    """Apply *custom_labels* to a Matplotlib Text artist, tracking original text."""
    if not hasattr(text_obj, "_iris_orig_text"):
        setattr(text_obj, "_iris_orig_text", text_obj.get_text())
    orig_text = str(getattr(text_obj, "_iris_orig_text"))
    new_text = custom_labels.get(orig_text, orig_text)
    if text_obj.get_text() != new_text:
        text_obj.set_text(new_text)
    return orig_text


def _apply_custom_colors_to_axis(
    axis: matplotlib.axes.Axes,
    custom_colors: Dict[str, str],
    orig_xtick_labels: List[str],
) -> None:
    """Update artist colors matching category names in *custom_colors*."""
    if not custom_colors:
        return

    for container in axis.containers:
        label = getattr(container, "_iris_orig_label", None)
        if label is None:
            label = container.get_label()
            setattr(container, "_iris_orig_label", label)
        if label in custom_colors:
            color = custom_colors[label]
            for patch in container:
                if hasattr(patch, "set_facecolor"):
                    patch.set_facecolor(color)
        elif len(container) == len(orig_xtick_labels) and orig_xtick_labels:
            for idx, patch in enumerate(container):
                cat = orig_xtick_labels[idx]
                if cat in custom_colors and hasattr(patch, "set_facecolor"):
                    patch.set_facecolor(custom_colors[cat])

    for line in axis.lines:
        if getattr(line, "_iris_bracket_line", False):
            continue
        label = getattr(line, "_iris_orig_label", line.get_label())
        setattr(line, "_iris_orig_label", label)
        if label in custom_colors:
            line.set_color(custom_colors[label])

    for coll in axis.collections:
        label = getattr(coll, "_iris_orig_label", coll.get_label())
        setattr(coll, "_iris_orig_label", label)
        if label in custom_colors and hasattr(coll, "set_facecolor"):
            coll.set_facecolor(custom_colors[label])


def _update_heatmap_text_contrast(
    txt: matplotlib.text.Text,
    value: float,
    cmap: Any,
    norm: Any,
) -> None:
    """Set annotation text color to dark or light for readable contrast against cell fill."""
    if cmap is None or norm is None:
        return
    if not hasattr(txt, "_iris_orig_heatmap_color"):
        setattr(txt, "_iris_orig_heatmap_color", txt.get_color())
    r, g, b, _ = cmap(norm(value))
    lum = 0.2126 * float(r) + 0.7152 * float(g) + 0.0722 * float(b)
    txt.set_color("#111111" if lum > 0.55 else "#FFFFFF")


def _restore_original_heatmap_artist(axis: matplotlib.axes.Axes, artist: Any) -> None:
    """Restore pre-override colormap and cell text colors when returning to Auto."""
    if hasattr(artist, "_iris_orig_cmap"):
        artist.set_cmap(getattr(artist, "_iris_orig_cmap"))
        artist.changed()
        cbar = getattr(artist, "colorbar", None)
        if cbar is not None:
            cbar.update_normal(artist)
    for txt in getattr(axis, "texts", []):
        if hasattr(txt, "_iris_orig_heatmap_color"):
            txt.set_color(getattr(txt, "_iris_orig_heatmap_color"))


def _apply_axes_image_cmap(
    axis: matplotlib.axes.Axes,
    im: Any,
    cmap_obj: Any,
) -> None:
    """Apply *cmap_obj* to a 2D scalar AxesImage and refresh colorbar and cell contrast."""
    raw_arr = im.get_array()
    if raw_arr is None:
        return
    arr = np.asarray(raw_arr)
    if arr.ndim == 3 and arr.shape[-1] in (3, 4):
        return
    if arr.ndim != 2:
        return

    if not hasattr(im, "_iris_orig_cmap"):
        setattr(im, "_iris_orig_cmap", im.get_cmap())
    im.set_cmap(cmap_obj)
    im.changed()
    cbar = getattr(im, "colorbar", None)
    if cbar is not None:
        cbar.update_normal(im)

    n_rows, n_cols = arr.shape
    if n_rows <= 0 or n_cols <= 0:
        return
    mask_arr = np.ma.getmaskarray(raw_arr) if np.ma.isMaskedArray(raw_arr) else None

    if im.norm is not None and (im.norm.vmin is None or im.norm.vmax is None):
        im.norm.autoscale_None(raw_arr)

    extent = im.get_extent()
    x0, x1, y0, y1 = (float(v) for v in extent)
    dx = (x1 - x0) / float(n_cols)
    y_start, y_end = (y1, y0) if getattr(im, "origin", "upper") == "upper" else (y0, y1)
    dy = (y_end - y_start) / float(n_rows)
    use_extent = abs(dx) > 1e-12 and abs(dy) > 1e-12

    for txt in getattr(axis, "texts", []):
        if getattr(txt, "_iris_bracket_text", False):
            continue
        if txt.get_transform() != axis.transData:
            continue
        tx, ty = txt.get_position()
        tx_f, ty_f = float(tx), float(ty)
        c_coord = (tx_f - x0) / dx - 0.5 if use_extent else tx_f
        r_coord = (ty_f - y_start) / dy - 0.5 if use_extent else ty_f
        col_idx = int(round(c_coord))
        row_idx = int(round(r_coord))
        if (
            abs(c_coord - col_idx) > 0.6
            or abs(r_coord - row_idx) > 0.6
            or not (0 <= row_idx < n_rows and 0 <= col_idx < n_cols)
        ):
            continue
        if mask_arr is not None and bool(mask_arr[row_idx, col_idx]):
            continue
        try:
            val = float(arr[row_idx, col_idx])
        except (TypeError, ValueError):
            continue
        if np.isfinite(val):
            _update_heatmap_text_contrast(txt, val, im.cmap, im.norm)


def _apply_quadmesh_cmap(
    axis: matplotlib.axes.Axes,
    coll: Any,
    cmap_obj: Any,
) -> None:
    """Apply *cmap_obj* to a scalar QuadMesh and refresh colorbar and cell contrast."""
    raw_arr = coll.get_array()
    if raw_arr is None:
        return
    arr = np.asarray(raw_arr)
    if arr.ndim == 3 and arr.shape[-1] in (3, 4):
        return

    if not hasattr(coll, "_iris_orig_cmap"):
        setattr(coll, "_iris_orig_cmap", coll.get_cmap())
    coll.set_cmap(cmap_obj)
    coll.changed()
    cbar = getattr(coll, "colorbar", None)
    if cbar is not None:
        cbar.update_normal(coll)

    coords = getattr(coll, "_coordinates", None)
    if (
        coords is not None
        and getattr(coords, "ndim", 0) >= 2
        and coords.shape[0] >= 2
        and coords.shape[1] >= 2
    ):
        n_rows = int(coords.shape[0]) - 1
        n_cols = int(coords.shape[1]) - 1
    elif arr.ndim == 2:
        n_rows, n_cols = int(arr.shape[0]), int(arr.shape[1])
    else:
        return
    if n_rows <= 0 or n_cols <= 0:
        return

    try:
        if np.ma.isMaskedArray(raw_arr):
            flat = np.ma.filled(np.ma.asarray(raw_arr, dtype=float), np.nan).ravel()
        else:
            flat = np.asarray(raw_arr, dtype=float).ravel()
    except (TypeError, ValueError):
        return
    if flat.size < n_rows * n_cols:
        return

    if coll.norm is not None and (coll.norm.vmin is None or coll.norm.vmax is None):
        finite_vals = flat[np.isfinite(flat)]
        if finite_vals.size > 0:
            coll.norm.autoscale_None(finite_vals)

    for txt in getattr(axis, "texts", []):
        if getattr(txt, "_iris_bracket_text", False):
            continue
        if txt.get_transform() != axis.transData:
            continue
        tx, ty = txt.get_position()
        col_idx = int(np.floor(float(tx)))
        row_idx = int(np.floor(float(ty)))
        if not (0 <= row_idx < n_rows and 0 <= col_idx < n_cols):
            continue
        val = float(flat[row_idx * n_cols + col_idx])
        if np.isfinite(val):
            _update_heatmap_text_contrast(txt, val, coll.cmap, coll.norm)


def _apply_pathcollection_cmap(
    coll: Any,
    cmap_obj: Any,
) -> None:
    """Apply *cmap_obj* to a scalar-mapped PathCollection (bubble/dot scatter) and refresh colorbar."""
    raw_arr = coll.get_array()
    if raw_arr is None:
        return
    arr = np.asarray(raw_arr)
    if arr.size == 0 or (arr.ndim >= 2 and arr.shape[-1] in (3, 4)):
        return
    if arr.dtype.kind not in ("f", "i", "u"):
        return

    if not hasattr(coll, "_iris_orig_cmap"):
        setattr(coll, "_iris_orig_cmap", coll.get_cmap())
    coll.set_cmap(cmap_obj)
    if coll.norm is not None and (coll.norm.vmin is None or coll.norm.vmax is None):
        if np.ma.isMaskedArray(raw_arr):
            flat = np.ma.filled(np.ma.asarray(raw_arr, dtype=float), np.nan).ravel()
        else:
            flat = np.asarray(raw_arr, dtype=float).ravel()
        finite_vals = flat[np.isfinite(flat)]
        if finite_vals.size > 0:
            coll.norm.autoscale_None(finite_vals)
    coll.changed()
    cbar = getattr(coll, "colorbar", None)
    if cbar is not None:
        cbar.update_normal(coll)


def _apply_heatmap_colormap(axis: matplotlib.axes.Axes, config: PlotStyleConfig) -> None:
    """Apply configured heatmap colormap (or restore original on Auto) for *axis*."""
    cmap_name = str(getattr(config, "cmap_name", "Auto") or "Auto")
    if cmap_name == "Auto":
        for im in getattr(axis, "images", []):
            _restore_original_heatmap_artist(axis, im)
        for coll in getattr(axis, "collections", []):
            if coll.__class__.__name__ in ("QuadMesh", "PathCollection"):
                _restore_original_heatmap_artist(axis, coll)
        return

    if cmap_name not in plt.colormaps():
        return

    cmap_obj = plt.get_cmap(cmap_name)
    for im in getattr(axis, "images", []):
        _apply_axes_image_cmap(axis, im, cmap_obj)
    for coll in getattr(axis, "collections", []):
        cls_name = coll.__class__.__name__
        if cls_name == "QuadMesh" and coll.get_array() is not None:
            _apply_quadmesh_cmap(axis, coll, cmap_obj)
        elif cls_name == "PathCollection" and coll.get_array() is not None:
            _apply_pathcollection_cmap(coll, cmap_obj)


def _apply_text_override(
    axis: matplotlib.axes.Axes,
    current_text: str,
    override_text: str,
    orig_attr: str,
    flag_attr: str,
    setter: Callable[[str], Any],
) -> None:
    """Apply a reversible text override onto a Matplotlib axis text slot."""
    clean_override = str(override_text or "").strip()
    if clean_override:
        if not getattr(axis, flag_attr, False):
            setattr(axis, orig_attr, str(current_text or ""))
            setattr(axis, flag_attr, True)
        setter(clean_override)
    elif getattr(axis, flag_attr, False):
        setter(str(getattr(axis, orig_attr, "") or ""))
        setattr(axis, flag_attr, False)


def _apply_colorbar_axis_style(
    axis: matplotlib.axes.Axes,
    config: PlotStyleConfig,
    preset: Dict[str, Any],
) -> None:
    """Style colorbar ticks, label, and spines cleanly without touching plot labels or grids."""
    effective_font, _ = _resolve_font_chain(config.font_family)
    axis.tick_params(
        colors=preset["tick_color"],
        labelsize=float(config.tick_size),
    )
    for lbl in axis.get_xticklabels() + axis.get_yticklabels():
        lbl.set_fontfamily(effective_font)
        lbl.set_fontsize(float(config.tick_size))
        lbl.set_color(preset["tick_color"])
    for text_artist in (axis.xaxis.label, axis.yaxis.label):
        text_artist.set_fontfamily(effective_font)
        text_artist.set_fontsize(float(config.label_size))
        text_artist.set_color(preset["text_color"])
    for spine in axis.spines.values():
        spine.set_color(preset["spine_color"])


def _apply_axis_style(
    axis: matplotlib.axes.Axes,
    config: PlotStyleConfig,
    preset: Dict[str, Any],
    label_overrides: Optional[Dict[str, str]] = None,
) -> None:
    """Apply theme, typography, spines, grid, labels, and legend to one Axes."""
    effective_font, _ = _resolve_font_chain(config.font_family)
    axis.set_facecolor(preset["axes_facecolor"])
    axis.patch.set_alpha(0.0 if config.transparent else 1.0)

    spine_lw = max(0.2, float(config.spine_linewidth))
    spine_visibility = {
        "top": not config.despine_top,
        "right": not config.despine_right,
        "bottom": True,
        "left": True,
    }
    for name, visible in spine_visibility.items():
        if name in axis.spines:
            spine = axis.spines[name]
            spine.set_visible(visible)
            spine.set_color(preset["spine_color"])
            spine.set_linewidth(spine_lw)

    axis.tick_params(
        axis="both",
        which="both",
        colors=preset["tick_color"],
        labelsize=float(config.tick_size),
        width=max(0.5, spine_lw),
    )
    if config.tick_rotation is not None:
        axis.tick_params(axis="x", labelrotation=int(config.tick_rotation))

    orig_xtick_labels = _sync_axis_formatter_labels(axis.xaxis, config.custom_labels)
    _sync_axis_formatter_labels(axis.yaxis, config.custom_labels)

    for lbl in axis.get_xticklabels():
        lbl.set_fontfamily(effective_font)
        lbl.set_fontsize(float(config.tick_size))
        lbl.set_color(preset["tick_color"])
        if config.tick_rotation is not None:
            rot = int(config.tick_rotation)
            lbl.set_rotation(rot)
            if 0 < rot < 90:
                lbl.set_horizontalalignment("right")
                lbl.set_rotation_mode("anchor")
            else:
                lbl.set_horizontalalignment("center")

    for lbl in axis.get_yticklabels():
        lbl.set_fontfamily(effective_font)
        lbl.set_fontsize(float(config.tick_size))
        lbl.set_color(preset["tick_color"])

    title_weight = "bold" if config.bold_title else "normal"
    label_weight = "bold" if config.bold_labels else "normal"

    if label_overrides is None:
        title_ovr = config.title
        xlabel_ovr = config.xlabel
        ylabel_ovr = config.ylabel
        legend_title_ovr = config.legend_title
    else:
        title_ovr = str(label_overrides.get("title", "") or "")
        xlabel_ovr = str(label_overrides.get("xlabel", "") or "")
        ylabel_ovr = str(label_overrides.get("ylabel", "") or "")
        legend_title_ovr = str(label_overrides.get("legend_title", "") or "")

    _apply_text_override(
        axis,
        axis.get_title(),
        title_ovr,
        "_iris_orig_title",
        "_iris_studio_overrode_title",
        axis.set_title,
    )
    axis.title.set_fontsize(float(config.title_size))
    axis.title.set_fontweight(title_weight)
    axis.title.set_fontfamily(effective_font)
    axis.title.set_color(preset["text_color"])

    _apply_text_override(
        axis,
        axis.get_xlabel(),
        xlabel_ovr,
        "_iris_orig_xlabel",
        "_iris_studio_overrode_xlabel",
        axis.set_xlabel,
    )
    axis.xaxis.label.set_fontsize(float(config.label_size))
    axis.xaxis.label.set_fontweight(label_weight)
    axis.xaxis.label.set_fontfamily(effective_font)
    axis.xaxis.label.set_color(preset["text_color"])

    _apply_text_override(
        axis,
        axis.get_ylabel(),
        ylabel_ovr,
        "_iris_orig_ylabel",
        "_iris_studio_overrode_ylabel",
        axis.set_ylabel,
    )
    axis.yaxis.label.set_fontsize(float(config.label_size))
    axis.yaxis.label.set_fontweight(label_weight)
    axis.yaxis.label.set_fontfamily(effective_font)
    axis.yaxis.label.set_color(preset["text_color"])

    axis.set_axisbelow(True)
    axis.grid(False)
    grid_axis_map = {"Y-Axis": "y", "X-Axis": "x", "Both": "both"}
    if config.grid_mode in grid_axis_map:
        axis.grid(
            True,
            axis=grid_axis_map[config.grid_mode],
            color=preset["grid_color"],
            linestyle=config.grid_linestyle,
            alpha=float(config.grid_alpha),
            linewidth=0.6,
        )

    for line in axis.lines:
        if getattr(line, "_iris_bracket_line", False):
            line.set_color(preset["bracket_color"])
            line.set_linewidth(max(0.8, spine_lw))

    for txt in axis.texts:
        txt.set_fontfamily(effective_font)
        if getattr(txt, "_iris_bracket_text", False):
            txt.set_color(preset["bracket_color"])
            txt.set_fontsize(float(config.stat_size))

    _apply_heatmap_colormap(axis, config)
    _apply_custom_colors_to_axis(axis, config.custom_colors, orig_xtick_labels)

    leg = axis.get_legend()
    if leg is not None:
        cur_leg_title = leg.get_title().get_text() if leg.get_title() is not None else ""
        _apply_text_override(
            axis,
            cur_leg_title,
            legend_title_ovr,
            "_iris_orig_legend_title",
            "_iris_studio_overrode_legend_title",
            leg.set_title,
        )
        leg_title = leg.get_title()
        if leg_title is not None:
            leg_title.set_fontsize(float(config.legend_size))
            leg_title.set_fontfamily(effective_font)
            leg_title.set_fontweight(label_weight)
            leg_title.set_color(preset["text_color"])

        handles = getattr(leg, "legend_handles", None)
        if handles is None:
            handles = getattr(leg, "legendHandles", [])
        for idx, txt in enumerate(leg.get_texts()):
            orig_lbl = _apply_custom_label_text(txt, config.custom_labels)
            txt.set_fontsize(float(config.legend_size))
            txt.set_fontfamily(effective_font)
            txt.set_color(preset["text_color"])
            if orig_lbl in config.custom_colors and idx < len(handles):
                handle = handles[idx]
                c = config.custom_colors[orig_lbl]
                if hasattr(handle, "set_facecolor"):
                    handle.set_facecolor(c)
                if hasattr(handle, "set_color"):
                    handle.set_color(c)

        if preset["legend_edgecolor"] == "none":
            leg.set_frame_on(False)
        else:
            leg.set_frame_on(True)
            frame = leg.get_frame()
            frame.set_facecolor(preset["legend_facecolor"])
            frame.set_edgecolor(preset["legend_edgecolor"])


def apply_plot_style(
    fig: Figure,
    ax: Union[matplotlib.axes.Axes, Iterable[matplotlib.axes.Axes], None],
    config: PlotStyleConfig,
) -> None:
    """Style figure and axes backgrounds, spines, ticks, fonts, grid, and legends."""
    canonical_theme = _LEGACY_THEME_ALIASES.get(config.theme, config.theme)
    preset = THEME_PRESETS.get(canonical_theme, THEME_PRESETS["IRIS Dark"])
    fig.patch.set_facecolor(preset["figure_facecolor"])
    fig.patch.set_alpha(0.0 if config.transparent else 1.0)

    target_axes = _normalize_axes(fig, ax)
    all_axes = list(dict.fromkeys([*fig.axes, *target_axes]))
    for any_axis in all_axes:
        for artist in [*getattr(any_axis, "images", []), *getattr(any_axis, "collections", [])]:
            _wrap_safe_cursor_data(artist)

    panel_labels = getattr(config, "panel_labels", None) or {}
    has_panel_labels = bool(panel_labels)
    plot_idx = 0

    for axis in target_axes:
        if _is_colorbar_axis(axis):
            _apply_colorbar_axis_style(axis, config, preset)
            continue
        overrides = panel_labels.get(str(plot_idx), {}) if has_panel_labels else None
        if overrides is not None and not isinstance(overrides, dict):
            overrides = {}
        _apply_axis_style(axis, config, preset, label_overrides=overrides)
        plot_idx += 1

    effective_font, _ = _resolve_font_chain(config.font_family)
    title_weight = "bold" if config.bold_title else "normal"
    suptitle_ovr = ""
    if has_panel_labels and isinstance(panel_labels.get("suptitle"), dict):
        suptitle_ovr = str(panel_labels["suptitle"].get("title", "") or "").strip()

    if suptitle_ovr:
        if not getattr(fig, "_iris_studio_overrode_suptitle", False):
            setattr(fig, "_iris_orig_suptitle", str(fig.get_suptitle() or ""))
            setattr(fig, "_iris_studio_overrode_suptitle", True)
        st = fig.suptitle(
            suptitle_ovr,
            fontsize=float(config.title_size),
            fontweight=title_weight,
            fontfamily=effective_font,
            color=preset["text_color"],
        )
    else:
        if getattr(fig, "_iris_studio_overrode_suptitle", False):
            orig_st = str(getattr(fig, "_iris_orig_suptitle", "") or "")
            if orig_st:
                fig.suptitle(
                    orig_st,
                    fontsize=float(config.title_size),
                    fontweight=title_weight,
                    fontfamily=effective_font,
                    color=preset["text_color"],
                )
            elif getattr(fig, "_suptitle", None) is not None:
                fig._suptitle.set_text("")
            setattr(fig, "_iris_studio_overrode_suptitle", False)
        st = getattr(fig, "_suptitle", None)
        if st is not None:
            st.set_fontsize(float(config.title_size))
            st.set_fontweight(title_weight)
            st.set_fontfamily(effective_font)
            st.set_color(preset["text_color"])


def format_significance_label(
    p_value: Optional[float],
    q_value: Optional[float] = None,
    mode: PDisplayModeType = "stars",
) -> str:
    """Format a q-value or p-value into significance stars or numeric text.

    Default ``"stars"`` mode evaluates FDR-adjusted *q_value* when finite
    (falling back to *p_value* only when *q_value* is ``None`` or non-finite),
    matching :attr:`StatTestResult.significance_label`. Explicit ``"stars_p"``
    evaluates raw *p_value* stars.
    """
    q_finite = _to_float_or_none(q_value)
    p_finite = _to_float_or_none(p_value)

    if mode == "q_value":
        val = q_finite if q_finite is not None else p_finite
        prefix = "q"
    elif mode == "stars":
        val = q_finite if q_finite is not None else p_finite
        prefix = "q"
    elif mode == "stars_p":
        val = p_finite if p_finite is not None else q_finite
        prefix = "p"
    else:
        val = p_finite if p_finite is not None else q_finite
        prefix = "p"

    if val is None or not np.isfinite(float(val)):
        return "ns"

    v = float(val)
    if mode in ("stars", "stars_p"):
        if v < 0.0001:
            return "****"
        if v < 0.001:
            return "***"
        if v < 0.01:
            return "**"
        if v < 0.05:
            return "*"
        return "ns"

    if v < 0.0001:
        return f"{prefix} < 0.0001"
    if v < 0.001:
        return f"{prefix} = {v:.4f}"
    return f"{prefix} = {v:.3f}"


def _resolve_group_lookup(
    mapping: Union[Dict[Any, float], Sequence[float], float],
    key: Any,
    fallback: Optional[float] = None,
) -> float:
    """Resolve group coordinate or ceiling from a dict, sequence, or scalar."""
    if isinstance(mapping, dict):
        if key in mapping:
            return float(mapping[key])
        key_str = str(key)
        if key_str in mapping:
            return float(mapping[key_str])
        if fallback is not None:
            return float(fallback)
        raise KeyError(f"Group key {key!r} not found in mapping.")
    if isinstance(mapping, (list, tuple, np.ndarray, pd.Series)):
        idx = int(key)
        return float(mapping[idx])
    return float(mapping)


def _extract_comparisons(
    comparisons: Union[Sequence[Any], pd.DataFrame],
) -> List[Tuple[Any, Any, Optional[float], Optional[float], Optional[str]]]:
    """Normalize tuple, dict, StatTestResult, or DataFrame comparison specs into standard tuples."""
    records: List[Dict[str, Any]] = []
    if isinstance(comparisons, pd.DataFrame):
        records = comparisons.to_dict(orient="records")
    else:
        for item in comparisons:
            if isinstance(item, dict):
                records.append(item)
            elif hasattr(item, "to_dict") and callable(item.to_dict):
                records.append(item.to_dict())
            elif isinstance(item, (tuple, list)):
                if len(item) < 3:
                    raise ValueError(
                        "Tuple comparison must have at least 3 elements: (group_a, group_b, p_val)."
                    )
                ga, gb, third = item[0], item[1], item[2]
                fourth = item[3] if len(item) >= 4 else None
                if isinstance(third, str):
                    yield_item = (ga, gb, None, _to_float_or_none(fourth), third)
                else:
                    yield_item = (ga, gb, _to_float_or_none(third), _to_float_or_none(fourth), None)
                records.append({"__normalized__": yield_item})
            else:
                raise TypeError(f"Unsupported comparison entry type: {type(item).__name__}")

    normalized: List[Tuple[Any, Any, Optional[float], Optional[float], Optional[str]]] = []
    for rec in records:
        if "__normalized__" in rec:
            normalized.append(rec["__normalized__"])
            continue
        ga = _first_present(rec, ("group_a", "group1", "a", "Group_A", "Group1", "source"))
        gb = _first_present(rec, ("group_b", "group2", "b", "Group_B", "Group2", "target"))
        p_val = _to_float_or_none(
            _first_present(rec, ("p_value", "pvalue", "p_val", "p", "P_Value"))
        )
        q_val = _to_float_or_none(
            _first_present(
                rec,
                ("q_value", "qvalue", "q_val", "q", "p_adj", "padj", "fdr", "adj_p"),
            )
        )
        custom_str = rec.get("label") if isinstance(rec.get("label"), str) else None
        if ga is None or gb is None:
            raise ValueError(f"Comparison record missing group keys: {rec}")
        normalized.append((ga, gb, p_val, q_val, custom_str))
    return normalized


def _first_present(mapping: Dict[str, Any], keys: Tuple[str, ...]) -> Any:
    """Return the value for the first matching key present in *mapping*."""
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _to_float_or_none(value: Any) -> Optional[float]:
    """Convert numeric values to float, returning None for missing or NaN inputs."""
    if value is None:
        return None
    try:
        fval = float(value)
    except (TypeError, ValueError):
        return None
    return fval if np.isfinite(fval) else None


def draw_significance_brackets(
    ax: matplotlib.axes.Axes,
    comparisons: Union[Sequence[Any], pd.DataFrame],
    x_positions: Union[Dict[Any, float], Sequence[float]],
    y_maxes: Union[Dict[Any, float], Sequence[float], float],
    config: Optional[PlotStyleConfig] = None,
    *,
    color: Optional[str] = None,
    linewidth: Optional[float] = None,
    step_fraction: float = 0.08,
    tip_fraction: float = 0.025,
    pad_fraction: float = 0.04,
    hide_ns: Optional[bool] = None,
    p_display_mode: Optional[PDisplayModeType] = None,
) -> List[Dict[str, Any]]:
    """Draw collision-free stacked significance brackets above compared groups."""
    cfg = config or PlotStyleConfig()
    if not getattr(cfg, "show_stats_brackets", True):
        return []
    effective_font, _ = _resolve_font_chain(cfg.font_family)
    effective_hide_ns = cfg.hide_ns if hide_ns is None else bool(hide_ns)
    effective_mode = cfg.p_display_mode if p_display_mode is None else p_display_mode

    canonical_theme = _LEGACY_THEME_ALIASES.get(cfg.theme, cfg.theme)
    preset = THEME_PRESETS.get(canonical_theme, THEME_PRESETS["IRIS Dark"])
    if color is not None:
        bracket_color = color
    elif config is not None:
        bracket_color = preset["bracket_color"]
    else:
        bg_rgb = mcolors.to_rgb(ax.get_facecolor())
        lum = 0.299 * bg_rgb[0] + 0.587 * bg_rgb[1] + 0.114 * bg_rgb[2]
        bracket_color = "#E0E0E0" if lum < 0.45 else "#000000"

    line_w = float(linewidth) if linewidth is not None else max(0.8, float(cfg.spine_linewidth))

    parsed = _extract_comparisons(comparisons)
    if not parsed:
        return []

    if isinstance(x_positions, dict):
        all_group_xs = {k: float(v) for k, v in x_positions.items()}
    else:
        all_group_xs = {idx: float(v) for idx, v in enumerate(x_positions)}

    if isinstance(y_maxes, dict):
        all_group_ys = {k: float(v) for k, v in y_maxes.items()}
    elif isinstance(y_maxes, (list, tuple, np.ndarray, pd.Series)):
        all_group_ys = {idx: float(v) for idx, v in enumerate(y_maxes)}
    else:
        all_group_ys = {k: float(y_maxes) for k in all_group_xs}

    candidates: List[Dict[str, Any]] = []
    for ga, gb, p_val, q_val, custom_str in parsed:
        if effective_mode in ("q_value", "stars"):
            stat_for_ns = q_val if q_val is not None else p_val
        else:
            stat_for_ns = p_val if p_val is not None else q_val
        if effective_hide_ns and stat_for_ns is not None and stat_for_ns >= 0.05:
            continue

        label = custom_str or format_significance_label(p_val, q_val, mode=effective_mode)
        if effective_hide_ns and label == "ns":
            continue

        x1 = _resolve_group_lookup(x_positions, ga)
        x2 = _resolve_group_lookup(x_positions, gb)
        x_left, x_right = min(x1, x2), max(x1, x2)
        if x_right <= x_left:
            continue

        candidates.append(
            {
                "group_a": ga,
                "group_b": gb,
                "x_left": x_left,
                "x_right": x_right,
                "span": x_right - x_left,
                "p_value": p_val,
                "q_value": q_val,
                "label": label,
            }
        )

    if not candidates:
        return []

    cur_ymin, cur_ymax = ax.get_ylim()
    y_vals = list(all_group_ys.values()) or [cur_ymax]
    y_data_max = max(y_vals)
    y_span = max(y_data_max - min(cur_ymin, min(y_vals)), 1e-6)
    step = y_span * float(step_fraction)
    tip = y_span * float(tip_fraction)
    base_pad = y_span * float(pad_fraction)

    # Sort narrow spans first so nested brackets sit cleanly inside wider ones.
    candidates.sort(key=lambda item: (item["span"], item["x_left"], item["x_right"]))

    placed: List[Tuple[float, float, float]] = []
    results: List[Dict[str, Any]] = []
    eps = 1e-6

    for cand in candidates:
        xl, xr = cand["x_left"], cand["x_right"]
        span_maxes = [
            all_group_ys[k]
            for k, gx in all_group_xs.items()
            if (xl - eps) <= gx <= (xr + eps) and k in all_group_ys
        ]
        local_ceiling = max(span_maxes) if span_maxes else y_data_max
        y_base = local_ceiling + base_pad

        overlapping_ys = [
            py for (pxl, pxr, py) in placed if not (xr < pxl - eps or xl > pxr + eps)
        ]
        while any(abs(y_base - py) < step * 0.99 for py in overlapping_ys):
            y_base += step

        placed.append((xl, xr, y_base))

        (line_artist,) = ax.plot(
            [xl, xl, xr, xr],
            [y_base - tip, y_base, y_base, y_base - tip],
            color=bracket_color,
            linewidth=line_w,
            clip_on=False,
        )
        setattr(line_artist, "_iris_bracket_line", True)

        text_artist = ax.text(
            0.5 * (xl + xr),
            y_base + tip * 0.35,
            cand["label"],
            ha="center",
            va="bottom",
            fontsize=float(cfg.stat_size),
            fontfamily=effective_font,
            color=bracket_color,
        )
        setattr(text_artist, "_iris_bracket_text", True)

        results.append(
            {
                "group_a": cand["group_a"],
                "group_b": cand["group_b"],
                "x_left": xl,
                "x_right": xr,
                "y": y_base,
                "label": cand["label"],
                "p_value": cand["p_value"],
                "q_value": cand["q_value"],
                "line": line_artist,
                "text": text_artist,
            }
        )

    highest_y = max(py for _, _, py in placed)
    required_ymax = highest_y + step * 1.45
    if required_ymax > cur_ymax:
        ax.set_ylim(cur_ymin, required_ymax)

    return results


def export_publication_figure(
    figure: Figure,
    filepath: Union[str, Path],
    config: Optional[PlotStyleConfig] = None,
    *,
    bbox_inches: Optional[str] = "tight",
    pad_inches: float = 0.06,
) -> Path:
    """Export *figure* at calibrated physical size (``mm`` -> inches) with editable fonts."""
    cfg = config or PlotStyleConfig()
    out_path = Path(filepath)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = out_path.suffix.lower()
    if not suffix:
        raise ValueError(f"Output filepath must include a file extension: {out_path}")

    format_map = {
        ".pdf": "pdf",
        ".svg": "svg",
        ".eps": "eps",
        ".ps": "ps",
        ".tif": "tiff",
        ".tiff": "tiff",
        ".png": "png",
        ".jpg": "jpeg",
        ".jpeg": "jpeg",
    }
    fmt = format_map.get(suffix)
    if fmt is None:
        raise ValueError(f"Unsupported figure export format: {suffix}")

    orig_size = tuple(float(v) for v in figure.get_size_inches())
    orig_dpi = float(figure.get_dpi())
    target_w, target_h = cfg.size_inches
    rc_params = _build_rc_params(cfg)
    transparent = bool(cfg.transparent) and fmt not in {"eps", "ps", "jpeg"}

    try:
        figure.set_size_inches(target_w, target_h, forward=False)
        figure.set_dpi(int(cfg.dpi))
        with matplotlib.rc_context(rc_params):
            _apply_safe_tight_layout(figure)
            save_kwargs: Dict[str, Any] = {
                "format": fmt,
                "dpi": int(cfg.dpi),
                "transparent": transparent,
            }
            if bbox_inches is not None:
                save_kwargs["bbox_inches"] = bbox_inches
                save_kwargs["pad_inches"] = pad_inches
            if not transparent:
                save_kwargs["facecolor"] = figure.get_facecolor()
            if fmt == "tiff":
                save_kwargs["pil_kwargs"] = {"compression": "tiff_lzw"}

            try:
                figure.savefig(str(out_path), **save_kwargs)
            except TypeError:
                if fmt == "tiff":
                    _save_tiff_lzw_fallback(figure, out_path, cfg.dpi, save_kwargs)
                else:
                    raise
    finally:
        figure.set_size_inches(orig_size[0], orig_size[1], forward=False)
        figure.set_dpi(orig_dpi)
        _apply_safe_tight_layout(figure)

    return out_path


def _save_tiff_lzw_fallback(
    figure: Figure,
    out_path: Path,
    dpi: int,
    save_kwargs: Dict[str, Any],
) -> None:
    """Fallback TIFF LZW writer via PNG buffer and Pillow/tifffile."""
    png_kwargs = {k: v for k, v in save_kwargs.items() if k != "pil_kwargs"}
    png_kwargs["format"] = "png"
    buf = io.BytesIO()
    figure.savefig(buf, **png_kwargs)
    buf.seek(0)
    try:
        from PIL import Image

        with Image.open(buf) as img:
            img.save(str(out_path), format="TIFF", compression="tiff_lzw", dpi=(dpi, dpi))
    except Exception:
        import tifffile

        arr = plt.imread(buf, format="png")
        arr_u8 = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        tifffile.imwrite(str(out_path), arr_u8, compression="lzw")


def render_figure_to_png_bytes(
    figure: Figure,
    config: Optional[PlotStyleConfig] = None,
    dpi: Optional[int] = None,
) -> bytes:
    """Render *figure* into PNG bytes at target DPI, restoring figure dimensions."""
    target_dpi = int(dpi) if dpi is not None else (int(config.dpi) if config is not None else 300)
    orig_size = tuple(float(v) for v in figure.get_size_inches())
    orig_dpi = float(figure.get_dpi())
    rc_params = _build_rc_params(config) if config is not None else {}
    transparent = bool(config.transparent) if config is not None else False

    buf = io.BytesIO()
    try:
        if config is not None:
            w_in, h_in = config.size_inches
            figure.set_size_inches(w_in, h_in, forward=False)
        figure.set_dpi(target_dpi)
        with matplotlib.rc_context(rc_params):
            if config is not None:
                _apply_safe_tight_layout(figure)
            save_kwargs: Dict[str, Any] = {
                "format": "png",
                "dpi": target_dpi,
                "bbox_inches": "tight",
                "pad_inches": 0.06,
                "transparent": transparent,
            }
            if not transparent:
                save_kwargs["facecolor"] = figure.get_facecolor()
            figure.savefig(buf, **save_kwargs)
    finally:
        figure.set_size_inches(orig_size[0], orig_size[1], forward=False)
        figure.set_dpi(orig_dpi)
        if config is not None:
            _apply_safe_tight_layout(figure)

    return buf.getvalue()


def copy_figure_to_clipboard(
    figure: Figure,
    config: Optional[PlotStyleConfig] = None,
    dpi: Optional[int] = None,
) -> bool:
    """
    Render *figure* at target DPI and copy the image to the Qt clipboard.

    Returns False safely when no QApplication instance or clipboard is active.
    """
    png_bytes = render_figure_to_png_bytes(figure, config=config, dpi=dpi)
    app = QApplication.instance()
    if app is None:
        logger.warning("No active QApplication; skipping clipboard copy in headless mode.")
        return False
    clipboard = app.clipboard()
    if clipboard is None:
        return False

    qimg = QImage.fromData(png_bytes, "PNG")
    if qimg.isNull():
        return False
    clipboard.setImage(qimg)
    return True


_ILLEGAL_XLSX_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def _sanitize_excel_value(val: Any) -> Any:
    """Convert pandas/NumPy scalars into clean openpyxl-compatible Python values."""
    if val is None:
        return ""
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        return "" if not np.isfinite(fval) else fval
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    try:
        if pd.isna(val):
            return ""
    except (TypeError, ValueError):
        pass
    if isinstance(val, (dict, list, tuple)):
        text = json.dumps(val, default=str)
    else:
        text = str(val)
    return _ILLEGAL_XLSX_RE.sub("", text)


def _prepare_export_dataframe(df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Preserve meaningful DataFrame indices as a column while dropping default RangeIndex."""
    if df is None:
        return pd.DataFrame()
    out = df.copy()
    if not isinstance(out.index, pd.RangeIndex) or out.index.name is not None:
        idx_name = str(out.index.name) if out.index.name is not None else "Category"
        if idx_name not in out.columns:
            out = out.reset_index().rename(columns={"index": idx_name})
    return out


def _write_dataframe_sheet(
    ws: openpyxl.worksheet.worksheet.Worksheet,
    df: pd.DataFrame,
    empty_note: str,
) -> None:
    """Write a DataFrame to an openpyxl worksheet with Source Data formatting."""
    header_fill = PatternFill(start_color="E8EEF5", end_color="E8EEF5", fill_type="solid")
    header_font = Font(name="Calibri", size=11, bold=True, color="111111")
    body_font = Font(name="Calibri", size=10, color="111111")
    thin_side = Side(style="thin", color="444444")
    header_border = Border(bottom=thin_side)

    clean_df = _prepare_export_dataframe(df)
    if clean_df.empty and len(clean_df.columns) == 0:
        ws.append(["Status"])
        ws.append([empty_note])
        ws["A1"].font = header_font
        ws["A1"].fill = header_fill
        ws["A1"].border = header_border
        ws["A2"].font = body_font
        ws.column_dimensions["A"].width = max(24, len(empty_note) + 4)
        return

    headers = [str(col) for col in clean_df.columns]
    ws.append(headers)
    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.font = header_font
        cell.fill = header_fill
        cell.border = header_border
        cell.alignment = Alignment(horizontal="left", vertical="center")

    for row_vals in clean_df.itertuples(index=False, name=None):
        ws.append([_sanitize_excel_value(v) for v in row_vals])

    for row in ws.iter_rows(min_row=2, max_row=ws.max_row, max_col=len(headers)):
        for cell in row:
            cell.font = body_font

    ws.freeze_panes = "A2"
    for col_idx, col_name in enumerate(headers, start=1):
        col_letter = get_column_letter(col_idx)
        max_len = len(col_name)
        for row_idx in range(2, min(ws.max_row, 200) + 1):
            val = ws.cell(row=row_idx, column=col_idx).value
            if val is not None:
                max_len = max(max_len, len(str(val)))
        ws.column_dimensions[col_letter].width = float(min(max(max_len + 4, 12), 48))


def _build_metadata_dataframe(
    metadata: Optional[Union[PlotStyleConfig, Dict[str, Any]]],
) -> pd.DataFrame:
    """Convert metadata dict or PlotStyleConfig into a Parameter/Value DataFrame."""
    rows: List[Tuple[str, Any]] = []
    if isinstance(metadata, PlotStyleConfig):
        meta_dict = metadata.to_dict()
    elif isinstance(metadata, dict):
        meta_dict = dict(metadata)
    else:
        meta_dict = {}

    for key, value in meta_dict.items():
        if isinstance(value, PlotStyleConfig):
            for sub_k, sub_v in value.to_dict().items():
                rows.append((f"{key}.{sub_k}", _sanitize_excel_value(sub_v)))
        else:
            rows.append((str(key), _sanitize_excel_value(value)))

    existing_keys = {k for k, _ in rows}
    if "Export_Timestamp_UTC" not in existing_keys:
        rows.append(
            ("Export_Timestamp_UTC", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"))
        )
    if "Format" not in existing_keys:
        rows.append(("Format", "Source Data Workbook"))

    return pd.DataFrame(rows, columns=["Parameter", "Value"])


def export_source_data_excel(
    filepath: Union[str, Path],
    summary_df: pd.DataFrame,
    replicates_df: Optional[pd.DataFrame] = None,
    stats_df: Optional[pd.DataFrame] = None,
    metadata: Optional[Union[PlotStyleConfig, Dict[str, Any]]] = None,
    *,
    include_empty_sheets: bool = False,
) -> Path:
    """Write a multi-sheet Source Data ``.xlsx`` workbook (Summary, Replicates, Stats, Parameters)."""
    out_path = Path(filepath)
    if out_path.suffix.lower() != ".xlsx":
        out_path = out_path.with_suffix(".xlsx")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    wb = openpyxl.Workbook()
    try:
        ws_summary = wb.active
        ws_summary.title = "Summary_Data"
        _write_dataframe_sheet(ws_summary, summary_df, "No summary data available.")

        if replicates_df is not None or include_empty_sheets:
            ws_rep = wb.create_sheet("Sample_Replicates")
            _write_dataframe_sheet(ws_rep, replicates_df, "No replicate-level data provided.")

        if stats_df is not None or include_empty_sheets:
            ws_stats = wb.create_sheet("Statistical_Tests")
            _write_dataframe_sheet(ws_stats, stats_df, "No statistical test results provided.")

        ws_meta = wb.create_sheet("Figure_Parameters")
        meta_df = _build_metadata_dataframe(metadata)
        _write_dataframe_sheet(ws_meta, meta_df, "No figure parameters recorded.")

        wb.save(str(out_path))
    finally:
        wb.close()
    return out_path


def populate_table_widget(
    table: QTableWidget,
    df: Optional[pd.DataFrame],
    empty_note: str = "No data available.",
) -> None:
    """Populate a ``QTableWidget`` from a DataFrame with clean numeric formatting."""
    table.clear()
    if df is None or df.empty:
        table.setRowCount(1)
        table.setColumnCount(1)
        table.setHorizontalHeaderLabels(["Status"])
        table.setItem(0, 0, QTableWidgetItem(empty_note))
        table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        return

    work = df.copy()
    if not isinstance(work.index, pd.RangeIndex) or work.index.name is not None:
        idx_name = str(work.index.name) if work.index.name is not None else "Index"
        if idx_name not in work.columns:
            work = work.reset_index().rename(columns={"index": idx_name})

    table.setRowCount(len(work))
    table.setColumnCount(len(work.columns))
    table.setHorizontalHeaderLabels([str(c) for c in work.columns])

    for r_idx, row_vals in enumerate(work.itertuples(index=False, name=None)):
        for c_idx, val in enumerate(row_vals):
            if val is None or (
                isinstance(val, (float, np.floating)) and not np.isfinite(float(val))
            ):
                text = ""
            elif isinstance(val, (bool, np.bool_)):
                text = str(bool(val))
            elif isinstance(val, (int, np.integer)):
                text = f"{int(val)}"
            elif isinstance(val, (float, np.floating)):
                text = f"{float(val):.4g}"
            else:
                text = str(val)
            table.setItem(r_idx, c_idx, QTableWidgetItem(text))

    header = table.horizontalHeader()
    mode = QHeaderView.Stretch if len(work.columns) <= 6 else QHeaderView.Interactive
    header.setSectionResizeMode(mode)


def append_excel_sheets(
    xlsx_path: Path,
    extra_sheets: Dict[str, Optional[pd.DataFrame]],
) -> Path:
    """Append additional formatted DataFrame worksheets to a Source Data ``.xlsx`` file."""
    valid_sheets = {
        name: df for name, df in extra_sheets.items() if df is not None and not df.empty
    }
    if not valid_sheets:
        return xlsx_path

    wb = openpyxl.load_workbook(xlsx_path)
    try:
        for sheet_name, df in valid_sheets.items():
            clean_name = sheet_name[:31]
            if clean_name in wb.sheetnames:
                del wb[clean_name]
            ws = wb.create_sheet(clean_name)
            _write_dataframe_sheet(ws, df, f"No {clean_name} data available.")
        wb.save(str(xlsx_path))
    finally:
        wb.close()
    return xlsx_path


class PublicationStyleSidebar(QWidget):
    """Reusable sidebar widget for interactive publication figure styling and export.

    Signals:
        styleChanged: Emitted with ``PlotStyleConfig`` when any style option changes.
        exportFigureRequested: Emitted when the user requests exporting the figure.
        exportSourceDataRequested: Emitted when the user requests Source Data (``.xlsx``).
        copyClipboardRequested: Emitted when the user requests copying to clipboard.
    """

    styleChanged = Signal(PlotStyleConfig)
    exportFigureRequested = Signal()
    exportSourceDataRequested = Signal()
    copyClipboardRequested = Signal()

    def __init__(
        self,
        config: Optional[PlotStyleConfig] = None,
        categories: Optional[Sequence[str]] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._config: PlotStyleConfig = config.copy() if config is not None else PlotStyleConfig()
        self._categories: List[str] = list(categories) if categories is not None else []
        self._default_colors: Dict[str, str] = {}
        self._category_rows: Dict[str, Dict[str, Any]] = {}
        self._panel_defaults: List[Dict[str, str]] = []
        self._panel_labels: Dict[str, Dict[str, str]] = {}
        self._suptitle_default: str = ""
        self._updating: bool = False
        self._style_debounce_timer = QTimer(self)
        self._style_debounce_timer.setSingleShot(True)
        self._style_debounce_timer.setInterval(0)
        self._style_debounce_timer.timeout.connect(self._emit_style_changed)

        self.setStyleSheet(STUDIO_DARK_STYLESHEET)
        self._build_ui()
        self.set_config(self._config, emit=False)
        self.set_categories(self._categories)

    def _build_ui(self) -> None:
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(4, 4, 4, 4)
        root_layout.setSpacing(6)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.viewport().setAutoFillBackground(False)
        content = QWidget()
        content.setAutoFillBackground(False)
        self._form_container = QVBoxLayout(content)
        self._form_container.setContentsMargins(4, 4, 4, 4)
        self._form_container.setSpacing(8)

        self._build_theme_group()
        self._build_typography_group()
        self._build_labels_group()
        self._build_axes_group()
        self._build_stats_group()
        self._build_categories_group()
        self._build_dimensions_group()
        self._form_container.addStretch(1)

        scroll.setWidget(content)
        root_layout.addWidget(scroll, 1)
        self._build_action_buttons(root_layout)

    def _build_theme_group(self) -> None:
        group, card_layout = create_section_card("Theme & Palette")
        form = QFormLayout()
        form.setSpacing(6)

        self.combo_theme = QComboBox()
        configure_dark_combobox(self.combo_theme)
        self.combo_theme.addItems(list(THEME_PRESETS.keys()))
        self.combo_theme.currentTextChanged.connect(self._on_theme_selected)
        form.addRow("Theme:", self.combo_theme)

        self.combo_palette = QComboBox()
        configure_dark_combobox(self.combo_palette)
        self.combo_palette.addItems(list(SCIENTIFIC_PALETTES.keys()))
        self.combo_palette.currentTextChanged.connect(self._on_palette_changed)
        form.addRow("Palette:", self.combo_palette)

        self.combo_cmap = QComboBox()
        configure_dark_combobox(self.combo_cmap)
        self.combo_cmap.addItems(list(HEATMAP_COLORMAPS))
        self.combo_cmap.currentTextChanged.connect(self._on_control_changed)
        form.addRow("Heatmap Colormap:", self.combo_cmap)

        card_layout.addLayout(form)
        self._form_container.addWidget(group)

    def _build_typography_group(self) -> None:
        group, card_layout = create_section_card("Typography")
        form = QFormLayout()
        form.setSpacing(6)

        self.combo_font = QComboBox()
        configure_dark_combobox(self.combo_font)
        self.combo_font.addItems(list(FONT_FAMILIES))
        self.combo_font.currentTextChanged.connect(self._on_control_changed)
        form.addRow("Font Family:", self.combo_font)

        self.spin_title_size = self._make_double_spin(6.0, 36.0, 0.5, 1, 12.0)
        self.spin_label_size = self._make_double_spin(6.0, 28.0, 0.5, 1, 11.0)
        self.spin_tick_size = self._make_double_spin(5.0, 24.0, 0.5, 1, 10.0)
        self.spin_legend_size = self._make_double_spin(5.0, 24.0, 0.5, 1, 9.0)
        self.spin_stat_size = self._make_double_spin(5.0, 24.0, 0.5, 1, 9.0)

        self.spin_stat_size.setToolTip(
            "Font size in points for significance brackets and statistical p/q annotations"
        )

        form.addRow("Title Size (pt):", self.spin_title_size)
        form.addRow("Label Size (pt):", self.spin_label_size)
        form.addRow("Tick Size (pt):", self.spin_tick_size)
        form.addRow("Legend Size (pt):", self.spin_legend_size)
        form.addRow("Bracket Font Size (pt):", self.spin_stat_size)

        self.chk_bold_title = QCheckBox("Bold Title")
        self.chk_bold_title.toggled.connect(self._on_control_changed)
        form.addRow("", self.chk_bold_title)

        self.chk_bold_labels = QCheckBox("Bold Axis Labels")
        self.chk_bold_labels.toggled.connect(self._on_control_changed)
        form.addRow("", self.chk_bold_labels)

        self.spin_tick_rotation = QSpinBox()
        self.spin_tick_rotation.setRange(-1, 90)
        self.spin_tick_rotation.setSingleStep(15)
        self.spin_tick_rotation.setSpecialValueText("Auto")
        self.spin_tick_rotation.setSuffix(" deg")
        self.spin_tick_rotation.setValue(-1)
        self.spin_tick_rotation.valueChanged.connect(self._on_debounced_control_changed)
        form.addRow("X-Tick Angle:", self.spin_tick_rotation)

        card_layout.addLayout(form)
        self._form_container.addWidget(group)

    def _build_labels_group(self) -> None:
        group, card_layout = create_section_card("Labels & Titles")
        form = QFormLayout()
        form.setSpacing(6)

        self._lbl_target_plot = QLabel("Target Plot:")
        self.combo_target_plot = QComboBox()
        configure_dark_combobox(self.combo_target_plot)
        self.combo_target_plot.currentIndexChanged.connect(self._on_target_plot_changed)
        self._lbl_target_plot.setVisible(False)
        self.combo_target_plot.setVisible(False)
        form.addRow(self._lbl_target_plot, self.combo_target_plot)

        self.edit_title = self._make_line_edit("Auto / plot default", self._on_label_edit_changed)
        self.edit_xlabel = self._make_line_edit("Auto / plot default", self._on_label_edit_changed)
        self.edit_ylabel = self._make_line_edit("Auto / plot default", self._on_label_edit_changed)
        self.edit_legend_title = self._make_line_edit(
            "Auto / plot default", self._on_label_edit_changed
        )

        form.addRow("Title:", self.edit_title)
        form.addRow("X Label:", self.edit_xlabel)
        form.addRow("Y Label:", self.edit_ylabel)
        form.addRow("Legend Title:", self.edit_legend_title)

        card_layout.addLayout(form)
        self.btn_reset_labels = QPushButton("Reset Labels")
        self.btn_reset_labels.clicked.connect(self._reset_labels_overrides)
        card_layout.addWidget(self.btn_reset_labels)
        self._form_container.addWidget(group)

    def _build_axes_group(self) -> None:
        group, card_layout = create_section_card("Axes, Spines & Grid")
        form = QFormLayout()
        form.setSpacing(6)

        self.chk_despine_top = QCheckBox("Hide Top Spine")
        self.chk_despine_top.toggled.connect(self._on_control_changed)
        form.addRow("", self.chk_despine_top)

        self.chk_despine_right = QCheckBox("Hide Right Spine")
        self.chk_despine_right.toggled.connect(self._on_control_changed)
        form.addRow("", self.chk_despine_right)

        self.spin_spine_width = self._make_double_spin(0.2, 4.0, 0.2, 2, 1.0)
        form.addRow("Spine Width:", self.spin_spine_width)

        self.combo_grid = QComboBox()
        configure_dark_combobox(self.combo_grid)
        self.combo_grid.addItems(list(GRID_MODES))
        self.combo_grid.currentTextChanged.connect(self._on_control_changed)
        form.addRow("Grid Mode:", self.combo_grid)

        self.combo_grid_style = QComboBox()
        configure_dark_combobox(self.combo_grid_style)
        self.combo_grid_style.addItems(list(GRID_LINESTYLES))
        self.combo_grid_style.currentTextChanged.connect(self._on_control_changed)
        form.addRow("Grid Line:", self.combo_grid_style)

        self.spin_grid_alpha = self._make_double_spin(0.05, 1.0, 0.05, 2, 0.35)
        self.spin_grid_alpha.setToolTip("Opacity of background grid lines (0.05 = faint, 1.0 = solid)")
        form.addRow("Grid Opacity:", self.spin_grid_alpha)

        card_layout.addLayout(form)
        self._form_container.addWidget(group)

    def _build_stats_group(self) -> None:
        group, card_layout = create_section_card("Statistics Annotations")
        form = QFormLayout()
        form.setSpacing(6)

        self.chk_show_stats_brackets = QCheckBox("Show Significance Brackets")
        self.chk_show_stats_brackets.setChecked(True)
        self.chk_show_stats_brackets.toggled.connect(self._on_control_changed)
        form.addRow("", self.chk_show_stats_brackets)

        self.chk_hide_ns = QCheckBox("Hide Non-Significant (ns)")
        self.chk_hide_ns.toggled.connect(self._on_control_changed)
        form.addRow("", self.chk_hide_ns)

        self.combo_p_mode = QComboBox()
        configure_dark_combobox(self.combo_p_mode)
        self.combo_p_mode.addItems(list(P_DISPLAY_MODES))
        self.combo_p_mode.setToolTip(
            "Format used on statistical brackets (significance stars *, exact p/q values, or combined)"
        )
        self.combo_p_mode.currentTextChanged.connect(self._on_control_changed)
        form.addRow("Significance Format:", self.combo_p_mode)

        card_layout.addLayout(form)
        self._form_container.addWidget(group)

    def _build_categories_group(self) -> None:
        self.group_categories, outer = create_section_card("Category Colors & Labels")

        self._cat_rows_layout = QVBoxLayout()
        self._cat_rows_layout.setSpacing(4)
        outer.addLayout(self._cat_rows_layout)

        self.btn_reset_categories = QPushButton("Reset Category Overrides")
        self.btn_reset_categories.clicked.connect(self._reset_category_overrides)
        outer.addWidget(self.btn_reset_categories)

        self._form_container.addWidget(self.group_categories)

    def _build_dimensions_group(self) -> None:
        group, card_layout = create_section_card("Page Size & Export")
        form = QFormLayout()
        form.setSpacing(6)

        self.combo_size_preset = QComboBox()
        configure_dark_combobox(self.combo_size_preset)
        self.combo_size_preset.addItems(list(SIZE_PRESETS.keys()))
        self.combo_size_preset.currentTextChanged.connect(self._on_size_preset_changed)
        form.addRow("Preset:", self.combo_size_preset)

        self.spin_width_mm = self._make_double_spin(
            20.0, 500.0, 1.0, 1, 183.0, on_change=self._on_dimension_changed
        )
        self.spin_width_mm.setSuffix(" mm")
        form.addRow("Width:", self.spin_width_mm)

        self.spin_height_mm = self._make_double_spin(
            20.0, 500.0, 1.0, 1, 120.0, on_change=self._on_dimension_changed
        )
        self.spin_height_mm.setSuffix(" mm")
        form.addRow("Height:", self.spin_height_mm)

        self.combo_dpi = QComboBox()
        configure_dark_combobox(self.combo_dpi)
        self.combo_dpi.addItems([str(d) for d in DPI_OPTIONS])
        self.combo_dpi.currentTextChanged.connect(self._on_control_changed)
        form.addRow("Resolution (DPI):", self.combo_dpi)

        self.chk_transparent = QCheckBox("Transparent Background")
        self.chk_transparent.toggled.connect(self._on_control_changed)
        form.addRow("", self.chk_transparent)

        card_layout.addLayout(form)
        self._form_container.addWidget(group)

    def _build_action_buttons(self, root_layout: QVBoxLayout) -> None:
        btn_box = QVBoxLayout()
        btn_box.setSpacing(5)

        self.btn_copy_clipboard = QPushButton("Copy to Clipboard")
        self.btn_copy_clipboard.setStyleSheet(BUTTON_STUDIO)
        self.btn_copy_clipboard.clicked.connect(
            lambda _checked=False: self.copyClipboardRequested.emit()
        )
        btn_box.addWidget(self.btn_copy_clipboard)

        self.btn_export_figure = QPushButton("Export Figure")
        self.btn_export_figure.setStyleSheet(BUTTON_CTA)
        self.btn_export_figure.clicked.connect(
            lambda _checked=False: self.exportFigureRequested.emit()
        )
        btn_box.addWidget(self.btn_export_figure)

        self.btn_export_source_data = QPushButton("Export Source Data (.xlsx)")
        self.btn_export_source_data.setStyleSheet(BUTTON_CTA)
        self.btn_export_source_data.clicked.connect(
            lambda _checked=False: self.exportSourceDataRequested.emit()
        )
        btn_box.addWidget(self.btn_export_source_data)

        root_layout.addLayout(btn_box)

    def _make_double_spin(
        self,
        minimum: float,
        maximum: float,
        step: float,
        decimals: int,
        value: float,
        on_change: Optional[Callable[..., None]] = None,
    ) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(minimum, maximum)
        spin.setSingleStep(step)
        spin.setDecimals(decimals)
        spin.setValue(value)
        spin.valueChanged.connect(on_change or self._on_debounced_control_changed)
        return spin

    def _make_line_edit(
        self,
        placeholder: str,
        on_change: Optional[Callable[..., None]] = None,
    ) -> QLineEdit:
        edit = QLineEdit()
        edit.setPlaceholderText(placeholder)
        edit.textChanged.connect(on_change or self._on_control_changed)
        return edit

    def _current_target_plot_key(self) -> str:
        if self.combo_target_plot.count() <= 0:
            return "0"
        data = self.combo_target_plot.currentData()
        return str(data) if data is not None else "0"

    def _sync_panel_labels_from_edits(self) -> None:
        target_key = self._current_target_plot_key()
        if target_key == "suptitle":
            title_txt = self.edit_title.text().strip()
            if title_txt:
                self._panel_labels["suptitle"] = {"title": title_txt}
            else:
                self._panel_labels.pop("suptitle", None)
            return

        entry: Dict[str, str] = {}
        for field_name, edit_w in (
            ("title", self.edit_title),
            ("xlabel", self.edit_xlabel),
            ("ylabel", self.edit_ylabel),
            ("legend_title", self.edit_legend_title),
        ):
            val = edit_w.text().strip()
            if val:
                entry[field_name] = val
        if entry:
            self._panel_labels[target_key] = entry
        else:
            self._panel_labels.pop(target_key, None)

    def _sync_label_edits_for_target(self, *, preserve_focused: bool = True) -> None:
        target_key = self._current_target_plot_key()
        is_suptitle = target_key == "suptitle"
        overrides = self._panel_labels.get(target_key, {})

        if is_suptitle:
            title_ph = self._suptitle_default or "Auto / plot default (super-title)"
            xlabel_ph = "Not applicable to Figure Super-Title"
            ylabel_ph = "Not applicable to Figure Super-Title"
            legend_ph = "Not applicable to Figure Super-Title"
            values = {
                "title": overrides.get("title", ""),
                "xlabel": "",
                "ylabel": "",
                "legend_title": "",
            }
        else:
            idx = int(target_key) if target_key.isdigit() else 0
            defaults = self._panel_defaults[idx] if 0 <= idx < len(self._panel_defaults) else {}
            title_ph = defaults.get("title") or "Auto / plot default"
            xlabel_ph = defaults.get("xlabel") or "Auto / plot default"
            ylabel_ph = defaults.get("ylabel") or "Auto / plot default"
            legend_ph = defaults.get("legend_title") or "Auto / plot default"
            values = {
                "title": overrides.get("title", ""),
                "xlabel": overrides.get("xlabel", ""),
                "ylabel": overrides.get("ylabel", ""),
                "legend_title": overrides.get("legend_title", ""),
            }

        self.edit_title.setPlaceholderText(title_ph)
        self.edit_xlabel.setPlaceholderText(xlabel_ph)
        self.edit_ylabel.setPlaceholderText(ylabel_ph)
        self.edit_legend_title.setPlaceholderText(legend_ph)

        for field_name, edit_w in (
            ("title", self.edit_title),
            ("xlabel", self.edit_xlabel),
            ("ylabel", self.edit_ylabel),
            ("legend_title", self.edit_legend_title),
        ):
            new_val = values[field_name]
            if edit_w.text() != new_val:
                if not (preserve_focused and edit_w.hasFocus() and edit_w.text().strip() == new_val):
                    edit_w.setText(new_val)

        self.edit_xlabel.setEnabled(not is_suptitle)
        self.edit_ylabel.setEnabled(not is_suptitle)
        self.edit_legend_title.setEnabled(not is_suptitle)

    def _on_target_plot_changed(self, _index: int) -> None:
        if self._updating:
            return
        self._updating = True
        try:
            self._sync_label_edits_for_target(preserve_focused=False)
        finally:
            self._updating = False

    def _on_label_edit_changed(self, *_args: Any) -> None:
        if self._updating:
            return
        self._sync_panel_labels_from_edits()
        self._schedule_style_changed()

    def _reset_labels_overrides(self) -> None:
        self._panel_labels.clear()
        self._config.panel_labels.clear()
        self._config.title = ""
        self._config.xlabel = ""
        self._config.ylabel = ""
        self._config.legend_title = ""
        self._updating = True
        try:
            self.edit_title.clear()
            self.edit_xlabel.clear()
            self.edit_ylabel.clear()
            self.edit_legend_title.clear()
        finally:
            self._updating = False
        self._emit_style_changed()

    def set_plot_panel_context(
        self,
        panel_defaults: Sequence[Dict[str, str]],
        panel_labels: Optional[Dict[str, Dict[str, str]]] = None,
        *,
        suptitle_default: str = "",
    ) -> None:
        """Update available subplots, default placeholders, and scoped label overrides silently."""
        prev_key = self._current_target_plot_key()
        self._panel_defaults = [dict(d) for d in panel_defaults]
        self._suptitle_default = str(suptitle_default or "").strip()

        if panel_labels is not None:
            cleaned: Dict[str, Dict[str, str]] = {}
            for pk, pv in panel_labels.items():
                if not isinstance(pv, dict):
                    continue
                inner = {str(lk): str(lv) for lk, lv in pv.items() if str(lv or "").strip()}
                if inner:
                    cleaned[str(pk)] = inner
            self._panel_labels = cleaned

        self._config.panel_labels = copy.deepcopy(self._panel_labels)

        self._updating = True
        was_combo_blocked = self.combo_target_plot.blockSignals(True)
        try:
            self.combo_target_plot.clear()
            is_multi = len(self._panel_defaults) >= 2
            self._lbl_target_plot.setVisible(is_multi)
            self.combo_target_plot.setVisible(is_multi)
            if is_multi:
                for idx, d in enumerate(self._panel_defaults):
                    panel_title = str(d.get("title", "") or "").strip()
                    item_txt = f"Panel {idx + 1}: {panel_title}" if panel_title else f"Panel {idx + 1}"
                    self.combo_target_plot.addItem(item_txt, userData=str(idx))
                self.combo_target_plot.addItem("Figure Super-Title", userData="suptitle")
                prev_idx = self.combo_target_plot.findData(prev_key)
                self.combo_target_plot.setCurrentIndex(prev_idx if prev_idx >= 0 else 0)
            elif len(self._panel_defaults) == 1:
                panel_title = str(self._panel_defaults[0].get("title", "") or "").strip()
                item_txt = f"Panel 1: {panel_title}" if panel_title else "Panel 1"
                self.combo_target_plot.addItem(item_txt, userData="0")
                self.combo_target_plot.setCurrentIndex(0)

            self._sync_label_edits_for_target(preserve_focused=True)
        finally:
            self.combo_target_plot.blockSignals(was_combo_blocked)
            self._updating = False

    def _on_theme_selected(self, theme_name: str) -> None:
        if self._updating:
            return
        canonical_theme = _LEGACY_THEME_ALIASES.get(theme_name, theme_name)
        preset = THEME_PRESETS.get(canonical_theme)
        if preset is None:
            return
        self._updating = True
        try:
            self.combo_font.setCurrentText(preset["font_family"])
            self.chk_despine_top.setChecked(bool(preset["despine_top"]))
            self.chk_despine_right.setChecked(bool(preset["despine_right"]))
            self.spin_spine_width.setValue(float(preset["spine_linewidth"]))
            self.combo_grid.setCurrentText(preset["grid_mode"])
            self.combo_grid_style.setCurrentText(preset["grid_linestyle"])
            self.spin_grid_alpha.setValue(float(preset["grid_alpha"]))
        finally:
            self._updating = False
        self._emit_style_changed()

    def _on_palette_changed(self, _palette_name: str) -> None:
        if self._updating:
            return
        self._refresh_category_swatches()
        self._emit_style_changed()

    def _on_size_preset_changed(self, preset_name: str) -> None:
        if self._updating:
            return
        dims = SIZE_PRESETS.get(preset_name)
        if dims is not None:
            self._updating = True
            try:
                self.spin_width_mm.setValue(dims[0])
                self.spin_height_mm.setValue(dims[1])
            finally:
                self._updating = False
        self._emit_style_changed()

    def _on_dimension_changed(self, _value: float) -> None:
        if self._updating:
            return
        self._updating = True
        try:
            self.combo_size_preset.setCurrentText("Custom")
        finally:
            self._updating = False
        self._schedule_style_changed()

    def _on_debounced_control_changed(self, *_args: Any) -> None:
        if self._updating:
            return
        self._schedule_style_changed()

    def _schedule_style_changed(self) -> None:
        """Coalesce rapid text and spinbox edits via a single-shot event-loop timer."""
        self._config = self.get_config()
        try:
            self._style_debounce_timer.start(0)
        except RuntimeError:
            self._emit_style_changed()

    def flush_pending_style(self) -> None:
        """Immediately emit any pending debounced style changes."""
        if (
            getattr(self, "_style_debounce_timer", None) is not None
            and self._style_debounce_timer.isActive()
        ):
            self._style_debounce_timer.stop()
            self._emit_style_changed()

    def _on_control_changed(self, *_args: Any) -> None:
        if self._updating:
            return
        self._emit_style_changed()

    def _emit_style_changed(self) -> None:
        if (
            getattr(self, "_style_debounce_timer", None) is not None
            and self._style_debounce_timer.isActive()
        ):
            self._style_debounce_timer.stop()
        self._config = self.get_config()
        self.styleChanged.emit(self._config.copy())

    def get_config(self) -> PlotStyleConfig:
        """Read current UI control states into a new PlotStyleConfig instance."""
        if not self._updating:
            self._sync_panel_labels_from_edits()

        custom_labels: Dict[str, str] = {}
        for cat, row_info in self._category_rows.items():
            txt = row_info["line_edit"].text().strip()
            if txt and txt != cat:
                custom_labels[cat] = txt

        panel_labels_copy: Dict[str, Dict[str, str]] = {
            str(pk): dict(pv)
            for pk, pv in self._panel_labels.items()
            if isinstance(pv, dict) and pv
        }
        if len(self._panel_defaults) >= 2:
            top_title = ""
            top_xlabel = ""
            top_ylabel = ""
            top_legend_title = ""
        else:
            p0 = panel_labels_copy.get("0", {})
            top_title = str(p0.get("title", "") or "")
            top_xlabel = str(p0.get("xlabel", "") or "")
            top_ylabel = str(p0.get("ylabel", "") or "")
            top_legend_title = str(p0.get("legend_title", "") or "")

        rot_raw = int(self.spin_tick_rotation.value())
        tick_rotation: Optional[int] = None if rot_raw < 0 else rot_raw
        return PlotStyleConfig(
            theme=self.combo_theme.currentText(),  # type: ignore[arg-type]
            font_family=self.combo_font.currentText(),
            title_size=float(self.spin_title_size.value()),
            label_size=float(self.spin_label_size.value()),
            tick_size=float(self.spin_tick_size.value()),
            legend_size=float(self.spin_legend_size.value()),
            stat_size=float(self.spin_stat_size.value()),
            bold_title=self.chk_bold_title.isChecked(),
            bold_labels=self.chk_bold_labels.isChecked(),
            tick_rotation=tick_rotation,
            title=top_title,
            xlabel=top_xlabel,
            ylabel=top_ylabel,
            legend_title=top_legend_title,
            custom_labels=custom_labels,
            custom_colors=dict(self._config.custom_colors),
            panel_labels=panel_labels_copy,
            palette_name=self.combo_palette.currentText(),
            cmap_name=self.combo_cmap.currentText(),
            despine_top=self.chk_despine_top.isChecked(),
            despine_right=self.chk_despine_right.isChecked(),
            spine_linewidth=float(self.spin_spine_width.value()),
            grid_mode=self.combo_grid.currentText(),  # type: ignore[arg-type]
            grid_linestyle=self.combo_grid_style.currentText(),
            grid_alpha=float(self.spin_grid_alpha.value()),
            width_mm=float(self.spin_width_mm.value()),
            height_mm=float(self.spin_height_mm.value()),
            size_preset=self.combo_size_preset.currentText(),
            dpi=int(self.combo_dpi.currentText()),
            transparent=self.chk_transparent.isChecked(),
            show_stats_brackets=self.chk_show_stats_brackets.isChecked(),
            hide_ns=self.chk_hide_ns.isChecked(),
            p_display_mode=self.combo_p_mode.currentText(),  # type: ignore[arg-type]
        )

    def set_config(self, config: PlotStyleConfig, emit: bool = False) -> None:
        """Synchronize sidebar widgets from *config*."""
        cfg = config.copy()
        if cfg.theme in _LEGACY_THEME_ALIASES:
            cfg.theme = _LEGACY_THEME_ALIASES[cfg.theme]  # type: ignore[assignment]
        if cfg.palette_name in _LEGACY_PALETTE_ALIASES:
            cfg.palette_name = _LEGACY_PALETTE_ALIASES[cfg.palette_name]
        self._config = cfg
        self._updating = True
        try:
            self.combo_theme.setCurrentText(cfg.theme)
            self.combo_palette.setCurrentText(cfg.palette_name)
            was_cmap_blocked = self.combo_cmap.blockSignals(True)
            try:
                cmap_val = str(getattr(cfg, "cmap_name", "Auto") or "Auto")
                cmap_idx = self.combo_cmap.findText(cmap_val)
                self.combo_cmap.setCurrentIndex(cmap_idx if cmap_idx >= 0 else 0)
            finally:
                self.combo_cmap.blockSignals(was_cmap_blocked)
            self.combo_font.setCurrentText(cfg.font_family)
            self.spin_title_size.setValue(float(cfg.title_size))
            self.spin_label_size.setValue(float(cfg.label_size))
            self.spin_tick_size.setValue(float(cfg.tick_size))
            self.spin_legend_size.setValue(float(cfg.legend_size))
            self.spin_stat_size.setValue(float(cfg.stat_size))
            self.chk_bold_title.setChecked(bool(cfg.bold_title))
            self.chk_bold_labels.setChecked(bool(cfg.bold_labels))
            self.spin_tick_rotation.setValue(
                -1 if cfg.tick_rotation is None else int(cfg.tick_rotation)
            )
            if cfg.panel_labels:
                self._panel_labels = {
                    str(pk): {str(lk): str(lv) for lk, lv in pv.items() if str(lv or "").strip()}
                    for pk, pv in cfg.panel_labels.items()
                    if isinstance(pv, dict)
                }
                self._panel_labels = {pk: pv for pk, pv in self._panel_labels.items() if pv}
            else:
                legacy_map = {
                    k: str(v).strip()
                    for k, v in (
                        ("title", cfg.title),
                        ("xlabel", cfg.xlabel),
                        ("ylabel", cfg.ylabel),
                        ("legend_title", cfg.legend_title),
                    )
                    if str(v or "").strip()
                }
                self._panel_labels = {"0": legacy_map} if legacy_map else {}
            self._sync_label_edits_for_target(preserve_focused=False)
            self.chk_despine_top.setChecked(bool(cfg.despine_top))
            self.chk_despine_right.setChecked(bool(cfg.despine_right))
            self.spin_spine_width.setValue(float(cfg.spine_linewidth))
            self.combo_grid.setCurrentText(cfg.grid_mode)
            self.combo_grid_style.setCurrentText(cfg.grid_linestyle)
            self.spin_grid_alpha.setValue(float(cfg.grid_alpha))
            self.combo_size_preset.setCurrentText(cfg.size_preset)
            self.spin_width_mm.setValue(float(cfg.width_mm))
            self.spin_height_mm.setValue(float(cfg.height_mm))
            self.combo_dpi.setCurrentText(str(int(cfg.dpi)))
            self.chk_transparent.setChecked(bool(cfg.transparent))
            self.chk_show_stats_brackets.setChecked(bool(getattr(cfg, "show_stats_brackets", True)))
            self.chk_hide_ns.setChecked(bool(cfg.hide_ns))
            self.combo_p_mode.setCurrentText(cfg.p_display_mode)
            self._sync_category_widgets_from_config()
        finally:
            self._updating = False

        if emit:
            self._emit_style_changed()

    def set_categories(
        self,
        categories: Sequence[str],
        default_colors: Optional[Dict[str, str]] = None,
    ) -> None:
        """Populate per-category color swatch pickers and inline label editors."""
        self._categories = list(dict.fromkeys(str(c) for c in categories))
        self._default_colors = dict(default_colors or {})
        self._rebuild_category_rows()

    def _rebuild_category_rows(self) -> None:
        self._category_rows.clear()
        while self._cat_rows_layout.count():
            item = self._cat_rows_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

        if not self._categories:
            hint = QLabel("No categories detected for current plot.")
            style_section_header(hint, subtitle=True)
            self._cat_rows_layout.addWidget(hint)
            self.btn_reset_categories.setEnabled(False)
            return

        self.btn_reset_categories.setEnabled(True)
        palette = get_palette_colors(self.combo_palette.currentText(), len(self._categories))
        for idx, cat in enumerate(self._categories):
            row_widget = QWidget()
            row_widget.setObjectName("irisCardRow")
            row_widget.setStyleSheet("QWidget#irisCardRow { background-color: transparent; }")
            row_layout = QHBoxLayout(row_widget)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.setSpacing(6)

            base_color = self._default_colors.get(cat, palette[idx])
            active_color = self._config.custom_colors.get(cat, base_color)

            swatch = QPushButton()
            swatch.setFixedSize(24, 22)
            swatch.setToolTip(f"Pick color for {cat}")
            self._style_swatch_button(swatch, active_color)
            swatch.clicked.connect(lambda _checked=False, c=cat: self._pick_category_color(c))

            lbl_name = QLabel(cat)
            lbl_name.setMinimumWidth(65)
            lbl_name.setMaximumWidth(100)
            if lbl_name.fontMetrics().horizontalAdvance(str(cat)) > lbl_name.maximumWidth():
                lbl_name.setToolTip(cat)

            edit_lbl = QLineEdit()
            edit_lbl.setPlaceholderText(cat)
            if cat in self._config.custom_labels:
                edit_lbl.setText(self._config.custom_labels[cat])
            edit_lbl.textChanged.connect(self._on_debounced_control_changed)

            row_layout.addWidget(swatch)
            row_layout.addWidget(lbl_name)
            row_layout.addWidget(edit_lbl, 1)
            self._cat_rows_layout.addWidget(row_widget)
            self._category_rows[cat] = {
                "button": swatch,
                "line_edit": edit_lbl,
                "color": active_color,
            }

    def _refresh_category_swatches(self) -> None:
        if not self._categories:
            return
        palette = get_palette_colors(self.combo_palette.currentText(), len(self._categories))
        for idx, cat in enumerate(self._categories):
            row_info = self._category_rows.get(cat)
            if row_info is None:
                continue
            base_color = self._default_colors.get(cat, palette[idx])
            active_color = self._config.custom_colors.get(cat, base_color)
            row_info["color"] = active_color
            self._style_swatch_button(row_info["button"], active_color)

    def _sync_category_widgets_from_config(self) -> None:
        for cat, row_info in self._category_rows.items():
            edit = row_info["line_edit"]
            edit.setText(self._config.custom_labels.get(cat, ""))
        self._refresh_category_swatches()

    @staticmethod
    def _style_swatch_button(button: QPushButton, hex_color: str) -> None:
        button.setStyleSheet(
            f"background-color: {hex_color}; border: 1px solid {COLOR_MUTED}; border-radius: 3px;"
        )

    def _pick_category_color(self, category: str) -> None:
        row_info = self._category_rows.get(category)
        current_hex = row_info["color"] if row_info else "#3A6A9A"
        color = QColorDialog.getColor(
            QColor(current_hex),
            self,
            f"Select Color: {category}",
        )
        if color.isValid():
            self.set_category_color(category, color.name())

    def set_category_color(self, category: str, hex_color: str) -> None:
        """Programmatically set a custom color override for *category*."""
        self._config.custom_colors[category] = hex_color
        row_info = self._category_rows.get(category)
        if row_info is not None:
            row_info["color"] = hex_color
            self._style_swatch_button(row_info["button"], hex_color)
        if not self._updating:
            self._emit_style_changed()

    def set_category_label(self, category: str, label: str) -> None:
        """Programmatically set or clear an inline label override for *category*."""
        row_info = self._category_rows.get(category)
        if row_info is not None:
            row_info["line_edit"].setText(label)
            return
        if label.strip() and label.strip() != category:
            self._config.custom_labels[category] = label.strip()
        else:
            self._config.custom_labels.pop(category, None)
        if not self._updating:
            self._emit_style_changed()

    def _reset_category_overrides(self) -> None:
        self._config.custom_colors.clear()
        self._config.custom_labels.clear()
        self._updating = True
        try:
            for row_info in self._category_rows.values():
                row_info["line_edit"].clear()
            self._refresh_category_swatches()
        finally:
            self._updating = False
        self._emit_style_changed()


if NavigationToolbar is not None:

    class _SafeNavigationToolbar(NavigationToolbar):  # type: ignore[misc, valid-type]
        """NavigationToolbar2QT subclass guarding cursor readout against OverflowError."""

        def _mouse_event_to_message(self, event: Any) -> str:
            try:
                return str(super()._mouse_event_to_message(event) or "")
            except (OverflowError, ValueError, ZeroDivisionError, FloatingPointError):
                return ""

        def mouse_move(self, event: Any) -> None:
            try:
                super().mouse_move(event)
            except (OverflowError, ValueError, ZeroDivisionError, FloatingPointError):
                try:
                    self.set_message("")
                except Exception:
                    pass
else:
    _SafeNavigationToolbar = None  # type: ignore[assignment, misc]


def create_safe_navigation_toolbar(
    canvas: FigureCanvas,
    parent: QWidget,
    *,
    hide_save: bool = False,
) -> Optional[Any]:
    """Create a dark-styled NavigationToolbar guarded against Matplotlib cursor OverflowError."""
    if _SafeNavigationToolbar is None:
        return None
    toolbar = _SafeNavigationToolbar(canvas, parent)
    toolbar.setStyleSheet(
        "QToolBar { background-color: #1f232b; border: 1px solid #3c4352; "
        "spacing: 4px; padding: 2px; } "
        "QToolButton { background-color: transparent; border: 1px solid transparent; "
        "border-radius: 3px; padding: 3px; } "
        "QToolButton:hover { background-color: #3A6A9A; border: 1px solid #4B82B5; }"
    )
    if hide_save:
        save_act = getattr(toolbar, "_actions", {}).get("save_figure")
        if save_act is not None:
            save_act.setVisible(False)
        for act in toolbar.actions():
            txt = act.text().strip().lower()
            tip = act.toolTip().strip().lower()
            if txt == "save" or "save the figure" in tip:
                act.setVisible(False)
    return toolbar


def _create_studio_toolbar(canvas: FigureCanvas, parent: QWidget) -> Optional[Any]:
    """Create a safe Matplotlib NavigationToolbar with its native Save action hidden."""
    return create_safe_navigation_toolbar(canvas, parent, hide_save=True)


class PublicationPlotStudioDialog(QDialog):
    """Standalone publication figure studio window with sidebar and optional stats tab."""

    def __init__(
        self,
        plot_fn: Optional[Callable[[Figure, PlotStyleConfig], Any]] = None,
        *,
        summary_df: Optional[pd.DataFrame] = None,
        replicates_df: Optional[pd.DataFrame] = None,
        stats_df: Optional[pd.DataFrame] = None,
        categories: Optional[Sequence[str]] = None,
        config: Optional[PlotStyleConfig] = None,
        title: str = "IRIS Figure Studio",
        metadata: Optional[Dict[str, Any]] = None,
        extra_sheets: Optional[Dict[str, Optional[pd.DataFrame]]] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(1320, 840)
        self.setMinimumSize(900, 560)
        configure_independent_window(self)

        self.plot_fn = plot_fn
        self.summary_df = summary_df
        self.replicates_df = replicates_df
        self.stats_df = stats_df
        self.metadata = dict(metadata or {})
        self.extra_sheets: Dict[str, Optional[pd.DataFrame]] = dict(extra_sheets or {})
        self.config: PlotStyleConfig = config.copy() if config is not None else PlotStyleConfig()
        self._categories_explicit = categories is not None
        self._categories: List[str] = list(categories) if categories is not None else []
        self._stats_tab_added = False

        self.setStyleSheet(STUDIO_DARK_STYLESHEET)
        self._build_ui()
        self._populate_stats_table()
        self.render_plot()

    def _build_ui(self) -> None:
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(6)

        self.splitter = QSplitter(Qt.Horizontal)

        # Left/Center Pane: Figure Preview + Optional Statistics Table
        self.tabs = QTabWidget()
        configure_tab_widget(self.tabs)

        preview_tab = QWidget()
        preview_layout = QVBoxLayout(preview_tab)
        preview_layout.setContentsMargins(6, 6, 6, 6)
        preview_layout.setSpacing(4)

        self.figure = Figure(figsize=self.config.size_inches, dpi=100)
        canonical_theme = _LEGACY_THEME_ALIASES.get(self.config.theme, self.config.theme)
        preset = THEME_PRESETS.get(canonical_theme, THEME_PRESETS["IRIS Dark"])
        self.figure.patch.set_facecolor(preset["figure_facecolor"])

        self.canvas = FigureCanvas(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        self.toolbar = _create_studio_toolbar(self.canvas, preview_tab)
        if self.toolbar is not None:
            preview_layout.addWidget(self.toolbar)

        preview_layout.addWidget(self.canvas, 1)

        self.lbl_status = QLabel("")
        self.lbl_status.setStyleSheet("color: #9AA4B2; font-size: 11px; padding: 2px 4px;")
        preview_layout.addWidget(self.lbl_status)

        self.tabs.addTab(preview_tab, "Figure Preview")

        # Optional Statistics Table Tab
        self.stats_tab = QWidget()
        stats_layout = QVBoxLayout(self.stats_tab)
        stats_layout.setContentsMargins(6, 6, 6, 6)
        self.stats_table = QTableWidget(0, 0)
        self.stats_table.setAlternatingRowColors(True)
        self.stats_table.setEditTriggers(QTableWidget.NoEditTriggers)
        stats_layout.addWidget(self.stats_table)

        self.splitter.addWidget(self.tabs)

        # Right Pane: Style & Export Sidebar
        self.sidebar = PublicationStyleSidebar(
            config=self.config,
            categories=self._categories,
            parent=self,
        )
        self.sidebar.setMinimumWidth(310)
        self.sidebar.styleChanged.connect(self._on_style_changed)
        self.sidebar.copyClipboardRequested.connect(self.copy_to_clipboard)
        self.sidebar.exportFigureRequested.connect(self.export_figure)
        self.sidebar.exportSourceDataRequested.connect(self.export_source_data)

        self.splitter.addWidget(self.sidebar)
        self.splitter.setStretchFactor(0, 3)
        self.splitter.setStretchFactor(1, 1)

        main_layout.addWidget(self.splitter, 1)

    def _populate_stats_table(self) -> None:
        if self.stats_df is None:
            if self._stats_tab_added:
                idx = self.tabs.indexOf(self.stats_tab)
                if idx >= 0:
                    self.tabs.removeTab(idx)
                self._stats_tab_added = False
            return

        if not self._stats_tab_added:
            self.tabs.addTab(self.stats_tab, "Statistical Tests")
            self._stats_tab_added = True

        df = _prepare_export_dataframe(self.stats_df)
        self.stats_table.setRowCount(len(df))
        self.stats_table.setColumnCount(len(df.columns))
        self.stats_table.setHorizontalHeaderLabels([str(c) for c in df.columns])

        for r_idx, row_vals in enumerate(df.itertuples(index=False, name=None)):
            for c_idx, val in enumerate(row_vals):
                if isinstance(val, (float, np.floating)) and np.isfinite(float(val)):
                    text = f"{float(val):.4g}"
                else:
                    text = str(_sanitize_excel_value(val))
                self.stats_table.setItem(r_idx, c_idx, QTableWidgetItem(text))

        header = self.stats_table.horizontalHeader()
        resize_mode = (
            QHeaderView.Stretch if len(df.columns) <= 6 else QHeaderView.Interactive
        )
        header.setSectionResizeMode(resize_mode)

    def _on_style_changed(self, new_config: PlotStyleConfig) -> None:
        self.config = new_config.copy()
        self.render_plot()

    @staticmethod
    def _apply_axis_style(
        axis: matplotlib.axes.Axes,
        config: PlotStyleConfig,
        preset: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Apply figure studio styling (including heatmap colormaps) to a single Axes."""
        if preset is None:
            canonical_theme = _LEGACY_THEME_ALIASES.get(config.theme, config.theme)
            preset = THEME_PRESETS.get(canonical_theme, THEME_PRESETS["IRIS Dark"])
        _apply_axis_style(axis, config, preset)

    def _effective_sidebar_panel_labels(
        self, defaults: Sequence[Dict[str, str]]
    ) -> Dict[str, Dict[str, str]]:
        if self.config.panel_labels:
            return copy.deepcopy(self.config.panel_labels)
        if len(defaults) <= 1:
            legacy = {
                k: str(v).strip()
                for k, v in (
                    ("title", self.config.title),
                    ("xlabel", self.config.xlabel),
                    ("ylabel", self.config.ylabel),
                    ("legend_title", self.config.legend_title),
                )
                if str(v or "").strip()
            }
            if legacy:
                return {"0": legacy}
        return {}

    def render_plot(self) -> None:
        """Render or re-style the Matplotlib figure and update the Qt canvas."""
        if self.plot_fn is not None:
            self.figure.clear()
            render_cfg = self.config.copy()
            render_cfg.title = ""
            render_cfg.xlabel = ""
            render_cfg.ylabel = ""
            render_cfg.legend_title = ""
            render_cfg.panel_labels = {}
            styled_axes = self.plot_fn(self.figure, render_cfg)
            target_axes = styled_axes if styled_axes is not None else self.figure.axes
        else:
            target_axes = self.figure.axes

        defaults = _extract_figure_panel_defaults(self.figure, target_axes)
        suptitle_default = str(
            getattr(self.figure, "_iris_orig_suptitle", "")
            if getattr(self.figure, "_iris_studio_overrode_suptitle", False)
            else (self.figure.get_suptitle() or "")
        ).strip()

        apply_plot_style(self.figure, target_axes, self.config)
        self.sidebar.set_plot_panel_context(
            defaults,
            self._effective_sidebar_panel_labels(defaults),
            suptitle_default=suptitle_default,
        )

        if not self._categories_explicit and not self._categories and self.figure.axes:
            plot_axes = [
                a for a in _normalize_axes(self.figure, target_axes) if not _is_colorbar_axis(a)
            ]
            detect_axis = plot_axes[0] if plot_axes else self.figure.axes[0]
            detected = self._detect_categories_from_axes(detect_axis)
            if detected:
                self._categories = detected
                self.sidebar.set_categories(detected)

        _apply_safe_tight_layout(self.figure)

        self.canvas.draw_idle()
        status_parts = [
            f"{self.config.width_mm:.1f} x {self.config.height_mm:.1f} mm",
            f"{self.config.dpi} DPI",
            f"Theme: {self.config.theme}",
            f"Palette: {self.config.palette_name}",
        ]
        if getattr(self.config, "cmap_name", "Auto") != "Auto":
            status_parts.append(f"Cmap: {self.config.cmap_name}")
        self.lbl_status.setText(" | ".join(status_parts))

    @staticmethod
    def _detect_categories_from_axes(axis: matplotlib.axes.Axes) -> List[str]:
        leg = axis.get_legend()
        if leg is not None:
            labels = [
                str(getattr(t, "_iris_orig_text", t.get_text())).strip()
                for t in leg.get_texts()
            ]
            labels = [lbl for lbl in labels if lbl]
            if labels:
                return list(dict.fromkeys(labels))

        fmt = axis.xaxis.get_major_formatter()
        if isinstance(fmt, _CustomLabelFormatter):
            fmt = fmt.base_formatter
        if isinstance(fmt, mcategory.StrCategoryFormatter) and hasattr(fmt, "_units"):
            return [str(k) for k in fmt._units.keys()]
        return []

    def update_data(
        self,
        *,
        plot_fn: Optional[Callable[[Figure, PlotStyleConfig], Any]] = None,
        summary_df: Optional[pd.DataFrame] = None,
        replicates_df: Optional[pd.DataFrame] = None,
        stats_df: Optional[pd.DataFrame] = None,
        categories: Optional[Sequence[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        extra_sheets: Optional[Dict[str, Optional[pd.DataFrame]]] = None,
    ) -> None:
        """Update plot callback or Source Data tables and re-render."""
        if plot_fn is not None:
            self.plot_fn = plot_fn
        if summary_df is not None:
            self.summary_df = summary_df
        if replicates_df is not None:
            self.replicates_df = replicates_df
        if stats_df is not None:
            self.stats_df = stats_df
            self._populate_stats_table()
        if categories is not None:
            self._categories_explicit = True
            self._categories = list(categories)
            self.sidebar.set_categories(self._categories)
        if metadata is not None:
            self.metadata = dict(metadata)
        if extra_sheets is not None:
            self.extra_sheets = dict(extra_sheets)
        self.render_plot()

    def copy_to_clipboard(self) -> bool:
        """Copy the styled figure at configured DPI into the system clipboard."""
        self.sidebar.flush_pending_style()
        ok = copy_figure_to_clipboard(self.figure, config=self.config, dpi=self.config.dpi)
        if ok:
            self.lbl_status.setText(f"Copied figure to clipboard at {self.config.dpi} DPI.")
        else:
            self.lbl_status.setText("Clipboard unavailable in current headless environment.")
        return ok

    def export_figure_to_path(self, filepath: Union[str, Path]) -> Path:
        """Export the styled figure directly to *filepath* without prompting."""
        self.sidebar.flush_pending_style()
        out = export_publication_figure(self.figure, filepath, self.config)
        self.lbl_status.setText(f"Exported figure to {out.name}.")
        return out

    def export_figure(self) -> Optional[Path]:
        """Prompt for an output path and export the styled figure."""
        filepath, _ = QFileDialog.getSaveFileName(
            self,
            "Export Figure",
            "iris_figure.pdf",
            "Vector PDF (*.pdf);;Scalable Vector Graphics (*.svg);;"
            "Encapsulated PostScript (*.eps);;LZW TIFF (*.tiff *.tif);;PNG (*.png)",
        )
        if not filepath:
            return None
        try:
            out = self.export_figure_to_path(filepath)
            QMessageBox.information(self, "Export Complete", f"Figure saved to {out.name}.")
            return out
        except Exception as exc:
            QMessageBox.critical(self, "Export Failed", f"Could not export figure: {exc}")
            return None

    def export_source_data_to_path(self, filepath: Union[str, Path]) -> Path:
        """Export Source Data Excel workbook directly to *filepath*."""
        self.sidebar.flush_pending_style()
        summary = self.summary_df if self.summary_df is not None else pd.DataFrame()
        meta: Dict[str, Any] = dict(self.metadata)
        meta.update({f"style.{k}": v for k, v in self.config.to_dict().items()})
        out = export_source_data_excel(
            filepath,
            summary_df=summary,
            replicates_df=self.replicates_df,
            stats_df=self.stats_df,
            metadata=meta,
        )
        if self.extra_sheets:
            append_excel_sheets(out, self.extra_sheets)
        self.lbl_status.setText(f"Exported Source Data workbook to {out.name}.")
        return out

    def export_source_data(self) -> Optional[Path]:
        """Prompt for an Excel path and export Source Data."""
        filepath, _ = QFileDialog.getSaveFileName(
            self,
            "Export Source Data (Excel)",
            "iris_source_data.xlsx",
            "Excel Workbook (*.xlsx)",
        )
        if not filepath:
            return None
        try:
            out = self.export_source_data_to_path(filepath)
            QMessageBox.information(
                self, "Export Complete", f"Source Data workbook saved to {out.name}."
            )
            return out
        except Exception as exc:
            QMessageBox.critical(self, "Export Failed", f"Could not export Source Data: {exc}")
            return None


class TabbedPublicationStudioDialog(QDialog):
    """Reusable multi-tab Figure Studio window with live ``PublicationStyleSidebar``."""

    def __init__(
        self,
        title: str,
        *,
        categories: Optional[Sequence[str]] = None,
        config: Optional[PlotStyleConfig] = None,
        log_submodule: str = "Figure Studio",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(1320, 840)
        self.setMinimumSize(940, 580)
        configure_independent_window(self)
        self.setStyleSheet(STUDIO_DARK_STYLESHEET)

        self._log_submodule: str = log_submodule
        raw_cfg = config.copy() if config is not None else PlotStyleConfig()
        self._tab_panel_labels: Dict[int, Dict[str, Dict[str, str]]] = {}
        self._tab_panel_defaults: Dict[int, List[Dict[str, str]]] = {}
        if raw_cfg.panel_labels:
            self._tab_panel_labels[0] = copy.deepcopy(raw_cfg.panel_labels)
        raw_cfg.title = ""
        raw_cfg.xlabel = ""
        raw_cfg.ylabel = ""
        raw_cfg.legend_title = ""
        raw_cfg.panel_labels = {}
        self.config: PlotStyleConfig = raw_cfg
        self._categories: List[str] = list(categories or [])
        self._plot_tabs: Dict[int, Dict[str, Any]] = {}
        self._summary_df: pd.DataFrame = pd.DataFrame()
        self._replicates_df: Optional[pd.DataFrame] = None
        self._stats_df: Optional[pd.DataFrame] = None
        self._metadata: Dict[str, Any] = {}
        self._extra_excel_sheets: Dict[str, Optional[pd.DataFrame]] = {}

        self._build_shell()

    def _build_shell(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(6)

        self.splitter = QSplitter(Qt.Horizontal)
        self.tabs = QTabWidget()
        configure_tab_widget(self.tabs)
        self.tabs.currentChanged.connect(self._on_tab_changed)
        self.splitter.addWidget(self.tabs)

        self.sidebar = PublicationStyleSidebar(
            config=self.config,
            categories=self._categories,
            parent=self,
        )
        self.sidebar.setMinimumWidth(310)
        self.sidebar.styleChanged.connect(self._on_style_changed)
        self.sidebar.copyClipboardRequested.connect(self.copy_to_clipboard)
        self.sidebar.exportFigureRequested.connect(self.export_figure)
        self.sidebar.exportSourceDataRequested.connect(self.export_source_data)
        self.splitter.addWidget(self.sidebar)

        self.splitter.setStretchFactor(0, 3)
        self.splitter.setStretchFactor(1, 1)
        root.addWidget(self.splitter, 1)

        self.lbl_status = QLabel("")
        self.lbl_status.setStyleSheet("color: #9AA4B2; font-size: 11px; padding: 2px 4px;")
        root.addWidget(self.lbl_status)

    def add_plot_tab(
        self,
        title: str,
        render_fn: Callable[[Figure, PlotStyleConfig], Optional[Sequence[matplotlib.axes.Axes]]],
        header_widget: Optional[QWidget] = None,
    ) -> int:
        """Create a Matplotlib plot tab managed by the Figure Style Sidebar."""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)

        if header_widget is not None:
            layout.addWidget(header_widget)

        fig = Figure(figsize=self.config.size_inches, dpi=100)
        canonical_theme = _LEGACY_THEME_ALIASES.get(self.config.theme, self.config.theme)
        preset = THEME_PRESETS.get(canonical_theme, THEME_PRESETS["IRIS Dark"])
        fig.patch.set_facecolor(preset["figure_facecolor"])

        canvas = FigureCanvas(fig)
        canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        toolbar = _create_studio_toolbar(canvas, tab)
        if toolbar is not None:
            layout.addWidget(toolbar)

        layout.addWidget(canvas, 1)
        idx = self.tabs.addTab(tab, title)
        self._plot_tabs[idx] = {
            "figure": fig,
            "canvas": canvas,
            "render_fn": render_fn,
        }
        self._tab_panel_labels.setdefault(idx, {})
        self._tab_panel_defaults.setdefault(idx, [])
        return idx

    def add_table_tab(self, title: str, widget: QWidget) -> int:
        """Append a table/inspection tab to the studio window."""
        return self.tabs.addTab(widget, title)

    def set_export_payload(
        self,
        *,
        summary_df: pd.DataFrame,
        replicates_df: Optional[pd.DataFrame] = None,
        stats_df: Optional[pd.DataFrame] = None,
        metadata: Optional[Dict[str, Any]] = None,
        extra_sheets: Optional[Dict[str, Optional[pd.DataFrame]]] = None,
        categories: Optional[Sequence[str]] = None,
    ) -> None:
        """Update Source Data workbook tables and sidebar categories."""
        self._summary_df = summary_df
        self._replicates_df = replicates_df
        self._stats_df = stats_df
        self._metadata = dict(metadata or {})
        self._extra_excel_sheets = dict(extra_sheets or {})
        if categories is not None:
            self._categories = list(dict.fromkeys(str(c) for c in categories))
            self.sidebar.set_categories(self._categories)

    def active_figure(self) -> Figure:
        """Return the active tab's Matplotlib ``Figure`` (or first plot tab's figure)."""
        idx = self.tabs.currentIndex()
        if idx in self._plot_tabs:
            return self._plot_tabs[idx]["figure"]
        if self._plot_tabs:
            first_idx = min(self._plot_tabs.keys())
            return self._plot_tabs[first_idx]["figure"]
        return Figure()

    def _active_plot_tab_index(self) -> Optional[int]:
        idx = self.tabs.currentIndex()
        if idx in self._plot_tabs:
            return idx
        if self._plot_tabs:
            return min(self._plot_tabs.keys())
        return None

    def _effective_config_for_tab(self, idx: int) -> PlotStyleConfig:
        cfg = self.config.copy()
        cfg.title = ""
        cfg.xlabel = ""
        cfg.ylabel = ""
        cfg.legend_title = ""
        cfg.panel_labels = copy.deepcopy(self._tab_panel_labels.get(idx, {}))
        return cfg

    def _render_tab_index(self, idx: int) -> None:
        info = self._plot_tabs.get(idx)
        if info is None:
            return
        fig: Figure = info["figure"]
        canvas: FigureCanvas = info["canvas"]
        render_fn = info["render_fn"]

        effective_cfg = self._effective_config_for_tab(idx)
        render_cfg = effective_cfg.copy()
        render_cfg.title = ""
        render_cfg.xlabel = ""
        render_cfg.ylabel = ""
        render_cfg.legend_title = ""
        render_cfg.panel_labels = {}

        fig.clear()
        styled_axes = render_fn(fig, render_cfg)
        target_axes = styled_axes if styled_axes is not None else fig.axes

        defaults = _extract_figure_panel_defaults(fig, target_axes)
        self._tab_panel_defaults[idx] = defaults
        suptitle_default = str(
            getattr(fig, "_iris_orig_suptitle", "")
            if getattr(fig, "_iris_studio_overrode_suptitle", False)
            else (fig.get_suptitle() or "")
        ).strip()

        apply_plot_style(fig, target_axes, effective_cfg)

        if idx == self.tabs.currentIndex():
            self.sidebar.set_plot_panel_context(
                defaults,
                self._tab_panel_labels.get(idx, {}),
                suptitle_default=suptitle_default,
            )

        _apply_safe_tight_layout(fig)
        canvas.draw_idle()

    def render_all_tabs(self) -> None:
        """Re-render all figure tabs with the current ``PlotStyleConfig``."""
        for idx in sorted(self._plot_tabs.keys()):
            self._render_tab_index(idx)
        self.lbl_status.setText(
            f"{self.config.width_mm:.1f} x {self.config.height_mm:.1f} mm | "
            f"{self.config.dpi} DPI | Theme: {self.config.theme} | "
            f"Palette: {self.config.palette_name}"
        )

    def _on_tab_changed(self, idx: int) -> None:
        if idx in self._plot_tabs:
            self._render_tab_index(idx)

    def _on_style_changed(self, new_config: PlotStyleConfig) -> None:
        active_idx = self._active_plot_tab_index()
        if active_idx is not None:
            self._tab_panel_labels[active_idx] = copy.deepcopy(new_config.panel_labels)
        base = new_config.copy()
        base.title = ""
        base.xlabel = ""
        base.ylabel = ""
        base.legend_title = ""
        base.panel_labels = {}
        self.config = base
        self.render_all_tabs()

    def copy_to_clipboard(self) -> bool:
        """Copy the active styled figure to the system clipboard."""
        self.sidebar.flush_pending_style()
        active_idx = self._active_plot_tab_index()
        eff_cfg = self._effective_config_for_tab(active_idx) if active_idx is not None else self.config
        ok = copy_figure_to_clipboard(
            self.active_figure(),
            config=eff_cfg,
            dpi=eff_cfg.dpi,
        )
        if ok:
            self.lbl_status.setText(f"Copied figure to clipboard at {eff_cfg.dpi} DPI.")
        else:
            self.lbl_status.setText("Clipboard unavailable in headless environment.")
        return ok

    def export_figure_to_path(self, filepath: Union[str, Path]) -> Path:
        """Export the active styled figure directly to *filepath*."""
        self.sidebar.flush_pending_style()
        active_idx = self._active_plot_tab_index()
        eff_cfg = self._effective_config_for_tab(active_idx) if active_idx is not None else self.config
        out = export_publication_figure(self.active_figure(), filepath, eff_cfg)
        self.lbl_status.setText(f"Exported figure to {out.name}.")
        iris_log("IRIS-Analyzer", self._log_submodule, f"Exported figure to {out}.", flush=True)
        return out

    def export_figure(self) -> Optional[Path]:
        """Prompt user for a path and export the active styled figure."""
        filepath, _ = QFileDialog.getSaveFileName(
            self,
            "Export Figure",
            "iris_figure.pdf",
            "Vector PDF (*.pdf);;Scalable Vector Graphics (*.svg);;"
            "Encapsulated PostScript (*.eps);;LZW TIFF (*.tiff *.tif);;PNG (*.png)",
        )
        if not filepath:
            return None
        try:
            out = self.export_figure_to_path(filepath)
            QMessageBox.information(self, "Export Complete", f"Figure saved to {out.name}.")
            return out
        except Exception as exc:
            QMessageBox.critical(self, "Export Failed", f"Could not export figure: {exc}")
            return None

    def export_source_data_to_path(self, filepath: Union[str, Path]) -> Path:
        """Export multi-sheet Source Data workbook directly to *filepath*."""
        self.sidebar.flush_pending_style()
        active_idx = self._active_plot_tab_index()
        eff_cfg = self._effective_config_for_tab(active_idx) if active_idx is not None else self.config
        meta = dict(self._metadata)
        meta.update({f"style.{k}": v for k, v in eff_cfg.to_dict().items()})
        out = export_source_data_excel(
            filepath,
            summary_df=self._summary_df,
            replicates_df=self._replicates_df,
            stats_df=self._stats_df,
            metadata=meta,
            include_empty_sheets=True,
        )
        append_excel_sheets(out, self._extra_excel_sheets)
        self.lbl_status.setText(f"Exported Source Data workbook to {out.name}.")
        iris_log(
            "IRIS-Analyzer",
            self._log_submodule,
            f"Exported source data workbook to {out}.",
            flush=True,
        )
        return out

    def export_source_data(self) -> Optional[Path]:
        """Prompt user for a path and export Source Data Excel workbook."""
        filepath, _ = QFileDialog.getSaveFileName(
            self,
            "Export Source Data (.xlsx)",
            "iris_source_data.xlsx",
            "Excel Workbook (*.xlsx)",
        )
        if not filepath:
            return None
        try:
            out = self.export_source_data_to_path(filepath)
            QMessageBox.information(
                self,
                "Export Complete",
                f"Source Data workbook saved to {out.name}.",
            )
            return out
        except Exception as exc:
            QMessageBox.critical(self, "Export Failed", f"Could not export Source Data: {exc}")
            return None

    def closeEvent(self, event: Any) -> None:
        """Clear matplotlib figures cleanly on close."""
        for info in self._plot_tabs.values():
            info["figure"].clear()
        super().closeEvent(event)


FigureStudioDialog = PublicationPlotStudioDialog
FigureStyleSidebar = PublicationStyleSidebar


__all__ = [
    "DPI_OPTIONS",
    "FONT_FAMILIES",
    "FigureStudioDialog",
    "FigureStyleSidebar",
    "GRID_LINESTYLES",
    "GRID_MODES",
    "HEATMAP_COLORMAPS",
    "P_DISPLAY_MODES",
    "PlotStyleConfig",
    "PublicationPlotStudioDialog",
    "PublicationStyleSidebar",
    "SCIENTIFIC_PALETTES",
    "SIZE_PRESETS",
    "STUDIO_DARK_STYLESHEET",
    "THEME_PRESETS",
    "TabbedPublicationStudioDialog",
    "append_excel_sheets",
    "apply_plot_style",
    "copy_figure_to_clipboard",
    "create_safe_navigation_toolbar",
    "draw_significance_brackets",
    "export_publication_figure",
    "export_source_data_excel",
    "format_significance_label",
    "get_palette_colors",
    "populate_table_widget",
    "render_figure_to_png_bytes",
    "resolve_category_colors",
]
