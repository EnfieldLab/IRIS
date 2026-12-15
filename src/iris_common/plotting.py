"""Qt-free publication figure presets, typography, spine, and export helpers.

- ``PUBLICATION_PRESETS``: shared figure/axes color, spine, grid, and typography themes
- ``apply_axis_spines`` & ``apply_publication_preset``: headless/GUI-agnostic Matplotlib figure styling
- ``build_publication_rc_params`` & ``save_publication_figure``: vector TrueType font embedding and multi-format export
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import matplotlib
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

DEFAULT_DPI_OPTIONS: Tuple[int, ...] = (150, 300, 600, 1200)
DEFAULT_FONT_FAMILIES: Tuple[str, ...] = (
    "Arial",
    "Helvetica",
    "DejaVu Sans",
    "Times New Roman",
)
SUPPORTED_FIGURE_FORMATS: Tuple[str, ...] = ("pdf", "png", "svg", "tiff", "eps")

FIGURE_SIZE_PRESETS: Dict[str, Optional[Tuple[float, float]]] = {
    "Single Column (89 mm)": (89.0, 70.0),
    "1.5 Column (136 mm)": (136.0, 95.0),
    "Double Column (183 mm)": (183.0, 120.0),
    "Full Page (183 x 247 mm)": (183.0, 247.0),
    "Custom": None,
}

DEFAULT_CATEGORICAL_PALETTE: Tuple[str, ...] = (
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
)

LEGACY_PRESET_ALIASES: Dict[str, str] = {
    "Publication White (Nature)": "Classic White",
    "Nature": "Classic White",
    "Science": "Classic White",
    "Cell Press Boxed": "Boxed White",
    "Cell": "Boxed White",
    "Lancet": "Minimal Grid",
}

PUBLICATION_PRESETS: Dict[str, Dict[str, Any]] = {
    "IRIS Dark": {
        "figure_facecolor": "#14161d",
        "axes_facecolor": "#14161d",
        "text_color": "#E0E0E0",
        "tick_color": "#D0D4DE",
        "spine_color": "#4A5162",
        "edge_color": "#FFFFFF",
        "grid_color": "#2E3442",
        "legend_facecolor": "#1f232b",
        "legend_edgecolor": "#4A5162",
        "bracket_color": "#E0E0E0",
        "despine_top": True,
        "despine_right": True,
        "spine_linewidth": 1.0,
        "grid_mode": "None",
        "grid_linestyle": "--",
        "grid_alpha": 0.45,
        "font_family": "Arial",
        "tick_labelsize": 9.0,
        "is_dark": True,
    },
    "Classic White": {
        "figure_facecolor": "#FFFFFF",
        "axes_facecolor": "#FFFFFF",
        "text_color": "#000000",
        "tick_color": "#000000",
        "spine_color": "#000000",
        "edge_color": "#111111",
        "grid_color": "#CCCCCC",
        "legend_facecolor": "#FFFFFF",
        "legend_edgecolor": "none",
        "bracket_color": "#000000",
        "despine_top": True,
        "despine_right": True,
        "spine_linewidth": 0.8,
        "grid_mode": "None",
        "grid_linestyle": ":",
        "grid_alpha": 0.5,
        "font_family": "Arial",
        "tick_labelsize": 9.0,
        "is_dark": False,
    },
    "Boxed White": {
        "figure_facecolor": "#FFFFFF",
        "axes_facecolor": "#FFFFFF",
        "text_color": "#111111",
        "tick_color": "#111111",
        "spine_color": "#000000",
        "edge_color": "#111111",
        "grid_color": "#DDDDDD",
        "legend_facecolor": "#FFFFFF",
        "legend_edgecolor": "#888888",
        "bracket_color": "#000000",
        "despine_top": False,
        "despine_right": False,
        "spine_linewidth": 1.0,
        "grid_mode": "None",
        "grid_linestyle": "-",
        "grid_alpha": 0.35,
        "font_family": "Arial",
        "tick_labelsize": 9.0,
        "is_dark": False,
    },
    "Minimal Grid": {
        "figure_facecolor": "#FFFFFF",
        "axes_facecolor": "#FAFAFA",
        "text_color": "#1F2430",
        "tick_color": "#2A303D",
        "spine_color": "#9AA3B2",
        "edge_color": "#1F2430",
        "grid_color": "#E2E6EE",
        "legend_facecolor": "#FFFFFF",
        "legend_edgecolor": "#D4DAE4",
        "bracket_color": "#1F2430",
        "despine_top": True,
        "despine_right": True,
        "spine_linewidth": 0.75,
        "grid_mode": "None",
        "grid_linestyle": "-",
        "grid_alpha": 0.7,
        "font_family": "DejaVu Sans",
        "tick_labelsize": 9.0,
        "is_dark": False,
    },
}


def mm_to_inches(width_mm: float, height_mm: float) -> Tuple[float, float]:
    """Convert figure dimensions in millimeters to inches."""
    return (float(width_mm) / 25.4, float(height_mm) / 25.4)


def resolve_publication_preset(
    preset: Union[str, Dict[str, Any], None] = None,
    **overrides: Any,
) -> Dict[str, Any]:
    """Resolve a preset name, alias, or custom dict into a concrete preset dict."""
    if isinstance(preset, dict):
        base = copy.deepcopy(PUBLICATION_PRESETS["Classic White"])
        base.update(preset)
    else:
        key = str(preset) if preset is not None else "Classic White"
        key = LEGACY_PRESET_ALIASES.get(key, key)
        base = copy.deepcopy(PUBLICATION_PRESETS.get(key, PUBLICATION_PRESETS["Classic White"]))
    for k, v in overrides.items():
        if v is not None:
            base[k] = v
    return base


def build_publication_rc_params(
    *,
    font_family: Optional[str] = None,
    dpi: Optional[int] = None,
    font_size: Optional[float] = None,
) -> Dict[str, Any]:
    """Return TrueType-safe Matplotlib rcParams for headless/journal export."""
    preferred = [str(font_family)] if font_family else []
    fallback = [f for f in DEFAULT_FONT_FAMILIES if f not in preferred]
    rc: Dict[str, Any] = {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "font.family": "sans-serif",
        "font.sans-serif": preferred + fallback,
    }
    if dpi is not None and int(dpi) > 0:
        rc["figure.dpi"] = int(dpi)
        rc["savefig.dpi"] = int(dpi)
    if font_size is not None and float(font_size) > 0:
        rc["font.size"] = float(font_size)
    return rc


def apply_axis_spines(
    ax: Any,
    *,
    despine_top: bool = True,
    despine_right: bool = True,
    spine_color: str = "#000000",
    spine_linewidth: float = 0.8,
) -> None:
    """Configure spine visibility, stroke color, and linewidth on *ax*."""
    if "top" in ax.spines:
        ax.spines["top"].set_visible(not bool(despine_top))
    if "right" in ax.spines:
        ax.spines["right"].set_visible(not bool(despine_right))
    for sp_name in ("bottom", "left", "top", "right"):
        if sp_name in ax.spines:
            ax.spines[sp_name].set_color(spine_color)
            ax.spines[sp_name].set_linewidth(float(spine_linewidth))


def apply_publication_preset(
    fig: Figure,
    preset: Union[str, Dict[str, Any], None] = "Classic White",
    *,
    width_mm: Optional[float] = None,
    height_mm: Optional[float] = None,
    dpi: Optional[int] = None,
    spine_linewidth: Optional[float] = None,
    tick_labelsize: Optional[float] = None,
    tight_layout: bool = False,
) -> Dict[str, Any]:
    """Apply a Qt-free publication styling preset to *fig* and its axes."""
    cfg = resolve_publication_preset(
        preset,
        spine_linewidth=spine_linewidth,
        tick_labelsize=tick_labelsize,
    )
    fig.patch.set_facecolor(cfg["figure_facecolor"])

    lw = float(cfg.get("spine_linewidth", 0.8))
    despine_top = bool(cfg.get("despine_top", True))
    despine_right = bool(cfg.get("despine_right", True))
    tick_sz = float(cfg.get("tick_labelsize", 9.0))

    for ax in fig.axes:
        is_cbar = (
            getattr(ax, "_colorbar", None) is not None
            or str(ax.get_label()) == "<colorbar>"
        )
        if not is_cbar:
            ax.set_facecolor(cfg["axes_facecolor"])
            apply_axis_spines(
                ax,
                despine_top=despine_top,
                despine_right=despine_right,
                spine_color=cfg["spine_color"],
                spine_linewidth=lw,
            )
            ax.title.set_color(cfg["text_color"])
            ax.xaxis.label.set_color(cfg["text_color"])
            ax.yaxis.label.set_color(cfg["text_color"])
        ax.tick_params(colors=cfg["tick_color"], labelsize=tick_sz)
        for lbl in ax.get_xticklabels() + ax.get_yticklabels():
            lbl.set_color(cfg["tick_color"])
        leg = ax.get_legend()
        if leg is not None:
            for txt in leg.get_texts():
                txt.set_color(cfg["text_color"])
            frame = leg.get_frame()
            frame.set_facecolor(cfg.get("legend_facecolor", cfg["axes_facecolor"]))
            frame.set_edgecolor(cfg.get("legend_edgecolor", cfg["spine_color"]))

    if width_mm is not None and height_mm is not None:
        w_in, h_in = mm_to_inches(width_mm, height_mm)
        fig.set_size_inches(w_in, h_in)
    if dpi is not None and int(dpi) > 0:
        fig.set_dpi(int(dpi))
    if tight_layout:
        try:
            fig.tight_layout()
        except Exception:
            pass
    return cfg


def save_publication_figure(
    fig: Figure,
    stem_path: Union[str, Path],
    *,
    formats: Iterable[str] = ("png",),
    dpi: int = 300,
    preset: Union[str, Dict[str, Any], None] = None,
    width_mm: Optional[float] = None,
    height_mm: Optional[float] = None,
    font_family: Optional[str] = None,
) -> List[Path]:
    """Style (when *preset* given) and export *fig* across *formats* using Agg."""
    if preset is not None or width_mm is not None or height_mm is not None:
        apply_publication_preset(
            fig,
            preset,
            width_mm=width_mm,
            height_mm=height_mm,
            dpi=dpi,
            tight_layout=True,
        )
    else:
        fig.set_dpi(int(dpi))

    FigureCanvasAgg(fig)
    stem = Path(stem_path)
    stem.parent.mkdir(parents=True, exist_ok=True)
    rc_params = build_publication_rc_params(font_family=font_family, dpi=dpi)
    written: List[Path] = []
    with matplotlib.rc_context(rc_params):
        for raw_fmt in formats:
            fmt = str(raw_fmt).lower().lstrip(".")
            out_path = stem.with_suffix(f".{fmt}")
            save_kwargs: Dict[str, Any] = {
                "format": fmt,
                "dpi": int(dpi),
                "bbox_inches": "tight",
                "pad_inches": 0.06,
                "facecolor": fig.get_facecolor(),
            }
            if fmt == "tiff":
                save_kwargs["pil_kwargs"] = {"compression": "tiff_lzw"}
            try:
                fig.savefig(str(out_path), **save_kwargs)
            except TypeError:
                save_kwargs.pop("pil_kwargs", None)
                fig.savefig(str(out_path), **save_kwargs)
            written.append(out_path)
    return written


__all__ = [
    "DEFAULT_CATEGORICAL_PALETTE",
    "DEFAULT_DPI_OPTIONS",
    "DEFAULT_FONT_FAMILIES",
    "FIGURE_SIZE_PRESETS",
    "LEGACY_PRESET_ALIASES",
    "PUBLICATION_PRESETS",
    "SUPPORTED_FIGURE_FORMATS",
    "apply_axis_spines",
    "apply_publication_preset",
    "build_publication_rc_params",
    "mm_to_inches",
    "resolve_publication_preset",
    "save_publication_figure",
]
