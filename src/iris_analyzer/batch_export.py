"""Headless spatial batch processing, multi-format report, and figure export engine.

- ``EXPORT_MODES``: ``('results_only', 'figures_only', 'both')`` defaulting to ``'results_only'``
- ``SpatialBatchExportConfig`` & ``SpatialBatchExportResult``: batch pipeline configuration and outputs
- ``run_spatial_batch_export``: executes density, proportions, interactions (COZI/classical/NND/co-occurrence),
  and cellular neighborhoods (Moving Window / COZI / Spatial-LDA), enriches DataFrame and sparse-safe
  AnnData (``.h5ad``), and exports Excel, CSV tables, JSON manifest, and pure-Matplotlib vector/raster figures
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import matplotlib
import matplotlib.colors as mcolors
import numpy as np
import openpyxl
import pandas as pd
from matplotlib.figure import Figure
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from iris_analyzer.density import (
    DensityResult,
    aggregate_sample_densities_by_type,
    compute_cell_density,
)
from iris_analyzer.graph import (
    _assign_obs_column_safe,
    _coerce_analyzer_df,
    _detect_pre_coercion_coord_unit,
    _extract_input_iris_attrs,
    _is_anndata_obj,
    _is_canonical_xy_in_um,
    _sanitize_df_for_h5ad_safe,
    _sanitize_uns_value,
    _sync_or_build_anndata,
)
from iris_analyzer.interactions import (
    InteractionResult,
    NearestNeighborDistanceResult,
    compute_nearest_neighbor_distances,
    compute_spatial_co_occurrence,
    run_pairwise_interactions,
)
from iris_analyzer.neighborhoods import (
    MovingWindowCNResult,
    SpatialLDAResult,
    compute_cn_cohort_stats,
    run_cozi_neighborhood_cn,
    run_moving_window_cn,
    run_spatial_lda,
)
from iris_analyzer.proportion import (
    ProportionResult,
    aggregate_sample_proportion_rows,
    compute_cell_proportions,
    compute_local_shannon_diversity,
)
from iris_common.engine.statistics import infer_sample_group_map
from iris_common.plotting import (
    DEFAULT_CATEGORICAL_PALETTE,
    PUBLICATION_PRESETS,
    SUPPORTED_FIGURE_FORMATS,
    resolve_publication_preset,
    save_publication_figure,
)
from iris_common.schema import (
    COL_SAMPLE,
    _normalize_coordinate_unit_arg,
    ensure_canonical_dataframe,
    find_sample_column,
)

EXPORT_MODES: Tuple[str, ...] = ("results_only", "figures_only", "both")
VALID_MODULES: Tuple[str, ...] = ("density", "proportions", "interactions", "neighborhoods")
HEADLESS_THEME_PRESETS: Dict[str, Dict[str, Any]] = PUBLICATION_PRESETS

_ILLEGAL_XLSX_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


@dataclass
class SpatialBatchExportConfig:
    """Configuration for headless spatial batch analysis and multi-format export."""

    output_dir: Union[str, Path] = "iris_spatial_export"
    export_mode: str = "results_only"
    modules: Optional[Sequence[str]] = None
    run_density: bool = True
    run_proportions: bool = True
    run_interactions: bool = True
    run_neighborhoods: bool = True

    cell_type_col: str = "cell_type"
    sample_col: Optional[str] = None
    donor_col: Optional[str] = None
    group_col: Optional[str] = None
    scale_factor: float = 1.0
    scale_calibrated: Optional[bool] = None
    coordinate_units: str = "auto"
    group_map: Optional[Dict[str, str]] = None
    stat_test: str = "mann_whitney"
    p_adjust: str = "fdr_bh"

    celltype_col: Optional[str] = None
    microns_per_pixel: Optional[float] = None
    pixel_size_um: Optional[float] = None
    seed: Optional[int] = None
    correction: Optional[str] = None

    density_unit: str = "mm2"
    alpha_ratio: float = 0.3
    area_mode: str = "auto_concave_hull"
    rois: Optional[Sequence[Any]] = None
    fallback_unmatched_rois: bool = True
    image_shapes: Optional[Dict[str, Tuple[int, int]]] = None

    proportion_mode: str = "total"
    parent_subset: Optional[Sequence[str]] = None
    pseudocount: float = 1e-4
    include_unassigned: bool = False
    local_shannon_k: int = 15

    interaction_method: str = "cozi"
    graph_mode: str = "delaunay"
    graph_hop: int = 1
    graph_exact_ring: bool = True
    graph_k: int = 10
    k_neighbors: Optional[int] = None
    radius_um: float = 50.0
    max_edge_um: Optional[float] = None
    n_permutations: int = 200
    fdr_threshold: float = 0.05
    z_threshold: float = 1.96
    compute_nnd: bool = True
    compute_co_occurrence: bool = True
    co_occurrence_reference_type: Optional[str] = None
    co_occurrence_n_splits: int = 8

    cn_method: str = "moving_window"
    cn_window_mode: str = "knn"
    cn_k: int = 15
    cn_radius_um: float = 50.0
    cn_n_niches: int = 8
    cn_cluster_method: str = "kmeans"
    cn_leiden_resolution: float = 1.0
    cn_coordination_method: str = "cozi"
    cn_include_self: bool = True
    lda_n_topics: int = 6
    lda_difference_penalty: float = 0.25
    lda_n_iters: Optional[int] = None
    lda_max_iters: int = 35

    figure_formats: Sequence[str] = ("pdf", "png", "svg")
    figure_theme: str = "Classic White"
    figure_dpi: int = 300
    figure_width_mm: float = 183.0
    figure_height_mm: float = 120.0
    dataset_name: str = "iris_cohort"
    random_state: int = 42
    export_xlsx: bool = True
    export_csv: bool = True
    export_h5ad: bool = True
    _explicit_uncalibrated: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        self.output_dir = Path(self.output_dir)
        if self.celltype_col is not None and self.cell_type_col == "cell_type":
            self.cell_type_col = str(self.celltype_col)
        self.coordinate_units = _normalize_coordinate_unit_arg(self.coordinate_units)
        if self.microns_per_pixel is not None:
            if float(self.scale_factor) == 1.0:
                self.scale_factor = float(self.microns_per_pixel)
            self.scale_calibrated = True
        elif self.pixel_size_um is not None:
            if float(self.scale_factor) == 1.0:
                self.scale_factor = float(self.pixel_size_um)
            self.scale_calibrated = True
        elif self.scale_calibrated is None:
            self.scale_calibrated = float(self.scale_factor) != 1.0 or self.coordinate_units == "um"
        else:
            # Explicit False (UI pixel mode) must win over any stored OME scale_factor.
            self._explicit_uncalibrated = not bool(self.scale_calibrated)
            self.scale_calibrated = bool(self.scale_calibrated)
        if self.seed is not None:
            self.random_state = int(self.seed)
        if self.correction is not None:
            self.p_adjust = str(self.correction)
        resolved_theme = resolve_publication_preset(self.figure_theme)
        if self.figure_theme not in PUBLICATION_PRESETS:
            from iris_common.plotting import LEGACY_PRESET_ALIASES

            if self.figure_theme in LEGACY_PRESET_ALIASES:
                self.figure_theme = LEGACY_PRESET_ALIASES[self.figure_theme]
        _ = resolved_theme
        if self.k_neighbors is not None:
            self.graph_k = int(self.k_neighbors)
        else:
            self.k_neighbors = int(self.graph_k)
        mode_norm = str(self.export_mode).strip().lower()
        if mode_norm not in EXPORT_MODES:
            raise ValueError(
                f"Unsupported export_mode {self.export_mode!r}. Expected one of {EXPORT_MODES}."
            )
        self.export_mode = mode_norm

        if self.modules is not None:
            requested = [str(m).strip().lower() for m in self.modules if str(m).strip()]
            invalid = [m for m in requested if m not in VALID_MODULES]
            if invalid:
                raise ValueError(
                    f"Unsupported module(s) {invalid!r}. Expected subset of {VALID_MODULES}."
                )
            req_set = set(requested)
            self.run_density = "density" in req_set
            self.run_proportions = "proportions" in req_set
            self.run_interactions = "interactions" in req_set
            self.run_neighborhoods = "neighborhoods" in req_set

        clean_fmts: List[str] = []
        for fmt in self.figure_formats:
            norm_fmt = str(fmt).strip().lower().lstrip(".")
            if norm_fmt in SUPPORTED_FIGURE_FORMATS and norm_fmt not in clean_fmts:
                clean_fmts.append(norm_fmt)
        self.figure_formats = tuple(clean_fmts) if clean_fmts else ("pdf", "png", "svg")

    @property
    def selected_modules(self) -> Tuple[str, ...]:
        """Return ordered tuple of enabled spatial analysis module names."""
        out: List[str] = []
        if self.run_density:
            out.append("density")
        if self.run_proportions:
            out.append("proportions")
        if self.run_interactions:
            out.append("interactions")
        if self.run_neighborhoods:
            out.append("neighborhoods")
        return tuple(out)


@dataclass
class SpatialBatchExportResult:
    """Outputs and written file paths produced by ``run_spatial_batch_export``."""

    output_dir: Path
    export_mode: str
    density_result: Optional[DensityResult] = None
    proportion_result: Optional[ProportionResult] = None
    interaction_result: Optional[InteractionResult] = None
    nnd_result: Optional[NearestNeighborDistanceResult] = None
    co_occurrence_df: Optional[pd.DataFrame] = None
    neighborhood_result: Optional[Union[MovingWindowCNResult, SpatialLDAResult]] = None
    enriched_df: Optional[pd.DataFrame] = None
    adata: Optional[Any] = None
    report_xlsx_path: Optional[Path] = None
    manifest_path: Optional[Path] = None
    written_tables: List[Path] = field(default_factory=list)
    written_figures: List[Path] = field(default_factory=list)
    written_single_cell: List[Path] = field(default_factory=list)
    errors: Dict[str, str] = field(default_factory=dict)


def _emit_progress(
    callback: Optional[Callable[..., None]],
    fraction: float,
    message: str,
) -> None:
    """Safely invoke *progress_callback* with ``(fraction, message)``."""
    if callback is None:
        return
    try:
        callback(float(np.clip(fraction, 0.0, 1.0)), str(message))
    except TypeError:
        try:
            callback(str(message))
        except Exception:
            pass


def _resolve_palette(n: int) -> List[str]:
    """Return *n* categorical hex colors using canonical palette when available."""
    try:
        from iris_common.schema import CANONICAL_CELLTYPE_PALETTE

        base = list(CANONICAL_CELLTYPE_PALETTE)
    except ImportError:
        base = list(DEFAULT_CATEGORICAL_PALETTE)
    if n <= 0:
        return []
    return [base[i % len(base)] for i in range(n)]


def _sanitize_excel_value(val: Any) -> Any:
    """Convert scalar values cleanly for openpyxl worksheet cells."""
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
        text = json.dumps(_sanitize_uns_value(val), default=str)
    else:
        text = str(val)
    return _ILLEGAL_XLSX_RE.sub("", text)


def _prepare_sheet_df(df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Preserve non-RangeIndex row labels as an explicit first column for export."""
    if df is None:
        return pd.DataFrame()
    out = df.copy()
    if not isinstance(out.index, pd.RangeIndex) or out.index.name is not None:
        idx_name = str(out.index.name) if out.index.name is not None else "Category"
        if idx_name not in out.columns:
            out = out.reset_index().rename(columns={"index": idx_name})
    return out


def _write_xlsx_sheet(
    wb: openpyxl.Workbook,
    sheet_name: str,
    df: Optional[pd.DataFrame],
    empty_note: str,
    *,
    first_sheet: bool = False,
) -> None:
    """Write a styled DataFrame sheet into an openpyxl Workbook."""
    clean_name = _ILLEGAL_XLSX_RE.sub("", str(sheet_name))[:31] or "Sheet"
    if first_sheet:
        ws = wb.active
        ws.title = clean_name
    else:
        ws = wb.create_sheet(clean_name)

    header_fill = PatternFill(start_color="E8EEF5", end_color="E8EEF5", fill_type="solid")
    header_font = Font(name="Calibri", size=11, bold=True, color="111111")
    body_font = Font(name="Calibri", size=10, color="111111")
    thin_side = Side(style="thin", color="444444")
    header_border = Border(bottom=thin_side)

    clean_df = _prepare_sheet_df(df)
    if clean_df.empty and len(clean_df.columns) == 0:
        ws.append(["Status"])
        ws.append([empty_note])
        ws["A1"].font = header_font
        ws["A1"].fill = header_fill
        ws["A1"].border = header_border
        ws["A2"].font = body_font
        ws.column_dimensions["A"].width = max(24.0, float(len(empty_note) + 4))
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


def _write_csv(df: Optional[pd.DataFrame], path: Path) -> Optional[Path]:
    """Write *df* to CSV cleanly, creating parent directories if needed."""
    if df is None:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    out = _prepare_sheet_df(df)
    out.to_csv(path, index=False, encoding="utf-8")
    return path


def _save_headless_figure(
    fig: Figure,
    stem_path: Path,
    config: SpatialBatchExportConfig,
    written_paths: List[Path],
) -> None:
    """Apply headless theme styling and save *fig* across configured formats."""
    written = save_publication_figure(
        fig,
        stem_path,
        formats=config.figure_formats,
        dpi=int(config.figure_dpi),
        preset=config.figure_theme,
        width_mm=float(config.figure_width_mm),
        height_mm=float(config.figure_height_mm),
    )
    written_paths.extend(written)


def _apply_sample_xticks(ax: Any, labels: Sequence[str]) -> None:
    """Configure sample x-axis tick positions and labels, thinning dense >40-core axes."""
    n = len(labels)
    if n > 40:
        step = math.ceil(n / 30)
        tick_idx = np.arange(0, n, step, dtype=float)
        ax.set_xticks(tick_idx)
        ax.set_xticklabels(
            [str(labels[int(i)]) for i in tick_idx],
            rotation=45,
            ha="right",
            fontsize=7.0,
        )
    else:
        ax.set_xticks(np.arange(n, dtype=float))
        ax.set_xticklabels(
            [str(s) for s in labels],
            rotation=45 if n > 4 else 0,
            ha="right" if n > 4 else "center",
        )


def _draw_heatmap_figure(
    mat: pd.DataFrame,
    *,
    title: str,
    xlabel: str,
    ylabel: str,
    cbar_label: str,
    diverging: bool,
    cmap_name: str,
    preset: Dict[str, Any],
    fmt_str: str = ".2f",
    annotate: bool = True,
) -> Figure:
    """Render a clean 2D matrix heatmap into a headless Matplotlib ``Figure``."""
    fig = Figure()
    ax = fig.add_subplot(111)
    if mat is None or mat.empty:
        ax.text(0.5, 0.5, "No matrix data available.", ha="center", va="center")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title)
        return fig

    vals = mat.to_numpy(dtype=np.float64)
    finite = vals[np.isfinite(vals)]
    if diverging:
        vmax = max(float(np.max(np.abs(finite))) if finite.size else 1.0, 1e-6)
        norm: mcolors.Normalize = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    else:
        vmin = float(np.min(finite)) if finite.size else 0.0
        vmax = float(np.max(finite)) if finite.size else 1.0
        if vmax <= vmin:
            vmax = vmin + 1e-6
        norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

    cmap_obj = matplotlib.colormaps.get_cmap(cmap_name)
    masked = np.ma.masked_invalid(vals)
    im = ax.imshow(masked, cmap=cmap_obj, norm=norm, aspect="auto")

    n_r, n_c = vals.shape
    row_labels = [str(r) for r in mat.index]
    col_labels = [str(c) for c in mat.columns]
    if n_c > 50:
        c_step = math.ceil(n_c / 30)
        c_idx = np.arange(0, n_c, c_step)
        ax.set_xticks(c_idx)
        ax.set_xticklabels(
            [col_labels[int(i)] for i in c_idx],
            rotation=45,
            ha="right",
            fontsize=7.5,
        )
    else:
        ax.set_xticks(np.arange(n_c))
        ax.set_xticklabels(
            col_labels,
            rotation=45 if n_c > 3 else 0,
            ha="right" if n_c > 3 else "center",
        )
    if n_r > 50:
        r_step = math.ceil(n_r / 30)
        r_idx = np.arange(0, n_r, r_step)
        ax.set_yticks(r_idx)
        ax.set_yticklabels([row_labels[int(i)] for i in r_idx], fontsize=7.5)
    else:
        ax.set_yticks(np.arange(n_r))
        ax.set_yticklabels(row_labels)

    if annotate and n_r <= 25 and n_c <= 25:
        for r_i in range(n_r):
            for c_j in range(n_c):
                v = float(vals[r_i, c_j])
                if not np.isfinite(v):
                    continue
                r, g, b, _ = cmap_obj(norm(v))
                lum = 0.2126 * float(r) + 0.7152 * float(g) + 0.0722 * float(b)
                txt_col = "#111111" if lum > 0.55 else "#FFFFFF"
                ax.text(
                    c_j,
                    r_i,
                    format(v, fmt_str),
                    ha="center",
                    va="center",
                    color=txt_col,
                    fontsize=7.5,
                )

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.04)
    cbar.set_label(cbar_label, color=preset["text_color"], fontsize=9.0)
    cbar.ax.tick_params(colors=preset["tick_color"], labelsize=8.5)
    return fig


def _render_density_figures(
    res: DensityResult,
    fig_dir: Path,
    config: SpatialBatchExportConfig,
    written_paths: List[Path],
) -> None:
    """Generate headless density overview and heatmap figures."""
    preset = resolve_publication_preset(config.figure_theme)
    rep = res.replicates_df
    unit_key = str((res.metadata or {}).get("unit", "") or "").strip() or None
    agg_rep = (
        aggregate_sample_densities_by_type(rep, unit_key=unit_key)
        if not rep.empty and "Area_um2" in rep.columns and "Count" in rep.columns
        else rep
    )
    fig1 = Figure()
    ax1 = fig1.add_subplot(111)
    sub_all = (
        agg_rep[agg_rep["cell_type"] == "All Cells"].copy()
        if not agg_rep.empty and "cell_type" in agg_rep.columns
        else pd.DataFrame()
    )
    if not sub_all.empty:
        sub_all["Density"] = pd.to_numeric(sub_all["Density"], errors="coerce")
        sub_all = sub_all[np.isfinite(sub_all["Density"].to_numpy(dtype=float))]
    if sub_all.empty:
        ax1.text(0.5, 0.5, "No finite density measurements available.", ha="center", va="center")
        ax1.set_xticks([])
        ax1.set_yticks([])
    else:
        labels = sub_all[COL_SAMPLE].astype(str).tolist()
        vals = sub_all["Density"].to_numpy(dtype=float)
        x = np.arange(len(labels), dtype=float)
        ax1.bar(
            x,
            vals,
            width=0.7,
            color=_resolve_palette(1)[0],
            edgecolor=preset["edge_color"],
            linewidth=0.25 if len(labels) > 40 else 0.7,
            alpha=0.88,
        )
        _apply_sample_xticks(ax1, labels)
        ax1.set_ylabel(f"Cell Density ({res.unit_label})")
        ax1.set_ylim(0.0, max(float(np.max(vals)) * 1.15, 1e-6))
    ax1.set_title("Total Cell Density Across Samples")
    _save_headless_figure(fig1, fig_dir / "density_overview", config, written_paths)

    ctypes = list(res.cell_types)
    if not agg_rep.empty and ctypes and "cell_type" in agg_rep.columns:
        sub = agg_rep[agg_rep["cell_type"].isin(ctypes)].copy()
        sub["Density"] = pd.to_numeric(sub["Density"], errors="coerce")
        samples = list(dict.fromkeys(sub[COL_SAMPLE].astype(str).tolist()))
        pivot = (
            sub.pivot_table(
                index=COL_SAMPLE,
                columns="cell_type",
                values="Density",
                aggfunc="mean",
            )
            .reindex(index=samples, columns=ctypes)
        )
    else:
        pivot = pd.DataFrame()
    fig2 = _draw_heatmap_figure(
        pivot,
        title="Sample x Cell-Type Density",
        xlabel="Cell Type",
        ylabel="Sample",
        cbar_label=f"Density ({res.unit_label})",
        diverging=False,
        cmap_name="YlOrRd",
        preset=preset,
        fmt_str=".1f",
    )
    _save_headless_figure(fig2, fig_dir / "density_heatmap", config, written_paths)


def _render_proportion_figures(
    res: ProportionResult,
    fig_dir: Path,
    config: SpatialBatchExportConfig,
    written_paths: List[Path],
) -> None:
    """Generate headless stacked composition and diversity metric figures."""
    preset = resolve_publication_preset(config.figure_theme)
    rep = res.replicates_df
    ctypes = list(res.cell_types)

    fig1 = Figure()
    ax1 = fig1.add_subplot(111)
    if rep.empty or not ctypes:
        ax1.text(0.5, 0.5, "No proportion data available.", ha="center", va="center")
        ax1.set_xticks([])
        ax1.set_yticks([])
    else:
        work = (
            aggregate_sample_proportion_rows(
                rep,
                pseudocount=float(config.pseudocount),
                cell_types=ctypes,
            )
            if "count" in rep.columns and "denominator_count" in rep.columns
            else rep.copy()
        )
        work["percentage"] = pd.to_numeric(work["percentage"], errors="coerce").fillna(0.0)
        samples = list(dict.fromkeys(work[COL_SAMPLE].astype(str).tolist()))
        pivot = (
            work.pivot_table(
                index=COL_SAMPLE,
                columns="cell_type",
                values="percentage",
                aggfunc="mean",
                fill_value=0.0,
            )
            .reindex(index=samples, columns=ctypes)
            .fillna(0.0)
        )
        colors = _resolve_palette(len(ctypes))
        x = np.arange(len(samples), dtype=float)
        bottom = np.zeros(len(samples), dtype=float)
        for idx, ct in enumerate(ctypes):
            vals = pivot[ct].to_numpy(dtype=float)
            ax1.bar(
                x,
                vals,
                bottom=bottom,
                width=0.72,
                color=colors[idx],
                edgecolor=preset["edge_color"],
                linewidth=0.2 if len(samples) > 40 else 0.5,
                label=ct,
            )
            bottom += vals
        _apply_sample_xticks(ax1, samples)
        ax1.set_ylim(0.0, 102.0)
        ax1.set_ylabel("Cell Type Percentage (%)")
        ax1.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", frameon=True)
    ax1.set_title(f"Cell-Type Composition ({res.denominator_mode})")
    _save_headless_figure(fig1, fig_dir / "stacked_composition", config, written_paths)

    div = res.diversity_df
    fig2 = Figure()
    if div.empty:
        ax = fig2.add_subplot(111)
        ax.text(0.5, 0.5, "No diversity metrics available.", ha="center", va="center")
        ax.set_xticks([])
        ax.set_yticks([])
    else:
        ax_l = fig2.add_subplot(121)
        ax_r = fig2.add_subplot(122)
        s_col = COL_SAMPLE if COL_SAMPLE in div.columns else div.columns[0]
        s_names = div[s_col].astype(str).tolist()
        x = np.arange(len(s_names), dtype=float)
        pal = _resolve_palette(2)
        for ax_sub, col, ylab, ttl, col_hex in (
            (ax_l, "shannon_H", "Shannon H (nats)", "Shannon Diversity", pal[0]),
            (ax_r, "simpson_1_minus_D", "Simpson (1 - D)", "Simpson Diversity", pal[1]),
        ):
            raw_vals = pd.to_numeric(div[col], errors="coerce").to_numpy(dtype=float)
            finite_mask = np.isfinite(raw_vals)
            if np.any(finite_mask):
                ax_sub.bar(
                    x[finite_mask],
                    raw_vals[finite_mask],
                    width=0.7,
                    color=col_hex,
                    edgecolor=preset["edge_color"],
                    linewidth=0.25 if len(s_names) > 40 else 0.6,
                    alpha=0.88,
                )
            else:
                ax_sub.text(
                    0.5,
                    0.5,
                    "No finite diversity values.",
                    ha="center",
                    va="center",
                    transform=ax_sub.transAxes,
                )
            _apply_sample_xticks(ax_sub, s_names)
            ax_sub.set_ylabel(ylab)
            ax_sub.set_title(ttl)
    _save_headless_figure(fig2, fig_dir / "diversity_metrics", config, written_paths)


def _render_interaction_figures(
    res: InteractionResult,
    nnd_res: Optional[NearestNeighborDistanceResult],
    fig_dir: Path,
    config: SpatialBatchExportConfig,
    written_paths: List[Path],
) -> None:
    """Generate headless interaction Z-score, CCR, and NND figures."""
    preset = resolve_publication_preset(config.figure_theme)
    method_lbl = str(res.metadata.get("method", "classical")).upper()
    fig_z = _draw_heatmap_figure(
        res.z_matrix,
        title=f"Pairwise Interaction Z-Score ({method_lbl})",
        xlabel="Target Cell Type",
        ylabel="Source Cell Type",
        cbar_label="Z-Score",
        diverging=True,
        cmap_name="RdBu_r",
        preset=preset,
        fmt_str="+.1f",
    )
    _save_headless_figure(fig_z, fig_dir / "interaction_z_heatmap", config, written_paths)

    if res.ccr_matrix is not None and not res.ccr_matrix.empty:
        fig_ccr = _draw_heatmap_figure(
            res.ccr_matrix,
            title="Conditional Cell Ratio (CCR)",
            xlabel="Target Cell Type",
            ylabel="Source Cell Type",
            cbar_label="CCR (Fraction of Source Cells)",
            diverging=False,
            cmap_name="YlGnBu",
            preset=preset,
            fmt_str=".2f",
        )
        _save_headless_figure(fig_ccr, fig_dir / "ccr_heatmap", config, written_paths)

    if nnd_res is not None and not nnd_res.pair_matrix.empty:
        fig_nnd = _draw_heatmap_figure(
            nnd_res.pair_matrix,
            title=f"Mean Nearest-Neighbor Distance ({nnd_res.unit_label})",
            xlabel="Target Cell Type",
            ylabel="Source Cell Type",
            cbar_label=f"Distance ({nnd_res.unit_label})",
            diverging=False,
            cmap_name="viridis",
            preset=preset,
            fmt_str=".1f",
        )
        _save_headless_figure(fig_nnd, fig_dir / "nearest_neighbor_distances", config, written_paths)


def _render_neighborhood_figures(
    res: Union[MovingWindowCNResult, SpatialLDAResult],
    fig_dir: Path,
    config: SpatialBatchExportConfig,
    written_paths: List[Path],
) -> None:
    """Generate headless CN enrichment, coordination, and sample abundance figures."""
    preset = resolve_publication_preset(config.figure_theme)
    if isinstance(res, SpatialLDAResult):
        cn_names = res.metadata.get("cn_names", [f"Topic {i}" for i in range(res.topic_word_matrix.shape[0])])
        enrich_arr = res.metadata.get("log2_enrichment")
        enrich_df = (
            pd.DataFrame(enrich_arr, index=cn_names, columns=res.cell_types)
            if enrich_arr is not None
            else pd.DataFrame(res.topic_word_matrix, index=cn_names, columns=res.cell_types)
        )
        rep_df = res.metadata.get("replicates_df", pd.DataFrame())
        coord_df = res.metadata.get("inter_cn_coordination")
    else:
        enrich_df = res.log2_enrichment_df
        rep_df = res.replicates_df
        coord_df = res.inter_cn_coordination

    fig_e = _draw_heatmap_figure(
        enrich_df,
        title="Cellular Neighborhood Log2 Fold Enrichment",
        xlabel="Cell Type",
        ylabel="Neighborhood / Topic",
        cbar_label="Log2 Fold Enrichment",
        diverging=True,
        cmap_name="RdBu_r",
        preset=preset,
        fmt_str="+.2f",
    )
    _save_headless_figure(fig_e, fig_dir / "cn_enrichment_heatmap", config, written_paths)

    if coord_df is not None and not coord_df.empty:
        fig_c = _draw_heatmap_figure(
            coord_df,
            title="Inter-CN Spatial Coordination Z-Score",
            xlabel="Target Neighborhood",
            ylabel="Reference Neighborhood",
            cbar_label="Coordination Z-Score",
            diverging=True,
            cmap_name="RdBu_r",
            preset=preset,
            fmt_str="+.1f",
        )
        _save_headless_figure(fig_c, fig_dir / "inter_cn_coordination", config, written_paths)

    fig_a = Figure()
    ax_a = fig_a.add_subplot(111)
    if rep_df is None or rep_df.empty:
        ax_a.text(0.5, 0.5, "No neighborhood replicate data available.", ha="center", va="center")
        ax_a.set_xticks([])
        ax_a.set_yticks([])
    else:
        cn_order = list(dict.fromkeys(rep_df["Cellular_Neighborhood"].astype(str).tolist()))
        samples = list(dict.fromkeys(rep_df[COL_SAMPLE].astype(str).tolist()))
        pivot = (
            rep_df.pivot_table(
                index=COL_SAMPLE,
                columns="Cellular_Neighborhood",
                values="percentage",
                aggfunc="mean",
                fill_value=0.0,
            )
            .reindex(index=samples, columns=cn_order)
            .fillna(0.0)
        )
        pal = _resolve_palette(len(cn_order))
        x = np.arange(len(samples), dtype=float)
        bottom = np.zeros(len(samples), dtype=float)
        for idx, cn in enumerate(cn_order):
            vals = pivot[cn].to_numpy(dtype=float)
            ax_a.bar(
                x,
                vals,
                bottom=bottom,
                width=0.72,
                color=pal[idx],
                edgecolor=preset["edge_color"],
                linewidth=0.2 if len(samples) > 40 else 0.5,
                label=cn,
            )
            bottom += vals
        _apply_sample_xticks(ax_a, samples)
        ax_a.set_ylim(0.0, 102.0)
        ax_a.set_ylabel("CN Abundance (%)")
        ax_a.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", frameon=True)
    ax_a.set_title("Per-Sample Cellular Neighborhood Abundance")
    _save_headless_figure(fig_a, fig_dir / "cn_abundance", config, written_paths)


def _build_manifest_dict(
    config: SpatialBatchExportConfig,
    result: SpatialBatchExportResult,
    n_cells: int,
    n_samples: int,
    *,
    eff_scale: Optional[float] = None,
    is_calibrated: Optional[bool] = None,
) -> Dict[str, Any]:
    """Build JSON-serializable manifest metadata for the batch run."""
    out_dir = result.output_dir
    rep_scale = float(eff_scale if eff_scale is not None else config.scale_factor)
    rep_cal = bool(is_calibrated if is_calibrated is not None else config.scale_calibrated)

    def _rel(paths: Sequence[Path]) -> List[str]:
        rels: List[str] = []
        for p in paths:
            try:
                rels.append(str(p.relative_to(out_dir)))
            except ValueError:
                rels.append(str(p))
        return rels

    params_clean = _sanitize_uns_value(
        {
            "cell_type_col": config.cell_type_col,
            "sample_col": config.sample_col,
            "donor_col": config.donor_col,
            "group_col": config.group_col,
            "scale_factor": rep_scale,
            "scale_calibrated": rep_cal,
            "coordinate_units": config.coordinate_units,
            "fallback_unmatched_rois": bool(config.fallback_unmatched_rois),
            "random_state": int(config.random_state),
            "stat_test": config.stat_test,
            "p_adjust": config.p_adjust,
            "density_unit": config.density_unit,
            "proportion_mode": config.proportion_mode,
            "interaction_method": config.interaction_method,
            "graph_mode": config.graph_mode,
            "graph_k": config.graph_k,
            "radius_um": config.radius_um,
            "n_permutations": config.n_permutations,
            "cn_method": config.cn_method,
            "cn_window_mode": config.cn_window_mode,
            "cn_k": config.cn_k,
            "cn_n_niches": config.cn_n_niches,
            "cn_cluster_method": config.cn_cluster_method,
            "cn_coordination_method": config.cn_coordination_method,
            "lda_n_iters": config.lda_n_iters,
            "lda_max_iters": config.lda_max_iters,
            "figure_formats": list(config.figure_formats),
            "figure_theme": config.figure_theme,
            "export_xlsx": bool(config.export_xlsx),
            "export_csv": bool(config.export_csv),
            "export_h5ad": bool(config.export_h5ad),
            "figure_dpi": config.figure_dpi,
        }
    )
    if isinstance(params_clean, dict):
        params_clean.setdefault("donor_col", config.donor_col)
        params_clean.setdefault("group_col", config.group_col)
        params_clean["random_state"] = int(config.random_state)

    return {
        "schema": "iris_spatial_batch_export_v1",
        "dataset_name": config.dataset_name,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "export_mode": config.export_mode,
        "selected_modules": list(config.selected_modules),
        "n_cells": int(n_cells),
        "n_samples": int(n_samples),
        "parameters": params_clean,
        "outputs": {
            "report_xlsx": (
                str(result.report_xlsx_path.relative_to(out_dir))
                if result.report_xlsx_path is not None
                else None
            ),
            "tables": _rel(result.written_tables),
            "figures": _rel(result.written_figures),
            "single_cell": _rel(result.written_single_cell),
        },
        "errors": dict(result.errors),
    }


def run_spatial_batch_export(
    data: Union[pd.DataFrame, Any],
    config: SpatialBatchExportConfig,
    progress_callback: Optional[Callable[..., None]] = None,
) -> SpatialBatchExportResult:
    """Execute selected spatial analyzer modules and export tables, AnnData, and/or figures.

    Args:
        data: Single-cell ``pandas.DataFrame`` or ``anndata.AnnData`` (sparse ``X`` preserved).
        config: ``SpatialBatchExportConfig`` controlling modules and ``export_mode``.
        progress_callback: Optional callback receiving ``(fraction_0_to_1, message)``.
    """
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_results = config.export_mode in ("results_only", "both")
    write_figures = config.export_mode in ("figures_only", "both")
    write_csv = write_results and bool(config.export_csv)
    write_h5ad = write_results and bool(config.export_h5ad)
    write_xlsx = write_results and bool(config.export_xlsx)

    _emit_progress(progress_callback, 0.02, "Preparing cohort data")
    input_is_adata = _is_anndata_obj(data)
    raw_attrs = _extract_input_iris_attrs(data)
    _pre_x, _pre_y, pre_coord_unit = _detect_pre_coercion_coord_unit(data)
    cfg_unit = _normalize_coordinate_unit_arg(config.coordinate_units)
    eff_pre_unit = pre_coord_unit if cfg_unit == "auto" else cfg_unit
    meta_cal = bool(raw_attrs.get("scale_calibrated", False))
    meta_mpp: Optional[float] = None
    for k_mpp in ("microns_per_pixel", "scale_factor"):
        if raw_attrs.get(k_mpp) is not None:
            try:
                cand_mpp = float(raw_attrs[k_mpp])
                if np.isfinite(cand_mpp) and cand_mpp > 0.0 and (
                    k_mpp == "microns_per_pixel" or meta_cal or cand_mpp != 1.0
                ):
                    meta_mpp = cand_mpp
                    break
            except (TypeError, ValueError):
                pass

    base_df = _coerce_analyzer_df(data, require_coordinates=False)
    if cfg_unit == "px":
        coords_in_um = False
    elif cfg_unit == "um":
        coerced_attrs = getattr(base_df, "attrs", None)
        coerced_conv = bool(
            isinstance(coerced_attrs, Mapping)
            and coerced_attrs.get("coordinates_converted_from_um", False)
            and meta_mpp is not None
            and meta_mpp != 1.0
        )
        coords_in_um = not coerced_conv
    else:
        coords_in_um = _is_canonical_xy_in_um(data, base_df)

    explicit_cfg_scale = bool(
        config.microns_per_pixel is not None
        or config.pixel_size_um is not None
        or float(config.scale_factor) != 1.0
    )
    force_px = bool(config._explicit_uncalibrated) and not coords_in_um
    is_calibrated = not force_px and bool(
        (config.scale_calibrated and float(config.scale_factor) > 0.0)
        or coords_in_um
        or eff_pre_unit == "um"
        or meta_cal
        or meta_mpp is not None
    )
    if coords_in_um or force_px:
        eff_scale = 1.0
    elif config.scale_calibrated and float(config.scale_factor) > 0.0:
        if not explicit_cfg_scale and meta_mpp is not None:
            eff_scale = meta_mpp
        else:
            eff_scale = float(config.scale_factor)
    elif meta_mpp is not None:
        eff_scale = meta_mpp
    else:
        eff_scale = 1.0

    enriched_df = ensure_canonical_dataframe(base_df, inplace=False, default_sample="Sample_1")
    if input_is_adata and len(enriched_df) == len(data.obs):
        enriched_df.index = data.obs.index
    if raw_attrs:
        enriched_df.attrs.update(raw_attrs)
    if isinstance(getattr(base_df, "attrs", None), Mapping):
        enriched_df.attrs.update(base_df.attrs)
    enriched_df.attrs["coordinate_units"] = "um" if coords_in_um else "px"
    enriched_df.attrs["scale_calibrated"] = is_calibrated
    enriched_df.attrs["scale_factor"] = eff_scale
    if coords_in_um:
        enriched_df.attrs["coordinates_converted_from_um"] = False

    adata_out = _sync_or_build_anndata(
        enriched_df,
        adata_template=data if input_is_adata else None,
    )
    iris_uns_out = dict(adata_out.uns.get("iris", {})) if isinstance(adata_out.uns.get("iris"), Mapping) else {}
    iris_uns_out.update(
        {
            "coordinate_units": "um" if coords_in_um else "px",
            "scale_calibrated": bool(is_calibrated),
            "scale_factor": float(eff_scale),
        }
    )
    adata_out.uns["iris"] = _sanitize_uns_value(iris_uns_out)

    result = SpatialBatchExportResult(
        output_dir=out_dir,
        export_mode=config.export_mode,
        enriched_df=enriched_df,
        adata=adata_out,
    )
    if is_calibrated:
        eff_density_unit = config.density_unit
    else:
        u_key = str(config.density_unit).strip().lower()
        if u_key in ("um2", "µm²", "cells/um2", "cells/µm²", "px2", "px²", "cells/px2", "cells/px²"):
            eff_density_unit = "px2"
        elif u_key in (
            "10^4 um2",
            "10^4 µm²",
            "1e4_um2",
            "1e4 um2",
            "cells/10^4 um2",
            "cells/10^4 µm²",
            "1e4_px2",
            "10^4 px2",
            "10^4 px²",
            "cells/10^4 px2",
            "cells/10^4 px²",
        ):
            eff_density_unit = "1e4_px2"
        else:
            eff_density_unit = "1e6_px2"
    s_col_resolved = (
        config.sample_col
        if (config.sample_col and config.sample_col in enriched_df.columns)
        else (find_sample_column(enriched_df) or COL_SAMPLE)
    )
    n_samples = int(enriched_df[s_col_resolved].nunique()) if not enriched_df.empty and s_col_resolved in enriched_df.columns else 0
    eff_group_map = (
        config.group_map
        if config.group_map is not None
        else infer_sample_group_map(
            enriched_df,
            sample_col=s_col_resolved,
            group_col=config.group_col,
            cell_type_col=config.cell_type_col,
        )
    )
    eff_k_neighbors = (
        int(config.k_neighbors) if config.k_neighbors is not None else int(config.graph_k)
    )

    selected = config.selected_modules
    total_steps = max(1, len(selected) + 1)
    step_idx = 0

    # 1. Cell Density
    if config.run_density:
        _emit_progress(progress_callback, step_idx / float(total_steps), "Running Cell Density")
        dens_res = compute_cell_density(
            enriched_df,
            cell_type_col=config.cell_type_col,
            sample_col=config.sample_col,
            donor_col=config.donor_col,
            scale_factor=eff_scale,
            rois=config.rois,
            fallback_unmatched_samples=bool(config.fallback_unmatched_rois),
            image_shapes=config.image_shapes,
            group_map=eff_group_map,
            unit=eff_density_unit,
            stat_test=config.stat_test,
            p_adjust=config.p_adjust,
            alpha_ratio=float(config.alpha_ratio),
            area_mode=str(config.area_mode),
        )
        result.density_result = dens_res
        dens_res.write_to_anndata(adata_out)

        if write_csv:
            t_dir = out_dir / "01_cell_density" / "tables"
            for fname, frame in (
                ("density_summary.csv", dens_res.summary_df),
                ("density_replicates.csv", dens_res.replicates_df),
                ("roi_areas.csv", dens_res.roi_areas_df),
                ("density_stats.csv", dens_res.stats_df),
            ):
                p = _write_csv(frame, t_dir / fname)
                if p is not None:
                    result.written_tables.append(p)
        if write_figures:
            f_dir = out_dir / "01_cell_density" / "figures"
            _render_density_figures(dens_res, f_dir, config, result.written_figures)
        step_idx += 1

    # 2. Cell Proportions & Diversity
    if config.run_proportions:
        _emit_progress(progress_callback, step_idx / float(total_steps), "Running Cell Proportions & Diversity")
        prop_res = compute_cell_proportions(
            enriched_df,
            cell_type_col=config.cell_type_col,
            sample_col=config.sample_col,
            donor_col=config.donor_col,
            denominator_mode=config.proportion_mode,
            parent_subset=config.parent_subset,
            rois=config.rois,
            scale_factor=eff_scale,
            group_map=eff_group_map,
            stat_test=config.stat_test,
            p_adjust=config.p_adjust,
            pseudocount=float(config.pseudocount),
            include_unassigned=bool(config.include_unassigned),
        )
        local_shannon = compute_local_shannon_diversity(
            enriched_df,
            cell_type_col=config.cell_type_col,
            sample_col=config.sample_col,
            scale_factor=eff_scale,
            k_neighbors=config.local_shannon_k,
            include_unassigned=bool(config.include_unassigned),
        )
        prop_res.metadata["local_shannon"] = local_shannon.to_numpy(dtype=np.float64)
        enriched_df["Local_Shannon_Diversity"] = local_shannon.to_numpy(dtype=np.float64)
        _assign_obs_column_safe(adata_out, "Local_Shannon_Diversity", local_shannon.to_numpy(dtype=np.float64))
        prop_res.write_to_anndata(adata_out)
        result.proportion_result = prop_res

        if write_csv:
            t_dir = out_dir / "02_cell_proportions" / "tables"
            for fname, frame in (
                ("proportion_summary.csv", prop_res.summary_df),
                ("proportion_replicates.csv", prop_res.replicates_df),
                ("diversity_metrics.csv", prop_res.diversity_df),
                ("clr_matrix.csv", prop_res.clr_df),
                ("proportion_stats.csv", prop_res.stats_df),
            ):
                p = _write_csv(frame, t_dir / fname)
                if p is not None:
                    result.written_tables.append(p)
        if write_figures:
            f_dir = out_dir / "02_cell_proportions" / "figures"
            _render_proportion_figures(prop_res, f_dir, config, result.written_figures)
        step_idx += 1

    # 3. Pairwise Interactions (COZI / Classical + NND + Co-Occurrence)
    if config.run_interactions:
        _emit_progress(progress_callback, step_idx / float(total_steps), "Running Pairwise Interactions")
        inter_res = run_pairwise_interactions(
            enriched_df,
            cell_type_col=config.cell_type_col,
            sample_col=config.sample_col,
            donor_col=config.donor_col,
            mode=config.graph_mode,
            hop=config.graph_hop,
            exact_ring=bool(config.graph_exact_ring),
            k=eff_k_neighbors,
            radius_um=config.radius_um,
            max_edge_um=config.max_edge_um,
            microns_per_pixel=eff_scale,
            calibrated=is_calibrated,
            n_permutations=config.n_permutations,
            p_adjust=config.p_adjust,
            fdr_threshold=config.fdr_threshold,
            z_threshold=config.z_threshold,
            group_map=eff_group_map,
            stat_test=config.stat_test,
            random_state=config.random_state,
            method=config.interaction_method,
        )
        result.interaction_result = inter_res
        inter_res.write_to_anndata(adata_out)

        nnd_res: Optional[NearestNeighborDistanceResult] = None
        if config.compute_nnd:
            nnd_res = compute_nearest_neighbor_distances(
                enriched_df,
                cell_type_col=config.cell_type_col,
                sample_col=config.sample_col,
                scale_factor=eff_scale,
                calibrated=is_calibrated,
            )
            result.nnd_result = nnd_res
            enriched_df["Nearest_Neighbor_Distance"] = nnd_res.cell_distances.to_numpy(dtype=np.float64)
            _assign_obs_column_safe(
                adata_out,
                "Nearest_Neighbor_Distance",
                nnd_res.cell_distances.to_numpy(dtype=np.float64),
            )
            adata_out.uns["iris_nnd"] = {
                "summary": _sanitize_df_for_h5ad_safe(nnd_res.summary_df),
                "pair_matrix": _sanitize_df_for_h5ad_safe(nnd_res.pair_matrix),
                "unit_label": str(nnd_res.unit_label),
            }

        co_occ_df: Optional[pd.DataFrame] = None
        if config.compute_co_occurrence and inter_res.cell_types:
            ref_ct = (
                config.co_occurrence_reference_type
                if (
                    config.co_occurrence_reference_type is not None
                    and config.co_occurrence_reference_type in inter_res.cell_types
                )
                else inter_res.cell_types[0]
            )
            co_occ_df = compute_spatial_co_occurrence(
                enriched_df,
                reference_type=ref_ct,
                cell_type_col=config.cell_type_col,
                sample_col=config.sample_col,
                n_splits=config.co_occurrence_n_splits,
                scale_factor=eff_scale,
                calibrated=is_calibrated,
            )
            result.co_occurrence_df = co_occ_df
            adata_out.uns["iris_co_occurrence"] = _sanitize_df_for_h5ad_safe(co_occ_df)

        if write_csv:
            t_dir = out_dir / "03_pairwise_interactions" / "tables"
            for fname, frame in (
                ("pairwise_interactions.csv", inter_res.pairwise_df),
                ("z_matrix.csv", inter_res.z_matrix),
                ("log2fc_matrix.csv", inter_res.log2fc_matrix),
                ("q_matrix.csv", inter_res.q_matrix),
                ("mean_count_matrix.csv", inter_res.mean_count_matrix),
                ("ccr_matrix.csv", inter_res.ccr_matrix),
                ("interaction_replicates.csv", inter_res.replicates_df),
                ("interaction_cohort_stats.csv", inter_res.cohort_stats_df),
                ("nearest_neighbor_distances.csv", nnd_res.summary_df if nnd_res is not None else None),
                ("nnd_pair_matrix.csv", nnd_res.pair_matrix if nnd_res is not None else None),
                ("spatial_co_occurrence.csv", co_occ_df),
            ):
                p = _write_csv(frame, t_dir / fname)
                if p is not None:
                    result.written_tables.append(p)
        if write_figures:
            f_dir = out_dir / "03_pairwise_interactions" / "figures"
            _render_interaction_figures(
                inter_res, nnd_res, f_dir, config, result.written_figures
            )
        step_idx += 1

    # 4. Cellular Neighborhoods
    if config.run_neighborhoods:
        _emit_progress(progress_callback, step_idx / float(total_steps), "Running Cellular Neighborhoods")
        cn_key = str(config.cn_method).strip().lower().replace("-", "_").replace(" ", "_")
        if cn_key in ("spatial_lda", "lda"):
            nb_res: Union[MovingWindowCNResult, SpatialLDAResult] = run_spatial_lda(
                enriched_df,
                cell_type_col=config.cell_type_col,
                sample_col=config.sample_col,
                donor_col=config.donor_col,
                n_topics=config.lda_n_topics,
                difference_penalty=config.lda_difference_penalty,
                radius_um=config.cn_radius_um,
                k_neighbors=config.cn_k,
                featurization_mode=config.cn_window_mode,
                microns_per_pixel=eff_scale,
                calibrated=is_calibrated,
                n_iters=config.lda_n_iters,
                max_iters=config.lda_max_iters,
                random_state=config.random_state,
                max_edge_um=config.max_edge_um,
                coordination_method=config.cn_coordination_method,
            )
            if eff_group_map is not None and isinstance(getattr(nb_res, "metadata", None), dict):
                lda_rep = nb_res.metadata.get("replicates_df")
                if isinstance(lda_rep, pd.DataFrame) and not lda_rep.empty:
                    nb_res.metadata["cohort_stats_df"] = compute_cn_cohort_stats(
                        lda_rep,
                        eff_group_map,
                        donor_col=config.donor_col,
                        cn_names=nb_res.metadata.get("cn_names"),
                        stat_test=config.stat_test,
                        p_adjust=config.p_adjust,
                    )
        elif cn_key in ("cozi", "cozi_neighborhood", "cozi_cn"):
            nb_res = run_cozi_neighborhood_cn(
                enriched_df,
                cell_type_col=config.cell_type_col,
                sample_col=config.sample_col,
                donor_col=config.donor_col,
                window_mode=config.cn_window_mode,
                k_neighbors=config.cn_k,
                radius_um=config.cn_radius_um,
                clustering_method=config.cn_cluster_method,
                n_niches=config.cn_n_niches,
                leiden_resolution=config.cn_leiden_resolution,
                n_permutations=config.n_permutations,
                coordination_method=config.cn_coordination_method,
                microns_per_pixel=eff_scale,
                calibrated=is_calibrated,
                group_map=eff_group_map,
                stat_test=config.stat_test,
                p_adjust=config.p_adjust,
                max_edge_um=config.max_edge_um,
                random_state=config.random_state,
            )
        else:
            nb_res = run_moving_window_cn(
                enriched_df,
                cell_type_col=config.cell_type_col,
                sample_col=config.sample_col,
                donor_col=config.donor_col,
                window_mode=config.cn_window_mode,
                k_neighbors=config.cn_k,
                radius_um=config.cn_radius_um,
                include_self=bool(config.cn_include_self),
                n_niches=config.cn_n_niches,
                cluster_method=config.cn_cluster_method,
                resolution=config.cn_leiden_resolution,
                microns_per_pixel=eff_scale,
                calibrated=is_calibrated,
                n_permutations=config.n_permutations,
                random_state=config.random_state,
                max_edge_um=config.max_edge_um,
                coordination_method=config.cn_coordination_method,
                group_map=eff_group_map,
                stat_test=config.stat_test,
                p_adjust=config.p_adjust,
            )

        result.neighborhood_result = nb_res
        for col in nb_res.updated_df.columns:
            if col not in enriched_df.columns or col in (
                "Cellular_Neighborhood",
                "Cellular_Neighborhood_ID",
                "Spatial_Context",
                "SpatialLDA_MaxProb",
                "SpatialLDA_Entropy",
            ) or str(col).startswith("Topic_"):
                enriched_df[col] = nb_res.updated_df[col].to_numpy()

        nb_res.write_to_anndata(adata_out)

        if isinstance(nb_res, SpatialLDAResult):
            cn_names = nb_res.metadata.get(
                "cn_names", [f"Topic {i}" for i in range(nb_res.topic_word_matrix.shape[0])]
            )
            cn_rep_df = nb_res.metadata.get("replicates_df", pd.DataFrame())
            cn_enrich_df = pd.DataFrame(
                nb_res.metadata.get("log2_enrichment", nb_res.topic_word_matrix),
                index=cn_names,
                columns=nb_res.cell_types,
            )
            cn_centers_df = pd.DataFrame(
                nb_res.topic_word_matrix,
                index=cn_names,
                columns=nb_res.cell_types,
            )
            cn_coord_df = nb_res.metadata.get("inter_cn_coordination")
            cn_ccr_df = nb_res.metadata.get("inter_cn_ccr")
            cn_stats_df = nb_res.metadata.get("cohort_stats_df")
            if cn_stats_df is None and eff_group_map is not None:
                cn_stats_df = compute_cn_cohort_stats(
                    cn_rep_df,
                    eff_group_map,
                    donor_col=config.donor_col,
                    cn_names=cn_names,
                    stat_test=config.stat_test,
                    correction=config.p_adjust,
                )
            if cn_stats_df is None:
                cn_stats_df = pd.DataFrame()
        else:
            cn_names = nb_res.metadata.get(
                "cn_names", [f"CN {i}" for i in range(nb_res.centers.shape[0])]
            )
            cn_rep_df = nb_res.replicates_df
            cn_enrich_df = nb_res.log2_enrichment_df
            cn_centers_df = pd.DataFrame(nb_res.centers, index=cn_names, columns=nb_res.cell_types)
            cn_coord_df = nb_res.inter_cn_coordination
            cn_ccr_df = nb_res.inter_cn_ccr
            cn_stats_df = nb_res.metadata.get("cohort_stats_df")
            if cn_stats_df is None and eff_group_map is not None:
                cn_stats_df = compute_cn_cohort_stats(
                    cn_rep_df,
                    eff_group_map,
                    donor_col=config.donor_col,
                    cn_names=cn_names,
                    stat_test=config.stat_test,
                    correction=config.p_adjust,
                )
            if cn_stats_df is None:
                cn_stats_df = pd.DataFrame()

        if write_csv:
            t_dir = out_dir / "04_cellular_neighborhoods" / "tables"
            for fname, frame in (
                ("cn_replicates.csv", cn_rep_df),
                ("cn_log2_enrichment.csv", cn_enrich_df),
                ("cn_centers.csv", cn_centers_df),
                ("inter_cn_coordination.csv", cn_coord_df),
                ("inter_cn_ccr.csv", cn_ccr_df),
                ("cn_cohort_stats.csv", cn_stats_df),
            ):
                p = _write_csv(frame, t_dir / fname)
                if p is not None:
                    result.written_tables.append(p)
        if write_figures:
            f_dir = out_dir / "04_cellular_neighborhoods" / "figures"
            _render_neighborhood_figures(nb_res, f_dir, config, result.written_figures)
        step_idx += 1

    # 5. Export consolidated workbook, single-cell CSV + .h5ad, and manifest
    if write_results:
        _emit_progress(progress_callback, 0.85, "Writing single-cell tables, AnnData, and Excel report")
        if write_csv or write_h5ad:
            sc_dir = out_dir / "single_cell"
            sc_dir.mkdir(parents=True, exist_ok=True)
            if write_csv:
                sc_csv = sc_dir / "single_cell_spatial_enriched.csv"
                enriched_df.to_csv(sc_csv, index=False, encoding="utf-8")
                result.written_single_cell.append(sc_csv)
            if write_h5ad:
                sc_h5ad = sc_dir / "single_cell_spatial_enriched.h5ad"
                try:
                    from iris_common.anndata_io import write_spatial_anndata

                    write_spatial_anndata(adata_out, sc_h5ad)
                except ImportError:
                    adata_out.write_h5ad(str(sc_h5ad))
                result.written_single_cell.append(sc_h5ad)

        if write_xlsx:
            report_path = out_dir / "IRIS_Spatial_Analysis_Report.xlsx"
            wb = openpyxl.Workbook()
            try:
                overview_df = pd.DataFrame(
                    [
                        ("Dataset", config.dataset_name),
                        ("Export_Mode", config.export_mode),
                        ("Modules", ", ".join(config.selected_modules)),
                        ("Total_Cells", int(len(enriched_df))),
                        ("Total_Samples", int(n_samples)),
                        ("Donor_Col", config.donor_col),
                        ("Group_Col", config.group_col),
                        ("Scale_um_per_px", float(eff_scale)),
                        ("Scale_Calibrated", bool(is_calibrated)),
                        ("Random_State", int(config.random_state)),
                        ("Stat_Test", config.stat_test),
                        ("Multiple_Testing_Correction", config.p_adjust),
                        (
                            "Export_Timestamp_UTC",
                            datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                        ),
                    ],
                    columns=["Parameter", "Value"],
                )
                _write_xlsx_sheet(
                    wb,
                    "Overview_Manifest",
                    overview_df,
                    "No overview metadata available.",
                    first_sheet=True,
                )

                if result.density_result is not None:
                    _write_xlsx_sheet(
                        wb, "Density_Summary", result.density_result.summary_df, "No density summary."
                    )
                    _write_xlsx_sheet(
                        wb, "Density_Replicates", result.density_result.replicates_df, "No density replicates."
                    )
                    _write_xlsx_sheet(
                        wb, "Density_ROI_Areas", result.density_result.roi_areas_df, "No ROI areas."
                    )
                    _write_xlsx_sheet(
                        wb, "Density_Stats", result.density_result.stats_df, "No density cohort stats."
                    )

                if result.proportion_result is not None:
                    _write_xlsx_sheet(
                        wb, "Proportion_Summary", result.proportion_result.summary_df, "No proportion summary."
                    )
                    _write_xlsx_sheet(
                        wb, "Diversity_Metrics", result.proportion_result.diversity_df, "No diversity metrics."
                    )
                    _write_xlsx_sheet(
                        wb, "CLR_Matrix", result.proportion_result.clr_df, "No CLR matrix."
                    )
                    _write_xlsx_sheet(
                        wb, "Proportion_Stats", result.proportion_result.stats_df, "No proportion stats."
                    )

                if result.interaction_result is not None:
                    _write_xlsx_sheet(
                        wb,
                        "Pairwise_Interactions",
                        result.interaction_result.pairwise_df,
                        "No pairwise interactions.",
                    )
                    _write_xlsx_sheet(
                        wb,
                        "Interaction_Z_Matrix",
                        result.interaction_result.z_matrix,
                        "No Z-score matrix.",
                    )
                    if result.interaction_result.ccr_matrix is not None:
                        _write_xlsx_sheet(
                            wb,
                            "Interaction_CCR",
                            result.interaction_result.ccr_matrix,
                            "No CCR matrix.",
                        )
                    _write_xlsx_sheet(
                        wb,
                        "Interaction_Cohort_Stats",
                        result.interaction_result.cohort_stats_df,
                        "No interaction cohort stats.",
                    )
                if result.nnd_result is not None:
                    _write_xlsx_sheet(
                        wb,
                        "Nearest_Neighbor_Distances",
                        result.nnd_result.summary_df,
                        "No nearest-neighbor distance summary.",
                    )
                if result.co_occurrence_df is not None:
                    _write_xlsx_sheet(
                        wb,
                        "Spatial_Co_Occurrence",
                        result.co_occurrence_df,
                        "No co-occurrence results.",
                    )

                if result.neighborhood_result is not None:
                    _write_xlsx_sheet(
                        wb,
                        "Neighborhood_Enrichment",
                        cn_enrich_df,
                        "No neighborhood enrichment.",
                    )
                    _write_xlsx_sheet(
                        wb,
                        "Neighborhood_Abundance",
                        cn_rep_df,
                        "No neighborhood replicates.",
                    )
                    if cn_coord_df is not None:
                        _write_xlsx_sheet(
                            wb,
                            "Inter_CN_Coordination",
                            cn_coord_df,
                            "No inter-CN coordination.",
                        )
                    if cn_stats_df is not None and not cn_stats_df.empty:
                        _write_xlsx_sheet(
                            wb,
                            "CN_Cohort_Stats",
                            cn_stats_df,
                            "No CN cohort stats.",
                        )

                wb.save(str(report_path))
            finally:
                wb.close()
            result.report_xlsx_path = report_path

        manifest_path = out_dir / "analysis_manifest.json"
        manifest_payload = _build_manifest_dict(
            config,
            result,
            len(enriched_df),
            n_samples,
            eff_scale=eff_scale,
            is_calibrated=is_calibrated,
        )
        manifest_path.write_text(
            json.dumps(manifest_payload, indent=2, default=str),
            encoding="utf-8",
        )
        result.manifest_path = manifest_path

    _emit_progress(progress_callback, 1.0, "Spatial batch export complete")
    return result


__all__ = [
    "EXPORT_MODES",
    "HEADLESS_THEME_PRESETS",
    "SUPPORTED_FIGURE_FORMATS",
    "SpatialBatchExportConfig",
    "SpatialBatchExportResult",
    "VALID_MODULES",
    "run_spatial_batch_export",
]
