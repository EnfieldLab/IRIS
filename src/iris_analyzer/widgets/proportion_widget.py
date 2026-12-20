"""IRIS Cell Proportion and Ecological Diversity Dock Widget and Figure Studio Dialog.

- Compositional cell-type proportions (All Cells, Parent Lineage Subset, ROI Compartments)
- Automatic ROI compartment sync from Density widget, context, and TMA Viewer shapes
- Stacked proportions, distribution boxplots, CLR dot-plot, and nats-labeled diversity plots
- Shared phenotype color syncing across dock preview and multi-tab Figure Studio
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib.axes
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTableWidget,
    QVBoxLayout,
    QWidget,
)

from iris_analyzer.density import ROISpec
from iris_analyzer.graph import compute_clipped_voronoi_cells
from iris_analyzer.proportion import (
    ProportionResult,
    aggregate_sample_proportion_rows,
    compute_cell_proportions,
    compute_local_shannon_diversity,
)
from iris_analyzer.widgets.density_widget import (
    GEOMETRY_CENTROID,
    GEOMETRY_MASK,
    GEOMETRY_VORONOI,
    RENDER_GEOMETRY_CHOICES,
    _apply_auto_xtick_thinning,
    _coerce_df_input,
    _GeometryComboBox,
    _LegacyComboShim,
    _refresh_outer_contours_if_present,
    _resolve_state_active_data,
    build_styled_plot_config,
    clear_canvas_overlays,
    clear_stale_studio_dialog,
    compute_dataset_fingerprint,
    configure_dark_comboboxes,
    extract_viewer_rois_by_sample,
    filter_rois_for_samples,
    make_transparent_scroll_area,
    map_values_to_rgba,
    normalize_render_geometry,
    normalize_sample_key,
    register_spatial_overlay_layer,
    render_scalar_values_on_mask,
    resolve_cell_mask_ids,
    resolve_ctx_celltype_colors,
    resolve_sample_nuclear_mask,
    resolve_scoped_samples,
    resolve_spatial_canvas_context,
    select_best_available_geometry,
)
from iris_common.engine.statistics import infer_sample_group_map
from iris_common.logging import iris_log
from iris_common.schema import (
    COL_SAMPLE,
    COL_X,
    COL_Y,
    find_sample_column,
    resolve_data_scale_calibration,
)
from iris_common.widgets.publication_studio import (
    THEME_PRESETS,
    PlotStyleConfig,
    TabbedPublicationStudioDialog,
    apply_plot_style,
    draw_significance_brackets,
    populate_table_widget,
    resolve_category_colors,
)
from iris_common.widgets.sample_scope import SCOPE_ACTIVE, SCOPE_ALL, SCOPE_SELECTED
from iris_common.widgets.theme import (
    BUTTON_CTA,
    BUTTON_SECONDARY,
    COLOR_WELL_BG,
    POPOUT_BUTTON_STYLE,
    SHARED_DARK_THEME,
    apply_dark_tooltip_theme,
    configure_independent_window,
    create_section_card,
    style_section_header,
)

DENOMINATOR_MODE_CHOICES: Tuple[Tuple[str, str], ...] = (
    ("All Cells", "total"),
    ("Parent Lineage Subset", "parent_lineage"),
    ("ROI Compartments", "roi_compartment"),
)

DIVERSITY_VIEW_CHOICES: Tuple[str, ...] = (
    "Shannon (H, nats) & Simpson (1 - D)",
    "Pielou Evenness (J, nats ratio) & Inv. Simpson",
)


def denominator_mode_code_from_label(label: str) -> str:
    """Translate UI denominator mode label into engine mode key."""
    return dict(DENOMINATOR_MODE_CHOICES).get(label, "total")


def _draw_box_with_replicates(
    ax: matplotlib.axes.Axes,
    grouped_values: List[Tuple[str, np.ndarray]],
    colors: Dict[str, str],
    config: PlotStyleConfig,
    *,
    ylabel: str,
    title: str,
    ylim_zero: bool = True,
    seed: int = 21,
) -> None:
    """Draw boxplots with overlaid biological replicate scatter points."""
    clean_items: List[Tuple[str, np.ndarray]] = []
    for lbl, vals in grouped_values:
        arr = np.asarray(vals, dtype=float)
        finite_vals = arr[np.isfinite(arr)]
        if finite_vals.size > 0:
            clean_items.append((lbl, finite_vals))
    if not clean_items:
        ax.text(0.5, 0.5, "No finite data available.", ha="center", va="center")
        ax.set_xticks([])
        ax.set_yticks([])
        return

    preset = THEME_PRESETS.get(config.theme, THEME_PRESETS["IRIS Dark"])
    edge_col = "#FFFFFF" if preset["is_dark"] else "#111111"
    rng = np.random.default_rng(seed)

    positions = list(range(len(clean_items)))
    arrays = [vals for _, vals in clean_items]
    bp = ax.boxplot(
        arrays,
        positions=positions,
        widths=0.52,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": edge_col, "linewidth": 1.4},
        whiskerprops={"color": edge_col, "linewidth": 1.0},
        capprops={"color": edge_col, "linewidth": 1.0},
        boxprops={"linewidth": 1.0},
    )

    y_maxes: List[float] = []
    min_vals: List[float] = []
    for idx, ((cat, vals), box_patch) in enumerate(zip(clean_items, bp["boxes"])):
        col = colors.get(cat, "#3A6A9A")
        box_patch.set_facecolor(col)
        box_patch.set_alpha(0.55)
        box_patch.set_edgecolor(edge_col)
        if len(vals) > 0:
            jitter = rng.uniform(-0.14, 0.14, size=len(vals)) if len(vals) > 1 else np.zeros(1)
            ax.scatter(
                np.full(len(vals), float(idx)) + jitter,
                vals,
                color=col,
                edgecolor=edge_col,
                linewidth=0.8,
                s=26,
                zorder=4,
            )
            y_maxes.append(float(np.max(vals)))
            min_vals.append(float(np.min(vals)))

    labels = [cat for cat, _ in clean_items]
    _apply_auto_xtick_thinning(ax, labels, config, max_ticks=25, target_ticks=20)
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    max_y = max(y_maxes) if y_maxes else 1.0
    min_y = min(min_vals) if min_vals else 0.0
    low = 0.0 if ylim_zero else min(0.0, min_y * 1.1)
    ax.set_ylim(low, max(max_y * 1.15, 1e-6))


def _draw_stacked_composition(
    ax: matplotlib.axes.Axes,
    result: ProportionResult,
    config: PlotStyleConfig,
    *,
    compact: bool = False,
) -> None:
    """Render 100% stacked compositional bar chart per sample or ROI."""
    rep = result.replicates_df
    if rep.empty or not result.cell_types:
        ax.text(0.5, 0.5, "No compositional data available.", ha="center", va="center")
        ax.set_xticks([])
        ax.set_yticks([])
        return

    has_multi_rois = "ROI" in rep.columns and rep["ROI"].nunique() > 1
    unit_col = "_UnitLabel"
    work = rep.copy()
    work["percentage"] = pd.to_numeric(work["percentage"], errors="coerce")
    work = work[np.isfinite(work["percentage"].to_numpy(dtype=float))]
    if work.empty:
        ax.text(0.5, 0.5, "No finite compositional data available.", ha="center", va="center")
        ax.set_xticks([])
        ax.set_yticks([])
        return

    work[unit_col] = (
        work[COL_SAMPLE].astype(str) + " | " + work["ROI"].astype(str)
        if has_multi_rois
        else work[COL_SAMPLE].astype(str)
    )
    ordered_units = list(dict.fromkeys(work[unit_col].tolist()))
    pivot = (
        work.pivot_table(
            index=unit_col,
            columns="cell_type",
            values="percentage",
            aggfunc="mean",
            fill_value=0.0,
        )
        .reindex(ordered_units)
        .fillna(0.0)
    )
    x_labels = ordered_units

    colors = resolve_category_colors(result.cell_types, config)
    preset = THEME_PRESETS.get(config.theme, THEME_PRESETS["IRIS Dark"])
    n_bars = len(x_labels)
    if n_bars > 25:
        edge_col = "none"
        lw = 0.0
    else:
        edge_col = "#1F232B" if preset["is_dark"] else "#FFFFFF"
        lw = 0.5

    x = np.arange(n_bars, dtype=float)
    bottom = np.zeros(n_bars, dtype=float)
    for ct in result.cell_types:
        vals = (
            pivot[ct].to_numpy(dtype=float)
            if ct in pivot.columns
            else np.zeros(n_bars, dtype=float)
        )
        ax.bar(
            x,
            vals,
            bottom=bottom,
            width=0.74,
            color=colors[ct],
            edgecolor=edge_col,
            linewidth=lw,
            label=ct,
        )
        bottom += vals

    _apply_auto_xtick_thinning(ax, x_labels, config, max_ticks=25, target_ticks=20)
    ax.set_ylim(0.0, 105.0)
    ax.set_ylabel("Proportion (% of Denominator)")
    ax.set_title("Cell-Type Composition per Sample")
    n_col = 2 if len(result.cell_types) > 12 else 1
    leg_kwargs: Dict[str, Any] = {
        "bbox_to_anchor": (1.02, 1.0),
        "loc": "upper left",
        "frameon": True,
        "ncol": n_col,
    }
    if compact:
        leg_kwargs["fontsize"] = 7
    ax.legend(**leg_kwargs)


class CellProportionStudioDialog(TabbedPublicationStudioDialog):
    """Multi-tab Figure Studio for proportions, CLR dot-plots, and diversity.

    - Tab 0: Stacked Proportions (Per Sample, auto-thinned >25 ticks, ncol=2 legend when >12 types)
    - Tab 1: Cell-Type Proportion Distribution (boxplots + sample replicate dots)
    - Tab 2: Compositional Dot-Plot / CLR (per-sample size and CLR coloring)
    - Tab 3: Shannon & Simpson Diversity (clarified nats units, auto-thinned >25 ticks)
    - Tab 4: Summary & Diversity Table
    """

    def __init__(
        self,
        result: ProportionResult,
        *,
        config: Optional[PlotStyleConfig] = None,
        ctx: Any = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        self._ctx: Any = ctx
        styled_cfg = build_styled_plot_config(ctx, result.cell_types, config=config)
        super().__init__(
            "Cell Proportions \u2014 Figure Studio",
            categories=result.cell_types,
            config=styled_cfg,
            log_submodule="Cell Proportion",
            parent=parent,
        )
        configure_independent_window(self)
        self.result: ProportionResult = result

        self.add_plot_tab(
            "Stacked Proportions",
            self._plot_stacked_proportions,
        )

        tab1_header = QWidget()
        h1_layout = QHBoxLayout(tab1_header)
        h1_layout.setContentsMargins(0, 0, 0, 0)
        h1_layout.addWidget(QLabel("Cell Type:"))
        self.combo_box_focus = QComboBox()
        self.combo_box_focus.currentTextChanged.connect(lambda _: self._render_tab_index(1))
        h1_layout.addWidget(self.combo_box_focus)
        h1_layout.addStretch(1)
        self.add_plot_tab(
            "Cell-Type Proportion Distribution",
            self._plot_proportion_distribution,
            header_widget=tab1_header,
        )

        self.add_plot_tab(
            "Compositional Dot-Plot / CLR",
            self._plot_clr_dotplot,
        )

        tab3_header = QWidget()
        h3_layout = QHBoxLayout(tab3_header)
        h3_layout.setContentsMargins(0, 0, 0, 0)
        h3_layout.addWidget(QLabel("Metrics:"))
        self.combo_div_metrics = QComboBox()
        self.combo_div_metrics.addItems(list(DIVERSITY_VIEW_CHOICES))
        self.combo_div_metrics.setToolTip(
            "Shannon diversity (H, natural log nats) weights both richness and rare cell types; "
            "Simpson (1 - D) emphasizes dominant populations, and Pielou (J') normalizes evenness to [0, 1]."
        )
        self.combo_div_metrics.currentIndexChanged.connect(lambda _: self._render_tab_index(3))
        h3_layout.addWidget(self.combo_div_metrics)
        h3_layout.addStretch(1)
        self.add_plot_tab(
            "Shannon & Simpson Diversity",
            self._plot_diversity,
            header_widget=tab3_header,
        )

        tab4_widget = QWidget()
        t4_layout = QVBoxLayout(tab4_widget)
        t4_layout.setContentsMargins(6, 6, 6, 6)
        t4_hdr = QHBoxLayout()
        t4_hdr.addWidget(QLabel("View Table:"))
        self.combo_stat_view = QComboBox()
        self.combo_stat_view.addItems(
            [
                "Cell-Type Proportion Summary",
                "Sample Diversity Metrics",
                "CLR Matrix",
                "Sample Replicates",
            ]
        )
        self.combo_stat_view.currentTextChanged.connect(self._refresh_table_view)
        t4_hdr.addWidget(self.combo_stat_view)
        t4_hdr.addStretch(1)
        t4_layout.addLayout(t4_hdr)

        self.table_stats = QTableWidget(0, 0)
        self.table_stats.setAlternatingRowColors(True)
        self.table_stats.setEditTriggers(QTableWidget.NoEditTriggers)
        t4_layout.addWidget(self.table_stats, 1)
        self.add_table_tab("Summary & Diversity Table", tab4_widget)

        self.update_data(result)

    def update_data(self, result: ProportionResult, *, ctx: Any = None) -> None:
        """Refresh all proportion tabs, phenotype colors, tables, and Source Data payload."""
        if ctx is not None:
            self._ctx = ctx
        self.result = result

        ctx_colors = resolve_ctx_celltype_colors(self._ctx, result.cell_types)
        if ctx_colors:
            merged = dict(ctx_colors)
            merged.update(self.config.custom_colors)
            self.config.custom_colors = merged

        prev_focus = self.combo_box_focus.currentText()
        self.combo_box_focus.blockSignals(True)
        self.combo_box_focus.clear()
        items = ["All Cell Types"] + list(result.cell_types)
        self.combo_box_focus.addItems(items)
        if prev_focus in items:
            self.combo_box_focus.setCurrentText(prev_focus)
        self.combo_box_focus.blockSignals(False)

        self._refresh_table_view()

        stats_df = (
            result.stats_df
            if (result.stats_df is not None and not result.stats_df.empty)
            else None
        )
        self.set_export_payload(
            summary_df=result.summary_df,
            replicates_df=result.replicates_df,
            stats_df=stats_df,
            metadata=result.metadata,
            extra_sheets={
                "Diversity_Metrics": result.diversity_df,
                "CLR_Matrix": result.clr_df,
            },
            categories=result.cell_types,
        )
        self.render_all_tabs()

    def _refresh_table_view(self) -> None:
        view = self.combo_stat_view.currentText()
        if view == "Sample Diversity Metrics":
            populate_table_widget(
                self.table_stats,
                self.result.diversity_df,
                empty_note="No diversity metrics computed.",
            )
        elif view == "CLR Matrix":
            populate_table_widget(
                self.table_stats,
                self.result.clr_df,
                empty_note="No CLR matrix available.",
            )
        elif view == "Sample Replicates":
            populate_table_widget(
                self.table_stats,
                self.result.replicates_df,
                empty_note="No replicate-level proportion rows available.",
            )
        else:
            populate_table_widget(
                self.table_stats,
                self.result.summary_df,
                empty_note="No proportion summary available.",
            )

    def _plot_stacked_proportions(
        self,
        fig: Figure,
        cfg: PlotStyleConfig,
    ) -> List[matplotlib.axes.Axes]:
        ax = fig.add_subplot(111)
        _draw_stacked_composition(ax, self.result, cfg, compact=False)
        return [ax]

    def _plot_proportion_distribution(
        self,
        fig: Figure,
        cfg: PlotStyleConfig,
    ) -> List[matplotlib.axes.Axes]:
        ax = fig.add_subplot(111)
        rep = self.result.replicates_df
        ctypes = list(self.result.cell_types)
        if rep.empty or not ctypes:
            ax.text(0.5, 0.5, "No proportion data available.", ha="center", va="center")
            ax.set_xticks([])
            ax.set_yticks([])
            return [ax]

        meta = getattr(self.result, "metadata", None) or {}
        eps = float(meta.get("pseudocount", 1e-4) or 1e-4)
        donor_col = str(meta.get("donor_col") or "").strip() or None
        is_compartment_mode = (
            str(getattr(self.result, "denominator_mode", "") or "") == "roi_compartment"
        )
        include_other_res = bool(meta.get("clr_includes_other_residual", False))
        sample_df = aggregate_sample_proportion_rows(
            rep,
            pseudocount=eps,
            cell_types=ctypes,
            group_by_roi=is_compartment_mode,
            include_other_residual=include_other_res,
            donor_col=donor_col,
        )
        if (
            not sample_df.empty
            and donor_col
            and donor_col in sample_df.columns
            and sample_df[donor_col].notna().any()
        ):
            donor_keys = [
                c for c in ("ROI", "Group", donor_col, "cell_type") if c in sample_df.columns
            ]
            metric_cols = [
                c for c in ("proportion", "percentage", "clr") if c in sample_df.columns
            ]
            sample_df = (
                sample_df.dropna(subset=[donor_col])
                .groupby(donor_keys, observed=True, sort=False, as_index=False)[metric_cols]
                .mean()
            )
        if sample_df.empty:
            ax.text(0.5, 0.5, "No finite proportion data available.", ha="center", va="center")
            ax.set_xticks([])
            ax.set_yticks([])
            return [ax]

        focus = self.combo_box_focus.currentText() or "All Cell Types"
        groups = (
            [
                g
                for g in dict.fromkeys(sample_df["Group"].astype(str).tolist())
                if g not in ("", "All", "Unassigned")
            ]
            if "Group" in sample_df.columns
            else []
        )
        stats_df = getattr(self.result, "stats_df", None)
        has_group_stats = (
            len(groups) >= 2 and isinstance(stats_df, pd.DataFrame) and not stats_df.empty
        )

        if focus != "All Cell Types":
            if has_group_stats:
                grp_colors = resolve_category_colors(groups, cfg)
                grp_items = [
                    (
                        grp,
                        sample_df.loc[
                            (sample_df["cell_type"] == focus)
                            & (sample_df["Group"].astype(str) == grp),
                            "percentage",
                        ].to_numpy(dtype=float),
                    )
                    for grp in groups
                ]
                _draw_box_with_replicates(
                    ax,
                    grp_items,
                    grp_colors,
                    cfg,
                    ylabel="Cell Percentage (%)",
                    title=f"{focus} Proportion by Group ({self.result.denominator_mode})",
                    ylim_zero=True,
                )
                if getattr(cfg, "show_stats_brackets", True) and "cell_type" in stats_df.columns:
                    sub_stats = stats_df[stats_df["cell_type"].astype(str) == focus]
                    clean_names = [
                        g
                        for g, arr in grp_items
                        if arr[np.isfinite(arr)].size > 0
                    ]
                    if not sub_stats.empty and clean_names:
                        x_map = {g: float(idx) for idx, g in enumerate(clean_names)}
                        y_map = {
                            g: float(
                                np.max(
                                    sample_df.loc[
                                        (sample_df["cell_type"] == focus)
                                        & (sample_df["Group"].astype(str) == g),
                                        "percentage",
                                    ].to_numpy(dtype=float)
                                )
                            )
                            for g in clean_names
                        }
                        valid_rows = sub_stats[
                            sub_stats["group1"].astype(str).isin(x_map)
                            & sub_stats["group2"].astype(str).isin(x_map)
                        ]
                        if not valid_rows.empty:
                            draw_significance_brackets(ax, valid_rows, x_map, y_map, config=cfg)
                return [ax]

            colors = resolve_category_colors(ctypes, cfg)
            vals = sample_df.loc[sample_df["cell_type"] == focus, "percentage"].to_numpy(
                dtype=float
            )
            _draw_box_with_replicates(
                ax,
                [(focus, vals)],
                colors,
                cfg,
                ylabel="Cell Percentage (%)",
                title=f"{focus} Proportion Distribution ({self.result.denominator_mode})",
                ylim_zero=True,
            )
            return [ax]

        if has_group_stats:
            preset = THEME_PRESETS.get(cfg.theme, THEME_PRESETS["IRIS Dark"])
            edge_col = "#FFFFFF" if preset["is_dark"] else "#111111"
            grp_colors = resolve_category_colors(groups, cfg)
            n_grps = len(groups)
            total_w = 0.74
            slot_w = total_w / float(n_grps)
            rng = np.random.default_rng(31)
            x_map_ct: Dict[Tuple[str, str], float] = {}
            y_map_ct: Dict[Tuple[str, str], float] = {}
            y_global_max = 1.0

            from matplotlib.patches import Patch

            for c_idx, ct in enumerate(ctypes):
                for g_idx, grp in enumerate(groups):
                    offset = (g_idx - (n_grps - 1) / 2.0) * slot_w
                    x_pos = float(c_idx) + offset
                    arr = sample_df.loc[
                        (sample_df["cell_type"] == ct)
                        & (sample_df["Group"].astype(str) == grp),
                        "percentage",
                    ].to_numpy(dtype=float)
                    arr = arr[np.isfinite(arr)]
                    if arr.size == 0:
                        continue
                    col = grp_colors[grp]
                    bp = ax.boxplot(
                        [arr],
                        positions=[x_pos],
                        widths=slot_w * 0.76,
                        patch_artist=True,
                        showfliers=False,
                        manage_ticks=False,
                        medianprops={"color": edge_col, "linewidth": 1.3},
                        whiskerprops={"color": edge_col, "linewidth": 0.9},
                        capprops={"color": edge_col, "linewidth": 0.9},
                        boxprops={"linewidth": 0.9},
                    )
                    for box_patch in bp["boxes"]:
                        box_patch.set_facecolor(col)
                        box_patch.set_alpha(0.55)
                        box_patch.set_edgecolor(edge_col)
                    jitter = (
                        rng.uniform(-slot_w * 0.22, slot_w * 0.22, size=arr.size)
                        if arr.size > 1
                        else np.zeros(1)
                    )
                    ax.scatter(
                        np.full(arr.size, x_pos) + jitter,
                        arr,
                        color=col,
                        edgecolor=edge_col,
                        linewidth=0.75,
                        s=22,
                        zorder=4,
                    )
                    y_top_grp = float(np.max(arr))
                    x_map_ct[(ct, grp)] = x_pos
                    y_map_ct[(ct, grp)] = y_top_grp
                    y_global_max = max(y_global_max, y_top_grp)

            ax.set_xlim(-0.6, len(ctypes) - 0.4)
            _apply_auto_xtick_thinning(ax, ctypes, cfg, max_ticks=25, target_ticks=20)
            ax.set_ylabel("Proportion (%)")
            ax.set_title(f"Cell-Type Proportion by Group ({self.result.denominator_mode})")
            ax.set_ylim(0.0, max(y_global_max * 1.16, 1e-6))

            if getattr(cfg, "show_stats_brackets", True) and "cell_type" in stats_df.columns:
                for ct in ctypes:
                    sub_stats = stats_df[stats_df["cell_type"].astype(str) == str(ct)]
                    if sub_stats.empty:
                        continue
                    ct_xs = {g: x_map_ct[(ct, g)] for g in groups if (ct, g) in x_map_ct}
                    ct_ys = {g: y_map_ct[(ct, g)] for g in groups if (ct, g) in y_map_ct}
                    valid_rows = sub_stats[
                        sub_stats["group1"].astype(str).isin(ct_xs)
                        & sub_stats["group2"].astype(str).isin(ct_xs)
                    ]
                    if not valid_rows.empty:
                        draw_significance_brackets(ax, valid_rows, ct_xs, ct_ys, config=cfg)

            handles = [
                Patch(facecolor=grp_colors[g], edgecolor=edge_col, alpha=0.7, label=g)
                for g in groups
            ]
            if handles:
                ax.legend(handles=handles, loc="upper right", frameon=True)
            return [ax]

        colors = resolve_category_colors(ctypes, cfg)
        grouped_vals = [
            (
                ct,
                sample_df.loc[sample_df["cell_type"] == ct, "percentage"].to_numpy(dtype=float),
            )
            for ct in ctypes
        ]
        _draw_box_with_replicates(
            ax,
            grouped_vals,
            colors,
            cfg,
            ylabel="Proportion (%)",
            title=f"Cell-Type Proportion Distribution ({self.result.denominator_mode})",
            ylim_zero=True,
            seed=31,
        )
        return [ax]

    def _plot_clr_dotplot(
        self,
        fig: Figure,
        cfg: PlotStyleConfig,
    ) -> List[matplotlib.axes.Axes]:
        ax = fig.add_subplot(111)
        rep = self.result.replicates_df
        if rep.empty or not self.result.cell_types:
            ax.text(0.5, 0.5, "No compositional CLR data available.", ha="center", va="center")
            ax.set_xticks([])
            ax.set_yticks([])
            return [ax]

        work = rep.copy()
        work["percentage"] = pd.to_numeric(work["percentage"], errors="coerce")
        work["clr"] = pd.to_numeric(work["clr"], errors="coerce")
        work = work[
            np.isfinite(work["percentage"].to_numpy(dtype=float))
            & np.isfinite(work["clr"].to_numpy(dtype=float))
        ]
        if work.empty:
            ax.text(0.5, 0.5, "No finite compositional CLR data available.", ha="center", va="center")
            ax.set_xticks([])
            ax.set_yticks([])
            return [ax]

        has_multi_rois = "ROI" in work.columns and work["ROI"].nunique() > 1
        unit_col = "_UnitLabel"
        work[unit_col] = (
            work[COL_SAMPLE].astype(str) + " | " + work["ROI"].astype(str)
            if has_multi_rois
            else work[COL_SAMPLE].astype(str)
        )
        agg = (
            work.groupby([unit_col, "cell_type"], observed=True, as_index=False)[
                ["percentage", "clr"]
            ]
            .mean()
        )
        rows = list(dict.fromkeys(agg[unit_col].astype(str).tolist()))
        ctypes = list(self.result.cell_types)
        row_idx = {r: i for i, r in enumerate(rows)}
        col_idx = {c: j for j, c in enumerate(ctypes)}

        xs = np.array([col_idx[str(c)] for c in agg["cell_type"]], dtype=float)
        ys = np.array([row_idx[str(r)] for r in agg[unit_col]], dtype=float)
        pcts = agg["percentage"].to_numpy(dtype=float)
        clrs = agg["clr"].to_numpy(dtype=float)

        sizes = np.clip(pcts * 8.5, 25.0, 520.0)
        max_abs = max(float(np.max(np.abs(clrs))) if clrs.size else 1.0, 0.5)
        norm = mcolors.TwoSlopeNorm(vmin=-max_abs, vcenter=0.0, vmax=max_abs)

        preset = THEME_PRESETS.get(cfg.theme, THEME_PRESETS["IRIS Dark"])
        edge_col = "#FFFFFF" if preset["is_dark"] else "#222222"
        cmap_name = (
            cfg.cmap_name
            if getattr(cfg, "cmap_name", "Auto") not in ("", "Auto")
            else "RdBu_r"
        )

        sc = ax.scatter(
            xs,
            ys,
            s=sizes,
            c=clrs,
            cmap=cmap_name,
            norm=norm,
            edgecolor=edge_col,
            linewidth=0.8,
            zorder=3,
        )

        _apply_auto_xtick_thinning(ax, ctypes, cfg, max_ticks=25, target_ticks=20)
        n_rows = len(rows)
        if n_rows > 30:
            step = max(1, int(np.ceil(float(n_rows) / 25.0)))
            y_idx = np.arange(0, n_rows, step, dtype=int)
            ax.set_yticks(y_idx)
            ax.set_yticklabels([rows[i] for i in y_idx])
        else:
            ax.set_yticks(range(n_rows))
            ax.set_yticklabels(rows)

        ax.set_xlim(-0.6, len(ctypes) - 0.4)
        ax.set_ylim(-0.6, n_rows - 0.4)
        ax.set_title("Compositional Dot-Plot (Size = Mean %, Color = CLR)")

        cbar = fig.colorbar(sc, ax=ax, pad=0.03, fraction=0.04)
        cbar.set_label(
            "Centered Log-Ratio (CLR)",
            color=preset["text_color"],
            fontsize=cfg.label_size,
        )
        cbar.ax.yaxis.set_tick_params(color=preset["tick_color"], labelcolor=preset["tick_color"])
        return [ax]

    def _plot_diversity(
        self,
        fig: Figure,
        cfg: PlotStyleConfig,
    ) -> List[matplotlib.axes.Axes]:
        div = self.result.diversity_df
        if div.empty:
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, "No diversity data available.", ha="center", va="center")
            ax.set_xticks([])
            ax.set_yticks([])
            return [ax]

        ax1 = fig.add_subplot(121)
        ax2 = fig.add_subplot(122)

        sample_col = COL_SAMPLE if COL_SAMPLE in div.columns else div.columns[0]
        samples = div[sample_col].astype(str).tolist()
        n_samples = len(samples)
        use_pielou = self.combo_div_metrics.currentIndex() == 1

        if use_pielou:
            specs = (
                (
                    ax1,
                    "pielou_J",
                    "Pielou Evenness J' (H / ln S, nats)",
                    "Pielou Evenness (J', nats ratio)",
                ),
                (
                    ax2,
                    "inverse_simpson",
                    "Inverse Simpson (1 / D)",
                    "Inverse Simpson Diversity",
                ),
            )
        else:
            specs = (
                (
                    ax1,
                    "shannon_H",
                    "Shannon Entropy H (nats)",
                    "Shannon Diversity (H, nats)",
                ),
                (
                    ax2,
                    "simpson_1_minus_D",
                    "Simpson Index (1 - D)",
                    "Simpson Diversity (1 - D)",
                ),
            )

        preset = THEME_PRESETS.get(cfg.theme, THEME_PRESETS["IRIS Dark"])
        palette_cols = resolve_category_colors(["Metric_A", "Metric_B"], cfg)
        bar_cols = [palette_cols["Metric_A"], palette_cols["Metric_B"]]
        if n_samples > 25:
            edge_col = "none"
            lw = 0.0
        else:
            edge_col = "#FFFFFF" if preset["is_dark"] else "#111111"
            lw = 0.7

        x = np.arange(n_samples, dtype=float)
        for m_idx, (ax_obj, col_name, ylabel_str, title_str) in enumerate(specs):
            raw_vals = pd.to_numeric(div[col_name], errors="coerce").to_numpy(dtype=float)
            finite_mask = np.isfinite(raw_vals)
            if np.any(finite_mask):
                ax_obj.bar(
                    x[finite_mask],
                    raw_vals[finite_mask],
                    width=0.72,
                    color=bar_cols[m_idx],
                    edgecolor=edge_col,
                    linewidth=lw,
                    alpha=0.86,
                )
                mean_v = float(np.mean(raw_vals[finite_mask]))
                ax_obj.axhline(
                    mean_v,
                    color=preset["bracket_color"],
                    linestyle="--",
                    linewidth=1.0,
                    alpha=0.75,
                    label=f"Mean ({mean_v:.3f})",
                )
                y_max = max(float(np.max(raw_vals[finite_mask])) * 1.18, 1e-6)
                ax_obj.legend(loc="upper right", frameon=True)
            else:
                y_max = 1.0
                ax_obj.text(
                    0.5,
                    0.5,
                    "No finite diversity data.",
                    transform=ax_obj.transAxes,
                    ha="center",
                    va="center",
                )
            ax_obj.set_xlim(-0.6, max(n_samples - 0.4, 0.4))
            _apply_auto_xtick_thinning(ax_obj, samples, cfg, max_ticks=25, target_ticks=20)
            ax_obj.set_ylabel(ylabel_str)
            ax_obj.set_title(title_str)
            ax_obj.set_ylim(0.0, y_max)

        return [ax1, ax2]


class CellProportionWidget(QWidget):
    """Dockable widget for compositional cell-type proportion and diversity analysis.

    - Supports All Cells, Parent Lineage Subset, and ROI Compartments denominators
    - Auto-syncs ROI compartments from ``ctx.density_rois``, Density widget, or Viewer shapes
    - Renders stacked sample composition preview and opens 5-tab Figure Studio
    """

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setStyleSheet(SHARED_DARK_THEME)

        self.df: Optional[pd.DataFrame] = None
        self.markers: List[str] = []
        self.celltype_col: str = "cell_type"
        self.scale_factor: float = 1.0
        self.scale_calibrated: bool = False
        self.ctx: Any = None
        self._sample_col: Optional[str] = None
        self.donor_col: Optional[str] = None
        self._data_fingerprint: Optional[Tuple[Any, ...]] = None
        self._image_shapes: Optional[Dict[str, Tuple[int, int]]] = None
        self.group_map: Optional[Dict[str, str]] = None
        self.rois: List[ROISpec] = []
        self.last_result: Optional[ProportionResult] = None
        self.popup_dialog: Optional[CellProportionStudioDialog] = None
        self._scope_mode: str = SCOPE_ALL
        self._scoped_samples: List[str] = []
        self._all_scope_samples: List[str] = []
        self._user_selected_geometry: bool = False

        self._build_ui()
        self._render_preview()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        make_transparent_scroll_area(scroll, content)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(12)

        denom_box, denom_layout = create_section_card("Denominator & Compartment Scope")

        mode_form = QFormLayout()
        mode_form.setSpacing(6)
        self.combo_denominator = QComboBox()
        self.combo_denominator.addItems([lbl for lbl, _ in DENOMINATOR_MODE_CHOICES])
        self.combo_denominator.setToolTip(
            "Defines 100% for cell-type percentages: All Cells divides by total assigned cells in each sample, "
            "Parent Lineage Subset divides only by checked parent populations (e.g. % of T cells), and "
            "ROI Compartments computes composition separately inside each ROI or Tissue QC compartment."
        )
        self.combo_denominator.currentTextChanged.connect(self._on_denominator_changed)
        mode_form.addRow("Denominator Mode:", self.combo_denominator)

        self.chk_include_unassigned = QCheckBox("Include Unassigned")
        self.chk_include_unassigned.setChecked(False)
        self.chk_include_unassigned.setToolTip(
            "Include 'Unassigned', missing, or empty phenotype labels in proportions and diversity."
        )
        mode_form.addRow("", self.chk_include_unassigned)

        self.spin_pseudocount = QDoubleSpinBox()
        self.spin_pseudocount.setRange(1e-6, 10.0)
        self.spin_pseudocount.setDecimals(4)
        self.spin_pseudocount.setSingleStep(0.05)
        self.spin_pseudocount.setValue(1e-4)
        self.spin_pseudocount.setToolTip(
            "Small Bayes-Laplace pseudocount added to zero counts before Centered Log-Ratio (CLR) transformation. "
            "CLR converts compositional percentages into log-ratios relative to each sample's geometric mean "
            "to prevent constant-sum statistical artifacts."
        )
        mode_form.addRow("CLR Pseudocount:", self.spin_pseudocount)
        denom_layout.addLayout(mode_form)

        self.parent_container = QWidget()
        self.parent_container.setObjectName("irisCardBody")
        self.parent_container.setStyleSheet(
            "QWidget#irisCardBody { background-color: transparent; }"
        )
        p_layout = QVBoxLayout(self.parent_container)
        p_layout.setContentsMargins(0, 0, 0, 0)
        p_layout.setSpacing(6)
        p_hdr = QHBoxLayout()
        p_hdr.setSpacing(8)
        p_hdr.addWidget(QLabel("Parent Lineage Subset:"))
        btn_p_all = QPushButton("All")
        btn_p_all.setMinimumHeight(28)
        btn_p_all.clicked.connect(lambda: self._set_all_parent_checks(True))
        btn_p_none = QPushButton("None")
        btn_p_none.setMinimumHeight(28)
        btn_p_none.clicked.connect(lambda: self._set_all_parent_checks(False))
        p_hdr.addWidget(btn_p_all)
        p_hdr.addWidget(btn_p_none)
        p_layout.addLayout(p_hdr)

        self.list_parent_types = QListWidget()
        self.list_parent_types.setMaximumHeight(110)
        p_layout.addWidget(self.list_parent_types)
        self.parent_container.setVisible(False)
        denom_layout.addWidget(self.parent_container)

        self.roi_container = QWidget()
        self.roi_container.setObjectName("irisCardBody")
        self.roi_container.setStyleSheet(
            "QWidget#irisCardBody { background-color: transparent; }"
        )
        r_layout = QVBoxLayout(self.roi_container)
        r_layout.setContentsMargins(0, 0, 0, 0)
        r_layout.setSpacing(4)
        self.lbl_roi_info = QLabel("Active Compartment ROIs: 0 (auto-synced from Density / Viewer)")
        style_section_header(self.lbl_roi_info, subtitle=True)
        self.lbl_roi_info.setWordWrap(True)
        r_layout.addWidget(self.lbl_roi_info)
        self.roi_container.setVisible(False)
        denom_layout.addWidget(self.roi_container)

        self.btn_compute = QPushButton("Compute Proportions")
        self.btn_compute.setStyleSheet(BUTTON_CTA)
        self.btn_compute.setMinimumHeight(28)
        self.btn_compute.clicked.connect(self.compute_proportions)
        denom_layout.addWidget(self.btn_compute)

        layout.addWidget(denom_box)

        canvas_box, cv_layout = create_section_card("Canvas Visualization")
        cv_form = QFormLayout()
        cv_form.setSpacing(6)
        self.combo_canvas_overlay = _LegacyComboShim(["Local Diversity (Shannon)"])

        self.combo_render_geometry = _GeometryComboBox()
        self.combo_render_geometry.addItems(list(RENDER_GEOMETRY_CHOICES))
        self.combo_render_geometry.configure_geometry_sync(
            auto_resolver=lambda: select_best_available_geometry(
                self.ctx, self.df, scoped_samples=self._scoped_samples
            ),
            on_user_select=self._set_user_selected_geometry,
        )
        cv_form.addRow("Geometry:", self.combo_render_geometry)

        self.lbl_voronoi_radius = QLabel("Max Voronoi Radius (px):")
        self.spin_voronoi_radius = QDoubleSpinBox()
        self.spin_voronoi_radius.setRange(1.0, 100_000.0)
        self.spin_voronoi_radius.setDecimals(1)
        self.spin_voronoi_radius.setSingleStep(5.0)
        self.spin_voronoi_radius.setValue(50.0)
        self.spin_voronoi_radius.setSuffix(" px")
        self.spin_voronoi_radius.setToolTip(
            "Maximum radius used for local Shannon diversity neighborhood and Voronoi clipping."
        )
        cv_form.addRow(self.lbl_voronoi_radius, self.spin_voronoi_radius)
        cv_layout.addLayout(cv_form)

        cv_btn_row = QHBoxLayout()
        cv_btn_row.setSpacing(8)
        self.btn_show_on_canvas = QPushButton("Show Diversity on Canvas")
        self.btn_show_on_canvas.setStyleSheet(BUTTON_SECONDARY)
        self.btn_show_on_canvas.setMinimumHeight(28)
        self.btn_show_on_canvas.clicked.connect(self.show_overlay_on_canvas)
        cv_btn_row.addWidget(self.btn_show_on_canvas, 1)

        self.btn_clear_canvas = QPushButton("Clear")
        self.btn_clear_canvas.setStyleSheet(BUTTON_SECONDARY)
        self.btn_clear_canvas.setMinimumHeight(28)
        self.btn_clear_canvas.clicked.connect(self.clear_canvas_overlays)
        cv_btn_row.addWidget(self.btn_clear_canvas)
        cv_layout.addLayout(cv_btn_row)
        layout.addWidget(canvas_box)
        self._sync_canvas_overlay_visibility()

        plot_box, pb_layout = create_section_card(margins=(10, 6, 10, 10), spacing=8)

        hdr = QHBoxLayout()
        lbl_plot_title = QLabel("Cell-Type Composition (%)")
        style_section_header(lbl_plot_title, subtitle=False)
        hdr.addWidget(lbl_plot_title)
        hdr.addStretch(1)
        self.btn_popout = QPushButton("\u2922 Pop-up Window")
        self.btn_popout.setStyleSheet(POPOUT_BUTTON_STYLE)
        self.btn_popout.setMinimumHeight(28)
        self.btn_popout.setToolTip("Open Cell Proportions Figure Studio")
        self.btn_popout.clicked.connect(self.open_popup_window)
        hdr.addWidget(self.btn_popout)
        pb_layout.addLayout(hdr)

        self.figure = Figure(figsize=(5.5, 4.0), dpi=100)
        self.figure.patch.set_facecolor(COLOR_WELL_BG)
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.canvas.setMinimumHeight(260)
        self.canvas.setToolTip("Double-click to open Cell Proportions Figure Studio")
        self.canvas.mouseDoubleClickEvent = self._on_canvas_double_click
        pb_layout.addWidget(self.canvas, 1)

        layout.addWidget(plot_box, 1)
        scroll.setWidget(content)
        outer.addWidget(scroll, 1)
        configure_dark_comboboxes(self)
        apply_dark_tooltip_theme()

    def set_sample_scope(
        self,
        mode: str,
        resolved_samples: Sequence[str],
        all_samples: Optional[Sequence[str]] = None,
    ) -> None:
        """Store current sample scope context pushed from ``IrisAnalyzerPanelWidget``."""
        self._scope_mode = str(mode or SCOPE_ALL)
        self._scoped_samples = [str(s).strip() for s in resolved_samples if str(s).strip()]
        self._all_scope_samples = [
            str(s).strip() for s in (all_samples or []) if str(s).strip()
        ]
        self._update_roi_info_label()

    def _active_scope_samples(self) -> List[str]:
        return resolve_scoped_samples(self.df, self._scoped_samples, ctx=self.ctx)

    def _filter_rois_for_scope(self, rois: Sequence[ROISpec]) -> List[ROISpec]:
        if not rois:
            return []
        if self.df is not None and self.df.empty:
            return []
        if self._scope_mode in (SCOPE_ACTIVE, SCOPE_SELECTED) and not self._scoped_samples:
            return []
        active = self._active_scope_samples()
        return filter_rois_for_samples(rois, active)

    def _update_roi_info_label(self) -> None:
        scoped = self._filter_rois_for_scope(self.rois)
        if len(scoped) != len(self.rois):
            self.lbl_roi_info.setText(
                f"Active Compartment ROIs: {len(scoped)}/{len(self.rois)} in scope"
            )
        else:
            self.lbl_roi_info.setText(
                f"Active Compartment ROIs: {len(self.rois)} (auto-synced from Density / Viewer)"
            )

    def _effective_scale(self) -> float:
        return float(self.scale_factor) if self.scale_calibrated else 1.0

    def _set_user_selected_geometry(self, explicit: bool) -> None:
        self._user_selected_geometry = bool(explicit)

    def _auto_select_render_geometry(self) -> str:
        if self._user_selected_geometry:
            return normalize_render_geometry(
                self.combo_render_geometry.currentText(),
                ctx=self.ctx,
                df=self.df,
                scoped_samples=self._scoped_samples,
            )
        best = select_best_available_geometry(
            self.ctx,
            self.df,
            scoped_samples=self._scoped_samples,
        )
        if hasattr(self, "combo_render_geometry"):
            self.combo_render_geometry.set_auto_selection_text(best)
        return best

    def _get_voronoi_radius_px(self) -> float:
        val = float(self.spin_voronoi_radius.value()) if hasattr(self, "spin_voronoi_radius") else 50.0
        eff = self._effective_scale()
        return max(1.0, val / eff) if eff > 0.0 else max(1.0, val)

    def _sync_canvas_overlay_visibility(self) -> None:
        if not hasattr(self, "combo_render_geometry"):
            return
        if not self._user_selected_geometry:
            self._auto_select_render_geometry()

    def set_scale_calibration(self, scale_factor: float, calibrated: bool) -> None:
        """Update physical scale calibration (µm/px) and Max Voronoi Radius units."""
        sf = float(scale_factor) if (scale_factor is not None and float(scale_factor) > 0) else 1.0
        is_cal = bool(calibrated and sf > 0)
        prev_cal = bool(self.scale_calibrated)
        prev_eff = self._effective_scale()
        new_eff = sf if is_cal else 1.0
        unit_transition = is_cal != prev_cal
        scale_changed = abs(new_eff - prev_eff) > 1e-12 or unit_transition
        ratio = (new_eff / prev_eff) if unit_transition else 1.0
        unit = "\u00b5m" if is_cal else "px"

        if hasattr(self, "spin_voronoi_radius"):
            self.spin_voronoi_radius.blockSignals(True)
            try:
                v_val = float(self.spin_voronoi_radius.value())
                self.spin_voronoi_radius.setDecimals(2 if is_cal else 1)
                self.spin_voronoi_radius.setSuffix(f" {unit}")
                if unit_transition and v_val > 0.0:
                    nv = v_val * ratio
                    self.spin_voronoi_radius.setValue(nv if is_cal else round(nv, 1))
            finally:
                self.spin_voronoi_radius.blockSignals(False)
        if hasattr(self, "lbl_voronoi_radius"):
            self.lbl_voronoi_radius.setText(f"Max Voronoi Radius ({unit}):")

        self.scale_factor = sf
        self.scale_calibrated = is_cal
        if scale_changed and self.last_result is not None:
            self.last_result = None
            clear_stale_studio_dialog(getattr(self, "popup_dialog", None))

    def _effective_sample_col(self, df: Optional[pd.DataFrame] = None) -> Optional[str]:
        target = self.df if df is None else df
        if target is not None and self._sample_col and self._sample_col in target.columns:
            return self._sample_col
        if target is not None and not target.empty:
            return find_sample_column(target)
        return self._sample_col

    def set_data(
        self,
        df: Optional[Any],
        markers: Optional[Sequence[str]] = None,
        celltype_col: str = "cell_type",
        scale_factor: Optional[float] = None,
        ctx: Any = None,
        scale_calibrated: Optional[bool] = None,
        sample_col: Optional[str] = None,
        donor_col: Optional[str] = None,
        image_shapes: Optional[Dict[str, Tuple[int, int]]] = None,
        group_map: Optional[Dict[str, str]] = None,
    ) -> None:
        """Bind single-cell table or AnnData, physical calibration scale, and viewer context."""
        if ctx is not None:
            self.ctx = ctx
        self._sample_col = (
            str(sample_col).strip()
            if (sample_col is not None and str(sample_col).strip())
            else None
        )
        self.donor_col = (
            str(donor_col).strip()
            if (donor_col is not None and str(donor_col).strip())
            else None
        )
        self._image_shapes = dict(image_shapes) if image_shapes is not None else None
        self.group_map = dict(group_map) if group_map is not None else None
        if df is None and self.ctx is not None and getattr(self.ctx, "state", None) is not None:
            df = _resolve_state_active_data(self.ctx.state)
        self.df = _coerce_df_input(df)
        self.markers = list(markers or [])
        self.celltype_col = celltype_col or "cell_type"

        ctx_state = getattr(self.ctx, "state", None) if self.ctx is not None else None
        sf, is_cal, _ = resolve_data_scale_calibration(
            df,
            scale_factor=scale_factor,
            scale_calibrated=scale_calibrated,
        )
        if not is_cal and scale_calibrated is None:
            if scale_factor is None:
                if ctx_state is not None and hasattr(ctx_state, "scale_calibrated"):
                    sf = float(getattr(ctx_state, "scale_factor", 1.0) or 1.0)
                    is_cal = bool(ctx_state.scale_calibrated)
                else:
                    sf, is_cal = float(self.scale_factor), bool(self.scale_calibrated)
            elif ctx_state is not None and bool(getattr(ctx_state, "scale_calibrated", False)):
                if abs(sf - float(getattr(ctx_state, "scale_factor", 1.0) or 1.0)) <= 1e-12:
                    is_cal = True

        self.set_scale_calibration(sf, is_cal)
        self._populate_parent_types()
        self.sync_rois_from_context()
        self._update_roi_info_label()
        self._auto_select_render_geometry()

        new_fp = compute_dataset_fingerprint(
            self.df,
            self.celltype_col,
            sample_col=self._effective_sample_col(self.df),
            donor_col=self.donor_col,
            scale_factor=self.scale_factor,
            scale_calibrated=self.scale_calibrated,
            group_map=self.group_map,
        )
        if self._data_fingerprint is not None and new_fp != self._data_fingerprint:
            self.last_result = None
            clear_stale_studio_dialog(self.popup_dialog)
        self._data_fingerprint = new_fp

        self._render_preview()

    def _populate_parent_types(self) -> None:
        prev_checked = set(self.get_parent_subset())
        self.list_parent_types.clear()
        if self.df is None or self.df.empty:
            return
        ct_col = self.celltype_col if self.celltype_col in self.df.columns else "cell_type"
        if ct_col not in self.df.columns:
            return
        types = sorted(self.df[ct_col].dropna().astype(str).unique().tolist())
        for ct in types:
            item = QListWidgetItem(ct)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            state = Qt.Checked if (not prev_checked or ct in prev_checked) else Qt.Unchecked
            item.setCheckState(state)
            self.list_parent_types.addItem(item)

    def _set_all_parent_checks(self, checked: bool) -> None:
        state = Qt.Checked if checked else Qt.Unchecked
        for idx in range(self.list_parent_types.count()):
            self.list_parent_types.item(idx).setCheckState(state)

    def get_parent_subset(self) -> List[str]:
        """Return currently checked cell types in the parent lineage selector."""
        selected: List[str] = []
        for idx in range(self.list_parent_types.count()):
            item = self.list_parent_types.item(idx)
            if item.checkState() == Qt.Checked:
                selected.append(item.text().strip())
        return selected

    def set_parent_subset(self, subset: Sequence[str]) -> None:
        """Programmatically check only cell types in *subset*."""
        target = {str(x) for x in subset}
        for idx in range(self.list_parent_types.count()):
            item = self.list_parent_types.item(idx)
            item.setCheckState(Qt.Checked if item.text() in target else Qt.Unchecked)

    def set_rois(self, rois: Sequence[ROISpec]) -> None:
        """Programmatically set compartment ``ROISpec`` objects."""
        self.rois = list(rois)
        self._update_roi_info_label()

    def sync_rois_from_context(self) -> List[ROISpec]:
        """Auto-sync active ROIs from ``ctx.density_rois``, sibling Density widget, or Viewer."""
        shared = getattr(self.ctx, "density_rois", None) if self.ctx is not None else None
        if shared:
            self.set_rois(list(shared))
            return list(self.rois)

        parent = self.parent()
        while parent is not None:
            dw = getattr(parent, "density_widget", None)
            if dw is not None and getattr(dw, "rois", None):
                self.set_rois(list(dw.rois))
                return list(self.rois)
            parent = parent.parent() if callable(getattr(parent, "parent", None)) else None

        viewer = getattr(self.ctx, "viewer", None) if self.ctx is not None else None
        if viewer is not None:
            cur_sample = getattr(
                getattr(self.ctx, "state", None), "current_sample_name", None
            )
            rois = extract_viewer_rois_by_sample(
                viewer,
                default_scale=self._effective_scale(),
                active_samples=self._active_scope_samples(),
                scope_mode=self._scope_mode,
                current_sample=cur_sample,
            )
            if rois:
                self.set_rois(rois)
        return list(self.rois)

    def import_rois_from_path(self, filepath: Union[str, Path]) -> List[ROISpec]:
        """Load compartment ``ROISpec`` entries from a JSON file."""
        with open(Path(filepath), "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        items = payload.get("rois", []) if isinstance(payload, dict) else payload
        loaded: List[ROISpec] = []
        for idx, item in enumerate(items or []):
            if not isinstance(item, dict):
                continue
            raw_mpp = item.get("microns_per_pixel")
            mpp = float(raw_mpp) if raw_mpp is not None else None
            loaded.append(
                ROISpec(
                    name=str(item.get("name", f"ROI_{idx + 1}")),
                    sample=item.get("sample"),
                    inclusion_polygons=[
                        np.asarray(p, dtype=float) for p in item.get("inclusion_polygons", [])
                    ],
                    exclusion_polygons=[
                        np.asarray(p, dtype=float) for p in item.get("exclusion_polygons", [])
                    ],
                    microns_per_pixel=mpp,
                    coordinate_unit=str(item.get("coordinate_unit", "px") or "px"),
                )
            )
        self.set_rois(loaded)
        return loaded

    def _on_denominator_changed(self, text: str) -> None:
        mode = denominator_mode_code_from_label(text)
        self.parent_container.setVisible(mode == "parent_lineage")
        self.roi_container.setVisible(mode == "roi_compartment")
        if mode == "roi_compartment":
            self.sync_rois_from_context()

    def compute_proportions(self) -> Optional[ProportionResult]:
        """Compute cell proportions, CLR matrix, and ecological diversity metrics."""
        if self.df is None or self.df.empty:
            self._render_preview()
            return None

        mode = denominator_mode_code_from_label(self.combo_denominator.currentText())
        parent_subset = self.get_parent_subset() if mode == "parent_lineage" else None

        if mode == "parent_lineage" and not parent_subset:
            QMessageBox.warning(
                self,
                "Parent Lineage Required",
                "Select at least one cell type for the Parent Lineage Subset denominator.",
            )
            return None

        effective_rois: Optional[List[ROISpec]] = None
        if mode == "roi_compartment":
            self.sync_rois_from_context()
            effective_rois = self._filter_rois_for_scope(self.rois)
            if not effective_rois:
                QMessageBox.warning(
                    self,
                    "ROIs Required",
                    "Define Tissue/ROI regions in the Density tab or Viewer matching the active scope.",
                )
                return None

        include_unassigned = (
            bool(self.chk_include_unassigned.isChecked())
            if hasattr(self, "chk_include_unassigned")
            else False
        )
        pseudocount = (
            float(self.spin_pseudocount.value())
            if hasattr(self, "spin_pseudocount")
            else 1e-4
        )
        eff_sample_col = self._effective_sample_col(self.df)
        eff_group_map = (
            dict(self.group_map)
            if self.group_map is not None
            else infer_sample_group_map(
                self.df,
                sample_col=eff_sample_col,
                cell_type_col=self.celltype_col,
            )
        )
        eff_donor_col = (
            self.donor_col if (self.donor_col and self.donor_col in self.df.columns) else None
        )
        self.last_result = compute_cell_proportions(
            self.df,
            cell_type_col=self.celltype_col,
            sample_col=eff_sample_col,
            donor_col=eff_donor_col,
            denominator_mode=mode,
            parent_subset=parent_subset,
            rois=effective_rois,
            scale_factor=self._effective_scale(),
            group_map=eff_group_map,
            pseudocount=pseudocount,
            include_unassigned=include_unassigned,
        )
        n_cells = int(self.last_result.metadata.get("n_cells", 0))
        n_samples = int(self.last_result.metadata.get("n_samples", 0))
        n_types = len(self.last_result.cell_types)
        iris_log(
            "IRIS-Analyzer",
            "Cell Proportion",
            f"Computed proportions (mode={mode}): "
            f"{n_samples} sample(s), {n_types} cell type(s), {n_cells:,} cells.",
            flush=True,
        )
        self._render_preview()
        if self.popup_dialog is not None and self.popup_dialog.isVisible():
            self.popup_dialog.update_data(self.last_result, ctx=self.ctx)
        return self.last_result

    def _render_preview(self) -> None:
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        if self.last_result is None or self.last_result.replicates_df.empty:
            cfg = PlotStyleConfig(theme="IRIS Dark")
            ax.set_facecolor(COLOR_WELL_BG)
            ax.text(
                0.5,
                0.5,
                "Load data and click 'Compute Proportions' to analyze.",
                color="#888888",
                ha="center",
                va="center",
                fontsize=10,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            apply_plot_style(self.figure, [ax], cfg)
            self.figure.patch.set_facecolor(COLOR_WELL_BG)
            ax.set_facecolor(COLOR_WELL_BG)
            self.canvas.draw_idle()
            return

        cfg = build_styled_plot_config(
            self.ctx,
            self.last_result.cell_types,
            theme="IRIS Dark",
        )
        _draw_stacked_composition(ax, self.last_result, cfg, compact=True)
        apply_plot_style(self.figure, [ax], cfg)
        self.figure.patch.set_facecolor(COLOR_WELL_BG)
        ax.set_facecolor(COLOR_WELL_BG)
        try:
            self.figure.tight_layout()
        except Exception:
            pass
        self.canvas.draw_idle()

    def clear_canvas_overlays(self) -> int:
        """Clear Proportion Voronoi and ROI compartment overlays from Napari."""
        return clear_canvas_overlays(self.ctx, "proportion")

    def show_overlay_on_canvas(self) -> List[Any]:
        """Render Local Diversity (Shannon) (mask/Voronoi/centroid) onto Napari."""
        self.clear_canvas_overlays()
        viewer = getattr(self.ctx, "viewer", None) if self.ctx is not None else None
        if viewer is None or self.df is None or self.df.empty:
            return []

        if not self._user_selected_geometry:
            self._auto_select_render_geometry()

        canvas_ctx = resolve_spatial_canvas_context(
            self.ctx,
            "proportion",
            df=self.df,
            scoped_samples=self._scoped_samples,
            default_scale=self.scale_factor,
            default_calibrated=self.scale_calibrated,
        )
        if self._image_shapes:
            for skey, hw in self._image_shapes.items():
                if str(skey) not in canvas_ctx.image_shapes_by_sample:
                    canvas_ctx.image_shapes_by_sample[str(skey)] = (int(hw[0]), int(hw[1]))
                nkey = normalize_sample_key(skey)
                if nkey and nkey not in canvas_ctx.image_shapes_by_sample:
                    canvas_ctx.image_shapes_by_sample[nkey] = (int(hw[0]), int(hw[1]))
        eff_geom = (
            normalize_render_geometry(
                self.combo_render_geometry.currentText(),
                ctx=self.ctx,
                df=self.df,
                scoped_samples=self._scoped_samples,
            )
            if hasattr(self, "combo_render_geometry")
            else select_best_available_geometry(
                self.ctx, self.df, scoped_samples=self._scoped_samples
            )
        )
        created = self._render_local_diversity_overlay(
            viewer, canvas_ctx, geometry=eff_geom
        )
        if created:
            _refresh_outer_contours_if_present(self.ctx)
        return created

    def _render_local_diversity_overlay(
        self,
        viewer: Any,
        canvas_ctx: Any,
        *,
        geometry: str = GEOMETRY_VORONOI,
    ) -> List[Any]:
        work_df = self.df.copy()
        s_col = self._effective_sample_col(work_df) or COL_SAMPLE
        if s_col in work_df.columns and canvas_ctx.active_samples:
            exact = set(canvas_ctx.active_samples)
            norm = {
                normalize_sample_key(s)
                for s in canvas_ctx.active_samples
                if normalize_sample_key(s)
            }
            s_series = work_df[s_col].astype(str).str.strip()
            mask = s_series.isin(exact) | s_series.map(normalize_sample_key).isin(norm)
            work_df = work_df.loc[mask].reset_index(drop=True)
        if work_df.empty:
            return []

        eff_scale = float(canvas_ctx.scale_val)
        ct_col = self.celltype_col if self.celltype_col in work_df.columns else "cell_type"
        radius_px = self._get_voronoi_radius_px()
        shannon = compute_local_shannon_diversity(
            work_df,
            cell_type_col=ct_col,
            sample_col=s_col if s_col in work_df.columns else None,
            k_neighbors=15,
            max_radius_px=radius_px,
            include_unassigned=bool(self.chk_include_unassigned.isChecked()),
        )
        vals_all = pd.to_numeric(shannon, errors="coerce").to_numpy(dtype=np.float64)
        finite_global = np.isfinite(vals_all)
        if not np.any(finite_global):
            return []
        vmin = float(np.min(vals_all[finite_global]))
        vmax = float(np.max(vals_all[finite_global]))

        if s_col in work_df.columns:
            sample_slices: Dict[str, np.ndarray] = {}
            s_vals = work_df[s_col].where(work_df[s_col].notna(), "Sample_0").astype(str).str.strip()
            s_vals = s_vals.replace("", "Sample_0")
            for s_name in dict.fromkeys(s_vals.tolist()):
                sample_slices[s_name] = np.flatnonzero((s_vals == s_name).to_numpy())
        else:
            sample_slices = {"Sample_0": np.arange(len(work_df), dtype=np.int64)}

        geom = normalize_render_geometry(
            geometry,
            ctx=self.ctx,
            df=work_df,
            scoped_samples=self._scoped_samples,
        )
        vor = None
        if geom == GEOMETRY_VORONOI:
            vor_radius_arg = (
                radius_px * eff_scale
                if canvas_ctx.calibrated
                else radius_px
            )
            vor = compute_clipped_voronoi_cells(
                work_df,
                sample_col=s_col if s_col in work_df.columns else COL_SAMPLE,
                x_col=COL_X,
                y_col=COL_Y,
                pixel_size_um=eff_scale,
                calibrated=bool(canvas_ctx.calibrated),
                max_cell_radius_um=vor_radius_arg,
                clip_polygons_yx_by_sample=canvas_ctx.clip_polygons_yx_by_sample or None,
                image_shapes_by_sample=canvas_ctx.image_shapes_by_sample or None,
                exclusion_polygons_yx_by_sample=canvas_ctx.exclusion_polygons_yx_by_sample or None,
            )

        created: List[Any] = []
        n_samples = len(sample_slices)
        multi = n_samples > 1

        for s_name, idx_arr in sample_slices.items():
            sub_df = work_df.iloc[idx_arr]
            sub_vals = vals_all[idx_arr]
            trans = canvas_ctx.translation_for(s_name)
            layer_name = (
                f"Local Diversity (Shannon) - {s_name}"
                if multi
                else "Local Diversity (Shannon)"
            )

            if geom == GEOMETRY_MASK and hasattr(viewer, "add_image"):
                mask_2d = resolve_sample_nuclear_mask(
                    self.ctx, s_name, total_candidates=max(1, n_samples)
                )
                if mask_2d is not None:
                    obj_ids = resolve_cell_mask_ids(mask_2d, sub_df)
                    valid_cells = (obj_ids > 0) & np.isfinite(sub_vals)
                    if np.any(valid_cells):
                        mask_vals = np.full(len(sub_df), np.nan, dtype=np.float64)
                        mask_vals[valid_cells] = sub_vals[valid_cells]
                        lyr = render_scalar_values_on_mask(
                            viewer,
                            mask_2d,
                            obj_ids,
                            mask_vals,
                            name=layer_name,
                            cmap_name="viridis",
                            vmin=vmin,
                            vmax=vmax,
                            opacity=0.80,
                            scale=(eff_scale, eff_scale),
                            translate=trans,
                        )
                        if lyr is not None:
                            register_spatial_overlay_layer(
                                self.ctx,
                                lyr,
                                sample_name=s_name,
                                tab_key="proportion",
                                base_name="Local Diversity (Shannon)",
                                legend_color="#21918C",
                                layer_type="image",
                                extra_metadata={
                                    "metric": "shannon_nats",
                                    "geometry": GEOMETRY_MASK,
                                    "max_radius_px": float(radius_px),
                                    "_iris_overlay": True,
                                    "_iris_colorbar_spec": {
                                        "title": "Shannon Diversity (nats)",
                                        "vmin": float(vmin),
                                        "vmax": float(vmax),
                                        "cmap": "viridis",
                                    },
                                },
                            )
                            created.append(lyr)

            elif geom == GEOMETRY_VORONOI and vor is not None and hasattr(viewer, "add_shapes"):
                vor_idx = vor.sample_slices.get(s_name, idx_arr)
                polys: List[np.ndarray] = []
                poly_vals: List[float] = []
                for idx in vor_idx:
                    poly = vor.polygons_yx[int(idx)]
                    val = float(vals_all[int(idx)])
                    if poly is None or len(poly) < 3 or not np.isfinite(val):
                        continue
                    polys.append(poly)
                    poly_vals.append(val)
                if polys:
                    rgba = map_values_to_rgba(
                        np.asarray(poly_vals, dtype=np.float64),
                        cmap_name="viridis",
                        vmin=vmin,
                        vmax=vmax,
                        alpha=0.68,
                    )
                    lyr = viewer.add_shapes(
                        polys,
                        shape_type="polygon",
                        face_color=rgba,
                        edge_color="#1F232B",
                        edge_width=0.5,
                        opacity=0.78,
                        name=layer_name,
                        scale=(eff_scale, eff_scale),
                        translate=trans,
                    )
                    register_spatial_overlay_layer(
                        self.ctx,
                        lyr,
                        sample_name=s_name,
                        tab_key="proportion",
                        base_name="Local Diversity (Shannon)",
                        legend_color="#21918C",
                        layer_type="shapes",
                        extra_metadata={
                            "metric": "shannon_nats",
                            "geometry": GEOMETRY_VORONOI,
                            "max_radius_px": float(radius_px),
                            "scalar_values": poly_vals,
                            "_iris_overlay": True,
                            "_iris_colorbar_spec": {
                                "title": "Shannon Diversity (nats)",
                                "vmin": float(vmin),
                                "vmax": float(vmax),
                                "cmap": "viridis",
                            },
                        },
                    )
                    created.append(lyr)

            elif (
                geom == GEOMETRY_CENTROID
                and hasattr(viewer, "add_points")
                and {COL_X, COL_Y}.issubset(sub_df.columns)
            ):
                xs = pd.to_numeric(sub_df[COL_X], errors="coerce").to_numpy(dtype=np.float64)
                ys = pd.to_numeric(sub_df[COL_Y], errors="coerce").to_numpy(dtype=np.float64)
                pt_ok = np.isfinite(xs) & np.isfinite(ys) & np.isfinite(sub_vals)
                if np.any(pt_ok):
                    pts_yx = np.column_stack([ys[pt_ok], xs[pt_ok]])
                    pt_vals = sub_vals[pt_ok]
                    rgba = map_values_to_rgba(
                        pt_vals,
                        cmap_name="viridis",
                        vmin=vmin,
                        vmax=vmax,
                        alpha=0.88,
                    )
                    lyr = viewer.add_points(
                        pts_yx,
                        face_color=rgba,
                        size=8.0,
                        opacity=0.88,
                        name=layer_name,
                        scale=(eff_scale, eff_scale),
                        translate=trans,
                    )
                    register_spatial_overlay_layer(
                        self.ctx,
                        lyr,
                        sample_name=s_name,
                        tab_key="proportion",
                        base_name="Local Diversity (Shannon)",
                        legend_color="#21918C",
                        layer_type="points",
                        extra_metadata={
                            "metric": "shannon_nats",
                            "geometry": GEOMETRY_CENTROID,
                            "max_radius_px": float(radius_px),
                            "scalar_values": pt_vals.tolist(),
                            "_iris_overlay": True,
                            "_iris_colorbar_spec": {
                                "title": "Shannon Diversity (nats)",
                                "vmin": float(vmin),
                                "vmax": float(vmax),
                                "cmap": "viridis",
                            },
                        },
                    )
                    created.append(lyr)

        if not created and geom == GEOMETRY_MASK:
            self.lbl_roi_info.setText(
                "No nuclear segmentation mask available for selected sample(s)."
            )
            return []

        iris_log(
            "IRIS-Analyzer",
            "Cell Proportion",
            f"Rendered Local Diversity (Shannon, geometry={geom}, radius={radius_px:.1f} px) across {len(created)} layer(s).",
            flush=True,
        )
        return created

    def _on_canvas_double_click(self, _event: Any) -> None:
        """Open Figure Studio on canvas double-click without returning a Qt value."""
        self.open_popup_window()

    def open_popup_window(self) -> Optional[CellProportionStudioDialog]:
        """Open or focus the interactive ``CellProportionStudioDialog`` Figure Studio window."""
        if self.last_result is None and self.df is not None and not self.df.empty:
            self.compute_proportions()
        if self.last_result is None:
            QMessageBox.information(
                self,
                "No Proportion Data",
                "Load single-cell data and run Compute Proportions first.",
            )
            return None

        if self.popup_dialog is None:
            self.popup_dialog = CellProportionStudioDialog(
                self.last_result,
                ctx=self.ctx,
                parent=self.window(),
            )
        else:
            self.popup_dialog.update_data(self.last_result, ctx=self.ctx)

        configure_dark_comboboxes(self.popup_dialog)
        self.popup_dialog.show()
        self.popup_dialog.raise_()
        self.popup_dialog.activateWindow()
        return self.popup_dialog

    def closeEvent(self, event: Any) -> None:
        """Close child Figure Studio dialog and clear Matplotlib figure resources."""
        if self.popup_dialog is not None:
            self.popup_dialog.close()
        self.figure.clear()
        super().closeEvent(event)

    def export_ui_state(self) -> Dict[str, Any]:
        """Export Proportions denominator mode, parent subset, pseudocount, and geometry."""
        return {
            "denominator": self.combo_denominator.currentText(),
            "include_unassigned": bool(self.chk_include_unassigned.isChecked()),
            "pseudocount": float(self.spin_pseudocount.value()),
            "parent_subset": self.get_parent_subset(),
            "render_geometry": self.combo_render_geometry.currentText(),
            "user_selected_geometry": bool(self._user_selected_geometry),
            "voronoi_radius": float(self.spin_voronoi_radius.value()),
        }

    def apply_ui_state(self, cfg: Dict[str, Any]) -> None:
        """Restore Proportions denominator mode, parent subset, pseudocount, and geometry."""
        if not isinstance(cfg, dict):
            return
        if "denominator" in cfg and self.combo_denominator.findText(str(cfg["denominator"])) >= 0:
            self.combo_denominator.setCurrentText(str(cfg["denominator"]))
        if "include_unassigned" in cfg:
            self.chk_include_unassigned.setChecked(bool(cfg["include_unassigned"]))
        if "pseudocount" in cfg and cfg["pseudocount"] is not None:
            self.spin_pseudocount.setValue(float(cfg["pseudocount"]))
        if isinstance(cfg.get("parent_subset"), list) and self.list_parent_types.count() > 0:
            self.set_parent_subset([str(x) for x in cfg["parent_subset"]])
        if "user_selected_geometry" in cfg:
            self._user_selected_geometry = bool(cfg["user_selected_geometry"])
        if "render_geometry" in cfg and cfg["render_geometry"]:
            if self._user_selected_geometry:
                self.combo_render_geometry.blockSignals(True)
                self.combo_render_geometry.setCurrentText(str(cfg["render_geometry"]))
                self.combo_render_geometry.blockSignals(False)
            else:
                self._auto_select_render_geometry()
        if "voronoi_radius" in cfg and cfg["voronoi_radius"] is not None:
            self.spin_voronoi_radius.blockSignals(True)
            self.spin_voronoi_radius.setValue(float(cfg["voronoi_radius"]))
            self.spin_voronoi_radius.blockSignals(False)


__all__ = [
    "DENOMINATOR_MODE_CHOICES",
    "DIVERSITY_VIEW_CHOICES",
    "denominator_mode_code_from_label",
    "CellProportionStudioDialog",
    "CellProportionWidget",
]
