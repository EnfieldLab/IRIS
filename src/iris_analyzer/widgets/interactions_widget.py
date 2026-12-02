"""IRIS Analyzer Pairwise Spatial Interaction Dock Widget and Figure Studio Dialog.

- Asynchronous spatial graph + stratified permutation testing via Napari thread_worker
- Global multi-sample canvas edge highlighting cap with Attraction (#FF6B6B) / Avoidance (#4DABF7) coloring
- Synced phenotype node colors, RGBA luminance-aware heatmap text contrast, and wider network margins
- Multi-tab Figure Studio built on TabbedPublicationStudioDialog with Source Data export
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch
from qtpy.QtCore import Signal
from qtpy.QtGui import QColor
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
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
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from scipy.cluster.hierarchy import leaves_list, linkage

from iris_analyzer.graph import (
    SpatialGraphResult,
    build_spatial_graph,
    extract_pair_edges_yx,
)
from iris_analyzer.interactions import InteractionResult, run_pairwise_interactions
from iris_analyzer.widgets.density_widget import (
    _layer_scale_and_translate,
    build_styled_plot_config,
    normalize_sample_key,
    resolve_ctx_celltype_colors,
)
from iris_common.logging import iris_log
from iris_common.schema import CELL_TYPE_ALIASES, COL_CELL_TYPE
from iris_common.widgets.publication_studio import (
    THEME_PRESETS,
    PlotStyleConfig,
    TabbedPublicationStudioDialog,
    format_significance_label,
    resolve_category_colors,
)
from iris_common.widgets.theme import (
    BUTTON_CTA,
    POPOUT_BUTTON_STYLE,
    SECTION_SUBTITLE_STYLE,
    SHARED_DARK_THEME,
    configure_independent_window,
    create_section_card,
    style_section_header,
)

GRAPH_MODE_SPECS: Dict[str, Tuple[str, int]] = {
    "Voronoi-Delaunay 1-Hop": ("delaunay", 1),
    "Voronoi-Delaunay 2-Hop": ("delaunay", 2),
    "Voronoi-Delaunay 3-Hop": ("delaunay", 3),
    "KNN (No Radius Cutoff)": ("knn", 1),
    "KNN + Radius (\u00b5m)": ("knn_radius", 1),
    "Fixed Radius (\u00b5m)": ("radius", 1),
}

ATTRACTION_EDGE_COLOR = "#FF6B6B"
AVOIDANCE_EDGE_COLOR = "#4DABF7"
NS_EDGE_COLOR = "#9AA4B2"


def _resolve_cell_type_col_safe(df: Optional[pd.DataFrame], preferred: str) -> str:
    """Resolve an existing cell-type column from *preferred* or canonical aliases."""
    if df is None or len(df.columns) == 0:
        return preferred or COL_CELL_TYPE
    if preferred in df.columns:
        return preferred
    lower_map = {str(c).strip().lower(): str(c) for c in df.columns}
    if preferred and preferred.lower() in lower_map:
        return lower_map[preferred.lower()]
    for alias in CELL_TYPE_ALIASES:
        if alias in df.columns and not pd.api.types.is_numeric_dtype(df[alias]):
            return alias
        if alias.lower() in lower_map:
            cand = lower_map[alias.lower()]
            if not pd.api.types.is_numeric_dtype(df[cand]):
                return cand
    return preferred or COL_CELL_TYPE


def _extract_unique_types(df: Optional[pd.DataFrame], col: str) -> List[str]:
    """Return sorted unique non-empty phenotype names in *df[col]*."""
    if df is None or col not in df.columns or df.empty:
        return []
    vals = df[col].astype("string").str.strip().dropna()
    return sorted({str(v) for v in vals if str(v)})


def _cluster_order(matrix: pd.DataFrame, symmetric: bool) -> Tuple[List[str], List[str]]:
    """Compute Ward hierarchical leaf ordering for matrix rows and columns."""
    rows = list(matrix.index)
    cols = list(matrix.columns)
    if len(rows) < 2 or len(cols) < 2:
        return rows, cols

    vals = np.nan_to_num(matrix.to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    try:
        if np.ptp(vals) <= 1e-12:
            return rows, cols
        row_link = linkage(vals, method="ward", metric="euclidean")
        row_order = [rows[i] for i in leaves_list(row_link)]
        if symmetric and rows == cols:
            return row_order, row_order
        col_link = linkage(vals.T, method="ward", metric="euclidean")
        col_order = [cols[i] for i in leaves_list(col_link)]
        return row_order, col_order
    except Exception:
        return rows, cols


def _resolve_diverging_cmap(palette_name: str, cmap_override: str = "Auto") -> str:
    """Resolve a diverging Matplotlib colormap name from style config overrides."""
    if cmap_override and cmap_override != "Auto" and cmap_override in plt.colormaps():
        return cmap_override
    if palette_name in ("RdBu_r", "coolwarm"):
        return palette_name
    if palette_name in ("viridis", "Viridis"):
        return "viridis"
    return "RdBu_r"


def _contrast_text_color(value: float, cmap_obj: Any, norm: Any) -> str:
    """Choose dark or light text color from the mapped RGBA luminance of *value*."""
    r, g, b, _ = cmap_obj(norm(value))
    lum = 0.2126 * float(r) + 0.7152 * float(g) + 0.0722 * float(b)
    return "#111111" if lum > 0.55 else "#FFFFFF"


def _style_colorbar(cbar: Any, config: PlotStyleConfig, label: str = "") -> None:
    """Style a Matplotlib Colorbar without running full axes spine/grid overrides."""
    preset = THEME_PRESETS.get(config.theme, THEME_PRESETS["IRIS Dark"])
    cax = cbar.ax
    cax.tick_params(
        colors=preset["tick_color"],
        labelsize=float(config.tick_size),
    )
    for lbl in cax.get_yticklabels():
        lbl.set_fontfamily(config.font_family)
        lbl.set_fontsize(float(config.tick_size))
        lbl.set_color(preset["tick_color"])
    if label:
        cbar.set_label(
            label,
            fontsize=float(config.label_size),
            fontfamily=config.font_family,
            color=preset["text_color"],
        )
    if hasattr(cbar, "outline") and cbar.outline is not None:
        cbar.outline.set_edgecolor(preset["spine_color"])
        cbar.outline.set_linewidth(max(0.5, float(config.spine_linewidth)))


class PairwiseInteractionStudioDialog(TabbedPublicationStudioDialog):
    """Multi-tab Figure Studio for pairwise spatial interaction results.

    - Tab 0: Clustered Z-Score / Log2FC Heatmap (luminance-aware cell text contrast)
    - Tab 1: Significance Bubble Matrix (-log10 q vs effect size)
    - Tab 2: Spatial Interaction Network (synced node colors, wide margin_x=0.85, external legend >=12 types)
    - Tab 3: Searchable and class-filterable Pairwise Table
    """

    def __init__(
        self,
        result: InteractionResult,
        style_config: Optional[PlotStyleConfig] = None,
        *,
        config: Optional[PlotStyleConfig] = None,
        ctx: Any = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        self._ctx: Any = ctx
        base_cfg = config if config is not None else style_config
        styled_cfg = build_styled_plot_config(
            ctx,
            result.cell_types,
            config=base_cfg,
            theme="IRIS Dark",
            palette_name="RdBu_r",
            width_mm=183.0,
            height_mm=130.0,
            dpi=300,
        )
        super().__init__(
            "Pairwise Interactions \u2014 Figure Studio",
            categories=result.cell_types,
            config=styled_cfg,
            log_submodule="Interactions",
            parent=parent,
        )
        configure_independent_window(self)
        self.result: InteractionResult = result

        tab0_hdr = QWidget()
        t0_bar = QHBoxLayout(tab0_hdr)
        t0_bar.setContentsMargins(0, 0, 0, 0)
        t0_bar.addWidget(QLabel("Metric:"))
        self.combo_heatmap_metric = QComboBox()
        self.combo_heatmap_metric.addItems(["Z-Score", "Log2 Fold Change"])
        self.combo_heatmap_metric.currentIndexChanged.connect(lambda _: self._render_tab_index(0))
        t0_bar.addWidget(self.combo_heatmap_metric)

        self.chk_heatmap_cluster = QCheckBox("Hierarchical Clustering")
        self.chk_heatmap_cluster.setChecked(True)
        self.chk_heatmap_cluster.toggled.connect(lambda _: self._render_tab_index(0))
        t0_bar.addWidget(self.chk_heatmap_cluster)

        self.chk_heatmap_stars = QCheckBox("Show Significance (*)")
        self.chk_heatmap_stars.setChecked(True)
        self.chk_heatmap_stars.toggled.connect(lambda _: self._render_tab_index(0))
        t0_bar.addWidget(self.chk_heatmap_stars)
        t0_bar.addStretch(1)
        self.add_plot_tab(
            "Clustered Z-Score / Log2FC Heatmap",
            self._render_heatmap_tab,
            header_widget=tab0_hdr,
        )

        tab1_hdr = QWidget()
        t1_bar = QHBoxLayout(tab1_hdr)
        t1_bar.setContentsMargins(0, 0, 0, 0)
        t1_bar.addWidget(QLabel("Color Metric:"))
        self.combo_bubble_metric = QComboBox()
        self.combo_bubble_metric.addItems(["Z-Score", "Log2 Fold Change"])
        self.combo_bubble_metric.currentIndexChanged.connect(lambda _: self._render_tab_index(1))
        t1_bar.addWidget(self.combo_bubble_metric)

        self.chk_bubble_cluster = QCheckBox("Match Clustered Order")
        self.chk_bubble_cluster.setChecked(True)
        self.chk_bubble_cluster.toggled.connect(lambda _: self._render_tab_index(1))
        t1_bar.addWidget(self.chk_bubble_cluster)
        t1_bar.addStretch(1)
        self.add_plot_tab(
            "Significance Bubble Matrix",
            self._render_bubble_tab,
            header_widget=tab1_hdr,
        )

        tab2_hdr = QWidget()
        t2_bar = QHBoxLayout(tab2_hdr)
        t2_bar.setContentsMargins(0, 0, 0, 0)
        t2_bar.addWidget(QLabel("Layout:"))
        self.combo_network_layout = QComboBox()
        self.combo_network_layout.addItems(["Circular", "Spring"])
        self.combo_network_layout.currentIndexChanged.connect(lambda _: self._render_tab_index(2))
        t2_bar.addWidget(self.combo_network_layout)

        self.chk_show_ns_edges = QCheckBox("Show Non-Significant Edges")
        self.chk_show_ns_edges.setChecked(False)
        self.chk_show_ns_edges.toggled.connect(lambda _: self._render_tab_index(2))
        t2_bar.addWidget(self.chk_show_ns_edges)

        t2_bar.addWidget(QLabel("Edge Width Scale:"))
        self.spin_edge_scale = QDoubleSpinBox()
        self.spin_edge_scale.setRange(0.5, 4.0)
        self.spin_edge_scale.setSingleStep(0.25)
        self.spin_edge_scale.setValue(1.5)
        self.spin_edge_scale.valueChanged.connect(lambda _: self._render_tab_index(2))
        t2_bar.addWidget(self.spin_edge_scale)
        t2_bar.addStretch(1)
        self.add_plot_tab(
            "Spatial Interaction Network",
            self._render_network_tab,
            header_widget=tab2_hdr,
        )

        tab3_widget = QWidget()
        t3_layout = QVBoxLayout(tab3_widget)
        t3_layout.setContentsMargins(6, 6, 6, 6)
        t3_layout.setSpacing(6)
        t3_bar = QHBoxLayout()
        t3_bar.addWidget(QLabel("Filter:"))
        self.edit_table_search = QLineEdit()
        self.edit_table_search.setPlaceholderText("Filter source or target cell type...")
        self.edit_table_search.textChanged.connect(self._populate_pairwise_table)
        t3_bar.addWidget(self.edit_table_search, 1)

        t3_bar.addWidget(QLabel("Class:"))
        self.combo_table_class = QComboBox()
        self.combo_table_class.addItems(
            ["All", "Attraction", "Avoidance", "Non-significant"]
        )
        self.combo_table_class.currentIndexChanged.connect(self._populate_pairwise_table)
        t3_bar.addWidget(self.combo_table_class)
        t3_layout.addLayout(t3_bar)

        self.pairwise_table = QTableWidget(0, 0)
        self.pairwise_table.setAlternatingRowColors(True)
        self.pairwise_table.setEditTriggers(QTableWidget.NoEditTriggers)
        t3_layout.addWidget(self.pairwise_table, 1)
        self.add_table_tab("Pairwise Table", tab3_widget)

        self.update_result(result)

    def current_figure(self) -> Figure:
        """Compatibility alias returning the active tab Matplotlib Figure."""
        return self.active_figure()

    def update_result(self, result: InteractionResult, *, ctx: Any = None) -> None:
        """Replace the active InteractionResult and refresh all views and payload."""
        if ctx is not None:
            self._ctx = ctx
        self.result = result

        ctx_colors = resolve_ctx_celltype_colors(self._ctx, result.cell_types)
        if ctx_colors:
            merged = dict(ctx_colors)
            merged.update(self.config.custom_colors)
            self.config.custom_colors = merged

        self._populate_pairwise_table()
        replicates = (
            result.replicates_df
            if not result.replicates_df.empty
            else None
        )
        self.set_export_payload(
            summary_df=result.pairwise_df,
            replicates_df=replicates,
            stats_df=None,
            metadata=result.metadata,
            categories=result.cell_types,
        )
        self.render_all_tabs()

    def render_all_tabs(self) -> None:
        """Render all plot tabs and update footer status with graph counts."""
        super().render_all_tabs()
        self.lbl_status.setText(
            f"{self.config.width_mm:.1f} x {self.config.height_mm:.1f} mm | "
            f"{self.config.dpi} DPI | Theme: {self.config.theme} | "
            f"Palette: {self.config.palette_name} | "
            f"Cells: {self.result.graph_result.n_cells} | "
            f"Edges: {self.result.graph_result.edge_count}"
        )

    def _render_tab_index(self, idx: int) -> None:
        super()._render_tab_index(idx)
        if idx == 2:
            info = self._plot_tabs.get(idx)
            if info is not None:
                fig: Figure = info["figure"]
                for ax in fig.axes:
                    ax.grid(False)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    for sp_name in ("bottom", "left", "top", "right"):
                        if sp_name in ax.spines:
                            ax.spines[sp_name].set_visible(False)
                info["canvas"].draw_idle()

    def _render_heatmap_tab(
        self,
        fig: Figure,
        config: PlotStyleConfig,
    ) -> List[Any]:
        ax = fig.add_subplot(111)
        use_z = self.combo_heatmap_metric.currentText() == "Z-Score"
        mat = self.result.z_matrix if use_z else self.result.log2fc_matrix
        if mat.empty:
            ax.text(0.5, 0.5, "No interaction matrix available.", ha="center", va="center")
            ax.set_xticks([])
            ax.set_yticks([])
            return [ax]

        is_sym = bool(self.result.metadata.get("symmetric", True))
        if self.chk_heatmap_cluster.isChecked():
            row_order, col_order = _cluster_order(mat, symmetric=is_sym)
        else:
            row_order, col_order = list(mat.index), list(mat.columns)

        ordered_mat = mat.loc[row_order, col_order]
        ordered_q = self.result.q_matrix.loc[row_order, col_order]
        vals = ordered_mat.to_numpy(dtype=np.float64)
        q_vals = ordered_q.to_numpy(dtype=np.float64)

        finite_vals = vals[np.isfinite(vals)]
        vmax = float(np.max(np.abs(finite_vals))) if finite_vals.size else 1.0
        if vmax <= 1e-9:
            vmax = 1.0

        cmap_name = _resolve_diverging_cmap(
            config.palette_name,
            getattr(config, "cmap_name", "Auto"),
        )
        cmap_obj = plt.get_cmap(cmap_name)
        norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
        im = ax.imshow(vals, cmap=cmap_obj, norm=norm, aspect="equal")

        n_r, n_c = vals.shape
        rot = config.tick_rotation if config.tick_rotation is not None else 45
        ha = "right" if rot and 0 < int(rot) < 90 else "center"
        ax.set_xticks(np.arange(n_c))
        ax.set_xticklabels(col_order, rotation=int(rot), ha=ha)
        ax.set_yticks(np.arange(n_r))
        ax.set_yticklabels(row_order)

        fdr_thr = float(self.result.metadata.get("fdr_threshold", 0.05))
        z_thr = float(self.result.metadata.get("z_threshold", 1.96))
        if self.chk_heatmap_stars.isChecked():
            z_ordered = self.result.z_matrix.loc[row_order, col_order].to_numpy(dtype=np.float64)
            for r_i in range(n_r):
                for c_j in range(n_c):
                    qv = float(q_vals[r_i, c_j])
                    zv = float(z_ordered[r_i, c_j])
                    if np.isfinite(qv) and qv < fdr_thr and abs(zv) >= z_thr:
                        stars = format_significance_label(qv, qv, mode="stars")
                        if stars != "ns":
                            v_cell = float(vals[r_i, c_j])
                            txt_c = _contrast_text_color(v_cell, cmap_obj, norm)
                            ax.text(
                                c_j,
                                r_i,
                                stars,
                                ha="center",
                                va="center",
                                fontsize=float(config.stat_size),
                                fontfamily=config.font_family,
                                fontweight="bold",
                                color=txt_c,
                            )

        if not config.title:
            ax.set_title(
                "Pairwise Spatial Interaction Z-Score"
                if use_z
                else "Pairwise Spatial Interaction Log2 Fold Change"
            )
        if not config.xlabel:
            ax.set_xlabel("Target Cell Type")
        if not config.ylabel:
            ax.set_ylabel("Source Cell Type")

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        _style_colorbar(
            cbar,
            config,
            label="Interaction Z-Score" if use_z else "Log2 Fold Change",
        )
        return [ax]

    def _render_bubble_tab(
        self,
        fig: Figure,
        config: PlotStyleConfig,
    ) -> List[Any]:
        ax = fig.add_subplot(111)
        use_z = self.combo_bubble_metric.currentText() == "Z-Score"
        mat = self.result.z_matrix if use_z else self.result.log2fc_matrix
        if mat.empty:
            ax.text(0.5, 0.5, "No interaction data available.", ha="center", va="center")
            ax.set_xticks([])
            ax.set_yticks([])
            return [ax]

        is_sym = bool(self.result.metadata.get("symmetric", True))
        if self.chk_bubble_cluster.isChecked():
            row_order, col_order = _cluster_order(mat, symmetric=is_sym)
        else:
            row_order, col_order = list(mat.index), list(mat.columns)

        ordered_val = mat.loc[row_order, col_order].to_numpy(dtype=np.float64)
        ordered_q = self.result.q_matrix.loc[row_order, col_order].to_numpy(dtype=np.float64)
        n_r, n_c = ordered_val.shape

        yy, xx = np.meshgrid(np.arange(n_r), np.arange(n_c), indexing="ij")
        flat_x = xx.ravel()
        flat_y = yy.ravel()
        flat_val = ordered_val.ravel()
        flat_q = np.clip(np.nan_to_num(ordered_q.ravel(), nan=1.0), 1e-10, 1.0)
        neg_log10_q = -np.log10(flat_q)

        max_nlq = max(float(np.max(neg_log10_q)), 2.0)
        sizes = 35.0 + 380.0 * (neg_log10_q / max_nlq)

        finite_vals = flat_val[np.isfinite(flat_val)]
        vmax = float(np.max(np.abs(finite_vals))) if finite_vals.size else 1.0
        if vmax <= 1e-9:
            vmax = 1.0

        cmap_name = _resolve_diverging_cmap(
            config.palette_name,
            getattr(config, "cmap_name", "Auto"),
        )
        norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)

        preset = THEME_PRESETS.get(config.theme, THEME_PRESETS["IRIS Dark"])
        fdr_thr = float(self.result.metadata.get("fdr_threshold", 0.05))
        sig_mask = flat_q < fdr_thr
        edge_colors = [
            preset["text_color"] if is_sig else preset["spine_color"]
            for is_sig in sig_mask
        ]
        line_widths = [1.2 if is_sig else 0.4 for is_sig in sig_mask]

        sc = ax.scatter(
            flat_x,
            flat_y,
            s=sizes,
            c=flat_val,
            cmap=cmap_name,
            norm=norm,
            edgecolors=edge_colors,
            linewidths=line_widths,
            alpha=0.92,
        )

        rot = config.tick_rotation if config.tick_rotation is not None else 45
        ha = "right" if rot and 0 < int(rot) < 90 else "center"
        ax.set_xlim(-0.6, n_c - 0.4)
        ax.set_ylim(n_r - 0.4, -0.6)
        ax.set_xticks(np.arange(n_c))
        ax.set_xticklabels(col_order, rotation=int(rot), ha=ha)
        ax.set_yticks(np.arange(n_r))
        ax.set_yticklabels(row_order)

        if not config.title:
            ax.set_title("Significance Bubble Matrix (-log10 q vs Effect)")
        if not config.xlabel:
            ax.set_xlabel("Target Cell Type")
        if not config.ylabel:
            ax.set_ylabel("Source Cell Type")

        ref_qs = [0.05, 0.01, 0.001]
        leg_handles = []
        for rq in ref_qs:
            nlq = -np.log10(rq)
            msz = np.sqrt(35.0 + 380.0 * (min(nlq, max_nlq) / max_nlq))
            leg_handles.append(
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    color="none",
                    markerfacecolor="#888888",
                    markeredgecolor=preset["text_color"],
                    markersize=float(msz) * 0.55,
                    label=f"q = {rq}",
                )
            )
        cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
        _style_colorbar(
            cbar,
            config,
            label="Interaction Z-Score" if use_z else "Log2 Fold Change",
        )
        ax.legend(
            handles=leg_handles,
            title="-log10(q)",
            bbox_to_anchor=(1.24, 1.0),
            loc="upper left",
            borderaxespad=0.0,
        )
        return [ax]

    def _render_network_tab(
        self,
        fig: Figure,
        config: PlotStyleConfig,
    ) -> List[Any]:
        ax = fig.add_subplot(111)
        cts = self.result.cell_types
        if not cts:
            ax.text(0.5, 0.5, "No cell types to display.", ha="center", va="center")
            ax.set_xticks([])
            ax.set_yticks([])
            return [ax]

        is_sym = bool(self.result.metadata.get("symmetric", True))
        graph = nx.Graph() if is_sym else nx.DiGraph()
        graph.add_nodes_from(cts)

        pw_df = self.result.pairwise_df
        show_ns = self.chk_show_ns_edges.isChecked()
        edge_scale = float(self.spin_edge_scale.value())

        edges_to_draw: List[Dict[str, Any]] = []
        self_loops: Dict[str, Tuple[str, float]] = {}

        seen_undir: set[Tuple[str, str]] = set()
        for row in pw_df.itertuples(index=False):
            src = str(row.source_type)
            tgt = str(row.target_type)
            cls_name = str(row.interaction_class)
            z_val = float(row.z_score) if np.isfinite(row.z_score) else 0.0

            if cls_name == "Non-significant" and not show_ns:
                continue

            if src == tgt:
                if cls_name != "Non-significant":
                    self_loops[src] = (cls_name, abs(z_val))
                continue

            if is_sym:
                key = (min(src, tgt), max(src, tgt))
                if key in seen_undir:
                    continue
                seen_undir.add(key)

            graph.add_edge(src, tgt, weight=max(abs(z_val), 0.1))
            edges_to_draw.append(
                {
                    "src": src,
                    "tgt": tgt,
                    "cls": cls_name,
                    "z": z_val,
                }
            )

        if self.combo_network_layout.currentText() == "Spring" and len(cts) > 1:
            pos = nx.spring_layout(graph, seed=42, k=1.2)
        else:
            pos = nx.circular_layout(graph)

        preset = THEME_PRESETS.get(config.theme, THEME_PRESETS["IRIS Dark"])
        node_palette_cfg = config.copy()
        if node_palette_cfg.palette_name in ("RdBu_r", "coolwarm", "Viridis", "viridis"):
            node_palette_cfg.palette_name = "Vibrant"
        node_colors = resolve_category_colors(cts, node_palette_cfg)

        attr_color = ATTRACTION_EDGE_COLOR
        avoid_color = AVOIDANCE_EDGE_COLOR
        ns_color = NS_EDGE_COLOR

        for edge in edges_to_draw:
            p0 = pos[edge["src"]]
            p1 = pos[edge["tgt"]]
            cls_name = edge["cls"]
            z_abs = min(abs(edge["z"]), 10.0)
            lw = (0.7 + 2.8 * (z_abs / 10.0)) * edge_scale
            if cls_name == "Attraction":
                ec, ls, alpha, zorder = attr_color, "-", 0.88, 2
            elif cls_name == "Avoidance":
                ec, ls, alpha, zorder = avoid_color, "--", 0.85, 2
            else:
                ec, ls, alpha, zorder = ns_color, ":", 0.25, 1
                lw = 0.8

            if is_sym:
                ax.plot(
                    [p0[0], p1[0]],
                    [p0[1], p1[1]],
                    color=ec,
                    linestyle=ls,
                    linewidth=lw,
                    alpha=alpha,
                    zorder=zorder,
                )
            else:
                arrow = FancyArrowPatch(
                    p0,
                    p1,
                    connectionstyle="arc3,rad=0.14",
                    arrowstyle="-|>",
                    mutation_scale=12,
                    color=ec,
                    linestyle=ls,
                    linewidth=lw,
                    alpha=alpha,
                    zorder=zorder,
                )
                ax.add_patch(arrow)

        xs = [float(pos[ct][0]) for ct in cts]
        ys = [float(pos[ct][1]) for ct in cts]
        cols = [node_colors[ct] for ct in cts]

        for ct in cts:
            if ct in self_loops:
                loop_cls, loop_z = self_loops[ct]
                ring_c = attr_color if loop_cls == "Attraction" else avoid_color
                ring_ls = "-" if loop_cls == "Attraction" else "--"
                ring = Circle(
                    (float(pos[ct][0]), float(pos[ct][1])),
                    radius=0.15,
                    fill=False,
                    edgecolor=ring_c,
                    linestyle=ring_ls,
                    linewidth=max(1.5, min(loop_z, 8.0) * 0.4),
                    zorder=3,
                )
                ax.add_patch(ring)

        ax.scatter(
            xs,
            ys,
            s=360,
            c=cols,
            edgecolors=preset["text_color"],
            linewidths=1.4,
            zorder=4,
        )

        cx = float(np.mean(xs)) if xs else 0.0
        cy = float(np.mean(ys)) if ys else 0.0
        use_external_legend = len(cts) >= 12

        for ct in cts:
            disp = config.custom_labels.get(ct, ct)
            px, py = float(pos[ct][0]), float(pos[ct][1])
            dx, dy = px - cx, py - cy
            norm_d = float(np.hypot(dx, dy))
            if norm_d > 1e-6:
                offset_r = 0.24 if use_external_legend else 0.22
                ox = px + (dx / norm_d) * offset_r
                oy = py + (dy / norm_d) * offset_r
                ha = "left" if dx > 0.25 else ("right" if dx < -0.25 else "center")
                va = "bottom" if dy > 0.2 else ("top" if dy < -0.2 else "center")
            else:
                ox, oy, ha, va = px, py + 0.18, "center", "bottom"
            ax.text(
                ox,
                oy,
                disp,
                ha=ha,
                va=va,
                fontsize=max(7.0, float(config.tick_size) - (1.0 if use_external_legend else 0.0)),
                fontfamily=config.font_family,
                fontweight="bold",
                color=preset["text_color"],
                zorder=5,
            )

        margin_x = 0.85
        margin_y = 0.55
        x_min, x_max = (min(xs) - margin_x, max(xs) + margin_x) if xs else (-1.0, 1.0)
        y_min, y_max = (min(ys) - margin_y, max(ys) + margin_y) if ys else (-1.0, 1.0)
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_aspect("equal", adjustable="box")

        handles = [
            Line2D([0], [0], color=attr_color, lw=2.2, ls="-", label="Attraction (Z > 0)"),
            Line2D([0], [0], color=avoid_color, lw=2.2, ls="--", label="Avoidance (Z < 0)"),
        ]
        if show_ns:
            handles.append(
                Line2D([0], [0], color=ns_color, lw=1.2, ls=":", label="Non-significant")
            )
        if use_external_legend:
            for ct in cts:
                disp = config.custom_labels.get(ct, ct)
                handles.append(
                    Line2D(
                        [0],
                        [0],
                        marker="o",
                        color="none",
                        markerfacecolor=node_colors[ct],
                        markeredgecolor=preset["text_color"],
                        markersize=7.5,
                        label=disp,
                    )
                )
            ax.legend(
                handles=handles,
                bbox_to_anchor=(1.02, 1.0),
                loc="upper left",
                borderaxespad=0.0,
                frameon=True,
                ncol=1,
            )
        else:
            ax.legend(handles=handles, loc="upper right", frameon=True)

        if not config.title:
            ax.set_title("Spatial Cell-Type Interaction Network")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp_name in ("bottom", "left", "top", "right"):
            if sp_name in ax.spines:
                ax.spines[sp_name].set_visible(False)
        return [ax]

    def _populate_pairwise_table(self) -> None:
        df = self.result.pairwise_df
        if df is None or df.empty:
            self.pairwise_table.setRowCount(0)
            self.pairwise_table.setColumnCount(0)
            return

        query = self.edit_table_search.text().strip().lower()
        cls_filter = self.combo_table_class.currentText()

        view = df.copy()
        if query:
            mask = (
                view["source_type"].astype(str).str.lower().str.contains(query, regex=False)
                | view["target_type"].astype(str).str.lower().str.contains(query, regex=False)
            )
            view = view[mask]
        if cls_filter != "All":
            view = view[view["interaction_class"] == cls_filter]

        self.pairwise_table.setSortingEnabled(False)
        self.pairwise_table.setRowCount(len(view))
        self.pairwise_table.setColumnCount(len(view.columns))
        self.pairwise_table.setHorizontalHeaderLabels([str(c) for c in view.columns])

        for r_idx, row_vals in enumerate(view.itertuples(index=False, name=None)):
            cls_name = str(row_vals[-1])
            for c_idx, val in enumerate(row_vals):
                if isinstance(val, (float, np.floating)):
                    if not np.isfinite(val):
                        text = ""
                    elif abs(float(val)) < 1e-3 and float(val) != 0.0:
                        text = f"{float(val):.2e}"
                    else:
                        text = f"{float(val):.4f}"
                else:
                    text = str(val)
                item = QTableWidgetItem(text)
                if cls_name == "Attraction":
                    item.setForeground(QColor("#FF8A75"))
                elif cls_name == "Avoidance":
                    item.setForeground(QColor("#75B8FF"))
                self.pairwise_table.setItem(r_idx, c_idx, item)

        self.pairwise_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.pairwise_table.setSortingEnabled(True)


class PairwiseInteractionsWidget(QWidget):
    """Dockable widget for configuring and running pairwise spatial interaction analysis.

    - Supports Delaunay (1/2/3-hop), KNN, KNN+Radius, and Fixed Radius spatial graphs
    - Defaults Delaunay max edge to 100.0 px (rescaled to physical um) and 1000 permutations
    - Executes asynchronously via ``ctx.track_worker`` with safe synchronous fallback
    - Highlights Attraction (#FF6B6B) and Avoidance (#4DABF7) canvas edges with global cap
    """

    analysisCompleted = Signal(object)
    edgesHighlighted = Signal(object)

    def __init__(self, parent: Optional[QWidget] = None, ctx: Any = None) -> None:
        super().__init__(parent)
        self.df: Optional[pd.DataFrame] = None
        self.markers: List[str] = []
        self.celltype_col: str = COL_CELL_TYPE
        self.scale_factor: float = 1.0
        self.scale_calibrated: bool = False
        self.ctx: Any = ctx
        self.last_result: Optional[InteractionResult] = None
        self.last_graph: Optional[SpatialGraphResult] = None
        self.last_highlighted_edges: Optional[np.ndarray] = None
        self.popup_dialog: Optional[PairwiseInteractionStudioDialog] = None

        self.setStyleSheet(SHARED_DARK_THEME)
        self._build_ui()
        state = getattr(self.ctx, "state", None) if self.ctx is not None else None
        if state is not None and hasattr(state, "scale_calibrated"):
            self.set_scale_calibration(
                getattr(state, "scale_factor", 1.0),
                bool(getattr(state, "scale_calibrated", False)),
            )
        self._sync_parameter_visibility()
        self._render_empty_preview()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        content = QWidget()
        root = QVBoxLayout(content)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(12)

        config_box, cb_layout = create_section_card("Spatial Graph & Permutation Test")

        form = QFormLayout()
        form.setSpacing(6)

        self.combo_graph_mode = QComboBox()
        self.combo_graph_mode.addItems(list(GRAPH_MODE_SPECS.keys()))
        form.addRow("Graph Mode:", self.combo_graph_mode)

        self.chk_exact_ring = QCheckBox("Exact Geodesic Ring (d = hop)")
        self.chk_exact_ring.setChecked(True)
        self.lbl_exact_ring = QLabel("Ring Mode:")
        form.addRow(self.lbl_exact_ring, self.chk_exact_ring)

        self.spin_max_edge = QDoubleSpinBox()
        self.spin_max_edge.setRange(0.0, 100000.0)
        self.spin_max_edge.setDecimals(1)
        self.spin_max_edge.setSingleStep(10.0)
        self.spin_max_edge.setSpecialValueText("Off (None)")
        self.spin_max_edge.setValue(100.0)
        self.spin_max_edge.setSuffix(" px")
        self.lbl_max_edge = QLabel("Max Edge (px):")
        form.addRow(self.lbl_max_edge, self.spin_max_edge)

        self.spin_k = QSpinBox()
        self.spin_k.setRange(1, 200)
        self.spin_k.setValue(10)
        self.lbl_k = QLabel("K Neighbors:")
        form.addRow(self.lbl_k, self.spin_k)

        self.spin_radius = QDoubleSpinBox()
        self.spin_radius.setRange(0.1, 100000.0)
        self.spin_radius.setDecimals(1)
        self.spin_radius.setSingleStep(5.0)
        self.spin_radius.setValue(50.0)
        self.spin_radius.setSuffix(" px")
        self.lbl_radius = QLabel("Radius (px):")
        form.addRow(self.lbl_radius, self.spin_radius)

        self.spin_permutations = QSpinBox()
        self.spin_permutations.setRange(50, 5000)
        self.spin_permutations.setSingleStep(50)
        self.spin_permutations.setValue(1000)
        form.addRow("Permutations:", self.spin_permutations)

        self.spin_fdr = QDoubleSpinBox()
        self.spin_fdr.setRange(0.001, 0.50)
        self.spin_fdr.setDecimals(3)
        self.spin_fdr.setSingleStep(0.01)
        self.spin_fdr.setValue(0.05)
        form.addRow("FDR Threshold:", self.spin_fdr)
        self.combo_graph_mode.currentTextChanged.connect(self._sync_parameter_visibility)

        cb_layout.addLayout(form)

        self.btn_run = QPushButton("Run Interaction Analysis")
        self.btn_run.setStyleSheet(BUTTON_CTA)
        self.btn_run.setMinimumHeight(28)
        self.btn_run.clicked.connect(lambda: self.run_analysis())
        cb_layout.addWidget(self.btn_run)

        root.addWidget(config_box)

        edge_box, edge_layout = create_section_card("Canvas Edge Highlighting")

        pair_row = QHBoxLayout()
        pair_row.setSpacing(8)
        pair_row.addWidget(QLabel("Source:"))
        self.combo_source_type = QComboBox()
        pair_row.addWidget(self.combo_source_type, 1)
        pair_row.addWidget(QLabel("Target:"))
        self.combo_target_type = QComboBox()
        pair_row.addWidget(self.combo_target_type, 1)
        edge_layout.addLayout(pair_row)

        self.btn_highlight_edges = QPushButton("Highlight Interacting Pairs on Canvas")
        self.btn_highlight_edges.setMinimumHeight(28)
        self.btn_highlight_edges.clicked.connect(self.highlight_edges_on_canvas)
        edge_layout.addWidget(self.btn_highlight_edges)
        root.addWidget(edge_box)

        plot_box, plot_layout = create_section_card(margins=(10, 6, 10, 10), spacing=8)

        hdr_row = QHBoxLayout()
        lbl_title = QLabel("Interaction Z-Score Matrix")
        style_section_header(lbl_title, subtitle=False)
        hdr_row.addWidget(lbl_title)
        hdr_row.addStretch(1)

        self.btn_popout = QPushButton("\u2922 Pop-up Window")
        self.btn_popout.setStyleSheet(POPOUT_BUTTON_STYLE)
        self.btn_popout.setToolTip("Open Pairwise Interactions Figure Studio")
        self.btn_popout.clicked.connect(self.open_popup_window)
        hdr_row.addWidget(self.btn_popout)
        plot_layout.addLayout(hdr_row)

        self.figure = Figure(figsize=(5.5, 4.2), dpi=100)
        self.figure.patch.set_facecolor("#14161d")
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.canvas.setMinimumHeight(240)
        self.canvas.setToolTip("Double-click to open Pairwise Interactions Figure Studio")
        self.canvas.mouseDoubleClickEvent = lambda _event: self.open_popup_window()
        plot_layout.addWidget(self.canvas, 1)

        self.lbl_status = QLabel("Load single-cell data to analyze spatial interactions.")
        self.lbl_status.setStyleSheet(SECTION_SUBTITLE_STYLE)
        self.lbl_status.setWordWrap(True)
        plot_layout.addWidget(self.lbl_status)

        root.addWidget(plot_box, 1)
        scroll.setWidget(content)
        outer.addWidget(scroll, 1)

    def _sync_parameter_visibility(self) -> None:
        label = self.combo_graph_mode.currentText()
        mode, hop = GRAPH_MODE_SPECS.get(label, ("delaunay", 1))

        show_ring = mode == "delaunay" and hop >= 2
        show_max_edge = mode == "delaunay"
        show_k = mode in ("knn", "knn_radius")
        show_radius = mode in ("knn_radius", "radius")

        self.lbl_exact_ring.setVisible(show_ring)
        self.chk_exact_ring.setVisible(show_ring)
        self.lbl_max_edge.setVisible(show_max_edge)
        self.spin_max_edge.setVisible(show_max_edge)
        self.lbl_k.setVisible(show_k)
        self.spin_k.setVisible(show_k)
        self.lbl_radius.setVisible(show_radius)
        self.spin_radius.setVisible(show_radius)

    def set_scale_calibration(self, scale_factor: float, calibrated: bool) -> None:
        """Update physical scale (µm/px) and rescale spatial graph distances between px and µm."""
        sf = float(scale_factor) if (scale_factor and float(scale_factor) > 0) else 1.0
        is_cal = bool(calibrated and sf > 0)
        prev_eff = self.scale_factor if self.scale_calibrated else 1.0
        new_eff = sf if is_cal else 1.0
        ratio = new_eff / prev_eff

        unit = "\u00b5m" if is_cal else "px"
        decimals = 2 if is_cal else 1

        for spin in (self.spin_radius, self.spin_max_edge):
            spin.blockSignals(True)
            try:
                val = float(spin.value())
                spin.setDecimals(decimals)
                spin.setSuffix(f" {unit}")
                if val > 0.0:
                    new_val = val * ratio
                    if not is_cal:
                        new_val = round(new_val, 1)
                    spin.setValue(new_val)
            finally:
                spin.blockSignals(False)

        self.lbl_max_edge.setText(f"Max Edge ({unit}):")
        self.lbl_radius.setText(f"Radius ({unit}):")
        self.scale_factor = sf
        self.scale_calibrated = is_cal

    def set_data(
        self,
        df: Optional[pd.DataFrame],
        markers: Optional[Sequence[str]] = None,
        celltype_col: str = "cell_type",
        scale_factor: Optional[float] = None,
        ctx: Any = None,
        scale_calibrated: Optional[bool] = None,
    ) -> None:
        """Set active single-cell DataFrame, phenotype column, scale factor, and context."""
        self.df = df
        if markers is not None:
            self.markers = list(markers)
        self.celltype_col = _resolve_cell_type_col_safe(df, celltype_col)
        if ctx is not None:
            self.ctx = ctx

        ctx_state = getattr(ctx, "state", None) if ctx is not None else None
        if scale_factor is None:
            if ctx_state is not None and getattr(ctx_state, "scale_factor", None):
                sf = float(ctx_state.scale_factor)
            else:
                sf = float(self.scale_factor)
        else:
            sf = float(scale_factor) if (scale_factor and float(scale_factor) > 0) else 1.0

        if scale_calibrated is not None:
            is_cal = bool(scale_calibrated)
        elif ctx_state is not None and hasattr(ctx_state, "scale_calibrated"):
            state_sf = float(getattr(ctx_state, "scale_factor", 1.0) or 1.0)
            if sf != 1.0 and abs(sf - state_sf) > 1e-12:
                is_cal = True
            else:
                is_cal = bool(ctx_state.scale_calibrated)
        elif sf != 1.0:
            is_cal = True
        else:
            is_cal = bool(self.scale_calibrated)

        self.set_scale_calibration(sf, is_cal)

        types = _extract_unique_types(self.df, self.celltype_col)
        self.combo_source_type.blockSignals(True)
        self.combo_target_type.blockSignals(True)
        self.combo_source_type.clear()
        self.combo_target_type.clear()
        self.combo_source_type.addItems(types)
        self.combo_target_type.addItems(types)
        if len(types) >= 2:
            self.combo_target_type.setCurrentIndex(1)
        self.combo_source_type.blockSignals(False)
        self.combo_target_type.blockSignals(False)

        n_rows = len(self.df) if self.df is not None else 0
        if self.last_graph is not None and (self.df is None or self.last_graph.n_cells != n_rows):
            self.last_graph = None
            self.last_result = None
            self.last_highlighted_edges = None
            self._render_empty_preview()

        self.lbl_status.setText(
            f"Ready: {n_rows} cells, {len(types)} cell types."
            if n_rows > 0
            else "No cells loaded."
        )

    def _current_graph_kwargs(self) -> Dict[str, Any]:
        label = self.combo_graph_mode.currentText()
        mode, hop = GRAPH_MODE_SPECS.get(label, ("delaunay", 1))
        max_edge_val = float(self.spin_max_edge.value())
        max_edge_um = max_edge_val if (mode == "delaunay" and max_edge_val > 0.0) else None
        return {
            "mode": mode,
            "hop": hop,
            "exact_ring": bool(self.chk_exact_ring.isChecked()),
            "k": int(self.spin_k.value()),
            "radius_um": float(self.spin_radius.value()),
            "max_edge_um": max_edge_um,
            "microns_per_pixel": float(self.scale_factor) if self.scale_calibrated else 1.0,
        }

    def run_analysis(self, *, sync: Optional[bool] = None) -> Optional[InteractionResult]:
        """Run pairwise spatial interaction testing (async via Napari if available)."""
        if self.df is None or self.df.empty:
            self.lbl_status.setText("No single-cell data available.")
            return None

        df_snap = self.df.copy()
        ct_col = self.celltype_col
        kwargs = self._current_graph_kwargs()
        n_perm = int(self.spin_permutations.value())
        fdr_thr = float(self.spin_fdr.value())
        mode_label = self.combo_graph_mode.currentText()

        def _run() -> InteractionResult:
            return run_pairwise_interactions(
                df_snap,
                cell_type_col=ct_col,
                n_permutations=n_perm,
                fdr_threshold=fdr_thr,
                group_map=None,
                **kwargs,
            )

        has_tracker = (
            self.ctx is not None
            and hasattr(self.ctx, "track_worker")
            and callable(self.ctx.track_worker)
        )
        use_async = (not sync) if sync is not None else bool(has_tracker)

        if use_async and has_tracker:
            from napari.qt import thread_worker

            self.btn_run.setEnabled(False)
            self.btn_run.setText("Analyzing...")

            @thread_worker
            def _worker():
                return _run()

            worker = _worker()
            worker.returned.connect(
                lambda res, ml=mode_label, np_=n_perm: self._on_analysis_complete(res, ml, np_)
            )
            self.ctx.track_worker(
                worker,
                on_error=self._on_analysis_error,
                error_title="Interaction Error",
                error_prefix="Failed to compute pairwise spatial interactions",
            )
            worker.start()
            return None

        try:
            res = _run()
        except Exception as exc:
            self._on_analysis_error(exc)
            return None
        self._on_analysis_complete(res, mode_label, n_perm)
        return res

    def _on_analysis_complete(
        self,
        res: InteractionResult,
        mode_label: str,
        n_perm: int,
    ) -> None:
        self.btn_run.setEnabled(True)
        self.btn_run.setText("Run Interaction Analysis")
        self.last_result = res
        self.last_graph = res.graph_result
        self._render_compact_heatmap(res)

        n_attr = int((res.pairwise_df["interaction_class"] == "Attraction").sum())
        n_avoid = int((res.pairwise_df["interaction_class"] == "Avoidance").sum())
        n_samples = len(res.graph_result.sample_slices) or 1
        iris_log(
            "IRIS-Analyzer",
            "Interactions",
            f"Ran {mode_label} ({n_perm} perms): {n_samples} sample(s), "
            f"{res.graph_result.n_cells:,} cells, {res.graph_result.edge_count:,} edges, "
            f"{n_attr} Attraction / {n_avoid} Avoidance pairs.",
            flush=True,
        )
        self.lbl_status.setText(
            f"{res.graph_result.n_cells} cells | {res.graph_result.edge_count} edges | "
            f"{n_attr} Attraction, {n_avoid} Avoidance pairs"
        )

        if self.popup_dialog is not None and self.popup_dialog.isVisible():
            self.popup_dialog.update_result(res, ctx=self.ctx)

        self.analysisCompleted.emit(res)

    def _on_analysis_error(self, exc: Exception) -> None:
        self.btn_run.setEnabled(True)
        self.btn_run.setText("Run Interaction Analysis")
        self.lbl_status.setText(f"Analysis error: {exc}")
        iris_log(
            "IRIS-Analyzer",
            "Interactions",
            f"Analysis failed: {exc}",
            level="ERROR",
            flush=True,
        )

    def _render_empty_preview(self) -> None:
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        ax.set_facecolor("#14161d")
        ax.text(
            0.5,
            0.5,
            "Run Interaction Analysis to preview Z-score matrix",
            ha="center",
            va="center",
            color="#999999",
            fontsize=10,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        self.canvas.draw_idle()

    def _render_compact_heatmap(self, result: InteractionResult) -> None:
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        ax.set_facecolor("#14161d")

        z_mat = result.z_matrix
        if z_mat.empty:
            self._render_empty_preview()
            return

        vals = z_mat.to_numpy(dtype=np.float64)
        q_vals = result.q_matrix.to_numpy(dtype=np.float64)
        finite = vals[np.isfinite(vals)]
        vmax = float(np.max(np.abs(finite))) if finite.size else 1.0
        if vmax <= 1e-9:
            vmax = 1.0

        cmap_obj = plt.get_cmap("RdBu_r")
        norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
        im = ax.imshow(vals, cmap=cmap_obj, norm=norm, aspect="equal")

        labels = list(z_mat.columns)
        ax.set_xticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right", color="#E0E0E0", fontsize=8)
        ax.set_yticks(np.arange(len(labels)))
        ax.set_yticklabels(labels, color="#E0E0E0", fontsize=8)

        fdr_thr = float(result.metadata.get("fdr_threshold", 0.05))
        z_thr = float(result.metadata.get("z_threshold", 1.96))
        for r_i in range(vals.shape[0]):
            for c_j in range(vals.shape[1]):
                qv = float(q_vals[r_i, c_j])
                zv = float(vals[r_i, c_j])
                if np.isfinite(qv) and qv < fdr_thr and abs(zv) >= z_thr:
                    stars = format_significance_label(qv, qv, mode="stars")
                    if stars != "ns":
                        txt_c = _contrast_text_color(zv, cmap_obj, norm)
                        ax.text(
                            c_j,
                            r_i,
                            stars,
                            ha="center",
                            va="center",
                            color=txt_c,
                            fontsize=8,
                            fontweight="bold",
                        )

        cbar = self.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(colors="#D0D4DE", labelsize=8)
        cbar.set_label("Z-Score", color="#E0E0E0", fontsize=9)
        for spine in ax.spines.values():
            spine.set_color("#4A5162")

        try:
            self.figure.tight_layout()
        except Exception:
            pass
        self.canvas.draw_idle()

    def _resolve_pair_edge_style(self, src_type: str, tgt_type: str) -> Tuple[str, str]:
        """Return ``(hex_edge_color, interaction_class)`` for ``(src_type, tgt_type)``."""
        if self.last_result is None or self.last_result.pairwise_df.empty:
            return "#00E5FF", "Uncomputed"

        pw = self.last_result.pairwise_df
        match = pw[(pw["source_type"] == src_type) & (pw["target_type"] == tgt_type)]
        if match.empty and bool(self.last_result.metadata.get("symmetric", True)):
            match = pw[(pw["source_type"] == tgt_type) & (pw["target_type"] == src_type)]
        if match.empty:
            return "#00E5FF", "Unknown"

        cls_name = str(match["interaction_class"].iloc[0])
        if cls_name == "Attraction":
            return ATTRACTION_EDGE_COLOR, cls_name
        if cls_name == "Avoidance":
            return AVOIDANCE_EDGE_COLOR, cls_name
        return NS_EDGE_COLOR, cls_name

    def highlight_edges_on_canvas(self) -> np.ndarray:
        """Extract globally capped pair segments and render them on the Napari viewer."""
        if self.df is None or self.df.empty:
            return np.empty((0, 2, 2), dtype=np.float64)

        src_type = self.combo_source_type.currentText().strip()
        tgt_type = self.combo_target_type.currentText().strip()
        if not src_type or not tgt_type or self.celltype_col not in self.df.columns:
            return np.empty((0, 2, 2), dtype=np.float64)

        if self.last_result is not None and self.last_result.graph_result.n_cells == len(self.df):
            graph_res = self.last_result.graph_result
        elif self.last_graph is not None and self.last_graph.n_cells == len(self.df):
            graph_res = self.last_graph
        else:
            graph_res = build_spatial_graph(self.df, **self._current_graph_kwargs())
            self.last_graph = graph_res

        ct_series = self.df[self.celltype_col].astype(str).str.strip()
        src_mask = (ct_series == src_type).to_numpy()
        tgt_mask = (ct_series == tgt_type).to_numpy()

        n_samples = len(graph_res.sample_slices) or 1
        max_per_sample = max(25, 5000 // max(1, n_samples))

        segments, render_segs, has_translation = self._extract_capped_segments(
            graph_res,
            src_mask,
            tgt_mask,
            max_per_sample=max_per_sample,
        )
        self.last_highlighted_edges = segments
        self.edgesHighlighted.emit(segments)

        edge_color, cls_name = self._resolve_pair_edge_style(src_type, tgt_type)
        viewer = getattr(self.ctx, "viewer", None) if self.ctx is not None else None
        if viewer is not None and hasattr(viewer, "layers") and hasattr(viewer, "add_shapes"):
            to_remove = [
                lyr
                for lyr in list(viewer.layers)
                if getattr(lyr, "name", "").startswith("Interaction Edges")
                or (
                    isinstance(getattr(lyr, "metadata", None), dict)
                    and lyr.metadata.get("layer_type") == "interaction_edges"
                )
            ]
            for lyr in to_remove:
                viewer.layers.remove(lyr)

            if len(render_segs) > 0:
                layer_name = f"Interaction Edges: {src_type} <-> {tgt_type}"
                eff_scale = float(self.scale_factor) if self.scale_calibrated else 1.0
                scale_tuple = (1.0, 1.0) if has_translation else (eff_scale, eff_scale)
                viewer.add_shapes(
                    render_segs,
                    shape_type="line",
                    edge_color=edge_color,
                    edge_width=1.5,
                    name=layer_name,
                    scale=scale_tuple,
                    metadata={
                        "layer_type": "interaction_edges",
                        "source_type": src_type,
                        "target_type": tgt_type,
                        "interaction_class": cls_name,
                    },
                )

        self.lbl_status.setText(
            f"Highlighted {len(segments)} edges ({src_type} <-> {tgt_type}, {cls_name})."
        )
        iris_log(
            "IRIS-Analyzer",
            "Interactions",
            f"Highlighted {len(segments)} canvas edge(s) for {src_type} <-> {tgt_type} "
            f"({cls_name}) across {n_samples} sample(s).",
            flush=True,
        )
        return segments

    def _extract_capped_segments(
        self,
        graph_res: SpatialGraphResult,
        src_mask: np.ndarray,
        tgt_mask: np.ndarray,
        *,
        max_per_sample: int,
    ) -> Tuple[np.ndarray, np.ndarray, bool]:
        """Extract globally capped per-sample local and translated world edge segments."""
        eff_scale = float(self.scale_factor) if self.scale_calibrated else 1.0
        translations: Dict[str, Tuple[float, float]] = {}
        viewer = getattr(self.ctx, "viewer", None)
        if viewer is not None and hasattr(viewer, "layers"):
            for lyr in viewer.layers:
                lname = str(getattr(lyr, "name", ""))
                if lname.startswith("Bounds - "):
                    s_name = lname[len("Bounds - ") :].strip()
                    _, (ty, tx) = _layer_scale_and_translate(lyr, default_scale=eff_scale)
                    if abs(ty) > 1e-9 or abs(tx) > 1e-9:
                        translations[s_name] = (ty, tx)
                        norm = normalize_sample_key(s_name)
                        if norm and norm not in translations:
                            translations[norm] = (ty, tx)

        if not graph_res.sample_slices:
            segs = extract_pair_edges_yx(
                self.df,
                graph_res.adjacency,
                src_mask,
                tgt_mask,
                max_edges=max_per_sample,
            )
            return segs, segs, False

        adj = graph_res.adjacency
        local_chunks: List[np.ndarray] = []
        world_chunks: List[np.ndarray] = []
        has_translation = bool(translations)

        for s_name, s_idx in graph_res.sample_slices.items():
            sub_df = self.df.iloc[s_idx]
            sub_adj = adj[s_idx][:, s_idx]
            sub_segs = extract_pair_edges_yx(
                sub_df,
                sub_adj,
                src_mask[s_idx],
                tgt_mask[s_idx],
                max_edges=max_per_sample,
            )
            if len(sub_segs) == 0:
                continue
            local_chunks.append(sub_segs)
            if has_translation:
                ty, tx = translations.get(
                    s_name,
                    translations.get(normalize_sample_key(s_name), (0.0, 0.0)),
                )
                scaled = sub_segs * eff_scale
                scaled[:, :, 0] += ty
                scaled[:, :, 1] += tx
                world_chunks.append(scaled)

        if not local_chunks:
            empty = np.empty((0, 2, 2), dtype=np.float64)
            return empty, empty, False

        local_segs = np.vstack(local_chunks)
        world_segs = np.vstack(world_chunks) if has_translation else local_segs
        if len(local_segs) > 5000:
            keep = np.linspace(0, len(local_segs) - 1, 5000, dtype=int)
            local_segs = local_segs[keep]
            world_segs = world_segs[keep] if has_translation else local_segs
        return local_segs, world_segs, has_translation

    def open_popup_window(self) -> Optional[PairwiseInteractionStudioDialog]:
        """Open or focus the Pairwise Interactions Figure Studio dialog."""
        if self.last_result is None:
            if self.df is not None and not self.df.empty:
                self.run_analysis(sync=True)
            else:
                QMessageBox.information(
                    self,
                    "No Interaction Data",
                    "Load single-cell data and run interaction analysis first.",
                )
                return None
        if self.last_result is None:
            return None

        if self.popup_dialog is None:
            self.popup_dialog = PairwiseInteractionStudioDialog(
                self.last_result,
                ctx=self.ctx,
                parent=self.window(),
            )
        else:
            self.popup_dialog.update_result(self.last_result, ctx=self.ctx)

        self.popup_dialog.show()
        self.popup_dialog.raise_()
        self.popup_dialog.activateWindow()
        return self.popup_dialog

    def closeEvent(self, event: Any) -> None:
        """Close child dialog and clear Matplotlib figure on widget close."""
        if self.popup_dialog is not None:
            self.popup_dialog.close()
        self.figure.clear()
        super().closeEvent(event)


__all__ = [
    "ATTRACTION_EDGE_COLOR",
    "AVOIDANCE_EDGE_COLOR",
    "GRAPH_MODE_SPECS",
    "PairwiseInteractionStudioDialog",
    "PairwiseInteractionsWidget",
]
