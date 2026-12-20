"""IRIS Analyzer Pairwise Spatial Interaction Dock Widget and Figure Studio Dialog.

- Asynchronous spatial graph + stratified permutation testing via Napari thread_worker
- Global multi-sample canvas edge highlighting cap with Attraction (#FF6B6B) / Avoidance (#4DABF7) coloring
- Synced phenotype node colors, RGBA luminance-aware heatmap text contrast, and wider network margins
- Multi-tab Figure Studio built on TabbedPublicationStudioDialog with Source Data export
"""
from __future__ import annotations

import hashlib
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
    compute_clipped_voronoi_cells,
    compute_concentric_neighbor_layers,
    extract_graph_edge_segments_yx,
    extract_pair_edges_yx,
)
from iris_analyzer.interactions import (
    InteractionResult,
    NearestNeighborDistanceResult,
    compute_nearest_neighbor_distances,
    compute_spatial_co_occurrence,
    run_cozi_interactions,
    run_pairwise_interactions,
)
from iris_analyzer.widgets.density_widget import (
    GEOMETRY_CENTROID,
    GEOMETRY_MASK,
    GEOMETRY_VORONOI,
    RENDER_GEOMETRY_CHOICES,
    _coerce_df_input,
    _GeometryComboBox,
    _layer_scale_and_translate,
    _refresh_outer_contours_if_present,
    _resolve_state_active_data,
    _resolve_state_active_df,
    build_styled_plot_config,
    clear_canvas_overlays,
    clear_stale_studio_dialog,
    compute_dataset_fingerprint,
    configure_dark_comboboxes,
    hex_colors_to_rgba,
    is_auto_geometry_alias,
    make_transparent_scroll_area,
    map_values_to_rgba,
    normalize_render_geometry,
    normalize_sample_key,
    register_spatial_overlay_layer,
    render_binary_mask_layer,
    render_scalar_values_on_mask,
    resolve_cell_mask_ids,
    resolve_ctx_celltype_colors,
    resolve_sample_nuclear_mask,
    resolve_spatial_canvas_context,
    select_best_available_geometry,
)
from iris_common.engine.statistics import infer_sample_group_map
from iris_common.logging import iris_log
from iris_common.schema import (
    CANONICAL_CELLTYPE_PALETTE,
    CELL_TYPE_ALIASES,
    COL_CELL_TYPE,
    COL_SAMPLE,
    COL_X,
    COL_Y,
    ensure_canonical_dataframe,
    find_sample_column,
    resolve_data_scale_calibration,
)
from iris_common.widgets.publication_studio import (
    THEME_PRESETS,
    PlotStyleConfig,
    TabbedPublicationStudioDialog,
    draw_significance_brackets,
    format_significance_label,
    resolve_category_colors,
)
from iris_common.widgets.sample_scope import SCOPE_ALL
from iris_common.widgets.theme import (
    BUTTON_CTA,
    BUTTON_SECONDARY,
    COLOR_WELL_BG,
    POPOUT_BUTTON_STYLE,
    SECTION_SUBTITLE_STYLE,
    SHARED_DARK_THEME,
    apply_dark_tooltip_theme,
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

_GRAPH_MODE_KEY_SPECS: Dict[str, Tuple[str, int]] = {
    "delaunay_1": ("delaunay", 1),
    "delaunay_2": ("delaunay", 2),
    "delaunay_3": ("delaunay", 3),
    "knn": ("knn", 1),
    "knn_radius": ("knn_radius", 1),
    "radius": ("radius", 1),
}


def _graph_mode_label_for_key(key: str, *, calibrated: bool) -> str:
    """Format the user-facing display label for canonical graph-mode *key*."""
    unit = "\u00b5m" if calibrated else "px"
    labels = {
        "delaunay_1": "Voronoi-Delaunay 1-Hop",
        "delaunay_2": "Voronoi-Delaunay 2-Hop",
        "delaunay_3": "Voronoi-Delaunay 3-Hop",
        "knn": "KNN (No Radius Cutoff)",
        "knn_radius": f"KNN + Radius ({unit})",
        "radius": f"Fixed Radius ({unit})",
    }
    return labels.get(key, "Voronoi-Delaunay 1-Hop")


def _resolve_graph_mode_key(text: Optional[str]) -> Optional[str]:
    """Resolve canonical graph-mode key across ``(px)`` / ``(µm)`` / ``k-NN`` label variants."""
    if not text:
        return None
    raw = str(text).strip()
    if raw in _GRAPH_MODE_KEY_SPECS:
        return raw
    low = (
        raw.lower()
        .replace("\u03bc", "u")
        .replace("\u00b5", "u")
        .replace("k-nn", "knn")
    )
    if "delaunay" in low:
        if "3" in low:
            return "delaunay_3"
        if "2" in low:
            return "delaunay_2"
        return "delaunay_1"
    if "knn" in low and "radius" in low and "no radius" not in low:
        return "knn_radius"
    if "knn" in low:
        return "knn"
    if "radius" in low:
        return "radius"
    return None


class _GraphModeComboBox(QComboBox):
    """QComboBox matching canonical graph-mode items across ``(px)`` and ``(µm)`` suffixes."""

    def findText(self, text: str, *args: Any) -> int:
        idx = super().findText(text, *args)
        if idx >= 0:
            return idx
        key = _resolve_graph_mode_key(text)
        return self.findData(key) if key is not None else -1

    def setCurrentText(self, text: str) -> None:
        idx = super().findText(text)
        if idx < 0:
            key = _resolve_graph_mode_key(text)
            if key is not None:
                idx = self.findData(key)
        if idx >= 0:
            self.setCurrentIndex(idx)
        else:
            super().setCurrentText(text)

ATTRACTION_EDGE_COLOR = "#FF6B6B"
AVOIDANCE_EDGE_COLOR = "#4DABF7"
NS_EDGE_COLOR = "#9AA4B2"

INTERACTION_METHOD_COZI = "COZI Conditional Z-Score (Bi-Directional)"
INTERACTION_METHOD_CLASSICAL = "Classical / Squidpy Total-Count Z-Score"
INTERACTION_METHOD_CHOICES: Tuple[str, ...] = (
    INTERACTION_METHOD_COZI,
    INTERACTION_METHOD_CLASSICAL,
)
_INTERACTION_METHOD_CODES: Dict[str, str] = {
    INTERACTION_METHOD_COZI: "cozi",
    INTERACTION_METHOD_CLASSICAL: "classical",
    "cozi": "cozi",
    "classical": "classical",
}

OVERLAY_NND = "Nearest-Neighbor Distance (Source -> Target)"

OVERLAY_KIND_CHOICES: Tuple[str, ...] = (
    "Pairwise Interacting Edges (Source <-> Target)",
    "Delaunay Triangulation (Lines)",
    "Voronoi Diagram (Cells)",
    "Voronoi + Delaunay Dual Overlay",
    "1-, 2-, and 3-Layer Neighbor Shells",
    OVERLAY_NND,
)

_NULL_TYPE_STRINGS = {"", "nan", "none", "<na>"}

SHELL_LAYER_DEPTH_CHOICES: Dict[str, int] = {
    "Up to 3 Layers (1, 2, 3)": 3,
    "Up to 2 Layers (1, 2)": 2,
    "1 Layer Only": 1,
}

SHELL_GEOMETRY_CHOICES: Tuple[str, ...] = (
    "Nuclear Mask + Hop Lines",
    "Voronoi Cells + Hop Lines",
    "Centroids + Hop Lines",
)

_SHELL_GEOMETRY_ALIASES: Dict[str, str] = {
    SHELL_GEOMETRY_CHOICES[0]: SHELL_GEOMETRY_CHOICES[0],
    "nuclear mask + hop lines": SHELL_GEOMETRY_CHOICES[0],
    "segmentation mask + hop lines": SHELL_GEOMETRY_CHOICES[0],
    "nuclear segmentation mask": SHELL_GEOMETRY_CHOICES[0],
    SHELL_GEOMETRY_CHOICES[1]: SHELL_GEOMETRY_CHOICES[1],
    "voronoi cells + hop lines": SHELL_GEOMETRY_CHOICES[1],
    "voronoi diagram (cells)": SHELL_GEOMETRY_CHOICES[1],
    SHELL_GEOMETRY_CHOICES[2]: SHELL_GEOMETRY_CHOICES[2],
    "centroids + hop lines": SHELL_GEOMETRY_CHOICES[2],
    "centroid points": SHELL_GEOMETRY_CHOICES[2],
}

_BASE_TO_SHELL_GEOMETRY: Dict[str, str] = {
    GEOMETRY_MASK: SHELL_GEOMETRY_CHOICES[0],
    GEOMETRY_VORONOI: SHELL_GEOMETRY_CHOICES[1],
    GEOMETRY_CENTROID: SHELL_GEOMETRY_CHOICES[2],
}


def _normalize_shell_geometry(
    text: Optional[str],
    *,
    ctx: Any = None,
    df: Optional[pd.DataFrame] = None,
    scoped_samples: Sequence[str] = (),
) -> str:
    if is_auto_geometry_alias(text):
        if ctx is not None or df is not None:
            best = select_best_available_geometry(ctx, df, scoped_samples=scoped_samples)
            return _BASE_TO_SHELL_GEOMETRY.get(best, SHELL_GEOMETRY_CHOICES[1])
        return SHELL_GEOMETRY_CHOICES[1]
    clean = str(text).strip()
    if clean in _SHELL_GEOMETRY_ALIASES:
        return _SHELL_GEOMETRY_ALIASES[clean]
    matched = _SHELL_GEOMETRY_ALIASES.get(clean.lower())
    if matched is not None:
        return matched
    mapped = normalize_render_geometry(clean, ctx=ctx, df=df, scoped_samples=scoped_samples)
    return _BASE_TO_SHELL_GEOMETRY.get(mapped, SHELL_GEOMETRY_CHOICES[1])

SHELL_LAYER_SPECS: Dict[int, Tuple[str, str]] = {
    0: ("#FF5252", "Anchor (Layer 0)"),
    1: ("#FFB300", "Layer 1 (1-Hop)"),
    2: ("#26C6DA", "Layer 2 (2-Hop)"),
    3: ("#AB47BC", "Layer 3 (3-Hop)"),
}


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
    - Tab 3: 1- / 2- / 3-Layer Shell Enrichment (composition % and log2 enrichment)
    - Tab 4: Conditional Cell Ratio (CCR) Heatmap
    - Tab 5: Nearest-Neighbor Distance (Source -> Target)
    - Tab 6: Spatial Co-Occurrence
    - Tab 7: Searchable and class-filterable Pairwise Table
    """

    def __init__(
        self,
        result: InteractionResult,
        style_config: Optional[PlotStyleConfig] = None,
        *,
        config: Optional[PlotStyleConfig] = None,
        ctx: Any = None,
        df: Optional[pd.DataFrame] = None,
        celltype_col: str = COL_CELL_TYPE,
        sample_col: Optional[str] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        self._ctx: Any = ctx
        self._df: Optional[pd.DataFrame] = _coerce_df_input(df)
        self._celltype_col: str = celltype_col or COL_CELL_TYPE
        meta_sample = (
            (result.metadata or {}).get("sample_col")
            if isinstance(getattr(result, "metadata", None), dict)
            else None
        )
        self._sample_col: Optional[str] = (
            str(sample_col).strip()
            if (sample_col is not None and str(sample_col).strip())
            else (str(meta_sample).strip() if meta_sample else None)
        )
        self._nnd_cache: Dict[Tuple[Any, ...], NearestNeighborDistanceResult] = {}
        self._co_occ_cache: Dict[Tuple[Any, ...], pd.DataFrame] = {}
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

        tab_shell_hdr = QWidget()
        t_shell_bar = QHBoxLayout(tab_shell_hdr)
        t_shell_bar.setContentsMargins(0, 0, 0, 0)
        t_shell_bar.addWidget(QLabel("Anchor Phenotype:"))
        self.combo_shell_anchor = QComboBox()
        self.combo_shell_anchor.currentTextChanged.connect(
            lambda _: self._render_tab_index(3)
        )
        t_shell_bar.addWidget(self.combo_shell_anchor)
        t_shell_bar.addStretch(1)
        self.add_plot_tab(
            "1- / 2- / 3-Layer Shell Enrichment",
            self._render_shell_enrichment_tab,
            header_widget=tab_shell_hdr,
        )

        tab_ccr_hdr = QWidget()
        t_ccr_bar = QHBoxLayout(tab_ccr_hdr)
        t_ccr_bar.setContentsMargins(0, 0, 0, 0)
        self.chk_ccr_cluster = QCheckBox("Hierarchical Clustering")
        self.chk_ccr_cluster.setChecked(True)
        self.chk_ccr_cluster.toggled.connect(lambda _: self._render_tab_index(4))
        t_ccr_bar.addWidget(self.chk_ccr_cluster)
        self.chk_ccr_values = QCheckBox("Show CCR Values")
        self.chk_ccr_values.setChecked(True)
        self.chk_ccr_values.toggled.connect(lambda _: self._render_tab_index(4))
        t_ccr_bar.addWidget(self.chk_ccr_values)
        t_ccr_bar.addStretch(1)
        self.add_plot_tab(
            "Conditional Cell Ratio (CCR) Heatmap",
            self._render_ccr_heatmap_tab,
            header_widget=tab_ccr_hdr,
        )

        tab_nnd_hdr = QWidget()
        t_nnd_bar = QHBoxLayout(tab_nnd_hdr)
        t_nnd_bar.setContentsMargins(0, 0, 0, 0)
        t_nnd_bar.addWidget(QLabel("View:"))
        self.combo_nnd_view = QComboBox()
        self.combo_nnd_view.addItems(
            ["Pairwise Distance Matrix", "Distance Distribution (Source -> Target)"]
        )
        self.combo_nnd_view.currentIndexChanged.connect(lambda _: self._render_tab_index(5))
        t_nnd_bar.addWidget(self.combo_nnd_view)
        t_nnd_bar.addWidget(QLabel("Source:"))
        self.combo_nnd_source = QComboBox()
        self.combo_nnd_source.currentTextChanged.connect(lambda _: self._render_tab_index(5))
        t_nnd_bar.addWidget(self.combo_nnd_source)
        t_nnd_bar.addWidget(QLabel("Target:"))
        self.combo_nnd_target = QComboBox()
        self.combo_nnd_target.currentTextChanged.connect(lambda _: self._render_tab_index(5))
        t_nnd_bar.addWidget(self.combo_nnd_target)
        t_nnd_bar.addStretch(1)
        self.add_plot_tab(
            "Nearest-Neighbor Distance (Source -> Target)",
            self._render_nnd_tab,
            header_widget=tab_nnd_hdr,
        )

        tab_co_hdr = QWidget()
        t_co_bar = QHBoxLayout(tab_co_hdr)
        t_co_bar.setContentsMargins(0, 0, 0, 0)
        t_co_bar.addWidget(QLabel("Reference:"))
        self.combo_co_occ_ref = QComboBox()
        self.combo_co_occ_ref.currentTextChanged.connect(lambda _: self._render_tab_index(6))
        t_co_bar.addWidget(self.combo_co_occ_ref)
        t_co_bar.addWidget(QLabel("Radial Bins:"))
        self.spin_co_occ_splits = QSpinBox()
        self.spin_co_occ_splits.setRange(3, 30)
        self.spin_co_occ_splits.setValue(8)
        self.spin_co_occ_splits.valueChanged.connect(lambda _: self._render_tab_index(6))
        t_co_bar.addWidget(self.spin_co_occ_splits)
        t_co_bar.addStretch(1)
        self.add_plot_tab(
            "Spatial Co-Occurrence",
            self._render_co_occurrence_tab,
            header_widget=tab_co_hdr,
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
        self._cohort_group_tab_idx: Optional[int] = None

        self.update_result(result)

    def current_figure(self) -> Figure:
        """Compatibility alias returning the active tab Matplotlib Figure."""
        return self.active_figure()

    def update_result(
        self,
        result: InteractionResult,
        *,
        ctx: Any = None,
        df: Optional[pd.DataFrame] = None,
        celltype_col: Optional[str] = None,
        sample_col: Optional[str] = None,
    ) -> None:
        """Replace the active InteractionResult and refresh all views and payload."""
        if ctx is not None:
            self._ctx = ctx
        if df is not None:
            self._df = _coerce_df_input(df)
        if celltype_col:
            self._celltype_col = celltype_col
        meta_sample = (
            (result.metadata or {}).get("sample_col")
            if isinstance(getattr(result, "metadata", None), dict)
            else None
        )
        if sample_col is not None and str(sample_col).strip():
            self._sample_col = str(sample_col).strip()
        elif meta_sample:
            self._sample_col = str(meta_sample).strip()
        self.result = result
        self._nnd_cache.clear()
        self._co_occ_cache.clear()

        ctx_colors = resolve_ctx_celltype_colors(self._ctx, result.cell_types)
        if ctx_colors:
            merged = dict(ctx_colors)
            merged.update(self.config.custom_colors)
            self.config.custom_colors = merged

        types_list = list(result.cell_types)
        for combo in (
            getattr(self, "combo_shell_anchor", None),
            getattr(self, "combo_nnd_source", None),
            getattr(self, "combo_nnd_target", None),
            getattr(self, "combo_co_occ_ref", None),
        ):
            if combo is None:
                continue
            prev_val = combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(types_list)
            if prev_val in types_list:
                combo.setCurrentText(prev_val)
            elif combo is getattr(self, "combo_nnd_target", None) and len(types_list) >= 2:
                combo.setCurrentIndex(1)
            combo.blockSignals(False)

        self._populate_pairwise_table()
        replicates = (
            result.replicates_df
            if not result.replicates_df.empty
            else None
        )
        cohort_stats = getattr(result, "cohort_stats_df", None)
        stats_df = (
            cohort_stats
            if isinstance(cohort_stats, pd.DataFrame) and not cohort_stats.empty
            else None
        )
        if stats_df is not None:
            if self._cohort_group_tab_idx is None:
                self._cohort_group_tab_idx = self.add_plot_tab(
                    "Cohort Group Comparison",
                    self._render_cohort_group_tab,
                )
            elif hasattr(self.tabs, "setTabVisible"):
                self.tabs.setTabVisible(self._cohort_group_tab_idx, True)
        elif self._cohort_group_tab_idx is not None and hasattr(self.tabs, "setTabVisible"):
            self.tabs.setTabVisible(self._cohort_group_tab_idx, False)

        self.set_export_payload(
            summary_df=result.pairwise_df,
            replicates_df=replicates,
            stats_df=stats_df,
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
        if self.chk_heatmap_stars.isChecked() and getattr(config, "show_stats_brackets", True):
            star_mode = "stars_p" if config.p_display_mode == "stars_p" else "stars"
            z_ordered = self.result.z_matrix.loc[row_order, col_order].to_numpy(dtype=np.float64)
            for r_i in range(n_r):
                for c_j in range(n_c):
                    qv = float(q_vals[r_i, c_j])
                    zv = float(z_ordered[r_i, c_j])
                    if np.isfinite(qv) and qv < fdr_thr and abs(zv) >= z_thr:
                        stars = format_significance_label(qv, qv, mode=star_mode)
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
            is_cozi = str(self.result.metadata.get("method", "")).lower() == "cozi"
            if use_z:
                ax.set_title(
                    "COZI Conditional Interaction Z-Score"
                    if is_cozi
                    else "Pairwise Spatial Interaction Z-Score"
                )
            else:
                ax.set_title("Pairwise Spatial Interaction Log2 Fold Change")
        if not config.xlabel:
            ax.set_xlabel("Target Cell Type")
        if not config.ylabel:
            ax.set_ylabel("Source Cell Type")

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        z_lbl = (
            "COZI Conditional Z-Score"
            if str(self.result.metadata.get("method", "")).lower() == "cozi"
            else "Interaction Z-Score"
        )
        _style_colorbar(
            cbar,
            config,
            label=z_lbl if use_z else "Log2 Fold Change",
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
        z_mat = getattr(self.result, "z_matrix", None)
        if z_mat is not None and not z_mat.empty:
            ordered_z = z_mat.reindex(index=row_order, columns=col_order).to_numpy(dtype=np.float64)
        else:
            ordered_z = ordered_val
        n_r, n_c = ordered_val.shape

        yy, xx = np.meshgrid(np.arange(n_r), np.arange(n_c), indexing="ij")
        flat_x = xx.ravel()
        flat_y = yy.ravel()
        flat_val = ordered_val.ravel()
        flat_q_raw = ordered_q.ravel()
        flat_q = np.clip(np.nan_to_num(flat_q_raw, nan=1.0), 1e-10, 1.0)
        flat_z = ordered_z.ravel()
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
        z_thr = float(self.result.metadata.get("z_threshold", 1.96))
        sig_mask = (
            np.isfinite(flat_q_raw)
            & (flat_q < fdr_thr)
            & np.isfinite(flat_z)
            & (np.abs(flat_z) >= z_thr)
        )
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

    def _resolve_shell_dataframe_and_col(self) -> Tuple[Optional[pd.DataFrame], str]:
        target_n = int(self.result.graph_result.n_cells)
        candidates: List[Tuple[Optional[pd.DataFrame], str]] = [
            (self._df, self._celltype_col),
        ]
        parent_w = self.parent()
        if parent_w is not None and hasattr(parent_w, "df"):
            candidates.append(
                (getattr(parent_w, "df", None), getattr(parent_w, "celltype_col", self._celltype_col))
            )
        state = getattr(self._ctx, "state", None) if self._ctx is not None else None
        if state is not None:
            candidates.append((_resolve_state_active_df(state), self._celltype_col))
            candidates.append((getattr(state, "master_df", None), self._celltype_col))
            candidates.append((getattr(state, "features_df", None), self._celltype_col))
            candidates.append((getattr(state, "current_mapped_df", None), self._celltype_col))

        for cand_df, cand_col in candidates:
            if cand_df is not None and not cand_df.empty and len(cand_df) == target_n:
                resolved_col = _resolve_cell_type_col_safe(cand_df, cand_col)
                if resolved_col in cand_df.columns:
                    return cand_df, resolved_col
        return None, self._celltype_col

    def _dialog_sample_col(self, df_use: Optional[pd.DataFrame]) -> Optional[str]:
        if df_use is not None and self._sample_col and self._sample_col in df_use.columns:
            return self._sample_col
        if df_use is not None and not df_use.empty:
            return find_sample_column(df_use)
        return self._sample_col

    def _render_shell_enrichment_tab(
        self,
        fig: Figure,
        config: PlotStyleConfig,
    ) -> List[Any]:
        df_use, ct_col = self._resolve_shell_dataframe_and_col()
        if df_use is None or not self.result.cell_types:
            ax = fig.add_subplot(111)
            ax.text(
                0.5,
                0.5,
                "Single-cell DataFrame unavailable for concentric shell enrichment.",
                ha="center",
                va="center",
            )
            ax.set_xticks([])
            ax.set_yticks([])
            return [ax]

        anchor = self.combo_shell_anchor.currentText().strip()
        if not anchor or anchor not in self.result.cell_types:
            anchor = self.result.cell_types[0]

        g_res = self.result.graph_result
        if g_res.mode == "delaunay" and int(g_res.params.get("hop", 1)) != 1:
            s_col_shell = self._dialog_sample_col(df_use)
            g_res = build_spatial_graph(
                df_use,
                mode="delaunay",
                hop=1,
                sample_col=s_col_shell,
                max_edge_um=g_res.params.get("max_edge_um"),
                microns_per_pixel=float(g_res.params.get("microns_per_pixel", 1.0) or 1.0),
                calibrated=bool(g_res.params.get("calibrated", True)),
            )

        shell_res = compute_concentric_neighbor_layers(
            g_res,
            df_use[ct_col].astype("string").fillna("").str.strip().tolist(),
            [anchor],
            max_layers=3,
        )
        summary = shell_res.layer_summary_df
        if summary.empty or int(summary["layer_total"].sum()) == 0:
            ax = fig.add_subplot(111)
            ax.text(
                0.5,
                0.5,
                f"No 1- to 3-layer neighbors found around anchor '{anchor}'.",
                ha="center",
                va="center",
            )
            ax.set_xticks([])
            ax.set_yticks([])
            return [ax]

        ax1 = fig.add_subplot(1, 2, 1)
        ax2 = fig.add_subplot(1, 2, 2)

        layers = [1, 2, 3]
        layer_labels = [f"Layer {k}" for k in layers]
        ctypes = list(self.result.cell_types)
        for ct in summary["cell_type"].astype(str).unique():
            if ct not in ctypes:
                ctypes.append(ct)

        cat_cfg = config.copy()
        if cat_cfg.palette_name in ("RdBu_r", "coolwarm", "Viridis", "viridis"):
            cat_cfg.palette_name = "Vibrant"
        ct_colors = resolve_category_colors(ctypes, cat_cfg)
        preset = THEME_PRESETS.get(config.theme, THEME_PRESETS["IRIS Dark"])
        edge_col = "#1F232B" if preset["is_dark"] else "#FFFFFF"

        x_bars = np.arange(len(layers), dtype=float)
        bottom = np.zeros(len(layers), dtype=float)
        for ct in ctypes:
            sub_ct = summary[summary["cell_type"] == ct].set_index("layer")
            pcts = np.array(
                [float(sub_ct.loc[k, "percentage"]) if k in sub_ct.index else 0.0 for k in layers],
                dtype=float,
            )
            ax1.bar(
                x_bars,
                pcts,
                bottom=bottom,
                width=0.62,
                color=ct_colors[ct],
                edgecolor=edge_col,
                linewidth=0.5,
                label=config.custom_labels.get(ct, ct),
            )
            bottom += pcts

        ax1.set_xticks(x_bars)
        ax1.set_xticklabels(layer_labels)
        ax1.set_ylim(0.0, 105.0)
        ax1.set_ylabel("Neighbor Composition (%)")
        ax1.set_xlabel("Concentric Hop Shell")
        ax1.set_title(f"Shell Composition (Anchor: {anchor})")

        ax2.axhline(
            0.0,
            color=preset["bracket_color"],
            linestyle="--",
            linewidth=1.0,
            alpha=0.75,
        )
        for ct in ctypes:
            sub_ct = summary[summary["cell_type"] == ct].set_index("layer")
            l2es = np.array(
                [
                    float(sub_ct.loc[k, "log2_enrichment"]) if k in sub_ct.index else 0.0
                    for k in layers
                ],
                dtype=float,
            )
            ax2.plot(
                layers,
                l2es,
                marker="o",
                linewidth=1.8,
                markersize=5.5,
                color=ct_colors[ct],
                label=config.custom_labels.get(ct, ct),
            )

        ax2.set_xticks(layers)
        ax2.set_xticklabels(layer_labels)
        ax2.set_xlim(0.7, 3.3)
        ax2.set_xlabel("Concentric Hop Shell")
        ax2.set_ylabel("Log2 Fold Enrichment vs Baseline")
        ax2.set_title(f"Shell Enrichment Profile (Anchor: {anchor})")
        n_col = 2 if len(ctypes) > 12 else 1
        ax2.legend(
            bbox_to_anchor=(1.02, 1.0),
            loc="upper left",
            borderaxespad=0.0,
            frameon=True,
            ncol=n_col,
        )
        return [ax1, ax2]

    def _resolve_scale_and_calibrated(self) -> Tuple[float, bool]:
        """Resolve effective physical calibration scale and boolean calibrated flag."""
        state = getattr(self._ctx, "state", None) if self._ctx is not None else None
        if state is not None and hasattr(state, "scale_calibrated"):
            sf = float(getattr(state, "scale_factor", 1.0) or 1.0)
            is_cal = bool(getattr(state, "scale_calibrated", False) and sf > 0.0)
            return (sf if is_cal else 1.0), is_cal
        parent_w = self.parent()
        if parent_w is not None and hasattr(parent_w, "scale_calibrated"):
            sf = float(getattr(parent_w, "scale_factor", 1.0) or 1.0)
            is_cal = bool(getattr(parent_w, "scale_calibrated", False) and sf > 0.0)
            return (sf if is_cal else 1.0), is_cal
        mpp = float(self.result.graph_result.params.get("microns_per_pixel", 1.0) or 1.0)
        is_cal = bool(mpp > 0.0 and mpp != 1.0)
        return (mpp if is_cal else 1.0), is_cal

    def _df_fingerprint(self, df_use: pd.DataFrame, ct_col: str) -> str:
        """Compute deterministic content fingerprint to key NND and co-occurrence caches."""
        s_col = self._dialog_sample_col(df_use)
        cols = [c for c in (s_col, COL_X, COL_Y, ct_col) if c and c in df_use.columns]
        sub = df_use[cols] if cols else df_use
        h = hashlib.blake2b(digest_size=16)
        h.update(f"{df_use.shape[0]}:{df_use.shape[1]}:{','.join(cols)}".encode("utf-8"))
        try:
            row_hashes = pd.util.hash_pandas_object(sub, index=True).to_numpy(dtype=np.uint64)
            h.update(row_hashes.tobytes())
        except Exception:
            h.update(repr(sub.head(5).to_dict()).encode("utf-8"))
            h.update(repr(sub.tail(5).to_dict()).encode("utf-8"))
        return h.hexdigest()

    def _get_ccr_matrix(self) -> pd.DataFrame:
        ccr_mat = getattr(self.result, "ccr_matrix", None)
        if isinstance(ccr_mat, pd.DataFrame) and not ccr_mat.empty:
            return ccr_mat
        pw = self.result.pairwise_df
        if (
            pw is not None
            and not pw.empty
            and "conditional_cell_ratio" in pw.columns
            and self.result.cell_types
        ):
            cts = list(self.result.cell_types)
            return (
                pw.pivot(
                    index="source_type",
                    columns="target_type",
                    values="conditional_cell_ratio",
                )
                .reindex(index=cts, columns=cts)
                .fillna(0.0)
            )
        return pd.DataFrame()

    def _render_ccr_heatmap_tab(
        self,
        fig: Figure,
        config: PlotStyleConfig,
    ) -> List[Any]:
        ax = fig.add_subplot(111)
        mat = self._get_ccr_matrix()
        if mat.empty:
            ax.text(
                0.5,
                0.5,
                "No Conditional Cell Ratio (CCR) matrix available.",
                ha="center",
                va="center",
            )
            ax.set_xticks([])
            ax.set_yticks([])
            return [ax]

        if self.chk_ccr_cluster.isChecked():
            row_order, col_order = _cluster_order(mat, symmetric=False)
        else:
            row_order, col_order = list(mat.index), list(mat.columns)

        ordered = mat.loc[row_order, col_order]
        vals = ordered.to_numpy(dtype=np.float64)
        cmap_override = getattr(config, "cmap_name", "Auto")
        cmap_name = (
            cmap_override
            if cmap_override not in ("", "Auto") and cmap_override in plt.colormaps()
            else "YlGnBu"
        )
        cmap_obj = plt.get_cmap(cmap_name)
        norm = mcolors.Normalize(vmin=0.0, vmax=1.0)
        im = ax.imshow(vals, cmap=cmap_obj, norm=norm, aspect="equal")

        n_r, n_c = vals.shape
        rot = config.tick_rotation if config.tick_rotation is not None else 45
        ha = "right" if rot and 0 < int(rot) < 90 else "center"
        ax.set_xticks(np.arange(n_c))
        ax.set_xticklabels(col_order, rotation=int(rot), ha=ha)
        ax.set_yticks(np.arange(n_r))
        ax.set_yticklabels(row_order)

        if self.chk_ccr_values.isChecked() and n_r <= 25 and n_c <= 25:
            for r_i in range(n_r):
                for c_j in range(n_c):
                    v_cell = float(vals[r_i, c_j])
                    if not np.isfinite(v_cell):
                        continue
                    txt_c = _contrast_text_color(v_cell, cmap_obj, norm)
                    ax.text(
                        c_j,
                        r_i,
                        f"{v_cell:.2f}",
                        ha="center",
                        va="center",
                        fontsize=max(6.0, float(config.tick_size) - 1.5),
                        fontfamily=config.font_family,
                        color=txt_c,
                    )

        if not config.title:
            ax.set_title("Conditional Cell Ratio (CCR: Source -> Target)")
        if not config.xlabel:
            ax.set_xlabel("Target Cell Type")
        if not config.ylabel:
            ax.set_ylabel("Source Cell Type")

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        _style_colorbar(cbar, config, label="CCR (Fraction of Source Cells)")
        return [ax]

    def _compute_cached_nnd(
        self,
        df_use: pd.DataFrame,
        ct_col: str,
        *,
        source_type: Optional[str] = None,
        target_type: Optional[str] = None,
    ) -> NearestNeighborDistanceResult:
        sf, is_cal = self._resolve_scale_and_calibrated()
        s_col = self._dialog_sample_col(df_use)
        fp = self._df_fingerprint(df_use, ct_col)
        key = (fp, ct_col, s_col, source_type, target_type, round(sf, 6), is_cal)
        cached = self._nnd_cache.get(key)
        if cached is None:
            cached = compute_nearest_neighbor_distances(
                df_use,
                cell_type_col=ct_col,
                sample_col=s_col,
                source_type=source_type,
                target_type=target_type,
                scale_factor=sf,
                calibrated=is_cal,
            )
            self._nnd_cache[key] = cached
        return cached

    def _render_nnd_tab(
        self,
        fig: Figure,
        config: PlotStyleConfig,
    ) -> List[Any]:
        df_use, ct_col = self._resolve_shell_dataframe_and_col()
        if df_use is None or not self.result.cell_types:
            ax = fig.add_subplot(111)
            ax.text(
                0.5,
                0.5,
                "Single-cell DataFrame unavailable for nearest-neighbor distance analysis.",
                ha="center",
                va="center",
            )
            ax.set_xticks([])
            ax.set_yticks([])
            return [ax]

        ax = fig.add_subplot(111)
        view_mode = (
            self.combo_nnd_view.currentText()
            if hasattr(self, "combo_nnd_view")
            else "Pairwise Distance Matrix"
        )
        if view_mode == "Pairwise Distance Matrix":
            nnd_res = self._compute_cached_nnd(df_use, ct_col)
            mat = nnd_res.pair_matrix
            if mat.empty:
                ax.text(0.5, 0.5, "No nearest-neighbor distance matrix.", ha="center", va="center")
                ax.set_xticks([])
                ax.set_yticks([])
                return [ax]
            vals = mat.to_numpy(dtype=np.float64)
            finite = vals[np.isfinite(vals)]
            vmin = float(np.min(finite)) if finite.size else 0.0
            vmax = float(np.max(finite)) if finite.size else 1.0
            if vmax <= vmin:
                vmax = vmin + 1e-6
            cmap_override = getattr(config, "cmap_name", "Auto")
            cmap_name = (
                cmap_override
                if cmap_override not in ("", "Auto") and cmap_override in plt.colormaps()
                else "viridis"
            )
            cmap_obj = plt.get_cmap(cmap_name)
            norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
            im = ax.imshow(np.ma.masked_invalid(vals), cmap=cmap_obj, norm=norm, aspect="equal")

            row_labels = [str(r) for r in mat.index]
            col_labels = [str(c) for c in mat.columns]
            n_r, n_c = vals.shape
            rot = config.tick_rotation if config.tick_rotation is not None else 45
            ha = "right" if rot and 0 < int(rot) < 90 else "center"
            ax.set_xticks(np.arange(n_c))
            ax.set_xticklabels(col_labels, rotation=int(rot), ha=ha)
            ax.set_yticks(np.arange(n_r))
            ax.set_yticklabels(row_labels)

            if n_r <= 20 and n_c <= 20:
                for r_i in range(n_r):
                    for c_j in range(n_c):
                        v_cell = float(vals[r_i, c_j])
                        if not np.isfinite(v_cell):
                            continue
                        txt_c = _contrast_text_color(v_cell, cmap_obj, norm)
                        ax.text(
                            c_j,
                            r_i,
                            f"{v_cell:.1f}",
                            ha="center",
                            va="center",
                            fontsize=max(6.0, float(config.tick_size) - 1.5),
                            fontfamily=config.font_family,
                            color=txt_c,
                        )
            if not config.title:
                ax.set_title(f"Mean Nearest-Neighbor Distance ({nnd_res.unit_label})")
            if not config.xlabel:
                ax.set_xlabel("Target Cell Type")
            if not config.ylabel:
                ax.set_ylabel("Source Cell Type")
            cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            _style_colorbar(cbar, config, label=f"Mean Distance ({nnd_res.unit_label})")
            return [ax]

        src_ct = self.combo_nnd_source.currentText().strip() or self.result.cell_types[0]
        tgt_ct = self.combo_nnd_target.currentText().strip() or self.result.cell_types[-1]
        nnd_pair = self._compute_cached_nnd(
            df_use, ct_col, source_type=src_ct, target_type=tgt_ct
        )
        d_vals = nnd_pair.cell_distances.to_numpy(dtype=np.float64)
        d_valid = d_vals[np.isfinite(d_vals)]
        if d_valid.size == 0:
            ax.text(
                0.5,
                0.5,
                f"No measured nearest-neighbor pairs for {src_ct} -> {tgt_ct}.",
                ha="center",
                va="center",
            )
            ax.set_xticks([])
            ax.set_yticks([])
            return [ax]

        cat_cfg = config.copy()
        if cat_cfg.palette_name in ("RdBu_r", "coolwarm", "Viridis", "viridis"):
            cat_cfg.palette_name = "Vibrant"
        ct_colors = resolve_category_colors(self.result.cell_types, cat_cfg)
        hist_col = ct_colors.get(src_ct, "#3A6A9A")
        preset = THEME_PRESETS.get(config.theme, THEME_PRESETS["IRIS Dark"])
        n_bins = min(35, max(8, int(np.sqrt(d_valid.size))))
        ax.hist(
            d_valid,
            bins=n_bins,
            color=hist_col,
            edgecolor=preset["text_color"],
            linewidth=0.6,
            alpha=0.82,
        )
        med_v = float(np.median(d_valid))
        mean_v = float(np.mean(d_valid))
        ax.axvline(
            med_v,
            color=preset["bracket_color"],
            linestyle="--",
            linewidth=1.5,
            label=f"Median = {med_v:.2f} {nnd_pair.unit_label}",
        )
        ax.axvline(
            mean_v,
            color=ATTRACTION_EDGE_COLOR,
            linestyle=":",
            linewidth=1.5,
            label=f"Mean = {mean_v:.2f} {nnd_pair.unit_label}",
        )
        if not config.title:
            ax.set_title(f"Nearest-Neighbor Distance: {src_ct} -> {tgt_ct} (n={d_valid.size})")
        if not config.xlabel:
            ax.set_xlabel(f"Distance to Nearest {tgt_ct} ({nnd_pair.unit_label})")
        if not config.ylabel:
            ax.set_ylabel("Source Cell Count")
        ax.legend(loc="upper right", frameon=True)
        return [ax]

    def _render_co_occurrence_tab(
        self,
        fig: Figure,
        config: PlotStyleConfig,
    ) -> List[Any]:
        df_use, ct_col = self._resolve_shell_dataframe_and_col()
        if df_use is None or not self.result.cell_types:
            ax = fig.add_subplot(111)
            ax.text(
                0.5,
                0.5,
                "Single-cell DataFrame unavailable for spatial co-occurrence analysis.",
                ha="center",
                va="center",
            )
            ax.set_xticks([])
            ax.set_yticks([])
            return [ax]

        ref_ct = (
            self.combo_co_occ_ref.currentText().strip()
            if hasattr(self, "combo_co_occ_ref")
            else self.result.cell_types[0]
        )
        if not ref_ct or ref_ct not in self.result.cell_types:
            ref_ct = self.result.cell_types[0]
        n_splits = int(self.spin_co_occ_splits.value()) if hasattr(self, "spin_co_occ_splits") else 8
        sf, is_cal = self._resolve_scale_and_calibrated()
        s_col = self._dialog_sample_col(df_use)
        fp = self._df_fingerprint(df_use, ct_col)
        cache_key = (fp, ct_col, s_col, ref_ct, n_splits, round(sf, 6), is_cal)
        co_df = self._co_occ_cache.get(cache_key)
        if co_df is None:
            co_df = compute_spatial_co_occurrence(
                df_use,
                reference_type=ref_ct,
                cell_type_col=ct_col,
                sample_col=s_col,
                n_splits=n_splits,
                scale_factor=sf,
                calibrated=is_cal,
            )
            self._co_occ_cache[cache_key] = co_df

        ax = fig.add_subplot(111)
        if co_df.empty:
            ax.text(
                0.5,
                0.5,
                f"No spatial co-occurrence data for reference '{ref_ct}'.",
                ha="center",
                va="center",
            )
            ax.set_xticks([])
            ax.set_yticks([])
            return [ax]

        preset = THEME_PRESETS.get(config.theme, THEME_PRESETS["IRIS Dark"])
        cat_cfg = config.copy()
        if cat_cfg.palette_name in ("RdBu_r", "coolwarm", "Viridis", "viridis"):
            cat_cfg.palette_name = "Vibrant"
        targets = list(self.result.cell_types)
        for tgt in co_df["target_type"].astype(str).unique():
            if tgt not in targets:
                targets.append(tgt)
        ct_colors = resolve_category_colors(targets, cat_cfg)

        ax.axhline(
            1.0,
            color=preset["bracket_color"],
            linestyle="--",
            linewidth=1.0,
            alpha=0.75,
            label="Baseline (1.0)",
        )
        unit_lbl = str(co_df["unit"].iloc[0]) if "unit" in co_df.columns else ("um" if is_cal else "px")
        for tgt in targets:
            sub = co_df[co_df["target_type"].astype(str) == tgt].sort_values("r_mid")
            if sub.empty:
                continue
            ax.plot(
                sub["r_mid"].to_numpy(dtype=np.float64),
                sub["co_occurrence_ratio"].to_numpy(dtype=np.float64),
                marker="o",
                linewidth=1.8,
                markersize=4.5,
                color=ct_colors.get(tgt, "#3A6A9A"),
                label=config.custom_labels.get(tgt, tgt),
            )

        if not config.title:
            ax.set_title(f"Spatial Co-Occurrence Relative to {ref_ct}")
        if not config.xlabel:
            ax.set_xlabel(f"Radial Distance Bin Midpoint ({unit_lbl})")
        if not config.ylabel:
            ax.set_ylabel("Co-Occurrence Ratio P(B | A, r) / P(B)")
        n_col = 2 if len(targets) > 10 else 1
        ax.legend(
            bbox_to_anchor=(1.02, 1.0),
            loc="upper left",
            borderaxespad=0.0,
            frameon=True,
            ncol=n_col,
        )
        return [ax]

    def _render_cohort_group_tab(
        self,
        fig: Figure,
        config: PlotStyleConfig,
    ) -> List[Any]:
        ax = fig.add_subplot(111)
        rep = self.result.replicates_df
        cohort_stats = getattr(self.result, "cohort_stats_df", None)
        if (
            rep.empty
            or cohort_stats is None
            or cohort_stats.empty
            or "group" not in rep.columns
        ):
            ax.text(
                0.5,
                0.5,
                "No cohort group comparison statistics available.",
                ha="center",
                va="center",
            )
            ax.set_xticks([])
            ax.set_yticks([])
            return [ax]

        work = rep.copy()
        if "eligible" in work.columns:
            work = work[work["eligible"].fillna(False).astype(bool)]
        work["z_score"] = pd.to_numeric(work["z_score"], errors="coerce")
        work = work[np.isfinite(work["z_score"].to_numpy(dtype=np.float64))]
        work["group"] = work["group"].where(work["group"].notna(), "").astype(str).str.strip()
        work = work[~work["group"].isin(["", "All", "Unassigned"])]
        donor_col = (
            str((getattr(self.result, "metadata", None) or {}).get("donor_col") or "").strip()
            or None
        )
        if (
            not work.empty
            and donor_col
            and donor_col in work.columns
            and work[donor_col].notna().any()
        ):
            donor_keys = [c for c in ("ROI", "group", donor_col, "pair") if c in work.columns]
            work = (
                work.dropna(subset=[donor_col])
                .groupby(donor_keys, observed=True, sort=False, as_index=False)["z_score"]
                .mean()
            )
        if work.empty:
            ax.text(0.5, 0.5, "No finite group replicate data available.", ha="center", va="center")
            ax.set_xticks([])
            ax.set_yticks([])
            return [ax]

        groups = list(dict.fromkeys(work["group"].tolist()))
        if len(groups) < 2:
            ax.text(0.5, 0.5, "At least two groups required for comparison.", ha="center", va="center")
            ax.set_xticks([])
            ax.set_yticks([])
            return [ax]

        stats_sorted = cohort_stats.sort_values("q_value", na_position="last")
        ordered_pairs = list(dict.fromkeys(stats_sorted["pair"].astype(str).tolist()))[:12]
        if not ordered_pairs:
            ax.text(0.5, 0.5, "No tested cell-type pairs in cohort stats.", ha="center", va="center")
            ax.set_xticks([])
            ax.set_yticks([])
            return [ax]

        cat_cfg = config.copy()
        if cat_cfg.palette_name in ("RdBu_r", "coolwarm", "Viridis", "viridis"):
            cat_cfg.palette_name = "Okabe-Ito"
        grp_colors = resolve_category_colors(groups, cat_cfg)
        preset = THEME_PRESETS.get(config.theme, THEME_PRESETS["IRIS Dark"])
        edge_col = "#FFFFFF" if preset["is_dark"] else "#111111"

        x_base = np.arange(len(ordered_pairs), dtype=float)
        n_grps = len(groups)
        bar_w = 0.76 / float(n_grps)
        rng = np.random.default_rng(29)
        x_map: Dict[Tuple[str, str], float] = {}
        y_map: Dict[Tuple[str, str], float] = {}
        drawn_labels: set[str] = set()
        y_low = 0.0
        y_high = 0.5

        for p_idx, pair_lbl in enumerate(ordered_pairs):
            for g_idx, grp in enumerate(groups):
                offset = (g_idx - (n_grps - 1) / 2.0) * bar_w
                x_pos = float(x_base[p_idx]) + offset
                vals = work.loc[
                    (work["pair"].astype(str) == pair_lbl) & (work["group"] == grp),
                    "z_score",
                ].to_numpy(dtype=np.float64)
                vals = vals[np.isfinite(vals)]
                mean_v = float(np.mean(vals)) if vals.size else 0.0
                sem_v = (
                    float(np.std(vals, ddof=1) / np.sqrt(vals.size))
                    if vals.size > 1
                    else 0.0
                )
                lbl = grp if grp not in drawn_labels else None
                if lbl is not None:
                    drawn_labels.add(grp)
                col = grp_colors[grp]
                ax.bar(
                    [x_pos],
                    [mean_v],
                    width=bar_w * 0.90,
                    yerr=[sem_v],
                    capsize=2.5,
                    color=col,
                    edgecolor=edge_col,
                    linewidth=0.7,
                    alpha=0.85,
                    label=lbl,
                    error_kw={"ecolor": edge_col, "elinewidth": 1.0},
                    zorder=2,
                )
                top_y = max(0.0, mean_v + sem_v)
                bot_y = min(0.0, mean_v - sem_v)
                if vals.size:
                    jitter = (
                        rng.uniform(-bar_w * 0.24, bar_w * 0.24, size=vals.size)
                        if vals.size > 1
                        else np.zeros(1)
                    )
                    ax.scatter(
                        np.full(vals.size, x_pos) + jitter,
                        vals,
                        color=col,
                        edgecolor=edge_col,
                        linewidth=0.75,
                        s=22,
                        zorder=4,
                    )
                    top_y = max(top_y, float(np.max(vals)))
                    bot_y = min(bot_y, float(np.min(vals)))
                x_map[(pair_lbl, grp)] = x_pos
                y_map[(pair_lbl, grp)] = top_y
                y_high = max(y_high, top_y)
                y_low = min(y_low, bot_y)

        ax.axhline(0.0, color=preset["spine_color"], linewidth=0.8, alpha=0.6)
        rot = config.tick_rotation if config.tick_rotation is not None else 35
        ha = "right" if rot and 0 < int(rot) < 90 else "center"
        ax.set_xticks(x_base)
        ax.set_xticklabels(ordered_pairs, rotation=int(rot), ha=ha)
        ax.set_ylim(min(y_low * 1.15, -0.5) if y_low < 0.0 else 0.0, max(y_high * 1.18, 0.5))

        if getattr(config, "show_stats_brackets", True):
            for pair_lbl in ordered_pairs:
                sub_stats = cohort_stats[cohort_stats["pair"].astype(str) == pair_lbl]
                if sub_stats.empty:
                    continue
                p_xs = {g: x_map[(pair_lbl, g)] for g in groups if (pair_lbl, g) in x_map}
                p_ys = {g: y_map[(pair_lbl, g)] for g in groups if (pair_lbl, g) in y_map}
                valid_rows = sub_stats[
                    sub_stats["group1"].astype(str).isin(p_xs)
                    & sub_stats["group2"].astype(str).isin(p_xs)
                ]
                if not valid_rows.empty:
                    draw_significance_brackets(ax, valid_rows, p_xs, p_ys, config=config)

        if not config.title:
            ax.set_title("Pairwise Interaction Z-Score by Cohort Group")
        if not config.xlabel:
            ax.set_xlabel("Cell-Type Pair")
        if not config.ylabel:
            ax.set_ylabel("Interaction Z-Score (Mean +- SEM)")
        ax.legend(loc="upper right", frameon=True)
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

        cls_col_idx = (
            int(view.columns.get_loc("interaction_class"))
            if "interaction_class" in view.columns
            else len(view.columns) - 1
        )
        for r_idx, row_vals in enumerate(view.itertuples(index=False, name=None)):
            cls_name = str(row_vals[cls_col_idx])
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
        self._sample_col: Optional[str] = None
        self.donor_col: Optional[str] = None
        self._data_fingerprint: Optional[Tuple[Any, ...]] = None
        self._image_shapes: Optional[Dict[str, Tuple[int, int]]] = None
        self.group_map: Optional[Dict[str, str]] = None
        self.last_result: Optional[InteractionResult] = None
        self.last_nnd_result: Optional[NearestNeighborDistanceResult] = None
        self.last_graph: Optional[SpatialGraphResult] = None
        self.last_highlighted_edges: Optional[np.ndarray] = None
        self.popup_dialog: Optional[PairwiseInteractionStudioDialog] = None
        self._scope_mode: str = SCOPE_ALL
        self._scoped_samples: List[str] = []
        self._all_scope_samples: List[str] = []
        self._user_selected_geometry: bool = False

        self.setStyleSheet(SHARED_DARK_THEME)
        self._build_ui()
        state = getattr(self.ctx, "state", None) if self.ctx is not None else None
        if state is not None and hasattr(state, "scale_calibrated"):
            self.set_scale_calibration(
                getattr(state, "scale_factor", 1.0),
                bool(getattr(state, "scale_calibrated", False)),
            )
        self._sync_parameter_visibility()
        self._sync_overlay_controls()
        self._render_empty_preview()

    @property
    def combo_src_type(self) -> QComboBox:
        """Compatibility alias for ``combo_source_type``."""
        return self.combo_source_type

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        make_transparent_scroll_area(scroll, content)
        root = QVBoxLayout(content)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(12)

        config_box, cb_layout = create_section_card("Spatial Graph & Permutation Test")

        form = QFormLayout()
        form.setSpacing(6)

        self.combo_interaction_method = QComboBox()
        self.combo_interaction_method.addItems(list(INTERACTION_METHOD_CHOICES))
        self.combo_interaction_method.setToolTip(
            "COZI (Conditional Z-Score of Interaction) tests directional enrichment by permuting target labels "
            "while holding source cells fixed, and reports Conditional Cell Ratio (CCR: fraction of source cells "
            "contacting at least one target neighbor).\n"
            "Classical / Squidpy tests symmetric total contact edge counts against random label permutations."
        )
        form.addRow("Method:", self.combo_interaction_method)

        self.combo_graph_mode = _GraphModeComboBox()
        for g_key in _GRAPH_MODE_KEY_SPECS:
            self.combo_graph_mode.addItem(
                _graph_mode_label_for_key(g_key, calibrated=self.scale_calibrated),
                userData=g_key,
            )
        self.combo_graph_mode.setToolTip(
            "Defines which nearby cells count as spatial neighbors: Voronoi-Delaunay connects adjacent cell "
            "territories (1, 2, or 3 hops), KNN connects each cell's k nearest neighbors, and Fixed Radius "
            "connects all cells within the specified distance."
        )
        form.addRow("Graph Mode:", self.combo_graph_mode)

        self.chk_exact_ring = QCheckBox("Exact Geodesic Ring (d = hop)")
        self.chk_exact_ring.setChecked(True)
        self.chk_exact_ring.setToolTip(
            "When checked, 2-hop or 3-hop graphs include only cells at exact graph distance d = hop "
            "(a concentric shell); when unchecked, all neighbors up to distance <= hop are included."
        )
        self.lbl_exact_ring = QLabel("Ring Mode:")
        form.addRow(self.lbl_exact_ring, self.chk_exact_ring)

        self.spin_max_edge = QDoubleSpinBox()
        self.spin_max_edge.setRange(0.0, 100000.0)
        self.spin_max_edge.setDecimals(1)
        self.spin_max_edge.setSingleStep(10.0)
        self.spin_max_edge.setSpecialValueText("Off (None)")
        self.spin_max_edge.setValue(100.0)
        self.spin_max_edge.setSuffix(" px")
        self.spin_max_edge.setToolTip(
            "Prunes unusually long Delaunay triangulation edges spanning empty background, tissue gaps, "
            "or lumens so distant cells across acellular spaces are not linked as neighbors (0 = no cutoff)."
        )
        self.lbl_max_edge = QLabel("Max Edge (px):")
        form.addRow(self.lbl_max_edge, self.spin_max_edge)

        self.spin_k = QSpinBox()
        self.spin_k.setRange(1, 200)
        self.spin_k.setValue(10)
        self.spin_k.setToolTip("Number of nearest spatial neighbors connected to each cell.")
        self.lbl_k = QLabel("Neighbors (k):")
        form.addRow(self.lbl_k, self.spin_k)

        self.spin_radius = QDoubleSpinBox()
        self.spin_radius.setRange(0.1, 100000.0)
        self.spin_radius.setDecimals(1)
        self.spin_radius.setSingleStep(5.0)
        self.spin_radius.setValue(50.0)
        self.spin_radius.setSuffix(" px")
        self.spin_radius.setToolTip(
            "Maximum center-to-center distance for two cells to be connected as spatial neighbors."
        )
        self.lbl_radius = QLabel("Radius (px):")
        form.addRow(self.lbl_radius, self.spin_radius)

        self.spin_permutations = QSpinBox()
        self.spin_permutations.setRange(50, 5000)
        self.spin_permutations.setSingleStep(50)
        self.spin_permutations.setValue(1000)
        self.spin_permutations.setToolTip(
            "Number of random cell-type label shuffles per sample used to estimate the null contact "
            "distribution and empirical Z-score (more permutations give smoother p-values)."
        )
        form.addRow("Permutations:", self.spin_permutations)

        self.spin_fdr = QDoubleSpinBox()
        self.spin_fdr.setRange(0.001, 0.50)
        self.spin_fdr.setDecimals(3)
        self.spin_fdr.setSingleStep(0.01)
        self.spin_fdr.setValue(0.05)
        self.spin_fdr.setToolTip(
            "Benjamini-Hochberg False Discovery Rate (q-value) cutoff used to classify cell-type pairs "
            "as statistically significant Attraction or Avoidance."
        )
        form.addRow("FDR Threshold:", self.spin_fdr)
        self.combo_graph_mode.currentTextChanged.connect(self._sync_parameter_visibility)

        cb_layout.addLayout(form)

        self.btn_run = QPushButton("Run Interaction Analysis")
        self.btn_run.setStyleSheet(BUTTON_CTA)
        self.btn_run.setMinimumHeight(28)
        self.btn_run.clicked.connect(lambda: self.run_analysis())
        cb_layout.addWidget(self.btn_run)

        root.addWidget(config_box)

        edge_box, edge_layout = create_section_card("Canvas Spatial Overlay")

        ov_form = QFormLayout()
        ov_form.setSpacing(6)
        self.combo_overlay_kind = QComboBox()
        self.combo_overlay_kind.addItems(list(OVERLAY_KIND_CHOICES))
        self.combo_overlay_kind.currentTextChanged.connect(self._sync_overlay_controls)
        ov_form.addRow("Overlay:", self.combo_overlay_kind)

        self.lbl_shell_layers = QLabel("Shell Depth:")
        self.combo_shell_layers = QComboBox()
        self.combo_shell_layers.addItems(list(SHELL_LAYER_DEPTH_CHOICES.keys()))
        ov_form.addRow(self.lbl_shell_layers, self.combo_shell_layers)

        self.lbl_shell_geometry = QLabel("Shell Geometry:")
        self.combo_shell_geometry = _GeometryComboBox()
        self.combo_shell_geometry.addItems(list(SHELL_GEOMETRY_CHOICES))
        self.combo_shell_geometry.configure_geometry_sync(
            auto_resolver=lambda: select_best_available_geometry(
                self.ctx, self.df, scoped_samples=self._scoped_samples
            ),
            choice_map=_BASE_TO_SHELL_GEOMETRY,
            on_user_select=self._set_user_selected_geometry,
        )
        ov_form.addRow(self.lbl_shell_geometry, self.combo_shell_geometry)

        self.lbl_nnd_geometry = QLabel("NND Geometry:")
        self.combo_nnd_geometry = _GeometryComboBox()
        self.combo_nnd_geometry.addItems(list(RENDER_GEOMETRY_CHOICES))
        self.combo_nnd_geometry.configure_geometry_sync(
            auto_resolver=lambda: select_best_available_geometry(
                self.ctx, self.df, scoped_samples=self._scoped_samples
            ),
            on_user_select=self._set_user_selected_geometry,
        )
        ov_form.addRow(self.lbl_nnd_geometry, self.combo_nnd_geometry)

        self.lbl_voronoi_radius = QLabel("Max Voronoi Radius (px):")
        self.spin_voronoi_radius = QDoubleSpinBox()
        self.spin_voronoi_radius.setRange(1.0, 100_000.0)
        self.spin_voronoi_radius.setDecimals(1)
        self.spin_voronoi_radius.setSingleStep(5.0)
        self.spin_voronoi_radius.setValue(50.0)
        self.spin_voronoi_radius.setSuffix(" px")
        self.spin_voronoi_radius.setToolTip(
            "Maximum radius used for Voronoi cell clipping on spatial canvas overlays."
        )
        ov_form.addRow(self.lbl_voronoi_radius, self.spin_voronoi_radius)
        edge_layout.addLayout(ov_form)

        pair_row = QHBoxLayout()
        pair_row.setSpacing(8)
        self.lbl_source_type = QLabel("Source:")
        pair_row.addWidget(self.lbl_source_type)
        self.combo_source_type = QComboBox()
        pair_row.addWidget(self.combo_source_type, 1)
        self.lbl_target_type = QLabel("Target:")
        pair_row.addWidget(self.lbl_target_type)
        self.combo_target_type = QComboBox()
        pair_row.addWidget(self.combo_target_type, 1)
        edge_layout.addLayout(pair_row)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.btn_highlight_edges = QPushButton("Render Spatial Overlay on Canvas")
        self.btn_highlight_edges.setStyleSheet(BUTTON_SECONDARY)
        self.btn_highlight_edges.setMinimumHeight(28)
        self.btn_highlight_edges.clicked.connect(self.highlight_edges_on_canvas)
        btn_row.addWidget(self.btn_highlight_edges, 1)

        self.btn_clear_overlay = QPushButton("Clear")
        self.btn_clear_overlay.setStyleSheet(BUTTON_SECONDARY)
        self.btn_clear_overlay.setMinimumHeight(28)
        self.btn_clear_overlay.clicked.connect(self.clear_canvas_overlays)
        btn_row.addWidget(self.btn_clear_overlay)
        edge_layout.addLayout(btn_row)
        root.addWidget(edge_box)

        plot_box, plot_layout = create_section_card(margins=(10, 6, 10, 10), spacing=8)

        hdr_row = QHBoxLayout()
        lbl_title = QLabel("Interaction Z-Score Matrix")
        style_section_header(lbl_title, subtitle=False)
        hdr_row.addWidget(lbl_title)
        hdr_row.addStretch(1)

        self.btn_popout = QPushButton("\u2922 Pop-up Window")
        self.btn_popout.setStyleSheet(POPOUT_BUTTON_STYLE)
        self.btn_popout.setMinimumHeight(28)
        self.btn_popout.setToolTip("Open Pairwise Interactions Figure Studio")
        self.btn_popout.clicked.connect(self.open_popup_window)
        hdr_row.addWidget(self.btn_popout)
        plot_layout.addLayout(hdr_row)

        self.figure = Figure(figsize=(5.5, 4.2), dpi=100)
        self.figure.patch.set_facecolor(COLOR_WELL_BG)
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.canvas.setMinimumHeight(240)
        self.canvas.setToolTip("Double-click to open Pairwise Interactions Figure Studio")
        self.canvas.mouseDoubleClickEvent = self._on_canvas_double_click
        plot_layout.addWidget(self.canvas, 1)

        self.lbl_status = QLabel("Load single-cell data to analyze spatial interactions.")
        self.lbl_status.setStyleSheet(SECTION_SUBTITLE_STYLE)
        self.lbl_status.setWordWrap(True)
        plot_layout.addWidget(self.lbl_status)

        root.addWidget(plot_box, 1)
        scroll.setWidget(content)
        outer.addWidget(scroll, 1)
        configure_dark_comboboxes(self)
        apply_dark_tooltip_theme()

    def _sync_overlay_controls(self) -> None:
        if not hasattr(self, "combo_overlay_kind"):
            return
        kind = self.combo_overlay_kind.currentText()
        is_pairwise = kind == "Pairwise Interacting Edges (Source <-> Target)"
        is_shells = kind == "1-, 2-, and 3-Layer Neighbor Shells"
        is_nnd = kind == OVERLAY_NND

        self.lbl_source_type.setText("Anchor:" if is_shells else "Source:")
        self.lbl_source_type.setVisible(is_pairwise or is_shells or is_nnd)
        self.combo_source_type.setVisible(is_pairwise or is_shells or is_nnd)
        self.lbl_target_type.setVisible(is_pairwise or is_nnd)
        self.combo_target_type.setVisible(is_pairwise or is_nnd)
        self.lbl_shell_layers.setVisible(is_shells)
        self.combo_shell_layers.setVisible(is_shells)
        self.lbl_shell_geometry.setVisible(is_shells)
        self.combo_shell_geometry.setVisible(is_shells)
        if hasattr(self, "lbl_nnd_geometry"):
            self.lbl_nnd_geometry.setVisible(is_nnd)
            self.combo_nnd_geometry.setVisible(is_nnd)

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

    def _current_graph_spec(self) -> Tuple[str, int]:
        raw_key = self.combo_graph_mode.currentData()
        if isinstance(raw_key, str) and raw_key in _GRAPH_MODE_KEY_SPECS:
            return _GRAPH_MODE_KEY_SPECS[raw_key]
        resolved = _resolve_graph_mode_key(self.combo_graph_mode.currentText())
        if resolved is not None and resolved in _GRAPH_MODE_KEY_SPECS:
            return _GRAPH_MODE_KEY_SPECS[resolved]
        return GRAPH_MODE_SPECS.get(self.combo_graph_mode.currentText(), ("delaunay", 1))

    def _sync_parameter_visibility(self) -> None:
        mode, hop = self._current_graph_spec()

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

    def _effective_scale(self) -> float:
        return float(self.scale_factor) if self.scale_calibrated else 1.0

    def _set_user_selected_geometry(self, explicit: bool) -> None:
        self._user_selected_geometry = bool(explicit)

    def _auto_select_shell_geometry(self) -> str:
        if self._user_selected_geometry:
            return _normalize_shell_geometry(
                self.combo_shell_geometry.currentText(),
                ctx=self.ctx,
                df=self.df,
                scoped_samples=self._scoped_samples,
            )
        best = select_best_available_geometry(
            self.ctx,
            self.df,
            scoped_samples=self._scoped_samples,
        )
        target = _BASE_TO_SHELL_GEOMETRY.get(best, SHELL_GEOMETRY_CHOICES[1])
        if hasattr(self, "combo_shell_geometry"):
            self.combo_shell_geometry.set_auto_selection_text(target)
        if hasattr(self, "combo_nnd_geometry"):
            self.combo_nnd_geometry.set_auto_selection_text(best)
        return target

    def _get_voronoi_radius_px(self) -> float:
        val = (
            float(self.spin_voronoi_radius.value())
            if hasattr(self, "spin_voronoi_radius")
            else 50.0
        )
        eff = self._effective_scale()
        return max(1.0, val / eff) if eff > 0.0 else max(1.0, val)

    def set_scale_calibration(self, scale_factor: float, calibrated: bool) -> None:
        """Update physical scale (µm/px) and rescale spatial graph distances between px and µm."""
        sf = float(scale_factor) if (scale_factor and float(scale_factor) > 0) else 1.0
        is_cal = bool(calibrated and sf > 0)
        prev_cal = bool(self.scale_calibrated)
        prev_eff = self.scale_factor if prev_cal else 1.0
        new_eff = sf if is_cal else 1.0
        unit_transition = is_cal != prev_cal
        scale_changed = abs(new_eff - prev_eff) > 1e-12 or unit_transition
        ratio = (new_eff / prev_eff) if unit_transition else 1.0

        unit = "\u00b5m" if is_cal else "px"
        decimals = 2 if is_cal else 1

        spins_to_rescale = [self.spin_radius, self.spin_max_edge]
        if hasattr(self, "spin_voronoi_radius"):
            spins_to_rescale.append(self.spin_voronoi_radius)
        for spin in spins_to_rescale:
            spin.blockSignals(True)
            try:
                val = float(spin.value())
                spin.setDecimals(decimals)
                spin.setSuffix(f" {unit}")
                if unit_transition and val > 0.0:
                    new_val = val * ratio
                    if not is_cal:
                        new_val = round(new_val, 1)
                    spin.setValue(new_val)
            finally:
                spin.blockSignals(False)

        self.lbl_max_edge.setText(f"Max Edge ({unit}):")
        self.lbl_radius.setText(f"Radius ({unit}):")
        if hasattr(self, "lbl_voronoi_radius"):
            self.lbl_voronoi_radius.setText(f"Max Voronoi Radius ({unit}):")
        if hasattr(self, "combo_graph_mode"):
            cur_idx = self.combo_graph_mode.currentIndex()
            self.combo_graph_mode.blockSignals(True)
            try:
                for i in range(self.combo_graph_mode.count()):
                    g_key = self.combo_graph_mode.itemData(i)
                    if isinstance(g_key, str) and g_key in ("knn_radius", "radius"):
                        self.combo_graph_mode.setItemText(
                            i, _graph_mode_label_for_key(g_key, calibrated=is_cal)
                        )
                if cur_idx >= 0:
                    self.combo_graph_mode.setCurrentIndex(cur_idx)
            finally:
                self.combo_graph_mode.blockSignals(False)
        self.scale_factor = sf
        self.scale_calibrated = is_cal
        if scale_changed and (
            self.last_graph is not None
            or self.last_result is not None
            or self.last_nnd_result is not None
        ):
            self.last_graph = None
            self.last_result = None
            self.last_nnd_result = None
            self.last_highlighted_edges = None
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
        """Set active single-cell DataFrame or AnnData, phenotype column, scale factor, and context."""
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
        if markers is not None:
            self.markers = list(markers)
        self.celltype_col = _resolve_cell_type_col_safe(self.df, celltype_col)

        eff_ctx = ctx if ctx is not None else self.ctx
        ctx_state = getattr(eff_ctx, "state", None) if eff_ctx is not None else None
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
        self._auto_select_shell_geometry()

        types = _extract_unique_types(self.df, self.celltype_col)
        prev_src = self.combo_source_type.currentText()
        prev_tgt = self.combo_target_type.currentText()
        self.combo_source_type.blockSignals(True)
        self.combo_target_type.blockSignals(True)
        self.combo_source_type.clear()
        self.combo_target_type.clear()
        self.combo_source_type.addItems(types)
        self.combo_target_type.addItems(types)
        if prev_src in types:
            self.combo_source_type.setCurrentText(prev_src)
        if prev_tgt in types:
            self.combo_target_type.setCurrentText(prev_tgt)
        elif len(types) >= 2:
            self.combo_target_type.setCurrentIndex(1)
        self.combo_source_type.blockSignals(False)
        self.combo_target_type.blockSignals(False)

        n_rows = len(self.df) if self.df is not None else 0
        new_fp = compute_dataset_fingerprint(
            self.df,
            self.celltype_col,
            sample_col=self._effective_sample_col(self.df),
            donor_col=self.donor_col,
            scale_factor=self.scale_factor,
            scale_calibrated=self.scale_calibrated,
            group_map=self.group_map,
        )
        fp_changed = self._data_fingerprint is not None and new_fp != self._data_fingerprint
        self._data_fingerprint = new_fp
        if (self.last_graph is not None or self.last_result is not None) and (
            self.df is None
            or fp_changed
            or (self.last_graph is not None and self.last_graph.n_cells != n_rows)
        ):
            self.last_graph = None
            self.last_result = None
            self.last_nnd_result = None
            self.last_highlighted_edges = None
            self._render_empty_preview()
            clear_stale_studio_dialog(self.popup_dialog)

        self.lbl_status.setText(
            f"Ready: {n_rows} cells, {len(types)} cell types."
            if n_rows > 0
            else "No cells loaded."
        )

    def _current_graph_kwargs(self) -> Dict[str, Any]:
        mode, hop = self._current_graph_spec()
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
            "calibrated": bool(self.scale_calibrated),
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
        method_label = (
            self.combo_interaction_method.currentText()
            if hasattr(self, "combo_interaction_method")
            else INTERACTION_METHOD_COZI
        )
        method_code = _INTERACTION_METHOD_CODES.get(
            method_label,
            "classical" if "classical" in method_label.lower() else "cozi",
        )

        eff_sample_col = self._effective_sample_col(df_snap)
        eff_group_map = (
            dict(self.group_map)
            if self.group_map is not None
            else infer_sample_group_map(
                df_snap,
                sample_col=eff_sample_col,
                cell_type_col=ct_col,
            )
        )

        eff_donor_col = (
            self.donor_col if (self.donor_col and self.donor_col in df_snap.columns) else None
        )

        def _run() -> InteractionResult:
            if method_code == "cozi":
                return run_cozi_interactions(
                    df_snap,
                    cell_type_col=ct_col,
                    sample_col=eff_sample_col,
                    donor_col=eff_donor_col,
                    n_permutations=n_perm,
                    fdr_threshold=fdr_thr,
                    group_map=eff_group_map,
                    **kwargs,
                )
            return run_pairwise_interactions(
                df_snap,
                cell_type_col=ct_col,
                sample_col=eff_sample_col,
                donor_col=eff_donor_col,
                n_permutations=n_perm,
                fdr_threshold=fdr_thr,
                group_map=eff_group_map,
                method="classical",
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
            self.popup_dialog.update_result(
                res,
                ctx=self.ctx,
                df=self.df,
                celltype_col=self.celltype_col,
            )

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
        self.figure.patch.set_facecolor(COLOR_WELL_BG)
        ax = self.figure.add_subplot(111)
        ax.set_facecolor(COLOR_WELL_BG)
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
        self.figure.patch.set_facecolor(COLOR_WELL_BG)
        ax = self.figure.add_subplot(111)
        ax.set_facecolor(COLOR_WELL_BG)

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
        method_tag = str(result.metadata.get("method", "classical")).strip().lower()
        cbar_lbl = "COZI Z-Score" if method_tag == "cozi" else "Z-Score"
        cbar.set_label(cbar_lbl, color="#E0E0E0", fontsize=9)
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

    def clear_canvas_overlays(self) -> int:
        """Clear Interactions spatial overlay layers and legend entries from Napari."""
        return clear_canvas_overlays(self.ctx, "interactions")

    @staticmethod
    def _graph_matches_kwargs(
        g_cand: Optional[SpatialGraphResult],
        target_kwargs: Dict[str, Any],
        n_cells: int,
        eff_sample_col: Optional[str],
    ) -> bool:
        if g_cand is None or g_cand.n_cells != n_cells:
            return False
        if g_cand.mode != target_kwargs["mode"]:
            return False
        p = g_cand.params or {}
        if bool(p.get("calibrated")) != bool(target_kwargs["calibrated"]):
            return False
        if abs(float(p.get("microns_per_pixel", 1.0)) - float(target_kwargs["microns_per_pixel"])) > 1e-9:
            return False
        if eff_sample_col is not None and p.get("sample_col") is not None:
            if str(p.get("sample_col")) != str(eff_sample_col):
                return False
        if int(p.get("hop", 1)) != int(target_kwargs["hop"]):
            return False
        if bool(p.get("exact_ring", True)) != bool(target_kwargs["exact_ring"]):
            return False
        if int(p.get("k", -1)) != int(target_kwargs["k"]):
            return False
        if abs(float(p.get("radius_um", -1.0)) - float(target_kwargs["radius_um"])) > 1e-9:
            return False
        req_max_e = target_kwargs["max_edge_um"]
        if target_kwargs["mode"] == "delaunay" and req_max_e is None:
            req_max_e = 75.0 if bool(target_kwargs["calibrated"]) else 150.0
        cand_max_e = p.get("max_edge_um")
        if (cand_max_e is None) != (req_max_e is None):
            return False
        if cand_max_e is not None and req_max_e is not None:
            if abs(float(cand_max_e) - float(req_max_e)) > 1e-9:
                return False
        return True

    def _get_or_build_graph(self, *, force_1hop_delaunay: bool = False) -> SpatialGraphResult:
        eff_sample_col = self._effective_sample_col(self.df)
        n_cells = len(self.df) if self.df is not None else 0
        cur_kwargs = self._current_graph_kwargs()
        if force_1hop_delaunay:
            target_kwargs = dict(cur_kwargs)
            target_kwargs["mode"] = "delaunay"
            target_kwargs["hop"] = 1
            max_e_val = float(self.spin_max_edge.value())
            target_kwargs["max_edge_um"] = max_e_val if max_e_val > 0.0 else None
        else:
            target_kwargs = cur_kwargs

        res_graph = self.last_result.graph_result if self.last_result is not None else None
        if self._graph_matches_kwargs(res_graph, target_kwargs, n_cells, eff_sample_col):
            g_res = res_graph  # type: ignore[assignment]
        elif self._graph_matches_kwargs(self.last_graph, target_kwargs, n_cells, eff_sample_col):
            g_res = self.last_graph  # type: ignore[assignment]
        else:
            g_res = build_spatial_graph(
                self.df,
                sample_col=eff_sample_col,
                **target_kwargs,
            )
            if not force_1hop_delaunay or (
                cur_kwargs["mode"] == "delaunay" and int(cur_kwargs["hop"]) == 1
            ):
                self.last_graph = g_res

        if g_res.coords_yx is None and self.df is not None and not self.df.empty:
            canon = ensure_canonical_dataframe(self.df, inplace=False, require_coordinates=False)
            if {COL_Y, COL_X}.issubset(canon.columns):
                g_res.coords_yx = np.column_stack(
                    [
                        pd.to_numeric(canon[COL_Y], errors="coerce").to_numpy(dtype=np.float64),
                        pd.to_numeric(canon[COL_X], errors="coerce").to_numpy(dtype=np.float64),
                    ]
                )
        return g_res

    @staticmethod
    def _matching_canvas_samples(
        available_keys: Sequence[str],
        canvas_ctx: Any,
    ) -> List[str]:
        avail = list(available_keys)
        if not avail or not canvas_ctx.active_samples:
            return avail
        exact = set(canvas_ctx.active_samples)
        norm = {
            normalize_sample_key(s)
            for s in canvas_ctx.active_samples
            if normalize_sample_key(s)
        }
        return [s for s in avail if s in exact or normalize_sample_key(s) in norm]

    @staticmethod
    def _filter_df_to_active_canvas(
        df_in: pd.DataFrame,
        canvas_ctx: Any,
        *,
        sample_col: Optional[str] = None,
    ) -> Tuple[pd.DataFrame, Optional[str]]:
        """Filter DataFrame strictly to active canvas samples when sample column exists."""
        s_col = (
            sample_col
            if (sample_col and sample_col in df_in.columns)
            else find_sample_column(df_in)
        )
        active = list(getattr(canvas_ctx, "active_samples", []) or [])
        if s_col and s_col in df_in.columns:
            if not active:
                return df_in, s_col
            s_vals = df_in[s_col].astype("string").fillna("")
            exact = set(active)
            norm = {
                normalize_sample_key(s)
                for s in active
                if normalize_sample_key(s)
            }
            mask = s_vals.isin(exact) | s_vals.map(normalize_sample_key).isin(norm)
            return df_in.loc[mask].copy(), s_col
        return df_in, None

    def _render_voronoi_cells_overlay(
        self,
        viewer: Any,
        canvas_ctx: Any,
        *,
        opacity: float = 1.0,
    ) -> List[Any]:
        if viewer is None or not hasattr(viewer, "add_shapes"):
            return []
        work_df, s_col = self._filter_df_to_active_canvas(
            self.df, canvas_ctx, sample_col=self._effective_sample_col(self.df)
        )
        if work_df.empty:
            return []
        radius_px = self._get_voronoi_radius_px()
        vor_radius_arg = (
            radius_px * float(canvas_ctx.scale_val)
            if canvas_ctx.calibrated
            else radius_px
        )
        vor = compute_clipped_voronoi_cells(
            work_df,
            sample_col=s_col if (s_col and s_col in work_df.columns) else COL_SAMPLE,
            x_col=COL_X,
            y_col=COL_Y,
            pixel_size_um=float(canvas_ctx.scale_val),
            calibrated=bool(canvas_ctx.calibrated),
            max_cell_radius_um=vor_radius_arg,
            clip_polygons_yx_by_sample=canvas_ctx.clip_polygons_yx_by_sample or None,
            image_shapes_by_sample=canvas_ctx.image_shapes_by_sample or None,
            exclusion_polygons_yx_by_sample=canvas_ctx.exclusion_polygons_yx_by_sample or None,
        )

        if self.celltype_col in work_df.columns:
            raw_labels: List[str] = []
            for val in work_df[self.celltype_col]:
                if pd.isna(val):
                    raw_labels.append("")
                else:
                    txt = str(val).strip()
                    raw_labels.append("" if txt.lower() in _NULL_TYPE_STRINGS else txt)
        else:
            raw_labels = ["Cell"] * len(work_df)

        unique_valid = sorted({lbl for lbl in raw_labels if lbl})
        ctx_colors = resolve_ctx_celltype_colors(self.ctx, unique_valid)
        color_map = {
            ct: ctx_colors.get(
                ct,
                CANONICAL_CELLTYPE_PALETTE[idx % len(CANONICAL_CELLTYPE_PALETTE)],
            )
            for idx, ct in enumerate(unique_valid)
        }

        if s_col and s_col in work_df.columns:
            target_samples = self._matching_canvas_samples(
                list(vor.sample_slices.keys()), canvas_ctx
            )
        elif len(canvas_ctx.active_samples) <= 1:
            target_samples = list(vor.sample_slices.keys())
        else:
            target_samples = []
        multi = len(target_samples) > 1
        created: List[Any] = []
        for s_name in target_samples:
            reg_sample = (
                s_name
                if (s_col and s_col in work_df.columns)
                else (canvas_ctx.active_samples[0] if len(canvas_ctx.active_samples) == 1 else None)
            )
            idx_arr = vor.sample_slices.get(s_name, np.empty(0, dtype=np.int64))
            polys: List[np.ndarray] = []
            cell_hexes: List[str] = []
            cell_hex_labels: List[str] = []
            for idx in idx_arr:
                poly = vor.polygons_yx[int(idx)]
                if poly is None or len(poly) < 3:
                    continue
                ct = raw_labels[int(idx)]
                polys.append(poly)
                cell_hex_labels.append(ct)
                cell_hexes.append(color_map.get(ct, "#CCCCCC") if ct else "#CCCCCC")
            if not polys:
                continue

            rgba = hex_colors_to_rgba(cell_hexes, alpha=0.5)
            layer_name = f"Voronoi Cells - {s_name}" if multi else "Voronoi Cells"
            trans = canvas_ctx.translation_for(reg_sample or s_name)
            lyr = viewer.add_shapes(
                polys,
                shape_type="polygon",
                face_color=rgba,
                edge_color="#1F232B",
                edge_width=0.5,
                opacity=opacity,
                name=layer_name,
                scale=(canvas_ctx.scale_val, canvas_ctx.scale_val),
                translate=trans,
            )
            register_spatial_overlay_layer(
                self.ctx,
                lyr,
                sample_name=reg_sample,
                tab_key="interactions",
                base_name="Voronoi Cells",
                legend_color="#44AA44",
                layer_type="shapes",
                extra_metadata={
                    "cell_phenotypes": cell_hex_labels,
                    "phenotype_alpha": 0.5,
                    "geometry": GEOMETRY_VORONOI,
                },
            )
            created.append(lyr)
        return created

    def _render_delaunay_mesh_overlay(
        self,
        viewer: Any,
        canvas_ctx: Any,
        *,
        edge_color: str = "#56B4E9",
        edge_width: float = 1.0,
        opacity: float = 0.75,
    ) -> np.ndarray:
        delaunay_graph = self._get_or_build_graph(force_1hop_delaunay=True)
        max_edge_val = float(self.spin_max_edge.value())
        max_len_px: Optional[float] = None
        if max_edge_val > 0.0:
            eff = float(canvas_ctx.scale_val)
            max_len_px = max_edge_val / eff if eff > 0.0 else max_edge_val

        if not delaunay_graph.sample_slices:
            if len(canvas_ctx.active_samples) > 1:
                return np.empty((0, 2, 2), dtype=np.float64)
            segs = extract_graph_edge_segments_yx(delaunay_graph, max_length_px=max_len_px)
            if len(segs) > 20000:
                segs = segs[np.linspace(0, len(segs) - 1, 20000, dtype=int)]
            if len(segs) > 0 and viewer is not None and hasattr(viewer, "add_shapes"):
                single_s = canvas_ctx.active_samples[0] if len(canvas_ctx.active_samples) == 1 else None
                trans = canvas_ctx.translation_for(single_s) if single_s else (0.0, 0.0)
                lyr = viewer.add_shapes(
                    segs,
                    shape_type="line",
                    edge_color=edge_color,
                    edge_width=edge_width,
                    opacity=opacity,
                    name="Delaunay Triangulation",
                    scale=(canvas_ctx.scale_val, canvas_ctx.scale_val),
                    translate=trans,
                )
                register_spatial_overlay_layer(
                    self.ctx,
                    lyr,
                    sample_name=single_s,
                    tab_key="interactions",
                    base_name="Delaunay Triangulation",
                    legend_color=edge_color,
                    layer_type="shapes",
                )
            return segs

        target_samples = self._matching_canvas_samples(
            list(delaunay_graph.sample_slices.keys()), canvas_ctx
        )
        if not target_samples:
            return np.empty((0, 2, 2), dtype=np.float64)

        multi = len(target_samples) > 1
        all_chunks: List[np.ndarray] = []
        for s_name in target_samples:
            segs = extract_graph_edge_segments_yx(
                delaunay_graph,
                sample_name=s_name,
                max_length_px=max_len_px,
            )
            if len(segs) == 0:
                continue
            if len(segs) > 20000:
                segs = segs[np.linspace(0, len(segs) - 1, 20000, dtype=int)]
            all_chunks.append(segs)
            if viewer is not None and hasattr(viewer, "add_shapes"):
                layer_name = (
                    f"Delaunay Triangulation - {s_name}" if multi else "Delaunay Triangulation"
                )
                trans = canvas_ctx.translation_for(s_name)
                lyr = viewer.add_shapes(
                    segs,
                    shape_type="line",
                    edge_color=edge_color,
                    edge_width=edge_width,
                    opacity=opacity,
                    name=layer_name,
                    scale=(canvas_ctx.scale_val, canvas_ctx.scale_val),
                    translate=trans,
                )
                register_spatial_overlay_layer(
                    self.ctx,
                    lyr,
                    sample_name=s_name,
                    tab_key="interactions",
                    base_name="Delaunay Triangulation",
                    legend_color=edge_color,
                    layer_type="shapes",
                )

        if not all_chunks:
            return np.empty((0, 2, 2), dtype=np.float64)
        return np.vstack(all_chunks)

    def _render_concentric_shells_overlay(
        self,
        viewer: Any,
        canvas_ctx: Any,
    ) -> np.ndarray:
        anchor_type = self.combo_source_type.currentText().strip()
        if not anchor_type or self.celltype_col not in self.df.columns:
            return np.empty((0, 2, 2), dtype=np.float64)

        max_layers = SHELL_LAYER_DEPTH_CHOICES.get(self.combo_shell_layers.currentText(), 3)
        shell_geom = _normalize_shell_geometry(
            self.combo_shell_geometry.currentText(),
            ctx=self.ctx,
            df=self.df,
            scoped_samples=self._scoped_samples,
        )
        want_mask = shell_geom == SHELL_GEOMETRY_CHOICES[0]
        allow_voronoi = shell_geom == SHELL_GEOMETRY_CHOICES[1]
        allow_centroid = shell_geom == SHELL_GEOMETRY_CHOICES[2]

        g_res = self._get_or_build_graph(force_1hop_delaunay=False)
        if g_res.mode == "delaunay" and int(g_res.params.get("hop", 1)) != 1:
            g_res = self._get_or_build_graph(force_1hop_delaunay=True)

        vor = None
        labels = (
            self.df[self.celltype_col]
            .astype("string")
            .fillna("")
            .str.strip()
            .tolist()
        )
        coords_yx = g_res.coords_yx
        if coords_yx is None:
            return np.empty((0, 2, 2), dtype=np.float64)

        if g_res.sample_slices:
            target_samples = self._matching_canvas_samples(
                list(g_res.sample_slices.keys()), canvas_ctx
            )
            if not target_samples:
                return np.empty((0, 2, 2), dtype=np.float64)
        elif len(canvas_ctx.active_samples) == 1:
            target_samples = [canvas_ctx.active_samples[0]]
        elif not canvas_ctx.active_samples:
            target_samples = [COL_SAMPLE]
        else:
            return np.empty((0, 2, 2), dtype=np.float64)

        n_target = len(target_samples)
        multi = n_target > 1
        all_hop_segs: List[np.ndarray] = []

        for s_name in target_samples:
            has_slices = bool(g_res.sample_slices)
            shell_res = compute_concentric_neighbor_layers(
                g_res,
                labels,
                [anchor_type],
                max_layers=max_layers,
                sample_name=s_name if has_slices else None,
            )
            if has_slices:
                s_idx = g_res.sample_slices.get(s_name)
                if s_idx is None:
                    nkey = normalize_sample_key(s_name)
                    for k_s, arr_s in g_res.sample_slices.items():
                        if normalize_sample_key(k_s) == nkey:
                            s_idx = arr_s
                            break
                if s_idx is None or len(s_idx) == 0:
                    continue
            else:
                s_idx = np.arange(len(self.df), dtype=np.int64)

            trans = canvas_ctx.translation_for(s_name)
            rendered_sample = False

            if want_mask and viewer is not None and hasattr(viewer, "add_image"):
                mask_2d = resolve_sample_nuclear_mask(
                    self.ctx,
                    s_name if has_slices else None,
                    total_candidates=max(1, n_target),
                )
                if mask_2d is not None:
                    sub_df = self.df.iloc[s_idx]
                    obj_ids = resolve_cell_mask_ids(mask_2d, sub_df)
                    if np.any(obj_ids > 0):
                        for k in range(0, max_layers + 1):
                            sel_mask = shell_res.cell_layer[s_idx] == k
                            sel_ids = obj_ids[sel_mask]
                            sel_ids = sel_ids[sel_ids > 0]
                            if sel_ids.size == 0:
                                continue
                            hex_c, base_name = SHELL_LAYER_SPECS[k]
                            layer_name = f"{base_name} - {s_name}" if multi else base_name
                            lyr = render_binary_mask_layer(
                                viewer,
                                mask_2d,
                                sel_ids,
                                name=layer_name,
                                hex_color=hex_c,
                                opacity=0.80,
                                scale=(canvas_ctx.scale_val, canvas_ctx.scale_val),
                                translate=trans,
                            )
                            if lyr is not None:
                                register_spatial_overlay_layer(
                                    self.ctx,
                                    lyr,
                                    sample_name=s_name if has_slices else None,
                                    tab_key="interactions",
                                    base_name=base_name,
                                    legend_color=hex_c,
                                    layer_type="image",
                                    extra_metadata={
                                        "shell_layer": k,
                                        "anchor_type": anchor_type,
                                        "geometry": GEOMETRY_MASK,
                                    },
                                )
                                rendered_sample = True

            if (
                not rendered_sample
                and allow_voronoi
                and viewer is not None
                and hasattr(viewer, "add_shapes")
            ):
                if vor is None:
                    s_col = self._effective_sample_col(self.df) or COL_SAMPLE
                    radius_px = self._get_voronoi_radius_px()
                    vor_radius_arg = (
                        radius_px * float(canvas_ctx.scale_val)
                        if canvas_ctx.calibrated
                        else radius_px
                    )
                    vor = compute_clipped_voronoi_cells(
                        self.df,
                        sample_col=s_col if s_col in self.df.columns else COL_SAMPLE,
                        x_col=COL_X,
                        y_col=COL_Y,
                        pixel_size_um=float(canvas_ctx.scale_val),
                        calibrated=bool(canvas_ctx.calibrated),
                        max_cell_radius_um=vor_radius_arg,
                        clip_polygons_yx_by_sample=canvas_ctx.clip_polygons_yx_by_sample or None,
                        image_shapes_by_sample=canvas_ctx.image_shapes_by_sample or None,
                        exclusion_polygons_yx_by_sample=canvas_ctx.exclusion_polygons_yx_by_sample or None,
                    )
                for k in range(0, max_layers + 1):
                    layer_cells = s_idx[shell_res.cell_layer[s_idx] == k]
                    if layer_cells.size == 0:
                        continue
                    hex_c, base_name = SHELL_LAYER_SPECS[k]
                    layer_name = f"{base_name} - {s_name}" if multi else base_name
                    polys = [
                        vor.polygons_yx[int(ci)]
                        for ci in layer_cells
                        if vor.polygons_yx[int(ci)] is not None
                        and len(vor.polygons_yx[int(ci)]) >= 3
                    ]
                    if polys:
                        lyr = viewer.add_shapes(
                            polys,
                            shape_type="polygon",
                            face_color=hex_colors_to_rgba([hex_c] * len(polys), alpha=0.68),
                            edge_color="#1F232B",
                            edge_width=0.6,
                            opacity=0.80,
                            name=layer_name,
                            scale=(canvas_ctx.scale_val, canvas_ctx.scale_val),
                            translate=trans,
                        )
                        register_spatial_overlay_layer(
                            self.ctx,
                            lyr,
                            sample_name=s_name if has_slices else None,
                            tab_key="interactions",
                            base_name=base_name,
                            legend_color=hex_c,
                            layer_type="shapes",
                            extra_metadata={
                                "shell_layer": k,
                                "anchor_type": anchor_type,
                                "geometry": GEOMETRY_VORONOI,
                            },
                        )
                        rendered_sample = True

            if (
                not rendered_sample
                and allow_centroid
                and viewer is not None
                and hasattr(viewer, "add_points")
            ):
                for k in range(0, max_layers + 1):
                    layer_cells = s_idx[shell_res.cell_layer[s_idx] == k]
                    if layer_cells.size == 0:
                        continue
                    hex_c, base_name = SHELL_LAYER_SPECS[k]
                    layer_name = f"{base_name} - {s_name}" if multi else base_name
                    pts_yx = coords_yx[layer_cells]
                    finite = np.isfinite(pts_yx).all(axis=1)
                    pts_yx = pts_yx[finite]
                    if len(pts_yx) > 0:
                        lyr = viewer.add_points(
                            pts_yx,
                            face_color=hex_c,
                            size=8.5 if k == 0 else 6.5,
                            opacity=0.92,
                            name=layer_name,
                            scale=(canvas_ctx.scale_val, canvas_ctx.scale_val),
                            translate=trans,
                        )
                        register_spatial_overlay_layer(
                            self.ctx,
                            lyr,
                            sample_name=s_name if has_slices else None,
                            tab_key="interactions",
                            base_name=base_name,
                            legend_color=hex_c,
                            layer_type="points",
                            extra_metadata={
                                "shell_layer": k,
                                "anchor_type": anchor_type,
                                "geometry": GEOMETRY_CENTROID,
                            },
                        )

            hop_chunks: List[np.ndarray] = []
            hop_colors: List[str] = []
            for k in range(1, max_layers + 1):
                u_arr, v_arr = shell_res.hop_edges_by_layer.get(
                    k, (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64))
                )
                if u_arr.size == 0:
                    continue
                valid = (
                    np.isfinite(coords_yx[u_arr]).all(axis=1)
                    & np.isfinite(coords_yx[v_arr]).all(axis=1)
                )
                u_arr = u_arr[valid]
                v_arr = v_arr[valid]
                if u_arr.size == 0:
                    continue
                segs_k = np.empty((u_arr.size, 2, 2), dtype=np.float64)
                segs_k[:, 0, :] = coords_yx[u_arr]
                segs_k[:, 1, :] = coords_yx[v_arr]
                hop_chunks.append(segs_k)
                hop_colors.extend([SHELL_LAYER_SPECS[k][0]] * len(segs_k))

            if hop_chunks:
                sample_hops = np.vstack(hop_chunks)
                all_hop_segs.append(sample_hops)
                if viewer is not None and hasattr(viewer, "add_shapes"):
                    hop_name = f"Layer Hop Links - {s_name}" if multi else "Layer Hop Links"
                    lyr = viewer.add_shapes(
                        sample_hops,
                        shape_type="line",
                        edge_color=hop_colors,
                        edge_width=1.4,
                        opacity=0.82,
                        name=hop_name,
                        scale=(canvas_ctx.scale_val, canvas_ctx.scale_val),
                        translate=trans,
                    )
                    register_spatial_overlay_layer(
                        self.ctx,
                        lyr,
                        sample_name=s_name if has_slices else None,
                        tab_key="interactions",
                        base_name="Layer Hop Links",
                        legend_color="#FFB300",
                        layer_type="shapes",
                        extra_metadata={"anchor_type": anchor_type, "max_layers": max_layers},
                    )

        if not all_hop_segs:
            return np.empty((0, 2, 2), dtype=np.float64)
        return np.vstack(all_hop_segs)

    def _render_nnd_overlay(
        self,
        viewer: Any,
        canvas_ctx: Any,
    ) -> Tuple[Optional[NearestNeighborDistanceResult], int]:
        """Compute and render per-cell nearest-neighbor distances (Source -> Target)."""
        src_type = self.combo_source_type.currentText().strip()
        tgt_type = self.combo_target_type.currentText().strip()
        if not src_type or not tgt_type or self.df is None or self.df.empty:
            return None, 0
        if self.celltype_col not in self.df.columns:
            return None, 0

        work_df, s_col = self._filter_df_to_active_canvas(
            self.df, canvas_ctx, sample_col=self._effective_sample_col(self.df)
        )
        if work_df.empty:
            self.last_nnd_result = None
            return None, 0

        has_slices = bool(s_col and s_col in work_df.columns)
        nnd_res = compute_nearest_neighbor_distances(
            work_df,
            cell_type_col=self.celltype_col,
            sample_col=s_col if has_slices else None,
            source_type=src_type,
            target_type=tgt_type,
            scale_factor=float(canvas_ctx.scale_val),
            calibrated=bool(canvas_ctx.calibrated),
        )
        self.last_nnd_result = nnd_res

        dists_all = pd.to_numeric(nnd_res.cell_distances, errors="coerce").to_numpy(dtype=np.float64)
        finite_global = dists_all[np.isfinite(dists_all)]
        if finite_global.size == 0 or viewer is None:
            return nnd_res, 0

        vmin = float(np.min(finite_global))
        vmax = float(np.max(finite_global))
        if not np.isfinite(vmax) or vmax <= vmin + 1e-12:
            vmax = vmin + 1.0

        raw_geom = (
            self.combo_nnd_geometry.currentText()
            if hasattr(self, "combo_nnd_geometry")
            else "Auto"
        )
        geom = normalize_render_geometry(
            raw_geom,
            ctx=self.ctx,
            df=work_df,
            scoped_samples=self._scoped_samples,
        )

        sample_slices: Dict[str, np.ndarray] = {}
        if has_slices and s_col is not None:
            s_vals = work_df[s_col].where(work_df[s_col].notna(), "Sample").astype(str).to_numpy()
            seen_samples: set[str] = set()
            for sv in s_vals:
                if sv not in seen_samples:
                    seen_samples.add(sv)
                    sample_slices[sv] = np.flatnonzero(s_vals == sv)
            target_samples = self._matching_canvas_samples(
                list(sample_slices.keys()), canvas_ctx
            )
            if not target_samples:
                return nnd_res, 0
        else:
            if len(canvas_ctx.active_samples) > 1:
                return nnd_res, 0
            fallback_name = canvas_ctx.active_samples[0] if canvas_ctx.active_samples else "Sample"
            sample_slices[fallback_name] = np.arange(len(work_df), dtype=np.int64)
            target_samples = [fallback_name]

        multi = len(target_samples) > 1
        display_unit = "\u00b5m" if canvas_ctx.calibrated else "px"
        base_name = f"NND: {src_type} -> {tgt_type}"
        colorbar_lbl = f"NN Distance ({src_type} -> {tgt_type}) [{display_unit}]"

        vor = None
        if geom == GEOMETRY_VORONOI:
            radius_px = self._get_voronoi_radius_px()
            vor_radius_arg = (
                radius_px * float(canvas_ctx.scale_val) if canvas_ctx.calibrated else radius_px
            )
            vor = compute_clipped_voronoi_cells(
                work_df,
                sample_col=s_col if has_slices else COL_SAMPLE,
                x_col=COL_X,
                y_col=COL_Y,
                pixel_size_um=float(canvas_ctx.scale_val),
                calibrated=bool(canvas_ctx.calibrated),
                max_cell_radius_um=vor_radius_arg,
                clip_polygons_yx_by_sample=canvas_ctx.clip_polygons_yx_by_sample or None,
                image_shapes_by_sample=canvas_ctx.image_shapes_by_sample or None,
                exclusion_polygons_yx_by_sample=canvas_ctx.exclusion_polygons_yx_by_sample or None,
            )

        def _ensure_voronoi() -> Any:
            nonlocal vor
            if vor is None:
                radius_px = self._get_voronoi_radius_px()
                vor_radius_arg = (
                    radius_px * float(canvas_ctx.scale_val) if canvas_ctx.calibrated else radius_px
                )
                vor = compute_clipped_voronoi_cells(
                    work_df,
                    sample_col=s_col if has_slices else COL_SAMPLE,
                    x_col=COL_X,
                    y_col=COL_Y,
                    pixel_size_um=float(canvas_ctx.scale_val),
                    calibrated=bool(canvas_ctx.calibrated),
                    max_cell_radius_um=vor_radius_arg,
                    clip_polygons_yx_by_sample=canvas_ctx.clip_polygons_yx_by_sample or None,
                    image_shapes_by_sample=canvas_ctx.image_shapes_by_sample or None,
                    exclusion_polygons_yx_by_sample=canvas_ctx.exclusion_polygons_yx_by_sample or None,
                )
            return vor

        rendered = 0
        for s_name in target_samples:
            idx_arr = sample_slices.get(s_name, np.empty(0, dtype=np.int64))
            if idx_arr.size == 0:
                continue
            sub_df = work_df.iloc[idx_arr]
            sub_vals = dists_all[idx_arr]
            if not np.any(np.isfinite(sub_vals)):
                continue

            reg_sample = (
                s_name
                if (has_slices or len(canvas_ctx.active_samples) == 1)
                else None
            )
            trans = canvas_ctx.translation_for(reg_sample or s_name)
            layer_name = f"{base_name} - {s_name}" if multi else base_name
            sample_rendered = False

            def _make_meta(
                used_geom: str,
                scalar_vals: Optional[Sequence[float]] = None,
            ) -> Dict[str, Any]:
                meta_d: Dict[str, Any] = {
                    "metric": "nearest_neighbor_distance",
                    "source_type": src_type,
                    "target_type": tgt_type,
                    "unit_label": display_unit,
                    "calibrated": bool(canvas_ctx.calibrated),
                    "scale_factor": float(canvas_ctx.scale_val),
                    "vmin": float(vmin),
                    "vmax": float(vmax),
                    "cmap": "viridis",
                    "cmap_name": "viridis",
                    "colorbar_label": colorbar_lbl,
                    "geometry": used_geom,
                    "_iris_overlay": True,
                    "_iris_colorbar_spec": {
                        "title": colorbar_lbl,
                        "vmin": float(vmin),
                        "vmax": float(vmax),
                        "cmap": "viridis",
                    },
                }
                if scalar_vals is not None:
                    meta_d["scalar_values"] = [float(v) for v in scalar_vals]
                return meta_d

            if geom == GEOMETRY_MASK and hasattr(viewer, "add_image"):
                mask_2d = resolve_sample_nuclear_mask(
                    self.ctx,
                    reg_sample,
                    total_candidates=max(1, len(target_samples)),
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
                            opacity=0.82,
                            scale=(canvas_ctx.scale_val, canvas_ctx.scale_val),
                            translate=trans,
                        )
                        if lyr is not None:
                            register_spatial_overlay_layer(
                                self.ctx,
                                lyr,
                                sample_name=reg_sample,
                                tab_key="interactions",
                                base_name=base_name,
                                legend_color="#35B779",
                                layer_type="image",
                                extra_metadata=_make_meta(GEOMETRY_MASK),
                            )
                            rendered += 1
                            sample_rendered = True

            if (
                not sample_rendered
                and geom in (GEOMETRY_VORONOI, GEOMETRY_MASK)
                and hasattr(viewer, "add_shapes")
            ):
                vor_obj = _ensure_voronoi()
                vor_idx = vor_obj.sample_slices.get(s_name, idx_arr)
                polys: List[np.ndarray] = []
                poly_vals: List[float] = []
                for idx in vor_idx:
                    poly = vor_obj.polygons_yx[int(idx)]
                    val = float(dists_all[int(idx)])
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
                        alpha=0.72,
                    )
                    lyr = viewer.add_shapes(
                        polys,
                        shape_type="polygon",
                        face_color=rgba,
                        edge_color="#1F232B",
                        edge_width=0.5,
                        opacity=0.85,
                        name=layer_name,
                        scale=(canvas_ctx.scale_val, canvas_ctx.scale_val),
                        translate=trans,
                    )
                    register_spatial_overlay_layer(
                        self.ctx,
                        lyr,
                        sample_name=reg_sample,
                        tab_key="interactions",
                        base_name=base_name,
                        legend_color="#35B779",
                        layer_type="shapes",
                        extra_metadata=_make_meta(GEOMETRY_VORONOI, poly_vals),
                    )
                    rendered += 1
                    sample_rendered = True

            if (
                not sample_rendered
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
                        alpha=0.90,
                    )
                    lyr = viewer.add_points(
                        pts_yx,
                        face_color=rgba,
                        size=8.0,
                        opacity=0.92,
                        name=layer_name,
                        scale=(canvas_ctx.scale_val, canvas_ctx.scale_val),
                        translate=trans,
                    )
                    register_spatial_overlay_layer(
                        self.ctx,
                        lyr,
                        sample_name=reg_sample,
                        tab_key="interactions",
                        base_name=base_name,
                        legend_color="#35B779",
                        layer_type="points",
                        extra_metadata=_make_meta(GEOMETRY_CENTROID, pt_vals),
                    )
                    rendered += 1

        return nnd_res, rendered

    def highlight_edges_on_canvas(self) -> np.ndarray:
        """Render the selected spatial interaction overlay onto the Napari viewer."""
        if self.df is None or self.df.empty:
            return np.empty((0, 2, 2), dtype=np.float64)

        self.clear_canvas_overlays()
        viewer = getattr(self.ctx, "viewer", None) if self.ctx is not None else None
        canvas_ctx = resolve_spatial_canvas_context(
            self.ctx,
            "interactions",
            df=self.df,
            scoped_samples=self._scoped_samples,
            default_scale=self.scale_factor,
            default_calibrated=self.scale_calibrated,
        )
        kind = (
            self.combo_overlay_kind.currentText()
            if hasattr(self, "combo_overlay_kind")
            else "Pairwise Interacting Edges (Source <-> Target)"
        )

        if kind == "Delaunay Triangulation (Lines)":
            segs = self._render_delaunay_mesh_overlay(viewer, canvas_ctx)
            self.last_highlighted_edges = segs
            self.edgesHighlighted.emit(segs)
            self.lbl_status.setText(f"Rendered {len(segs)} Delaunay triangulation edges.")
            iris_log(
                "IRIS-Analyzer",
                "Interactions",
                f"Rendered {len(segs)} Delaunay triangulation edges on canvas.",
                flush=True,
            )
            _refresh_outer_contours_if_present(self.ctx)
            return segs

        if kind == "Voronoi Diagram (Cells)":
            layers = self._render_voronoi_cells_overlay(viewer, canvas_ctx)
            empty = np.empty((0, 2, 2), dtype=np.float64)
            self.last_highlighted_edges = empty
            self.lbl_status.setText(f"Rendered Voronoi cell diagram across {len(layers)} sample(s).")
            iris_log(
                "IRIS-Analyzer",
                "Interactions",
                f"Rendered Voronoi cell diagram across {len(layers)} sample(s).",
                flush=True,
            )
            _refresh_outer_contours_if_present(self.ctx)
            return empty

        if kind == "Voronoi + Delaunay Dual Overlay":
            self._render_voronoi_cells_overlay(viewer, canvas_ctx, opacity=1.0)
            segs = self._render_delaunay_mesh_overlay(
                viewer, canvas_ctx, edge_color="#E8EDF5", edge_width=0.9, opacity=0.80
            )
            self.last_highlighted_edges = segs
            self.edgesHighlighted.emit(segs)
            self.lbl_status.setText(f"Rendered Voronoi + Delaunay dual overlay ({len(segs)} edges).")
            iris_log(
                "IRIS-Analyzer",
                "Interactions",
                f"Rendered Voronoi + Delaunay dual overlay ({len(segs)} edges).",
                flush=True,
            )
            _refresh_outer_contours_if_present(self.ctx)
            return segs

        if kind == OVERLAY_NND:
            nnd_res, n_layers = self._render_nnd_overlay(viewer, canvas_ctx)
            empty = np.empty((0, 2, 2), dtype=np.float64)
            self.last_highlighted_edges = empty
            src_type = self.combo_source_type.currentText().strip()
            tgt_type = self.combo_target_type.currentText().strip()
            unit_lbl = "\u00b5m" if canvas_ctx.calibrated else "px"
            mean_d = np.nan
            if nnd_res is not None and not nnd_res.summary_df.empty:
                mean_d = float(nnd_res.summary_df["mean_distance"].iloc[0])
            msg = (
                f"Rendered Nearest-Neighbor Distance ({src_type} -> {tgt_type}): "
                f"mean {mean_d:.2f} {unit_lbl} across {n_layers} sample(s)."
                if np.isfinite(mean_d)
                else f"No measured Nearest-Neighbor Distances for {src_type} -> {tgt_type}."
            )
            self.lbl_status.setText(msg)
            iris_log("IRIS-Analyzer", "Interactions", msg, flush=True)
            _refresh_outer_contours_if_present(self.ctx)
            return empty

        if kind == "1-, 2-, and 3-Layer Neighbor Shells":
            if not self._user_selected_geometry:
                self._auto_select_shell_geometry()
            segs = self._render_concentric_shells_overlay(viewer, canvas_ctx)
            anchor = self.combo_source_type.currentText().strip()
            self.last_highlighted_edges = segs
            self.edgesHighlighted.emit(segs)
            self.lbl_status.setText(
                f"Rendered concentric neighbor shells for '{anchor}' ({len(segs)} hop links)."
            )
            iris_log(
                "IRIS-Analyzer",
                "Interactions",
                f"Rendered concentric neighbor shells for '{anchor}' ({len(segs)} hop links).",
                flush=True,
            )
            _refresh_outer_contours_if_present(self.ctx)
            return segs

        src_type = self.combo_source_type.currentText().strip()
        tgt_type = self.combo_target_type.currentText().strip()
        if not src_type or not tgt_type or self.celltype_col not in self.df.columns:
            return np.empty((0, 2, 2), dtype=np.float64)

        graph_res = self._get_or_build_graph(force_1hop_delaunay=False)

        ct_series = self.df[self.celltype_col].astype(str).str.strip()
        src_mask = (ct_series == src_type).to_numpy()
        tgt_mask = (ct_series == tgt_type).to_numpy()

        matched_samples = (
            self._matching_canvas_samples(list(graph_res.sample_slices.keys()), canvas_ctx)
            if graph_res.sample_slices
            else list(canvas_ctx.active_samples)
        )
        n_samples = max(
            1,
            len(matched_samples) if matched_samples else (len(graph_res.sample_slices) or 1),
        )
        max_per_sample = max(25, 5000 // n_samples)

        per_sample_segs = self._extract_capped_segments_by_sample(
            graph_res,
            src_mask,
            tgt_mask,
            max_per_sample=max_per_sample,
            canvas_ctx=canvas_ctx,
        )
        segments = (
            np.vstack(list(per_sample_segs.values()))
            if per_sample_segs
            else np.empty((0, 2, 2), dtype=np.float64)
        )
        self.last_highlighted_edges = segments
        self.edgesHighlighted.emit(segments)

        edge_color, cls_name = self._resolve_pair_edge_style(src_type, tgt_type)
        if viewer is not None and hasattr(viewer, "layers") and hasattr(viewer, "add_shapes"):
            base_name = f"Interaction Edges: {src_type} <-> {tgt_type}"
            eff_scale = float(canvas_ctx.scale_val)
            multi = len(per_sample_segs) > 1
            for s_name, sub_segs in per_sample_segs.items():
                if len(sub_segs) == 0:
                    continue
                layer_name = f"{base_name} - {s_name}" if (multi and s_name) else base_name
                tr = canvas_ctx.translation_for(s_name) if s_name else (0.0, 0.0)
                lyr = viewer.add_shapes(
                    sub_segs,
                    shape_type="line",
                    edge_color=edge_color,
                    edge_width=1.5,
                    name=layer_name,
                    scale=(eff_scale, eff_scale),
                    translate=tr,
                )
                register_spatial_overlay_layer(
                    self.ctx,
                    lyr,
                    sample_name=s_name,
                    tab_key="interactions",
                    base_name=base_name,
                    legend_color=edge_color,
                    layer_type="shapes",
                    extra_metadata={
                        "source_type": src_type,
                        "target_type": tgt_type,
                        "interaction_class": cls_name,
                    },
                )

        n_rendered_samples = max(1, len(per_sample_segs)) if per_sample_segs else n_samples
        self.lbl_status.setText(
            f"Highlighted {len(segments)} edges ({src_type} <-> {tgt_type}, {cls_name})."
        )
        iris_log(
            "IRIS-Analyzer",
            "Interactions",
            f"Highlighted {len(segments)} canvas edge(s) for {src_type} <-> {tgt_type} "
            f"({cls_name}) across {n_rendered_samples} sample(s).",
            flush=True,
        )
        _refresh_outer_contours_if_present(self.ctx)
        return segments

    def _extract_capped_segments_by_sample(
        self,
        graph_res: SpatialGraphResult,
        src_mask: np.ndarray,
        tgt_mask: np.ndarray,
        *,
        max_per_sample: int,
        canvas_ctx: Optional[Any] = None,
    ) -> Dict[Optional[str], np.ndarray]:
        """Extract capped per-sample local pixel-space edge segments filtered to canvas."""
        active = list(getattr(canvas_ctx, "active_samples", []) or []) if canvas_ctx is not None else []
        if not graph_res.sample_slices:
            if canvas_ctx is not None and len(active) > 1:
                return {}
            segs = extract_pair_edges_yx(
                self.df,
                graph_res.adjacency,
                src_mask,
                tgt_mask,
                max_edges=min(int(max_per_sample), 5000),
            )
            if len(segs) == 0:
                return {}
            single_s: Optional[str] = active[0] if len(active) == 1 else None
            return {single_s: segs}

        target_samples = (
            self._matching_canvas_samples(list(graph_res.sample_slices.keys()), canvas_ctx)
            if canvas_ctx is not None
            else list(graph_res.sample_slices.keys())
        )
        if not target_samples:
            return {}

        adj = graph_res.adjacency
        per_sample: Dict[Optional[str], np.ndarray] = {}
        for s_name in target_samples:
            s_idx = graph_res.sample_slices.get(s_name)
            if s_idx is None or len(s_idx) == 0:
                continue
            sub_df = self.df.iloc[s_idx]
            sub_adj = adj[s_idx][:, s_idx]
            sub_segs = extract_pair_edges_yx(
                sub_df,
                sub_adj,
                src_mask[s_idx],
                tgt_mask[s_idx],
                max_edges=max_per_sample,
            )
            if len(sub_segs) > 0:
                per_sample[s_name] = sub_segs

        total = sum(len(arr) for arr in per_sample.values())
        if total > 5000:
            ratio = 5000.0 / float(total)
            remaining_budget = 5000
            keys = list(per_sample.keys())
            for i_k, k in enumerate(keys):
                arr = per_sample[k]
                if i_k == len(keys) - 1:
                    cap = min(len(arr), remaining_budget)
                else:
                    cap = max(1, min(len(arr), int(np.floor(len(arr) * ratio))))
                if len(arr) > cap > 0:
                    keep = np.linspace(0, len(arr) - 1, cap, dtype=int)
                    per_sample[k] = arr[keep]
                remaining_budget = max(0, remaining_budget - len(per_sample[k]))
        return {k: v for k, v in per_sample.items() if len(v) > 0}

    def _extract_capped_segments(
        self,
        graph_res: SpatialGraphResult,
        src_mask: np.ndarray,
        tgt_mask: np.ndarray,
        *,
        max_per_sample: int,
        canvas_ctx: Optional[Any] = None,
    ) -> Tuple[np.ndarray, np.ndarray, bool]:
        """Extract globally capped per-sample local and translated world edge segments."""
        per_sample = self._extract_capped_segments_by_sample(
            graph_res,
            src_mask,
            tgt_mask,
            max_per_sample=max_per_sample,
            canvas_ctx=canvas_ctx,
        )
        if not per_sample:
            empty = np.empty((0, 2, 2), dtype=np.float64)
            return empty, empty, False

        if canvas_ctx is not None:
            eff_scale = float(canvas_ctx.scale_val)
        else:
            eff_scale = float(self.scale_factor) if self.scale_calibrated else 1.0
        translations: Dict[str, Tuple[float, float]] = {}
        if canvas_ctx is not None and getattr(canvas_ctx, "translations", None):
            for s_key, (ty, tx) in canvas_ctx.translations.items():
                if abs(ty) > 1e-9 or abs(tx) > 1e-9:
                    translations[s_key] = (float(ty), float(tx))
        else:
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

        has_translation = bool(translations)
        local_chunks: List[np.ndarray] = []
        world_chunks: List[np.ndarray] = []
        for s_name, sub_segs in per_sample.items():
            local_chunks.append(sub_segs)
            if has_translation:
                s_key = str(s_name or "")
                ty, tx = translations.get(
                    s_key,
                    translations.get(normalize_sample_key(s_key), (0.0, 0.0)),
                )
                scaled = sub_segs * eff_scale
                scaled[:, :, 0] += ty
                scaled[:, :, 1] += tx
                world_chunks.append(scaled)

        local_segs = np.vstack(local_chunks)
        world_segs = np.vstack(world_chunks) if has_translation else local_segs
        return local_segs, world_segs, has_translation

    def _on_canvas_double_click(self, _event: Any) -> None:
        """Open Figure Studio on canvas double-click without returning a Qt value."""
        self.open_popup_window()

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
                df=self.df,
                celltype_col=self.celltype_col,
                sample_col=self._effective_sample_col(self.df),
                parent=self.window(),
            )
        else:
            self.popup_dialog.update_result(
                self.last_result,
                ctx=self.ctx,
                df=self.df,
                celltype_col=self.celltype_col,
                sample_col=self._effective_sample_col(self.df),
            )

        configure_dark_comboboxes(self.popup_dialog)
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

    def export_ui_state(self) -> Dict[str, Any]:
        """Export Pairwise Interactions graph parameters, permutation settings, and overlay controls."""
        return {
            "interaction_method": self.combo_interaction_method.currentText(),
            "graph_mode_key": str(self.combo_graph_mode.currentData() or ""),
            "graph_mode_text": self.combo_graph_mode.currentText(),
            "exact_ring": bool(self.chk_exact_ring.isChecked()),
            "max_edge": float(self.spin_max_edge.value()),
            "k": int(self.spin_k.value()),
            "radius": float(self.spin_radius.value()),
            "permutations": int(self.spin_permutations.value()),
            "fdr": float(self.spin_fdr.value()),
            "overlay_kind": self.combo_overlay_kind.currentText(),
            "shell_layers": self.combo_shell_layers.currentText(),
            "shell_geometry": self.combo_shell_geometry.currentText(),
            "nnd_geometry": self.combo_nnd_geometry.currentText(),
            "user_selected_geometry": bool(self._user_selected_geometry),
            "voronoi_radius": float(self.spin_voronoi_radius.value()),
            "source_type": self.combo_source_type.currentText(),
            "target_type": self.combo_target_type.currentText(),
        }

    def apply_ui_state(self, cfg: Dict[str, Any]) -> None:
        """Restore Pairwise Interactions graph parameters, permutation settings, and overlay controls."""
        if not isinstance(cfg, dict):
            return
        if (
            "interaction_method" in cfg
            and self.combo_interaction_method.findText(str(cfg["interaction_method"])) >= 0
        ):
            self.combo_interaction_method.setCurrentText(str(cfg["interaction_method"]))

        g_key = str(cfg.get("graph_mode_key") or "")
        g_idx = self.combo_graph_mode.findData(g_key) if g_key else -1
        if g_idx >= 0:
            self.combo_graph_mode.setCurrentIndex(g_idx)
        elif cfg.get("graph_mode_text"):
            self.combo_graph_mode.setCurrentText(str(cfg["graph_mode_text"]))

        if "exact_ring" in cfg:
            self.chk_exact_ring.setChecked(bool(cfg["exact_ring"]))
        for key, spin, cast_fn in (
            ("max_edge", self.spin_max_edge, float),
            ("k", self.spin_k, int),
            ("radius", self.spin_radius, float),
            ("permutations", self.spin_permutations, int),
            ("fdr", self.spin_fdr, float),
            ("voronoi_radius", self.spin_voronoi_radius, float),
        ):
            if key in cfg and cfg[key] is not None:
                spin.blockSignals(True)
                spin.setValue(cast_fn(cfg[key]))
                spin.blockSignals(False)

        if "overlay_kind" in cfg and self.combo_overlay_kind.findText(str(cfg["overlay_kind"])) >= 0:
            self.combo_overlay_kind.setCurrentText(str(cfg["overlay_kind"]))
        if "shell_layers" in cfg and self.combo_shell_layers.findText(str(cfg["shell_layers"])) >= 0:
            self.combo_shell_layers.setCurrentText(str(cfg["shell_layers"]))

        if "user_selected_geometry" in cfg:
            self._user_selected_geometry = bool(cfg["user_selected_geometry"])
        if self._user_selected_geometry:
            if "shell_geometry" in cfg and cfg["shell_geometry"]:
                self.combo_shell_geometry.blockSignals(True)
                self.combo_shell_geometry.setCurrentText(str(cfg["shell_geometry"]))
                self.combo_shell_geometry.blockSignals(False)
            if "nnd_geometry" in cfg and cfg["nnd_geometry"]:
                self.combo_nnd_geometry.blockSignals(True)
                self.combo_nnd_geometry.setCurrentText(str(cfg["nnd_geometry"]))
                self.combo_nnd_geometry.blockSignals(False)
        else:
            self._auto_select_shell_geometry()

        for key, combo in (
            ("source_type", self.combo_source_type),
            ("target_type", self.combo_target_type),
        ):
            val = str(cfg.get(key) or "")
            if val and combo.findText(val) >= 0:
                combo.blockSignals(True)
                combo.setCurrentText(val)
                combo.blockSignals(False)

        self._sync_parameter_visibility()
        self._sync_overlay_controls()


__all__ = [
    "ATTRACTION_EDGE_COLOR",
    "AVOIDANCE_EDGE_COLOR",
    "GRAPH_MODE_SPECS",
    "INTERACTION_METHOD_CHOICES",
    "INTERACTION_METHOD_CLASSICAL",
    "INTERACTION_METHOD_COZI",
    "OVERLAY_KIND_CHOICES",
    "OVERLAY_NND",
    "SHELL_GEOMETRY_CHOICES",
    "SHELL_LAYER_DEPTH_CHOICES",
    "SHELL_LAYER_SPECS",
    "PairwiseInteractionStudioDialog",
    "PairwiseInteractionsWidget",
]
