"""IRIS Analyzer Cellular Neighborhoods and Spatial-LDA Dock Widget and Figure Studio Dialog.

- Moving Window Cellular Neighborhoods (K-Means / Leiden) and Spatial-LDA topic modeling
- Single-layer per-sample Napari Labels overlays (CN Labels - sample) with DirectLabelColormap
- IrisPhenotypeMapper centroid-verified mask ID resolution and Legend/sample_layers_map sync
- Multi-tab Figure Studio on TabbedPublicationStudioDialog with per-tab header controls
"""
from __future__ import annotations

import inspect
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from qtpy.QtCore import Qt, Signal
from qtpy.QtGui import QColor
from qtpy.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

import iris_analyzer.graph as _graph_mod
from iris_analyzer.graph import compute_clipped_voronoi_cells
from iris_analyzer.neighborhoods import (
    MovingWindowCNResult,
    SpatialLDAResult,
    compute_cn_cohort_stats,
    compute_cn_replicates_df,
    compute_inter_cn_coordination,
    rename_cellular_neighborhood_result,
    run_cozi_neighborhood_cn,
    run_moving_window_cn,
    run_spatial_lda,
)
from iris_analyzer.widgets.density_widget import (
    GEOMETRY_CENTROID,
    GEOMETRY_MASK,
    GEOMETRY_VORONOI,
    RENDER_GEOMETRY_CHOICES,
    _apply_auto_xtick_thinning,
    _coerce_df_input,
    _GeometryComboBox,
    _layer_scale_and_translate,
    _refresh_outer_contours_if_present,
    _resolve_state_active_data,
    build_styled_plot_config,
    clear_canvas_overlays,
    clear_stale_studio_dialog,
    compute_dataset_fingerprint,
    configure_dark_comboboxes,
    make_transparent_scroll_area,
    map_values_to_rgba,
    normalize_render_geometry,
    normalize_sample_key,
    register_spatial_overlay_layer,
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
    CELL_TYPE_ALIASES,
    COL_CELL_TYPE,
    COL_SAMPLE,
    COL_X,
    COL_Y,
    find_sample_column,
    merge_scoped_columns,
    resolve_data_scale_calibration,
)
from iris_common.widgets.publication_studio import (
    THEME_PRESETS,
    PlotStyleConfig,
    TabbedPublicationStudioDialog,
    draw_significance_brackets,
    resolve_category_colors,
)
from iris_common.widgets.sample_scope import SCOPE_ALL
from iris_common.widgets.theme import (
    BUTTON_CTA,
    COLOR_MUTED,
    COLOR_WELL_BG,
    DEFAULT_CELLTYPE_PALETTE,
    POPOUT_BUTTON_STYLE,
    SECTION_SUBTITLE_STYLE,
    SHARED_DARK_THEME,
    apply_dark_tooltip_theme,
    configure_independent_window,
    create_section_card,
    style_section_header,
)

try:
    from napari.utils.colormaps import Colormap as _NapariColormap
    from napari.utils.colormaps import DirectLabelColormap
except ImportError:
    DirectLabelColormap = None
    _NapariColormap = None

NeighborhoodResult = Union[MovingWindowCNResult, SpatialLDAResult]

METHOD_MOVING_WINDOW = "Moving Window"
METHOD_SPATIAL_LDA = "Spatial-LDA"
METHOD_COZI_NEP = "COZI Neighbor Preference"

COORD_METHOD_COZI = "COZI Conditional Z-Score (Bi-Directional)"
COORD_METHOD_CLASSICAL = "Classical Contact Z-Score"
COORD_METHOD_CHOICES: Tuple[str, ...] = (
    COORD_METHOD_COZI,
    COORD_METHOD_CLASSICAL,
)

_METHOD_ALIASES: Dict[str, str] = {
    METHOD_MOVING_WINDOW: METHOD_MOVING_WINDOW,
    "Moving Window (Nolan Lab)": METHOD_MOVING_WINDOW,
    "moving window": METHOD_MOVING_WINDOW,
    "moving window (nolan lab)": METHOD_MOVING_WINDOW,
    "moving_window": METHOD_MOVING_WINDOW,
    METHOD_SPATIAL_LDA: METHOD_SPATIAL_LDA,
    "Spatial-LDA (Calico)": METHOD_SPATIAL_LDA,
    "spatial-lda": METHOD_SPATIAL_LDA,
    "spatial-lda (calico)": METHOD_SPATIAL_LDA,
    "spatial_lda": METHOD_SPATIAL_LDA,
    METHOD_COZI_NEP: METHOD_COZI_NEP,
    "cozi": METHOD_COZI_NEP,
    "cozi neighbor preference": METHOD_COZI_NEP,
    "cozi_neighbor_preference": METHOD_COZI_NEP,
    "cozi neighborhood": METHOD_COZI_NEP,
    "cozi_neighborhood": METHOD_COZI_NEP,
    "cozi_nep": METHOD_COZI_NEP,
}

_CLUSTER_ALIASES: Dict[str, str] = {
    "k-means": "K-Means",
    "kmeans": "K-Means",
    "k_means": "K-Means",
    "minibatchkmeans": "K-Means",
    "minibatch_kmeans": "K-Means",
    "minibatch-kmeans": "K-Means",
    "leiden": "Leiden",
}

OVERLAY_DISCRETE = "Discrete CN / Dominant Topic"
OVERLAY_TOPIC_PROB = "Topic k Continuous Probability [0-1]"
OVERLAY_ENTROPY = "Transition Zone Entropy [0-1]"

CN_PALETTE: List[str] = [
    "#E64B35",
    "#4DBBD5",
    "#00A087",
    "#3C5488",
    "#F39B7F",
    "#8491B4",
    "#91D1C2",
    "#E69F00",
    "#CC79A7",
    "#0072B2",
    "#D55E00",
    "#56B4E9",
    "#009E73",
    "#F0E442",
    "#7E6148",
]


def _normalize_method_name(method: Optional[str]) -> str:
    """Resolve canonical neighborhood algorithm name from current or legacy labels."""
    if not method:
        return METHOD_MOVING_WINDOW
    cleaned = str(method).strip()
    if cleaned in _METHOD_ALIASES:
        return _METHOD_ALIASES[cleaned]
    return _METHOD_ALIASES.get(cleaned.lower(), METHOD_MOVING_WINDOW)


def _normalize_cluster_method(cluster_method: Optional[str]) -> str:
    """Map current or legacy clustering strings to ``'K-Means'`` or ``'Leiden'``."""
    if not cluster_method:
        return "K-Means"
    key = str(cluster_method).strip().lower().replace(" ", "")
    return _CLUSTER_ALIASES.get(key, "K-Means")


class _WindowModeComboBox(QComboBox):
    """QComboBox matching ``k-NN`` / ``KNN`` and ``Radius (px)`` / ``Radius (µm)`` aliases cleanly."""

    @staticmethod
    def _canon(text: Optional[str]) -> str:
        low = (
            str(text or "")
            .strip()
            .lower()
            .replace("\u03bc", "u")
            .replace("\u00b5", "u")
            .replace("k-nn", "knn")
        )
        if "delaunay" in low:
            return "delaunay"
        if "radius" in low:
            return "radius"
        if "knn" in low:
            return "knn"
        return low

    def findText(self, text: str, *args: Any) -> int:
        idx = super().findText(text, *args)
        if idx >= 0:
            return idx
        target = self._canon(text)
        for i in range(self.count()):
            if self._canon(self.itemText(i)) == target:
                return i
        return -1

    def setCurrentText(self, text: str) -> None:
        idx = self.findText(text)
        if idx >= 0:
            self.setCurrentIndex(idx)
        else:
            super().setCurrentText(text)


def _resolve_celltype_col_safe(df: Optional[pd.DataFrame], preferred: str) -> str:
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


def _resolve_mask_object_ids(mask: np.ndarray, sub_df: pd.DataFrame) -> np.ndarray:
    """Resolve segmentation ``ObjectNumber`` per row via shared mask ID helper."""
    return resolve_cell_mask_ids(mask, sub_df)


def _contrast_text_color(value: float, cmap_obj: Any, norm: Any) -> str:
    """Choose dark or light text color from the mapped RGBA luminance of *value*."""
    r, g, b, _ = cmap_obj(norm(value))
    lum = 0.2126 * float(r) + 0.7152 * float(g) + 0.0722 * float(b)
    return "#111111" if lum > 0.55 else "#FFFFFF"


def _style_colorbar(cbar: Any, config: PlotStyleConfig, label: str = "") -> None:
    """Apply theme colors and font sizing to a Matplotlib colorbar."""
    preset = THEME_PRESETS.get(config.theme, THEME_PRESETS["IRIS Dark"])
    cbar.ax.tick_params(
        colors=preset["tick_color"],
        labelsize=float(config.tick_size),
    )
    if label:
        cbar.set_label(
            label,
            color=preset["text_color"],
            fontsize=float(config.label_size),
            fontfamily=config.font_family,
        )
    if hasattr(cbar, "outline") and cbar.outline is not None:
        cbar.outline.set_edgecolor(preset["spine_color"])
        cbar.outline.set_linewidth(max(0.5, float(config.spine_linewidth)))


def _extract_result_matrices(
    result: NeighborhoodResult,
    niche_metadata: Dict[int, Dict[str, str]],
) -> Tuple[np.ndarray, np.ndarray, List[str], List[str]]:
    """Return ``(composition_matrix, log2_enrichment, cn_names, cell_types)``."""
    if isinstance(result, SpatialLDAResult):
        comp = result.topic_word_matrix
        k_count = comp.shape[0]
        default_names = [f"Topic {i}" for i in range(k_count)]
        enrichment = result.metadata.get("log2_enrichment")
        if enrichment is None:
            baseline = result.metadata.get("baseline_proportions")
            if baseline is None or len(baseline) != comp.shape[1]:
                baseline = np.full(
                    comp.shape[1], 1.0 / max(1, comp.shape[1]), dtype=np.float64
                )
            enrichment = np.log2((comp + 1e-4) / (np.asarray(baseline)[np.newaxis, :] + 1e-4))
    else:
        comp = result.centers
        k_count = comp.shape[0]
        default_names = [f"CN {i}" for i in range(k_count)]
        enrichment = result.log2_enrichment

    meta_names = (getattr(result, "metadata", None) or {}).get("cn_names")
    if isinstance(meta_names, (list, tuple)) and len(meta_names) == k_count:
        fallback_names = [str(meta_names[i]) for i in range(k_count)]
    else:
        fallback_names = default_names

    cn_names = [
        niche_metadata.get(i, {}).get("name", fallback_names[i])
        for i in range(k_count)
    ]
    return comp, np.asarray(enrichment, dtype=np.float64), cn_names, list(result.cell_types)


def _extract_replicates_with_custom_names(
    result: NeighborhoodResult,
    niche_metadata: Dict[int, Dict[str, str]],
) -> pd.DataFrame:
    """Return per-sample CN/Topic abundance DataFrame reflecting custom CN names."""
    if isinstance(result, SpatialLDAResult):
        rep_df = result.metadata.get("replicates_df")
        if rep_df is None or rep_df.empty:
            s_col_meta = result.metadata.get("sample_col")
            rep_df = compute_cn_replicates_df(
                result.updated_df,
                sample_col=s_col_meta,
                donor_col=result.metadata.get("donor_col"),
                cn_names=result.metadata.get("cn_names"),
            )
        else:
            rep_df = rep_df.copy()
    else:
        rep_df = result.replicates_df.copy()

    meta_dict = getattr(result, "metadata", None) or {}
    if not rep_df.empty and "Group" not in rep_df.columns and COL_SAMPLE in rep_df.columns:
        gmap = meta_dict.get("group_map")
        if not isinstance(gmap, dict) or not gmap:
            upd_df = getattr(result, "updated_df", None)
            if isinstance(upd_df, pd.DataFrame) and not upd_df.empty:
                gmap = infer_sample_group_map(
                    upd_df,
                    sample_col=meta_dict.get("sample_col"),
                )
        if isinstance(gmap, dict) and gmap:
            str_gmap = {str(k): str(v) for k, v in gmap.items() if v is not None}
            mapped_grp = rep_df[COL_SAMPLE].astype(str).map(lambda s: str_gmap.get(s, ""))
            if (mapped_grp != "").any():
                rep_df["Group"] = mapped_grp

    meta_names = meta_dict.get("cn_names")

    def _fallback_name(cid: int) -> str:
        if isinstance(meta_names, (list, tuple)) and 0 <= cid < len(meta_names):
            return str(meta_names[cid])
        return f"Topic {cid}" if isinstance(result, SpatialLDAResult) else f"CN {cid}"

    if not rep_df.empty and "Cellular_Neighborhood_ID" in rep_df.columns:
        if niche_metadata:
            rep_df["Cellular_Neighborhood"] = rep_df["Cellular_Neighborhood_ID"].apply(
                lambda cid: niche_metadata.get(int(cid), {}).get(
                    "name",
                    _fallback_name(int(cid)),
                )
            )
        elif isinstance(meta_names, (list, tuple)) and meta_names:
            rep_df["Cellular_Neighborhood"] = rep_df["Cellular_Neighborhood_ID"].apply(
                lambda cid: _fallback_name(int(cid))
            )
    return rep_df


class CellularNeighborhoodStudioDialog(TabbedPublicationStudioDialog):
    """Multi-tab Figure Studio for Cellular Neighborhoods and Spatial-LDA.

    - Tab 0: Log2 Enrichment / Topic Weights Heatmap (clipped vmax<=3.5, RGBA contrast)
    - Tab 1: Stacked Cell-Type Composition (synced phenotype colors)
    - Tab 2: Spatial-LDA Probabilities & Transition Entropy
    - Tab 3: Inter-CN Coordination Matrix (RGBA contrast)
    - Tab 4: Per-Sample CN Abundance (Mean +- SEM or Per-Sample Stacked CN %)
    """

    def __init__(
        self,
        result: NeighborhoodResult,
        niche_metadata: Optional[Dict[int, Dict[str, str]]] = None,
        phenotype_colors: Optional[Dict[str, str]] = None,
        *,
        config: Optional[PlotStyleConfig] = None,
        ctx: Any = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        self._ctx: Any = ctx
        self.result: NeighborhoodResult = result
        self.niche_metadata: Dict[int, Dict[str, str]] = dict(niche_metadata or {})
        self.phenotype_colors: Dict[str, str] = dict(phenotype_colors or {})

        _, _, cn_names, cell_types = _extract_result_matrices(result, self.niche_metadata)
        styled_cfg = build_styled_plot_config(
            ctx,
            cell_types,
            config=config,
            palette_name="Vibrant",
        )
        for ct, hex_c in self.phenotype_colors.items():
            if ct in cell_types and ct not in styled_cfg.custom_colors:
                styled_cfg.custom_colors[ct] = hex_c

        super().__init__(
            "Cellular Neighborhoods \u2014 Figure Studio",
            categories=cn_names,
            config=styled_cfg,
            log_submodule="Neighborhoods",
            parent=parent,
        )
        configure_independent_window(self)

        tab0_hdr = QWidget()
        h0 = QHBoxLayout(tab0_hdr)
        h0.setContentsMargins(0, 0, 0, 0)
        h0.addWidget(QLabel("Heatmap Mode:"))
        self.combo_heatmap_mode = QComboBox()
        self.combo_heatmap_mode.addItems(["Log2 Enrichment", "Composition / Topic Weights"])
        self.combo_heatmap_mode.currentIndexChanged.connect(lambda _: self._render_tab_index(0))
        h0.addWidget(self.combo_heatmap_mode)
        self.chk_show_values = QCheckBox("Show Matrix Values")
        self.chk_show_values.setChecked(True)
        self.chk_show_values.toggled.connect(lambda _: self._render_tab_index(0))
        h0.addWidget(self.chk_show_values)
        h0.addStretch(1)
        self.add_plot_tab(
            "Log2 Enrichment / Topic Weights Heatmap",
            self._render_heatmap_tab,
            header_widget=tab0_hdr,
        )

        tab1_hdr = QWidget()
        h1 = QHBoxLayout(tab1_hdr)
        h1.setContentsMargins(0, 0, 0, 0)
        self.chk_pct_bars = QCheckBox("Stacked % (0-100)")
        self.chk_pct_bars.setChecked(True)
        self.chk_pct_bars.toggled.connect(lambda _: self._render_tab_index(1))
        h1.addWidget(self.chk_pct_bars)
        h1.addStretch(1)
        self.add_plot_tab(
            "Stacked Cell-Type Composition",
            self._render_stacked_composition_tab,
            header_widget=tab1_hdr,
        )

        self.add_plot_tab(
            "Spatial-LDA Probabilities & Transition Entropy",
            self._render_spatial_lda_tab,
        )

        tab3_hdr = QWidget()
        h3 = QHBoxLayout(tab3_hdr)
        h3.setContentsMargins(0, 0, 0, 0)
        h3.addWidget(QLabel("Matrix:"))
        self.combo_coord_view = QComboBox()
        self.combo_coord_view.addItems([
            "COZI Z-Score (with CCR)",
            "Z-Score Heatmap",
            "Conditional Cell Ratio (CCR)",
        ])
        self.combo_coord_view.currentIndexChanged.connect(lambda _: self._render_tab_index(3))
        h3.addWidget(self.combo_coord_view)
        self.chk_coord_values = QCheckBox("Show Matrix Values")
        self.chk_coord_values.setChecked(True)
        self.chk_coord_values.toggled.connect(lambda _: self._render_tab_index(3))
        h3.addWidget(self.chk_coord_values)
        h3.addStretch(1)
        self.add_plot_tab(
            "Inter-CN Coordination Matrix",
            self._render_coordination_tab,
            header_widget=tab3_hdr,
        )

        tab4_hdr = QWidget()
        h4 = QHBoxLayout(tab4_hdr)
        h4.setContentsMargins(0, 0, 0, 0)
        h4.addWidget(QLabel("View:"))
        self.combo_abundance_view = QComboBox()
        self.combo_abundance_view.addItems(
            ["Mean +- SEM across Samples", "Per-Sample Stacked CN %"]
        )
        self.combo_abundance_view.currentIndexChanged.connect(lambda _: self._render_tab_index(4))
        h4.addWidget(self.combo_abundance_view)
        h4.addStretch(1)
        self.add_plot_tab(
            "Per-Sample CN Abundance",
            self._render_abundance_tab,
            header_widget=tab4_hdr,
        )

        self.update_result(
            result,
            niche_metadata=self.niche_metadata,
            phenotype_colors=self.phenotype_colors,
            ctx=self._ctx,
        )

    @property
    def style_config(self) -> PlotStyleConfig:
        """Compatibility alias returning the active ``PlotStyleConfig``."""
        return self.config

    def current_figure(self) -> Figure:
        """Compatibility alias returning the active tab Matplotlib Figure."""
        return self.active_figure()

    def _categories_for_tab(self, tab_idx: int) -> Tuple[List[str], Dict[str, str]]:
        _, _, cn_names, cell_types = _extract_result_matrices(self.result, self.niche_metadata)
        if tab_idx == 1:
            return list(cell_types), resolve_ctx_celltype_colors(self._ctx, cell_types)
        cn_defaults: Dict[str, str] = {}
        for idx, cname in enumerate(cn_names):
            cn_defaults[cname] = self.niche_metadata.get(idx, {}).get(
                "color", CN_PALETTE[idx % len(CN_PALETTE)]
            )
        return list(cn_names), cn_defaults

    def _on_tab_changed(self, idx: int) -> None:
        cats, defaults = self._categories_for_tab(idx)
        self.sidebar.set_categories(cats, default_colors=defaults)
        super()._on_tab_changed(idx)

    def update_result(
        self,
        result: NeighborhoodResult,
        niche_metadata: Optional[Dict[int, Dict[str, str]]] = None,
        phenotype_colors: Optional[Dict[str, str]] = None,
        *,
        ctx: Any = None,
    ) -> None:
        """Update cached analysis results and refresh all Studio tabs and payload."""
        if ctx is not None:
            self._ctx = ctx
        self.result = result
        if niche_metadata is not None:
            self.niche_metadata = dict(niche_metadata)
        if phenotype_colors is not None:
            self.phenotype_colors = dict(phenotype_colors)

        comp, enrichment, cn_names, cell_types = _extract_result_matrices(
            result, self.niche_metadata
        )
        ctx_colors = resolve_ctx_celltype_colors(self._ctx, cell_types)
        for ct, hex_c in {**self.phenotype_colors, **ctx_colors}.items():
            if ct in cell_types and ct not in self.config.custom_colors:
                self.config.custom_colors[ct] = hex_c

        summary_df = pd.DataFrame(enrichment, index=cn_names, columns=cell_types)
        summary_df.index.name = "Cellular_Neighborhood"
        if comp.size > 0 and cell_types:
            for j, ct in enumerate(cell_types):
                summary_df[f"{ct}__Weight"] = comp[:, j]

        replicates_df = _extract_replicates_with_custom_names(result, self.niche_metadata)
        raw_meta = getattr(result, "metadata", None) or {}
        meta: Dict[str, Any] = {
            k: v
            for k, v in raw_meta.items()
            if not isinstance(v, (pd.DataFrame, np.ndarray))
        }
        cohort_stats = raw_meta.get("cohort_stats_df")
        if cohort_stats is None or (isinstance(cohort_stats, pd.DataFrame) and cohort_stats.empty):
            cohort_stats = raw_meta.get("stats_df")
        stats_df = (
            cohort_stats
            if isinstance(cohort_stats, pd.DataFrame) and not cohort_stats.empty
            else None
        )

        cur_tab = self.tabs.currentIndex()
        cats, defaults = self._categories_for_tab(cur_tab)
        self.set_export_payload(
            summary_df=summary_df,
            replicates_df=replicates_df,
            stats_df=stats_df,
            metadata=meta,
            categories=cats,
        )
        self.sidebar.set_categories(cats, default_colors=defaults)
        self.render_all_tabs()

    def render_all_tabs(self) -> None:
        """Render all figure tabs and update status footer."""
        super().render_all_tabs()
        self.lbl_status.setText(
            f"{self.config.width_mm:.1f} x {self.config.height_mm:.1f} mm | "
            f"{self.config.dpi} DPI | Theme: {self.config.theme} | "
            f"Method: {self.result.metadata.get('method', 'CN')}"
        )

    def _render_heatmap_tab(self, fig: Figure, cfg: PlotStyleConfig) -> List[Any]:
        ax = fig.add_subplot(111)
        comp, enrichment, cn_names, cell_types = _extract_result_matrices(
            self.result, self.niche_metadata
        )
        if comp.size == 0 or not cell_types:
            ax.text(0.5, 0.5, "No cellular neighborhood composition data.", ha="center", va="center")
            ax.set_xticks([])
            ax.set_yticks([])
            return [ax]

        use_weights = self.combo_heatmap_mode.currentIndex() == 1
        mat = comp if use_weights else enrichment
        preset = THEME_PRESETS.get(cfg.theme, THEME_PRESETS["IRIS Dark"])
        cmap_override = getattr(cfg, "cmap_name", "Auto")

        if use_weights:
            vmax = max(float(np.nanmax(mat)), 1e-6)
            cmap_name = (
                cmap_override if cmap_override not in ("", "Auto") and cmap_override in plt.colormaps()
                else "YlOrRd"
            )
            cmap_obj = plt.get_cmap(cmap_name)
            norm = mcolors.Normalize(vmin=0.0, vmax=vmax)
            im = ax.imshow(mat, cmap=cmap_obj, norm=norm, aspect="auto")
            cbar_lbl = "Mean Proportion / Topic Weight"
            default_title = (
                "Spatial-LDA Topic-Phenotype Weights"
                if isinstance(self.result, SpatialLDAResult)
                else "Cellular Neighborhood Composition Weights"
            )
        else:
            finite = mat[np.isfinite(mat)]
            max_abs = float(np.max(np.abs(finite))) if finite.size else 1.0
            vmax = max(1.0, min(max_abs, 3.5))
            cmap_name = (
                cmap_override if cmap_override not in ("", "Auto") and cmap_override in plt.colormaps()
                else "RdBu_r"
            )
            cmap_obj = plt.get_cmap(cmap_name)
            norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
            im = ax.imshow(mat, cmap=cmap_obj, norm=norm, aspect="auto")
            cbar_lbl = "Log2 Fold Enrichment"
            default_title = "Cell-Type Log2 Fold Enrichment Across Neighborhoods"

        _apply_auto_xtick_thinning(ax, cell_types, cfg, max_ticks=25, target_ticks=20)
        ax.set_yticks(np.arange(len(cn_names)))
        ax.set_yticklabels(cn_names)

        if self.chk_show_values.isChecked():
            for r_i in range(mat.shape[0]):
                for c_j in range(mat.shape[1]):
                    val = float(mat[r_i, c_j])
                    if not np.isfinite(val):
                        continue
                    txt_c = _contrast_text_color(val, cmap_obj, norm)
                    label_str = f"{val:.2f}" if use_weights else f"{val:+.2f}"
                    ax.text(
                        c_j,
                        r_i,
                        label_str,
                        ha="center",
                        va="center",
                        color=txt_c,
                        fontsize=max(6.0, float(cfg.tick_size) - 2.0),
                    )

        if not cfg.title:
            ax.set_title(default_title, color=preset["text_color"])
        if not cfg.xlabel:
            ax.set_xlabel("Cell Type", color=preset["text_color"])
        if not cfg.ylabel:
            ax.set_ylabel("Neighborhood / Topic", color=preset["text_color"])

        cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.04)
        _style_colorbar(cbar, cfg, label=cbar_lbl)
        return [ax]

    def _render_stacked_composition_tab(self, fig: Figure, cfg: PlotStyleConfig) -> List[Any]:
        ax = fig.add_subplot(111)
        comp, _, cn_names, cell_types = _extract_result_matrices(
            self.result, self.niche_metadata
        )
        if comp.size == 0 or not cell_types:
            ax.text(0.5, 0.5, "No composition data available.", ha="center", va="center")
            ax.set_xticks([])
            ax.set_yticks([])
            return [ax]

        is_pct = self.chk_pct_bars.isChecked()
        scale = 100.0 if is_pct else 1.0
        n_niches = comp.shape[0]
        bottom = np.zeros(n_niches, dtype=np.float64)
        cat_colors = resolve_category_colors(cell_types, cfg)
        preset = THEME_PRESETS.get(cfg.theme, THEME_PRESETS["IRIS Dark"])
        edge_col = "#1F232B" if preset["is_dark"] else "#FFFFFF"
        x = np.arange(n_niches)

        for idx, ct in enumerate(cell_types):
            vals = comp[:, idx] * scale
            color = (
                cfg.custom_colors.get(ct)
                or self.phenotype_colors.get(ct)
                or self.phenotype_colors.get(ct.lower())
                or cat_colors[ct]
            )
            ax.bar(
                x,
                vals,
                bottom=bottom,
                label=ct,
                color=color,
                edgecolor=edge_col,
                linewidth=0.5,
            )
            bottom += vals

        _apply_auto_xtick_thinning(ax, cn_names, cfg, max_ticks=25, target_ticks=20)
        ax.set_ylim(0.0, 100.0 if is_pct else 1.0)
        if not cfg.title:
            ax.set_title("Cellular Neighborhood Cell-Type Composition")
        if not cfg.xlabel:
            ax.set_xlabel("Cellular Neighborhood / Topic")
        if not cfg.ylabel:
            ax.set_ylabel("Cell Type Composition (%)" if is_pct else "Cell Type Proportion")
        n_col = 2 if len(cell_types) > 12 else 1
        ax.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", borderaxespad=0.0, ncol=n_col)
        return [ax]

    def _render_spatial_lda_tab(self, fig: Figure, cfg: PlotStyleConfig) -> List[Any]:
        if not isinstance(self.result, SpatialLDAResult):
            ax = fig.add_subplot(111)
            ax.text(
                0.5,
                0.5,
                "Switch algorithm to 'Spatial-LDA' and run extraction\n"
                "to inspect per-cell topic probabilities and transition zone entropy.",
                ha="center",
                va="center",
            )
            ax.set_xticks([])
            ax.set_yticks([])
            return [ax]

        probs = self.result.topic_probabilities
        entropy = self.result.topic_entropy
        if probs.size == 0:
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, "No cells available.", ha="center", va="center")
            ax.set_xticks([])
            ax.set_yticks([])
            return [ax]

        ax1 = fig.add_subplot(1, 2, 1)
        ax2 = fig.add_subplot(1, 2, 2)

        preset = THEME_PRESETS.get(cfg.theme, THEME_PRESETS["IRIS Dark"])
        edge_col = "#FFFFFF" if preset["is_dark"] else "#111111"

        k_topics = probs.shape[1]
        meta_names = (getattr(self.result, "metadata", None) or {}).get("cn_names")
        topic_names = [
            self.niche_metadata.get(i, {}).get(
                "name",
                str(meta_names[i])
                if isinstance(meta_names, (list, tuple)) and i < len(meta_names)
                else f"Topic {i}",
            )
            for i in range(k_topics)
        ]
        cn_colors = [
            cfg.custom_colors.get(
                topic_names[i],
                self.niche_metadata.get(i, {}).get("color", CN_PALETTE[i % len(CN_PALETTE)]),
            )
            for i in range(k_topics)
        ]

        bp = ax1.boxplot(
            [probs[:, k] for k in range(k_topics)],
            patch_artist=True,
            tick_labels=topic_names,
            showfliers=False,
            medianprops={"color": edge_col, "linewidth": 1.4},
            whiskerprops={"color": edge_col, "linewidth": 1.0},
            capprops={"color": edge_col, "linewidth": 1.0},
            boxprops={"linewidth": 1.0},
        )
        for patch, color in zip(bp["boxes"], cn_colors):
            patch.set_facecolor(color)
            patch.set_edgecolor(edge_col)
            patch.set_alpha(0.75)

        rot = cfg.tick_rotation if cfg.tick_rotation is not None else (25 if k_topics > 4 else 0)
        ha = "right" if rot and 0 < int(rot) < 90 else "center"
        ax1.set_xticklabels(topic_names, rotation=int(rot), ha=ha)
        ax1.set_ylim(-0.02, 1.05)
        ax1.set_title("Per-Cell Topic Probability Distribution")
        ax1.set_ylabel("Topic Posterior Probability")
        ax1.set_xlabel("Topic")

        dom_ids = np.argmax(probs, axis=1)
        max_probs = np.max(probs, axis=1)

        if len(max_probs) > 5000:
            step = max(1, len(max_probs) // 5000)
            sl = slice(None, None, step)
            mp_plot, ent_plot, dom_plot = max_probs[sl], entropy[sl], dom_ids[sl]
        else:
            mp_plot, ent_plot, dom_plot = max_probs, entropy, dom_ids

        for k in range(k_topics):
            mask = dom_plot == k
            if np.any(mask):
                ax2.scatter(
                    mp_plot[mask],
                    ent_plot[mask],
                    s=14,
                    alpha=0.65,
                    color=cn_colors[k],
                    label=topic_names[k],
                    edgecolors="none",
                )

        ax2.set_xlim(0.0, 1.02)
        ax2.set_ylim(-0.02, 1.02)
        ax2.set_title("Transition Zone Entropy vs Topic Dominance")
        ax2.set_xlabel("Max Topic Probability (Dominance)")
        ax2.set_ylabel("Normalized Shannon Entropy [0-1]")
        ax2.legend(loc="upper right", markerscale=1.3)
        return [ax1, ax2]

    def _render_coordination_tab(self, fig: Figure, cfg: PlotStyleConfig) -> List[Any]:
        ax = fig.add_subplot(111)

        meta_dict = getattr(self.result, "metadata", {}) or {}
        coord_method = str(meta_dict.get("coordination_method", "cozi")).strip().lower()
        if isinstance(self.result, SpatialLDAResult):
            coord_df = meta_dict.get("inter_cn_coordination")
            ccr_df = meta_dict.get("inter_cn_ccr")
        else:
            coord_df = self.result.inter_cn_coordination
            ccr_df = getattr(self.result, "inter_cn_ccr", None)
            if ccr_df is None or (isinstance(ccr_df, pd.DataFrame) and ccr_df.empty):
                ccr_df = meta_dict.get("inter_cn_ccr")

        if coord_df is None or coord_df.empty or ccr_df is None or ccr_df.empty:
            s_col_meta = meta_dict.get("sample_col")
            if not s_col_meta or s_col_meta not in self.result.updated_df.columns:
                s_col_meta = find_sample_column(self.result.updated_df)
            mpp_meta = float(meta_dict.get("microns_per_pixel", 1.0) or 1.0)
            max_edge_raw = meta_dict.get("max_edge_um")
            max_edge_meta = float(max_edge_raw) if max_edge_raw is not None else None
            cn_names_meta = meta_dict.get("cn_names") or (
                [
                    self.niche_metadata[k].get("name", f"CN {k}")
                    for k in sorted(self.niche_metadata.keys())
                ]
                if self.niche_metadata
                else None
            )
            donor_meta = meta_dict.get("donor_col")
            if not donor_meta or donor_meta not in self.result.updated_df.columns:
                donor_meta = None
            cal_meta = (
                bool(meta_dict["calibrated"])
                if meta_dict.get("calibrated") is not None
                else None
            )
            res_pair = compute_inter_cn_coordination(
                self.result.updated_df,
                cn_col="Cellular_Neighborhood_ID",
                sample_col=s_col_meta,
                donor_col=donor_meta,
                microns_per_pixel=mpp_meta,
                calibrated=cal_meta,
                n_permutations=100,
                cn_names=cn_names_meta,
                max_edge_um=max_edge_meta,
                method=coord_method,
                return_ccr=True,
            )
            if isinstance(res_pair, tuple):
                calc_coord, calc_ccr = res_pair
                if coord_df is None or coord_df.empty:
                    coord_df = calc_coord
                if ccr_df is None or ccr_df.empty:
                    ccr_df = calc_ccr
            elif coord_df is None or coord_df.empty:
                coord_df = res_pair

        view_mode = (
            self.combo_coord_view.currentText()
            if hasattr(self, "combo_coord_view")
            else "COZI Z-Score (with CCR)"
        )
        want_ccr_only = view_mode == "Conditional Cell Ratio (CCR)"
        active_df = ccr_df if want_ccr_only else coord_df

        if active_df is None or active_df.empty:
            ax.text(
                0.5,
                0.5,
                "Inter-CN coordination matrix not available for this dataset.",
                ha="center",
                va="center",
            )
            ax.set_xticks([])
            ax.set_yticks([])
            return [ax]

        vals = active_df.to_numpy(dtype=np.float64)
        k_count = vals.shape[0]
        names = [
            self.niche_metadata.get(i, {}).get("name", str(active_df.index[i]))
            for i in range(k_count)
        ]
        cmap_override = getattr(cfg, "cmap_name", "Auto")

        if want_ccr_only:
            finite = vals[np.isfinite(vals)]
            vmax_ccr = float(np.max(finite)) if finite.size else 1.0
            vmax_ccr = max(vmax_ccr, 1e-6)
            cmap_name = (
                cmap_override
                if cmap_override not in ("", "Auto") and cmap_override in plt.colormaps()
                else "YlOrRd"
            )
            cmap_obj = plt.get_cmap(cmap_name)
            norm = mcolors.Normalize(vmin=0.0, vmax=max(1.0, vmax_ccr))
            im = ax.imshow(vals, cmap=cmap_obj, norm=norm, aspect="equal")
            _apply_auto_xtick_thinning(ax, names, cfg, max_ticks=25, target_ticks=20)
            ax.set_yticks(np.arange(k_count))
            ax.set_yticklabels(names)
            if self.chk_coord_values.isChecked():
                for r_i in range(k_count):
                    for c_j in range(k_count):
                        cv = float(vals[r_i, c_j])
                        if not np.isfinite(cv):
                            continue
                        txt_c = _contrast_text_color(cv, cmap_obj, norm)
                        ax.text(
                            c_j,
                            r_i,
                            f"{cv:.2f}",
                            ha="center",
                            va="center",
                            color=txt_c,
                            fontsize=max(6.0, float(cfg.tick_size) - 2.0),
                        )
            if not cfg.title:
                ax.set_title("Inter-CN Conditional Cell Ratio (CCR)")
            if not cfg.xlabel:
                ax.set_xlabel("Target Neighborhood")
            if not cfg.ylabel:
                ax.set_ylabel("Reference Neighborhood")
            cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.04)
            _style_colorbar(cbar, cfg, label="Conditional Cell Ratio (CCR)")
            return [ax]

        finite = vals[np.isfinite(vals)]
        vmax = float(np.max(np.abs(finite))) if finite.size else 2.0
        vmax = max(vmax, 1.0)
        cmap_name = (
            cmap_override
            if cmap_override not in ("", "Auto") and cmap_override in plt.colormaps()
            else "RdBu_r"
        )
        cmap_obj = plt.get_cmap(cmap_name)
        norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
        im = ax.imshow(vals, cmap=cmap_obj, norm=norm, aspect="equal")

        _apply_auto_xtick_thinning(ax, names, cfg, max_ticks=25, target_ticks=20)
        ax.set_yticks(np.arange(k_count))
        ax.set_yticklabels(names)

        show_ccr_sub = (
            view_mode == "COZI Z-Score (with CCR)"
            and ccr_df is not None
            and not ccr_df.empty
            and ccr_df.shape == active_df.shape
            and k_count <= 12
        )
        ccr_vals = ccr_df.to_numpy(dtype=np.float64) if show_ccr_sub else None

        if self.chk_coord_values.isChecked():
            for r_i in range(k_count):
                for c_j in range(k_count):
                    zv = float(vals[r_i, c_j])
                    if not np.isfinite(zv):
                        continue
                    txt_c = _contrast_text_color(zv, cmap_obj, norm)
                    label_txt = f"{zv:+.1f}"
                    if ccr_vals is not None and np.isfinite(ccr_vals[r_i, c_j]):
                        label_txt = f"{zv:+.1f}\n({float(ccr_vals[r_i, c_j]):.2f})"
                    ax.text(
                        c_j,
                        r_i,
                        label_txt,
                        ha="center",
                        va="center",
                        color=txt_c,
                        fontsize=max(5.5, float(cfg.tick_size) - 2.5 if ccr_vals is not None else float(cfg.tick_size) - 2.0),
                    )

        if not cfg.title:
            ax.set_title(
                "Inter-CN COZI Coordination (Bi-Directional Z-Score)"
                if coord_method == "cozi"
                else "Inter-CN Spatial Coordination (Contact Z-Score)"
            )
        if not cfg.xlabel:
            ax.set_xlabel("Target Neighborhood" if coord_method == "cozi" else "Neighboring Neighborhood")
        if not cfg.ylabel:
            ax.set_ylabel("Reference Neighborhood")

        cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.04)
        _style_colorbar(
            cbar,
            cfg,
            label="COZI Z-Score" if coord_method == "cozi" else "Contact Z-Score",
        )
        return [ax]

    def _render_abundance_tab(self, fig: Figure, cfg: PlotStyleConfig) -> List[Any]:
        ax = fig.add_subplot(111)
        rep_df = _extract_replicates_with_custom_names(self.result, self.niche_metadata)
        if rep_df.empty:
            ax.text(0.5, 0.5, "No sample replicate data available.", ha="center", va="center")
            ax.set_xticks([])
            ax.set_yticks([])
            return [ax]

        cn_order = list(dict.fromkeys(rep_df["Cellular_Neighborhood"].astype(str).tolist()))
        n_cns = len(cn_order)
        preset = THEME_PRESETS.get(cfg.theme, THEME_PRESETS["IRIS Dark"])
        edge_col = "#FFFFFF" if preset["is_dark"] else "#111111"
        cn_colors = [
            cfg.custom_colors.get(
                cn_order[i],
                self.niche_metadata.get(i, {}).get("color", CN_PALETTE[i % len(CN_PALETTE)]),
            )
            for i in range(n_cns)
        ]

        if self.combo_abundance_view.currentIndex() == 1:
            work = rep_df.copy()
            work["percentage"] = pd.to_numeric(work["percentage"], errors="coerce")
            work = work[np.isfinite(work["percentage"].to_numpy(dtype=float))]
            ordered_samples = list(dict.fromkeys(work[COL_SAMPLE].astype(str).tolist()))
            pivot = (
                work.pivot_table(
                    index=COL_SAMPLE,
                    columns="Cellular_Neighborhood",
                    values="percentage",
                    aggfunc="mean",
                    fill_value=0.0,
                )
                .reindex(index=ordered_samples, columns=cn_order)
                .fillna(0.0)
            )
            n_samples = len(ordered_samples)
            bar_edge = "none" if n_samples > 25 else ("#1F232B" if preset["is_dark"] else "#FFFFFF")
            bar_lw = 0.0 if n_samples > 25 else 0.5
            x = np.arange(n_samples, dtype=float)
            bottom = np.zeros(n_samples, dtype=float)
            for idx, cn in enumerate(cn_order):
                vals = pivot[cn].to_numpy(dtype=float)
                ax.bar(
                    x,
                    vals,
                    bottom=bottom,
                    width=0.74,
                    label=cn,
                    color=cn_colors[idx],
                    edgecolor=bar_edge,
                    linewidth=bar_lw,
                )
                bottom += vals

            _apply_auto_xtick_thinning(ax, ordered_samples, cfg, max_ticks=25, target_ticks=20)
            ax.set_ylim(0.0, 105.0)
            if not cfg.title:
                ax.set_title("Per-Sample Cellular Neighborhood Abundance (%)")
            if not cfg.ylabel:
                ax.set_ylabel("CN Abundance (% of Sample Cells)")
            n_col = 2 if n_cns > 12 else 1
            ax.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", borderaxespad=0.0, ncol=n_col)
            return [ax]

        donor_col = (
            str((getattr(self.result, "metadata", None) or {}).get("donor_col") or "").strip()
            or None
        )
        if (
            not rep_df.empty
            and donor_col
            and donor_col in rep_df.columns
            and rep_df[donor_col].notna().any()
        ):
            rep_df = rep_df.dropna(subset=[donor_col]).copy()
            rep_df["percentage"] = pd.to_numeric(rep_df["percentage"], errors="coerce")
            donor_keys = [
                c
                for c in ("ROI", "Group", donor_col, "Cellular_Neighborhood")
                if c in rep_df.columns
            ]
            rep_df = rep_df.groupby(donor_keys, observed=True, sort=False, as_index=False)[
                "percentage"
            ].mean()

        groups = (
            [
                g
                for g in dict.fromkeys(rep_df["Group"].astype(str).tolist())
                if g not in ("", "All", "Unassigned")
            ]
            if "Group" in rep_df.columns
            else []
        )
        raw_meta_stats = (getattr(self.result, "metadata", None) or {}).get("cohort_stats_df")
        if raw_meta_stats is None or (
            isinstance(raw_meta_stats, pd.DataFrame) and raw_meta_stats.empty
        ):
            raw_meta_stats = (getattr(self.result, "metadata", None) or {}).get("stats_df")
        raw_stats = (
            self._stats_df
            if isinstance(getattr(self, "_stats_df", None), pd.DataFrame) and not self._stats_df.empty
            else raw_meta_stats
        )
        has_group_stats = (
            len(groups) >= 2 and isinstance(raw_stats, pd.DataFrame) and not raw_stats.empty
        )

        if has_group_stats:
            stats_df = raw_stats.copy()
            is_lda = isinstance(self.result, SpatialLDAResult)
            prefix = "Topic" if is_lda else "CN"
            def_to_custom = {
                f"{prefix} {cid}": info.get("name", f"{prefix} {cid}")
                for cid, info in self.niche_metadata.items()
            }
            if "Cellular_Neighborhood" in stats_df.columns:
                stats_df["Cellular_Neighborhood"] = stats_df["Cellular_Neighborhood"].apply(
                    lambda n: def_to_custom.get(str(n), str(n))
                )
            grp_colors = resolve_category_colors(groups, cfg)
            n_grps = len(groups)
            bar_w = 0.76 / float(n_grps)
            x_map_cn: Dict[Tuple[str, str], float] = {}
            y_map_cn: Dict[Tuple[str, str], float] = {}
            drawn_labels: set[str] = set()
            rng = np.random.default_rng(19)
            x_base = np.arange(n_cns, dtype=np.float64)
            y_top = 0.0

            for idx, cn in enumerate(cn_order):
                for g_idx, grp in enumerate(groups):
                    offset = (g_idx - (n_grps - 1) / 2.0) * bar_w
                    x_pos = float(x_base[idx]) + offset
                    vals = pd.to_numeric(
                        rep_df.loc[
                            (rep_df["Cellular_Neighborhood"] == cn)
                            & (rep_df["Group"].astype(str) == grp),
                            "percentage",
                        ],
                        errors="coerce",
                    ).to_numpy(dtype=np.float64)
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
                    top_y = mean_v + sem_v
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
                    x_map_cn[(cn, grp)] = x_pos
                    y_map_cn[(cn, grp)] = top_y
                    y_top = max(y_top, top_y)

            _apply_auto_xtick_thinning(ax, cn_order, cfg, max_ticks=25, target_ticks=20)
            ax.set_ylim(0.0, max(y_top * 1.18, 1e-6))

            if getattr(cfg, "show_stats_brackets", True) and "Cellular_Neighborhood" in stats_df.columns:
                for cn in cn_order:
                    sub_stats = stats_df[stats_df["Cellular_Neighborhood"].astype(str) == str(cn)]
                    if sub_stats.empty:
                        continue
                    cn_xs = {g: x_map_cn[(cn, g)] for g in groups if (cn, g) in x_map_cn}
                    cn_ys = {g: y_map_cn[(cn, g)] for g in groups if (cn, g) in y_map_cn}
                    valid_rows = sub_stats[
                        sub_stats["group1"].astype(str).isin(cn_xs)
                        & sub_stats["group2"].astype(str).isin(cn_xs)
                    ]
                    if not valid_rows.empty:
                        draw_significance_brackets(ax, valid_rows, cn_xs, cn_ys, config=cfg)

            if not cfg.title:
                ax.set_title("Per-Sample CN Abundance by Group (Mean +- SEM)")
            if not cfg.xlabel:
                ax.set_xlabel("Cellular Neighborhood / Topic")
            if not cfg.ylabel:
                ax.set_ylabel("CN Abundance (% of Sample Cells)")
            ax.legend(loc="upper right", frameon=True)
            return [ax]

        x_base = np.arange(n_cns, dtype=np.float64)
        means: List[float] = []
        sems: List[float] = []
        y_top = 0.0
        rng = np.random.default_rng(19)

        for idx, cn in enumerate(cn_order):
            vals = pd.to_numeric(
                rep_df.loc[rep_df["Cellular_Neighborhood"] == cn, "percentage"],
                errors="coerce",
            ).to_numpy(dtype=np.float64)
            vals = vals[np.isfinite(vals)]
            mean_v = float(np.mean(vals)) if vals.size else 0.0
            sem_v = float(np.std(vals, ddof=1) / np.sqrt(vals.size)) if vals.size > 1 else 0.0
            means.append(mean_v)
            sems.append(sem_v)
            if vals.size:
                jitter = rng.uniform(-0.15, 0.15, size=vals.size) if vals.size > 1 else np.zeros(1)
                ax.scatter(
                    np.full(vals.size, x_base[idx]) + jitter,
                    vals,
                    color=cn_colors[idx],
                    edgecolor=edge_col,
                    linewidth=0.8,
                    s=26,
                    zorder=4,
                )
                y_top = max(y_top, float(np.max(vals)), mean_v + sem_v)

        ax.bar(
            x_base,
            means,
            yerr=sems,
            capsize=3.0,
            color=cn_colors,
            edgecolor=edge_col,
            linewidth=0.7,
            alpha=0.85,
            error_kw={"ecolor": edge_col, "elinewidth": 1.0},
            zorder=2,
        )

        _apply_auto_xtick_thinning(ax, cn_order, cfg, max_ticks=25, target_ticks=20)
        ax.set_ylim(0.0, max(y_top * 1.18, 1e-6))
        if not cfg.title:
            ax.set_title("Per-Sample CN Abundance (Mean +- SEM)")
        if not cfg.xlabel:
            ax.set_xlabel("Cellular Neighborhood / Topic")
        if not cfg.ylabel:
            ax.set_ylabel("CN Abundance (% of Sample Cells)")
        return [ax]


class CellularNeighborhoodsWidget(QWidget):
    """Dock widget for Moving Window CN and Spatial-LDA microenvironment analysis.

    - Supports Moving Window (K-Means / Leiden) and Spatial-LDA extraction via Napari workers
    - Renders single-layer per-sample ``CN Labels - {sample}`` Napari Labels with DirectLabelColormap
    - Registers CN rows in ``ctx.legend_widget`` and layers in ``ctx.state.sample_layers_map``
    - Opens 5-tab ``CellularNeighborhoodStudioDialog`` with synced phenotype colors
    """

    analysisCompleted = Signal(object)
    nicheMetadataChanged = Signal(dict)
    neighborhoodsUpdated = Signal(object, dict)

    def __init__(self, parent: Optional[QWidget] = None, ctx: Any = None) -> None:
        super().__init__(parent)
        self.ctx: Any = ctx
        self.df: Optional[pd.DataFrame] = None
        self.markers: List[str] = []
        self.celltype_col: str = COL_CELL_TYPE
        self.scale_factor: float = 1.0
        self.scale_calibrated: bool = False
        self._sample_col: Optional[str] = None
        self.donor_col: Optional[str] = None
        self._data_fingerprint: Optional[Tuple[Any, ...]] = None
        self._image_shapes: Optional[Dict[str, Tuple[int, int]]] = None
        self.group_map: Optional[Dict[str, str]] = None
        self.phenotype_colors: Dict[str, str] = {}
        self.niche_metadata: Dict[int, Dict[str, str]] = {}
        self._hidden_cn_ids: set[int] = set()
        self.last_result: Optional[NeighborhoodResult] = None
        self.popup_dialog: Optional[CellularNeighborhoodStudioDialog] = None
        self._table_updating: bool = False
        self._syncing_legend: bool = False
        self._syncing_cn_props: bool = False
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

        cfg_box, cfg_layout = create_section_card("Cellular Neighborhood Analysis")

        method_row = QHBoxLayout()
        method_row.setSpacing(8)
        method_row.addWidget(QLabel("Algorithm:"))
        self.combo_method = QComboBox()
        self.combo_method.addItems([
            METHOD_MOVING_WINDOW,
            METHOD_SPATIAL_LDA,
            METHOD_COZI_NEP,
        ])
        self.combo_method.setToolTip(
            "Moving Window clusters each cell's local neighbor-type proportions into discrete Cellular Neighborhoods (CNs).\n"
            "Spatial-LDA infers soft microenvironment topic probabilities smoothed across adjacent cells.\n"
            "COZI Neighbor Preference clusters cells by their local Conditional Z-Score of Interaction profile."
        )
        self.combo_method.setItemData(
            0,
            "Count cell-type proportions in each cell's local k-NN or radius window and cluster into discrete Cellular Neighborhoods.",
            Qt.ToolTipRole,
        )
        self.combo_method.setItemData(
            1,
            "Spatial Latent Dirichlet Allocation: models overlapping tissue microenvironments as soft topic probabilities smoothed across space.",
            Qt.ToolTipRole,
        )
        self.combo_method.setItemData(
            2,
            "Cluster cells by their local Conditional Z-Score of Interaction (COZI) neighbor preference profile.",
            Qt.ToolTipRole,
        )
        self.combo_method.currentIndexChanged.connect(self._on_method_changed)
        method_row.addWidget(self.combo_method, 1)
        cfg_layout.addLayout(method_row)

        self.param_stack = QStackedWidget()
        self.param_stack.setObjectName("irisParamStack")
        self.param_stack.setStyleSheet(
            "QStackedWidget#irisParamStack, QWidget#irisCardBody { background-color: transparent; }"
        )

        mw_page = QWidget()
        mw_page.setObjectName("irisCardBody")
        mw_form = QFormLayout(mw_page)
        mw_form.setContentsMargins(2, 2, 2, 2)
        mw_form.setSpacing(6)

        self.combo_mw_mode = _WindowModeComboBox()
        self.combo_mw_mode.addItems(["k-NN", "Radius (px)"])
        self.combo_mw_mode.setToolTip(
            "Defines each cell's local neighborhood window by its k nearest neighbors (k-NN) or a fixed spatial radius."
        )
        self.combo_mw_mode.currentTextChanged.connect(self._sync_parameter_visibility)
        mw_form.addRow("Window Mode:", self.combo_mw_mode)

        self.lbl_mw_k = QLabel("Neighbors (k):")
        self.spin_mw_k = QSpinBox()
        self.spin_mw_k.setRange(1, 250)
        self.spin_mw_k.setValue(10)
        self.spin_mw_k.setToolTip(
            "Number of nearest spatial neighbors included in each cell's local microenvironment window."
        )
        mw_form.addRow(self.lbl_mw_k, self.spin_mw_k)

        self.lbl_mw_radius = QLabel("Radius (px):")
        self.spin_mw_radius = QDoubleSpinBox()
        self.spin_mw_radius.setRange(0.1, 20000.0)
        self.spin_mw_radius.setValue(50.0)
        self.spin_mw_radius.setDecimals(1)
        self.spin_mw_radius.setSuffix(" px")
        self.spin_mw_radius.setToolTip(
            "Spatial radius around each cell used to count neighboring cell-type composition."
        )
        mw_form.addRow(self.lbl_mw_radius, self.spin_mw_radius)

        self.combo_mw_cluster = QComboBox()
        self.combo_mw_cluster.addItems(["K-Means", "Leiden"])
        self.combo_mw_cluster.setToolTip(
            "K-Means partitions windows into an exact Target CNs count; Leiden discovers community count automatically via Resolution."
        )
        self.combo_mw_cluster.currentTextChanged.connect(self._sync_parameter_visibility)
        mw_form.addRow("Clustering:", self.combo_mw_cluster)

        self.lbl_mw_niches = QLabel("Target CNs:")
        self.spin_mw_niches = QSpinBox()
        self.spin_mw_niches.setRange(2, 50)
        self.spin_mw_niches.setValue(10)
        self.spin_mw_niches.setToolTip(
            "Target number of discrete Cellular Neighborhood clusters (K) partitioned by K-Means."
        )
        mw_form.addRow(self.lbl_mw_niches, self.spin_mw_niches)

        self.lbl_mw_res = QLabel("Resolution:")
        self.spin_mw_resolution = QDoubleSpinBox()
        self.spin_mw_resolution.setRange(0.05, 10.0)
        self.spin_mw_resolution.setSingleStep(0.05)
        self.spin_mw_resolution.setValue(0.50)
        self.spin_mw_resolution.setDecimals(2)
        self.spin_mw_resolution.setToolTip(
            "Leiden community-detection resolution: higher values split microenvironments into more fine-grained "
            "Cellular Neighborhoods, while lower values merge them into broader zones."
        )
        mw_form.addRow(self.lbl_mw_res, self.spin_mw_resolution)

        self.chk_mw_include_self = QCheckBox("Include Self in Window")
        self.chk_mw_include_self.setChecked(True)
        self.chk_mw_include_self.setToolTip(
            "Include the center cell's own phenotype when computing its local neighborhood composition."
        )
        mw_form.addRow("", self.chk_mw_include_self)

        self.chk_mw_coordination = QCheckBox("Inter-CN Coordination")
        self.chk_mw_coordination.setChecked(True)
        self.chk_mw_coordination.setToolTip(
            "Test whether pairs of Cellular Neighborhoods spatially border or avoid one another across tissue boundaries."
        )
        self.chk_mw_coordination.toggled.connect(self._on_inter_cn_coord_toggled)
        self.chk_inter_cn_coord = self.chk_mw_coordination
        mw_form.addRow("", self.chk_mw_coordination)

        self.param_stack.addWidget(mw_page)

        lda_page = QWidget()
        lda_page.setObjectName("irisCardBody")
        lda_form = QFormLayout(lda_page)
        lda_form.setContentsMargins(2, 2, 2, 2)
        lda_form.setSpacing(6)

        self.spin_lda_topics = QSpinBox()
        self.spin_lda_topics.setRange(2, 30)
        self.spin_lda_topics.setValue(6)
        self.spin_lda_topics.setToolTip(
            "Number of latent spatial microenvironment topics (K) inferred across the cohort; "
            "each cell receives a continuous probability [0-1] for every topic."
        )
        lda_form.addRow("Topics (K):", self.spin_lda_topics)

        self.spin_lda_penalty = QDoubleSpinBox()
        self.spin_lda_penalty.setRange(0.0, 5.0)
        self.spin_lda_penalty.setSingleStep(0.05)
        self.spin_lda_penalty.setValue(0.25)
        self.spin_lda_penalty.setDecimals(2)
        self.spin_lda_penalty.setToolTip(
            "Spatial smoothness weight penalizing sharp topic jumps between neighboring cells: "
            "higher values produce smoother contiguous tissue zones, while lower values allow sharper boundaries."
        )
        lda_form.addRow("Difference Penalty:", self.spin_lda_penalty)

        self.combo_lda_window = _WindowModeComboBox()
        self.combo_lda_window.addItems(["Radius (px)", "k-NN"])
        self.combo_lda_window.setToolTip(
            "Defines each cell's local neighbor count bag-of-cells either within a spatial radius or over k nearest neighbors."
        )
        self.combo_lda_window.currentTextChanged.connect(self._sync_parameter_visibility)
        lda_form.addRow("Feature Window:", self.combo_lda_window)

        self.lbl_lda_radius = QLabel("Radius (px):")
        self.spin_lda_radius = QDoubleSpinBox()
        self.spin_lda_radius.setRange(0.1, 20000.0)
        self.spin_lda_radius.setValue(50.0)
        self.spin_lda_radius.setDecimals(1)
        self.spin_lda_radius.setSuffix(" px")
        self.spin_lda_radius.setToolTip(
            "Spatial radius around each cell used to gather neighbor phenotype counts for Spatial-LDA."
        )
        lda_form.addRow(self.lbl_lda_radius, self.spin_lda_radius)

        self.lbl_lda_k = QLabel("Neighbors (k):")
        self.spin_lda_k = QSpinBox()
        self.spin_lda_k.setRange(1, 250)
        self.spin_lda_k.setValue(10)
        self.spin_lda_k.setToolTip(
            "Number of nearest spatial neighbors gathered around each cell for Spatial-LDA topic inference."
        )
        lda_form.addRow(self.lbl_lda_k, self.spin_lda_k)

        self.spin_lda_iters = QSpinBox()
        self.spin_lda_iters.setRange(1, 200)
        self.spin_lda_iters.setValue(35)
        self.spin_lda_iters.setToolTip(
            "Maximum Expectation-Maximization (EM) optimization passes used to fit Spatial-LDA topics."
        )
        lda_form.addRow("Max EM Iterations:", self.spin_lda_iters)

        self.param_stack.addWidget(lda_page)

        cozi_page = QWidget()
        cozi_page.setObjectName("irisCardBody")
        cozi_form = QFormLayout(cozi_page)
        cozi_form.setContentsMargins(2, 2, 2, 2)
        cozi_form.setSpacing(6)

        self.combo_cozi_window = _WindowModeComboBox()
        self.combo_cozi_window.addItems(["k-NN", "Radius (px)", "Delaunay"])
        self.combo_cozi_window.setToolTip(
            "Spatial neighbor graph used to compute local Conditional Z-Score of Interaction (COZI) enrichment per cell."
        )
        self.combo_cozi_window.currentTextChanged.connect(self._sync_parameter_visibility)
        cozi_form.addRow("Graph Mode:", self.combo_cozi_window)

        self.lbl_cozi_k = QLabel("Neighbors (k):")
        self.spin_cozi_k = QSpinBox()
        self.spin_cozi_k.setRange(1, 250)
        self.spin_cozi_k.setValue(15)
        self.spin_cozi_k.setToolTip(
            "Number of nearest spatial neighbors included in each cell's local COZI preference window."
        )
        cozi_form.addRow(self.lbl_cozi_k, self.spin_cozi_k)

        self.lbl_cozi_radius = QLabel("Radius (px):")
        self.spin_cozi_radius = QDoubleSpinBox()
        self.spin_cozi_radius.setRange(0.1, 20000.0)
        self.spin_cozi_radius.setValue(50.0)
        self.spin_cozi_radius.setDecimals(1)
        self.spin_cozi_radius.setSuffix(" px")
        self.spin_cozi_radius.setToolTip(
            "Spatial radius around each cell used to compute local COZI neighbor preference."
        )
        cozi_form.addRow(self.lbl_cozi_radius, self.spin_cozi_radius)

        self.combo_cozi_cluster = QComboBox()
        self.combo_cozi_cluster.addItems(["K-Means", "Leiden"])
        self.combo_cozi_cluster.setToolTip(
            "K-Means partitions local COZI profiles into Target CNs; Leiden discovers community count via Resolution."
        )
        self.combo_cozi_cluster.currentTextChanged.connect(self._sync_parameter_visibility)
        cozi_form.addRow("Clustering:", self.combo_cozi_cluster)

        self.lbl_cozi_niches = QLabel("Target CNs:")
        self.spin_cozi_niches = QSpinBox()
        self.spin_cozi_niches.setRange(2, 50)
        self.spin_cozi_niches.setValue(10)
        self.spin_cozi_niches.setToolTip(
            "Target number of discrete Cellular Neighborhood clusters (K) partitioned by K-Means."
        )
        cozi_form.addRow(self.lbl_cozi_niches, self.spin_cozi_niches)

        self.lbl_cozi_res = QLabel("Resolution:")
        self.spin_cozi_resolution = QDoubleSpinBox()
        self.spin_cozi_resolution.setRange(0.05, 10.0)
        self.spin_cozi_resolution.setSingleStep(0.05)
        self.spin_cozi_resolution.setValue(1.00)
        self.spin_cozi_resolution.setDecimals(2)
        self.spin_cozi_resolution.setToolTip(
            "Leiden community-detection resolution: higher values split microenvironments into more fine-grained "
            "Cellular Neighborhoods, while lower values merge them into broader zones."
        )
        cozi_form.addRow(self.lbl_cozi_res, self.spin_cozi_resolution)

        self.param_stack.addWidget(cozi_page)
        cfg_layout.addWidget(self.param_stack)

        coord_row = QHBoxLayout()
        coord_row.setSpacing(8)
        coord_row.addWidget(QLabel("Coordination:"))
        self.combo_coord_method = QComboBox()
        self.combo_coord_method.addItems(list(COORD_METHOD_CHOICES))
        self.combo_coord_method.setToolTip(
            "Statistical test for spatial border contact between Cellular Neighborhoods: "
            "COZI (Conditional Z-Score of Interaction) measures directional border enrichment and "
            "Conditional Cell Ratio (CCR), while Classical tests symmetric total border contact counts."
        )
        self.combo_coord_method.currentIndexChanged.connect(self._on_coord_method_changed)
        self.combo_coordination = self.combo_coord_method
        coord_row.addWidget(self.combo_coord_method, 1)
        cfg_layout.addLayout(coord_row)

        self.btn_extract = QPushButton("Extract Cellular Neighborhoods")
        self.btn_extract.setStyleSheet(BUTTON_CTA)
        self.btn_extract.setMinimumHeight(28)
        self.btn_extract.clicked.connect(lambda: self.extract_neighborhoods())
        cfg_layout.addWidget(self.btn_extract)

        root.addWidget(cfg_box)

        overlay_box, ov_layout = create_section_card("Canvas Overlay & Neighborhood Table")

        ov_row = QHBoxLayout()
        ov_row.setSpacing(8)
        ov_row.addWidget(QLabel("Overlay:"))
        self.combo_overlay_mode = QComboBox()
        self.combo_overlay_mode.addItems([
            OVERLAY_DISCRETE,
            OVERLAY_TOPIC_PROB,
            OVERLAY_ENTROPY,
        ])
        self.combo_overlay_mode.currentTextChanged.connect(self._on_overlay_mode_changed)
        ov_row.addWidget(self.combo_overlay_mode, 1)
        ov_layout.addLayout(ov_row)

        geom_row = QHBoxLayout()
        geom_row.setSpacing(8)
        geom_row.addWidget(QLabel("Geometry:"))
        self.combo_render_geometry = _GeometryComboBox()
        self.combo_render_geometry.addItems(list(RENDER_GEOMETRY_CHOICES))
        self.combo_render_geometry.configure_geometry_sync(
            auto_resolver=lambda: select_best_available_geometry(
                self.ctx,
                self.last_result.updated_df
                if (self.df is None and self.last_result is not None)
                else self.df,
                scoped_samples=self._scoped_samples,
            ),
            on_user_select=self._set_user_selected_geometry,
        )
        self.combo_render_geometry.currentIndexChanged.connect(self.render_canvas_overlay)
        geom_row.addWidget(self.combo_render_geometry, 1)
        ov_layout.addLayout(geom_row)

        vor_row = QHBoxLayout()
        vor_row.setSpacing(8)
        self.lbl_voronoi_radius = QLabel("Max Voronoi Radius (px):")
        vor_row.addWidget(self.lbl_voronoi_radius)
        self.spin_voronoi_radius = QDoubleSpinBox()
        self.spin_voronoi_radius.setRange(1.0, 100_000.0)
        self.spin_voronoi_radius.setDecimals(1)
        self.spin_voronoi_radius.setSingleStep(5.0)
        self.spin_voronoi_radius.setValue(50.0)
        self.spin_voronoi_radius.setSuffix(" px")
        self.spin_voronoi_radius.setKeyboardTracking(False)
        self.spin_voronoi_radius.setToolTip(
            "Maximum radius used for Voronoi cell clipping on spatial canvas overlays."
        )
        self.spin_voronoi_radius.valueChanged.connect(self._on_voronoi_radius_changed)
        vor_row.addWidget(self.spin_voronoi_radius, 1)
        ov_layout.addLayout(vor_row)

        topic_row = QHBoxLayout()
        topic_row.setSpacing(8)
        self.lbl_overlay_topic = QLabel("Topic Channel:")
        self.combo_overlay_topic = QComboBox()
        self.combo_overlay_topic.currentIndexChanged.connect(self.render_canvas_overlay)
        topic_row.addWidget(self.lbl_overlay_topic)
        topic_row.addWidget(self.combo_overlay_topic, 1)
        ov_layout.addLayout(topic_row)

        self.table_meta = QTableWidget(0, 4)
        self.table_meta.setHorizontalHeaderLabels(["ID", "Name", "Color", "Cells"])
        self.table_meta.verticalHeader().setVisible(False)
        self.table_meta.setMinimumHeight(130)
        hdr = self.table_meta.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.Stretch)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.table_meta.itemChanged.connect(self._on_table_item_changed)
        ov_layout.addWidget(self.table_meta)

        root.addWidget(overlay_box)

        plot_box, plot_layout = create_section_card(margins=(10, 6, 10, 10), spacing=8)

        hdr_row = QHBoxLayout()
        lbl_preview = QLabel("Neighborhood Composition Preview")
        style_section_header(lbl_preview, subtitle=False)
        hdr_row.addWidget(lbl_preview)
        hdr_row.addStretch(1)

        self.btn_popout = QPushButton("\u2922 Pop-up Window")
        self.btn_popout.setStyleSheet(POPOUT_BUTTON_STYLE)
        self.btn_popout.setMinimumHeight(28)
        self.btn_popout.setToolTip("Open Cellular Neighborhoods Figure Studio")
        self.btn_popout.clicked.connect(self.open_popup_window)
        hdr_row.addWidget(self.btn_popout)
        plot_layout.addLayout(hdr_row)

        self.figure = Figure(figsize=(5.4, 3.8), dpi=100)
        self.figure.patch.set_facecolor(COLOR_WELL_BG)
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.canvas.setMinimumHeight(220)
        self.canvas.setToolTip("Double-click to open Cellular Neighborhoods Figure Studio")
        self.canvas.mouseDoubleClickEvent = self._on_canvas_double_click
        plot_layout.addWidget(self.canvas, 1)

        self.lbl_status = QLabel("Load single-cell data to extract cellular neighborhoods.")
        self.lbl_status.setStyleSheet(SECTION_SUBTITLE_STYLE)
        self.lbl_status.setWordWrap(True)
        plot_layout.addWidget(self.lbl_status)

        root.addWidget(plot_box, 1)
        scroll.setWidget(content)
        outer.addWidget(scroll, 1)
        configure_dark_comboboxes(self)
        apply_dark_tooltip_theme()

    def set_method(self, method: str) -> None:
        """Select neighborhood extraction algorithm (accepting legacy aliases)."""
        canonical = _normalize_method_name(method)
        self.combo_method.setCurrentText(canonical)

    def set_cluster_method(self, cluster_method: str) -> None:
        """Select Moving Window clustering method (mapping legacy KMeans names cleanly)."""
        self.combo_mw_cluster.setCurrentText(_normalize_cluster_method(cluster_method))

    def _on_inter_cn_coord_toggled(self, checked: bool) -> None:
        if hasattr(self, "combo_coord_method"):
            self.combo_coord_method.setEnabled(bool(checked))

    def _on_method_changed(self, idx: int) -> None:
        self.param_stack.setCurrentIndex(idx)
        self._sync_parameter_visibility()

    def _sync_parameter_visibility(self) -> None:
        is_mw_radius = "Radius" in self.combo_mw_mode.currentText()
        self.lbl_mw_k.setVisible(not is_mw_radius)
        self.spin_mw_k.setVisible(not is_mw_radius)
        self.lbl_mw_radius.setVisible(is_mw_radius)
        self.spin_mw_radius.setVisible(is_mw_radius)

        is_leiden = self.combo_mw_cluster.currentText() == "Leiden"
        self.lbl_mw_niches.setVisible(not is_leiden)
        self.spin_mw_niches.setVisible(not is_leiden)
        self.lbl_mw_res.setVisible(is_leiden)
        self.spin_mw_resolution.setVisible(is_leiden)

        is_lda_knn = self.combo_lda_window.currentText().strip().lower() in ("k-nn", "knn")
        self.lbl_lda_radius.setVisible(not is_lda_knn)
        self.spin_lda_radius.setVisible(not is_lda_knn)
        self.lbl_lda_k.setVisible(is_lda_knn)
        self.spin_lda_k.setVisible(is_lda_knn)

        if hasattr(self, "combo_cozi_window"):
            cozi_win = self.combo_cozi_window.currentText().strip()
            is_cozi_knn = cozi_win.lower() in ("k-nn", "knn")
            is_cozi_rad = "Radius" in cozi_win
            self.lbl_cozi_k.setVisible(is_cozi_knn)
            self.spin_cozi_k.setVisible(is_cozi_knn)
            self.lbl_cozi_radius.setVisible(is_cozi_rad)
            self.spin_cozi_radius.setVisible(is_cozi_rad)
            is_cozi_leiden = self.combo_cozi_cluster.currentText() == "Leiden"
            self.lbl_cozi_niches.setVisible(not is_cozi_leiden)
            self.spin_cozi_niches.setVisible(not is_cozi_leiden)
            self.lbl_cozi_res.setVisible(is_cozi_leiden)
            self.spin_cozi_resolution.setVisible(is_cozi_leiden)

        if hasattr(self, "combo_coord_method") and hasattr(self, "chk_mw_coordination"):
            is_mw_method = (
                _normalize_method_name(self.combo_method.currentText()) == METHOD_MOVING_WINDOW
            )
            self.combo_coord_method.setEnabled(
                bool(self.chk_mw_coordination.isChecked()) if is_mw_method else True
            )

        is_prob_mode = self.combo_overlay_mode.currentText() == OVERLAY_TOPIC_PROB
        self.lbl_overlay_topic.setVisible(is_prob_mode)
        self.combo_overlay_topic.setVisible(is_prob_mode)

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

    def _effective_scale(self) -> float:
        return float(self.scale_factor) if self.scale_calibrated else 1.0

    def _set_user_selected_geometry(self, explicit: bool) -> None:
        self._user_selected_geometry = bool(explicit)

    def _auto_select_render_geometry(self) -> str:
        eff_df = (
            self.last_result.updated_df
            if (self.df is None and self.last_result is not None)
            else self.df
        )
        if self._user_selected_geometry:
            return normalize_render_geometry(
                self.combo_render_geometry.currentText(),
                ctx=self.ctx,
                df=eff_df,
                scoped_samples=self._scoped_samples,
            )
        best = select_best_available_geometry(
            self.ctx,
            eff_df,
            scoped_samples=self._scoped_samples,
        )
        if hasattr(self, "combo_render_geometry"):
            self.combo_render_geometry.set_auto_selection_text(best)
        return best

    def _get_voronoi_radius_px(self) -> float:
        val = (
            float(self.spin_voronoi_radius.value())
            if hasattr(self, "spin_voronoi_radius")
            else 50.0
        )
        eff = self._effective_scale()
        return max(1.0, val / eff) if eff > 0.0 else max(1.0, val)

    def _on_voronoi_radius_changed(self, _value: float = 0.0) -> None:
        if (
            self.last_result is not None
            and self.ctx is not None
            and getattr(self.ctx, "viewer", None) is not None
            and hasattr(self, "combo_render_geometry")
            and normalize_render_geometry(
                self.combo_render_geometry.currentText(),
                ctx=self.ctx,
                df=self.df,
                scoped_samples=self._scoped_samples,
            )
            == GEOMETRY_VORONOI
        ):
            self.render_canvas_overlay()

    def set_scale_calibration(self, scale_factor: float, calibrated: bool) -> None:
        """Update physical scale (µm/px) and rescale neighborhood window radii between px and µm."""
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

        spins_to_rescale = [self.spin_mw_radius, self.spin_lda_radius]
        if hasattr(self, "spin_cozi_radius"):
            spins_to_rescale.append(self.spin_cozi_radius)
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

        self.lbl_mw_radius.setText(f"Radius ({unit}):")
        self.lbl_lda_radius.setText(f"Radius ({unit}):")
        if hasattr(self, "lbl_cozi_radius"):
            self.lbl_cozi_radius.setText(f"Radius ({unit}):")
        if hasattr(self, "lbl_voronoi_radius"):
            self.lbl_voronoi_radius.setText(f"Max Voronoi Radius ({unit}):")

        mw_idx = self.combo_mw_mode.currentIndex()
        self.combo_mw_mode.blockSignals(True)
        try:
            self.combo_mw_mode.setItemText(1, f"Radius ({unit})")
            self.combo_mw_mode.setCurrentIndex(mw_idx)
        finally:
            self.combo_mw_mode.blockSignals(False)

        lda_idx = self.combo_lda_window.currentIndex()
        self.combo_lda_window.blockSignals(True)
        try:
            self.combo_lda_window.setItemText(0, f"Radius ({unit})")
            self.combo_lda_window.setCurrentIndex(lda_idx)
        finally:
            self.combo_lda_window.blockSignals(False)

        if hasattr(self, "combo_cozi_window"):
            cozi_idx = self.combo_cozi_window.currentIndex()
            self.combo_cozi_window.blockSignals(True)
            try:
                self.combo_cozi_window.setItemText(1, f"Radius ({unit})")
                self.combo_cozi_window.setCurrentIndex(cozi_idx)
            finally:
                self.combo_cozi_window.blockSignals(False)

        self.scale_factor = sf
        self.scale_calibrated = is_cal
        if scale_changed and self.last_result is not None:
            self.last_result = None
            self.niche_metadata = {}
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
        """Bind active single-cell DataFrame or AnnData, markers, scale factor, and viewer context."""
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
        if ctx is not None:
            self.ctx = ctx
        eff_ctx = ctx if ctx is not None else self.ctx
        ctx_state = getattr(eff_ctx, "state", None) if eff_ctx is not None else None
        if df is None and ctx_state is not None:
            df = _resolve_state_active_data(ctx_state)
        self._source_adata = (
            df
            if (df is not None and not isinstance(df, pd.DataFrame) and hasattr(df, "obs") and hasattr(df, "uns"))
            else None
        )
        self.df = _coerce_df_input(df)
        if markers is not None:
            self.markers = list(markers)
        self.celltype_col = _resolve_celltype_col_safe(self.df, celltype_col)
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
        self._refresh_phenotype_colors()
        self._auto_select_render_geometry()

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
        if self.last_result is not None and (
            self.df is None or fp_changed or len(self.last_result.updated_df) != n_rows
        ):
            self.last_result = None
            self.niche_metadata = {}
            self.figure.clear()
            ax = self.figure.add_subplot(111)
            ax.set_facecolor(COLOR_WELL_BG)
            ax.text(
                0.5,
                0.5,
                "Data updated — click 'Extract Neighborhoods' to recompute.",
                color="#888888",
                ha="center",
                va="center",
                fontsize=9.5,
                wrap=True,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            self.figure.patch.set_facecolor(COLOR_WELL_BG)
            self.canvas.draw_idle()
            clear_stale_studio_dialog(self.popup_dialog)

        self.lbl_status.setText(
            f"Ready: {n_rows} cells (phenotype col: {self.celltype_col})."
            if n_rows > 0
            else "No single-cell data loaded."
        )

    def _refresh_phenotype_colors(self) -> None:
        self.phenotype_colors = resolve_ctx_celltype_colors(self.ctx)

    def _current_coord_method(self) -> str:
        text = (
            self.combo_coord_method.currentText()
            if hasattr(self, "combo_coord_method")
            else COORD_METHOD_COZI
        )
        return "classical" if "Classical" in text else "cozi"

    def _on_coord_method_changed(self, _idx: int = 0) -> None:
        if self.last_result is None or self.last_result.updated_df is None or self.last_result.updated_df.empty:
            return
        if "Cellular_Neighborhood_ID" not in self.last_result.updated_df.columns:
            return
        coord_method = self._current_coord_method()
        cn_names = [
            self.niche_metadata[k].get("name", f"CN {k}")
            for k in sorted(self.niche_metadata.keys())
        ] or None
        raw_meta = getattr(self.last_result, "metadata", None) or {}
        max_edge_raw = raw_meta.get("max_edge_um")
        max_edge_um = float(max_edge_raw) if max_edge_raw is not None else None
        donor_coord = raw_meta.get("donor_col") or self.donor_col
        if not donor_coord or donor_coord not in self.last_result.updated_df.columns:
            donor_coord = None
        try:
            res_pair = compute_inter_cn_coordination(
                self.last_result.updated_df,
                cn_col="Cellular_Neighborhood_ID",
                sample_col=self._effective_sample_col(self.last_result.updated_df),
                donor_col=donor_coord,
                microns_per_pixel=self._effective_scale(),
                calibrated=bool(self.scale_calibrated),
                n_permutations=100,
                cn_names=cn_names,
                max_edge_um=max_edge_um,
                method=coord_method,
                return_ccr=True,
            )
        except Exception:
            return
        if isinstance(res_pair, tuple):
            coord_df, ccr_df = res_pair
        else:
            coord_df, ccr_df = res_pair, pd.DataFrame()
        if hasattr(self.last_result, "inter_cn_coordination"):
            self.last_result.inter_cn_coordination = coord_df
        if hasattr(self.last_result, "inter_cn_ccr"):
            self.last_result.inter_cn_ccr = ccr_df
        if isinstance(getattr(self.last_result, "metadata", None), dict):
            self.last_result.metadata["coordination_method"] = coord_method
            self.last_result.metadata["inter_cn_coordination"] = coord_df
            self.last_result.metadata["inter_cn_ccr"] = ccr_df
        if self.popup_dialog is not None and self.popup_dialog.isVisible():
            self.popup_dialog.update_result(
                self.last_result,
                niche_metadata=self.niche_metadata,
                phenotype_colors=self.phenotype_colors,
                ctx=self.ctx,
            )

    def _build_extraction_callable(self, method: Optional[str] = None):
        """Capture UI parameters and return a zero-arg callable executing analysis."""
        df_snap = self.df.copy()
        ct_col = self.celltype_col
        scale = float(self.scale_factor) if self.scale_calibrated else 1.0
        canonical_method = _normalize_method_name(
            method if method is not None else self.combo_method.currentText()
        )
        coord_method = self._current_coord_method()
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

        is_cal = bool(self.scale_calibrated)

        if canonical_method == METHOD_SPATIAL_LDA:
            n_topics = int(self.spin_lda_topics.value())
            penalty = float(self.spin_lda_penalty.value())
            feat_mode = "knn" if self.combo_lda_window.currentText() == "k-NN" else "radius"
            radius_um = float(self.spin_lda_radius.value())
            k_nn = int(self.spin_lda_k.value()) if feat_mode == "knn" else None
            max_iters = int(self.spin_lda_iters.value())

            def _run() -> NeighborhoodResult:
                res = run_spatial_lda(
                    df_snap,
                    cell_type_col=ct_col,
                    sample_col=eff_sample_col,
                    donor_col=eff_donor_col,
                    n_topics=n_topics,
                    difference_penalty=penalty,
                    radius_um=radius_um,
                    k_neighbors=k_nn,
                    featurization_mode=feat_mode,
                    microns_per_pixel=scale,
                    calibrated=is_cal,
                    n_iters=None,
                    max_iters=max_iters,
                    coordination_method=coord_method,
                )
                if isinstance(getattr(res, "metadata", None), dict):
                    res.metadata["coordination_method"] = coord_method
                    if eff_group_map is not None:
                        res.metadata["group_map"] = dict(eff_group_map)
                        lda_rep = res.metadata.get("replicates_df")
                        if isinstance(lda_rep, pd.DataFrame) and not lda_rep.empty:
                            res.metadata["cohort_stats_df"] = compute_cn_cohort_stats(
                                lda_rep,
                                eff_group_map,
                                donor_col=eff_donor_col,
                                cn_names=res.metadata.get("cn_names"),
                            )
                return res

            return _run

        if canonical_method == METHOD_COZI_NEP:
            win_text = (
                self.combo_cozi_window.currentText()
                if hasattr(self, "combo_cozi_window")
                else "k-NN"
            )
            if win_text.startswith("Delaunay"):
                cozi_win_mode = "delaunay"
            elif "Radius" in win_text:
                cozi_win_mode = "radius"
            else:
                cozi_win_mode = "knn"
            cozi_k = int(self.spin_cozi_k.value()) if hasattr(self, "spin_cozi_k") else 15
            cozi_rad = (
                float(self.spin_cozi_radius.value())
                if hasattr(self, "spin_cozi_radius")
                else 50.0
            )
            cozi_cluster = _normalize_cluster_method(
                self.combo_cozi_cluster.currentText()
                if hasattr(self, "combo_cozi_cluster")
                else "K-Means"
            )
            cozi_niches = (
                int(self.spin_cozi_niches.value()) if hasattr(self, "spin_cozi_niches") else 10
            )
            cozi_res = (
                float(self.spin_cozi_resolution.value())
                if hasattr(self, "spin_cozi_resolution")
                else 1.0
            )

            def _run_cozi() -> NeighborhoodResult:
                res_cozi = run_cozi_neighborhood_cn(
                    df_snap,
                    cell_type_col=ct_col,
                    sample_col=eff_sample_col,
                    donor_col=eff_donor_col,
                    window_mode=cozi_win_mode,
                    k_neighbors=cozi_k,
                    radius_um=cozi_rad,
                    n_niches=cozi_niches,
                    clustering_method=cozi_cluster,
                    leiden_resolution=cozi_res,
                    coordination_method=coord_method,
                    microns_per_pixel=scale,
                    calibrated=is_cal,
                    group_map=eff_group_map,
                )
                if eff_group_map is not None and isinstance(getattr(res_cozi, "metadata", None), dict):
                    res_cozi.metadata["group_map"] = dict(eff_group_map)
                return res_cozi

            return _run_cozi

        mw_mode = "radius" if "Radius" in self.combo_mw_mode.currentText() else "knn"
        k_val = int(self.spin_mw_k.value())
        rad_val = float(self.spin_mw_radius.value())
        n_niches = int(self.spin_mw_niches.value())
        cluster_method = _normalize_cluster_method(self.combo_mw_cluster.currentText())
        resolution = float(self.spin_mw_resolution.value())
        include_self = bool(self.chk_mw_include_self.isChecked())
        do_coord = bool(self.chk_mw_coordination.isChecked())

        def _run_mw() -> NeighborhoodResult:
            res_mw = run_moving_window_cn(
                df_snap,
                cell_type_col=ct_col,
                sample_col=eff_sample_col,
                donor_col=eff_donor_col,
                window_mode=mw_mode,
                k_neighbors=k_val,
                radius_um=rad_val,
                include_self=include_self,
                n_niches=n_niches,
                cluster_method=cluster_method,
                resolution=resolution,
                microns_per_pixel=scale,
                calibrated=is_cal,
                compute_coordination=do_coord,
                coordination_method=coord_method,
                compute_spatial_contexts=False,
                group_map=eff_group_map,
            )
            if eff_group_map is not None and isinstance(getattr(res_mw, "metadata", None), dict):
                res_mw.metadata["group_map"] = dict(eff_group_map)
            return res_mw

        return _run_mw

    def extract_neighborhoods(
        self,
        *,
        sync: Optional[bool] = None,
        method: Optional[str] = None,
    ) -> Optional[NeighborhoodResult]:
        """Run Moving Window CN or Spatial-LDA extraction (async via Napari if available)."""
        if self.df is None or self.df.empty:
            self.lbl_status.setText("Load single-cell data before extracting neighborhoods.")
            return None

        canonical_method = _normalize_method_name(
            method if method is not None else self.combo_method.currentText()
        )
        s_col = self._effective_sample_col(self.df)
        n_samples = (
            int(self.df[s_col].nunique())
            if s_col and s_col in self.df.columns
            else 1
        )
        unit_log = "um" if self.scale_calibrated else "px"
        if canonical_method == METHOD_SPATIAL_LDA:
            win_desc = (
                f"k={int(self.spin_lda_k.value())}"
                if self.combo_lda_window.currentText() == "k-NN"
                else f"r={float(self.spin_lda_radius.value()):.1f}{unit_log}"
            )
            iris_log(
                "IRIS-Analyzer",
                "Neighborhoods",
                f"Running Spatial-LDA (topics={int(self.spin_lda_topics.value())}, "
                f"{win_desc}, {n_samples} sample(s), {len(self.df):,} cells)...",
                flush=True,
            )
        elif canonical_method == METHOD_COZI_NEP:
            win_text = (
                self.combo_cozi_window.currentText()
                if hasattr(self, "combo_cozi_window")
                else "k-NN"
            )
            win_desc = (
                "Delaunay"
                if win_text.startswith("Delaunay")
                else (
                    f"r={float(self.spin_cozi_radius.value()):.1f}{unit_log}"
                    if "Radius" in win_text
                    else f"k={int(self.spin_cozi_k.value())}"
                )
            )
            cluster_method = _normalize_cluster_method(
                self.combo_cozi_cluster.currentText()
                if hasattr(self, "combo_cozi_cluster")
                else "K-Means"
            )
            iris_log(
                "IRIS-Analyzer",
                "Neighborhoods",
                f"Running COZI Neighbor Preference ({cluster_method}, "
                f"{win_desc}, {n_samples} sample(s), {len(self.df):,} cells)...",
                flush=True,
            )
        else:
            win_desc = (
                f"r={float(self.spin_mw_radius.value()):.1f}{unit_log}"
                if "Radius" in self.combo_mw_mode.currentText()
                else f"k={int(self.spin_mw_k.value())}"
            )
            cluster_method = _normalize_cluster_method(self.combo_mw_cluster.currentText())
            target_desc = (
                f"res={float(self.spin_mw_resolution.value()):.2f}"
                if cluster_method == "Leiden"
                else f"target={int(self.spin_mw_niches.value())}"
            )
            iris_log(
                "IRIS-Analyzer",
                "Neighborhoods",
                f"Running Moving Window ({cluster_method}, "
                f"{win_desc}, {target_desc}, {n_samples} sample(s), {len(self.df):,} cells)...",
                flush=True,
            )

        run_fn = self._build_extraction_callable(method=canonical_method)
        has_tracker = (
            self.ctx is not None
            and hasattr(self.ctx, "track_worker")
            and callable(self.ctx.track_worker)
        )
        use_async = (not sync) if sync is not None else bool(has_tracker)

        if use_async and has_tracker:
            from napari.qt import thread_worker

            self.btn_extract.setEnabled(False)
            self.btn_extract.setText("Processing...")

            @thread_worker
            def _worker():
                return run_fn()

            worker = _worker()
            worker.returned.connect(self._on_extraction_complete)
            self.ctx.track_worker(
                worker,
                on_error=self._on_extraction_error,
                error_title="Neighborhood Error",
                error_prefix="Failed to extract cellular neighborhoods",
            )
            worker.start()
            return None

        try:
            result = run_fn()
        except Exception as exc:
            self._on_extraction_error(exc)
            return None
        self._on_extraction_complete(result)
        return result

    def _on_extraction_complete(self, result: NeighborhoodResult) -> None:
        """Handle finished CN / Spatial-LDA computation on the Qt main thread."""
        self.btn_extract.setEnabled(True)
        self.btn_extract.setText("Extract Cellular Neighborhoods")
        self.last_result = result
        self.df = result.updated_df
        self._hidden_cn_ids.clear()
        self._refresh_phenotype_colors()

        self._propagate_results_to_ctx(result)
        self._populate_metadata_table(result)
        self._populate_topic_selector(result)
        self._render_compact_preview(result)
        self.render_canvas_overlay()

        s_col = self._effective_sample_col(result.updated_df)
        n_samples = (
            int(result.updated_df[s_col].nunique())
            if s_col and s_col in result.updated_df.columns
            else 1
        )
        if isinstance(result, SpatialLDAResult):
            k_topics = result.topic_probabilities.shape[1]
            mean_ent = float(np.mean(result.topic_entropy))
            self.lbl_status.setText(
                f"Spatial-LDA complete: {k_topics} topics | "
                f"diff L1={result.difference_l1_norm:.2f} | "
                f"mean entropy={mean_ent:.3f}"
            )
            iris_log(
                "IRIS-Analyzer",
                "Neighborhoods",
                f"Spatial-LDA complete: {k_topics} topic(s), {n_samples} sample(s), "
                f"{len(result.updated_df):,} cells, mean entropy={mean_ent:.3f}.",
                flush=True,
            )
        else:
            n_cns = result.centers.shape[0]
            algo_lbl = (
                "COZI Neighbor Preference"
                if str((getattr(result, "metadata", {}) or {}).get("method", "")).startswith("COZI")
                else "Moving Window"
            )
            self.lbl_status.setText(
                f"{algo_lbl} complete: {n_cns} CNs across "
                f"{len(result.updated_df)} cells."
            )
            iris_log(
                "IRIS-Analyzer",
                "Neighborhoods",
                f"{algo_lbl} complete: {n_cns} cluster(s), {n_samples} sample(s), "
                f"{len(result.updated_df):,} cells.",
                flush=True,
            )

        if self.popup_dialog is not None and self.popup_dialog.isVisible():
            self.popup_dialog.update_result(
                result,
                niche_metadata=self.niche_metadata,
                phenotype_colors=self.phenotype_colors,
                ctx=self.ctx,
            )

        self.neighborhoodsUpdated.emit(result.updated_df, dict(self.niche_metadata))
        self.analysisCompleted.emit(result)

    def _on_extraction_error(self, exc: Exception) -> None:
        self.btn_extract.setEnabled(True)
        self.btn_extract.setText("Extract Cellular Neighborhoods")
        self.lbl_status.setText(f"Extraction error: {exc}")
        iris_log(
            "IRIS-Analyzer",
            "Neighborhoods",
            f"Extraction failed: {exc}",
            level="ERROR",
            flush=True,
        )

    def _propagate_results_to_ctx(self, result: NeighborhoodResult) -> None:
        """Sync neighborhood columns back into ``ctx.state`` if attached."""
        state = getattr(self.ctx, "state", None) if self.ctx is not None else None
        if state is None:
            return
        updated_df = result.updated_df
        sample_col = self._effective_sample_col(updated_df)
        new_cols = [
            c
            for c in updated_df.columns
            if c in ("Cellular_Neighborhood", "Cellular_Neighborhood_ID")
            or c.startswith("SpatialLDA_")
            or (c.startswith("Topic_") and c.endswith("_Prob"))
        ]

        master = getattr(state, "master_df", None)
        if isinstance(master, pd.DataFrame) and not master.empty:
            state.master_df = merge_scoped_columns(
                master, updated_df, new_cols, sample_col=sample_col
            )
            if callable(getattr(state, "sync_master_anndata", None)):
                state.sync_master_anndata()

        features = getattr(state, "features_df", None)
        if isinstance(features, pd.DataFrame) and not features.empty:
            state.features_df = merge_scoped_columns(
                features, updated_df, new_cols, sample_col=sample_col
            )
            if callable(getattr(state, "sync_features_anndata", None)):
                state.sync_features_anndata()

        mapped = getattr(state, "current_mapped_df", None)
        if isinstance(mapped, pd.DataFrame) and not mapped.empty:
            state.current_mapped_df = merge_scoped_columns(
                mapped, updated_df, new_cols, sample_col=sample_col
            )

        resolved_dfs = getattr(state, "resolved_dfs", None)
        if isinstance(resolved_dfs, dict):
            for sname, sdf in list(resolved_dfs.items()):
                if isinstance(sdf, pd.DataFrame) and not sdf.empty:
                    resolved_dfs[sname] = merge_scoped_columns(
                        sdf,
                        updated_df,
                        new_cols,
                        sample_col=sample_col,
                        target_sample=str(sname),
                    )

        write_fn = getattr(result, "write_to_anndata", None)
        for adata_attr in ("master_adata", "features_adata", "adata"):
            ad_obj = getattr(state, adata_attr, None)
            if ad_obj is None or not hasattr(ad_obj, "obs"):
                continue
            obs_df = getattr(ad_obj, "obs", None)
            if (
                callable(write_fn)
                and hasattr(ad_obj, "n_obs")
                and int(ad_obj.n_obs) == len(updated_df)
                and (
                    not (
                        sample_col
                        and isinstance(obs_df, pd.DataFrame)
                        and len(obs_df) == len(updated_df)
                        and sample_col in obs_df.columns
                        and sample_col in updated_df.columns
                    )
                    or bool(
                        (
                            obs_df[sample_col].astype(str).to_numpy()
                            == updated_df[sample_col].astype(str).to_numpy()
                        ).all()
                    )
                )
            ):
                try:
                    write_fn(ad_obj)
                except Exception:
                    pass
            elif isinstance(obs_df, pd.DataFrame) and not obs_df.empty:
                merged_obs = merge_scoped_columns(
                    obs_df, updated_df, new_cols, sample_col=sample_col
                )
                if merged_obs is not None:
                    for col in new_cols:
                        if col in merged_obs.columns:
                            ad_obj.obs[col] = merged_obs[col].to_numpy()
        src_ad = getattr(self, "_source_adata", None)
        if callable(write_fn) and src_ad is not None and hasattr(src_ad, "n_obs") and int(src_ad.n_obs) == len(updated_df):
            try:
                write_fn(src_ad)
            except Exception:
                pass

    def _populate_metadata_table(self, result: NeighborhoodResult) -> None:
        comp, _, _, _ = _extract_result_matrices(result, {})
        n_cns = comp.shape[0]
        is_lda = isinstance(result, SpatialLDAResult)
        counts = result.updated_df["Cellular_Neighborhood_ID"].value_counts().to_dict()

        self._table_updating = True
        try:
            self.niche_metadata.clear()
            self.table_meta.setRowCount(n_cns)
            for i in range(n_cns):
                name_str = f"Topic {i}" if is_lda else f"CN {i}"
                hex_color = CN_PALETTE[i % len(CN_PALETTE)]
                self.niche_metadata[i] = {"name": name_str, "color": hex_color}

                id_item = QTableWidgetItem(str(i))
                id_item.setFlags(id_item.flags() & ~Qt.ItemIsEditable)
                id_item.setTextAlignment(Qt.AlignCenter)
                self.table_meta.setItem(i, 0, id_item)

                name_item = QTableWidgetItem(name_str)
                self.table_meta.setItem(i, 1, name_item)

                swatch = QPushButton()
                swatch.setFixedSize(26, 20)
                swatch.setStyleSheet(
                    f"background-color: {hex_color}; border: 1px solid {COLOR_MUTED}; border-radius: 3px;"
                )
                swatch.clicked.connect(lambda _c=False, cid=i: self._pick_cn_color(cid))
                self.table_meta.setCellWidget(i, 2, swatch)

                cnt_item = QTableWidgetItem(str(int(counts.get(i, 0))))
                cnt_item.setFlags(cnt_item.flags() & ~Qt.ItemIsEditable)
                cnt_item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.table_meta.setItem(i, 3, cnt_item)
        finally:
            self._table_updating = False

        self.nicheMetadataChanged.emit(dict(self.niche_metadata))

    def _populate_topic_selector(self, result: NeighborhoodResult) -> None:
        self.combo_overlay_topic.blockSignals(True)
        self.combo_overlay_topic.clear()
        if isinstance(result, SpatialLDAResult):
            k_topics = result.topic_probabilities.shape[1]
            self.combo_overlay_topic.addItems([
                self.niche_metadata.get(k, {}).get("name", f"Topic {k}")
                for k in range(k_topics)
            ])
        elif self.combo_overlay_mode.currentText() != OVERLAY_DISCRETE:
            self.combo_overlay_mode.blockSignals(True)
            self.combo_overlay_mode.setCurrentText(OVERLAY_DISCRETE)
            self.combo_overlay_mode.blockSignals(False)
        self.combo_overlay_topic.blockSignals(False)
        self._sync_parameter_visibility()

    def _pick_cn_color(self, cid: int) -> None:
        current = self.niche_metadata.get(cid, {}).get("color", "#3A6A9A")
        chosen = QColorDialog.getColor(QColor(current), self, f"Pick Color for ID {cid}")
        if chosen.isValid():
            self.set_cn_color(cid, chosen.name())

    def set_cn_color(self, cid: int, hex_color: str) -> None:
        """Programmatically assign a custom hex color to CN/Topic *cid*."""
        if cid not in self.niche_metadata:
            return
        self.niche_metadata[cid]["color"] = hex_color
        btn = self.table_meta.cellWidget(cid, 2)
        if isinstance(btn, QPushButton):
            btn.setStyleSheet(
                f"background-color: {hex_color}; border: 1px solid {COLOR_MUTED}; border-radius: 3px;"
            )
        self._after_metadata_edited()

    def set_cn_name(self, cid: int, name: str) -> None:
        """Programmatically rename CN/Topic *cid*."""
        clean = name.strip()
        if not clean or cid not in self.niche_metadata:
            return
        self._table_updating = True
        try:
            item = self.table_meta.item(cid, 1)
            if item is not None:
                item.setText(clean)
        finally:
            self._table_updating = False
        self.niche_metadata[cid]["name"] = clean
        if self.last_result is not None:
            rename_cellular_neighborhood_result(self.last_result, {int(cid): clean})
        self._after_metadata_edited()

    def _on_table_item_changed(self, item: QTableWidgetItem) -> None:
        if self._table_updating or item.column() != 1:
            return
        cid = item.row()
        new_name = item.text().strip()
        if new_name and cid in self.niche_metadata:
            self.niche_metadata[cid]["name"] = new_name
            if self.last_result is not None:
                rename_cellular_neighborhood_result(self.last_result, {int(cid): new_name})
            self._after_metadata_edited()

    def _after_metadata_edited(self) -> None:
        self.nicheMetadataChanged.emit(dict(self.niche_metadata))
        if self.last_result is not None:
            self._propagate_results_to_ctx(self.last_result)
            self._populate_topic_selector(self.last_result)
            self._render_compact_preview(self.last_result)
            self.render_canvas_overlay()
            self.neighborhoodsUpdated.emit(
                self.last_result.updated_df, dict(self.niche_metadata)
            )
            if self.popup_dialog is not None and self.popup_dialog.isVisible():
                self.popup_dialog.update_result(
                    self.last_result,
                    niche_metadata=self.niche_metadata,
                    phenotype_colors=self.phenotype_colors,
                    ctx=self.ctx,
                )
        else:
            self._refresh_discrete_label_colormaps()
        self._refresh_canvas_legend_if_present()

    def _on_overlay_mode_changed(self, _mode: str) -> None:
        self._sync_parameter_visibility()
        self.render_canvas_overlay()

    def _render_compact_preview(self, result: NeighborhoodResult) -> None:
        self.figure.clear()
        self.figure.patch.set_facecolor(COLOR_WELL_BG)
        ax = self.figure.add_subplot(111)
        ax.set_facecolor(COLOR_WELL_BG)

        comp, _, cn_names, cell_types = _extract_result_matrices(result, self.niche_metadata)
        if comp.size == 0 or not cell_types:
            ax.text(0.5, 0.5, "No composition data.", ha="center", va="center", color="#999")
            self.canvas.draw_idle()
            return

        self._refresh_phenotype_colors()
        ctx_colors = resolve_ctx_celltype_colors(self.ctx, cell_types)
        n_cns = comp.shape[0]
        bottom = np.zeros(n_cns, dtype=np.float64)
        x = np.arange(n_cns)
        cmap = plt.colormaps.get_cmap("tab20")

        for idx, ct in enumerate(cell_types):
            vals = comp[:, idx]
            color = (
                ctx_colors.get(ct)
                or self.phenotype_colors.get(ct)
                or self.phenotype_colors.get(ct.lower())
                or DEFAULT_CELLTYPE_PALETTE[idx % len(DEFAULT_CELLTYPE_PALETTE)]
                or cmap(idx % 20)
            )
            ax.bar(
                x,
                vals,
                bottom=bottom,
                label=ct,
                color=color,
                edgecolor="#111111",
                linewidth=0.4,
            )
            bottom += vals

        ax.set_xticks(x)
        ax.set_xticklabels(cn_names, rotation=25, ha="right", color="#E0E0E0", fontsize=8)
        ax.tick_params(axis="y", colors="#E0E0E0", labelsize=8)
        ax.set_ylim(0.0, 1.05)
        ax.set_ylabel("Proportion", color="#E0E0E0", fontsize=9)
        ax.legend(
            bbox_to_anchor=(1.02, 1.0),
            loc="upper left",
            fontsize=7,
            facecolor="#1f232b",
            edgecolor="#3c4352",
            labelcolor="white",
        )
        for spine in ax.spines.values():
            spine.set_color("#4A5162")

        try:
            self.figure.tight_layout()
        except Exception:
            pass
        self.canvas.draw_idle()

    def _build_discrete_label_colormap(self, all_cids: Sequence[int]) -> Any:
        """Build DirectLabelColormap (or color dict fallback) mapping ``cid + 1 -> RGBA``."""
        color_dict: Dict[Any, List[float]] = {
            None: [0.0, 0.0, 0.0, 0.0],
            0: [0.0, 0.0, 0.0, 0.0],
        }
        for cid in all_cids:
            if cid < 0:
                continue
            cinfo = self.niche_metadata.get(int(cid), {})
            hex_c = cinfo.get("color", CN_PALETTE[int(cid) % len(CN_PALETTE)])
            try:
                rgb = list(mcolors.to_rgb(hex_c))
            except Exception:
                rgb = [0.6, 0.6, 0.6]
            alpha = 0.0 if int(cid) in self._hidden_cn_ids else 1.0
            color_dict[int(cid) + 1] = [float(rgb[0]), float(rgb[1]), float(rgb[2]), alpha]
        if DirectLabelColormap is not None:
            return DirectLabelColormap(color_dict=color_dict)
        return color_dict

    def _build_visible_niche_colors(self) -> Dict[str, str]:
        """Return ordered ``{cn_name: hex_color}`` mapping for visible cellular neighborhoods."""
        return {
            str(self.niche_metadata[cid].get("name", f"CN {cid}")): str(
                self.niche_metadata[cid].get("color", CN_PALETTE[int(cid) % len(CN_PALETTE)])
            )
            for cid in sorted(self.niche_metadata)
            if cid not in self._hidden_cn_ids
        }

    def _refresh_canvas_legend_if_present(self) -> None:
        cw = getattr(self.ctx, "control_widget", None) if self.ctx is not None else None
        cl = getattr(cw, "canvas_legend", None) if cw is not None else None
        if cl is not None and callable(getattr(cl, "refresh", None)):
            try:
                cl.refresh()
            except Exception:
                pass

    def _continuous_legend_hex(self, mode: str, topic_idx: int = 0) -> str:
        if mode == OVERLAY_TOPIC_PROB:
            raw = str(self.niche_metadata.get(topic_idx, {}).get("color", "#21918C") or "").strip()
            if raw and raw.lower() != "#000000":
                return raw
            return "#21918C"
        return "#B73779"

    def _build_discrete_voronoi_rgba(
        self,
        cn_ids: Sequence[int],
        *,
        visible_alpha: float = 0.72,
    ) -> np.ndarray:
        out = np.zeros((len(cn_ids), 4), dtype=np.float32)
        for i, raw_cid in enumerate(cn_ids):
            cid = int(raw_cid)
            cinfo = self.niche_metadata.get(cid, {})
            hex_c = cinfo.get(
                "color",
                CN_PALETTE[cid % len(CN_PALETTE)] if cid >= 0 else "#666666",
            )
            try:
                r, g, b = mcolors.to_rgb(hex_c)
            except Exception:
                r, g, b = 0.6, 0.6, 0.6
            alpha = 0.0 if (cid >= 0 and cid in self._hidden_cn_ids) else float(visible_alpha)
            out[i] = (float(r), float(g), float(b), alpha)
        return out

    def _refresh_discrete_label_colormaps(self) -> None:
        viewer = getattr(self.ctx, "viewer", None) if self.ctx is not None else None
        if viewer is None:
            return
        all_cids = sorted(self.niche_metadata.keys())
        new_cmap = self._build_discrete_label_colormap(all_cids)
        niche_colors = self._build_visible_niche_colors()
        for lyr in getattr(viewer, "layers", []):
            meta = getattr(lyr, "metadata", None)
            if (
                isinstance(meta, dict)
                and meta.get("iris_neighborhood_overlay")
                and meta.get("overlay_mode") == OVERLAY_DISCRETE
            ):
                prev_sync = getattr(lyr, "_iris_prop_syncing", False)
                lyr._iris_prop_syncing = True
                try:
                    meta["niche_colors"] = dict(niche_colors)
                    if niche_colors:
                        meta["legend_color"] = next(iter(niche_colors.values()))
                    else:
                        meta.pop("legend_color", None)
                    if meta.get("iris_neighborhood_voronoi") and "cell_cn_ids" in meta:
                        try:
                            lyr.face_color = self._build_discrete_voronoi_rgba(meta["cell_cn_ids"])
                        except Exception:
                            pass
                    elif meta.get("iris_neighborhood_points") and "cell_cn_ids" in meta:
                        try:
                            lyr.face_color = self._build_discrete_voronoi_rgba(
                                meta["cell_cn_ids"], visible_alpha=0.92
                            )
                        except Exception:
                            pass
                    elif (
                        meta.get("iris_neighborhood_voronoi_raster")
                        and "seed_cn_ids" in meta
                        and DirectLabelColormap is not None
                    ):
                        rgba = self._build_discrete_voronoi_rgba(meta["seed_cn_ids"])
                        lyr.colormap = DirectLabelColormap(
                            color_dict={
                                0: np.zeros(4, dtype=np.float32),
                                None: np.zeros(4, dtype=np.float32),
                                **{idx + 1: rgba[idx] for idx in range(len(rgba))},
                            }
                        )
                    elif (
                        hasattr(lyr, "colormap")
                        and DirectLabelColormap is not None
                        and not hasattr(lyr, "contrast_limits")
                    ):
                        lyr.colormap = new_cmap
                    elif hasattr(lyr, "color"):
                        lyr.color = new_cmap
                finally:
                    lyr._iris_prop_syncing = prev_sync
        self._refresh_canvas_legend_if_present()

    @staticmethod
    def _resolve_row_layer_type(layer: Any) -> str:
        """Infer legend row layer_type dynamically from a Napari overlay layer."""
        if layer is None:
            return "labels"
        tname = type(layer).__name__.lower()
        if "shapes" in tname or hasattr(layer, "shape_type"):
            return "shapes"
        if "points" in tname or (
            hasattr(layer, "size")
            and hasattr(layer, "face_color")
            and not hasattr(layer, "shape_type")
        ):
            return "points"
        if "labels" in tname or hasattr(layer, "contour") or hasattr(layer, "selected_label"):
            return "labels"
        return "image"

    def _register_cn_legend_rows(self, created_layers: Sequence[Any]) -> None:
        legend_w = getattr(self.ctx, "legend_widget", None) if self.ctx is not None else None
        if legend_w is None or not hasattr(legend_w, "add_cn_row"):
            return
        ref_lyr = created_layers[0] if created_layers else None
        row_layer_type = self._resolve_row_layer_type(ref_lyr)
        layers_list = list(created_layers)
        try:
            sig_params = inspect.signature(legend_w.add_cn_row).parameters
            supports_cn_id = "cn_id" in sig_params
            supports_layers = "layers" in sig_params
        except Exception:
            supports_cn_id = True
            supports_layers = True

        self._syncing_legend = True
        try:
            for cid in sorted(self.niche_metadata.keys()):
                cinfo = self.niche_metadata[cid]
                cname = cinfo.get("name", f"CN {cid}")
                hex_c = cinfo.get("color", CN_PALETTE[int(cid) % len(CN_PALETTE)])
                kwargs: Dict[str, Any] = {"layer_type": row_layer_type}
                if supports_layers:
                    kwargs["layers"] = layers_list
                if supports_cn_id:
                    kwargs["cn_id"] = int(cid)
                try:
                    legend_w.add_cn_row(ref_lyr, cname, hex_c, **kwargs)
                except TypeError:
                    fallback_kw: Dict[str, Any] = {"layer_type": row_layer_type}
                    if supports_layers:
                        fallback_kw["layers"] = layers_list
                    legend_w.add_cn_row(ref_lyr, cname, hex_c, **fallback_kw)
                for row in getattr(legend_w, "cn_rows", []):
                    if getattr(row, "_cn_id", None) == int(cid) or getattr(row, "name", "") == cname:
                        try:
                            row._cn_id = int(cid)
                        except Exception:
                            pass
                        row.set_checked_silent(cid not in self._hidden_cn_ids)
                        if not getattr(row, "_iris_cn_wired", False):
                            row.colorChanged.connect(
                                lambda _n, new_hex, c=int(cid): self._on_legend_cn_color(c, new_hex)
                            )
                            row.visibilityChanged.connect(
                                lambda _n, vis, c=int(cid): self._on_legend_cn_vis(c, vis)
                            )
                            row._iris_cn_wired = True
            if hasattr(legend_w, "cn_group"):
                legend_w.cn_group.show()
        finally:
            self._syncing_legend = False

    def _on_legend_cn_color(self, cid: int, hex_color: str) -> None:
        if self._syncing_legend:
            return
        self.set_cn_color(cid, hex_color)

    def _on_legend_cn_vis(self, cid: int, visible: bool) -> None:
        if self._syncing_legend:
            return
        if visible:
            self._hidden_cn_ids.discard(int(cid))
        else:
            self._hidden_cn_ids.add(int(cid))
        self._refresh_discrete_label_colormaps()

    @staticmethod
    def _extract_label_rgba_from_layer(
        layer: Any,
        cid: int,
    ) -> Optional[Tuple[float, float, float, float]]:
        """Read updated RGBA color for CN *cid* (label pixel value ``cid + 1``)."""
        label_val = int(cid) + 1
        raw_val: Any = None
        cmap = getattr(layer, "colormap", None)
        if cmap is not None:
            color_dict = getattr(cmap, "color_dict", None)
            if isinstance(color_dict, dict) and label_val in color_dict:
                raw_val = color_dict[label_val]
            elif callable(getattr(cmap, "map", None)):
                try:
                    mapped = cmap.map(label_val)
                    arr = np.asarray(mapped, dtype=np.float64)
                    if arr.ndim == 2 and arr.shape[1] >= 4:
                        raw_val = arr[0]
                    elif arr.ndim == 1 and arr.size >= 4:
                        raw_val = arr
                except Exception:
                    raw_val = None
        if raw_val is None:
            c_attr = getattr(layer, "color", None)
            if isinstance(c_attr, dict) and label_val in c_attr:
                raw_val = c_attr[label_val]
            elif callable(getattr(c_attr, "map", None)):
                try:
                    mapped = c_attr.map(label_val)
                    arr = np.asarray(mapped, dtype=np.float64)
                    if arr.ndim == 2 and arr.shape[1] >= 4:
                        raw_val = arr[0]
                    elif arr.ndim == 1 and arr.size >= 4:
                        raw_val = arr
                except Exception:
                    raw_val = None
        if raw_val is None:
            return None
        try:
            rgba = mcolors.to_rgba(raw_val)
            return (float(rgba[0]), float(rgba[1]), float(rgba[2]), float(rgba[3]))
        except Exception:
            return None

    def _update_table_swatch_silent(self, cid: int, hex_color: str) -> None:
        """Update the CN metadata table color button without rebuilding canvas layers."""
        target_row = cid if 0 <= cid < self.table_meta.rowCount() else -1
        for r_idx in range(self.table_meta.rowCount()):
            id_item = self.table_meta.item(r_idx, 0)
            if id_item is not None and id_item.text().strip() == str(cid):
                target_row = r_idx
                break
        if target_row < 0:
            return
        btn = self.table_meta.cellWidget(target_row, 2)
        if isinstance(btn, QPushButton):
            btn.setStyleSheet(
                f"background-color: {hex_color}; border: 1px solid {COLOR_MUTED}; border-radius: 3px;"
            )

    def _on_cn_labels_colormap_changed(self, source_layer: Any) -> None:
        """Sync Napari CN Labels colormap/color edits back to metadata, legend, and siblings."""
        if (
            self._syncing_cn_props
            or self._syncing_legend
            or getattr(source_layer, "_iris_prop_syncing", False)
        ):
            return
        meta_src = getattr(source_layer, "metadata", None)
        if not (
            isinstance(meta_src, dict)
            and meta_src.get("iris_neighborhood_overlay")
            and meta_src.get("overlay_mode") == OVERLAY_DISCRETE
            and not meta_src.get("iris_neighborhood_voronoi_raster")
        ):
            return

        self._syncing_cn_props = True
        self._syncing_legend = True
        try:
            legend_w = getattr(self.ctx, "legend_widget", None) if self.ctx is not None else None
            updated_any = False
            for cid in sorted(self.niche_metadata.keys()):
                rgba = self._extract_label_rgba_from_layer(source_layer, cid)
                if rgba is None or float(rgba[3]) <= 0.01:
                    continue
                new_hex = mcolors.to_hex(rgba[:3])
                self.niche_metadata[cid]["color"] = new_hex
                self._update_table_swatch_silent(cid, new_hex)
                cname = str(self.niche_metadata[cid].get("name", f"CN {cid}"))
                if legend_w is not None:
                    for row in getattr(legend_w, "cn_rows", []):
                        if (
                            getattr(row, "_cn_id", None) == int(cid)
                            or getattr(row, "name", "") == cname
                        ):
                            if callable(getattr(row, "update_swatch_display", None)):
                                row.update_swatch_display(new_hex)
                            elif hasattr(row, "swatch"):
                                row.hex_color = new_hex
                                row.swatch.setStyleSheet(
                                    f"background-color: {new_hex}; "
                                    "border: 1px solid #C8D0DC; border-radius: 3px;"
                                )
                updated_any = True

            niche_colors = self._build_visible_niche_colors()
            meta_src["niche_colors"] = dict(niche_colors)
            if niche_colors:
                meta_src["legend_color"] = next(iter(niche_colors.values()))
            else:
                meta_src.pop("legend_color", None)

            viewer = getattr(self.ctx, "viewer", None) if self.ctx is not None else None
            if viewer is not None:
                all_cids = sorted(self.niche_metadata.keys())
                src_cmap = getattr(source_layer, "colormap", None)
                src_color = getattr(source_layer, "color", None)
                for lyr in getattr(viewer, "layers", []):
                    if lyr is source_layer:
                        continue
                    l_meta = getattr(lyr, "metadata", None)
                    if not (
                        isinstance(l_meta, dict)
                        and l_meta.get("iris_neighborhood_overlay")
                        and l_meta.get("overlay_mode") == OVERLAY_DISCRETE
                    ):
                        continue
                    prev_sync = getattr(lyr, "_iris_prop_syncing", False)
                    lyr._iris_prop_syncing = True
                    try:
                        l_meta["niche_colors"] = dict(niche_colors)
                        if niche_colors:
                            l_meta["legend_color"] = next(iter(niche_colors.values()))
                        else:
                            l_meta.pop("legend_color", None)
                        if l_meta.get("iris_neighborhood_voronoi") and "cell_cn_ids" in l_meta:
                            lyr.face_color = self._build_discrete_voronoi_rgba(
                                l_meta["cell_cn_ids"]
                            )
                        elif l_meta.get("iris_neighborhood_points") and "cell_cn_ids" in l_meta:
                            lyr.face_color = self._build_discrete_voronoi_rgba(
                                l_meta["cell_cn_ids"], visible_alpha=0.92
                            )
                        elif (
                            l_meta.get("iris_neighborhood_voronoi_raster")
                            and "seed_cn_ids" in l_meta
                            and DirectLabelColormap is not None
                        ):
                            r_rgba = self._build_discrete_voronoi_rgba(l_meta["seed_cn_ids"])
                            lyr.colormap = DirectLabelColormap(
                                color_dict={
                                    0: np.zeros(4, dtype=np.float32),
                                    None: np.zeros(4, dtype=np.float32),
                                    **{idx + 1: r_rgba[idx] for idx in range(len(r_rgba))},
                                }
                            )
                        elif hasattr(lyr, "contour") or hasattr(lyr, "selected_label"):
                            if src_cmap is not None and hasattr(lyr, "colormap"):
                                lyr.colormap = src_cmap
                            elif src_color is not None and hasattr(lyr, "color"):
                                lyr.color = src_color
                            elif hasattr(lyr, "colormap") and DirectLabelColormap is not None:
                                lyr.colormap = self._build_discrete_label_colormap(all_cids)
                    except Exception:
                        pass
                    finally:
                        lyr._iris_prop_syncing = prev_sync

            if updated_any:
                self.nicheMetadataChanged.emit(dict(self.niche_metadata))
            self._refresh_canvas_legend_if_present()
        finally:
            self._syncing_cn_props = False
            self._syncing_legend = False

    def _on_cn_layer_prop_changed(self, source_layer: Any, prop_name: str) -> None:
        """Sync opacity, contour, blending, colormap, and contrast limits across sibling CN layers."""
        if self._syncing_cn_props or getattr(source_layer, "_iris_prop_syncing", False):
            return
        meta_src = getattr(source_layer, "metadata", None)
        if not (isinstance(meta_src, dict) and meta_src.get("iris_neighborhood_overlay")):
            return
        viewer = getattr(self.ctx, "viewer", None) if self.ctx is not None else None
        if viewer is None:
            return

        self._syncing_cn_props = True
        try:
            src_mode = meta_src.get("overlay_mode")
            src_base = meta_src.get("base_name")
            is_discrete_src = src_mode == OVERLAY_DISCRETE
            src_row_type = self._resolve_row_layer_type(source_layer)

            if prop_name == "colormap" and not is_discrete_src and hasattr(source_layer, "contrast_limits"):
                cmap = getattr(source_layer, "colormap", None)
                if cmap is not None:
                    raw_colors = getattr(cmap, "colors", None)
                    if raw_colors is not None and _NapariColormap is not None:
                        arr = np.asarray(raw_colors, dtype=np.float32)
                        if (
                            meta_src.get("scalar_mask")
                            and arr.ndim == 2
                            and len(arr) >= 2
                            and arr.shape[1] == 4
                            and float(arr[0, 3]) > 0.01
                        ):
                            fixed = arr.copy()
                            fixed[0] = [0.0, 0.0, 0.0, 0.0]
                            cmap = _NapariColormap(
                                fixed, name=str(getattr(cmap, "name", "custom"))
                            )
                            prev_s = getattr(source_layer, "_iris_prop_syncing", False)
                            source_layer._iris_prop_syncing = True
                            try:
                                source_layer.colormap = cmap
                            finally:
                                source_layer._iris_prop_syncing = prev_s
                    new_hex: Optional[str] = None
                    try:
                        if raw_colors is not None and len(raw_colors) >= 2:
                            idx_rep = min(len(raw_colors) - 1, max(1, int(0.8 * (len(raw_colors) - 1))))
                            new_hex = mcolors.to_hex(raw_colors[idx_rep][:3])
                        elif callable(getattr(cmap, "map", None)):
                            new_hex = mcolors.to_hex(np.asarray(cmap.map([0.8]))[0][:3])
                    except Exception:
                        new_hex = None
                    if new_hex:
                        meta_src["legend_color"] = new_hex
                        legend_w = (
                            getattr(self.ctx, "legend_widget", None)
                            if self.ctx is not None
                            else None
                        )
                        if legend_w is not None and src_base:
                            for row in getattr(legend_w, "cn_rows", []):
                                if getattr(row, "name", "") == str(src_base):
                                    if callable(getattr(row, "update_swatch_display", None)):
                                        row.update_swatch_display(new_hex)
                    if getattr(cmap, "name", None):
                        cmap_n = str(getattr(cmap, "name"))
                        meta_src["cmap_name"] = cmap_n
                        meta_src["cmap"] = cmap_n

            if prop_name == "contrast_limits" and hasattr(source_layer, "contrast_limits"):
                try:
                    cl = tuple(float(v) for v in source_layer.contrast_limits)
                    if len(cl) == 2:
                        meta_src["vmin"] = cl[0]
                        meta_src["vmax"] = cl[1]
                except Exception:
                    pass

            for lyr in getattr(viewer, "layers", []):
                if lyr is source_layer:
                    continue
                l_meta = getattr(lyr, "metadata", None)
                if not (
                    isinstance(l_meta, dict)
                    and l_meta.get("iris_neighborhood_overlay")
                    and l_meta.get("overlay_mode") == src_mode
                ):
                    continue
                if not is_discrete_src and src_base and l_meta.get("base_name") != src_base:
                    continue
                if prop_name in ("contour", "contrast_limits", "size", "symbol", "edge_width", "edge_color"):
                    if self._resolve_row_layer_type(lyr) != src_row_type:
                        continue
                if not hasattr(lyr, prop_name):
                    continue
                if prop_name == "colormap" and hasattr(lyr, "contour") != hasattr(source_layer, "contour"):
                    continue

                prev_sync = getattr(lyr, "_iris_prop_syncing", False)
                lyr._iris_prop_syncing = True
                try:
                    setattr(lyr, prop_name, getattr(source_layer, prop_name))
                    if prop_name == "colormap":
                        if "legend_color" in meta_src:
                            l_meta["legend_color"] = meta_src["legend_color"]
                        if "cmap_name" in meta_src:
                            l_meta["cmap_name"] = meta_src["cmap_name"]
                            l_meta["cmap"] = meta_src["cmap_name"]
                    elif prop_name == "contrast_limits" and "vmin" in meta_src and "vmax" in meta_src:
                        l_meta["vmin"] = meta_src["vmin"]
                        l_meta["vmax"] = meta_src["vmax"]
                except Exception:
                    pass
                finally:
                    lyr._iris_prop_syncing = prev_sync

            self._refresh_canvas_legend_if_present()
        finally:
            self._syncing_cn_props = False

    def _bind_cn_layer_property_sync(self, lyr: Any) -> None:
        """Bind two-way Napari Layer Controls event listeners on CN/LDA overlays."""
        if lyr is None or getattr(lyr, "_iris_cn_prop_sync_bound", False):
            return
        events = getattr(lyr, "events", None)
        if events is None:
            return
        lyr._iris_cn_prop_sync_bound = True

        meta = getattr(lyr, "metadata", None)
        is_discrete = isinstance(meta, dict) and meta.get("overlay_mode") == OVERLAY_DISCRETE
        is_labels = (
            "labels" in type(lyr).__name__.lower()
            or hasattr(lyr, "contour")
            or hasattr(lyr, "selected_label")
        )
        if is_labels and is_discrete:
            for ev_name in ("colormap", "color"):
                ev = getattr(events, ev_name, None)
                if ev is not None and callable(getattr(ev, "connect", None)):
                    try:
                        ev.connect(
                            lambda _ev=None, l_ref=lyr: self._on_cn_labels_colormap_changed(l_ref)
                        )
                    except Exception:
                        pass
        else:
            ev = getattr(events, "colormap", None)
            if ev is not None and callable(getattr(ev, "connect", None)):
                try:
                    ev.connect(
                        lambda _ev=None, l_ref=lyr: self._on_cn_layer_prop_changed(
                            l_ref, "colormap"
                        )
                    )
                except Exception:
                    pass

        for prop_name in (
            "opacity",
            "blending",
            "contour",
            "contrast_limits",
            "edge_width",
            "edge_color",
            "size",
            "symbol",
        ):
            ev = getattr(events, prop_name, None)
            if ev is not None and callable(getattr(ev, "connect", None)):
                try:
                    ev.connect(
                        lambda _ev=None, l_ref=lyr, p=prop_name: self._on_cn_layer_prop_changed(
                            l_ref, p
                        )
                    )
                except Exception:
                    pass

    def _register_overlay_layer(
        self,
        layer: Any,
        sample_name: Optional[str],
        legend_name: Optional[str] = None,
    ) -> None:
        if self.ctx is None or layer is None:
            return
        state = getattr(self.ctx, "state", None)
        if state is not None and sample_name and isinstance(
            getattr(state, "sample_layers_map", None), dict
        ):
            smap = state.sample_layers_map
            if sample_name in smap and layer not in smap[sample_name]:
                smap[sample_name].append(layer)
        ms_svc = getattr(self.ctx, "multi_sample_svc", None)
        if ms_svc is not None and callable(getattr(ms_svc, "_register_layer", None)):
            key = legend_name or getattr(layer, "name", "")
            desired_cmap = getattr(layer, "colormap", None)
            desired_clims = getattr(layer, "contrast_limits", None)
            prev_sync = getattr(layer, "_iris_prop_syncing", False)
            layer._iris_prop_syncing = True
            try:
                if state is not None and isinstance(
                    getattr(state, "persistent_settings", None), dict
                ):
                    pset = state.persistent_settings.get(key)
                    if isinstance(pset, dict):
                        if hasattr(layer, "contour") or hasattr(layer, "selected_label"):
                            pset.pop("colormap", None)
                            pset.pop("color", None)
                        elif desired_cmap is not None:
                            pset["colormap"] = desired_cmap
                ms_svc._register_layer(layer, key)
                if desired_cmap is not None and hasattr(layer, "colormap"):
                    if getattr(layer, "colormap", None) is not desired_cmap:
                        try:
                            layer.colormap = desired_cmap
                        except Exception:
                            pass
                if desired_clims is not None and hasattr(layer, "contrast_limits"):
                    try:
                        layer.contrast_limits = desired_clims
                    except Exception:
                        pass
            finally:
                layer._iris_prop_syncing = prev_sync

    def clear_canvas_overlays(self) -> int:
        """Clear Neighborhood mask, Voronoi, and point overlays from Napari."""
        return clear_canvas_overlays(self.ctx, "neighborhoods")

    def render_canvas_overlay(self) -> List[Any]:
        """Render CN Labels, clipped Voronoi polygons, or Centroid Points onto ``ctx.viewer``."""
        viewer = getattr(self.ctx, "viewer", None) if self.ctx is not None else None
        if viewer is None or not hasattr(viewer, "layers") or self.last_result is None:
            return []

        legend_w = getattr(self.ctx, "legend_widget", None)
        self.clear_canvas_overlays()

        df = self.last_result.updated_df
        if df.empty:
            return []

        if not self._user_selected_geometry:
            self._auto_select_render_geometry()

        mode = self.combo_overlay_mode.currentText()
        raw_geom = (
            self.combo_render_geometry.currentText()
            if hasattr(self, "combo_render_geometry")
            else select_best_available_geometry(
                self.ctx, df, scoped_samples=self._scoped_samples
            )
        )
        geom_mode = normalize_render_geometry(
            raw_geom,
            ctx=self.ctx,
            df=df,
            scoped_samples=self._scoped_samples,
        )
        sample_col = self._effective_sample_col(df)
        canvas_ctx = resolve_spatial_canvas_context(
            self.ctx,
            "neighborhoods",
            df=df,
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
        eff_scale = float(canvas_ctx.scale_val)

        bounds_translations: Dict[str, Tuple[float, float]] = {}
        for lyr in viewer.layers:
            lname = str(getattr(lyr, "name", "") or "")
            if lname.startswith("Bounds - "):
                bsname = lname[len("Bounds - ") :].strip()
                _, tr = _layer_scale_and_translate(lyr, default_scale=eff_scale)
                bounds_translations[bsname] = tr
                norm_bs = normalize_sample_key(bsname)
                if norm_bs and norm_bs not in bounds_translations:
                    bounds_translations[norm_bs] = tr

        def _find_sample_translation(sname: str) -> Optional[Tuple[float, float]]:
            if sname in bounds_translations:
                return bounds_translations[sname]
            norm_s = normalize_sample_key(sname)
            if norm_s in bounds_translations:
                return bounds_translations[norm_s]
            tr = canvas_ctx.translation_for(sname)
            if abs(tr[0]) > 1e-9 or abs(tr[1]) > 1e-9:
                return tr
            return None

        def _slice_sample_df(sname: str, total_candidates: int) -> pd.DataFrame:
            if sample_col is not None and sample_col in df.columns:
                s_series = df[sample_col].where(df[sample_col].notna(), "").astype(str)
                if sname in set(s_series):
                    return df[s_series == sname]
                norm_s = normalize_sample_key(sname)
                if norm_s:
                    return df[s_series.map(normalize_sample_key) == norm_s]
                return df.iloc[0:0]
            if total_candidates == 1:
                return df
            return df.iloc[0:0]

        created_layers: List[Any] = []
        target_samples = list(canvas_ctx.active_samples)
        if not target_samples:
            if sample_col is not None and sample_col in df.columns:
                target_samples = list(dict.fromkeys(df[sample_col].astype(str).tolist()))
            else:
                target_samples = [COL_SAMPLE]

        niche_colors = self._build_visible_niche_colors()

        if geom_mode != GEOMETRY_CENTROID:
            can_render_mask = hasattr(viewer, "add_labels") or hasattr(viewer, "add_image")
            voronoi_samples: List[str] = []

            for sname in target_samples:
                sub_df = _slice_sample_df(sname, len(target_samples))
                if sub_df.empty:
                    continue

                if geom_mode == GEOMETRY_VORONOI:
                    voronoi_samples.append(sname)
                    continue

                mask_2d = (
                    resolve_sample_nuclear_mask(
                        self.ctx, sname, total_candidates=len(target_samples)
                    )
                    if can_render_mask
                    else None
                )
                obj_ids = (
                    resolve_cell_mask_ids(mask_2d, sub_df)
                    if mask_2d is not None
                    else np.zeros(len(sub_df), dtype=np.int64)
                )
                valid_mask = obj_ids > 0

                if not (mask_2d is not None and np.any(valid_mask)):
                    continue

                translation = _find_sample_translation(sname)
                if mode == OVERLAY_DISCRETE:
                    cn_ids = (
                        pd.to_numeric(sub_df["Cellular_Neighborhood_ID"], errors="coerce")
                        .fillna(-1)
                        .to_numpy(dtype=np.int64)
                    )
                    assign_mask = valid_mask & (cn_ids >= 0)
                    if not np.any(assign_mask):
                        continue

                    max_mask_id = int(mask_2d.max()) if mask_2d.size > 0 else 0
                    max_obj_id = int(obj_ids[assign_mask].max())
                    lut_len = max(max_mask_id, max_obj_id) + 1
                    if lut_len < 5_000_000:
                        lut = np.zeros(lut_len, dtype=np.int32)
                        lut[obj_ids[assign_mask]] = cn_ids[assign_mask].astype(np.int32) + 1
                        safe_mask = np.where((mask_2d > 0) & (mask_2d < lut_len), mask_2d, 0)
                        cn_label_img = lut[safe_mask]
                    else:
                        cn_label_img = np.zeros(mask_2d.shape, dtype=np.int32)
                        for cid in sorted(np.unique(cn_ids[assign_mask]).tolist()):
                            target_objs = obj_ids[assign_mask & (cn_ids == cid)]
                            if target_objs.size > 0:
                                cn_label_img[np.isin(mask_2d, target_objs)] = int(cid) + 1

                    if not np.any(cn_label_img > 0):
                        continue

                    all_cids = sorted(
                        set(self.niche_metadata.keys())
                        | {int(c) for c in np.unique(cn_ids[assign_mask]).tolist()}
                    )
                    label_cmap = self._build_discrete_label_colormap(all_cids)
                    disc_meta: Dict[str, Any] = {
                        "iris_neighborhood_overlay": True,
                        "overlay_mode": mode,
                        "sample_name": sname,
                        "base_name": "Cellular Neighborhoods",
                        "layer_type": "niche",
                        "analyzer_tab": "neighborhoods",
                        "niche_colors": dict(niche_colors),
                    }
                    if niche_colors:
                        disc_meta["legend_color"] = next(iter(niche_colors.values()))

                    if hasattr(viewer, "add_labels"):
                        lbl_kwargs: Dict[str, Any] = {
                            "name": f"CN Labels - {sname}",
                            "opacity": 0.65,
                            "visible": True,
                            "scale": (eff_scale, eff_scale),
                            "metadata": disc_meta,
                        }
                        if DirectLabelColormap is not None:
                            lbl_kwargs["colormap"] = label_cmap
                        else:
                            lbl_kwargs["color"] = label_cmap
                        lyr = viewer.add_labels(cn_label_img, **lbl_kwargs)
                        try:
                            lyr.contour = 0
                        except Exception:
                            pass
                    else:
                        lyr = viewer.add_image(
                            cn_label_img,
                            name=f"CN Labels - {sname}",
                            opacity=0.65,
                            blending="translucent",
                            scale=(eff_scale, eff_scale),
                            metadata=disc_meta,
                        )
                    if translation is not None:
                        lyr.translate = translation
                    created_layers.append(lyr)
                    self._register_overlay_layer(lyr, sname, "Cellular Neighborhoods")
                    self._bind_cn_layer_property_sync(lyr)
                else:
                    if mode == OVERLAY_TOPIC_PROB:
                        t_idx = max(0, self.combo_overlay_topic.currentIndex())
                        col_name = f"Topic_{t_idx}_Prob"
                        if col_name not in sub_df.columns:
                            continue
                        scores = pd.to_numeric(
                            sub_df[col_name], errors="coerce"
                        ).fillna(0.0).to_numpy(dtype=np.float32)
                        cmap_name = "viridis"
                        clean_title = f"Topic {t_idx} Probability [0-1]"
                        layer_label = f"Topic {t_idx} Probability [{sname}]"
                        leg_hex = self._continuous_legend_hex(mode, t_idx)
                    else:
                        if "SpatialLDA_Entropy" not in sub_df.columns:
                            continue
                        scores = pd.to_numeric(
                            sub_df["SpatialLDA_Entropy"], errors="coerce"
                        ).fillna(0.0).to_numpy(dtype=np.float32)
                        cmap_name = "magma"
                        clean_title = "Transition Zone Entropy [0-1]"
                        layer_label = f"Transition Zone Entropy [{sname}]"
                        leg_hex = self._continuous_legend_hex(mode)

                    lyr = render_scalar_values_on_mask(
                        viewer,
                        mask_2d,
                        obj_ids,
                        scores,
                        name=layer_label,
                        cmap_name=cmap_name,
                        vmin=0.0,
                        vmax=1.0,
                        opacity=0.75,
                        scale=(eff_scale, eff_scale),
                        translate=translation or (0.0, 0.0),
                        metadata={
                            "iris_neighborhood_overlay": True,
                            "overlay_mode": mode,
                            "sample_name": sname,
                            "base_name": clean_title,
                            "layer_type": "niche",
                            "analyzer_tab": "neighborhoods",
                            "legend_color": leg_hex,
                            "_iris_overlay": True,
                            "_iris_colorbar_spec": {
                                "title": clean_title,
                                "vmin": 0.0,
                                "vmax": 1.0,
                                "cmap": cmap_name,
                            },
                        },
                    )
                    if lyr is not None:
                        created_layers.append(lyr)
                        self._register_overlay_layer(lyr, sname, clean_title)
                        self._bind_cn_layer_property_sync(lyr)

            if voronoi_samples:
                if hasattr(viewer, "add_shapes"):
                    vor_layers = self._render_voronoi_neighborhood_overlays(
                        viewer,
                        df,
                        sample_col,
                        voronoi_samples,
                        mode,
                        canvas_ctx,
                    )
                    created_layers.extend(vor_layers)

            if mode == OVERLAY_DISCRETE and created_layers:
                self._register_cn_legend_rows(created_layers)
            elif created_layers and legend_w is not None and hasattr(legend_w, "add_cn_row"):
                t_idx = (
                    max(0, self.combo_overlay_topic.currentIndex())
                    if mode == OVERLAY_TOPIC_PROB
                    else 0
                )
                clean_title = (
                    f"Topic {t_idx} Probability [0-1]"
                    if mode == OVERLAY_TOPIC_PROB
                    else "Transition Zone Entropy [0-1]"
                )
                first_meta = getattr(created_layers[0], "metadata", None)
                leg_c = (
                    str(first_meta.get("legend_color") or "")
                    if isinstance(first_meta, dict)
                    else ""
                ) or self._continuous_legend_hex(mode, t_idx)
                row_layer_type = self._resolve_row_layer_type(created_layers[0])
                legend_w.add_cn_row(
                    created_layers[0],
                    clean_title,
                    leg_c,
                    layer_type=row_layer_type,
                    layers=created_layers,
                )
                for row in getattr(legend_w, "cn_rows", []):
                    if getattr(row, "name", "") == clean_title and not getattr(
                        row, "_iris_cont_wired", False
                    ):
                        row.visibilityChanged.connect(
                            lambda _n, _v: self._refresh_canvas_legend_if_present()
                        )
                        row._iris_cont_wired = True
                if hasattr(legend_w, "cn_group"):
                    legend_w.cn_group.show()

        if (
            geom_mode == GEOMETRY_CENTROID
            and hasattr(viewer, "add_points")
            and {COL_X, COL_Y}.issubset(df.columns)
        ):
            pts_layers = self._render_centroid_neighborhood_overlays(
                viewer,
                df,
                sample_col,
                mode,
                eff_scale,
                bounds_translations,
                _find_sample_translation,
                niche_colors,
                legend_w,
                target_samples=target_samples,
                canvas_ctx=canvas_ctx,
                slice_sample_df=_slice_sample_df,
            )
            created_layers.extend(pts_layers)

        if created_layers:
            _refresh_outer_contours_if_present(self.ctx)
            self._refresh_canvas_legend_if_present()
        elif geom_mode == GEOMETRY_MASK:
            self.lbl_status.setText(
                "No nuclear segmentation mask available for selected sample(s)."
            )
        return created_layers

    def _render_centroid_neighborhood_overlays(
        self,
        viewer: Any,
        df: pd.DataFrame,
        sample_col: Optional[str],
        mode: str,
        eff_scale: float,
        bounds_translations: Dict[str, Tuple[float, float]],
        find_sample_translation: Any,
        niche_colors: Dict[str, str],
        legend_w: Any,
        *,
        target_samples: Optional[Sequence[str]] = None,
        canvas_ctx: Optional[Any] = None,
        slice_sample_df: Optional[Any] = None,
    ) -> List[Any]:
        """Render per-sample CN or Spatial-LDA Centroid Points aligned to canvas transforms."""
        has_sample_col = bool(sample_col is not None and sample_col in df.columns)
        if target_samples is not None:
            resolved_samples = list(target_samples)
        elif canvas_ctx is not None and getattr(canvas_ctx, "active_samples", None):
            resolved_samples = list(canvas_ctx.active_samples)
        elif has_sample_col and sample_col is not None:
            resolved_samples = list(dict.fromkeys(df[sample_col].astype(str).tolist()))
        else:
            resolved_samples = [COL_SAMPLE]

        if not resolved_samples:
            return []

        def _default_slice(sname: str, total_candidates: int) -> pd.DataFrame:
            if has_sample_col and sample_col is not None:
                s_series = df[sample_col].where(df[sample_col].notna(), "").astype(str)
                if sname in set(s_series):
                    return df[s_series == sname]
                norm_s = normalize_sample_key(sname)
                if norm_s:
                    return df[s_series.map(normalize_sample_key) == norm_s]
                return df.iloc[0:0]
            if total_candidates == 1:
                return df
            return df.iloc[0:0]

        slicer = slice_sample_df if callable(slice_sample_df) else _default_slice

        cont_col = ""
        cont_cmap: Any = None
        cont_cmap_name = "viridis"
        cont_title = ""
        cont_hex = "#21918C"
        if mode != OVERLAY_DISCRETE:
            if mode == OVERLAY_TOPIC_PROB:
                t_idx = max(0, self.combo_overlay_topic.currentIndex())
                cont_col = f"Topic_{t_idx}_Prob"
                if cont_col not in df.columns:
                    return []
                cont_cmap_name = "viridis"
                cont_cmap = plt.colormaps.get_cmap(cont_cmap_name)
                cont_title = f"Topic {t_idx} Probability [0-1]"
                cont_hex = self._continuous_legend_hex(mode, t_idx)
            else:
                cont_col = "SpatialLDA_Entropy"
                if cont_col not in df.columns:
                    return []
                cont_cmap_name = "magma"
                cont_cmap = plt.colormaps.get_cmap(cont_cmap_name)
                cont_title = "Transition Zone Entropy [0-1]"
                cont_hex = self._continuous_legend_hex(mode)

        multi = len(resolved_samples) > 1
        created: List[Any] = []
        n_candidates = len(resolved_samples)
        for sname in resolved_samples:
            sub_df = slicer(sname, n_candidates)
            if sub_df.empty:
                continue
            xs = pd.to_numeric(sub_df[COL_X], errors="coerce").to_numpy(dtype=np.float64)
            ys = pd.to_numeric(sub_df[COL_Y], errors="coerce").to_numpy(dtype=np.float64)
            valid_xy = np.isfinite(xs) & np.isfinite(ys)
            if not np.any(valid_xy):
                continue
            coords_yx = np.column_stack([ys[valid_xy], xs[valid_xy]])
            sub_valid = sub_df.iloc[np.flatnonzero(valid_xy)]

            reg_sample = (
                sname
                if (has_sample_col or (canvas_ctx is not None and n_candidates == 1))
                else None
            )
            tr: Optional[Tuple[float, float]] = None
            if callable(find_sample_translation):
                tr = find_sample_translation(reg_sample or sname)
            if tr is None and canvas_ctx is not None:
                tr = canvas_ctx.translation_for(reg_sample or sname)
            if tr is None:
                tr = (0.0, 0.0)

            if mode == OVERLAY_DISCRETE:
                cn_ids = (
                    pd.to_numeric(sub_valid["Cellular_Neighborhood_ID"], errors="coerce")
                    .fillna(-1)
                    .to_numpy(dtype=np.int64)
                )
                rgba = self._build_discrete_voronoi_rgba(cn_ids, visible_alpha=0.92)
                base_name = "CN Centroids"
                layer_name = f"CN Centroids - {sname}" if multi else "CN Overlay - Discrete"
                lyr = viewer.add_points(
                    coords_yx,
                    face_color=rgba,
                    size=8.0,
                    name=layer_name,
                    scale=(eff_scale, eff_scale),
                    translate=tr,
                )
                register_spatial_overlay_layer(
                    self.ctx,
                    lyr,
                    sample_name=reg_sample,
                    tab_key="neighborhoods",
                    base_name=base_name,
                    legend_color=next(iter(niche_colors.values()), None),
                    layer_type="points",
                    extra_metadata={
                        "iris_neighborhood_overlay": True,
                        "iris_neighborhood_points": True,
                        "layer_type": "centroids",
                        "overlay_mode": mode,
                        "cell_cn_ids": cn_ids.tolist(),
                        "niche_colors": dict(niche_colors),
                    },
                )
                self._register_overlay_layer(lyr, reg_sample, base_name)
                self._bind_cn_layer_property_sync(lyr)
                created.append(lyr)
            else:
                vals = (
                    pd.to_numeric(sub_valid[cont_col], errors="coerce")
                    .fillna(0.0)
                    .to_numpy(dtype=np.float64)
                )
                clipped = np.clip(vals, 0.0, 1.0)
                rgba = cont_cmap(clipped)
                if mode == OVERLAY_TOPIC_PROB:
                    t_idx = max(0, self.combo_overlay_topic.currentIndex())
                    layer_name = f"Topic {t_idx} Centroids - {sname}" if multi else cont_title
                else:
                    layer_name = (
                        f"Transition Entropy Centroids - {sname}" if multi else cont_title
                    )
                lyr = viewer.add_points(
                    coords_yx,
                    face_color=rgba,
                    size=8.0,
                    name=layer_name,
                    scale=(eff_scale, eff_scale),
                    translate=tr,
                )
                register_spatial_overlay_layer(
                    self.ctx,
                    lyr,
                    sample_name=reg_sample,
                    tab_key="neighborhoods",
                    base_name=cont_title,
                    legend_color=cont_hex,
                    layer_type="points",
                    extra_metadata={
                        "iris_neighborhood_overlay": True,
                        "iris_neighborhood_points": True,
                        "layer_type": "centroids",
                        "overlay_mode": mode,
                        "scalar_values": clipped.tolist(),
                        "vmin": 0.0,
                        "vmax": 1.0,
                        "cmap_name": cont_cmap_name,
                        "_iris_overlay": True,
                        "_iris_colorbar_spec": {
                            "title": cont_title,
                            "vmin": 0.0,
                            "vmax": 1.0,
                            "cmap": cont_cmap_name,
                        },
                    },
                )
                self._register_overlay_layer(lyr, reg_sample, cont_title)
                self._bind_cn_layer_property_sync(lyr)
                created.append(lyr)

        if created:
            if mode == OVERLAY_DISCRETE:
                self._register_cn_legend_rows(created)
            elif legend_w is not None and hasattr(legend_w, "add_cn_row"):
                legend_w.add_cn_row(
                    created[0],
                    cont_title,
                    cont_hex,
                    layer_type="points",
                    layers=created,
                )
                for row in getattr(legend_w, "cn_rows", []):
                    if getattr(row, "name", "") == cont_title and not getattr(
                        row, "_iris_cont_wired", False
                    ):
                        row.visibilityChanged.connect(
                            lambda _n, _v: self._refresh_canvas_legend_if_present()
                        )
                        row._iris_cont_wired = True
                if hasattr(legend_w, "cn_group"):
                    legend_w.cn_group.show()
        return created

    def _render_voronoi_neighborhood_overlays(
        self,
        viewer: Any,
        df: pd.DataFrame,
        sample_col: Optional[str],
        voronoi_samples: Sequence[str],
        mode: str,
        canvas_ctx: Any,
    ) -> List[Any]:
        """Compute clipped Voronoi cells (or EDT raster above 15k cells) and paint CN/LDA onto Napari."""
        has_sample_col = bool(sample_col is not None and sample_col in df.columns)
        if has_sample_col and sample_col is not None:
            target_exact = set(voronoi_samples)
            target_norm = {
                normalize_sample_key(s) for s in voronoi_samples if normalize_sample_key(s)
            }
            s_series = (
                df[sample_col]
                .where(df[sample_col].notna(), "")
                .astype(str)
                .str.strip()
            )
            mask = s_series.isin(target_exact) | s_series.map(normalize_sample_key).isin(target_norm)
            vor_df = df.loc[mask].reset_index(drop=True)
        elif len(voronoi_samples) <= 1:
            vor_df = df.reset_index(drop=True)
        else:
            vor_df = df.iloc[0:0]

        if vor_df.empty:
            return []

        s_col = sample_col if (sample_col is not None and sample_col in vor_df.columns) else COL_SAMPLE
        eff_scale = float(canvas_ctx.scale_val)
        radius_px = self._get_voronoi_radius_px()
        vor_radius_arg = (
            radius_px * eff_scale if canvas_ctx.calibrated else radius_px
        )

        raster_fn = getattr(_graph_mod, "build_bounded_voronoi_raster", None)
        raster_threshold = int(getattr(_graph_mod, "VORONOI_RASTER_THRESHOLD", 15_000))
        if (
            callable(raster_fn)
            and len(vor_df) > raster_threshold
            and hasattr(viewer, "add_labels")
        ):
            from iris_analyzer.density import rasterize_roi_polygons_to_mask

            try:
                from napari.utils.colormaps import DirectLabelColormap as _DirectLabelColormap
            except ImportError:
                _DirectLabelColormap = None

            if s_col in vor_df.columns:
                s_vals = vor_df[s_col].where(vor_df[s_col].notna(), "Sample_0").astype(str)
                s_slices: Dict[str, np.ndarray] = {
                    sn: np.flatnonzero(s_vals.to_numpy() == sn)
                    for sn in dict.fromkeys(s_vals.tolist())
                }
            else:
                s_slices = {
                    (voronoi_samples[0] if voronoi_samples else "Sample_0"): np.arange(
                        len(vor_df), dtype=np.int64
                    )
                }

            niche_colors = self._build_visible_niche_colors()
            created_raster: List[Any] = []
            multi = len(s_slices) > 1
            for s_name, idx_arr in s_slices.items():
                sub_df = vor_df.iloc[idx_arr]
                if sub_df.empty:
                    continue
                xs = pd.to_numeric(sub_df[COL_X], errors="coerce").to_numpy(dtype=np.float64)
                ys = pd.to_numeric(sub_df[COL_Y], errors="coerce").to_numpy(dtype=np.float64)
                fin = np.isfinite(xs) & np.isfinite(ys)
                if not np.any(fin):
                    continue
                coords_yx = np.column_stack([ys[fin], xs[fin]])
                seed_ids = np.arange(1, len(coords_yx) + 1, dtype=np.int32)
                reg_sample = (
                    s_name
                    if has_sample_col
                    else (voronoi_samples[0] if len(voronoi_samples) == 1 else None)
                )
                shape_hw = canvas_ctx.image_shape_for(reg_sample or s_name)
                if shape_hw is None:
                    shape_hw = (
                        max(64, int(np.ceil(float(np.max(coords_yx[:, 0])) + radius_px + 4.0))),
                        max(64, int(np.ceil(float(np.max(coords_yx[:, 1])) + radius_px + 4.0))),
                    )

                clip_ctx = canvas_ctx.clip_polygons_for(reg_sample or s_name)
                excl_ctx = (
                    canvas_ctx.exclusion_polygons_for(reg_sample or s_name)
                    if hasattr(canvas_ctx, "exclusion_polygons_for")
                    else None
                )
                roi_mask = None
                excl_mask = None
                if (clip_ctx or excl_ctx) and int(shape_hw[0]) * int(shape_hw[1]) <= 64_000_000:
                    incl_list = [np.asarray(p, dtype=np.float64) for p in (clip_ctx or ())]
                    excl_list = [np.asarray(p, dtype=np.float64) for p in (excl_ctx or ())]
                    if incl_list:
                        roi_mask = (
                            rasterize_roi_polygons_to_mask(
                                shape_hw, incl_list, excl_list or None
                            )
                            > 0
                        )
                    elif excl_list:
                        excl_mask = rasterize_roi_polygons_to_mask(shape_hw, excl_list, None) > 0

                labels_grid, r_scale_yx, r_trans_yx = raster_fn(
                    coords_yx,
                    seed_ids,
                    shape_hw,
                    float(radius_px),
                    roi_mask=roi_mask,
                    exclusion_mask=excl_mask,
                )

                if mode == OVERLAY_DISCRETE:
                    cn_fin = (
                        pd.to_numeric(sub_df["Cellular_Neighborhood_ID"], errors="coerce")
                        .fillna(-1)
                        .to_numpy(dtype=np.int64)[fin]
                    )
                    rgba = self._build_discrete_voronoi_rgba(cn_fin.tolist())
                    base_name = "CN Voronoi"
                    layer_name = f"CN Voronoi - {s_name}" if multi else "CN Voronoi"
                    leg_hex = next(iter(niche_colors.values()), None)
                    extra_meta: Dict[str, Any] = {
                        "iris_neighborhood_overlay": True,
                        "iris_neighborhood_voronoi_raster": True,
                        "overlay_mode": mode,
                        "niche_colors": dict(niche_colors),
                        "seed_cn_ids": cn_fin.tolist(),
                    }
                else:
                    if mode == OVERLAY_TOPIC_PROB:
                        t_idx = max(0, self.combo_overlay_topic.currentIndex())
                        col_name = f"Topic_{t_idx}_Prob"
                        cmap_name = "viridis"
                        base_name = f"Topic {t_idx} Probability [0-1]"
                        layer_name = f"Topic {t_idx} Voronoi - {s_name}" if multi else base_name
                        leg_hex = self._continuous_legend_hex(mode, t_idx)
                    else:
                        col_name = "SpatialLDA_Entropy"
                        cmap_name = "magma"
                        base_name = "Transition Zone Entropy [0-1]"
                        layer_name = (
                            f"Transition Entropy Voronoi - {s_name}" if multi else base_name
                        )
                        leg_hex = self._continuous_legend_hex(mode)
                    if col_name not in sub_df.columns:
                        continue
                    scores_fin = np.clip(
                        pd.to_numeric(sub_df[col_name], errors="coerce")
                        .fillna(0.0)
                        .to_numpy(dtype=np.float64)[fin],
                        0.0,
                        1.0,
                    )
                    rgba = map_values_to_rgba(
                        scores_fin,
                        cmap_name=cmap_name,
                        vmin=0.0,
                        vmax=1.0,
                        alpha=0.75,
                    )
                    extra_meta = {
                        "iris_neighborhood_overlay": True,
                        "iris_neighborhood_voronoi_raster": True,
                        "overlay_mode": mode,
                        "vmin": 0.0,
                        "vmax": 1.0,
                        "cmap_name": cmap_name,
                        "_iris_overlay": True,
                        "_iris_colorbar_spec": {
                            "title": base_name,
                            "vmin": 0.0,
                            "vmax": 1.0,
                            "cmap": cmap_name,
                        },
                    }

                color_dict: Dict[Any, Any] = {
                    0: (0.0, 0.0, 0.0, 0.0),
                    None: (0.0, 0.0, 0.0, 0.0),
                }
                for sid, col_rgba in zip(seed_ids.tolist(), rgba):
                    color_dict[int(sid)] = tuple(float(x) for x in col_rgba)

                trans = canvas_ctx.translation_for(reg_sample or s_name)
                total_scale = (eff_scale * float(r_scale_yx[0]), eff_scale * float(r_scale_yx[1]))
                total_trans = (
                    trans[0] + eff_scale * float(r_trans_yx[0]),
                    trans[1] + eff_scale * float(r_trans_yx[1]),
                )
                lbl_kwargs: Dict[str, Any] = {
                    "name": layer_name,
                    "opacity": 0.78,
                    "scale": total_scale,
                    "translate": total_trans,
                }
                if _DirectLabelColormap is not None:
                    lbl_kwargs["colormap"] = _DirectLabelColormap(color_dict=color_dict)
                else:
                    lbl_kwargs["color"] = color_dict
                lyr = viewer.add_labels(labels_grid, **lbl_kwargs)
                register_spatial_overlay_layer(
                    self.ctx,
                    lyr,
                    sample_name=reg_sample,
                    tab_key="neighborhoods",
                    base_name=base_name,
                    legend_color=leg_hex,
                    layer_type="labels",
                    extra_metadata=extra_meta,
                )
                self._register_overlay_layer(lyr, reg_sample, base_name)
                self._bind_cn_layer_property_sync(lyr)
                created_raster.append(lyr)

            return created_raster

        vor = compute_clipped_voronoi_cells(
            vor_df,
            sample_col=s_col,
            x_col=COL_X,
            y_col=COL_Y,
            pixel_size_um=eff_scale,
            calibrated=bool(canvas_ctx.calibrated),
            max_cell_radius_um=vor_radius_arg,
            clip_polygons_yx_by_sample=canvas_ctx.clip_polygons_yx_by_sample or None,
            image_shapes_by_sample=canvas_ctx.image_shapes_by_sample or None,
            exclusion_polygons_yx_by_sample=canvas_ctx.exclusion_polygons_yx_by_sample or None,
        )

        niche_colors = self._build_visible_niche_colors()
        created: List[Any] = []
        multi = len(vor.sample_slices) > 1
        for s_name, idx_arr in vor.sample_slices.items():
            valid_idx = [
                int(i)
                for i in idx_arr
                if vor.polygons_yx[int(i)] is not None and len(vor.polygons_yx[int(i)]) >= 3
            ]
            if not valid_idx:
                continue
            polys = [vor.polygons_yx[i] for i in valid_idx]
            reg_sample = (
                s_name
                if has_sample_col
                else (voronoi_samples[0] if len(voronoi_samples) == 1 else None)
            )
            trans = canvas_ctx.translation_for(reg_sample or s_name)

            if mode == OVERLAY_DISCRETE:
                cn_all = (
                    pd.to_numeric(vor_df["Cellular_Neighborhood_ID"], errors="coerce")
                    .fillna(-1)
                    .to_numpy(dtype=np.int64)
                )
                cn_valid = [int(cn_all[i]) for i in valid_idx]
                rgba = self._build_discrete_voronoi_rgba(cn_valid)
                base_name = "CN Voronoi"
                layer_name = f"CN Voronoi - {s_name}" if multi else "CN Voronoi"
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
                    sample_name=reg_sample,
                    tab_key="neighborhoods",
                    base_name=base_name,
                    legend_color=next(iter(niche_colors.values()), None),
                    layer_type="shapes",
                    extra_metadata={
                        "iris_neighborhood_overlay": True,
                        "iris_neighborhood_voronoi": True,
                        "overlay_mode": mode,
                        "cell_cn_ids": cn_valid,
                        "niche_colors": dict(niche_colors),
                    },
                )
                self._register_overlay_layer(lyr, reg_sample, base_name)
                self._bind_cn_layer_property_sync(lyr)
                created.append(lyr)
            else:
                if mode == OVERLAY_TOPIC_PROB:
                    t_idx = max(0, self.combo_overlay_topic.currentIndex())
                    col_name = f"Topic_{t_idx}_Prob"
                    if col_name not in vor_df.columns:
                        continue
                    cmap_name = "viridis"
                    base_name = f"Topic {t_idx} Probability [0-1]"
                    layer_name = f"Topic {t_idx} Voronoi - {s_name}" if multi else base_name
                    leg_hex = self._continuous_legend_hex(mode, t_idx)
                else:
                    col_name = "SpatialLDA_Entropy"
                    if col_name not in vor_df.columns:
                        continue
                    cmap_name = "magma"
                    base_name = "Transition Zone Entropy [0-1]"
                    layer_name = (
                        f"Transition Entropy Voronoi - {s_name}" if multi else base_name
                    )
                    leg_hex = self._continuous_legend_hex(mode)

                scores_all = (
                    pd.to_numeric(vor_df[col_name], errors="coerce")
                    .fillna(0.0)
                    .to_numpy(dtype=np.float64)
                )
                scores_valid = np.clip(scores_all[valid_idx], 0.0, 1.0)
                rgba = map_values_to_rgba(
                    scores_valid,
                    cmap_name=cmap_name,
                    vmin=0.0,
                    vmax=1.0,
                    alpha=0.75,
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
                    sample_name=reg_sample,
                    tab_key="neighborhoods",
                    base_name=base_name,
                    legend_color=leg_hex,
                    layer_type="shapes",
                    extra_metadata={
                        "iris_neighborhood_overlay": True,
                        "iris_neighborhood_voronoi": True,
                        "overlay_mode": mode,
                        "scalar_values": scores_valid.tolist(),
                        "vmin": 0.0,
                        "vmax": 1.0,
                        "cmap_name": cmap_name,
                        "_iris_overlay": True,
                        "_iris_colorbar_spec": {
                            "title": base_name,
                            "vmin": 0.0,
                            "vmax": 1.0,
                            "cmap": cmap_name,
                        },
                    },
                )
                self._register_overlay_layer(lyr, reg_sample, base_name)
                self._bind_cn_layer_property_sync(lyr)
                created.append(lyr)

        return created

    def _on_canvas_double_click(self, _event: Any) -> None:
        """Open Figure Studio on canvas double-click without returning a Qt value."""
        self.open_popup_window()

    def open_popup_window(self) -> Optional[CellularNeighborhoodStudioDialog]:
        """Open or focus the 5-tab Cellular Neighborhoods Figure Studio dialog."""
        if self.last_result is None:
            if self.df is not None and not self.df.empty:
                self.extract_neighborhoods(sync=True)
            else:
                QMessageBox.information(
                    self,
                    "No Neighborhood Data",
                    "Load single-cell data and extract neighborhoods first.",
                )
                return None
        if self.last_result is None:
            return None

        self._refresh_phenotype_colors()
        if self.popup_dialog is None:
            self.popup_dialog = CellularNeighborhoodStudioDialog(
                self.last_result,
                niche_metadata=self.niche_metadata,
                phenotype_colors=self.phenotype_colors,
                ctx=self.ctx,
                parent=self.window(),
            )
        else:
            self.popup_dialog.update_result(
                self.last_result,
                niche_metadata=self.niche_metadata,
                phenotype_colors=self.phenotype_colors,
                ctx=self.ctx,
            )

        configure_dark_comboboxes(self.popup_dialog)
        self.popup_dialog.show()
        self.popup_dialog.raise_()
        self.popup_dialog.activateWindow()
        return self.popup_dialog

    def closeEvent(self, event: Any) -> None:
        """Close pop-up Studio dialog and release figure resources."""
        if self.popup_dialog is not None:
            self.popup_dialog.close()
        self.figure.clear()
        super().closeEvent(event)

    def export_ui_state(self) -> Dict[str, Any]:
        """Export Cellular Neighborhoods algorithm parameters, overlay settings, and CN metadata."""
        return {
            "method": self.combo_method.currentText(),
            "mw_mode": self.combo_mw_mode.currentText(),
            "mw_k": int(self.spin_mw_k.value()),
            "mw_radius": float(self.spin_mw_radius.value()),
            "mw_cluster": self.combo_mw_cluster.currentText(),
            "mw_niches": int(self.spin_mw_niches.value()),
            "mw_resolution": float(self.spin_mw_resolution.value()),
            "mw_include_self": bool(self.chk_mw_include_self.isChecked()),
            "mw_coordination": bool(self.chk_mw_coordination.isChecked()),
            "lda_topics": int(self.spin_lda_topics.value()),
            "lda_penalty": float(self.spin_lda_penalty.value()),
            "lda_window": self.combo_lda_window.currentText(),
            "lda_radius": float(self.spin_lda_radius.value()),
            "lda_k": int(self.spin_lda_k.value()),
            "lda_iters": int(self.spin_lda_iters.value()),
            "cozi_window": self.combo_cozi_window.currentText(),
            "cozi_k": int(self.spin_cozi_k.value()),
            "cozi_radius": float(self.spin_cozi_radius.value()),
            "cozi_cluster": self.combo_cozi_cluster.currentText(),
            "cozi_niches": int(self.spin_cozi_niches.value()),
            "cozi_resolution": float(self.spin_cozi_resolution.value()),
            "coord_method": self.combo_coord_method.currentText(),
            "overlay_mode": self.combo_overlay_mode.currentText(),
            "render_geometry": self.combo_render_geometry.currentText(),
            "user_selected_geometry": bool(self._user_selected_geometry),
            "voronoi_radius": float(self.spin_voronoi_radius.value()),
            "overlay_topic": self.combo_overlay_topic.currentText(),
            "niche_metadata": {
                str(int(k)): {"name": str(v.get("name", f"CN {k}")), "color": str(v.get("color", ""))}
                for k, v in (self.niche_metadata or {}).items()
                if isinstance(v, dict)
            },
            "hidden_cn_ids": [int(x) for x in sorted(self._hidden_cn_ids)],
        }

    def apply_ui_state(self, cfg: Dict[str, Any]) -> None:
        """Restore Cellular Neighborhoods algorithm parameters, overlay settings, and CN metadata."""
        if not isinstance(cfg, dict):
            return
        if "method" in cfg and cfg["method"]:
            self.set_method(str(cfg["method"]))

        for key, combo in (
            ("mw_mode", self.combo_mw_mode),
            ("mw_cluster", self.combo_mw_cluster),
            ("lda_window", self.combo_lda_window),
            ("cozi_window", self.combo_cozi_window),
            ("cozi_cluster", self.combo_cozi_cluster),
        ):
            if key in cfg and cfg[key]:
                combo.blockSignals(True)
                combo.setCurrentText(str(cfg[key]))
                combo.blockSignals(False)

        if "coord_method" in cfg and self.combo_coord_method.findText(str(cfg["coord_method"])) >= 0:
            self.combo_coord_method.blockSignals(True)
            self.combo_coord_method.setCurrentText(str(cfg["coord_method"]))
            self.combo_coord_method.blockSignals(False)

        for key, spin, cast_fn in (
            ("mw_k", self.spin_mw_k, int),
            ("mw_radius", self.spin_mw_radius, float),
            ("mw_niches", self.spin_mw_niches, int),
            ("mw_resolution", self.spin_mw_resolution, float),
            ("lda_topics", self.spin_lda_topics, int),
            ("lda_penalty", self.spin_lda_penalty, float),
            ("lda_radius", self.spin_lda_radius, float),
            ("lda_k", self.spin_lda_k, int),
            ("lda_iters", self.spin_lda_iters, int),
            ("cozi_k", self.spin_cozi_k, int),
            ("cozi_radius", self.spin_cozi_radius, float),
            ("cozi_niches", self.spin_cozi_niches, int),
            ("cozi_resolution", self.spin_cozi_resolution, float),
            ("voronoi_radius", self.spin_voronoi_radius, float),
        ):
            if key in cfg and cfg[key] is not None:
                spin.blockSignals(True)
                spin.setValue(cast_fn(cfg[key]))
                spin.blockSignals(False)

        if "mw_include_self" in cfg:
            self.chk_mw_include_self.setChecked(bool(cfg["mw_include_self"]))
        if "mw_coordination" in cfg:
            self.chk_mw_coordination.blockSignals(True)
            self.chk_mw_coordination.setChecked(bool(cfg["mw_coordination"]))
            self.chk_mw_coordination.blockSignals(False)

        if "overlay_mode" in cfg and self.combo_overlay_mode.findText(str(cfg["overlay_mode"])) >= 0:
            self.combo_overlay_mode.blockSignals(True)
            self.combo_overlay_mode.setCurrentText(str(cfg["overlay_mode"]))
            self.combo_overlay_mode.blockSignals(False)

        if "user_selected_geometry" in cfg:
            self._user_selected_geometry = bool(cfg["user_selected_geometry"])
        if "render_geometry" in cfg and cfg["render_geometry"]:
            if self._user_selected_geometry:
                self.combo_render_geometry.blockSignals(True)
                self.combo_render_geometry.setCurrentText(str(cfg["render_geometry"]))
                self.combo_render_geometry.blockSignals(False)
            else:
                self._auto_select_render_geometry()

        if "overlay_topic" in cfg and cfg["overlay_topic"]:
            t_str = str(cfg["overlay_topic"])
            if self.combo_overlay_topic.findText(t_str) >= 0:
                self.combo_overlay_topic.blockSignals(True)
                self.combo_overlay_topic.setCurrentText(t_str)
                self.combo_overlay_topic.blockSignals(False)

        if isinstance(cfg.get("hidden_cn_ids"), list):
            self._hidden_cn_ids = {int(x) for x in cfg["hidden_cn_ids"]}

        nm_cfg = cfg.get("niche_metadata")
        if isinstance(nm_cfg, dict) and nm_cfg:
            for k_str, v_dict in nm_cfg.items():
                if not isinstance(v_dict, dict):
                    continue
                cid = int(k_str)
                self.niche_metadata[cid] = {
                    "name": str(v_dict.get("name", f"CN {cid}")),
                    "color": str(v_dict.get("color", CN_PALETTE[cid % len(CN_PALETTE)])),
                }

        self._sync_parameter_visibility()


__all__ = [
    "CN_PALETTE",
    "COORD_METHOD_CHOICES",
    "COORD_METHOD_CLASSICAL",
    "COORD_METHOD_COZI",
    "CellularNeighborhoodStudioDialog",
    "CellularNeighborhoodsWidget",
    "METHOD_COZI_NEP",
    "METHOD_MOVING_WINDOW",
    "METHOD_SPATIAL_LDA",
    "OVERLAY_DISCRETE",
    "OVERLAY_ENTROPY",
    "OVERLAY_TOPIC_PROB",
    "RENDER_GEOMETRY_CHOICES",
]
