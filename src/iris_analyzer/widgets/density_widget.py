"""IRIS Cell Density Dock Widget and Figure Studio Dialog.

- Tissue area modes: Auto Concave Hull, Viewer Boundary & QC Mask, Auto Intensity Mask, and Custom/JSON ROIs
- Multi-sample TMA world-space ROI offset and scale synchronization
- Shared phenotype color resolution from Viewer state, ColorService, and Legend
- Multi-tab Figure Studio with sample overview, cell-type distribution, heatmap, and summary tables
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib.axes
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QTableWidget,
    QVBoxLayout,
    QWidget,
)
from scipy.ndimage import binary_fill_holes
from skimage import measure

import iris_analyzer.density as _density_engine
from iris_analyzer.density import (
    DensityResult,
    ROISpec,
    build_shapely_region,
    compute_cell_density,
    generate_concave_hull_polygon,
    generate_intensity_tissue_polygons,
)
from iris_common.logging import iris_log
from iris_common.schema import COL_SAMPLE, ensure_canonical_dataframe, find_sample_column
from iris_common.widgets.publication_studio import (
    THEME_PRESETS,
    PlotStyleConfig,
    TabbedPublicationStudioDialog,
    apply_plot_style,
    populate_table_widget,
    resolve_category_colors,
)
from iris_common.widgets.sample_scope import SCOPE_ACTIVE, SCOPE_ALL, SCOPE_SELECTED
from iris_common.widgets.theme import (
    BUTTON_CTA,
    POPOUT_BUTTON_STYLE,
    SHARED_DARK_THEME,
    configure_independent_window,
    create_section_card,
    style_section_header,
)

_SAMPLE_EXT_RE = re.compile(r"(?:\.ome)?\.tiff?$", re.IGNORECASE)
_SAMPLE_ROLE_RE = re.compile(r"(?:_image|_mask)$", re.IGNORECASE)

AREA_MODE_CHOICES: Tuple[str, ...] = (
    "Auto Concave Hull",
    "Viewer Boundary & QC Mask",
    "Auto Intensity Mask",
    "Custom Drawn / JSON ROIs",
)

CALIBRATED_UNIT_CHOICES: Tuple[Tuple[str, str], ...] = (
    ("cells/mm²", "mm2"),
    ("cells/10^4 µm²", "1e4_um2"),
    ("cells/µm²", "um2"),
)

UNCALIBRATED_UNIT_CHOICES: Tuple[Tuple[str, str], ...] = (
    ("cells/10^6 px²", "1e6_px2"),
    ("cells/10^4 px²", "1e4_px2"),
    ("cells/px²", "px2"),
)

DENSITY_UNIT_CHOICES: Tuple[Tuple[str, str], ...] = CALIBRATED_UNIT_CHOICES


def normalize_sample_key(value: object) -> str:
    """Strip whitespace, TIFF extensions, and ``_image``/``_mask`` suffixes."""
    if value is None:
        return ""
    text = str(value).strip()
    text = _SAMPLE_EXT_RE.sub("", text)
    text = _SAMPLE_ROLE_RE.sub("", text)
    return text


def resolve_scoped_samples(
    df: Optional[pd.DataFrame],
    scoped_samples: Sequence[str] = (),
    ctx: Any = None,
) -> List[str]:
    """Resolve active sample IDs from scoped DataFrame, scope bar selection, or context."""
    if df is not None and not df.empty:
        s_col = find_sample_column(df) or COL_SAMPLE
        if s_col in df.columns:
            vals = [
                str(v).strip()
                for v in df[s_col].dropna().unique().tolist()
                if str(v).strip()
            ]
            if vals:
                return vals
    if df is not None and df.empty:
        return [str(s).strip() for s in scoped_samples if str(s).strip()]
    if scoped_samples:
        return [str(s).strip() for s in scoped_samples if str(s).strip()]

    state = getattr(ctx, "state", None) if ctx is not None else None
    if state is not None:
        layers_map = getattr(state, "sample_layers_map", None)
        if isinstance(layers_map, dict) and len(layers_map) > 1:
            return [str(k).strip() for k in layers_map.keys() if str(k).strip()]
        cur = getattr(state, "current_sample_name", None)
        if cur and str(cur).strip():
            return [str(cur).strip()]
        if isinstance(layers_map, dict) and len(layers_map) == 1:
            return [str(k).strip() for k in layers_map.keys() if str(k).strip()]
    return []


def filter_rois_for_samples(
    rois: Sequence[ROISpec],
    active_samples: Sequence[str],
) -> List[ROISpec]:
    """Filter *rois* to entries matching *active_samples* or generic ``sample=None``."""
    if not rois:
        return []
    if not active_samples:
        return list(rois)
    exact = {str(s).strip() for s in active_samples if str(s).strip()}
    norm = {normalize_sample_key(s) for s in active_samples if normalize_sample_key(s)}
    filtered: List[ROISpec] = []
    for roi in rois:
        if roi.sample is None or not str(roi.sample).strip():
            filtered.append(roi)
            continue
        raw = str(roi.sample).strip()
        if raw in exact or normalize_sample_key(raw) in norm:
            filtered.append(roi)
    return filtered


def _safe_to_hex(color_val: Any) -> Optional[str]:
    """Convert any valid color specification into a normalized hex string."""
    if color_val is None or isinstance(color_val, bool):
        return None
    if isinstance(color_val, str):
        clean = color_val.strip()
        if not clean or clean.lower() == "transparent":
            return None
        try:
            if mcolors.is_color_like(clean):
                return mcolors.to_hex(clean)
        except (ValueError, TypeError):
            return None
        return None
    try:
        if mcolors.is_color_like(color_val):
            return mcolors.to_hex(color_val)
    except (ValueError, TypeError):
        return None
    return None


def resolve_ctx_celltype_colors(
    ctx: Any,
    categories: Optional[Sequence[str]] = None,
) -> Dict[str, str]:
    """Resolve custom cell-type hex colors from legend_widget, color_svc, and state.

    - Reads ``ctx.legend_widget.ref_ct_rows``, ``ctx.color_svc``, and ``ctx.state.celltype_colors``
    - Returns ``{category: hex_color}`` for matched entries when *categories* is provided
    """
    if ctx is None:
        return {}

    lookup: Dict[str, str] = {}

    def _store(name: object, color_val: Any) -> None:
        clean = str(name or "").strip()
        hex_c = _safe_to_hex(color_val)
        if clean and hex_c:
            lookup[clean] = hex_c
            lookup[clean.lower()] = hex_c

    legend_w = getattr(ctx, "legend_widget", None)
    if legend_w is not None:
        for row in getattr(legend_w, "ref_ct_rows", []) or ():
            r_name = str(getattr(row, "name", "")).split(" [")[0].strip()
            _store(r_name, getattr(row, "hex_color", None))

    color_svc = getattr(ctx, "color_svc", None)
    if color_svc is not None:
        svc_map = getattr(color_svc, "celltype_colors", None)
        if isinstance(svc_map, dict):
            for k, v in svc_map.items():
                _store(k, v)
        get_fn = getattr(color_svc, "get_celltype_color", None)
        if callable(get_fn) and categories is not None:
            for cat in categories:
                try:
                    c = get_fn(str(cat), fallback="")
                except TypeError:
                    c = ""
                if c:
                    _store(cat, c)

    state = getattr(ctx, "state", None)
    if state is not None:
        state_map = getattr(state, "celltype_colors", None)
        if isinstance(state_map, dict):
            for k, v in state_map.items():
                _store(k, v)

    if categories is None:
        return lookup

    resolved: Dict[str, str] = {}
    for cat in categories:
        s_cat = str(cat)
        stripped = s_cat.strip()
        val = (
            lookup.get(s_cat)
            or lookup.get(stripped)
            or lookup.get(s_cat.lower())
            or lookup.get(stripped.lower())
        )
        if val:
            resolved[s_cat] = val
    return resolved


def build_styled_plot_config(
    ctx: Any,
    categories: Sequence[str] = (),
    *,
    config: Optional[PlotStyleConfig] = None,
    **defaults: Any,
) -> PlotStyleConfig:
    """Create a ``PlotStyleConfig`` seeded with custom cell-type colors from *ctx*."""
    cfg = config.copy() if config is not None else PlotStyleConfig(**defaults)
    ctx_colors = resolve_ctx_celltype_colors(ctx, categories)
    if ctx_colors:
        merged = dict(ctx_colors)
        merged.update(cfg.custom_colors)
        cfg.custom_colors = merged
    return cfg


def _concave_hull_region_compat(
    points_or_df: Union[pd.DataFrame, np.ndarray],
    alpha_ratio: float = 0.3,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Return ``(inclusion_polygons, exclusion_polygons)`` using multi-island hull if present."""
    region_fn = getattr(_density_engine, "generate_concave_hull_region", None)
    if callable(region_fn):
        return region_fn(points_or_df, alpha_ratio=alpha_ratio)
    poly = generate_concave_hull_polygon(points_or_df, alpha_ratio=alpha_ratio)
    return ([poly] if len(poly) >= 3 else []), []


def _binary_mask_to_polygons(
    binary_mask: np.ndarray,
    min_area_px: float = 10.0,
) -> List[np.ndarray]:
    """Extract valid ``(K, 2)`` ``(Y, X)`` polygon contours from a 2D binary mask."""
    mask = np.asarray(binary_mask)
    if mask.ndim > 2:
        mask = mask[0] if mask.shape[0] < mask.shape[-1] else mask[..., 0]
    mask_bool = mask > 0
    if not np.any(mask_bool):
        return []

    filled = binary_fill_holes(mask_bool)
    padded = np.pad(filled.astype(np.float32), pad_width=1, mode="constant", constant_values=0)
    contours = measure.find_contours(padded, level=0.5)
    polys: List[Tuple[float, np.ndarray]] = []
    for contour in contours:
        pts = contour - 1.0
        if len(pts) > 12:
            pts = measure.approximate_polygon(pts, tolerance=0.5)
        if len(pts) > 3 and np.allclose(pts[0], pts[-1]):
            pts = pts[:-1]
        if len(pts) < 3:
            continue
        _, area = build_shapely_region([pts])
        if area >= min_area_px:
            polys.append((float(area), np.asarray(pts, dtype=float)[:, :2]))
    polys.sort(key=lambda item: item[0], reverse=True)
    return [pts for _, pts in polys]


def _layer_scale_and_translate(
    layer: Any,
    default_scale: float = 1.0,
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """Return ``((scale_y, scale_x), (translate_y, translate_x))`` for a Napari layer."""
    raw_sc = getattr(layer, "scale", None)
    if raw_sc is not None and len(raw_sc) >= 2:
        sy = float(raw_sc[-2]) if float(raw_sc[-2]) > 0 else float(default_scale)
        sx = float(raw_sc[-1]) if float(raw_sc[-1]) > 0 else float(default_scale)
    else:
        sy = sx = float(default_scale)

    raw_tr = getattr(layer, "translate", None)
    if raw_tr is not None and len(raw_tr) >= 2:
        ty, tx = float(raw_tr[-2]), float(raw_tr[-1])
    else:
        ty, tx = 0.0, 0.0
    return (sy, sx), (ty, tx)


def _collect_viewer_sample_bounds(
    viewer: Any,
    default_scale: float = 1.0,
) -> Dict[str, Dict[str, Any]]:
    """Collect ``Bounds - {sample}`` world bounding boxes and transforms from *viewer*."""
    bounds: Dict[str, Dict[str, Any]] = {}
    if viewer is None:
        return bounds

    for lyr in getattr(viewer, "layers", []):
        lname = str(getattr(lyr, "name", "") or "").strip()
        meta = getattr(lyr, "metadata", None)
        ltype = meta.get("layer_type") if isinstance(meta, dict) else None
        if not (lname.startswith("Bounds - ") or ltype == "bounds"):
            continue
        sample_name = (
            str(meta.get("sample_name")).strip()
            if isinstance(meta, dict) and meta.get("sample_name")
            else lname[len("Bounds - ") :].strip()
        )
        if not sample_name:
            continue
        (sy, sx), (ty, tx) = _layer_scale_and_translate(lyr, default_scale=default_scale)
        data = getattr(lyr, "data", None)
        bbox: Optional[Tuple[float, float, float, float]] = None
        if data is not None and len(data) > 0:
            pts = np.asarray(data[0], dtype=float)
            if pts.ndim == 2 and pts.shape[0] >= 2 and pts.shape[1] >= 2:
                ys = pts[:, -2] * sy + ty
                xs = pts[:, -1] * sx + tx
                bbox = (
                    float(np.min(ys)),
                    float(np.max(ys)),
                    float(np.min(xs)),
                    float(np.max(xs)),
                )
        entry = {
            "sample": sample_name,
            "scale": (sy, sx),
            "translate": (ty, tx),
            "bbox": bbox,
        }
        bounds[sample_name] = entry
        norm = normalize_sample_key(sample_name)
        if norm and norm not in bounds:
            bounds[norm] = entry
    return bounds


def _match_bounds_for_sample(
    bounds_map: Dict[str, Dict[str, Any]],
    sample_name: Optional[str],
) -> Optional[Dict[str, Any]]:
    """Look up a sample bounds transform entry by exact or normalized sample key."""
    if not bounds_map or not sample_name:
        return None
    if sample_name in bounds_map:
        return bounds_map[sample_name]
    return bounds_map.get(normalize_sample_key(sample_name))


def _match_polygon_to_bounds(
    poly_yx: np.ndarray,
    layer_scale: Tuple[float, float],
    layer_trans: Tuple[float, float],
    unique_bounds: Sequence[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Match a canvas-space polygon centroid to its enclosing or nearest TMA sample bounds."""
    if not unique_bounds:
        return None
    cy_w = float(np.mean(poly_yx[:, 0])) * layer_scale[0] + layer_trans[0]
    cx_w = float(np.mean(poly_yx[:, 1])) * layer_scale[1] + layer_trans[1]

    for entry in unique_bounds:
        bbox = entry.get("bbox")
        if bbox is not None:
            y0, y1, x0, x1 = bbox
            if y0 <= cy_w <= y1 and x0 <= cx_w <= x1:
                return entry

    if len(unique_bounds) == 1:
        return unique_bounds[0]

    best_entry: Optional[Dict[str, Any]] = None
    best_dist = float("inf")
    for entry in unique_bounds:
        bbox = entry.get("bbox")
        if bbox is None:
            continue
        y0, y1, x0, x1 = bbox
        my = 0.5 * (y0 + y1)
        mx = 0.5 * (x0 + x1)
        dist = (cy_w - my) ** 2 + (cx_w - mx) ** 2
        if dist < best_dist:
            best_dist = dist
            best_entry = entry
    return best_entry


def extract_viewer_roi_polygons(
    viewer: Any,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Safely extract raw inclusion and exclusion polygons from viewer Shapes ROI layers."""
    incl_polys: List[np.ndarray] = []
    excl_polys: List[np.ndarray] = []
    if viewer is None:
        return incl_polys, excl_polys

    for lyr in getattr(viewer, "layers", []):
        lname = getattr(lyr, "name", "")
        if lname not in ("Density Inclusion ROIs", "Density Exclusion Holes"):
            continue
        data = getattr(lyr, "data", None)
        if data is None or len(data) == 0:
            continue
        polys = [
            np.asarray(p, dtype=float)[:, :2]
            for p in data
            if p is not None and np.asarray(p).ndim == 2 and len(p) >= 3
        ]
        if lname == "Density Inclusion ROIs":
            incl_polys = polys
        else:
            excl_polys = polys
    return incl_polys, excl_polys


def extract_viewer_rois_by_sample(
    viewer: Any,
    *,
    default_scale: float = 1.0,
    active_samples: Sequence[str] = (),
    scope_mode: str = SCOPE_ALL,
    current_sample: Optional[str] = None,
) -> List[ROISpec]:
    """Extract viewer ROI shapes into sample-local ``ROISpec`` entries using TMA bounds."""
    if viewer is None:
        return []

    incl_lyr = None
    excl_lyr = None
    for lyr in getattr(viewer, "layers", []):
        lname = getattr(lyr, "name", "")
        if lname == "Density Inclusion ROIs":
            incl_lyr = lyr
        elif lname == "Density Exclusion Holes":
            excl_lyr = lyr

    incl_polys, excl_polys = extract_viewer_roi_polygons(viewer)
    if not incl_polys:
        return []

    incl_sc, incl_tr = (
        _layer_scale_and_translate(incl_lyr, default_scale)
        if incl_lyr is not None
        else ((default_scale, default_scale), (0.0, 0.0))
    )
    excl_sc, excl_tr = (
        _layer_scale_and_translate(excl_lyr, default_scale)
        if excl_lyr is not None
        else (incl_sc, incl_tr)
    )

    bounds_map = _collect_viewer_sample_bounds(viewer, default_scale=default_scale)
    seen_samples: set[str] = set()
    unique_bounds: List[Dict[str, Any]] = []
    for entry in bounds_map.values():
        sname = entry["sample"]
        if sname not in seen_samples:
            seen_samples.add(sname)
            unique_bounds.append(entry)

    has_multi_or_offset = len(unique_bounds) > 1 or any(
        abs(e["translate"][0]) > 1e-9 or abs(e["translate"][1]) > 1e-9
        for e in unique_bounds
    )

    if has_multi_or_offset:
        grouped_incl: Dict[str, List[np.ndarray]] = {}
        grouped_excl: Dict[str, List[np.ndarray]] = {}
        matched_entries: Dict[str, Dict[str, Any]] = {}

        def _to_local(
            poly: np.ndarray,
            l_sc: Tuple[float, float],
            l_tr: Tuple[float, float],
            b_entry: Optional[Dict[str, Any]],
        ) -> np.ndarray:
            if b_entry is None:
                return poly
            b_sy, b_sx = b_entry["scale"]
            b_ty, b_tx = b_entry["translate"]
            out = np.empty_like(poly, dtype=float)
            out[:, 0] = (poly[:, 0] * l_sc[0] + l_tr[0] - b_ty) / b_sy
            out[:, 1] = (poly[:, 1] * l_sc[1] + l_tr[1] - b_tx) / b_sx
            return out

        for poly in incl_polys:
            match = _match_polygon_to_bounds(poly, incl_sc, incl_tr, unique_bounds)
            sname = match["sample"] if match is not None else (current_sample or "Sample")
            if match is not None:
                matched_entries[sname] = match
            grouped_incl.setdefault(sname, []).append(_to_local(poly, incl_sc, incl_tr, match))

        for hole in excl_polys:
            match = _match_polygon_to_bounds(hole, excl_sc, excl_tr, unique_bounds)
            sname = match["sample"] if match is not None else next(iter(grouped_incl.keys()))
            grouped_excl.setdefault(sname, []).append(_to_local(hole, excl_sc, excl_tr, match))

        return [
            ROISpec(
                name=f"{sname} Drawn ROI",
                sample=sname,
                inclusion_polygons=polys,
                exclusion_polygons=grouped_excl.get(sname, []),
                microns_per_pixel=None,
            )
            for sname, polys in grouped_incl.items()
        ]

    target_sample: Optional[str] = None
    if len(active_samples) == 1:
        if current_sample and normalize_sample_key(current_sample) == normalize_sample_key(
            active_samples[0]
        ):
            target_sample = active_samples[0]
        elif scope_mode in (SCOPE_ACTIVE, SCOPE_SELECTED) or not current_sample:
            target_sample = active_samples[0]
        else:
            target_sample = str(current_sample)
    elif current_sample:
        if not active_samples or normalize_sample_key(current_sample) in {
            normalize_sample_key(s) for s in active_samples
        }:
            target_sample = str(current_sample)

    return [
        ROISpec(
            name="Drawn ROI",
            sample=target_sample,
            inclusion_polygons=incl_polys,
            exclusion_polygons=excl_polys,
            microns_per_pixel=None,
        )
    ]


def density_unit_code_from_label(label: str, calibrated: Optional[bool] = None) -> str:
    """Translate UI density unit display label into engine unit identifier."""
    mapping = {
        **dict(CALIBRATED_UNIT_CHOICES),
        **dict(UNCALIBRATED_UNIT_CHOICES),
        **dict(DENSITY_UNIT_CHOICES),
    }
    if label in mapping:
        return mapping[label]
    return "1e6_px2" if calibrated is False else "mm2"


def _apply_auto_xtick_thinning(
    ax: matplotlib.axes.Axes,
    labels: Sequence[str],
    cfg: PlotStyleConfig,
    *,
    max_ticks: int = 25,
    target_ticks: int = 20,
) -> None:
    """Thin dense sample x-tick labels cleanly while honoring PlotStyleConfig.tick_rotation."""
    n = len(labels)
    if n == 0:
        ax.set_xticks([])
        return
    if n > max_ticks:
        step = max(1, int(np.ceil(float(n) / float(target_ticks))))
        idx = np.arange(0, n, step, dtype=int)
        shown_labels = [str(labels[i]) for i in idx]
    else:
        idx = np.arange(n, dtype=int)
        shown_labels = [str(lbl) for lbl in labels]

    rot = cfg.tick_rotation if cfg.tick_rotation is not None else (35 if n > 4 else 0)
    ha = "right" if rot and 0 < int(rot) < 90 else "center"
    ax.set_xticks(idx)
    ax.set_xticklabels(shown_labels, rotation=int(rot), ha=ha)


class CellDensityStudioDialog(TabbedPublicationStudioDialog):
    """Multi-tab Figure Studio window for calibrated spatial cell density analysis.

    - Tab 0: Sample Density Overview (population selector, auto-thinned >25 sample ticks)
    - Tab 1: Cell-Type Density Distribution (mean +- SEM + sample replicate dots)
    - Tab 2: Sample x Cell-Type Heatmap (auto-thinned >30 sample rows)
    - Tab 3: ROI Area & Summary Table
    """

    def __init__(
        self,
        result: DensityResult,
        *,
        config: Optional[PlotStyleConfig] = None,
        ctx: Any = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        self._ctx: Any = ctx
        styled_cfg = build_styled_plot_config(ctx, result.cell_types, config=config)
        super().__init__(
            "Cell Density \u2014 Figure Studio",
            categories=result.cell_types,
            config=styled_cfg,
            log_submodule="Cell Density",
            parent=parent,
        )
        configure_independent_window(self)
        self.result: DensityResult = result

        tab0_header = QWidget()
        h0_layout = QHBoxLayout(tab0_header)
        h0_layout.setContentsMargins(0, 0, 0, 0)
        h0_layout.addWidget(QLabel("Cell Population:"))
        self.combo_focus_type = QComboBox()
        self.combo_focus_type.currentTextChanged.connect(lambda _: self._render_tab_index(0))
        h0_layout.addWidget(self.combo_focus_type)
        h0_layout.addStretch(1)
        self.add_plot_tab(
            "Sample Density Overview",
            self._plot_sample_overview,
            header_widget=tab0_header,
        )

        self.add_plot_tab(
            "Cell-Type Density Distribution",
            self._plot_celltype_distribution,
        )

        tab2_header = QWidget()
        h2_layout = QHBoxLayout(tab2_header)
        h2_layout.setContentsMargins(0, 0, 0, 0)
        self.chk_heatmap_log = QCheckBox("Log10(Density + 1)")
        self.chk_heatmap_log.setChecked(False)
        self.chk_heatmap_log.toggled.connect(lambda _: self._render_tab_index(2))
        h2_layout.addWidget(self.chk_heatmap_log)
        h2_layout.addStretch(1)
        self.add_plot_tab(
            "Sample x Cell-Type Heatmap",
            self._plot_sample_heatmap,
            header_widget=tab2_header,
        )

        tab3_widget = QWidget()
        t3_layout = QVBoxLayout(tab3_widget)
        t3_layout.setContentsMargins(6, 6, 6, 6)
        t3_layout.setSpacing(6)
        t3_layout.addWidget(QLabel("<b>ROI Areas & Cell Counts</b>"))
        self.table_roi_areas = QTableWidget(0, 0)
        self.table_roi_areas.setAlternatingRowColors(True)
        self.table_roi_areas.setEditTriggers(QTableWidget.NoEditTriggers)
        t3_layout.addWidget(self.table_roi_areas, 1)
        t3_layout.addWidget(QLabel("<b>Density Summary</b>"))
        self.table_summary = QTableWidget(0, 0)
        self.table_summary.setAlternatingRowColors(True)
        self.table_summary.setEditTriggers(QTableWidget.NoEditTriggers)
        t3_layout.addWidget(self.table_summary, 1)
        self.add_table_tab("ROI Area & Summary Table", tab3_widget)

        self.update_data(result)

    def update_data(self, result: DensityResult, *, ctx: Any = None) -> None:
        """Refresh studio plots, tables, phenotype colors, and Source Data payload."""
        if ctx is not None:
            self._ctx = ctx
        self.result = result

        ctx_colors = resolve_ctx_celltype_colors(self._ctx, result.cell_types)
        if ctx_colors:
            merged = dict(ctx_colors)
            merged.update(self.config.custom_colors)
            self.config.custom_colors = merged

        prev_focus = self.combo_focus_type.currentText()
        self.combo_focus_type.blockSignals(True)
        self.combo_focus_type.clear()
        items = ["All Cells"] + list(result.cell_types)
        self.combo_focus_type.addItems(items)
        if prev_focus in items:
            self.combo_focus_type.setCurrentText(prev_focus)
        self.combo_focus_type.blockSignals(False)

        populate_table_widget(
            self.table_roi_areas,
            result.roi_areas_df,
            empty_note="No ROI areas recorded.",
        )
        populate_table_widget(
            self.table_summary,
            result.summary_df,
            empty_note="No summary rows recorded.",
        )

        self.set_export_payload(
            summary_df=result.summary_df,
            replicates_df=result.replicates_df,
            stats_df=None,
            metadata=result.metadata,
            extra_sheets={"ROI_Areas": result.roi_areas_df},
            categories=result.cell_types,
        )
        self.render_all_tabs()

    def _plot_sample_overview(self, fig: Figure, cfg: PlotStyleConfig) -> List[matplotlib.axes.Axes]:
        ax = fig.add_subplot(111)
        focus = self.combo_focus_type.currentText() or "All Cells"
        rep = self.result.replicates_df
        sub_rep = rep[rep["cell_type"] == focus].copy() if not rep.empty else pd.DataFrame()
        if not sub_rep.empty:
            sub_rep["Density"] = pd.to_numeric(sub_rep["Density"], errors="coerce")
            sub_rep = sub_rep[np.isfinite(sub_rep["Density"].to_numpy(dtype=float))]

        if sub_rep.empty:
            ax.text(0.5, 0.5, "No finite density measurements available.", ha="center", va="center")
            ax.set_xticks([])
            ax.set_yticks([])
            return [ax]

        has_multi_rois = "ROI" in sub_rep.columns and sub_rep["ROI"].nunique() > 1
        unit_labels = (
            (sub_rep[COL_SAMPLE].astype(str) + " | " + sub_rep["ROI"].astype(str)).tolist()
            if has_multi_rois
            else sub_rep[COL_SAMPLE].astype(str).tolist()
        )
        vals = sub_rep["Density"].to_numpy(dtype=float)

        if focus != "All Cells":
            ct_colors = resolve_category_colors(self.result.cell_types, cfg)
            bar_color = ct_colors.get(focus, "#3A6A9A")
        else:
            bar_color = resolve_category_colors(["All Cells"], cfg).get("All Cells", "#3A6A9A")

        preset = THEME_PRESETS.get(cfg.theme, THEME_PRESETS["IRIS Dark"])
        n_samples = len(unit_labels)
        if n_samples > 25:
            edge_col = "none"
            lw = 0.0
        else:
            edge_col = "#FFFFFF" if preset["is_dark"] else "#111111"
            lw = 0.7

        x = np.arange(n_samples, dtype=float)
        ax.bar(
            x,
            vals,
            width=0.72,
            color=bar_color,
            edgecolor=edge_col,
            linewidth=lw,
            alpha=0.88,
            zorder=2,
        )

        mean_val = float(np.mean(vals)) if vals.size else 0.0
        ax.axhline(
            mean_val,
            color=preset["bracket_color"],
            linestyle="--",
            linewidth=1.0,
            alpha=0.75,
            label=f"Mean ({mean_val:.3g})",
        )

        _apply_auto_xtick_thinning(ax, unit_labels, cfg, max_ticks=25, target_ticks=20)
        ax.set_ylabel(f"Cell Density ({self.result.unit_label})")
        ax.set_title(f"{focus} Density Across Samples")
        ax.set_ylim(0.0, max(float(np.max(vals)) * 1.16, 1e-6))
        ax.legend(loc="upper right", frameon=True)
        return [ax]

    def _plot_celltype_distribution(
        self,
        fig: Figure,
        cfg: PlotStyleConfig,
    ) -> List[matplotlib.axes.Axes]:
        ax = fig.add_subplot(111)
        rep = self.result.replicates_df
        ctypes = list(self.result.cell_types)
        if rep.empty or not ctypes:
            ax.text(0.5, 0.5, "No cell-type density data available.", ha="center", va="center")
            ax.set_xticks([])
            ax.set_yticks([])
            return [ax]

        sub = rep[rep["cell_type"].isin(ctypes)].copy()
        sub["Density"] = pd.to_numeric(sub["Density"], errors="coerce")
        sub = sub[np.isfinite(sub["Density"].to_numpy(dtype=float))]
        if sub.empty:
            ax.text(0.5, 0.5, "No finite cell-type density data available.", ha="center", va="center")
            ax.set_xticks([])
            ax.set_yticks([])
            return [ax]

        sample_df = (
            sub.groupby([COL_SAMPLE, "cell_type"], observed=True, as_index=False)["Density"].mean()
        )
        colors = resolve_category_colors(ctypes, cfg)
        preset = THEME_PRESETS.get(cfg.theme, THEME_PRESETS["IRIS Dark"])
        edge_col = "#FFFFFF" if preset["is_dark"] else "#111111"

        x_base = np.arange(len(ctypes), dtype=float)
        rng = np.random.default_rng(17)
        cell_max_y = np.zeros(len(ctypes), dtype=float)

        for c_idx, ct in enumerate(ctypes):
            vals = sample_df.loc[sample_df["cell_type"] == ct, "Density"].to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            mean_v = float(np.mean(vals)) if vals.size else 0.0
            sem_v = float(np.std(vals, ddof=1) / np.sqrt(vals.size)) if vals.size > 1 else 0.0
            col = colors[ct]

            ax.bar(
                [x_base[c_idx]],
                [mean_v],
                width=0.62,
                yerr=[sem_v],
                capsize=3.0,
                color=col,
                edgecolor=edge_col,
                linewidth=0.7,
                alpha=0.85,
                label=ct,
                error_kw={"ecolor": edge_col, "elinewidth": 1.0},
                zorder=2,
            )
            if vals.size:
                jitter = rng.uniform(-0.15, 0.15, size=vals.size) if vals.size > 1 else np.zeros(1)
                ax.scatter(
                    np.full(vals.size, x_base[c_idx]) + jitter,
                    vals,
                    color=col,
                    edgecolor=edge_col,
                    linewidth=0.75,
                    s=24,
                    zorder=4,
                )
                cell_max_y[c_idx] = max(float(np.max(vals)), mean_v + sem_v)

        _apply_auto_xtick_thinning(ax, ctypes, cfg, max_ticks=25, target_ticks=20)
        ax.set_ylabel(f"Cell Density ({self.result.unit_label})")
        ax.set_title("Cell-Type Density Distribution (Mean +- SEM)")
        y_top = float(np.max(cell_max_y)) if cell_max_y.size else 1.0
        ax.set_ylim(0.0, max(y_top * 1.18, 1e-6))
        return [ax]

    def _plot_sample_heatmap(
        self,
        fig: Figure,
        cfg: PlotStyleConfig,
    ) -> List[matplotlib.axes.Axes]:
        ax = fig.add_subplot(111)
        rep = self.result.replicates_df
        ctypes = list(self.result.cell_types)
        if rep.empty or not ctypes:
            ax.text(0.5, 0.5, "No heatmap density data available.", ha="center", va="center")
            ax.set_xticks([])
            ax.set_yticks([])
            return [ax]

        sub = rep[rep["cell_type"].isin(ctypes)].copy()
        sub["Density"] = pd.to_numeric(sub["Density"], errors="coerce")
        has_multi_rois = "ROI" in sub.columns and sub["ROI"].nunique() > 1
        unit_col = "_UnitLabel"
        sub[unit_col] = (
            sub[COL_SAMPLE].astype(str) + " | " + sub["ROI"].astype(str)
            if has_multi_rois
            else sub[COL_SAMPLE].astype(str)
        )
        ordered_units = list(dict.fromkeys(sub[unit_col].tolist()))
        pivot = (
            sub.pivot_table(
                index=unit_col,
                columns="cell_type",
                values="Density",
                aggfunc="mean",
            )
            .reindex(index=ordered_units, columns=ctypes)
        )
        vals = pivot.to_numpy(dtype=float)
        use_log = self.chk_heatmap_log.isChecked()
        plot_vals = np.log10(np.maximum(vals, 0.0) + 1.0) if use_log else vals

        finite = plot_vals[np.isfinite(plot_vals)]
        vmax = max(float(np.max(finite)), 1e-6) if finite.size else 1.0
        cmap_name = (
            cfg.cmap_name
            if getattr(cfg, "cmap_name", "Auto") not in ("", "Auto")
            else "YlOrRd"
        )
        im = ax.imshow(plot_vals, cmap=cmap_name, vmin=0.0, vmax=vmax, aspect="auto")

        _apply_auto_xtick_thinning(ax, ctypes, cfg, max_ticks=25, target_ticks=20)
        n_rows = len(ordered_units)
        if n_rows > 30:
            step = max(1, int(np.ceil(float(n_rows) / 25.0)))
            y_idx = np.arange(0, n_rows, step, dtype=int)
            ax.set_yticks(y_idx)
            ax.set_yticklabels([ordered_units[i] for i in y_idx])
        else:
            ax.set_yticks(np.arange(n_rows))
            ax.set_yticklabels(ordered_units)

        ax.set_xlabel("Cell Type")
        ax.set_ylabel("Sample")
        ax.set_title("Sample x Cell-Type Density Heatmap")

        preset = THEME_PRESETS.get(cfg.theme, THEME_PRESETS["IRIS Dark"])
        cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.04)
        cbar_lbl = (
            f"log10(Density + 1) ({self.result.unit_label})"
            if use_log
            else f"Density ({self.result.unit_label})"
        )
        cbar.set_label(
            cbar_lbl,
            color=preset["text_color"],
            fontsize=float(cfg.label_size),
            fontfamily=cfg.font_family,
        )
        cbar.ax.tick_params(colors=preset["tick_color"], labelsize=float(cfg.tick_size))
        return [ax]


class CellDensityWidget(QWidget):
    """Dockable widget for ROI/tissue area definition and calibrated cell density analysis.

    - Supports 4 Tissue Area Modes: Auto Concave Hull, Viewer Boundary & QC Mask,
      Auto Intensity Mask (named marker channel selector), and Custom Drawn / JSON ROIs
    - Handles TMA multi-sample world-space ``Bounds - {sample}`` offsets and scale updates
    - Syncs custom phenotype colors with Figure Studio and dock preview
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
        self.rois: List[ROISpec] = []
        self._roi_source_mode: Optional[str] = None
        self._intensity_key: Optional[Tuple[Any, ...]] = None
        self.last_result: Optional[DensityResult] = None
        self.popup_dialog: Optional[CellDensityStudioDialog] = None
        self._bound_layers: set[int] = set()
        self._syncing_viewer: bool = False
        self._scope_mode: str = SCOPE_ALL
        self._scoped_samples: List[str] = []
        self._all_scope_samples: List[str] = []

        self._build_ui()
        self._render_preview()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(12)

        roi_box, roi_layout = create_section_card("Tissue Area & ROI Definition")

        mode_form = QFormLayout()
        mode_form.setSpacing(6)
        self.combo_area_mode = QComboBox()
        self.combo_area_mode.addItems(list(AREA_MODE_CHOICES))
        self.combo_area_mode.currentTextChanged.connect(self._on_area_mode_changed)
        mode_form.addRow("Tissue Area Mode:", self.combo_area_mode)
        roi_layout.addLayout(mode_form)

        self.mode_controls_stack = QStackedWidget()
        self.mode_controls_stack.setStyleSheet(
            "QStackedWidget, QWidget#irisCardBody { background-color: transparent; }"
        )

        hull_page = QWidget()
        hull_page.setObjectName("irisCardBody")
        hull_row = QHBoxLayout(hull_page)
        hull_row.setContentsMargins(0, 0, 0, 0)
        hull_row.setSpacing(8)
        hull_row.addWidget(QLabel("Alpha:"))
        self.spin_alpha = QDoubleSpinBox()
        self.spin_alpha.setRange(0.0, 1.0)
        self.spin_alpha.setSingleStep(0.05)
        self.spin_alpha.setDecimals(2)
        self.spin_alpha.setValue(0.30)
        hull_row.addWidget(self.spin_alpha)
        self.btn_auto_hull = QPushButton("Preview Hull")
        self.btn_auto_hull.setMinimumHeight(28)
        self.btn_auto_hull.clicked.connect(self.run_auto_concave_hull)
        hull_row.addWidget(self.btn_auto_hull, 1)
        self.mode_controls_stack.addWidget(hull_page)

        bnd_page = QWidget()
        bnd_page.setObjectName("irisCardBody")
        bnd_row = QHBoxLayout(bnd_page)
        bnd_row.setContentsMargins(0, 0, 0, 0)
        bnd_row.setSpacing(8)
        self.chk_subtract_qc = QCheckBox("Subtract QC Mask")
        self.chk_subtract_qc.setChecked(True)
        bnd_row.addWidget(self.chk_subtract_qc)
        self.btn_sync_boundary = QPushButton("Sync Boundary & QC")
        self.btn_sync_boundary.setMinimumHeight(28)
        self.btn_sync_boundary.clicked.connect(self.sync_viewer_boundary_rois)
        bnd_row.addWidget(self.btn_sync_boundary, 1)
        self.mode_controls_stack.addWidget(bnd_page)

        int_page = QWidget()
        int_page.setObjectName("irisCardBody")
        int_row = QHBoxLayout(int_page)
        int_row.setContentsMargins(0, 0, 0, 0)
        int_row.setSpacing(6)
        self.combo_channel = QComboBox()
        self.combo_channel.setMinimumWidth(80)
        int_row.addWidget(self.combo_channel, 1)
        self.combo_thresh = QComboBox()
        self.combo_thresh.addItems(["otsu", "triangle", "li"])
        int_row.addWidget(self.combo_thresh)
        self.btn_auto_tissue = QPushButton("Generate Mask")
        self.btn_auto_tissue.setMinimumHeight(28)
        self.btn_auto_tissue.clicked.connect(self.run_auto_tissue_mask)
        int_row.addWidget(self.btn_auto_tissue)
        self.mode_controls_stack.addWidget(int_page)

        custom_page = QWidget()
        custom_page.setObjectName("irisCardBody")
        custom_row = QHBoxLayout(custom_page)
        custom_row.setContentsMargins(0, 0, 0, 0)
        custom_row.setSpacing(6)
        self.btn_draw_inclusion = QPushButton("Draw ROI")
        self.btn_draw_inclusion.setToolTip("Draw inclusion polygon in Napari")
        self.btn_draw_inclusion.setMinimumHeight(28)
        self.btn_draw_inclusion.clicked.connect(self.draw_inclusion_polygon)
        custom_row.addWidget(self.btn_draw_inclusion)

        self.btn_draw_exclusion = QPushButton("Draw Hole")
        self.btn_draw_exclusion.setToolTip("Draw exclusion hole polygon in Napari")
        self.btn_draw_exclusion.setMinimumHeight(28)
        self.btn_draw_exclusion.clicked.connect(self.draw_exclusion_hole)
        custom_row.addWidget(self.btn_draw_exclusion)

        self.btn_import_json = QPushButton("Import JSON")
        self.btn_import_json.setToolTip("Import ROI polygons from JSON")
        self.btn_import_json.setMinimumHeight(28)
        self.btn_import_json.clicked.connect(self._prompt_import_json)
        custom_row.addWidget(self.btn_import_json)

        self.btn_clear_rois = QPushButton("Clear")
        self.btn_clear_rois.setToolTip("Clear explicit ROIs")
        self.btn_clear_rois.setMinimumHeight(28)
        self.btn_clear_rois.clicked.connect(self.clear_rois)
        custom_row.addWidget(self.btn_clear_rois)
        self.mode_controls_stack.addWidget(custom_page)

        self.mode_controls_stack.setMaximumHeight(36)
        roi_layout.addWidget(self.mode_controls_stack)

        self.lbl_roi_status = QLabel("Active ROIs: Auto concave hull per sample")
        style_section_header(self.lbl_roi_status, subtitle=True)
        self.lbl_roi_status.setWordWrap(True)
        roi_layout.addWidget(self.lbl_roi_status)
        layout.addWidget(roi_box)

        cfg_box, cfg_layout = create_section_card("Density Parameters")
        form = QFormLayout()
        form.setSpacing(6)

        self.combo_unit = QComboBox()
        for label, code in UNCALIBRATED_UNIT_CHOICES:
            self.combo_unit.addItem(label, code)
        form.addRow("Density Unit:", self.combo_unit)
        cfg_layout.addLayout(form)

        self.btn_compute = QPushButton("Compute Density")
        self.btn_compute.setStyleSheet(BUTTON_CTA)
        self.btn_compute.setMinimumHeight(28)
        self.btn_compute.clicked.connect(self.compute_density)
        cfg_layout.addWidget(self.btn_compute)
        layout.addWidget(cfg_box)

        plot_box, pb_layout = create_section_card(margins=(10, 6, 10, 10), spacing=8)

        hdr = QHBoxLayout()
        lbl_plot_title = QLabel("Mean Cell-Type Density")
        style_section_header(lbl_plot_title, subtitle=False)
        hdr.addWidget(lbl_plot_title)
        hdr.addStretch(1)
        self.btn_popout = QPushButton("\u2922 Pop-up Window")
        self.btn_popout.setStyleSheet(POPOUT_BUTTON_STYLE)
        self.btn_popout.setToolTip("Open Cell Density Figure Studio")
        self.btn_popout.clicked.connect(self.open_popup_window)
        hdr.addWidget(self.btn_popout)
        pb_layout.addLayout(hdr)

        self.figure = Figure(figsize=(5.5, 4.0), dpi=100)
        self.figure.patch.set_facecolor("#14161d")
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.canvas.setMinimumHeight(260)
        pb_layout.addWidget(self.canvas, 1)

        layout.addWidget(plot_box, 1)
        scroll.setWidget(content)
        outer.addWidget(scroll, 1)

        self._populate_channel_combo()

    def _select_area_mode_silent(self, mode_text: str) -> None:
        idx = self.combo_area_mode.findText(mode_text)
        if idx < 0:
            return
        self.combo_area_mode.blockSignals(True)
        try:
            self.combo_area_mode.setCurrentIndex(idx)
            self.mode_controls_stack.setCurrentIndex(idx)
        finally:
            self.combo_area_mode.blockSignals(False)

    def _on_area_mode_changed(self, mode_text: str) -> None:
        idx = self.combo_area_mode.findText(mode_text)
        if idx >= 0:
            self.mode_controls_stack.setCurrentIndex(idx)
        self._intensity_key = None
        if self._roi_source_mode != "explicit":
            self.rois = []
            self._roi_source_mode = None
            if self.ctx is not None:
                self.ctx.density_rois = []
        if mode_text == "Viewer Boundary & QC Mask" and self.ctx is not None:
            self.sync_viewer_boundary_rois()
            return
        self._update_roi_status_label()

    def _populate_channel_combo(self) -> None:
        prev_text = self.combo_channel.currentText()
        prev_idx = self.combo_channel.currentData()

        state = getattr(self.ctx, "state", None) if self.ctx is not None else None
        markers = list(self.markers)
        if not markers and state is not None:
            markers = list(getattr(state, "markers", None) or [])

        self.combo_channel.blockSignals(True)
        try:
            self.combo_channel.clear()
            if markers:
                dapi_idx: Optional[int] = None
                for i, m in enumerate(markers):
                    label = str(m).strip() or f"Ch {i}"
                    self.combo_channel.addItem(label, i)
                    low = label.lower()
                    if dapi_idx is None and any(tok in low for tok in ("dapi", "dna", "hoechst")):
                        dapi_idx = i
                if prev_text and self.combo_channel.findText(prev_text) >= 0:
                    self.combo_channel.setCurrentText(prev_text)
                elif dapi_idx is not None:
                    self.combo_channel.setCurrentIndex(dapi_idx)
            else:
                n_ch = 1
                if state is not None:
                    multi = getattr(state, "multi_sample_images", None) or {}
                    sample_arr = next(iter(multi.values()), None) if multi else getattr(state, "raw_image", None)
                    if sample_arr is not None and getattr(sample_arr, "ndim", 0) == 3:
                        n_ch = max(1, int(sample_arr.shape[0]))
                for i in range(n_ch):
                    self.combo_channel.addItem(f"Ch {i}", i)
                if isinstance(prev_idx, int) and 0 <= prev_idx < self.combo_channel.count():
                    self.combo_channel.setCurrentIndex(prev_idx)
        finally:
            self.combo_channel.blockSignals(False)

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
        self._update_roi_status_label()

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

    def set_scale_calibration(self, scale_factor: float, calibrated: bool) -> None:
        """Update physical scale (µm/px), density units, and viewer ROI layer scale."""
        sf = float(scale_factor) if (scale_factor and float(scale_factor) > 0) else 1.0
        is_cal = bool(calibrated and sf > 0)
        self.scale_factor = sf
        self.scale_calibrated = is_cal

        target_choices = CALIBRATED_UNIT_CHOICES if is_cal else UNCALIBRATED_UNIT_CHOICES
        cur_labels = [self.combo_unit.itemText(i) for i in range(self.combo_unit.count())]
        desired_labels = [label for label, _ in target_choices]
        if cur_labels != desired_labels:
            prev_idx = max(0, min(self.combo_unit.currentIndex(), len(target_choices) - 1))
            self.combo_unit.blockSignals(True)
            try:
                self.combo_unit.clear()
                for label, code in target_choices:
                    self.combo_unit.addItem(label, code)
                self.combo_unit.setCurrentIndex(prev_idx)
            finally:
                self.combo_unit.blockSignals(False)

        eff = self._effective_scale()
        viewer = getattr(self.ctx, "viewer", None) if self.ctx is not None else None
        if viewer is not None:
            for lyr in getattr(viewer, "layers", []):
                if getattr(lyr, "name", "") in (
                    "Density Inclusion ROIs",
                    "Density Exclusion Holes",
                ) and hasattr(lyr, "scale"):
                    lyr.scale = (eff, eff)

        self._update_roi_status_label()

    def set_data(
        self,
        df: Optional[pd.DataFrame],
        markers: Optional[Sequence[str]] = None,
        celltype_col: str = "cell_type",
        scale_factor: Optional[float] = None,
        ctx: Any = None,
        scale_calibrated: Optional[bool] = None,
    ) -> None:
        """Bind single-cell table, markers, calibration scale (µm/px), and viewer context."""
        if ctx is not None:
            self.ctx = ctx
        if df is None and self.ctx is not None and getattr(self.ctx, "state", None) is not None:
            state = self.ctx.state
            df = (
                state.current_mapped_df
                if getattr(state, "current_mapped_df", None) is not None
                else getattr(state, "master_df", None)
            )
        self.df = ensure_canonical_dataframe(df) if df is not None and not df.empty else df
        if markers is not None:
            self.markers = list(markers)
        self.celltype_col = celltype_col or "cell_type"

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

        self._populate_channel_combo()
        self.set_scale_calibration(sf, is_cal)
        self._render_preview()

    def set_rois(
        self,
        rois: Sequence[ROISpec],
        *,
        source_mode: Optional[str] = "explicit",
    ) -> None:
        """Programmatically set active ``ROISpec`` definitions."""
        self.rois = list(rois)
        self._roi_source_mode = source_mode if self.rois else None
        if self.ctx is not None:
            self.ctx.density_rois = list(self.rois)
        self._update_roi_status_label()

    def clear_rois(self) -> None:
        """Clear explicit ROIs and revert to auto concave-hull tissue area estimation."""
        self._intensity_key = None
        self.set_rois([], source_mode=None)
        iris_log("IRIS-Analyzer", "Cell Density", "Cleared explicit ROIs.", flush=True)

    def _update_roi_status_label(self) -> None:
        mode = self.combo_area_mode.currentText()
        if not self.rois:
            if mode == "Viewer Boundary & QC Mask":
                self.lbl_roi_status.setText("Active ROIs: Syncing Viewer Boundary & QC Mask")
            elif mode == "Auto Intensity Mask":
                ch_lbl = self.combo_channel.currentText() or "Ch 0"
                self.lbl_roi_status.setText(f"Active ROIs: Auto Intensity Mask ({ch_lbl})")
            elif mode == "Custom Drawn / JSON ROIs":
                self.lbl_roi_status.setText("Active ROIs: Draw polygon or import JSON")
            else:
                self.lbl_roi_status.setText("Active ROIs: Auto concave hull per sample")
            return

        scoped_rois = self._filter_rois_for_scope(self.rois)
        rois_for_area = scoped_rois if scoped_rois else self.rois
        eff = self._effective_scale()
        total_px = 0.0
        total_um2 = 0.0
        for roi in rois_for_area:
            _, px_area = build_shapely_region(roi.inclusion_polygons, roi.exclusion_polygons)
            total_px += px_area
            sc = (
                float(roi.microns_per_pixel)
                if (roi.microns_per_pixel is not None and self.scale_calibrated)
                else eff
            )
            total_um2 += px_area * (sc ** 2)
        area_txt = (
            f"total area {total_um2 / 1e6:.4f} mm²"
            if self.scale_calibrated
            else f"total area {total_px:,.0f} px²"
        )
        if len(scoped_rois) != len(self.rois):
            self.lbl_roi_status.setText(
                f"Active ROIs: {len(scoped_rois)}/{len(self.rois)} region(s) in scope, {area_txt}"
            )
        else:
            self.lbl_roi_status.setText(
                f"Active ROIs: {len(self.rois)} region(s), {area_txt}"
            )

    def _effective_scale(self) -> float:
        return float(self.scale_factor) if self.scale_calibrated else 1.0

    def _get_or_create_shapes_layer(
        self,
        layer_name: str,
        edge_color: str,
        face_color: Any,
    ) -> Any:
        if self.ctx is None or getattr(self.ctx, "viewer", None) is None:
            return None
        viewer = self.ctx.viewer
        layer = None
        for lyr in getattr(viewer, "layers", []):
            if getattr(lyr, "name", None) == layer_name:
                layer = lyr
                break
        if layer is None:
            eff = self._effective_scale()
            layer = viewer.add_shapes(
                [],
                shape_type="polygon",
                name=layer_name,
                edge_color=edge_color,
                face_color=face_color,
                edge_width=2,
                scale=(eff, eff),
            )
        else:
            eff = self._effective_scale()
            if hasattr(layer, "scale"):
                layer.scale = (eff, eff)
        self._bind_layer_events(layer)
        return layer

    def _bind_layer_events(self, layer: Any) -> None:
        if layer is None or id(layer) in self._bound_layers:
            return
        events = getattr(layer, "events", None)
        data_ev = getattr(events, "data", None)
        if data_ev is not None and hasattr(data_ev, "connect"):
            data_ev.connect(self._on_viewer_shapes_changed)
            self._bound_layers.add(id(layer))

    def _on_viewer_shapes_changed(self, _event: Any = None) -> None:
        if self._syncing_viewer:
            return
        self._sync_rois_from_viewer()

    def _sync_rois_from_viewer(self) -> None:
        if self.ctx is None or getattr(self.ctx, "viewer", None) is None:
            return
        cur_sample = (
            getattr(self.ctx.state, "current_sample_name", None)
            if getattr(self.ctx, "state", None) is not None
            else None
        )
        rois = extract_viewer_rois_by_sample(
            self.ctx.viewer,
            default_scale=self._effective_scale(),
            active_samples=self._active_scope_samples(),
            scope_mode=self._scope_mode,
            current_sample=cur_sample,
        )
        if rois:
            self._select_area_mode_silent("Custom Drawn / JSON ROIs")
        self.set_rois(rois, source_mode="Custom Drawn / JSON ROIs" if rois else None)

    def draw_inclusion_polygon(self) -> Any:
        """Activate polygon drawing on the ``Density Inclusion ROIs`` napari shapes layer."""
        self._select_area_mode_silent("Custom Drawn / JSON ROIs")
        layer = self._get_or_create_shapes_layer(
            "Density Inclusion ROIs",
            edge_color="#00E5FF",
            face_color=[0.0, 0.9, 1.0, 0.15],
        )
        if layer is None:
            self.lbl_roi_status.setText(
                "No napari viewer connected; use Auto Concave Hull or Import JSON."
            )
            return None
        try:
            layer.mode = "add_polygon"
        except Exception:
            pass
        return layer

    def draw_exclusion_hole(self) -> Any:
        """Activate polygon drawing on the ``Density Exclusion Holes`` napari shapes layer."""
        self._select_area_mode_silent("Custom Drawn / JSON ROIs")
        layer = self._get_or_create_shapes_layer(
            "Density Exclusion Holes",
            edge_color="#FF5252",
            face_color=[1.0, 0.32, 0.32, 0.20],
        )
        if layer is None:
            self.lbl_roi_status.setText(
                "No napari viewer connected; use Auto Intensity Mask or Import JSON."
            )
            return None
        try:
            layer.mode = "add_polygon"
        except Exception:
            pass
        return layer

    def _push_rois_to_viewer(self, rois: Sequence[ROISpec]) -> None:
        if self.ctx is None or getattr(self.ctx, "viewer", None) is None:
            return
        viewer = self.ctx.viewer
        eff = self._effective_scale()
        bounds_map = _collect_viewer_sample_bounds(viewer, default_scale=eff)

        incl_lyr = None
        excl_lyr = None
        has_incl = any(r.inclusion_polygons for r in rois)
        has_excl = any(r.exclusion_polygons for r in rois)

        self._syncing_viewer = True
        try:
            if has_incl:
                incl_lyr = self._get_or_create_shapes_layer(
                    "Density Inclusion ROIs",
                    edge_color="#00E5FF",
                    face_color=[0.0, 0.9, 1.0, 0.15],
                )
            if has_excl:
                excl_lyr = self._get_or_create_shapes_layer(
                    "Density Exclusion Holes",
                    edge_color="#FF5252",
                    face_color=[1.0, 0.32, 0.32, 0.20],
                )

            incl_sc, incl_tr = (
                _layer_scale_and_translate(incl_lyr, eff)
                if incl_lyr is not None
                else ((eff, eff), (0.0, 0.0))
            )
            excl_sc, excl_tr = (
                _layer_scale_and_translate(excl_lyr, eff)
                if excl_lyr is not None
                else ((eff, eff), (0.0, 0.0))
            )

            def _to_canvas(
                poly: np.ndarray,
                b_entry: Optional[Dict[str, Any]],
                l_sc: Tuple[float, float],
                l_tr: Tuple[float, float],
            ) -> np.ndarray:
                arr = np.asarray(poly, dtype=float)[:, :2]
                if b_entry is None:
                    return arr
                b_sy, b_sx = b_entry["scale"]
                b_ty, b_tx = b_entry["translate"]
                out = np.empty_like(arr, dtype=float)
                out[:, 0] = (arr[:, 0] * b_sy + b_ty - l_tr[0]) / l_sc[0]
                out[:, 1] = (arr[:, 1] * b_sx + b_tx - l_tr[1]) / l_sc[1]
                return out

            incl_all: List[np.ndarray] = []
            excl_all: List[np.ndarray] = []
            for r in rois:
                b_entry = _match_bounds_for_sample(bounds_map, r.sample)
                for p in r.inclusion_polygons:
                    incl_all.append(_to_canvas(p, b_entry, incl_sc, incl_tr))
                for p in r.exclusion_polygons:
                    excl_all.append(_to_canvas(p, b_entry, excl_sc, excl_tr))

            if incl_lyr is not None:
                incl_lyr.data = incl_all
            if excl_lyr is not None:
                excl_lyr.data = excl_all
            elif not excl_all:
                for lyr in getattr(viewer, "layers", []):
                    if getattr(lyr, "name", "") == "Density Exclusion Holes":
                        lyr.data = []
        finally:
            self._syncing_viewer = False

    def run_auto_concave_hull(self) -> List[ROISpec]:
        """Generate concave-hull inclusion and hole ROIs per sample from cell coordinates."""
        if self.df is None or self.df.empty:
            return []
        s_col = find_sample_column(self.df) or COL_SAMPLE
        alpha = float(self.spin_alpha.value())
        new_rois: List[ROISpec] = []
        if s_col in self.df.columns:
            for sample_name, sub in self.df.groupby(s_col, sort=False):
                incl_polys, excl_polys = _concave_hull_region_compat(sub, alpha_ratio=alpha)
                if incl_polys:
                    new_rois.append(
                        ROISpec(
                            name=f"{sample_name} Concave Hull",
                            sample=str(sample_name),
                            inclusion_polygons=incl_polys,
                            exclusion_polygons=excl_polys,
                            microns_per_pixel=None,
                        )
                    )
        else:
            incl_polys, excl_polys = _concave_hull_region_compat(self.df, alpha_ratio=alpha)
            if incl_polys:
                new_rois.append(
                    ROISpec(
                        name="Tissue Concave Hull",
                        sample=None,
                        inclusion_polygons=incl_polys,
                        exclusion_polygons=excl_polys,
                        microns_per_pixel=None,
                    )
                )
        self._select_area_mode_silent("Auto Concave Hull")
        self.set_rois(new_rois, source_mode="Auto Concave Hull")
        self._push_rois_to_viewer(new_rois)
        iris_log(
            "IRIS-Analyzer",
            "Cell Density",
            f"Generated {len(new_rois)} concave-hull ROI(s) (alpha={alpha:.2f}).",
            flush=True,
        )
        return new_rois

    def sync_viewer_boundary_rois(self) -> List[ROISpec]:
        """Build per-sample ROIs from Viewer ``Boundary - {sample}`` and QC exclusion masks."""
        viewer = getattr(self.ctx, "viewer", None) if self.ctx is not None else None
        state = getattr(self.ctx, "state", None) if self.ctx is not None else None

        boundary_map: Dict[str, List[np.ndarray]] = {}
        boundary_raw_names: Dict[str, str] = {}
        excl_mask_map: Dict[str, np.ndarray] = {}

        if viewer is not None:
            for lyr in getattr(viewer, "layers", []):
                lname = str(getattr(lyr, "name", "") or "").strip()
                meta = getattr(lyr, "metadata", None)
                ltype = meta.get("layer_type") if isinstance(meta, dict) else None
                if lname.startswith("Boundary - ") or ltype == "tissue_boundary":
                    sname = (
                        str(meta.get("sample_name")).strip()
                        if isinstance(meta, dict) and meta.get("sample_name")
                        else lname[len("Boundary - ") :].strip()
                    )
                    data = getattr(lyr, "data", None)
                    if data is not None and len(data) > 0:
                        polys = [
                            np.asarray(p, dtype=float)[:, :2]
                            for p in data
                            if p is not None and np.asarray(p).ndim == 2 and len(p) >= 3
                        ]
                        if polys:
                            nkey = normalize_sample_key(sname)
                            boundary_map[nkey] = polys
                            boundary_raw_names[nkey] = sname
                elif lname.startswith("Artifact Exclusion Mask") or ltype == "artifact_exclusion":
                    sname = (
                        str(meta.get("sample_name")).strip()
                        if isinstance(meta, dict) and meta.get("sample_name")
                        else lname.replace("Artifact Exclusion Mask - ", "").strip()
                    )
                    arr = getattr(lyr, "data", None)
                    if arr is not None:
                        excl_mask_map[normalize_sample_key(sname)] = np.asarray(arr) > 0

        if state is not None and isinstance(getattr(state, "exclusion_masks", None), dict):
            for sname, arr in state.exclusion_masks.items():
                if arr is not None:
                    excl_mask_map[normalize_sample_key(sname)] = np.asarray(arr) > 0

        use_qc = bool(self.chk_subtract_qc.isChecked())
        active_samples = self._active_scope_samples()
        if not active_samples:
            active_samples = list(boundary_raw_names.values())

        new_rois: List[ROISpec] = []
        alpha = float(self.spin_alpha.value())
        s_col = find_sample_column(self.df) if self.df is not None and not self.df.empty else None

        for sname in active_samples:
            nkey = normalize_sample_key(sname)
            incl_polys = list(boundary_map.get(nkey, []))
            excl_polys: List[np.ndarray] = []
            if use_qc and nkey in excl_mask_map:
                excl_polys = _binary_mask_to_polygons(excl_mask_map[nkey])

            if not incl_polys and excl_polys and self.df is not None and not self.df.empty:
                if s_col and s_col in self.df.columns:
                    sub = self.df[self.df[s_col].astype(str) == str(sname)]
                else:
                    sub = self.df
                if len(sub) >= 3:
                    hull_incl, hull_excl = _concave_hull_region_compat(sub, alpha_ratio=alpha)
                    incl_polys = hull_incl
                    excl_polys = list(hull_excl) + excl_polys

            if incl_polys:
                new_rois.append(
                    ROISpec(
                        name=f"{sname} Boundary",
                        sample=sname,
                        inclusion_polygons=incl_polys,
                        exclusion_polygons=excl_polys,
                        microns_per_pixel=None,
                    )
                )

        self._select_area_mode_silent("Viewer Boundary & QC Mask")
        self.set_rois(new_rois, source_mode="Viewer Boundary & QC Mask" if new_rois else None)
        if not new_rois:
            self.lbl_roi_status.setText(
                "No Viewer Boundary or QC Mask found; fallback is Auto Concave Hull."
            )
        return new_rois

    def run_auto_tissue_mask(self) -> List[ROISpec]:
        """Generate intensity-based tissue inclusion and lumen hole ROIs."""
        state = getattr(self.ctx, "state", None) if self.ctx is not None else None
        images: Dict[str, np.ndarray] = {}
        if state is not None:
            multi = getattr(state, "multi_sample_images", None) or {}
            if multi:
                images = {str(k): v for k, v in multi.items()}
            elif getattr(state, "raw_image", None) is not None:
                s_name = getattr(state, "current_sample_name", None) or "Sample_1"
                images = {str(s_name): state.raw_image}

        if images and (
            self.df is not None or self._scope_mode in (SCOPE_ACTIVE, SCOPE_SELECTED)
        ):
            if self.df is not None and self.df.empty:
                images = {}
            elif self._scope_mode in (SCOPE_ACTIVE, SCOPE_SELECTED) and not self._scoped_samples:
                images = {}
            else:
                active = self._active_scope_samples()
                if active:
                    exact = set(active)
                    norm = {normalize_sample_key(s) for s in active if normalize_sample_key(s)}
                    images = {
                        k: v
                        for k, v in images.items()
                        if k in exact or normalize_sample_key(k) in norm
                    }

        if not images:
            self.lbl_roi_status.setText(
                "No raw image in state; use Auto Concave Hull or Import JSON."
            )
            return []

        method = self.combo_thresh.currentText()
        ch_data = self.combo_channel.currentData()
        ch_idx = int(ch_data) if ch_data is not None else max(0, self.combo_channel.currentIndex())
        ch_label = self.combo_channel.currentText() or f"Ch {ch_idx}"

        new_rois: List[ROISpec] = []
        for sample_name, img in images.items():
            incl, excl = generate_intensity_tissue_polygons(
                img,
                channel_idx=ch_idx,
                threshold_method=method,
            )
            if incl:
                new_rois.append(
                    ROISpec(
                        name=f"{sample_name} Tissue Mask",
                        sample=sample_name,
                        inclusion_polygons=incl,
                        exclusion_polygons=excl,
                        microns_per_pixel=None,
                    )
                )
        self._select_area_mode_silent("Auto Intensity Mask")
        self._intensity_key = (ch_idx, method, tuple(sorted(images.keys())))
        self.set_rois(new_rois, source_mode="Auto Intensity Mask" if new_rois else None)
        self._push_rois_to_viewer(new_rois)
        iris_log(
            "IRIS-Analyzer",
            "Cell Density",
            f"Generated {len(new_rois)} intensity tissue ROI(s) ({method}, {ch_label}).",
            flush=True,
        )
        return new_rois

    def _prompt_import_json(self) -> None:
        filepath, _ = QFileDialog.getOpenFileName(
            self,
            "Import ROI Polygons JSON",
            "",
            "JSON Files (*.json)",
        )
        if filepath:
            self.import_regions_from_path(filepath)

    def import_regions_from_path(self, filepath: Union[str, Path]) -> List[ROISpec]:
        """Load ROI inclusion/exclusion polygons from a JSON file."""
        with open(Path(filepath), "r", encoding="utf-8") as fh:
            payload = json.load(fh)

        loaded: List[ROISpec] = []
        if isinstance(payload, dict) and "rois" in payload:
            items = payload["rois"]
        elif isinstance(payload, list):
            items = payload
        elif isinstance(payload, dict) and "vertices" in payload:
            items = [
                {
                    "name": f"{payload.get('sample_name', 'ROI')} Boundary",
                    "sample": payload.get("sample_name"),
                    "inclusion_polygons": [payload["vertices"]],
                    "exclusion_polygons": payload.get("exclusion_polygons", []),
                    "microns_per_pixel": payload.get("scale"),
                }
            ]
        else:
            items = []

        for idx, item in enumerate(items):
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
                )
            )
        if loaded:
            self._select_area_mode_silent("Custom Drawn / JSON ROIs")
        self.set_rois(loaded, source_mode="Custom Drawn / JSON ROIs" if loaded else None)
        self._push_rois_to_viewer(loaded)
        iris_log(
            "IRIS-Analyzer",
            "Cell Density",
            f"Imported {len(loaded)} ROI(s) from {Path(filepath).name}.",
            flush=True,
        )
        return loaded

    def compute_density(self) -> Optional[DensityResult]:
        """Execute calibrated spatial density calculation and update preview and Studio."""
        if self.df is None or self.df.empty:
            self._render_preview()
            return None

        choices = CALIBRATED_UNIT_CHOICES if self.scale_calibrated else UNCALIBRATED_UNIT_CHOICES
        idx = self.combo_unit.currentIndex()
        if 0 <= idx < len(choices) and self.combo_unit.currentText() == choices[idx][0]:
            unit_code = choices[idx][1]
        else:
            unit_code = density_unit_code_from_label(
                self.combo_unit.currentText(),
                calibrated=self.scale_calibrated,
            )

        area_mode = self.combo_area_mode.currentText()
        if self._roi_source_mode == "explicit" and self.rois:
            effective_rois = self._filter_rois_for_scope(self.rois)
        elif area_mode == "Viewer Boundary & QC Mask":
            self.sync_viewer_boundary_rois()
            effective_rois = self._filter_rois_for_scope(self.rois)
        elif area_mode == "Auto Intensity Mask":
            ch_data = self.combo_channel.currentData()
            ch_idx = int(ch_data) if ch_data is not None else max(0, self.combo_channel.currentIndex())
            method = self.combo_thresh.currentText()
            cur_key = (ch_idx, method, tuple(sorted(self._active_scope_samples())))
            if (
                self._roi_source_mode != "Auto Intensity Mask"
                or not self.rois
                or self._intensity_key != cur_key
            ):
                self.run_auto_tissue_mask()
            effective_rois = self._filter_rois_for_scope(self.rois)
        elif area_mode == "Custom Drawn / JSON ROIs":
            if not self.rois:
                self._sync_rois_from_viewer()
            effective_rois = self._filter_rois_for_scope(self.rois)
        else:
            if self._roi_source_mode == "Auto Concave Hull" and self.rois:
                effective_rois = self._filter_rois_for_scope(self.rois)
            else:
                effective_rois = []

        eff_scale = self._effective_scale()
        rois_arg: Optional[List[ROISpec]] = None
        if effective_rois:
            if self.scale_calibrated:
                rois_arg = effective_rois
            else:
                rois_arg = [
                    ROISpec(
                        name=r.name,
                        sample=r.sample,
                        inclusion_polygons=r.inclusion_polygons,
                        exclusion_polygons=r.exclusion_polygons,
                        microns_per_pixel=1.0,
                    )
                    for r in effective_rois
                ]

        self.last_result = compute_cell_density(
            self.df,
            cell_type_col=self.celltype_col,
            scale_factor=eff_scale,
            rois=rois_arg,
            image_shapes=None,
            group_map=None,
            unit=unit_code,
        )
        n_rois = int(self.last_result.metadata.get("n_rois", 0))
        n_cells = int(self.last_result.metadata.get("n_cells", 0))
        n_samples = int(self.last_result.metadata.get("n_samples", 0))
        iris_log(
            "IRIS-Analyzer",
            "Cell Density",
            f"Computed density ({self.last_result.unit_label}, mode={area_mode}): "
            f"{n_rois} ROI(s), {n_samples} sample(s), {n_cells:,} cells.",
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
            ax.set_facecolor("#14161d")
            ax.text(
                0.5,
                0.5,
                "Load data and click 'Compute Density' to view densities.",
                color="#888888",
                ha="center",
                va="center",
                fontsize=10,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            apply_plot_style(self.figure, [ax], cfg)
            self.canvas.draw_idle()
            return

        rep = self.last_result.replicates_df.copy()
        rep["Density"] = pd.to_numeric(rep["Density"], errors="coerce")
        sub_rep = rep[
            rep["cell_type"].isin(self.last_result.cell_types)
            & np.isfinite(rep["Density"].to_numpy(dtype=float))
        ]
        if sub_rep.empty:
            cfg = PlotStyleConfig(theme="IRIS Dark")
            ax.text(0.5, 0.5, "No finite density values.", color="#888888", ha="center", va="center")
            ax.set_xticks([])
            ax.set_yticks([])
            apply_plot_style(self.figure, [ax], cfg)
            self.canvas.draw_idle()
            return

        means = (
            sub_rep.groupby("cell_type", observed=True)["Density"]
            .mean()
            .sort_values(ascending=False)
            .head(8)
        )
        cats = list(means.index)
        cfg = build_styled_plot_config(self.ctx, cats, theme="IRIS Dark")
        colors = resolve_category_colors(cats, cfg)
        ax.bar(
            cats,
            means.to_numpy(dtype=float),
            color=[colors[c] for c in cats],
            edgecolor="#FFFFFF",
            linewidth=0.7,
        )
        ax.set_xticks(range(len(cats)))
        ax.set_xticklabels(cats, rotation=30, ha="right")
        ax.set_ylabel(self.last_result.unit_label)
        ax.set_title("Mean Cell-Type Density")

        apply_plot_style(self.figure, [ax], cfg)
        try:
            self.figure.tight_layout()
        except Exception:
            pass
        self.canvas.draw_idle()

    def open_popup_window(self) -> Optional[CellDensityStudioDialog]:
        """Open or focus the interactive ``CellDensityStudioDialog`` Figure Studio window."""
        if self.last_result is None and self.df is not None and not self.df.empty:
            self.compute_density()
        if self.last_result is None:
            QMessageBox.information(
                self,
                "No Density Data",
                "Load single-cell data and run Compute Density first.",
            )
            return None

        if self.popup_dialog is None:
            self.popup_dialog = CellDensityStudioDialog(
                self.last_result,
                ctx=self.ctx,
                parent=self.window(),
            )
        else:
            self.popup_dialog.update_data(self.last_result, ctx=self.ctx)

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


__all__ = [
    "AREA_MODE_CHOICES",
    "CALIBRATED_UNIT_CHOICES",
    "UNCALIBRATED_UNIT_CHOICES",
    "DENSITY_UNIT_CHOICES",
    "normalize_sample_key",
    "resolve_scoped_samples",
    "filter_rois_for_samples",
    "resolve_ctx_celltype_colors",
    "build_styled_plot_config",
    "extract_viewer_roi_polygons",
    "extract_viewer_rois_by_sample",
    "density_unit_code_from_label",
    "CellDensityStudioDialog",
    "CellDensityWidget",
]
