"""IRIS Cell Density Dock Widget and Figure Studio Dialog.

- Tissue area modes: Auto Concave Hull, Viewer Boundary & QC Mask, Auto Intensity Mask, and Custom/JSON ROIs
- Multi-sample TMA world-space ROI offset and scale synchronization
- Shared phenotype color resolution from Viewer state, ColorService, and Legend
- Multi-tab Figure Studio with sample overview, cell-type distribution, heatmap, and summary tables
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import matplotlib.axes
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from qtpy.QtCore import Signal
from qtpy.QtWidgets import (
    QAction,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMenu,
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
import iris_analyzer.graph as _graph_mod
from iris_analyzer.density import (
    DensityResult,
    ROISpec,
    aggregate_sample_densities_by_type,
    build_shapely_region,
    compute_cell_density,
    generate_concave_hull_polygon,
    generate_intensity_tissue_mask_and_polygons,
    generate_mask_roi_polygons,
    load_boundary_json_rois,
    load_tissue_mask_bundle,
    save_tissue_mask_bundle,
)
from iris_analyzer.graph import compute_clipped_voronoi_cells
from iris_common.engine.statistics import infer_sample_group_map
from iris_common.logging import iris_log
from iris_common.schema import (
    CANONICAL_CELLTYPE_PALETTE,
    COL_CELL_TYPE,
    COL_SAMPLE,
    COL_X,
    COL_Y,
    X_COORD_ALIASES,
    Y_COORD_ALIASES,
    ensure_canonical_dataframe,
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
    configure_dark_comboboxes,
    configure_independent_window,
    create_section_card,
    style_section_header,
)

_SAMPLE_EXT_RE = re.compile(r"(?:\.ome)?\.tiff?$", re.IGNORECASE)
_SAMPLE_ROLE_RE = re.compile(r"(?:_image|_mask)$", re.IGNORECASE)

try:
    from napari.utils.colormaps import Colormap as _NapariColormap
except ImportError:
    _NapariColormap = None

GEOMETRY_AUTO = "Auto (Mask -> Voronoi -> Centroid)"
GEOMETRY_MASK = "Nuclear Segmentation Mask"
GEOMETRY_VORONOI = "Voronoi Diagram (Cells)"
GEOMETRY_CENTROID = "Centroid Points"
DENSITY_GEOMETRY_CHOICES: Tuple[str, ...] = (
    GEOMETRY_MASK,
    GEOMETRY_VORONOI,
)
RENDER_GEOMETRY_CHOICES: Tuple[str, ...] = (
    GEOMETRY_MASK,
    GEOMETRY_VORONOI,
    GEOMETRY_CENTROID,
)
_NULL_TYPE_STRINGS = {"", "nan", "none", "<na>"}


def _resolve_state_active_df(state: Any) -> Optional[pd.DataFrame]:
    """Resolve active cohort DataFrame from *state* (master_df -> features_df -> current_mapped_df)."""
    if state is None:
        return None
    fn = getattr(state, "get_active_df", None)
    if callable(fn):
        res = fn()
        if res is not None:
            return res
    for attr in ("master_df", "features_df", "current_mapped_df"):
        cand = getattr(state, attr, None)
        if isinstance(cand, pd.DataFrame) and not cand.empty:
            return cand
    for attr in ("master_df", "features_df", "current_mapped_df"):
        cand = getattr(state, attr, None)
        if cand is not None:
            return cand
    return None


def _resolve_state_active_adata(state: Any) -> Any:
    """Resolve active cohort AnnData from *state* (master_adata -> features_adata)."""
    if state is None:
        return None
    fn = getattr(state, "get_active_adata", None)
    if callable(fn):
        res = fn()
        if res is not None:
            return res
    master_ad = getattr(state, "master_adata", None)
    if master_ad is not None:
        return master_ad
    return getattr(state, "features_adata", None)


def _resolve_state_active_data(state: Any) -> Any:
    """Resolve active cohort DataFrame or AnnData fallback from *state*."""
    df = _resolve_state_active_df(state)
    if df is not None:
        return df
    return _resolve_state_active_adata(state)


def _coerce_df_input(data: Any) -> Optional[pd.DataFrame]:
    """Coerce a DataFrame or AnnData input into a canonical DataFrame without densifying sparse X."""
    if data is None:
        return None
    if isinstance(data, pd.DataFrame):
        return data
    try:
        from iris_common.anndata_io import is_anndata

        if is_anndata(data):
            return ensure_canonical_dataframe(
                data,
                inplace=False,
                include_markers=False,
                clean_sample_names=True,
            )
    except ImportError:
        pass
    if hasattr(data, "obs") and hasattr(data, "n_obs"):
        return ensure_canonical_dataframe(
            data,
            inplace=False,
            include_markers=False,
            clean_sample_names=True,
        )
    return data

_AUTO_GEOMETRY_ALIASES: set[str] = {
    "auto",
    GEOMETRY_AUTO.lower(),
    "auto (mask or voronoi)",
    "auto (mask -> voronoi)",
    "auto (mask -> voronoi -> centroid) + hop lines",
    "auto (mask or voronoi) + hop lines",
    "auto + hop lines",
}

_GEOMETRY_ALIASES: Dict[str, str] = {
    GEOMETRY_MASK: GEOMETRY_MASK,
    GEOMETRY_MASK.lower(): GEOMETRY_MASK,
    "segmentation mask": GEOMETRY_MASK,
    "nuclear mask": GEOMETRY_MASK,
    "mask": GEOMETRY_MASK,
    "nuclear mask + hop lines": GEOMETRY_MASK,
    "segmentation mask + hop lines": GEOMETRY_MASK,
    GEOMETRY_VORONOI: GEOMETRY_VORONOI,
    GEOMETRY_VORONOI.lower(): GEOMETRY_VORONOI,
    "voronoi": GEOMETRY_VORONOI,
    "voronoi cells + hop lines": GEOMETRY_VORONOI,
    GEOMETRY_CENTROID: GEOMETRY_CENTROID,
    GEOMETRY_CENTROID.lower(): GEOMETRY_CENTROID,
    "centroids": GEOMETRY_CENTROID,
    "centroids + hop lines": GEOMETRY_CENTROID,
}


def is_auto_geometry_alias(text: Optional[str]) -> bool:
    """Return True if *text* represents a legacy automatic geometry selector string."""
    if not text:
        return True
    return str(text).strip().lower() in _AUTO_GEOMETRY_ALIASES


def select_best_available_geometry(
    ctx: Any,
    df: Optional[Any] = None,
    *,
    scoped_samples: Sequence[str] = (),
) -> str:
    """Select best available explicit geometry: Nuclear Mask -> Voronoi -> Centroid."""
    coerced_df = _coerce_df_input(df)
    samples = resolve_scoped_samples(coerced_df, scoped_samples, ctx=ctx)
    total_cands = max(1, len(samples))
    if ctx is not None:
        state = getattr(ctx, "state", None)
        mosaic_slots = getattr(state, "mosaic_core_slots", None) if state is not None else None
        if isinstance(mosaic_slots, dict) and mosaic_slots:
            check_names = samples if samples else list(mosaic_slots.keys())
            for sname in check_names:
                slot = mosaic_slots.get(sname)
                if isinstance(slot, dict) and int(slot.get("max_local_id", 0)) > 0:
                    return GEOMETRY_MASK
        if samples:
            for sname in samples:
                if _sample_has_nuclear_mask_fast(ctx, sname, total_candidates=total_cands):
                    return GEOMETRY_MASK
        elif _sample_has_nuclear_mask_fast(ctx, None, total_candidates=1):
            return GEOMETRY_MASK
        elif state is not None:
            if _has_positive_mask_fast(getattr(state, "current_mask", None)):
                return GEOMETRY_MASK
            masks_map = getattr(state, "masks_map", None)
            if isinstance(masks_map, dict):
                for marr in masks_map.values():
                    if _has_positive_mask_fast(marr):
                        return GEOMETRY_MASK

    eff_df = coerced_df
    if (eff_df is None or (isinstance(eff_df, pd.DataFrame) and eff_df.empty)) and ctx is not None:
        state = getattr(ctx, "state", None)
        if state is not None:
            cand_df = _coerce_df_input(_resolve_state_active_data(state))
            if isinstance(cand_df, pd.DataFrame) and not cand_df.empty:
                eff_df = cand_df

    viewer = getattr(ctx, "viewer", None) if ctx is not None else None
    can_shapes = viewer is None or hasattr(viewer, "add_shapes")
    if isinstance(eff_df, pd.DataFrame) and not eff_df.empty and can_shapes:
        if COL_X in eff_df.columns and COL_Y in eff_df.columns:
            xs = pd.to_numeric(eff_df[COL_X], errors="coerce").to_numpy(dtype=np.float64)
            ys = pd.to_numeric(eff_df[COL_Y], errors="coerce").to_numpy(dtype=np.float64)
            if np.any(np.isfinite(xs) & np.isfinite(ys)):
                return GEOMETRY_VORONOI
        else:
            try:
                canon = ensure_canonical_dataframe(
                    eff_df.iloc[:64], inplace=False, require_coordinates=False
                )
                if COL_X in canon.columns and COL_Y in canon.columns:
                    return GEOMETRY_VORONOI
            except Exception:
                pass
    return GEOMETRY_CENTROID


def normalize_render_geometry(
    text: Optional[str],
    *,
    ctx: Any = None,
    df: Optional[pd.DataFrame] = None,
    scoped_samples: Sequence[str] = (),
) -> str:
    """Map current or legacy geometry labels to canonical ``RENDER_GEOMETRY_CHOICES``."""
    if is_auto_geometry_alias(text):
        if ctx is not None or df is not None:
            return select_best_available_geometry(ctx, df, scoped_samples=scoped_samples)
        return GEOMETRY_VORONOI
    cleaned = str(text).strip()
    if cleaned in _GEOMETRY_ALIASES:
        return _GEOMETRY_ALIASES[cleaned]
    matched = _GEOMETRY_ALIASES.get(cleaned.lower())
    if matched is not None:
        return matched
    if ctx is not None or df is not None:
        return select_best_available_geometry(ctx, df, scoped_samples=scoped_samples)
    return GEOMETRY_VORONOI


class _GeometryComboBox(QComboBox):
    """QComboBox resolving legacy auto and geometry aliases into 3 explicit choices."""

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        auto_resolver: Optional[Callable[[], str]] = None,
        choice_map: Optional[Dict[str, str]] = None,
        on_user_select: Optional[Callable[[bool], None]] = None,
    ) -> None:
        super().__init__(parent)
        self._auto_resolver: Optional[Callable[[], str]] = auto_resolver
        self._choice_map: Dict[str, str] = dict(choice_map or {})
        self._on_user_select: Optional[Callable[[bool], None]] = on_user_select
        self._programmatic_auto: bool = False
        self.activated.connect(self._on_user_activated)

    def configure_geometry_sync(
        self,
        *,
        auto_resolver: Optional[Callable[[], str]] = None,
        choice_map: Optional[Dict[str, str]] = None,
        on_user_select: Optional[Callable[[bool], None]] = None,
    ) -> None:
        """Bind context-aware auto geometry resolution and user-override callback."""
        self._auto_resolver = auto_resolver
        if choice_map is not None:
            self._choice_map = dict(choice_map)
        self._on_user_select = on_user_select

    def _on_user_activated(self, _index: int) -> None:
        if not self._programmatic_auto and self._on_user_select is not None:
            self._on_user_select(True)

    def set_auto_selection_text(self, resolved_base_geometry: str) -> None:
        """Update displayed selection programmatically without marking explicit override."""
        target = self._choice_map.get(resolved_base_geometry, resolved_base_geometry)
        self._programmatic_auto = True
        prev = self.blockSignals(True)
        try:
            super().setCurrentText(target)
        finally:
            self.blockSignals(prev)
            self._programmatic_auto = False

    def setCurrentText(self, text: str) -> None:
        if is_auto_geometry_alias(text):
            base = self._auto_resolver() if callable(self._auto_resolver) else GEOMETRY_VORONOI
            target = self._choice_map.get(base, base)
            is_explicit = False
        else:
            norm = normalize_render_geometry(text)
            target = self._choice_map.get(norm, norm)
            is_explicit = True
        if self._on_user_select is not None and not self._programmatic_auto:
            self._on_user_select(is_explicit)
        super().setCurrentText(target)

    def setCurrentIndex(self, index: int) -> None:
        if (
            self._on_user_select is not None
            and not self._programmatic_auto
            and not self.signalsBlocked()
        ):
            self._on_user_select(True)
        super().setCurrentIndex(index)


AREA_MODE_TUTORIAL_TOOLTIP = (
    "Choose how viable tissue area is measured: Auto Concave Hull wraps cell coordinates, "
    "Viewer Boundary & QC Mask uses saved boundaries minus excluded artifact/necrosis masks, "
    "Tissue QC Compartments measures each non-excluded painted or predicted region, "
    "Auto Intensity Mask thresholds fluorescence channels, and Custom Drawn / JSON ROIs uses manual polygons."
)

AREA_MODE_CHOICES: Tuple[str, ...] = (
    "Auto Concave Hull",
    "Viewer Boundary & QC Mask",
    "Tissue QC Compartments (Annotated Regions)",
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
    df: Optional[Any],
    scoped_samples: Sequence[str] = (),
    ctx: Any = None,
) -> List[str]:
    """Resolve active sample IDs from scoped DataFrame/AnnData, scope bar selection, or context."""
    coerced_df = _coerce_df_input(df)
    if coerced_df is not None and isinstance(coerced_df, pd.DataFrame) and not coerced_df.empty:
        s_col = find_sample_column(coerced_df) or COL_SAMPLE
        if s_col in coerced_df.columns:
            vals = [
                str(v).strip()
                for v in coerced_df[s_col].dropna().unique().tolist()
                if str(v).strip()
            ]
            if vals:
                return vals
    if coerced_df is not None and isinstance(coerced_df, pd.DataFrame) and coerced_df.empty:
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
    """Resolve custom cell-type hex colors from legend_widget, color_svc, state, and canonical palette.

    - Reads ``ctx.legend_widget.ref_ct_rows``, ``ctx.color_svc``, ``ctx.state.celltype_colors``,
      and optional ``AnnData``/``DataFrame`` state metadata
    - Falls back to ``CANONICAL_CELLTYPE_PALETTE`` ordered over sorted valid category names
    - Returns ``{category: hex_color}`` for matched entries when *categories* is provided
    """
    if ctx is None:
        return {}

    lookup: Dict[str, str] = {}

    def _store(name: object, color_val: Any) -> None:
        clean = str(name or "").strip()
        if not clean or clean.lower() in _NULL_TYPE_STRINGS:
            return
        hex_c = _safe_to_hex(color_val)
        if hex_c:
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
        seen_adata_ids: set[int] = set()
        for adata_cand in (
            _resolve_state_active_adata(state),
            getattr(state, "master_adata", None),
            getattr(state, "features_adata", None),
        ):
            if adata_cand is None or id(adata_cand) in seen_adata_ids or not hasattr(adata_cand, "uns"):
                continue
            seen_adata_ids.add(id(adata_cand))
            uns_map = adata_cand.uns if isinstance(adata_cand.uns, dict) else {}
            iris_uns = uns_map.get("iris", {})
            for cand_map in (
                iris_uns.get("celltype_colors") if isinstance(iris_uns, dict) else None,
                uns_map.get("celltype_colors"),
            ):
                if isinstance(cand_map, dict):
                    for k, v in cand_map.items():
                        _store(k, v)

    if categories is None:
        return lookup

    if color_svc is not None and callable(getattr(color_svc, "resolve_celltype_palette", None)):
        try:
            pal_map = color_svc.resolve_celltype_palette(categories, persist=False)
            if isinstance(pal_map, dict):
                for k, v in pal_map.items():
                    if str(k) not in lookup and str(k).lower() not in lookup:
                        _store(k, v)
        except Exception:
            pass

    ordered_fallback_types: List[str] = []
    if state is not None:
        cand_df = _coerce_df_input(_resolve_state_active_data(state))
        if isinstance(cand_df, pd.DataFrame) and not cand_df.empty:
            pref_col = str(getattr(state, "selected_phenotype_col", "") or COL_CELL_TYPE)
            ct_col = pref_col if pref_col in cand_df.columns else (
                COL_CELL_TYPE if COL_CELL_TYPE in cand_df.columns else ""
            )
            if ct_col:
                ordered_fallback_types = sorted(
                    {
                        s
                        for s in (
                            str(v).strip()
                            for v in cand_df[ct_col].dropna().unique().tolist()
                        )
                        if s and s.lower() not in _NULL_TYPE_STRINGS
                    }
                )
    if not ordered_fallback_types and (color_svc is not None or state is not None):
        ordered_fallback_types = sorted(
            {
                s
                for s in (
                    str(cat).strip()
                    for cat in categories
                    if cat is not None and not (isinstance(cat, float) and np.isnan(cat))
                )
                if s and s.lower() not in _NULL_TYPE_STRINGS
            }
        )
    for idx, ct_name in enumerate(ordered_fallback_types):
        if ct_name not in lookup and ct_name.lower() not in lookup:
            _store(ct_name, CANONICAL_CELLTYPE_PALETTE[idx % len(CANONICAL_CELLTYPE_PALETTE)])

    resolved: Dict[str, str] = {}
    for cat in categories:
        s_cat = str(cat)
        stripped = s_cat.strip()
        if not stripped or stripped.lower() in _NULL_TYPE_STRINGS:
            continue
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
    buffer_px: float = 0.0,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Return ``(inclusion_polygons, exclusion_polygons)`` using multi-island hull if present."""
    region_fn = getattr(_density_engine, "generate_concave_hull_region", None)
    if callable(region_fn):
        return region_fn(points_or_df, alpha_ratio=alpha_ratio, buffer_px=buffer_px)
    poly = generate_concave_hull_polygon(
        points_or_df, alpha_ratio=alpha_ratio, buffer_px=buffer_px
    )
    return ([poly] if len(poly) >= 3 else []), []


def _resolve_sample_file_entry(state: Any, sample_name: Optional[str]) -> Any:
    """Resolve ``state.file_map`` entry for *sample_name* by exact or normalized key."""
    if state is None or not sample_name:
        return None
    file_map = getattr(state, "file_map", None)
    if not isinstance(file_map, dict) or not file_map:
        return None
    sname = str(sample_name).strip()
    if sname in file_map:
        return file_map[sname]
    norm_s = normalize_sample_key(sname)
    if norm_s:
        for k, v in file_map.items():
            if normalize_sample_key(k) == norm_s:
                return v
    return None


def _extract_path_from_file_entry(entry: Any) -> Optional[Path]:
    """Extract primary filesystem ``Path`` from a file_map entry (Path, str, or SampleImageSource)."""
    if entry is None:
        return None
    if isinstance(entry, (str, Path)):
        return Path(entry)
    primary = getattr(entry, "primary_path", None)
    if primary is not None:
        return Path(primary)
    paths = getattr(entry, "paths", None)
    if isinstance(paths, (list, tuple)) and paths:
        return Path(paths[0])
    if isinstance(entry, (list, tuple)) and entry and isinstance(entry[0], (str, Path)):
        return Path(entry[0])
    return None


def _resolve_sample_source_and_mask_dirs(
    state: Any, sample_name: Optional[str]
) -> Tuple[Optional[Path], Optional[Path]]:
    """Return ``(image_dir, mask_root)`` for *sample_name* from *state*."""
    if state is None:
        return None, None
    img_path = _extract_path_from_file_entry(_resolve_sample_file_entry(state, sample_name))
    img_dir: Optional[Path] = None
    if img_path is not None:
        img_dir = img_path.parent
    elif getattr(state, "image_dir", None):
        img_dir = Path(state.image_dir)

    mask_root: Optional[Path] = None
    if getattr(state, "saved_masks_dir", None):
        mask_root = Path(state.saved_masks_dir)
    elif getattr(state, "writable_workspace_dir", None):
        mask_root = Path(state.writable_workspace_dir) / "iris_masks"
    return img_dir, mask_root


def _resolve_sample_boundary_json_path(state: Any, sample_name: Optional[str]) -> Optional[Path]:
    """Locate ``<sample>_boundary.json`` alongside the sample image or in the workspace cache."""
    if state is None or not sample_name:
        return None
    sname = str(sample_name).strip()
    nkey = normalize_sample_key(sname)
    names = list(dict.fromkeys(x for x in (sname, nkey) if x))
    if not names:
        return None

    img_dir, _ = _resolve_sample_source_and_mask_dirs(state, sname)
    cand_dirs: List[Path] = []
    bundle_dir = getattr(state, "session_bundle_dir", None)
    for raw_d in (
        (Path(bundle_dir) / "boundaries") if bundle_dir is not None else None,
        img_dir,
        getattr(state, "image_dir", None),
        getattr(state, "writable_workspace_dir", None),
        Path(state.annotation_path).parent if getattr(state, "annotation_path", None) else None,
    ):
        if raw_d is not None:
            p = Path(raw_d)
            if p not in cand_dirs:
                cand_dirs.append(p)

    try:
        from iris_viewer.io.mask_store import resolve_sidecar_read_path
    except ImportError:
        resolve_sidecar_read_path = None

    for cdir in cand_dirs:
        for nm in names:
            sidecar = f"{nm}_boundary.json"
            if callable(resolve_sidecar_read_path):
                found = resolve_sidecar_read_path(cdir, sidecar)
                if found is not None and found.is_file():
                    return found
            direct = cdir / sidecar
            if direct.is_file():
                return direct
    return None


def _load_saved_exclusion_mask_bool(state: Any, sample_name: Optional[str]) -> Optional[np.ndarray]:
    """Load saved boolean ``exclusion_mask.tiff`` for *sample_name* if present."""
    if state is None or not sample_name:
        return None
    if not bool(getattr(state, "apply_artifact_exclusion", True)):
        return None
    try:
        from iris_viewer.io.mask_store import load_exclusion_mask_for_sample
    except ImportError:
        return None
    img_dir, mask_root = _resolve_sample_source_and_mask_dirs(state, sample_name)
    if img_dir is None and mask_root is None:
        return None
    sname = str(sample_name).strip()
    nkey = normalize_sample_key(sname)
    for cand_name in dict.fromkeys(x for x in (sname, nkey) if x):
        try:
            excl_arr, _ = load_exclusion_mask_for_sample(img_dir, cand_name, mask_root=mask_root)
        except Exception:
            excl_arr = None
        if excl_arr is not None:
            excl_bool = np.asarray(excl_arr) > 0
            if np.any(excl_bool):
                return excl_bool
    return None


def _load_saved_annotated_region_mask(
    state: Any, sample_name: Optional[str]
) -> Tuple[Optional[np.ndarray], List[Dict[str, Any]]]:
    """Load saved ``(annotated_regions_mask, region_classes)`` for *sample_name* if present."""
    if state is None or not sample_name:
        return None, []
    try:
        from iris_viewer.io.mask_store import load_annotated_regions_mask_for_sample
    except ImportError:
        return None, []
    img_dir, mask_root = _resolve_sample_source_and_mask_dirs(state, sample_name)
    if img_dir is None and mask_root is None:
        return None, []
    sname = str(sample_name).strip()
    nkey = normalize_sample_key(sname)
    for cand_name in dict.fromkeys(x for x in (sname, nkey) if x):
        try:
            ann_arr, cls_list = load_annotated_regions_mask_for_sample(
                img_dir, cand_name, mask_root=mask_root
            )
        except Exception:
            ann_arr, cls_list = None, []
        if ann_arr is not None and np.any(np.asarray(ann_arr) > 0):
            return np.asarray(ann_arr), list(cls_list or [])
    return None, []


def _coerce_region_class_entries(
    base_classes: Any,
    extra_classes: Sequence[Any] = (),
) -> List[Tuple[int, str, bool]]:
    """Return ordered ``(class_id, name, is_excluded)`` specs from state and saved manifests."""
    combined: List[Any] = []
    if isinstance(base_classes, (list, tuple)):
        combined.extend(base_classes)
    if extra_classes:
        combined.extend(extra_classes)
    try:
        from iris_viewer.engine.artifact_qc import coerce_region_classes

        specs = coerce_region_classes(combined or None)
        return [(int(s.class_id), str(s.name), bool(s.is_excluded)) for s in specs]
    except ImportError:
        pass

    out: Dict[int, Tuple[int, str, bool]] = {
        1: (1, "Valid Tissue", False),
        2: (2, "Artifact/Fold/Bubble", True),
        3: (3, "Necrosis", True),
    }
    for item in combined:
        if isinstance(item, dict):
            cid = int(item.get("class_id", 0) or 0)
            nm = str(item.get("name", "") or "").strip()
            excl = bool(item.get("is_excluded", item.get("isExcluded", False)))
        else:
            cid = int(getattr(item, "class_id", 0) or 0)
            nm = str(getattr(item, "name", "") or "").strip()
            excl = bool(getattr(item, "is_excluded", False))
        if cid > 0 and nm:
            out[cid] = (cid, nm, excl)
    return [out[k] for k in sorted(out.keys())]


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


SPATIAL_OVERLAY_LAYER_TYPE = "spatial_overlay"


def make_transparent_scroll_area(scroll: QScrollArea, content: QWidget) -> None:
    """Configure a QScrollArea and its content widget with a transparent dock surface."""
    scroll.setFrameShape(QFrame.NoFrame)
    vp = scroll.viewport()
    if vp is not None:
        vp.setObjectName("irisScrollViewport")
        vp.setAutoFillBackground(False)
    scroll.setStyleSheet(
        "QScrollArea { border: none; background-color: transparent; }\n"
        "QWidget#irisScrollViewport { background-color: transparent; }"
    )
    content.setObjectName("irisScrollContent")
    content.setAutoFillBackground(False)
    content.setStyleSheet("QWidget#irisScrollContent { background-color: transparent; }")


@dataclass
class SpatialCanvasContext:
    """Resolved Napari canvas alignment, scaling, boundaries, and image dimensions."""

    active_samples: List[str]
    translations: Dict[str, Tuple[float, float]]
    scale_val: float
    calibrated: bool
    clip_polygons_yx_by_sample: Dict[str, List[np.ndarray]]
    image_shapes_by_sample: Dict[str, Tuple[int, int]]
    exclusion_polygons_yx_by_sample: Dict[str, List[np.ndarray]] = field(default_factory=dict)

    def translation_for(self, sample_name: Optional[str]) -> Tuple[float, float]:
        """Return ``(translate_y, translate_x)`` for *sample_name*."""
        if not sample_name:
            return (0.0, 0.0)
        if sample_name in self.translations:
            return self.translations[sample_name]
        return self.translations.get(normalize_sample_key(sample_name), (0.0, 0.0))

    def clip_polygons_for(self, sample_name: Optional[str]) -> Optional[List[np.ndarray]]:
        """Return boundary clip polygons in ``(Y, X)`` px for *sample_name* if present."""
        if not sample_name:
            return None
        if sample_name in self.clip_polygons_yx_by_sample:
            return self.clip_polygons_yx_by_sample[sample_name]
        return self.clip_polygons_yx_by_sample.get(normalize_sample_key(sample_name))

    def exclusion_polygons_for(self, sample_name: Optional[str]) -> Optional[List[np.ndarray]]:
        """Return boundary exclusion hole polygons in ``(Y, X)`` px for *sample_name* if present."""
        if not sample_name:
            return None
        if sample_name in self.exclusion_polygons_yx_by_sample:
            return self.exclusion_polygons_yx_by_sample[sample_name]
        return self.exclusion_polygons_yx_by_sample.get(normalize_sample_key(sample_name))

    def image_shape_for(self, sample_name: Optional[str]) -> Optional[Tuple[int, int]]:
        """Return ``(H, W)`` image dimensions for *sample_name* if known."""
        if not sample_name:
            return None
        if sample_name in self.image_shapes_by_sample:
            return self.image_shapes_by_sample[sample_name]
        return self.image_shapes_by_sample.get(normalize_sample_key(sample_name))


def _resolve_scale_and_calibrated(
    ctx: Any,
    *,
    default_scale: float = 1.0,
    default_calibrated: bool = False,
) -> Tuple[float, bool]:
    """Resolve ``(scale_val, calibrated)`` from control_widget, state, or widget defaults."""
    cw = getattr(ctx, "control_widget", None) if ctx is not None else None
    state = getattr(ctx, "state", None) if ctx is not None else None

    calibrated: Optional[bool] = None
    if cw is not None and callable(getattr(cw, "is_scale_calibrated", None)):
        try:
            res = cw.is_scale_calibrated()
            if isinstance(res, bool):
                calibrated = res
        except Exception:
            pass
    if calibrated is None and state is not None and hasattr(state, "scale_calibrated"):
        calibrated = bool(state.scale_calibrated)
    if calibrated is None:
        calibrated = bool(default_calibrated)

    if not calibrated:
        return 1.0, False

    scale_val: Optional[float] = None
    if cw is not None and hasattr(cw, "spin_scale"):
        try:
            v = float(cw.spin_scale.value())
            if np.isfinite(v) and v > 0.0:
                scale_val = v
        except (TypeError, ValueError):
            pass
    if scale_val is None and state is not None and getattr(state, "scale_factor", None) is not None:
        try:
            v = float(state.scale_factor)
            if np.isfinite(v) and v > 0.0:
                scale_val = v
        except (TypeError, ValueError):
            pass
    if scale_val is None:
        try:
            v = float(default_scale)
            scale_val = v if (np.isfinite(v) and v > 0.0) else 1.0
        except (TypeError, ValueError):
            scale_val = 1.0

    return float(scale_val), True


def _extract_layer_scale_x(layer: Any) -> Optional[float]:
    """Return finite positive ``layer.scale[-1]`` when available."""
    raw_sc = getattr(layer, "scale", None)
    if raw_sc is None:
        return None
    try:
        if len(raw_sc) < 1:
            return None
        val = float(raw_sc[-1])
        return val if (np.isfinite(val) and val > 0.0) else None
    except (TypeError, ValueError, IndexError):
        return None


def _resolve_active_canvas_layer_scale(
    viewer: Any,
    state: Any,
    active_samples: Sequence[str],
) -> Optional[float]:
    """Derive ``scale[-1]`` from active canvas Bounds or raster image layers."""
    active_exact = {str(s).strip() for s in active_samples if str(s).strip()}
    active_norm = {normalize_sample_key(s) for s in active_exact if normalize_sample_key(s)}

    def _matches_active(lyr: Any, sample_hint: Optional[str] = None) -> bool:
        if not active_exact:
            return True
        cand = sample_hint
        if not cand:
            meta = getattr(lyr, "metadata", None)
            if isinstance(meta, dict) and meta.get("sample_name"):
                cand = str(meta["sample_name"]).strip()
            else:
                lname = str(getattr(lyr, "name", "") or "").strip()
                if lname.startswith("Bounds - "):
                    cand = lname[len("Bounds - ") :].strip()
                elif lname.startswith("Boundary - "):
                    cand = lname[len("Boundary - ") :].strip()
                elif " [" in lname and lname.endswith("]"):
                    cand = lname.rsplit(" [", 1)[-1][:-1].strip()
        if not cand:
            return False
        return cand in active_exact or normalize_sample_key(cand) in active_norm

    def _is_canvas_image_or_bounds(lyr: Any) -> Tuple[bool, bool]:
        if lyr is None:
            return False, False
        lname = str(getattr(lyr, "name", "") or "").strip()
        meta = getattr(lyr, "metadata", None)
        ltype = meta.get("layer_type") if isinstance(meta, dict) else None
        if isinstance(meta, dict) and (
            meta.get("iris_neighborhood_overlay") or meta.get("analyzer_tab")
        ):
            return False, False
        if ltype in (
            SPATIAL_OVERLAY_LAYER_TYPE,
            "roi_preview",
            "outer_mask_contour",
            "interaction_edges",
            "niche",
        ):
            return False, False
        if lname.startswith("Bounds - ") or ltype == "bounds":
            return True, True
        if _is_raster_layer(lyr):
            return True, False
        return False, False

    matched_bounds: List[float] = []
    matched_rasters: List[float] = []
    any_bounds: List[float] = []
    any_rasters: List[float] = []
    seen_ids: set[int] = set()

    def _consider(lyr: Any, sample_hint: Optional[str] = None) -> None:
        if lyr is None or id(lyr) in seen_ids:
            return
        seen_ids.add(id(lyr))
        ok, is_bounds = _is_canvas_image_or_bounds(lyr)
        if not ok:
            return
        sc = _extract_layer_scale_x(lyr)
        if sc is None:
            return
        if is_bounds:
            any_bounds.append(sc)
            if _matches_active(lyr, sample_hint):
                matched_bounds.append(sc)
        else:
            any_rasters.append(sc)
            if _matches_active(lyr, sample_hint):
                matched_rasters.append(sc)

    if viewer is not None:
        for lyr in getattr(viewer, "layers", []):
            _consider(lyr)
    if state is not None and isinstance(getattr(state, "sample_layers_map", None), dict):
        for sname, s_layers in state.sample_layers_map.items():
            for lyr in s_layers or ():
                _consider(lyr, str(sname))

    for pool in (matched_bounds, matched_rasters, any_bounds, any_rasters):
        if not pool:
            continue
        for val in pool:
            if abs(val - 1.0) > 1e-6:
                return val
        return pool[0]
    return None


def _extract_image_hw(arr: Any) -> Optional[Tuple[int, int]]:
    """Return ``(H, W)`` from an array-like 2D/3D raster or ``None``."""
    if arr is None or isinstance(arr, (list, tuple)):
        return None
    shape = getattr(arr, "shape", None)
    if shape is None or len(shape) < 2:
        return None
    h, w = int(shape[-2]), int(shape[-1])
    if h > 0 and w > 0:
        return (h, w)
    return None


def _is_raster_layer(layer: Any) -> bool:
    """Return True if *layer* holds a 2D/3D raster image or mask (not Shapes/Points)."""
    if layer is None:
        return False
    if type(layer).__name__ in ("Shapes", "Points"):
        return False
    if hasattr(layer, "shape_type") or hasattr(layer, "face_color"):
        return False
    meta = getattr(layer, "metadata", None)
    if isinstance(meta, dict):
        ltype = meta.get("layer_type")
        if ltype in ("bounds", "tissue_boundary", "centroids", SPATIAL_OVERLAY_LAYER_TYPE, "interaction_edges"):
            return False
    return _extract_image_hw(getattr(layer, "data", None)) is not None


def resolve_spatial_canvas_context(
    ctx: Any,
    tab_key: Optional[str] = None,
    *,
    df: Optional[Any] = None,
    scoped_samples: Sequence[str] = (),
    default_scale: float = 1.0,
    default_calibrated: bool = False,
) -> SpatialCanvasContext:
    """Resolve active canvas samples, translations, scale, boundary polygons, and image shapes."""
    _ = tab_key
    coerced_df = _coerce_df_input(df)
    scale_val, calibrated = _resolve_scale_and_calibrated(
        ctx, default_scale=default_scale, default_calibrated=default_calibrated
    )
    viewer = getattr(ctx, "viewer", None) if ctx is not None else None
    state = getattr(ctx, "state", None) if ctx is not None else None

    canvas_candidates: List[str] = []
    seen_norm: set[str] = set()

    def _add_candidate(raw: object) -> None:
        s = str(raw or "").strip()
        if not s:
            return
        nkey = normalize_sample_key(s)
        if s not in canvas_candidates and nkey not in seen_norm:
            canvas_candidates.append(s)
            if nkey:
                seen_norm.add(nkey)

    if state is not None:
        smap = getattr(state, "sample_layers_map", None)
        if isinstance(smap, dict):
            for k in smap.keys():
                _add_candidate(k)
        mslots = getattr(state, "mosaic_core_slots", None)
        if isinstance(mslots, dict):
            for k in mslots.keys():
                _add_candidate(k)
        multi = getattr(state, "multi_sample_images", None)
        if isinstance(multi, dict):
            for k in multi.keys():
                _add_candidate(k)
        mmap = getattr(state, "masks_map", None)
        if isinstance(mmap, dict):
            for k in mmap.keys():
                _add_candidate(k)
        cur = getattr(state, "current_sample_name", None)
        if cur:
            _add_candidate(cur)

    if viewer is not None:
        for lyr in getattr(viewer, "layers", []):
            lname = str(getattr(lyr, "name", "") or "").strip()
            meta = getattr(lyr, "metadata", None)
            if isinstance(meta, dict):
                ltype = meta.get("layer_type")
                if ltype != SPATIAL_OVERLAY_LAYER_TYPE and meta.get("sample_name"):
                    _add_candidate(meta.get("sample_name"))
            if lname.startswith("Bounds - "):
                _add_candidate(lname[len("Bounds - ") :].strip())
            elif lname.startswith("Boundary - "):
                _add_candidate(lname[len("Boundary - ") :].strip())
            elif lname == "Sample Bounds" or (
                isinstance(meta, dict) and meta.get("layer_type") == "bounds"
            ):
                feat = getattr(lyr, "features", None)
                if feat is not None and "name" in feat:
                    for raw_n in list(feat["name"]):
                        _add_candidate(raw_n)

    df_samples = resolve_scoped_samples(coerced_df, scoped_samples, ctx=ctx)
    if canvas_candidates and df_samples:
        df_exact = set(df_samples)
        df_norm = {normalize_sample_key(s) for s in df_samples if normalize_sample_key(s)}
        matched = [
            s for s in canvas_candidates if s in df_exact or normalize_sample_key(s) in df_norm
        ]
        active_samples = matched if matched else list(df_samples)
    elif canvas_candidates:
        active_samples = (
            []
            if (isinstance(coerced_df, pd.DataFrame) and coerced_df.empty)
            else canvas_candidates
        )
    else:
        active_samples = list(df_samples)

    canvas_layer_scale = _resolve_active_canvas_layer_scale(viewer, state, active_samples)
    if not calibrated:
        if canvas_layer_scale is not None and abs(canvas_layer_scale - 1.0) > 1e-6:
            scale_val = float(canvas_layer_scale)
        else:
            scale_val = 1.0
    elif canvas_layer_scale is not None:
        scale_val = float(canvas_layer_scale)

    all_known_keys = list(dict.fromkeys(list(active_samples) + list(df_samples)))

    translations: Dict[str, Tuple[float, float]] = {}

    def _store_translation(sname: str, tr: Tuple[float, float]) -> None:
        translations[sname] = tr
        nkey = normalize_sample_key(sname)
        if nkey and nkey not in translations:
            translations[nkey] = tr

    mosaic_slots = (
        getattr(state, "mosaic_core_slots", None) if state is not None else None
    )
    if isinstance(mosaic_slots, dict) and mosaic_slots:
        for sname, slot in mosaic_slots.items():
            if not isinstance(slot, dict):
                continue
            tr = (
                (float(slot.get("ty", 0.0)) - float(slot.get("origin_y", 0.0))) * scale_val,
                (float(slot.get("tx", 0.0)) - float(slot.get("origin_x", 0.0))) * scale_val,
            )
            _store_translation(str(sname), tr)

    if viewer is not None:
        for lyr in getattr(viewer, "layers", []):
            lname = str(getattr(lyr, "name", "") or "").strip()
            meta = getattr(lyr, "metadata", None)
            ltype = meta.get("layer_type") if isinstance(meta, dict) else None
            if lname.startswith("Bounds - ") or ltype == "bounds":
                sname = ""
                if isinstance(meta, dict) and meta.get("sample_name"):
                    sname = str(meta.get("sample_name")).strip()
                elif lname.startswith("Bounds - "):
                    sname = lname[len("Bounds - ") :].strip()
                if sname:
                    if sname not in translations and normalize_sample_key(sname) not in translations:
                        _, tr = _layer_scale_and_translate(lyr, default_scale=scale_val)
                        _store_translation(sname, tr)
                else:
                    feat = getattr(lyr, "features", None)
                    data = getattr(lyr, "data", None)
                    meta_slots = (
                        meta.get("mosaic_core_slots")
                        if isinstance(meta, dict) and isinstance(meta.get("mosaic_core_slots"), dict)
                        else {}
                    )
                    if feat is not None and "name" in feat and data is not None:
                        (sy, sx), (lty, ltx) = _layer_scale_and_translate(
                            lyr, default_scale=scale_val
                        )
                        for poly_i, raw_sn in zip(data, list(feat["name"])):
                            sn = str(raw_sn or "").strip()
                            if not sn or sn in translations or normalize_sample_key(sn) in translations:
                                continue
                            m_slot = meta_slots.get(sn)
                            if isinstance(m_slot, dict):
                                tr_m = (
                                    (float(m_slot.get("ty", 0.0)) - float(m_slot.get("origin_y", 0.0))) * sy + lty,
                                    (float(m_slot.get("tx", 0.0)) - float(m_slot.get("origin_x", 0.0))) * sx + ltx,
                                )
                                _store_translation(sn, tr_m)
                                continue
                            pts = np.asarray(poly_i, dtype=float)
                            if pts.ndim == 2 and pts.shape[0] >= 2 and pts.shape[1] >= 2:
                                _store_translation(
                                    sn,
                                    (
                                        float(np.min(pts[:, -2])) * sy + lty,
                                        float(np.min(pts[:, -1])) * sx + ltx,
                                    ),
                                )

    if state is not None and isinstance(getattr(state, "sample_layers_map", None), dict):
        for sname, s_layers in state.sample_layers_map.items():
            if sname in translations or normalize_sample_key(sname) in translations:
                continue
            for lyr in s_layers or ():
                meta = getattr(lyr, "metadata", None)
                if isinstance(meta, dict) and (
                    meta.get("layer_type") == SPATIAL_OVERLAY_LAYER_TYPE
                    or meta.get("mosaic")
                ):
                    continue
                if hasattr(lyr, "translate"):
                    _, tr = _layer_scale_and_translate(lyr, default_scale=scale_val)
                    _store_translation(str(sname), tr)
                    break

    for sname in all_known_keys:
        if sname not in translations:
            nkey = normalize_sample_key(sname)
            if nkey in translations:
                translations[sname] = translations[nkey]

    clip_polygons_yx_by_sample: Dict[str, List[np.ndarray]] = {}
    exclusion_polygons_yx_by_sample: Dict[str, List[np.ndarray]] = {}
    if viewer is not None:
        for lyr in getattr(viewer, "layers", []):
            lname = str(getattr(lyr, "name", "") or "").strip()
            meta = getattr(lyr, "metadata", None)
            ltype = meta.get("layer_type") if isinstance(meta, dict) else None
            is_boundary = (
                lname.startswith("Boundary - ")
                or lname.endswith(" - Tissue Boundary")
                or lname == "Tissue Boundary"
                or ltype == "tissue_boundary"
            )
            if not is_boundary:
                continue
            if isinstance(meta, dict) and meta.get("sample_name"):
                sname = str(meta.get("sample_name")).strip()
            elif lname.startswith("Boundary - "):
                sname = lname[len("Boundary - ") :].strip()
            elif lname.endswith(" - Tissue Boundary"):
                sname = lname[: -len(" - Tissue Boundary")].strip()
            elif len(all_known_keys) == 1:
                sname = all_known_keys[0]
            else:
                sname = ""
            if not sname:
                continue
            data = getattr(lyr, "data", None)
            if data is None or len(data) == 0:
                continue
            lyr_sc, lyr_tr = _layer_scale_and_translate(lyr, default_scale=scale_val)
            s_tr = translations.get(sname, translations.get(normalize_sample_key(sname), lyr_tr))
            needs_align = (
                abs(lyr_tr[0] - s_tr[0]) > 1e-6
                or abs(lyr_tr[1] - s_tr[1]) > 1e-6
                or abs(lyr_sc[0] - scale_val) > 1e-6
                or abs(lyr_sc[1] - scale_val) > 1e-6
            )

            def _align_poly_list(raw_seq: Any) -> List[np.ndarray]:
                out_list: List[np.ndarray] = []
                for p_item in raw_seq or ():
                    if p_item is None:
                        continue
                    arr = np.asarray(p_item, dtype=float)
                    if arr.ndim != 2 or len(arr) < 3 or arr.shape[1] < 2:
                        continue
                    arr = arr[:, :2]
                    if needs_align:
                        aligned = np.empty_like(arr, dtype=float)
                        aligned[:, 0] = (arr[:, 0] * lyr_sc[0] + lyr_tr[0] - s_tr[0]) / scale_val
                        aligned[:, 1] = (arr[:, 1] * lyr_sc[1] + lyr_tr[1] - s_tr[1]) / scale_val
                        out_list.append(aligned)
                    else:
                        out_list.append(arr)
                return out_list

            polys = _align_poly_list(data)
            nkey = normalize_sample_key(sname)
            if polys:
                clip_polygons_yx_by_sample[sname] = polys
                if nkey and nkey not in clip_polygons_yx_by_sample:
                    clip_polygons_yx_by_sample[nkey] = polys
                for k in all_known_keys:
                    if normalize_sample_key(k) == nkey and k not in clip_polygons_yx_by_sample:
                        clip_polygons_yx_by_sample[k] = polys

            raw_excl = meta.get("exclusion_polygons") if isinstance(meta, dict) else None
            excl_polys = _align_poly_list(raw_excl) if raw_excl else []
            if excl_polys:
                exclusion_polygons_yx_by_sample[sname] = excl_polys
                if nkey and nkey not in exclusion_polygons_yx_by_sample:
                    exclusion_polygons_yx_by_sample[nkey] = excl_polys
                for k in all_known_keys:
                    if (
                        normalize_sample_key(k) == nkey
                        and k not in exclusion_polygons_yx_by_sample
                    ):
                        exclusion_polygons_yx_by_sample[k] = excl_polys

    image_shapes_by_sample: Dict[str, Tuple[int, int]] = {}

    def _store_shape(sname: str, hw: Optional[Tuple[int, int]]) -> None:
        if hw is None or not sname:
            return
        if sname not in image_shapes_by_sample:
            image_shapes_by_sample[sname] = hw
        nkey = normalize_sample_key(sname)
        if nkey and nkey not in image_shapes_by_sample:
            image_shapes_by_sample[nkey] = hw
        for k in all_known_keys:
            if normalize_sample_key(k) == nkey and k not in image_shapes_by_sample:
                image_shapes_by_sample[k] = hw

    if state is not None:
        multi = getattr(state, "multi_sample_images", None)
        if isinstance(multi, dict):
            for sname, arr in multi.items():
                _store_shape(str(sname), _extract_image_hw(arr))
        mmap = getattr(state, "masks_map", None)
        if isinstance(mmap, dict):
            for sname, arr in mmap.items():
                _store_shape(str(sname), _extract_image_hw(arr))
        cur_name = getattr(state, "current_sample_name", None)
        if not cur_name and len(all_known_keys) == 1:
            cur_name = all_known_keys[0]
        if cur_name:
            _store_shape(str(cur_name), _extract_image_hw(getattr(state, "raw_image", None)))
            _store_shape(str(cur_name), _extract_image_hw(getattr(state, "current_mask", None)))
        smap = getattr(state, "sample_layers_map", None)
        if isinstance(smap, dict):
            for sname, s_layers in smap.items():
                for lyr in s_layers or ():
                    meta = getattr(lyr, "metadata", None)
                    if isinstance(meta, dict) and meta.get("mosaic"):
                        continue
                    if _is_raster_layer(lyr):
                        _store_shape(str(sname), _extract_image_hw(getattr(lyr, "data", None)))
                        break

    if viewer is not None:
        untagged_hw: Optional[Tuple[int, int]] = None
        for lyr in getattr(viewer, "layers", []):
            meta = getattr(lyr, "metadata", None)
            if isinstance(meta, dict) and meta.get("mosaic"):
                continue
            if not _is_raster_layer(lyr):
                continue
            hw = _extract_image_hw(getattr(lyr, "data", None))
            if hw is None:
                continue
            meta = getattr(lyr, "metadata", None)
            sname = (
                str(meta.get("sample_name")).strip()
                if isinstance(meta, dict) and meta.get("sample_name")
                else ""
            )
            if sname:
                _store_shape(sname, hw)
            elif untagged_hw is None:
                untagged_hw = hw
        if untagged_hw is not None and len(all_known_keys) == 1:
            _store_shape(all_known_keys[0], untagged_hw)

    return SpatialCanvasContext(
        active_samples=active_samples,
        translations=translations,
        scale_val=scale_val,
        calibrated=calibrated,
        clip_polygons_yx_by_sample=clip_polygons_yx_by_sample,
        image_shapes_by_sample=image_shapes_by_sample,
        exclusion_polygons_yx_by_sample=exclusion_polygons_yx_by_sample,
    )


def map_values_to_rgba(
    values: np.ndarray,
    *,
    cmap_name: str = "viridis",
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    alpha: float = 0.68,
) -> np.ndarray:
    """Map a 1D numeric array through a Matplotlib colormap into ``(N, 4)`` float32 RGBA."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size == 0:
        return np.empty((0, 4), dtype=np.float32)

    finite = arr[np.isfinite(arr)]
    lo = (
        float(vmin)
        if (vmin is not None and np.isfinite(vmin))
        else (float(np.min(finite)) if finite.size else 0.0)
    )
    hi = (
        float(vmax)
        if (vmax is not None and np.isfinite(vmax))
        else (float(np.max(finite)) if finite.size else 1.0)
    )
    const_tol = 1e-12 * max(abs(lo), abs(hi), 0.0)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo + const_tol:
        normed = np.full(arr.shape, 0.5, dtype=np.float64)
    else:
        normed = np.clip((np.where(np.isfinite(arr), arr, lo) - lo) / (hi - lo), 0.0, 1.0)
    cmap = plt.colormaps.get_cmap(cmap_name)
    rgba = cmap(normed).astype(np.float32, copy=True)
    rgba[:, 3] = float(np.clip(alpha, 0.0, 1.0))
    rgba[~np.isfinite(arr), 3] = 0.0
    return rgba


def hex_colors_to_rgba(colors: Sequence[str], *, alpha: float = 0.68) -> np.ndarray:
    """Convert color strings into ``(N, 4)`` float32 RGBA array with uniform *alpha*."""
    out = np.zeros((len(colors), 4), dtype=np.float32)
    a = float(np.clip(alpha, 0.0, 1.0))
    for i, col in enumerate(colors):
        try:
            r, g, b = mcolors.to_rgb(col)
            out[i] = (float(r), float(g), float(b), a)
        except (ValueError, TypeError):
            out[i] = (0.55, 0.55, 0.55, a)
    return out


def _has_positive_mask_fast(mask: Any) -> bool:
    """Return True when *mask* has positive labels without materializing large Dask WSIs."""
    if mask is None:
        return False
    cur = mask[-1] if isinstance(mask, (list, tuple)) and mask else mask
    if hasattr(cur, "levels") or (
        hasattr(cur, "__len__")
        and not isinstance(cur, np.ndarray)
        and not hasattr(cur, "compute")
        and hasattr(cur, "__getitem__")
    ):
        try:
            if len(cur) > 0:
                cur = cur[-1]
        except Exception:
            pass
    while cur is not None and hasattr(cur, "ndim") and cur.ndim > 2:
        cur = cur[0] if cur.shape[0] <= cur.shape[-1] else cur[..., 0]
    if cur is None or not hasattr(cur, "shape") or len(cur.shape) != 2:
        return False
    h, w = int(cur.shape[0]), int(cur.shape[1])
    if h <= 0 or w <= 0:
        return False
    if hasattr(cur, "compute") and hasattr(cur, "chunks"):
        if max(h, w) > 8192:
            return True
        try:
            return bool((cur > 0).any().compute())
        except Exception:
            return False
    return _coerce_positive_mask_2d(cur) is not None


def _sample_has_nuclear_mask_fast(
    ctx: Any,
    sample_name: Optional[str],
    total_candidates: int = 1,
) -> bool:
    """Fast non-materializing check matching ``resolve_sample_nuclear_mask`` precedence."""
    if ctx is None:
        return False
    state = getattr(ctx, "state", None)
    sname = str(sample_name).strip() if sample_name is not None else ""
    norm_s = normalize_sample_key(sname)
    masks_map = getattr(state, "masks_map", None) if state is not None else None
    if isinstance(masks_map, dict) and masks_map:
        if sname and sname in masks_map and _has_positive_mask_fast(masks_map[sname]):
            return True
        if norm_s:
            for mk, marr in masks_map.items():
                if normalize_sample_key(mk) == norm_s and _has_positive_mask_fast(marr):
                    return True
        if int(total_candidates) <= 1 and len(masks_map) == 1:
            if _has_positive_mask_fast(next(iter(masks_map.values()))):
                return True
    if state is not None and (
        hasattr(state, "current_mask")
        and hasattr(state.current_mask, "compute")
        and hasattr(state.current_mask, "chunks")
    ):
        cur_raw = getattr(state, "current_sample_name", None)
        cur_name = str(cur_raw).strip() if cur_raw else ""
        if (
            not cur_name
            or sname == cur_name
            or (bool(norm_s) and normalize_sample_key(cur_name) == norm_s)
            or (int(total_candidates) <= 1 and not masks_map)
        ) and _has_positive_mask_fast(state.current_mask):
            return True
    return resolve_sample_nuclear_mask(ctx, sample_name, total_candidates=total_candidates) is not None


def _coerce_positive_mask_2d(mask: Any) -> Optional[np.ndarray]:
    """Return a 2D integer/numeric mask array iff positive cell labels exist."""
    if mask is None:
        return None
    try:
        arr = np.asarray(mask)
    except Exception:
        return None
    if arr.ndim == 0 or arr.size == 0:
        return None
    while arr.ndim > 2:
        arr = arr[0] if arr.shape[0] <= arr.shape[-1] else arr[..., 0]
    if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        return None
    if arr.dtype == bool:
        arr = arr.astype(np.int32)
    try:
        if not np.any(arr > 0):
            return None
    except TypeError:
        return None
    return arr


def resolve_sample_nuclear_mask(
    ctx: Any,
    sample_name: Optional[str],
    total_candidates: int = 1,
) -> Optional[np.ndarray]:
    """Resolve a positive 2D nuclear segmentation mask for *sample_name* from *ctx*."""
    if ctx is None:
        return None
    state = getattr(ctx, "state", None)
    viewer = getattr(ctx, "viewer", None)
    sname = str(sample_name).strip() if sample_name is not None else ""
    norm_s = normalize_sample_key(sname)

    masks_map = getattr(state, "masks_map", None) if state is not None else None
    if isinstance(masks_map, dict) and masks_map:
        if sname and sname in masks_map:
            found = _coerce_positive_mask_2d(masks_map[sname])
            if found is not None:
                return found
        if norm_s:
            for mk, marr in masks_map.items():
                if normalize_sample_key(mk) == norm_s:
                    found = _coerce_positive_mask_2d(marr)
                    if found is not None:
                        return found
        if int(total_candidates) <= 1 and len(masks_map) == 1:
            found = _coerce_positive_mask_2d(next(iter(masks_map.values())))
            if found is not None:
                return found

    if state is not None:
        cur_raw = getattr(state, "current_sample_name", None)
        cur_name = str(cur_raw).strip() if cur_raw else ""
        cur_matches = (
            (not cur_name)
            or (sname == cur_name)
            or (bool(norm_s) and normalize_sample_key(cur_name) == norm_s)
            or (int(total_candidates) <= 1 and not masks_map)
        )
        if cur_matches:
            if callable(getattr(state, "get_active_masks", None)):
                try:
                    nuc, _ = state.get_active_masks()
                    found = _coerce_positive_mask_2d(nuc)
                    if found is not None:
                        return found
                except Exception:
                    pass
            found = _coerce_positive_mask_2d(getattr(state, "current_mask", None))
            if found is not None:
                return found

    if viewer is not None:
        best: Optional[Tuple[int, np.ndarray]] = None
        for lyr in getattr(viewer, "layers", []):
            meta = getattr(lyr, "metadata", None)
            ltype = meta.get("layer_type") if isinstance(meta, dict) else None
            lname = str(getattr(lyr, "name", "") or "").strip()
            low_name = lname.lower()

            if isinstance(meta, dict) and (
                meta.get("iris_neighborhood_overlay") or meta.get("analyzer_tab")
            ):
                continue
            if ltype in (
                "artifact_exclusion",
                "annotated_regions",
                "outer_mask_contour",
                "niche",
                SPATIAL_OVERLAY_LAYER_TYPE,
                "bounds",
                "tissue_boundary",
                "centroids",
                "phenotype",
                "channel",
                "interaction_edges",
            ):
                continue
            if low_name.startswith(
                ("artifact exclusion", "annotated regions", "cn labels", "cell outer contour")
            ):
                continue

            lyr_sample = (
                str(meta.get("sample_name")).strip()
                if isinstance(meta, dict) and meta.get("sample_name")
                else ""
            )
            if not lyr_sample and " - " in lname:
                lyr_sample = lname.rsplit(" - ", 1)[-1].strip()

            sample_ok = (
                (bool(sname) and lyr_sample == sname)
                or (bool(norm_s) and bool(lyr_sample) and normalize_sample_key(lyr_sample) == norm_s)
                or (not lyr_sample and int(total_candidates) <= 1)
            )
            if not sample_ok:
                continue

            seg_name = (
                str(meta.get("segmentation_name", "") or "").lower()
                if isinstance(meta, dict)
                else ""
            )
            is_cyto = ("cyto" in low_name) or ("cyto" in seg_name)
            cls_name = type(lyr).__name__

            if ltype == "segmentation" and not is_cyto:
                prio = 0
            elif (
                lname == "Nuclear Segmentation"
                or lname.startswith("Nuclear Segmentation - ")
                or "nuclear" in low_name
            ):
                prio = 1
            elif lname.startswith("Final Curated Mask"):
                prio = 2
            elif cls_name == "Labels" and not is_cyto and any(
                tok in low_name for tok in ("seg", "nuclei", "mask")
            ):
                prio = 3
            else:
                continue

            found = _coerce_positive_mask_2d(getattr(lyr, "data", None))
            if found is not None and (best is None or prio < best[0]):
                best = (prio, found)
                if prio == 0:
                    break
        if best is not None:
            return best[1]
    return None


def resolve_sample_cell_mask(
    ctx: Any,
    sample_name: Optional[str],
    total_candidates: int = 1,
) -> Optional[np.ndarray]:
    """Resolve union of nuclear and optional cytoplasm masks for *sample_name* from *ctx*."""
    nuc = resolve_sample_nuclear_mask(ctx, sample_name, total_candidates=total_candidates)
    if ctx is None:
        return nuc

    cyto: Optional[np.ndarray] = None
    state = getattr(ctx, "state", None)
    viewer = getattr(ctx, "viewer", None)
    sname = str(sample_name).strip() if sample_name is not None else ""
    norm_s = normalize_sample_key(sname)

    if state is not None:
        cyto_map = getattr(state, "cytoplasm_masks_map", None)
        if isinstance(cyto_map, dict) and cyto_map:
            if sname and sname in cyto_map:
                cyto = _coerce_positive_mask_2d(cyto_map[sname])
            if cyto is None and norm_s:
                for mk, marr in cyto_map.items():
                    if normalize_sample_key(mk) == norm_s:
                        cyto = _coerce_positive_mask_2d(marr)
                        if cyto is not None:
                            break
            if cyto is None and int(total_candidates) <= 1 and len(cyto_map) == 1:
                cyto = _coerce_positive_mask_2d(next(iter(cyto_map.values())))

        if cyto is None:
            cur_raw = getattr(state, "current_sample_name", None)
            cur_name = str(cur_raw).strip() if cur_raw else ""
            cur_matches = (
                (not cur_name)
                or (sname == cur_name)
                or (bool(norm_s) and normalize_sample_key(cur_name) == norm_s)
                or (int(total_candidates) <= 1)
            )
            if cur_matches:
                if callable(getattr(state, "get_active_masks", None)):
                    try:
                        _, c_act = state.get_active_masks()
                        cyto = _coerce_positive_mask_2d(c_act)
                    except Exception:
                        cyto = None
                if cyto is None:
                    cyto = _coerce_positive_mask_2d(getattr(state, "cytoplasm_mask", None))

    if cyto is None and viewer is not None:
        for lyr in getattr(viewer, "layers", []):
            meta = getattr(lyr, "metadata", None)
            ltype = meta.get("layer_type") if isinstance(meta, dict) else None
            lname = str(getattr(lyr, "name", "") or "").strip()
            low_name = lname.lower()
            seg_name = (
                str(meta.get("segmentation_name", "") or "").lower()
                if isinstance(meta, dict)
                else ""
            )
            if not (
                ("cyto" in low_name or "cyto" in seg_name)
                and (ltype == "segmentation" or type(lyr).__name__ == "Labels")
            ):
                continue
            lyr_sample = (
                str(meta.get("sample_name")).strip()
                if isinstance(meta, dict) and meta.get("sample_name")
                else ""
            )
            if not lyr_sample and " - " in lname:
                lyr_sample = lname.rsplit(" - ", 1)[-1].strip()
            sample_ok = (
                (bool(sname) and lyr_sample == sname)
                or (bool(norm_s) and bool(lyr_sample) and normalize_sample_key(lyr_sample) == norm_s)
                or (not lyr_sample and int(total_candidates) <= 1)
            )
            if sample_ok:
                cyto = _coerce_positive_mask_2d(getattr(lyr, "data", None))
                if cyto is not None:
                    break

    if nuc is not None and cyto is not None:
        if nuc.shape == cyto.shape:
            return ((nuc > 0) | (cyto > 0)).astype(np.uint8)
        return nuc
    return nuc if nuc is not None else cyto


def resolve_cell_mask_ids(mask_2d: np.ndarray, sub_df: pd.DataFrame) -> np.ndarray:
    """Resolve positive mask label IDs per row via ``ObjectNumber`` or ``(Pos_Y, Pos_X)``."""
    if sub_df is None or len(sub_df) == 0:
        return np.zeros(0, dtype=np.int64)
    n_rows = len(sub_df)
    arr_2d = _coerce_positive_mask_2d(mask_2d)
    if arr_2d is None:
        return np.zeros(n_rows, dtype=np.int64)

    max_mask_id = int(arr_2d.max())
    existing = (
        pd.to_numeric(sub_df["ObjectNumber"], errors="coerce")
        .fillna(0)
        .to_numpy(dtype=np.int64)
        if "ObjectNumber" in sub_df.columns
        else np.zeros(n_rows, dtype=np.int64)
    )
    valid_existing = (existing > 0) & (existing <= max_mask_id)
    has_existing = bool(np.any(valid_existing))

    x_col = COL_X if COL_X in sub_df.columns else None
    y_col = COL_Y if COL_Y in sub_df.columns else None
    work = sub_df
    if x_col is None or y_col is None:
        try:
            work = ensure_canonical_dataframe(sub_df, inplace=False, require_coordinates=False)
            if COL_X in work.columns and COL_Y in work.columns:
                x_col, y_col = COL_X, COL_Y
        except Exception:
            pass

    sampled = np.zeros(n_rows, dtype=np.int64)
    if x_col is not None and y_col is not None:
        h, w = arr_2d.shape
        x_vals = pd.to_numeric(work[x_col], errors="coerce").to_numpy(dtype=np.float64)
        y_vals = pd.to_numeric(work[y_col], errors="coerce").to_numpy(dtype=np.float64)
        finite = np.isfinite(x_vals) & np.isfinite(y_vals)
        if np.any(finite):
            xs = np.full(n_rows, -1, dtype=np.int64)
            ys = np.full(n_rows, -1, dtype=np.int64)
            xs[finite] = np.rint(x_vals[finite]).astype(np.int64)
            ys[finite] = np.rint(y_vals[finite]).astype(np.int64)
            in_bounds = finite & (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
            if np.any(in_bounds):
                v_idx = np.flatnonzero(in_bounds)
                direct = arr_2d[ys[v_idx], xs[v_idx]].astype(np.int64)
                sampled[v_idx] = direct
                zero_sub = v_idx[direct == 0]
                if zero_sub.size > 0:
                    for zi in zero_sub:
                        y0 = max(0, int(ys[zi]) - 1)
                        y1 = min(h, int(ys[zi]) + 2)
                        x0 = max(0, int(xs[zi]) - 1)
                        x1 = min(w, int(xs[zi]) + 2)
                        patch_val = int(arr_2d[y0:y1, x0:x1].max())
                        if patch_val > 0:
                            sampled[zi] = patch_val

    if has_existing:
        matched = sampled > 0
        if np.any(matched):
            agree = float(np.mean(existing[matched] == sampled[matched]))
            if agree >= 0.5:
                return np.where(valid_existing, existing, sampled)
            return sampled
        cand = np.unique(existing[valid_existing])
        if cand.size > 0 and np.any(np.isin(cand[: min(cand.size, 256)], arr_2d)):
            return np.where(valid_existing, existing, 0)

    return sampled


def render_scalar_values_on_mask(
    viewer: Any,
    mask_2d: np.ndarray,
    obj_ids: np.ndarray,
    values: np.ndarray,
    *,
    name: str,
    cmap_name: str = "viridis",
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    opacity: float = 0.80,
    scale: Tuple[float, float] = (1.0, 1.0),
    translate: Tuple[float, float] = (0.0, 0.0),
    visible: bool = True,
    blending: str = "translucent",
    metadata: Optional[Dict[str, Any]] = None,
) -> Any:
    """Paint scalar values onto segmented nuclear masks with transparent background."""
    if viewer is None or not hasattr(viewer, "add_image"):
        return None
    arr_2d = _coerce_positive_mask_2d(mask_2d)
    if arr_2d is None:
        return None

    ids = np.asarray(obj_ids, dtype=np.int64).ravel()
    vals = np.asarray(values, dtype=np.float64).ravel()
    if ids.size == 0 or ids.size != vals.size:
        return None

    max_mask_id = int(arr_2d.max())
    valid = (ids > 0) & (ids <= max_mask_id) & np.isfinite(vals)
    if not np.any(valid):
        return None

    v_valid = vals[valid]
    valid_ids = ids[valid]
    lo = float(vmin) if (vmin is not None and np.isfinite(vmin)) else (float(np.min(v_valid)) if v_valid.size else 0.0)
    hi = float(vmax) if (vmax is not None and np.isfinite(vmax)) else (float(np.max(v_valid)) if v_valid.size else 1.0)
    const_tol = 1e-12 * max(abs(lo), abs(hi), 0.0)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo + const_tol:
        bins = np.full(v_valid.shape, 128, dtype=np.uint8)
    else:
        normed = np.clip((v_valid - lo) / (hi - lo), 0.0, 1.0)
        bins = np.rint(normed * 254.0).astype(np.uint8) + np.uint8(1)

    if max_mask_id < 5_000_000:
        lut = np.zeros(max_mask_id + 1, dtype=np.uint8)
        lut[valid_ids] = bins
        safe_mask = np.where((arr_2d > 0) & (arr_2d <= max_mask_id), arr_2d, 0)
        bin_img = lut[safe_mask]
    else:
        bin_img = np.zeros(arr_2d.shape, dtype=np.uint8)
        for b_val in np.unique(bins):
            bin_img[np.isin(arr_2d, valid_ids[bins == b_val])] = b_val

    if not np.any(bin_img > 0):
        return None

    cmap_mpl = plt.colormaps.get_cmap(cmap_name)
    cols = np.zeros((256, 4), dtype=np.float32)
    cols[0] = (0.0, 0.0, 0.0, 0.0)
    cols[1:] = cmap_mpl(np.linspace(0.0, 1.0, 255)).astype(np.float32)
    cols[1:, 3] = 1.0
    cmap_arg: Any = (
        _NapariColormap(cols, name=f"iris_scalar_{cmap_name}", interpolation="zero")
        if _NapariColormap is not None
        else cmap_name
    )

    kwargs: Dict[str, Any] = {
        "name": name,
        "opacity": float(opacity),
        "visible": bool(visible),
        "blending": blending,
        "colormap": cmap_arg,
        "contrast_limits": [0, 255],
        "scale": scale,
        "translate": translate,
    }
    meta_dict = dict(metadata) if metadata is not None else {}
    meta_dict.setdefault("scalar_mask", True)
    kwargs["metadata"] = meta_dict
    return viewer.add_image(bin_img, **kwargs)


def render_binary_mask_layer(
    viewer: Any,
    mask_2d: np.ndarray,
    obj_ids: np.ndarray,
    *,
    name: str,
    hex_color: str,
    opacity: float = 0.80,
    scale: Tuple[float, float] = (1.0, 1.0),
    translate: Tuple[float, float] = (0.0, 0.0),
    visible: bool = True,
    blending: str = "translucent",
    metadata: Optional[Dict[str, Any]] = None,
) -> Any:
    """Paint selected *obj_ids* on *mask_2d* as a solid colored translucent ``Image`` layer."""
    if viewer is None or not hasattr(viewer, "add_image"):
        return None
    arr_2d = _coerce_positive_mask_2d(mask_2d)
    if arr_2d is None:
        return None

    ids = np.asarray(obj_ids, dtype=np.int64).ravel()
    max_mask_id = int(arr_2d.max())
    valid_ids = ids[(ids > 0) & (ids <= max_mask_id)]
    if valid_ids.size == 0:
        return None

    if max_mask_id < 5_000_000:
        lut = np.zeros(max_mask_id + 1, dtype=np.uint8)
        lut[valid_ids] = 1
        safe_mask = np.where((arr_2d > 0) & (arr_2d <= max_mask_id), arr_2d, 0)
        bin_img = lut[safe_mask]
    else:
        bin_img = np.isin(arr_2d, valid_ids).astype(np.uint8)

    if not np.any(bin_img > 0):
        return None

    try:
        rgb = list(mcolors.to_rgb(hex_color))
    except (ValueError, TypeError):
        rgb = [0.6, 0.6, 0.6]
    cols = np.array(
        [[0.0, 0.0, 0.0, 0.0], [float(rgb[0]), float(rgb[1]), float(rgb[2]), 1.0]],
        dtype=np.float32,
    )
    cmap_arg: Any = (
        _NapariColormap(cols, name=f"iris_mask_{name}")
        if _NapariColormap is not None
        else "gray"
    )

    kwargs: Dict[str, Any] = {
        "name": name,
        "opacity": float(opacity),
        "visible": bool(visible),
        "blending": blending,
        "colormap": cmap_arg,
        "contrast_limits": [0, 1],
        "scale": scale,
        "translate": translate,
    }
    if metadata is not None:
        kwargs["metadata"] = dict(metadata)
    return viewer.add_image(bin_img, **kwargs)


def _refresh_outer_contours_if_present(ctx: Any) -> None:
    """Invoke ``ctx.refresh_outer_contours()`` when provided by ViewerController."""
    fn = getattr(ctx, "refresh_outer_contours", None) if ctx is not None else None
    if callable(fn):
        try:
            fn()
        except Exception:
            pass


class _LegacyComboShim:
    """Lightweight non-widget selector shim preserving legacy programmatic combo access."""

    def __init__(
        self,
        items: Optional[Sequence[str]] = None,
        *,
        on_index_changed: Optional[Callable[[int], None]] = None,
    ) -> None:
        self._items: List[Tuple[str, Any]] = []
        self._current_index: int = -1
        self._signals_blocked: bool = False
        self._callbacks: List[Callable[[int], None]] = []
        if callable(on_index_changed):
            self._callbacks.append(on_index_changed)
        if items:
            self.addItems(items)

    def count(self) -> int:
        return len(self._items)

    def clear(self) -> None:
        self._items.clear()
        self._current_index = -1

    def addItem(self, text: str, userData: Any = None) -> None:
        self._items.append((str(text), userData))
        if self._current_index < 0:
            self._current_index = 0

    def addItems(self, texts: Sequence[str]) -> None:
        for text in texts:
            self.addItem(str(text))

    def itemText(self, index: int) -> str:
        if 0 <= index < len(self._items):
            return self._items[index][0]
        return ""

    def itemData(self, index: int) -> Any:
        if 0 <= index < len(self._items):
            return self._items[index][1]
        return None

    def currentIndex(self) -> int:
        return self._current_index

    def currentText(self) -> str:
        return self.itemText(self._current_index)

    def currentData(self) -> Any:
        return self.itemData(self._current_index)

    def findText(self, text: str) -> int:
        target = str(text)
        for idx, (lbl, _) in enumerate(self._items):
            if lbl == target:
                return idx
        return -1

    def findData(self, data: Any) -> int:
        for idx, (_, val) in enumerate(self._items):
            if val == data:
                return idx
        return -1

    def blockSignals(self, block: bool) -> bool:
        prev = self._signals_blocked
        self._signals_blocked = bool(block)
        return prev

    def setCurrentIndex(self, index: int) -> None:
        new_idx = int(index) if 0 <= int(index) < len(self._items) else -1
        changed = new_idx != self._current_index
        self._current_index = new_idx
        if changed and not self._signals_blocked:
            for cb in list(self._callbacks):
                cb(self._current_index)

    def setCurrentText(self, text: str) -> None:
        idx = self.findText(text)
        if idx >= 0:
            self.setCurrentIndex(idx)


def compute_dataset_fingerprint(
    df: Optional[pd.DataFrame],
    celltype_col: str,
    *,
    sample_col: Optional[str] = None,
    donor_col: Optional[str] = None,
    scale_factor: float = 1.0,
    scale_calibrated: bool = False,
    group_map: Optional[Mapping[str, str]] = None,
) -> Tuple[Any, ...]:
    """Return a fast deterministic digest over active coordinates, phenotype labels, and groups."""
    group_sig: Tuple[Tuple[str, str], ...] = (
        tuple(sorted((str(k), str(v)) for k, v in group_map.items()))
        if isinstance(group_map, Mapping) and group_map
        else ()
    )
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return (
            0,
            str(celltype_col or ""),
            str(sample_col or ""),
            str(donor_col or ""),
            round(float(scale_factor or 1.0), 6),
            bool(scale_calibrated),
            group_sig,
        )
    ct_col = celltype_col if celltype_col in df.columns else (
        COL_CELL_TYPE if COL_CELL_TYPE in df.columns else None
    )
    attrs = getattr(df, "attrs", None)
    coord_u_attr = str(attrs.get("coordinate_units", "") or "") if isinstance(attrs, Mapping) else ""
    h = hashlib.blake2b(digest_size=16)
    h.update(
        f"{len(df)}|{ct_col}|{sample_col or ''}|{donor_col or ''}|{coord_u_attr}|{group_sig!r}".encode(
            "utf-8"
        )
    )
    lower_cols: Dict[str, str] = {}
    for col_name in df.columns:
        low_key = str(col_name).strip().lower()
        if low_key not in lower_cols:
            lower_cols[low_key] = str(col_name)
    for axis_aliases in (X_COORD_ALIASES, Y_COORD_ALIASES):
        seen_axis_cols: set[str] = set()
        for alias in axis_aliases:
            matched_col = (
                alias if alias in df.columns else lower_cols.get(alias.strip().lower())
            )
            if matched_col is not None and matched_col not in seen_axis_cols:
                seen_axis_cols.add(matched_col)
                h.update(f"coord:{matched_col}:".encode("utf-8"))
                arr = pd.to_numeric(df[matched_col], errors="coerce").to_numpy(
                    dtype=np.float64, copy=False
                )
                h.update(np.ascontiguousarray(arr).tobytes())
    for col in (ct_col, sample_col, donor_col):
        if col and col in df.columns:
            series_str = df[col].astype("string").fillna("<NA>")
            hashed = pd.util.hash_pandas_object(series_str, index=False).to_numpy(
                dtype=np.uint64, copy=False
            )
            h.update(np.ascontiguousarray(hashed).tobytes())
    return (
        int(len(df)),
        str(ct_col or ""),
        str(sample_col or ""),
        str(donor_col or ""),
        round(float(scale_factor or 1.0), 6),
        bool(scale_calibrated),
        group_sig,
        h.hexdigest(),
    )


def clear_stale_studio_dialog(popup_dialog: Any) -> None:
    """Clear stale cached results, tables, and heatmaps on an existing Studio dialog."""
    if popup_dialog is None:
        return
    for attr in ("result", "nnd_result", "co_occ_df", "niche_metadata"):
        if hasattr(popup_dialog, attr):
            setattr(popup_dialog, attr, {} if attr == "niche_metadata" else None)
    try:
        for tbl in popup_dialog.findChildren(QTableWidget):
            tbl.setRowCount(0)
        for canvas in popup_dialog.findChildren(FigureCanvas):
            fig = getattr(canvas, "figure", None)
            if fig is not None:
                fig.clear()
                fig.patch.set_facecolor(COLOR_WELL_BG)
            canvas.draw_idle()
    except Exception:
        pass


def register_spatial_overlay_layer(
    ctx: Any,
    layer: Any,
    *,
    sample_name: Optional[str],
    tab_key: str,
    base_name: str,
    legend_color: Optional[str] = "#FFFFFF",
    layer_type: str = "shapes",
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Any:
    """Tag an analyzer overlay layer and sync ``sample_layers_map`` and ``legend_widget``."""
    if layer is None:
        return None
    meta: Dict[str, Any] = dict(extra_metadata or {})
    meta.setdefault("_iris_overlay", True)
    meta.update(
        {
            "sample_name": sample_name,
            "layer_type": SPATIAL_OVERLAY_LAYER_TYPE,
            "analyzer_tab": tab_key,
            "base_name": base_name,
        }
    )
    if legend_color:
        meta.setdefault("legend_color", legend_color)
    if layer_type == "shapes":
        raw_st = getattr(layer, "shape_type", None)
        if raw_st is not None:
            if isinstance(raw_st, str):
                shape_types = {raw_st.strip().lower()} if raw_st.strip() else set()
            else:
                try:
                    shape_types = {str(s).strip().lower() for s in raw_st if str(s).strip()}
                except TypeError:
                    shape_types = set()
            if shape_types:
                meta.setdefault(
                    "shapes_style",
                    "line" if shape_types <= {"line", "path"} else "filled_polygon",
                )

    existing_meta = getattr(layer, "metadata", None)
    if isinstance(existing_meta, dict):
        for k, v in meta.items():
            if k in ("legend_color", "shapes_style", "_iris_overlay"):
                existing_meta.setdefault(k, v)
            else:
                existing_meta[k] = v
    else:
        try:
            layer.metadata = meta
        except Exception:
            pass

    state = getattr(ctx, "state", None) if ctx is not None else None
    if (
        state is not None
        and sample_name
        and isinstance(getattr(state, "sample_layers_map", None), dict)
    ):
        s_layers = state.sample_layers_map.setdefault(str(sample_name), [])
        if all(x is not layer for x in s_layers):
            s_layers.append(layer)

    legend_w = getattr(ctx, "legend_widget", None) if ctx is not None else None
    if (
        legend_w is not None
        and tab_key != "neighborhoods"
        and legend_color
        and hasattr(legend_w, "add_ref_row")
    ):
        legend_w.add_ref_row(layer, base_name, legend_color, layer_type=layer_type)
    return layer


def _remove_legend_entries_for_layer(
    legend_w: Any,
    lyr_name: str,
    base_name: str,
    sample_name: Optional[str],
) -> None:
    """Remove Tier 1 and Tier 2 legend entries matching a cleared overlay layer."""
    if legend_w is None:
        return
    if (
        sample_name
        and hasattr(legend_w, "sample_group_widgets")
        and isinstance(legend_w.sample_group_widgets, dict)
        and sample_name in legend_w.sample_group_widgets
    ):
        sg = legend_w.sample_group_widgets[sample_name]
        for key in list(dict.fromkeys([base_name, lyr_name])):
            if not key:
                continue
            child_row = (
                sg.remove_child_entry(key)
                if hasattr(sg, "remove_child_entry")
                else sg.child_rows.pop(key, None)
            )
            if child_row is not None:
                if hasattr(sg, "body_layout"):
                    sg.body_layout.removeWidget(child_row)
                child_row.hide()
                child_row.setParent(None)
                child_row.deleteLater()
            sg.child_layers.pop(key, None)
        has_remaining = bool(sg.child_rows or getattr(sg, "_pending_specs", None))
        if not has_remaining:
            legend_w.sample_group_widgets.pop(sample_name, None)
            if hasattr(legend_w, "sample_accordion_layout"):
                legend_w.sample_accordion_layout.removeWidget(sg)
            sg.hide()
            sg.setParent(None)
            sg.deleteLater()
            if hasattr(legend_w, "lbl_samples_header"):
                legend_w.lbl_samples_header.setText(
                    f"Samples ({len(legend_w.sample_group_widgets)})"
                )
        elif hasattr(sg, "refresh_master_state"):
            sg.refresh_master_state()
            if not legend_w.sample_group_widgets and hasattr(legend_w, "sample_masks_section"):
                legend_w.sample_masks_section.hide()
        else:
            sg.refresh_master_state()

    if hasattr(legend_w, "remove_row"):
        if base_name:
            legend_w.remove_row(base_name)
        if lyr_name and lyr_name != base_name:
            legend_w.remove_row(lyr_name)


def clear_canvas_overlays(ctx: Any, tab_key: str) -> int:
    """Remove all Napari canvas overlay layers and legend entries for *tab_key*."""
    if ctx is None:
        return 0
    viewer = getattr(ctx, "viewer", None)
    state = getattr(ctx, "state", None)
    legend_w = getattr(ctx, "legend_widget", None)

    def _matches_tab(lyr: Any) -> bool:
        meta = getattr(lyr, "metadata", None)
        lname = str(getattr(lyr, "name", "") or "")
        if isinstance(meta, dict):
            if meta.get("analyzer_tab") == tab_key:
                return True
            if tab_key == "interactions" and meta.get("layer_type") == "interaction_edges":
                return True
            if tab_key == "neighborhoods" and (
                meta.get("iris_neighborhood_overlay") or meta.get("layer_type") == "niche"
            ):
                return True
        if tab_key == "interactions" and lname.startswith("Interaction Edges"):
            return True
        return False

    removed_info: List[Tuple[str, str, Optional[str]]] = []
    removed_ids: set[int] = set()
    if viewer is not None and hasattr(viewer, "layers"):
        to_remove = [lyr for lyr in list(viewer.layers) if _matches_tab(lyr)]
        for lyr in to_remove:
            meta = getattr(lyr, "metadata", None)
            lname = str(getattr(lyr, "name", "") or "")
            base_name = (
                str(meta.get("base_name") or "").strip() if isinstance(meta, dict) else ""
            )
            sname = (
                str(meta.get("sample_name") or "").strip() or None
                if isinstance(meta, dict)
                else None
            )
            removed_info.append((lname, base_name, sname))
            removed_ids.add(id(lyr))
            try:
                viewer.layers.remove(lyr)
            except (ValueError, KeyError):
                pass

    if state is not None and isinstance(getattr(state, "sample_layers_map", None), dict):
        for sname, s_layers in state.sample_layers_map.items():
            state.sample_layers_map[sname] = [
                lyr
                for lyr in (s_layers or ())
                if id(lyr) not in removed_ids and not _matches_tab(lyr)
            ]

    if legend_w is not None:
        for lname, base_name, sname in removed_info:
            _remove_legend_entries_for_layer(legend_w, lname, base_name, sname)
        if tab_key == "neighborhoods" and hasattr(legend_w, "cn_rows"):
            for row in list(legend_w.cn_rows):
                if hasattr(legend_w, "remove_row"):
                    legend_w.remove_row(row.name)

    return len(removed_info)


def _collect_viewer_sample_bounds(
    viewer: Any,
    default_scale: float = 1.0,
    state: Any = None,
) -> Dict[str, Dict[str, Any]]:
    """Collect ``Bounds - {sample}`` and mosaic ``Sample Bounds`` world boxes and transforms."""
    bounds: Dict[str, Dict[str, Any]] = {}

    def _register_bound_entry(sample_name: str, entry: Dict[str, Any]) -> None:
        bounds[sample_name] = entry
        norm = normalize_sample_key(sample_name)
        if norm and norm not in bounds:
            bounds[norm] = entry

    state_slots = (
        getattr(state, "mosaic_core_slots", None)
        if state is not None and isinstance(getattr(state, "mosaic_core_slots", None), dict)
        else {}
    )

    if viewer is not None:
        for lyr in getattr(viewer, "layers", []):
            lname = str(getattr(lyr, "name", "") or "").strip()
            meta = getattr(lyr, "metadata", None)
            ltype = meta.get("layer_type") if isinstance(meta, dict) else None
            if not (lname.startswith("Bounds - ") or ltype == "bounds" or lname == "Sample Bounds"):
                continue
            sample_name = ""
            if isinstance(meta, dict) and meta.get("sample_name"):
                sample_name = str(meta.get("sample_name")).strip()
            elif lname.startswith("Bounds - "):
                sample_name = lname[len("Bounds - ") :].strip()
            (sy, sx), (ty, tx) = _layer_scale_and_translate(lyr, default_scale=default_scale)
            data = getattr(lyr, "data", None)
            if sample_name:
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
                _register_bound_entry(
                    sample_name,
                    {
                        "sample": sample_name,
                        "scale": (sy, sx),
                        "translate": (ty, tx),
                        "bbox": bbox,
                    },
                )
                continue

            feat = getattr(lyr, "features", None)
            meta_slots = (
                meta.get("mosaic_core_slots")
                if isinstance(meta, dict) and isinstance(meta.get("mosaic_core_slots"), dict)
                else {}
            )
            eff_slots = state_slots or meta_slots
            if feat is not None and "name" in feat and data is not None:
                for poly_i, raw_sn in zip(data, list(feat["name"])):
                    sn = str(raw_sn or "").strip()
                    if not sn:
                        continue
                    pts = np.asarray(poly_i, dtype=float)
                    bbox_m: Optional[Tuple[float, float, float, float]] = None
                    tr_y, tr_x = ty, tx
                    if pts.ndim == 2 and pts.shape[0] >= 2 and pts.shape[1] >= 2:
                        ys = pts[:, -2] * sy + ty
                        xs = pts[:, -1] * sx + tx
                        bbox_m = (
                            float(np.min(ys)),
                            float(np.max(ys)),
                            float(np.min(xs)),
                            float(np.max(xs)),
                        )
                        tr_y = float(np.min(ys))
                        tr_x = float(np.min(xs))
                    slot = eff_slots.get(sn)
                    if isinstance(slot, dict):
                        tr_y = (
                            float(slot.get("ty", 0.0)) - float(slot.get("origin_y", 0.0))
                        ) * sy + ty
                        tr_x = (
                            float(slot.get("tx", 0.0)) - float(slot.get("origin_x", 0.0))
                        ) * sx + tx
                    _register_bound_entry(
                        sn,
                        {
                            "sample": sn,
                            "scale": (sy, sx),
                            "translate": (tr_y, tr_x),
                            "bbox": bbox_m,
                        },
                    )

    if state_slots:
        sv = float(default_scale) if default_scale > 0 else 1.0
        for sname, slot in state_slots.items():
            sn = str(sname).strip()
            if not sn or sn in bounds or not isinstance(slot, dict):
                continue
            s_ty = float(slot.get("ty", 0.0))
            s_tx = float(slot.get("tx", 0.0))
            s_oy = float(slot.get("origin_y", 0.0))
            s_ox = float(slot.get("origin_x", 0.0))
            s_h = float(slot.get("h", 0.0))
            s_w = float(slot.get("w", 0.0))
            _register_bound_entry(
                sn,
                {
                    "sample": sn,
                    "scale": (sv, sv),
                    "translate": ((s_ty - s_oy) * sv, (s_tx - s_ox) * sv),
                    "bbox": (s_ty * sv, (s_ty + s_h) * sv, s_tx * sv, (s_tx + s_w) * sv)
                    if (s_h > 0 and s_w > 0)
                    else None,
                },
            )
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

        meta = getattr(self.result, "metadata", None) or {}
        unit_key = str(meta.get("unit", "") or "").strip() or None
        donor_col = str(meta.get("donor_col") or "").strip() or None
        if "Area_um2" in sub.columns and "Count" in sub.columns:
            sample_df = aggregate_sample_densities_by_type(sub, unit_key=unit_key)
        else:
            group_cols = [
                c
                for c in ("Group", COL_SAMPLE, donor_col, "cell_type")
                if c and c in sub.columns
            ]
            sample_df = sub.groupby(group_cols, observed=True, sort=False, as_index=False)[
                "Density"
            ].mean()

        if (
            not sample_df.empty
            and donor_col
            and donor_col in sample_df.columns
            and sample_df[donor_col].notna().any()
        ):
            donor_keys = [
                c for c in ("ROI", "Group", donor_col, "cell_type") if c in sample_df.columns
            ]
            sample_df = (
                sample_df.dropna(subset=[donor_col])
                .groupby(donor_keys, observed=True, sort=False, as_index=False)["Density"]
                .mean()
            )

        if sample_df.empty:
            ax.text(0.5, 0.5, "No finite cell-type density data available.", ha="center", va="center")
            ax.set_xticks([])
            ax.set_yticks([])
            return [ax]

        preset = THEME_PRESETS.get(cfg.theme, THEME_PRESETS["IRIS Dark"])
        edge_col = "#FFFFFF" if preset["is_dark"] else "#111111"
        x_base = np.arange(len(ctypes), dtype=float)
        rng = np.random.default_rng(17)
        cell_max_y = np.zeros(len(ctypes), dtype=float)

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

        if has_group_stats:
            grp_colors = resolve_category_colors(groups, cfg)
            n_grps = len(groups)
            total_w = 0.76
            bar_w = total_w / float(n_grps)
            x_map: Dict[Tuple[str, str], float] = {}
            y_map: Dict[Tuple[str, str], float] = {}
            drawn_labels: set[str] = set()

            for c_idx, ct in enumerate(ctypes):
                for g_idx, grp in enumerate(groups):
                    offset = (g_idx - (n_grps - 1) / 2.0) * bar_w
                    x_pos = float(x_base[c_idx]) + offset
                    vals = sample_df.loc[
                        (sample_df["cell_type"] == ct)
                        & (sample_df["Group"].astype(str) == grp),
                        "Density",
                    ].to_numpy(dtype=float)
                    vals = vals[np.isfinite(vals)]
                    mean_v = float(np.mean(vals)) if vals.size else 0.0
                    sem_v = (
                        float(np.std(vals, ddof=1) / np.sqrt(vals.size))
                        if vals.size > 1
                        else 0.0
                    )
                    col = grp_colors[grp]
                    lbl = grp if grp not in drawn_labels else None
                    if lbl is not None:
                        drawn_labels.add(grp)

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
                    x_map[(str(ct), grp)] = x_pos
                    y_map[(str(ct), grp)] = top_y
                    cell_max_y[c_idx] = max(cell_max_y[c_idx], top_y)

            _apply_auto_xtick_thinning(ax, ctypes, cfg, max_ticks=25, target_ticks=20)
            ax.set_ylabel(f"Cell Density ({self.result.unit_label})")
            ax.set_title("Cell-Type Density Distribution by Group (Mean +- SEM)")
            y_top = float(np.max(cell_max_y)) if cell_max_y.size else 1.0
            ax.set_ylim(0.0, max(y_top * 1.18, 1e-6))

            if getattr(cfg, "show_stats_brackets", True):
                for ct in ctypes:
                    sub_stats = stats_df[stats_df["cell_type"].astype(str) == str(ct)]
                    if sub_stats.empty:
                        continue
                    ct_xs = {g: x_map[(str(ct), g)] for g in groups if (str(ct), g) in x_map}
                    ct_ys = {g: y_map[(str(ct), g)] for g in groups if (str(ct), g) in y_map}
                    valid_rows = sub_stats[
                        sub_stats["group1"].astype(str).isin(ct_xs)
                        & sub_stats["group2"].astype(str).isin(ct_xs)
                    ]
                    if not valid_rows.empty:
                        draw_significance_brackets(ax, valid_rows, ct_xs, ct_ys, config=cfg)

            ax.legend(loc="upper right", frameon=True)
            return [ax]

        colors = resolve_category_colors(ctypes, cfg)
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
        stabilizer = 1.0
        if use_log:
            finite_raw = vals[np.isfinite(vals)]
            pos_raw = finite_raw[finite_raw > 0.0]
            if pos_raw.size:
                stabilizer = max(1e-12, 0.01 * float(np.min(pos_raw)))
            else:
                unit_key = str((self.result.metadata or {}).get("unit", "")).strip().lower()
                unit_rel = {
                    "10^4 um2": 1e-2,
                    "10^4 µm²": 1e-2,
                    "1e4_um2": 1e-2,
                    "1e4 um2": 1e-2,
                    "um2": 1e-6,
                    "µm²": 1e-6,
                    "1e4_px2": 1e-2,
                    "10^4 px2": 1e-2,
                    "10^4 px²": 1e-2,
                    "px2": 1e-6,
                    "px²": 1e-6,
                }
                stabilizer = unit_rel.get(unit_key, 1.0)
            plot_vals = np.log10(np.maximum(vals, 0.0) + stabilizer)
            vmin = float(np.log10(stabilizer))
            finite = plot_vals[np.isfinite(plot_vals)]
            vmax = max(float(np.max(finite)), vmin + 1e-6) if finite.size else (vmin + 1.0)
        else:
            plot_vals = vals
            vmin = 0.0
            finite = plot_vals[np.isfinite(plot_vals)]
            vmax = max(float(np.max(finite)), 1e-6) if finite.size else 1.0

        cmap_name = (
            cfg.cmap_name
            if getattr(cfg, "cmap_name", "Auto") not in ("", "Auto")
            else "YlOrRd"
        )
        im = ax.imshow(plot_vals, cmap=cmap_name, vmin=vmin, vmax=vmax, aspect="auto")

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
            f"log10(Density + {stabilizer:.3g}) ({self.result.unit_label})"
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

    roisChanged = Signal(list)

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
        self._roi_source_mode: Optional[str] = None
        self._intensity_key: Optional[Tuple[Any, ...]] = None
        self.last_result: Optional[DensityResult] = None
        self.popup_dialog: Optional[CellDensityStudioDialog] = None
        self._bound_layers: set[int] = set()
        self._syncing_viewer: bool = False
        self._user_selected_geometry: bool = False
        self._user_selected_area_mode: bool = False
        self._syncing_tissue_channels: bool = False
        self._tissue_channel_actions: List[QAction] = []
        self._selected_tissue_channels: List[int] = []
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
        content = QWidget()
        make_transparent_scroll_area(scroll, content)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(12)

        roi_box, roi_layout = create_section_card("Tissue Area & ROI Definition")

        mode_form = QFormLayout()
        mode_form.setSpacing(6)
        self.combo_area_mode = QComboBox()
        self.combo_area_mode.addItems(list(AREA_MODE_CHOICES))
        self.combo_area_mode.setToolTip(AREA_MODE_TUTORIAL_TOOLTIP)
        self.combo_area_mode.activated.connect(self._on_user_activated_area_mode)
        self.combo_area_mode.currentTextChanged.connect(self._on_area_mode_changed)
        mode_form.addRow("Tissue Area Mode:", self.combo_area_mode)
        roi_layout.addLayout(mode_form)

        self.mode_controls_stack = QStackedWidget()
        self.mode_controls_stack.setObjectName("irisModeControlsStack")
        self.mode_controls_stack.setStyleSheet(
            "QStackedWidget#irisModeControlsStack, QWidget#irisCardBody { background-color: transparent; }"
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
        self.spin_alpha.setToolTip(
            "Controls how tightly the concave hull wraps cell coordinates "
            "(0 = tightest fit around indentations and gaps; 1 = outer convex hull). "
            "Default 0.30 captures tissue contours without fragmenting sparse cores."
        )
        hull_row.addWidget(self.spin_alpha)
        self.btn_auto_hull = QPushButton("Preview Hull")
        self.btn_auto_hull.setMinimumHeight(28)
        self.btn_auto_hull.setToolTip("Preview concave-hull tissue footprint polygons on the canvas.")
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
        self.chk_subtract_qc.setToolTip(
            "Subtract excluded Tissue QC regions (artifacts, folds, necrosis) from the viable tissue boundary."
        )
        bnd_row.addWidget(self.chk_subtract_qc)
        self.btn_sync_boundary = QPushButton("Sync Boundary & QC")
        self.btn_sync_boundary.setMinimumHeight(28)
        self.btn_sync_boundary.setToolTip(
            "Sync canvas and saved off-canvas tissue boundaries and Tissue QC exclusion masks."
        )
        self.btn_sync_boundary.clicked.connect(self.sync_viewer_boundary_rois)
        bnd_row.addWidget(self.btn_sync_boundary, 1)
        self.mode_controls_stack.addWidget(bnd_page)

        comp_page = QWidget()
        comp_page.setObjectName("irisCardBody")
        comp_row = QHBoxLayout(comp_page)
        comp_row.setContentsMargins(0, 0, 0, 0)
        comp_row.setSpacing(8)
        self.chk_subtract_qc_compartments = QCheckBox("Subtract QC Mask")
        self.chk_subtract_qc_compartments.setChecked(True)
        self.chk_subtract_qc_compartments.setToolTip(
            "Subtract excluded Tissue QC regions (artifacts, folds, necrosis) from compartment polygons."
        )
        comp_row.addWidget(self.chk_subtract_qc_compartments)
        self.btn_sync_compartments = QPushButton("Sync QC Compartments")
        self.btn_sync_compartments.setMinimumHeight(28)
        self.btn_sync_compartments.setToolTip(
            "Vectorize painted or predicted non-excluded 1. Tissue QC regions into named compartment ROIs."
        )
        self.btn_sync_compartments.clicked.connect(self.sync_tissue_qc_compartment_rois)
        comp_row.addWidget(self.btn_sync_compartments, 1)
        self.mode_controls_stack.addWidget(comp_page)

        int_page = QWidget()
        int_page.setObjectName("irisCardBody")
        int_layout = QVBoxLayout(int_page)
        int_layout.setContentsMargins(0, 0, 0, 0)
        int_layout.setSpacing(6)

        int_grid = QGridLayout()
        int_grid.setContentsMargins(0, 0, 0, 0)
        int_grid.setSpacing(6)

        self.combo_channel = _LegacyComboShim(
            on_index_changed=self._on_legacy_channel_combo_changed
        )

        self.btn_tissue_channels = QPushButton("Ch 0")
        self.btn_tissue_channels.setMinimumHeight(26)
        self.btn_tissue_channels.setToolTip(
            "Select one or more channels; pixelwise max projection of [p1, p99.5] normalized planes is used."
        )
        self._tissue_channels_menu = QMenu(self.btn_tissue_channels)
        self.btn_tissue_channels.setMenu(self._tissue_channels_menu)
        int_grid.addWidget(QLabel("Channels:"), 0, 0)
        int_grid.addWidget(self.btn_tissue_channels, 0, 1)

        self.combo_thresh = QComboBox()
        self.combo_thresh.addItems(["otsu", "triangle", "li"])
        self.combo_thresh.setToolTip(
            "Otsu: maximizes between-class variance (bimodal foreground/background).\n"
            "Triangle: geometric histogram tail cutoff (sensitive for dim or sparse tissue).\n"
            "Li: Minimum Cross-Entropy threshold (robust for uneven fluorescence)."
        )
        self.combo_thresh.currentTextChanged.connect(self._on_intensity_params_changed)
        int_grid.addWidget(QLabel("Method:"), 0, 2)
        int_grid.addWidget(self.combo_thresh, 0, 3)

        self.spin_thresh_scale = QDoubleSpinBox()
        self.spin_thresh_scale.setRange(0.10, 3.00)
        self.spin_thresh_scale.setSingleStep(0.05)
        self.spin_thresh_scale.setDecimals(2)
        self.spin_thresh_scale.setValue(1.00)
        self.spin_thresh_scale.setSuffix("x")
        self.spin_thresh_scale.setToolTip(
            "Multiplier applied to the automatic threshold (effective = raw * scale)."
        )
        self.spin_thresh_scale.valueChanged.connect(self._on_intensity_params_changed)
        int_grid.addWidget(QLabel("Scale:"), 1, 0)
        int_grid.addWidget(self.spin_thresh_scale, 1, 1)

        self.spin_tissue_sigma = QDoubleSpinBox()
        self.spin_tissue_sigma.setRange(0.0, 5000.0)
        self.spin_tissue_sigma.setSingleStep(0.5)
        self.spin_tissue_sigma.setDecimals(1)
        self.spin_tissue_sigma.setValue(2.0)
        self.spin_tissue_sigma.setSuffix(" px")
        self.spin_tissue_sigma.setToolTip("Gaussian smoothing sigma prior to thresholding.")
        self.spin_tissue_sigma.valueChanged.connect(self._on_intensity_params_changed)
        int_grid.addWidget(QLabel("Sigma:"), 1, 2)
        int_grid.addWidget(self.spin_tissue_sigma, 1, 3)

        self.spin_min_tissue_area = QDoubleSpinBox()
        self.spin_min_tissue_area.setRange(0.0, 10_000_000.0)
        self.spin_min_tissue_area.setSingleStep(50.0)
        self.spin_min_tissue_area.setDecimals(0)
        self.spin_min_tissue_area.setValue(500.0)
        self.spin_min_tissue_area.setSuffix(" px\u00b2")
        self.spin_min_tissue_area.setToolTip("Minimum connected tissue island area to retain.")
        self.spin_min_tissue_area.valueChanged.connect(self._on_intensity_params_changed)
        int_grid.addWidget(QLabel("Min Tissue:"), 2, 0)
        int_grid.addWidget(self.spin_min_tissue_area, 2, 1)

        self.spin_min_hole_area = QDoubleSpinBox()
        self.spin_min_hole_area.setRange(0.0, 10_000_000.0)
        self.spin_min_hole_area.setSingleStep(25.0)
        self.spin_min_hole_area.setDecimals(0)
        self.spin_min_hole_area.setValue(200.0)
        self.spin_min_hole_area.setSuffix(" px\u00b2")
        self.spin_min_hole_area.setToolTip("Minimum interior lumen/hole area to preserve as exclusion.")
        self.spin_min_hole_area.valueChanged.connect(self._on_intensity_params_changed)
        int_grid.addWidget(QLabel("Min Hole:"), 2, 2)
        int_grid.addWidget(self.spin_min_hole_area, 2, 3)

        int_grid.setColumnStretch(1, 1)
        int_grid.setColumnStretch(3, 1)
        int_layout.addLayout(int_grid)

        self.chk_exclude_cell_holes = QCheckBox("Exclude Cell-Bearing Holes")
        self.chk_exclude_cell_holes.setChecked(True)
        self.chk_exclude_cell_holes.setToolTip(
            "Prevent interior tissue holes that enclose segmented cells or centroids from being subtracted as acellular lumens."
        )
        self.chk_exclude_cell_holes.toggled.connect(self._on_intensity_params_changed)
        int_layout.addWidget(self.chk_exclude_cell_holes)

        int_btn_row = QHBoxLayout()
        int_btn_row.setContentsMargins(0, 0, 0, 0)
        int_btn_row.setSpacing(6)
        self.btn_auto_tissue = QPushButton("Generate Mask")
        self.btn_auto_tissue.setMinimumHeight(28)
        self.btn_auto_tissue.clicked.connect(self.run_auto_tissue_mask)
        int_btn_row.addWidget(self.btn_auto_tissue, 1)

        self.btn_save_tissue_mask = QPushButton("Save Mask")
        self.btn_save_tissue_mask.setMinimumHeight(28)
        self.btn_save_tissue_mask.setToolTip(
            "Save binary mask (.tiff) and editable polygon bundle (.json)"
        )
        self.btn_save_tissue_mask.clicked.connect(self._prompt_save_tissue_mask)
        int_btn_row.addWidget(self.btn_save_tissue_mask)

        self.btn_load_tissue_mask = QPushButton("Load Mask")
        self.btn_load_tissue_mask.setMinimumHeight(28)
        self.btn_load_tissue_mask.setToolTip(
            "Load editable tissue mask bundle (.json or .tiff)"
        )
        self.btn_load_tissue_mask.clicked.connect(self._prompt_load_tissue_mask)
        int_btn_row.addWidget(self.btn_load_tissue_mask)
        int_layout.addLayout(int_btn_row)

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

        roi_layout.addWidget(self.mode_controls_stack)
        self._sync_mode_stack_height()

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
        self.combo_unit.setToolTip(
            "Output unit for cell density (calibrated physical area such as cells/mm² when pixel size is set, "
            "or pixel area when uncalibrated)."
        )
        form.addRow("Density Unit:", self.combo_unit)
        cfg_layout.addLayout(form)

        self.btn_compute = QPushButton("Compute Density")
        self.btn_compute.setStyleSheet(BUTTON_CTA)
        self.btn_compute.setMinimumHeight(28)
        self.btn_compute.clicked.connect(self.compute_density)
        cfg_layout.addWidget(self.btn_compute)
        layout.addWidget(cfg_box)

        canvas_box, cv_layout = create_section_card("Canvas Visualization")
        cv_form = QFormLayout()
        cv_form.setSpacing(6)
        self.combo_canvas_overlay = _LegacyComboShim(["Local Cell Density"])

        self.combo_render_geometry = _GeometryComboBox()
        self.combo_render_geometry.addItems(list(DENSITY_GEOMETRY_CHOICES))
        self.combo_render_geometry.configure_geometry_sync(
            auto_resolver=lambda: select_best_available_geometry(
                self.ctx, self.df, scoped_samples=self._scoped_samples
            ),
            choice_map={GEOMETRY_CENTROID: GEOMETRY_VORONOI},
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
            "Maximum radius used to clip Voronoi territories and compute local cell density."
        )
        cv_form.addRow(self.lbl_voronoi_radius, self.spin_voronoi_radius)

        self.combo_canvas_celltype = QComboBox()
        self.combo_canvas_celltype.addItem("All Cells")
        cv_form.addRow("Target Cell Type:", self.combo_canvas_celltype)
        cv_layout.addLayout(cv_form)

        cv_btn_row = QHBoxLayout()
        cv_btn_row.setSpacing(8)
        self.btn_show_on_canvas = QPushButton("Show Density on Canvas")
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

        plot_box, pb_layout = create_section_card(margins=(10, 6, 10, 10), spacing=8)

        hdr = QHBoxLayout()
        lbl_plot_title = QLabel("Mean Cell-Type Density")
        style_section_header(lbl_plot_title, subtitle=False)
        hdr.addWidget(lbl_plot_title)
        hdr.addStretch(1)
        self.btn_popout = QPushButton("\u2922 Pop-up Window")
        self.btn_popout.setStyleSheet(POPOUT_BUTTON_STYLE)
        self.btn_popout.setMinimumHeight(28)
        self.btn_popout.setToolTip("Open Cell Density Figure Studio")
        self.btn_popout.clicked.connect(self.open_popup_window)
        hdr.addWidget(self.btn_popout)
        pb_layout.addLayout(hdr)

        self.figure = Figure(figsize=(5.5, 4.0), dpi=100)
        self.figure.patch.set_facecolor(COLOR_WELL_BG)
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.canvas.setMinimumHeight(260)
        self.canvas.setToolTip("Double-click to open Cell Density Figure Studio")
        self.canvas.mouseDoubleClickEvent = self._on_canvas_double_click
        pb_layout.addWidget(self.canvas, 1)

        layout.addWidget(plot_box, 1)
        scroll.setWidget(content)
        outer.addWidget(scroll, 1)

        self._populate_channel_combo()
        configure_dark_comboboxes(self)
        apply_dark_tooltip_theme()

    def _sync_mode_stack_height(self) -> None:
        if not hasattr(self, "mode_controls_stack"):
            return
        cur = self.mode_controls_stack.currentWidget()
        for i in range(self.mode_controls_stack.count()):
            pg = self.mode_controls_stack.widget(i)
            if pg is cur:
                pg.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
            else:
                pg.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        if cur is not None:
            if cur.layout() is not None:
                cur.layout().activate()
            h = max(32, int(cur.sizeHint().height()))
            self.mode_controls_stack.setMinimumHeight(h)
            self.mode_controls_stack.setMaximumHeight(max(h + 8, 36))
        self.mode_controls_stack.updateGeometry()

    def _set_user_selected_geometry(self, explicit: bool) -> None:
        self._user_selected_geometry = bool(explicit)

    def _auto_select_render_geometry(self) -> str:
        if self._user_selected_geometry:
            geom = normalize_render_geometry(
                self.combo_render_geometry.currentText(),
                ctx=self.ctx,
                df=self.df,
                scoped_samples=self._scoped_samples,
            )
            return GEOMETRY_VORONOI if geom == GEOMETRY_CENTROID else geom
        best = select_best_available_geometry(
            self.ctx,
            self.df,
            scoped_samples=self._scoped_samples,
        )
        if best == GEOMETRY_CENTROID:
            best = GEOMETRY_VORONOI
        if hasattr(self, "combo_render_geometry"):
            self.combo_render_geometry.set_auto_selection_text(best)
        return best

    def _get_voronoi_radius_px(self) -> float:
        val = float(self.spin_voronoi_radius.value()) if hasattr(self, "spin_voronoi_radius") else 50.0
        eff = self._effective_scale()
        return max(1.0, val / eff) if eff > 0.0 else max(1.0, val)

    def _intensity_params_px(self) -> Tuple[List[int], str, float, float, int, int]:
        eff = self._effective_scale()
        channels = self.get_selected_tissue_channels()
        if not channels:
            ch_data = self.combo_channel.currentData()
            ch_idx = int(ch_data) if ch_data is not None else max(0, self.combo_channel.currentIndex())
            channels = [ch_idx] if self.combo_channel.count() > 0 else [0]
        method = self.combo_thresh.currentText() if hasattr(self, "combo_thresh") else "otsu"
        t_scale = float(self.spin_thresh_scale.value()) if hasattr(self, "spin_thresh_scale") else 1.0
        sigma_val = float(self.spin_tissue_sigma.value()) if hasattr(self, "spin_tissue_sigma") else 2.0
        min_tissue_val = (
            float(self.spin_min_tissue_area.value()) if hasattr(self, "spin_min_tissue_area") else 500.0
        )
        min_hole_val = (
            float(self.spin_min_hole_area.value()) if hasattr(self, "spin_min_hole_area") else 200.0
        )
        sigma_px = max(0.0, sigma_val / eff)
        min_area_px = max(0, int(round(min_tissue_val / (eff ** 2))))
        min_hole_px = max(0, int(round(min_hole_val / (eff ** 2))))
        return channels, method, t_scale, sigma_px, min_area_px, min_hole_px

    def _on_intensity_params_changed(self, *_args: Any) -> None:
        self._intensity_key = None

    def _on_user_activated_area_mode(self, _index: int = 0) -> None:
        self._user_selected_area_mode = True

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
        self._sync_mode_stack_height()

    def _on_area_mode_changed(self, mode_text: str) -> None:
        self._user_selected_area_mode = True
        idx = self.combo_area_mode.findText(mode_text)
        if idx >= 0:
            self.mode_controls_stack.setCurrentIndex(idx)
        self._sync_mode_stack_height()
        self._intensity_key = None
        if self._roi_source_mode != "explicit":
            self.rois = []
            self._roi_source_mode = None
            if self.ctx is not None:
                self.ctx.density_rois = []
            if mode_text not in (
                "Viewer Boundary & QC Mask",
                "Tissue QC Compartments (Annotated Regions)",
            ):
                self.roisChanged.emit([])
        if mode_text == "Viewer Boundary & QC Mask" and self.ctx is not None:
            self.sync_viewer_boundary_rois()
            return
        if mode_text == "Tissue QC Compartments (Annotated Regions)" and self.ctx is not None:
            self.sync_tissue_qc_compartment_rois()
            return
        self._update_roi_status_label()

    def _has_viewer_boundary_or_qc_for_samples(self, active_samples: Sequence[str]) -> bool:
        """Return True if any active sample has a canvas/saved boundary or Tissue QC exclusion mask."""
        if self.ctx is None:
            return False
        viewer = getattr(self.ctx, "viewer", None)
        state = getattr(self.ctx, "state", None)
        exact = {str(s).strip() for s in active_samples if str(s).strip()}
        norm = {normalize_sample_key(s) for s in exact if normalize_sample_key(s)}

        def _matches(sname: str) -> bool:
            if not exact:
                return bool(sname)
            return sname in exact or normalize_sample_key(sname) in norm

        if viewer is not None:
            for lyr in getattr(viewer, "layers", []):
                lname = str(getattr(lyr, "name", "") or "").strip()
                meta = getattr(lyr, "metadata", None)
                ltype = meta.get("layer_type") if isinstance(meta, dict) else None
                is_bnd = (
                    lname.startswith("Boundary - ")
                    or lname.endswith(" - Tissue Boundary")
                    or lname == "Tissue Boundary"
                    or ltype == "tissue_boundary"
                )
                if is_bnd:
                    data = getattr(lyr, "data", None)
                    if data is None or len(data) == 0:
                        continue
                    sname = (
                        str(meta.get("sample_name")).strip()
                        if isinstance(meta, dict) and meta.get("sample_name")
                        else (
                            lname[len("Boundary - ") :].strip()
                            if lname.startswith("Boundary - ")
                            else (
                                lname[: -len(" - Tissue Boundary")].strip()
                                if lname.endswith(" - Tissue Boundary")
                                else (next(iter(exact)) if len(exact) == 1 else "")
                            )
                        )
                    )
                    if _matches(sname) or (not sname and len(exact) <= 1):
                        return True
                elif lname.startswith("Artifact Exclusion Mask") or ltype == "artifact_exclusion":
                    arr = getattr(lyr, "data", None)
                    if arr is None or not np.any(np.asarray(arr) > 0):
                        continue
                    sname = (
                        str(meta.get("sample_name")).strip()
                        if isinstance(meta, dict) and meta.get("sample_name")
                        else lname.replace("Artifact Exclusion Mask - ", "").strip()
                    )
                    if _matches(sname) or (not sname and len(exact) <= 1):
                        return True

        if state is not None:
            areas_map = getattr(state, "areas_map", None)
            if isinstance(areas_map, dict):
                for k, area_val in areas_map.items():
                    try:
                        if _matches(str(k).strip()) and float(area_val) > 0.0:
                            return True
                    except (TypeError, ValueError):
                        pass
            excl_masks = getattr(state, "exclusion_masks", None)
            if isinstance(excl_masks, dict):
                for k, arr in excl_masks.items():
                    if arr is not None and _matches(str(k).strip()) and np.any(np.asarray(arr) > 0):
                        return True
            samples_to_probe = list(exact)
            if not samples_to_probe:
                cur = getattr(state, "current_sample_name", None)
                if cur and str(cur).strip():
                    samples_to_probe = [str(cur).strip()]
            for sname in samples_to_probe:
                if _resolve_sample_boundary_json_path(state, sname) is not None:
                    return True
                if _load_saved_exclusion_mask_bool(state, sname) is not None:
                    return True
        return False

    def _auto_select_area_mode(self) -> None:
        """Auto-select Viewer Boundary & QC Mask when boundaries or QC masks exist unless overridden."""
        cur_mode = self.combo_area_mode.currentText()
        if self._user_selected_area_mode:
            if cur_mode == "Viewer Boundary & QC Mask":
                self.sync_viewer_boundary_rois()
            elif cur_mode == "Tissue QC Compartments (Annotated Regions)":
                self.sync_tissue_qc_compartment_rois()
            return
        if self._roi_source_mode not in (None, "Viewer Boundary & QC Mask"):
            return
        active = self._active_scope_samples()
        if self._has_viewer_boundary_or_qc_for_samples(active):
            self.sync_viewer_boundary_rois()
        elif cur_mode == "Viewer Boundary & QC Mask":
            self._select_area_mode_silent("Auto Concave Hull")
            self.set_rois([], source_mode=None)

    def _sync_tissue_channel_button_label(self) -> None:
        selected = self.get_selected_tissue_channels()
        if not hasattr(self, "btn_tissue_channels"):
            return
        if not selected:
            self.btn_tissue_channels.setText("Select Channels (0)")
            return
        names = [self.combo_channel.itemText(i) for i in selected if 0 <= i < self.combo_channel.count()]
        if not names:
            names = [f"Ch {i}" for i in selected]
        if len(names) == 1:
            self.btn_tissue_channels.setText(names[0])
        elif len(names) == 2:
            self.btn_tissue_channels.setText(f"{names[0]}, {names[1]}")
        else:
            self.btn_tissue_channels.setText(f"{len(names)} ch ({names[0]}, ...)")
        self.btn_tissue_channels.setToolTip("Selected channels: " + ", ".join(names))

    def _on_tissue_channel_action_toggled(self, _checked: bool = False) -> None:
        if self._syncing_tissue_channels:
            return
        selected = [
            int(act.data())
            for act in self._tissue_channel_actions
            if act.isChecked() and act.data() is not None
        ]
        self._selected_tissue_channels = selected
        self._syncing_tissue_channels = True
        try:
            if selected and 0 <= selected[0] < self.combo_channel.count():
                self.combo_channel.setCurrentIndex(selected[0])
        finally:
            self._syncing_tissue_channels = False
        self._sync_tissue_channel_button_label()
        self._intensity_key = None
        self._update_roi_status_label()

    def _on_legacy_channel_combo_changed(self, idx: int) -> None:
        if self._syncing_tissue_channels or idx < 0:
            return
        self.set_selected_tissue_channels([idx])

    def get_selected_tissue_channels(self) -> List[int]:
        """Return currently checked channel indices for multi-channel tissue masking."""
        if self._tissue_channel_actions:
            return [
                int(act.data())
                for act in self._tissue_channel_actions
                if act.isChecked() and act.data() is not None
            ]
        return list(self._selected_tissue_channels)

    def set_selected_tissue_channels(self, channels: Sequence[Union[int, str]]) -> None:
        """Programmatically check tissue mask channel indices or names."""
        target_indices: List[int] = []
        name_to_idx = {
            self.combo_channel.itemText(i): i for i in range(self.combo_channel.count())
        }
        lower_to_idx = {k.lower(): v for k, v in name_to_idx.items()}
        for item in channels:
            if isinstance(item, (int, np.integer)):
                idx = int(item)
                if 0 <= idx < self.combo_channel.count() and idx not in target_indices:
                    target_indices.append(idx)
            else:
                s_item = str(item).strip()
                matched = name_to_idx.get(s_item, lower_to_idx.get(s_item.lower()))
                if matched is not None and matched not in target_indices:
                    target_indices.append(matched)

        target_set = set(target_indices)
        self._syncing_tissue_channels = True
        try:
            for act in self._tissue_channel_actions:
                act.setChecked(int(act.data()) in target_set)
            self._selected_tissue_channels = list(target_indices)
            if target_indices and 0 <= target_indices[0] < self.combo_channel.count():
                self.combo_channel.setCurrentIndex(target_indices[0])
        finally:
            self._syncing_tissue_channels = False
        self._sync_tissue_channel_button_label()
        self._intensity_key = None
        self._update_roi_status_label()

    def _select_all_tissue_channels(self) -> None:
        self.set_selected_tissue_channels(list(range(self.combo_channel.count())))

    def _clear_tissue_channels(self) -> None:
        self.set_selected_tissue_channels([])

    def _populate_channel_combo(self) -> None:
        prev_selected_names = [
            self.combo_channel.itemText(i)
            for i in self.get_selected_tissue_channels()
            if 0 <= i < self.combo_channel.count()
        ]
        prev_selected_indices = self.get_selected_tissue_channels()
        prev_text = self.combo_channel.currentText()
        prev_idx = self.combo_channel.currentData()

        state = getattr(self.ctx, "state", None) if self.ctx is not None else None
        markers = list(self.markers)
        if not markers and state is not None:
            markers = list(getattr(state, "markers", None) or [])

        labels: List[str] = []
        dapi_idx: Optional[int] = None
        if markers:
            for i, m in enumerate(markers):
                label = str(m).strip() or f"Ch {i}"
                labels.append(label)
                low = label.lower()
                if dapi_idx is None and any(tok in low for tok in ("dapi", "dna", "hoechst")):
                    dapi_idx = i
        else:
            n_ch = 1
            if state is not None:
                multi = getattr(state, "multi_sample_images", None) or {}
                sample_arr = (
                    next(iter(multi.values()), None)
                    if multi
                    else getattr(state, "raw_image", None)
                )
                if sample_arr is not None and getattr(sample_arr, "ndim", 0) == 3:
                    n_ch = max(1, int(sample_arr.shape[0]))
            labels = [f"Ch {i}" for i in range(n_ch)]

        self._syncing_tissue_channels = True
        self.combo_channel.blockSignals(True)
        try:
            self.combo_channel.clear()
            for i, label in enumerate(labels):
                self.combo_channel.addItem(label, i)

            if hasattr(self, "_tissue_channels_menu"):
                self._tissue_channels_menu.clear()
                self._tissue_channel_actions = []

                act_all = QAction("Select All", self._tissue_channels_menu)
                act_all.triggered.connect(self._select_all_tissue_channels)
                self._tissue_channels_menu.addAction(act_all)

                act_clear = QAction("Clear", self._tissue_channels_menu)
                act_clear.triggered.connect(self._clear_tissue_channels)
                self._tissue_channels_menu.addAction(act_clear)
                self._tissue_channels_menu.addSeparator()

                for i, label in enumerate(labels):
                    act = QAction(label, self._tissue_channels_menu)
                    act.setCheckable(True)
                    act.setData(i)
                    act.triggered.connect(self._on_tissue_channel_action_toggled)
                    self._tissue_channels_menu.addAction(act)
                    self._tissue_channel_actions.append(act)

            chosen: List[int] = []
            if prev_selected_names:
                chosen = [i for i, lbl in enumerate(labels) if lbl in prev_selected_names]
            if not chosen and prev_selected_indices:
                chosen = [i for i in prev_selected_indices if 0 <= i < len(labels)]
            if not chosen and prev_text and prev_text in labels:
                chosen = [labels.index(prev_text)]
            if not chosen and dapi_idx is not None:
                chosen = [dapi_idx]
            if not chosen and isinstance(prev_idx, int) and 0 <= prev_idx < len(labels):
                chosen = [prev_idx]
            if not chosen and labels:
                chosen = [0]

            chosen_set = set(chosen)
            for act in self._tissue_channel_actions:
                act.setChecked(int(act.data()) in chosen_set)
            self._selected_tissue_channels = list(chosen)
            if chosen:
                self.combo_channel.setCurrentIndex(chosen[0])
        finally:
            self.combo_channel.blockSignals(False)
            self._syncing_tissue_channels = False
        self._sync_tissue_channel_button_label()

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
        """Update physical scale (µm/px), density units, spinboxes, and viewer ROI layer scale."""
        sf = float(scale_factor) if (scale_factor and float(scale_factor) > 0) else 1.0
        is_cal = bool(calibrated and sf > 0)
        prev_cal = bool(self.scale_calibrated)
        prev_eff = self._effective_scale()
        new_eff = sf if is_cal else 1.0
        unit_transition = is_cal != prev_cal
        scale_changed = abs(new_eff - prev_eff) > 1e-12 or unit_transition
        ratio = (new_eff / prev_eff) if unit_transition else 1.0
        area_ratio = ratio ** 2

        unit = "\u00b5m" if is_cal else "px"
        area_unit = "\u00b5m\u00b2" if is_cal else "px\u00b2"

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

        if hasattr(self, "spin_tissue_sigma"):
            self.spin_tissue_sigma.blockSignals(True)
            try:
                s_val = float(self.spin_tissue_sigma.value())
                self.spin_tissue_sigma.setDecimals(2 if is_cal else 1)
                self.spin_tissue_sigma.setSuffix(f" {unit}")
                if unit_transition and s_val > 0.0:
                    ns = s_val * ratio
                    self.spin_tissue_sigma.setValue(ns if is_cal else round(ns, 1))
            finally:
                self.spin_tissue_sigma.blockSignals(False)

        for area_spin, default_area, flag_attr in (
            (getattr(self, "spin_min_tissue_area", None), 500.0, "_min_tissue_area_default_um"),
            (getattr(self, "spin_min_hole_area", None), 200.0, "_min_hole_area_default_um"),
        ):
            if area_spin is None:
                continue
            area_spin.blockSignals(True)
            try:
                a_val = float(area_spin.value())
                area_spin.setDecimals(1 if is_cal else 0)
                area_spin.setSuffix(f" {area_unit}")
                if unit_transition and a_val > 0.0:
                    if is_cal and abs(a_val - default_area) <= 1e-6:
                        setattr(self, flag_attr, True)
                        area_spin.setValue(default_area)
                    elif (
                        not is_cal
                        and bool(getattr(self, flag_attr, False))
                        and abs(a_val - default_area) <= 1e-6
                    ):
                        setattr(self, flag_attr, False)
                        area_spin.setValue(round(default_area, 0))
                    else:
                        setattr(self, flag_attr, False)
                        na = a_val * area_ratio
                        area_spin.setValue(round(na, 1) if is_cal else round(na, 0))
            finally:
                area_spin.blockSignals(False)

        self.scale_factor = sf
        self.scale_calibrated = is_cal
        if scale_changed and self.last_result is not None:
            self.last_result = None
            clear_stale_studio_dialog(getattr(self, "popup_dialog", None))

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
        """Bind single-cell table (DataFrame or AnnData), markers, calibration scale, and context."""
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
        coerced = _coerce_df_input(df)
        self.df = (
            ensure_canonical_dataframe(coerced)
            if isinstance(coerced, pd.DataFrame) and not coerced.empty
            else coerced
        )
        if markers is not None:
            self.markers = list(markers)
        self.celltype_col = celltype_col or "cell_type"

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

        self._populate_channel_combo()
        self._populate_canvas_celltype_combo()
        self.set_scale_calibration(sf, is_cal)
        self._auto_select_area_mode()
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

    def _populate_canvas_celltype_combo(self) -> None:
        if not hasattr(self, "combo_canvas_celltype"):
            return
        prev = self.combo_canvas_celltype.currentText()
        types: List[str] = []
        if self.df is not None and not self.df.empty:
            ct_col = self.celltype_col if self.celltype_col in self.df.columns else "cell_type"
            if ct_col in self.df.columns:
                vals = self.df[ct_col].astype("string").str.strip().dropna()
                types = sorted({str(v) for v in vals if str(v)})
        items = ["All Cells"] + types
        self.combo_canvas_celltype.blockSignals(True)
        try:
            self.combo_canvas_celltype.clear()
            self.combo_canvas_celltype.addItems(items)
            if prev in items:
                self.combo_canvas_celltype.setCurrentText(prev)
        finally:
            self.combo_canvas_celltype.blockSignals(False)

    def current_rois(self) -> List[ROISpec]:
        """Return active ``ROISpec`` definitions (tissue masks, inclusion ROIs, and exclusion holes)."""
        return list(self.rois)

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
        self.roisChanged.emit(list(self.rois))

    def clear_rois(self) -> None:
        """Clear explicit ROIs and revert to auto concave-hull tissue area estimation."""
        self._intensity_key = None
        self.set_rois([], source_mode=None)
        self._push_rois_to_viewer([])
        iris_log("IRIS-Analyzer", "Cell Density", "Cleared explicit ROIs.", flush=True)

    def _update_roi_status_label(self) -> None:
        mode = self.combo_area_mode.currentText()
        if not self.rois:
            if mode == "Viewer Boundary & QC Mask":
                self.lbl_roi_status.setText("Active ROIs: Syncing Viewer Boundary & QC Mask")
            elif mode == "Tissue QC Compartments (Annotated Regions)":
                self.lbl_roi_status.setText("Active ROIs: Syncing Tissue QC Compartments")
            elif mode == "Auto Intensity Mask":
                ch_lbl = (
                    self.btn_tissue_channels.text()
                    if hasattr(self, "btn_tissue_channels")
                    else (self.combo_channel.currentText() or "Ch 0")
                )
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
            _, raw_area = build_shapely_region(roi.inclusion_polygons, roi.exclusion_polygons)
            if str(getattr(roi, "coordinate_unit", "px")).strip().lower() == "um":
                total_um2 += raw_area
                total_px += raw_area / max(eff ** 2, 1e-12)
            else:
                total_px += raw_area
                sc = (
                    float(roi.microns_per_pixel)
                    if (roi.microns_per_pixel is not None and self.scale_calibrated)
                    else eff
                )
                total_um2 += raw_area * (sc ** 2)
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
        meta = (
            dict(getattr(layer, "metadata", None) or {})
            if isinstance(getattr(layer, "metadata", None), dict)
            else {}
        )
        meta["layer_type"] = "roi_preview"
        meta["base_name"] = layer_name
        layer.metadata = meta
        self._bind_layer_events(layer)
        legend = getattr(self.ctx, "legend_widget", None) if self.ctx is not None else None
        if legend is not None and hasattr(legend, "add_segmentation_row"):
            try:
                legend.add_segmentation_row(
                    layer,
                    getattr(layer, "name", layer_name),
                    edge_color,
                    layer_type="shapes",
                )
            except Exception:
                pass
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
        cur_mode = self.combo_area_mode.currentText()
        if rois:
            if cur_mode == "Auto Intensity Mask":
                self.set_rois(rois, source_mode="explicit")
            else:
                self._select_area_mode_silent("Custom Drawn / JSON ROIs")
                self.set_rois(rois, source_mode="Custom Drawn / JSON ROIs")
        else:
            self.set_rois([], source_mode=None)

    def draw_inclusion_polygon(self) -> Any:
        """Activate polygon drawing on the ``Density Inclusion ROIs`` napari shapes layer."""
        if self.combo_area_mode.currentText() != "Auto Intensity Mask":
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
        if self.combo_area_mode.currentText() != "Auto Intensity Mask":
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
        bounds_map = _collect_viewer_sample_bounds(
            viewer, default_scale=eff, state=getattr(self.ctx, "state", None)
        )

        incl_lyr = None
        excl_lyr = None
        has_any_roi = bool(rois)

        self._syncing_viewer = True
        try:
            if has_any_roi:
                incl_lyr = self._get_or_create_shapes_layer(
                    "Density Inclusion ROIs",
                    edge_color="#00E5FF",
                    face_color=[0.0, 0.9, 1.0, 0.15],
                )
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
            elif not incl_all:
                for lyr in getattr(viewer, "layers", []):
                    if getattr(lyr, "name", "") == "Density Inclusion ROIs":
                        lyr.data = []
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
        s_col = self._effective_sample_col(self.df) or COL_SAMPLE
        alpha = float(self.spin_alpha.value())
        self._hull_alpha = alpha
        _, _, coord_unit = resolve_data_scale_calibration(self.df)
        coords_in_um = coord_unit == "um" or bool(
            getattr(_graph_mod, "_is_canonical_xy_in_um", lambda *_: False)(self.df, self.df)
        )
        eff_scale = 1.0 if coords_in_um else float(self._effective_scale())
        hull_buffer_px = 5.0 / max(eff_scale, 1e-6)
        new_rois: List[ROISpec] = []
        if s_col in self.df.columns:
            for sample_name, sub in self.df.groupby(s_col, observed=True, sort=False):
                incl_polys, excl_polys = _concave_hull_region_compat(
                    sub, alpha_ratio=alpha, buffer_px=hull_buffer_px
                )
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
            incl_polys, excl_polys = _concave_hull_region_compat(
                self.df, alpha_ratio=alpha, buffer_px=hull_buffer_px
            )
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
        """Build per-sample ROIs from canvas or saved ``*_boundary.json`` and QC exclusion masks."""
        viewer = getattr(self.ctx, "viewer", None) if self.ctx is not None else None
        state = getattr(self.ctx, "state", None) if self.ctx is not None else None

        boundary_map: Dict[str, List[np.ndarray]] = {}
        boundary_excl_map: Dict[str, List[np.ndarray]] = {}
        boundary_unit_map: Dict[str, str] = {}
        boundary_mpp_map: Dict[str, Optional[float]] = {}
        boundary_raw_names: Dict[str, str] = {}
        excl_mask_map: Dict[str, np.ndarray] = {}
        active_scope_list = self._active_scope_samples()

        eff_scale = self._effective_scale()
        bounds_map = _collect_viewer_sample_bounds(
            viewer, default_scale=eff_scale, state=state
        )

        if viewer is not None:
            for lyr in getattr(viewer, "layers", []):
                lname = str(getattr(lyr, "name", "") or "").strip()
                meta = getattr(lyr, "metadata", None)
                ltype = meta.get("layer_type") if isinstance(meta, dict) else None
                is_boundary = (
                    lname.startswith("Boundary - ")
                    or lname.endswith(" - Tissue Boundary")
                    or lname == "Tissue Boundary"
                    or ltype == "tissue_boundary"
                )
                if is_boundary:
                    if isinstance(meta, dict) and meta.get("sample_name"):
                        sname = str(meta.get("sample_name")).strip()
                    elif lname.startswith("Boundary - "):
                        sname = lname[len("Boundary - ") :].strip()
                    elif lname.endswith(" - Tissue Boundary"):
                        sname = lname[: -len(" - Tissue Boundary")].strip()
                    elif len(active_scope_list) == 1:
                        sname = active_scope_list[0]
                    else:
                        sname = str(getattr(state, "current_sample_name", "") or "").strip()
                    data = getattr(lyr, "data", None)
                    if sname and data is not None and len(data) > 0:
                        b_entry = _match_bounds_for_sample(bounds_map, sname)
                        lyr_sc, lyr_tr = _layer_scale_and_translate(lyr, default_scale=eff_scale)
                        s_sc = b_entry["scale"] if b_entry is not None else lyr_sc
                        s_tr = b_entry["translate"] if b_entry is not None else lyr_tr
                        needs_align = (
                            b_entry is not None
                            and (
                                abs(lyr_tr[0] - s_tr[0]) > 1e-6
                                or abs(lyr_tr[1] - s_tr[1]) > 1e-6
                                or abs(lyr_sc[0] - s_sc[0]) > 1e-6
                                or abs(lyr_sc[1] - s_sc[1]) > 1e-6
                            )
                        )

                        def _to_local_px(raw_seq: Any) -> List[np.ndarray]:
                            out_p: List[np.ndarray] = []
                            for p_item in raw_seq or ():
                                if p_item is None:
                                    continue
                                arr = np.asarray(p_item, dtype=float)
                                if arr.ndim != 2 or len(arr) < 3 or arr.shape[1] < 2:
                                    continue
                                arr = arr[:, :2]
                                if needs_align:
                                    aligned = np.empty_like(arr, dtype=float)
                                    aligned[:, 0] = (arr[:, 0] * lyr_sc[0] + lyr_tr[0] - s_tr[0]) / s_sc[0]
                                    aligned[:, 1] = (arr[:, 1] * lyr_sc[1] + lyr_tr[1] - s_tr[1]) / s_sc[1]
                                    out_p.append(aligned)
                                else:
                                    out_p.append(arr)
                            return out_p

                        polys = _to_local_px(data)
                        if polys:
                            nkey = normalize_sample_key(sname)
                            boundary_map[nkey] = polys
                            boundary_unit_map[nkey] = "px"
                            boundary_mpp_map[nkey] = None
                            boundary_raw_names[nkey] = sname
                            raw_excl = meta.get("exclusion_polygons") if isinstance(meta, dict) else None
                            holes = _to_local_px(raw_excl) if raw_excl else []
                            if holes:
                                boundary_excl_map[nkey] = holes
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
        active_samples = list(active_scope_list)
        if not active_samples:
            if state is not None and isinstance(getattr(state, "file_map", None), dict) and state.file_map:
                active_samples = [str(k).strip() for k in state.file_map.keys() if str(k).strip()]
            else:
                active_samples = list(boundary_raw_names.values())

        new_rois: List[ROISpec] = []
        alpha = float(self.spin_alpha.value())
        s_col = (
            self._effective_sample_col(self.df)
            if self.df is not None and not self.df.empty
            else None
        )
        coords_in_um = False
        if self.df is not None and not self.df.empty:
            _, _, coord_u = resolve_data_scale_calibration(self.df)
            coords_in_um = coord_u == "um" or bool(
                getattr(_graph_mod, "_is_canonical_xy_in_um", lambda *_: False)(self.df, self.df)
            )
        hull_scale = 1.0 if coords_in_um else max(float(eff_scale), 1e-6)
        hull_buffer = 5.0 / hull_scale

        for sname in active_samples:
            nkey = normalize_sample_key(sname)
            if nkey not in boundary_map and state is not None:
                bpath = _resolve_sample_boundary_json_path(state, sname)
                if bpath is not None:
                    try:
                        loaded_b = load_boundary_json_rois(bpath)
                    except Exception:
                        loaded_b = []
                    if loaded_b:
                        broi = loaded_b[0]
                        boundary_map[nkey] = list(broi.inclusion_polygons)
                        if broi.exclusion_polygons:
                            boundary_excl_map[nkey] = list(broi.exclusion_polygons)
                        boundary_unit_map[nkey] = str(getattr(broi, "coordinate_unit", "px") or "px")
                        boundary_mpp_map[nkey] = broi.microns_per_pixel

            if use_qc and nkey not in excl_mask_map and state is not None:
                saved_excl = _load_saved_exclusion_mask_bool(state, sname)
                if saved_excl is not None:
                    excl_mask_map[nkey] = saved_excl

            incl_polys = list(boundary_map.get(nkey, []))
            excl_polys: List[np.ndarray] = list(boundary_excl_map.get(nkey, []))
            roi_unit = boundary_unit_map.get(nkey, "px")
            roi_mpp = boundary_mpp_map.get(nkey, None)

            if use_qc and nkey in excl_mask_map and np.any(excl_mask_map[nkey]):
                qc_holes_px = _binary_mask_to_polygons(excl_mask_map[nkey])
                if roi_unit == "um":
                    excl_polys.extend([arr * float(eff_scale) for arr in qc_holes_px])
                else:
                    excl_polys.extend(qc_holes_px)

            if not incl_polys and excl_polys and self.df is not None and not self.df.empty:
                if s_col and s_col in self.df.columns:
                    s_series = self.df[s_col].astype(str).str.strip()
                    sub = self.df[
                        (s_series == str(sname).strip())
                        | (s_series.map(normalize_sample_key) == nkey)
                    ]
                else:
                    sub = self.df
                if len(sub) >= 3:
                    hull_incl, hull_excl = _concave_hull_region_compat(
                        sub, alpha_ratio=alpha, buffer_px=hull_buffer
                    )
                    if coords_in_um and roi_unit == "px":
                        inv_sc = 1.0 / max(float(eff_scale), 1e-6)
                        incl_polys = [np.asarray(p, dtype=float) * inv_sc for p in hull_incl]
                        excl_polys = [
                            np.asarray(h, dtype=float) * inv_sc for h in hull_excl
                        ] + excl_polys
                    else:
                        incl_polys = hull_incl
                        excl_polys = list(hull_excl) + excl_polys

            if incl_polys:
                new_rois.append(
                    ROISpec(
                        name=f"{sname} Boundary",
                        sample=sname,
                        inclusion_polygons=incl_polys,
                        exclusion_polygons=excl_polys,
                        microns_per_pixel=roi_mpp,
                        coordinate_unit=roi_unit,
                    )
                )

        self._select_area_mode_silent("Viewer Boundary & QC Mask")
        self.set_rois(new_rois, source_mode="Viewer Boundary & QC Mask" if new_rois else None)
        if not new_rois:
            self.lbl_roi_status.setText(
                "No Viewer Boundary or QC Mask found; fallback is Auto Concave Hull."
            )
        return new_rois

    def sync_tissue_qc_compartment_rois(self) -> List[ROISpec]:
        """Vectorize painted or predicted non-excluded 1. Tissue QC regions into named ROIs."""
        viewer = getattr(self.ctx, "viewer", None) if self.ctx is not None else None
        state = getattr(self.ctx, "state", None) if self.ctx is not None else None

        ann_mask_map: Dict[str, np.ndarray] = {}
        ann_raw_names: Dict[str, str] = {}
        excl_mask_map: Dict[str, np.ndarray] = {}
        extra_classes: List[Any] = []
        active_scope_list = self._active_scope_samples()

        if viewer is not None:
            for lyr in getattr(viewer, "layers", []):
                lname = str(getattr(lyr, "name", "") or "").strip()
                meta = getattr(lyr, "metadata", None)
                ltype = meta.get("layer_type") if isinstance(meta, dict) else None
                if ltype == "annotated_regions" or lname.lower().startswith("annotated regions"):
                    sname = (
                        str(meta.get("sample_name")).strip()
                        if isinstance(meta, dict) and meta.get("sample_name")
                        else (
                            lname.split(" - ", 1)[-1].strip()
                            if " - " in lname
                            else (
                                active_scope_list[0]
                                if len(active_scope_list) == 1
                                else str(getattr(state, "current_sample_name", "") or "").strip()
                            )
                        )
                    )
                    arr = getattr(lyr, "data", None)
                    if sname and arr is not None:
                        arr_np = np.asarray(arr)
                        if arr_np.ndim > 2:
                            arr_np = arr_np[0]
                        if arr_np.ndim == 2 and np.any(arr_np > 0):
                            nkey = normalize_sample_key(sname)
                            ann_mask_map[nkey] = arr_np
                            ann_raw_names[nkey] = sname
                elif lname.startswith("Artifact Exclusion Mask") or ltype == "artifact_exclusion":
                    sname = (
                        str(meta.get("sample_name")).strip()
                        if isinstance(meta, dict) and meta.get("sample_name")
                        else lname.replace("Artifact Exclusion Mask - ", "").strip()
                    )
                    arr = getattr(lyr, "data", None)
                    if sname and arr is not None:
                        excl_mask_map[normalize_sample_key(sname)] = np.asarray(arr) > 0

        if state is not None:
            state_ann = getattr(state, "annotated_region_masks", None)
            if isinstance(state_ann, dict):
                for sname, arr in state_ann.items():
                    if arr is None:
                        continue
                    arr_np = np.asarray(arr)
                    if arr_np.ndim > 2:
                        arr_np = arr_np[0]
                    if arr_np.ndim == 2 and np.any(arr_np > 0):
                        nkey = normalize_sample_key(sname)
                        ann_mask_map[nkey] = arr_np
                        ann_raw_names.setdefault(nkey, str(sname))
            state_excl = getattr(state, "exclusion_masks", None)
            if isinstance(state_excl, dict):
                for sname, arr in state_excl.items():
                    if arr is not None:
                        excl_mask_map[normalize_sample_key(sname)] = np.asarray(arr) > 0

        active_samples = list(active_scope_list)
        if not active_samples:
            if ann_raw_names:
                active_samples = list(ann_raw_names.values())
            elif state is not None and isinstance(getattr(state, "file_map", None), dict) and state.file_map:
                active_samples = [str(k).strip() for k in state.file_map.keys() if str(k).strip()]
            elif state is not None and getattr(state, "current_sample_name", None):
                active_samples = [str(state.current_sample_name).strip()]

        use_qc = (
            bool(self.chk_subtract_qc_compartments.isChecked())
            if hasattr(self, "chk_subtract_qc_compartments")
            else True
        )
        for sname in active_samples:
            nkey = normalize_sample_key(sname)
            if nkey not in ann_mask_map and state is not None:
                saved_ann, saved_cls = _load_saved_annotated_region_mask(state, sname)
                if saved_ann is not None:
                    ann_mask_map[nkey] = saved_ann
                if saved_cls:
                    extra_classes.extend(saved_cls)
            if use_qc and nkey not in excl_mask_map and state is not None:
                saved_excl = _load_saved_exclusion_mask_bool(state, sname)
                if saved_excl is not None:
                    excl_mask_map[nkey] = saved_excl

        class_entries = _coerce_region_class_entries(
            getattr(state, "region_classes", None) if state is not None else None,
            extra_classes,
        )
        known_ids = {cid for cid, _, _ in class_entries}

        new_rois: List[ROISpec] = []
        for sname in active_samples:
            nkey = normalize_sample_key(sname)
            ann_arr = ann_mask_map.get(nkey)
            if ann_arr is None:
                continue
            present_ids = {int(v) for v in np.unique(ann_arr) if int(v) > 0}
            if not present_ids:
                continue
            excl_arr = excl_mask_map.get(nkey) if use_qc else None
            sample_specs = list(class_entries)
            for cid in sorted(present_ids - known_ids):
                sample_specs.append((cid, f"Region_{cid}", False))

            for cid, region_name, is_excluded in sample_specs:
                if is_excluded or cid not in present_ids:
                    continue
                comp_bool = ann_arr == int(cid)
                if excl_arr is not None and excl_arr.shape == comp_bool.shape:
                    comp_bool = comp_bool & (~excl_arr)
                if not np.any(comp_bool):
                    continue
                incl, excl = generate_mask_roi_polygons(
                    comp_bool,
                    min_area_px=10,
                    min_hole_area_px=10,
                    subtract_holes=True,
                    exclude_cell_holes=False,
                )
                if incl:
                    new_rois.append(
                        ROISpec(
                            name=region_name,
                            sample=sname,
                            inclusion_polygons=incl,
                            exclusion_polygons=excl,
                            microns_per_pixel=None,
                        )
                    )

        self._select_area_mode_silent("Tissue QC Compartments (Annotated Regions)")
        self.set_rois(
            new_rois,
            source_mode="Tissue QC Compartments (Annotated Regions)" if new_rois else None,
        )
        if not new_rois:
            self.lbl_roi_status.setText(
                "No painted or predicted Tissue QC compartments found for active sample(s)."
            )
        return new_rois

    def _resolve_sample_cell_coords_yx(
        self, sample_name: str, *, total_candidates: int = 1
    ) -> Optional[np.ndarray]:
        """Extract finite ``(N, 2)`` ``(Pos_Y, Pos_X)`` pixel coordinates for *sample_name*."""
        work_df = _coerce_df_input(self.df)
        if work_df is None or not isinstance(work_df, pd.DataFrame) or work_df.empty:
            return None
        if COL_X not in work_df.columns or COL_Y not in work_df.columns:
            try:
                work_df = ensure_canonical_dataframe(work_df, inplace=False, require_coordinates=False)
            except Exception:
                return None
        if COL_X not in work_df.columns or COL_Y not in work_df.columns:
            return None

        sub_df = work_df
        s_col = self._effective_sample_col(work_df)
        if s_col and s_col in work_df.columns:
            norm_target = normalize_sample_key(sample_name)
            s_vals = work_df[s_col].astype(str).str.strip()
            mask = (s_vals == str(sample_name).strip()) | (
                s_vals.map(normalize_sample_key) == norm_target
            )
            if mask.any():
                sub_df = work_df.loc[mask]
            elif total_candidates > 1 or int(work_df[s_col].nunique()) > 1:
                return None
            else:
                return None
        elif total_candidates > 1:
            return None

        ys = pd.to_numeric(sub_df[COL_Y], errors="coerce").to_numpy(dtype=np.float64)
        xs = pd.to_numeric(sub_df[COL_X], errors="coerce").to_numpy(dtype=np.float64)
        finite = np.isfinite(ys) & np.isfinite(xs)
        if not np.any(finite):
            return None
        return np.column_stack([ys[finite], xs[finite]])

    def run_auto_intensity_mask(self) -> List[ROISpec]:
        """Compatibility alias for ``run_auto_tissue_mask``."""
        return self.run_auto_tissue_mask()

    def run_auto_tissue_mask(self) -> List[ROISpec]:
        """Generate intensity-based tissue inclusion and strictly acellular lumen hole ROIs."""
        state = getattr(self.ctx, "state", None) if self.ctx is not None else None
        in_mem_images: Dict[str, Any] = {}
        in_mem_by_norm: Dict[str, Tuple[str, Any]] = {}
        if state is not None:
            multi = getattr(state, "multi_sample_images", None) or {}
            if multi:
                for k, v in multi.items():
                    if v is not None:
                        sk = str(k)
                        in_mem_images[sk] = v
                        nk = normalize_sample_key(sk)
                        if nk and nk not in in_mem_by_norm:
                            in_mem_by_norm[nk] = (sk, v)
            elif getattr(state, "raw_image", None) is not None:
                s_name = str(getattr(state, "current_sample_name", None) or "Sample_1")
                in_mem_images[s_name] = state.raw_image
                nk = normalize_sample_key(s_name)
                if nk:
                    in_mem_by_norm[nk] = (s_name, state.raw_image)

        sample_sources: List[Tuple[str, Any, Any]] = []
        if self.df is not None and isinstance(self.df, pd.DataFrame) and self.df.empty:
            target_samples: List[str] = []
        elif self._scope_mode in (SCOPE_ACTIVE, SCOPE_SELECTED) and not self._scoped_samples:
            target_samples = []
        else:
            active = self._active_scope_samples()
            if active:
                target_samples = active
            elif state is not None and isinstance(getattr(state, "file_map", None), dict) and state.file_map:
                target_samples = [str(k) for k in state.file_map.keys() if str(k).strip()]
            else:
                target_samples = list(in_mem_images.keys())

        for sname in target_samples:
            if sname in in_mem_images:
                sample_sources.append((sname, in_mem_images[sname], None))
                continue
            nk = normalize_sample_key(sname)
            if nk and nk in in_mem_by_norm:
                sample_sources.append((sname, in_mem_by_norm[nk][1], None))
                continue
            f_entry = _resolve_sample_file_entry(state, sname)
            if f_entry is not None:
                sample_sources.append((sname, None, f_entry))

        if not sample_sources:
            self.lbl_roi_status.setText(
                "No raw image in state; use Auto Concave Hull or Import JSON."
            )
            return []

        channels, method, t_scale, sigma_px, min_area_px, min_hole_px = (
            self._intensity_params_px()
        )
        exclude_cell_holes = (
            bool(self.chk_exclude_cell_holes.isChecked())
            if hasattr(self, "chk_exclude_cell_holes")
            else True
        )
        ch_names = [
            self.combo_channel.itemText(i) or f"Ch {i}"
            for i in channels
            if 0 <= i < self.combo_channel.count()
        ]
        ch_label = ", ".join(ch_names) if ch_names else ", ".join(f"Ch {i}" for i in channels)

        try:
            from iris_viewer.io.loaders import load_multichannel_tiff as _load_mc_tiff
        except ImportError:
            _load_mc_tiff = None
        import tifffile as _tifffile

        total_imgs = max(1, len(sample_sources))
        new_rois: List[ROISpec] = []
        resolved_names: List[str] = []
        for sample_name, in_mem_img, f_entry in sample_sources:
            img = in_mem_img
            if img is None and f_entry is not None:
                try:
                    if callable(_load_mc_tiff):
                        img, _ = _load_mc_tiff(f_entry)
                    else:
                        fpath = _extract_path_from_file_entry(f_entry)
                        if fpath is not None and fpath.is_file():
                            img = _tifffile.imread(str(fpath))
                except Exception:
                    img = None
                slice_fn = getattr(state, "slice_selected_channels", None)
                if img is not None and callable(slice_fn):
                    img = slice_fn(sample_name, img)
            if img is None:
                continue
            resolved_names.append(sample_name)
            cell_mask = resolve_sample_cell_mask(
                self.ctx, sample_name, total_candidates=total_imgs
            )
            cell_coords_yx = self._resolve_sample_cell_coords_yx(
                sample_name, total_candidates=total_imgs
            )
            _mask, incl, excl = generate_intensity_tissue_mask_and_polygons(
                img,
                channel_idx=channels[0] if channels else 0,
                channel_indices=channels,
                method=method,
                threshold_scale=t_scale,
                gaussian_sigma=sigma_px,
                min_area_px=min_area_px,
                min_hole_area_px=min_hole_px,
                cell_mask=cell_mask,
                cell_coords_yx=cell_coords_yx,
                exclude_cell_holes=exclude_cell_holes,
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
        scope_key = tuple(sorted(self._active_scope_samples() or resolved_names))
        self._select_area_mode_silent("Auto Intensity Mask")
        self._intensity_key = (
            tuple(channels),
            method,
            round(t_scale, 4),
            round(sigma_px, 4),
            int(min_area_px),
            int(min_hole_px),
            exclude_cell_holes,
            scope_key,
        )
        self.set_rois(new_rois, source_mode="Auto Intensity Mask" if new_rois else None)
        self._push_rois_to_viewer(new_rois)
        iris_log(
            "IRIS-Analyzer",
            "Cell Density",
            f"Generated {len(new_rois)} intensity tissue ROI(s) ({method}, scale={t_scale:.2f}x, {ch_label}).",
            flush=True,
        )
        return new_rois

    def _resolve_image_shape_hw(self, sample_name: Optional[str]) -> Optional[Tuple[int, int]]:
        state = getattr(self.ctx, "state", None) if self.ctx is not None else None
        if state is None:
            return None
        img = None
        multi = getattr(state, "multi_sample_images", None) or {}
        if multi:
            if sample_name and sample_name in multi:
                img = multi[sample_name]
            elif sample_name:
                nkey = normalize_sample_key(sample_name)
                for k, v in multi.items():
                    if normalize_sample_key(str(k)) == nkey:
                        img = v
                        break
            if img is None and len(multi) == 1:
                img = next(iter(multi.values()))
        elif getattr(state, "raw_image", None) is not None:
            img = state.raw_image
        if img is None:
            return None
        arr = np.asarray(img)
        if arr.ndim == 2:
            return (int(arr.shape[0]), int(arr.shape[1]))
        if arr.ndim == 3:
            if arr.shape[0] <= 16 or arr.shape[-1] > 16:
                return (int(arr.shape[1]), int(arr.shape[2]))
            return (int(arr.shape[0]), int(arr.shape[1]))
        if arr.ndim >= 2:
            return (int(arr.shape[-2]), int(arr.shape[-1]))
        return None

    def _prompt_save_tissue_mask(self) -> None:
        rois_to_save = self._filter_rois_for_scope(self.rois) or list(self.rois)
        if not rois_to_save:
            self.lbl_roi_status.setText(
                "No tissue ROIs to save; generate or draw ROIs first."
            )
            return
        filepath, _ = QFileDialog.getSaveFileName(
            self,
            "Save Tissue Mask Bundle",
            "tissue_mask.tiff",
            "TIFF Masks (*.tiff *.tif)",
        )
        if filepath:
            self.save_tissue_mask_to_path(filepath)

    def save_tissue_mask_to_path(
        self, filepath: Union[str, Path]
    ) -> List[Tuple[Path, Path]]:
        """Save current editable tissue ROIs as ``<stem>.tiff`` binary mask and ``.json`` bundle."""
        rois_to_save = self._filter_rois_for_scope(self.rois) or list(self.rois)
        if not rois_to_save:
            return []

        channels, method, t_scale, sigma_px, min_area_px, min_hole_px = (
            self._intensity_params_px()
        )
        extra_meta = {
            "channels": list(channels),
            "method": method,
            "threshold_scale": float(t_scale),
            "gaussian_sigma_px": float(sigma_px),
            "min_area_px": int(min_area_px),
            "min_hole_area_px": int(min_hole_px),
        }

        by_sample: Dict[Optional[str], List[ROISpec]] = {}
        for r in rois_to_save:
            by_sample.setdefault(r.sample, []).append(r)

        base_path = Path(filepath)
        stem_path = (
            base_path
            if base_path.suffix.lower() in (".tif", ".tiff")
            else base_path.with_suffix(".tiff")
        )
        mpp = float(self.scale_factor) if self.scale_calibrated else None
        saved_bundles: List[Tuple[Path, Path]] = []

        if len(by_sample) <= 1:
            sname, group = next(iter(by_sample.items()))
            incl_all: List[np.ndarray] = []
            excl_all: List[np.ndarray] = []
            for r in group:
                incl_all.extend(r.inclusion_polygons)
                excl_all.extend(r.exclusion_polygons)
            shape_hw = self._resolve_image_shape_hw(sname)
            eff_mpp = mpp if mpp is not None else group[0].microns_per_pixel
            tiff_p, json_p = save_tissue_mask_bundle(
                stem_path,
                incl_all,
                excl_all,
                shape_hw=shape_hw,
                sample_name=sname,
                microns_per_pixel=eff_mpp,
                metadata=extra_meta,
            )
            saved_bundles.append((tiff_p, json_p))
        else:
            for sname, group in by_sample.items():
                safe = (
                    "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in str(sname or "sample"))
                    .strip("_")
                    or "sample"
                )
                target = stem_path.with_name(f"{stem_path.stem}_{safe}{stem_path.suffix}")
                incl_all = []
                excl_all = []
                for r in group:
                    incl_all.extend(r.inclusion_polygons)
                    excl_all.extend(r.exclusion_polygons)
                shape_hw = self._resolve_image_shape_hw(sname)
                eff_mpp = mpp if mpp is not None else group[0].microns_per_pixel
                tiff_p, json_p = save_tissue_mask_bundle(
                    target,
                    incl_all,
                    excl_all,
                    shape_hw=shape_hw,
                    sample_name=sname,
                    microns_per_pixel=eff_mpp,
                    metadata=extra_meta,
                )
                saved_bundles.append((tiff_p, json_p))

        self.lbl_roi_status.setText(
            f"Saved {len(saved_bundles)} tissue mask bundle(s) ({saved_bundles[0][0].name})."
        )
        iris_log(
            "IRIS-Analyzer",
            "Cell Density",
            f"Saved {len(saved_bundles)} tissue mask bundle(s) starting at {stem_path.name}.",
            flush=True,
        )
        return saved_bundles

    def _prompt_load_tissue_mask(self) -> None:
        filepath, _ = QFileDialog.getOpenFileName(
            self,
            "Load Tissue Mask Bundle",
            "",
            "Tissue Mask Bundles (*.json *.tiff *.tif);;JSON Polygons (*.json);;TIFF Masks (*.tiff *.tif)",
        )
        if filepath:
            self.load_tissue_mask_from_path(filepath)

    def load_tissue_mask_from_path(self, filepath: Union[str, Path]) -> List[ROISpec]:
        """Load editable tissue ROIs from a saved ``.json`` bundle or ``.tif``/``.tiff`` mask."""
        bundle = load_tissue_mask_bundle(filepath)
        loaded_rois = list(bundle.get("rois") or [])
        if loaded_rois:
            self._select_area_mode_silent("Auto Intensity Mask")
        self.set_rois(loaded_rois, source_mode="explicit" if loaded_rois else None)
        self._push_rois_to_viewer(loaded_rois)
        iris_log(
            "IRIS-Analyzer",
            "Cell Density",
            f"Loaded {len(loaded_rois)} tissue ROI(s) from {Path(filepath).name} (source={bundle.get('source', 'file')}).",
            flush=True,
        )
        return loaded_rois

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
        elif isinstance(payload, dict) and ("vertices" in payload or "inclusion_polygons" in payload):
            raw_inc = payload.get("inclusion_polygons") or (
                [payload["vertices"]] if "vertices" in payload else []
            )
            items = [
                {
                    "name": f"{payload.get('sample_name', 'ROI')} Boundary",
                    "sample": payload.get("sample_name"),
                    "inclusion_polygons": raw_inc,
                    "exclusion_polygons": payload.get("exclusion_polygons", []),
                    "microns_per_pixel": payload.get("scale"),
                    "coordinate_unit": payload.get("coordinate_unit", "px"),
                }
            ]
        else:
            items = []

        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                continue
            raw_mpp = item.get("microns_per_pixel")
            if isinstance(raw_mpp, Sequence) and not isinstance(raw_mpp, (str, bytes)) and len(raw_mpp) > 0:
                raw_mpp = raw_mpp[-1]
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

    def _current_unit_code(self, *, calibrated: Optional[bool] = None) -> str:
        is_cal = self.scale_calibrated if calibrated is None else bool(calibrated)
        choices = CALIBRATED_UNIT_CHOICES if is_cal else UNCALIBRATED_UNIT_CHOICES
        idx = self.combo_unit.currentIndex()
        if 0 <= idx < len(choices) and self.combo_unit.currentText() == choices[idx][0]:
            return choices[idx][1]
        return density_unit_code_from_label(
            self.combo_unit.currentText(),
            calibrated=is_cal,
        )

    def compute_density(self) -> Optional[DensityResult]:
        """Execute calibrated spatial density calculation and update preview and Studio."""
        if self.df is None or self.df.empty:
            self._render_preview()
            return None

        unit_code = self._current_unit_code(calibrated=self.scale_calibrated)
        eff_alpha = (
            float(self.spin_alpha.value())
            if hasattr(self, "spin_alpha")
            else 0.30
        )

        area_mode = self.combo_area_mode.currentText()
        use_fallback_unmatched = False
        if self._roi_source_mode == "explicit" and self.rois:
            effective_rois = self._filter_rois_for_scope(self.rois)
        elif area_mode == "Viewer Boundary & QC Mask":
            self.sync_viewer_boundary_rois()
            effective_rois = self._filter_rois_for_scope(self.rois)
            use_fallback_unmatched = True
        elif area_mode == "Tissue QC Compartments (Annotated Regions)":
            self.sync_tissue_qc_compartment_rois()
            effective_rois = self._filter_rois_for_scope(self.rois)
        elif area_mode == "Auto Intensity Mask":
            channels, method, t_scale, sigma_px, min_area_px, min_hole_px = (
                self._intensity_params_px()
            )
            exclude_cell_holes = (
                bool(self.chk_exclude_cell_holes.isChecked())
                if hasattr(self, "chk_exclude_cell_holes")
                else True
            )
            cur_key = (
                tuple(channels),
                method,
                round(t_scale, 4),
                round(sigma_px, 4),
                int(min_area_px),
                int(min_hole_px),
                exclude_cell_holes,
                tuple(sorted(self._active_scope_samples())),
            )
            if (
                self._roi_source_mode != "Auto Intensity Mask"
                or not self.rois
                or self._intensity_key != cur_key
            ):
                self.run_auto_tissue_mask()
            effective_rois = self._filter_rois_for_scope(self.rois)
            use_fallback_unmatched = True
        elif area_mode == "Custom Drawn / JSON ROIs":
            if not self.rois:
                self._sync_rois_from_viewer()
            effective_rois = self._filter_rois_for_scope(self.rois)
        else:
            hull_alpha = getattr(self, "_hull_alpha", eff_alpha)
            if (
                self._roi_source_mode == "Auto Concave Hull"
                and self.rois
                and abs(eff_alpha - float(hull_alpha)) <= 1e-6
            ):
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
                        coordinate_unit=str(getattr(r, "coordinate_unit", "px") or "px"),
                    )
                    for r in effective_rois
                ]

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
        eff_image_shapes = dict(self._image_shapes) if self._image_shapes is not None else None
        eff_donor_col = (
            self.donor_col if (self.donor_col and self.donor_col in self.df.columns) else None
        )
        self.last_result = compute_cell_density(
            self.df,
            cell_type_col=self.celltype_col,
            sample_col=eff_sample_col,
            donor_col=eff_donor_col,
            scale_factor=eff_scale,
            rois=rois_arg,
            image_shapes=eff_image_shapes,
            group_map=eff_group_map,
            unit=unit_code,
            alpha_ratio=eff_alpha,
            area_mode="auto_concave_hull",
            fallback_unmatched_samples=use_fallback_unmatched,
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
            ax.set_facecolor(COLOR_WELL_BG)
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
            self.figure.patch.set_facecolor(COLOR_WELL_BG)
            ax.set_facecolor(COLOR_WELL_BG)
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
            self.figure.patch.set_facecolor(COLOR_WELL_BG)
            ax.set_facecolor(COLOR_WELL_BG)
            self.canvas.draw_idle()
            return

        unit_key = str((self.last_result.metadata or {}).get("unit", "") or "").strip() or None
        if "Area_um2" in sub_rep.columns and "Count" in sub_rep.columns:
            sample_rep = aggregate_sample_densities_by_type(sub_rep, unit_key=unit_key)
        else:
            sample_rep = sub_rep
        means = (
            sample_rep.groupby("cell_type", observed=True)["Density"]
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
        self.figure.patch.set_facecolor(COLOR_WELL_BG)
        ax.set_facecolor(COLOR_WELL_BG)
        try:
            self.figure.tight_layout()
        except Exception:
            pass
        self.canvas.draw_idle()

    def clear_canvas_overlays(self) -> int:
        """Clear Local Cell Density spatial overlays from the Napari canvas."""
        return clear_canvas_overlays(self.ctx, "density")

    def show_overlay_on_canvas(self) -> List[Any]:
        """Render Local Cell Density (mask/Voronoi/centroid) onto the Napari canvas."""
        self.clear_canvas_overlays()
        viewer = getattr(self.ctx, "viewer", None) if self.ctx is not None else None
        if viewer is None or self.df is None or self.df.empty:
            return []

        if not self._user_selected_geometry:
            self._auto_select_render_geometry()

        canvas_ctx = resolve_spatial_canvas_context(
            self.ctx,
            "density",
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
        if eff_geom == GEOMETRY_CENTROID:
            eff_geom = GEOMETRY_VORONOI
        created = self._render_local_density_overlay(viewer, canvas_ctx, geometry=eff_geom)
        if created:
            _refresh_outer_contours_if_present(self.ctx)
        return created

    def _filter_df_to_active_canvas_samples(
        self,
        work_df: pd.DataFrame,
        canvas_ctx: SpatialCanvasContext,
    ) -> Tuple[pd.DataFrame, str]:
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
            return work_df.loc[mask].reset_index(drop=True), s_col
        return work_df.reset_index(drop=True), s_col

    def _resolve_overlay_density_scale(self, vor_unit_label: str, *, calibrated: bool) -> Tuple[float, str]:
        unit_code = self._current_unit_code(calibrated=calibrated)
        label_by_code = {
            "mm2": "cells/mm\u00b2",
            "1e4_um2": "cells/10^4 \u00b5m\u00b2",
            "um2": "cells/\u00b5m\u00b2",
            "1e6_px2": "cells/10^6 px\u00b2",
            "1e4_px2": "cells/10^4 px\u00b2",
            "px2": "cells/px\u00b2",
        }
        rel_per_1e6 = {
            "mm2": 1.0,
            "1e4_um2": 1e-2,
            "um2": 1e-6,
            "1e6_px2": 1.0,
            "1e4_px2": 1e-2,
            "px2": 1e-6,
        }
        mult_rel = float(rel_per_1e6.get(unit_code, 1.0))
        scale_mult = mult_rel if vor_unit_label == "cells/mm\u00b2" else (1_000_000.0 * mult_rel)
        return scale_mult, label_by_code.get(unit_code, vor_unit_label)

    def _render_local_density_overlay(
        self,
        viewer: Any,
        canvas_ctx: SpatialCanvasContext,
        *,
        geometry: str = GEOMETRY_VORONOI,
    ) -> List[Any]:
        work_df = self.df.copy()
        focus = self.combo_canvas_celltype.currentText().strip() or "All Cells"
        ct_col = self.celltype_col if self.celltype_col in work_df.columns else "cell_type"
        if focus != "All Cells" and ct_col in work_df.columns:
            work_df = work_df[work_df[ct_col].astype(str).str.strip() == focus]
        if work_df.empty:
            self.lbl_roi_status.setText(f"No cells found for target type '{focus}'.")
            return []

        work_df, s_col = self._filter_df_to_active_canvas_samples(work_df, canvas_ctx)
        if work_df.empty:
            return []

        geom = normalize_render_geometry(
            geometry,
            ctx=self.ctx,
            df=work_df,
            scoped_samples=self._scoped_samples,
        )
        if geom == GEOMETRY_CENTROID:
            geom = GEOMETRY_VORONOI

        active_rois = (
            self._filter_rois_for_scope(self.rois)
            if getattr(self, "rois", None)
            else []
        )
        eff_scale = float(canvas_ctx.scale_val)
        radius_px = self._get_voronoi_radius_px()
        vor_radius_arg = (
            radius_px * eff_scale if canvas_ctx.calibrated else radius_px
        )

        raster_fn = getattr(_graph_mod, "build_bounded_voronoi_raster", None)
        raster_threshold = int(getattr(_graph_mod, "VORONOI_RASTER_THRESHOLD", 15_000))
        use_raster_voronoi = (
            geom == GEOMETRY_VORONOI
            and callable(raster_fn)
            and len(work_df) > raster_threshold
            and hasattr(viewer, "add_labels")
        )

        unit_code = self._current_unit_code(calibrated=bool(canvas_ctx.calibrated))
        unit_label_map = {
            "mm2": "cells/mm\u00b2",
            "1e4_um2": "cells/10^4 \u00b5m\u00b2",
            "um2": "cells/\u00b5m\u00b2",
            "1e6_px2": "cells/10^6 px\u00b2",
            "1e4_px2": "cells/10^4 px\u00b2",
            "px2": "cells/px\u00b2",
        }
        rel_per_1e6 = {
            "mm2": 1.0,
            "1e4_um2": 1e-2,
            "um2": 1e-6,
            "1e6_px2": 1.0,
            "1e4_px2": 1e-2,
            "px2": 1e-6,
        }

        if use_raster_voronoi:
            from iris_analyzer.density import rasterize_roi_polygons_to_mask

            resolved_s_col = s_col if s_col in work_df.columns else COL_SAMPLE
            sample_slices_map: Dict[str, np.ndarray] = {}
            if resolved_s_col in work_df.columns:
                s_vals = work_df[resolved_s_col].where(work_df[resolved_s_col].notna(), "Sample_0").astype(str)
                for sn in dict.fromkeys(s_vals.tolist()):
                    sample_slices_map[sn] = np.flatnonzero(s_vals.to_numpy() == sn)
            else:
                sample_slices_map["Sample_0"] = np.arange(len(work_df), dtype=np.int64)

            is_cal = bool(canvas_ctx.calibrated and eff_scale > 0.0)
            px_area_factor = ((eff_scale ** 2) / 1_000_000.0) if is_cal else (1.0 / 1_000_000.0)
            unit_mult = float(rel_per_1e6.get(unit_code, 1.0))
            overlay_unit_label = unit_label_map.get(
                unit_code, "cells/mm\u00b2" if is_cal else "cells/px\u00b2"
            )

            raster_entries: List[Tuple[str, np.ndarray, Tuple[float, float], Tuple[float, float], np.ndarray, np.ndarray]] = []
            all_log_vals: List[np.ndarray] = []
            for s_name, idx_arr in sample_slices_map.items():
                sub_df = work_df.iloc[idx_arr]
                if sub_df.empty:
                    continue
                xs = pd.to_numeric(sub_df[COL_X], errors="coerce").to_numpy(dtype=np.float64)
                ys = pd.to_numeric(sub_df[COL_Y], errors="coerce").to_numpy(dtype=np.float64)
                fin = np.isfinite(xs) & np.isfinite(ys)
                if not np.any(fin):
                    continue
                coords_yx = np.column_stack([ys[fin], xs[fin]])
                seed_ids = np.arange(1, len(coords_yx) + 1, dtype=np.int32)
                shape_hw = canvas_ctx.image_shape_for(s_name)
                if shape_hw is None:
                    h_est = max(64, int(np.ceil(float(np.max(coords_yx[:, 0])) + radius_px + 4.0)))
                    w_est = max(64, int(np.ceil(float(np.max(coords_yx[:, 1])) + radius_px + 4.0)))
                    shape_hw = (h_est, w_est)

                incl_polys: List[np.ndarray] = []
                excl_polys: List[np.ndarray] = []
                clip_ctx = canvas_ctx.clip_polygons_for(s_name)
                if clip_ctx:
                    incl_polys.extend([np.asarray(p, dtype=np.float64) for p in clip_ctx])
                excl_ctx = canvas_ctx.exclusion_polygons_for(s_name)
                if excl_ctx:
                    excl_polys.extend([np.asarray(p, dtype=np.float64) for p in excl_ctx])
                norm_s = normalize_sample_key(s_name)
                for roi in active_rois:
                    r_samp = getattr(roi, "sample", None)
                    if r_samp is None or not str(r_samp).strip():
                        if len(sample_slices_map) != 1:
                            continue
                    elif str(r_samp) != s_name and normalize_sample_key(r_samp) != norm_s:
                        continue
                    incl_polys.extend(getattr(roi, "inclusion_polygons", []) or ())
                    excl_polys.extend(getattr(roi, "exclusion_polygons", []) or ())

                roi_mask = None
                excl_mask = None
                if (incl_polys or excl_polys) and int(shape_hw[0]) * int(shape_hw[1]) <= 64_000_000:
                    if incl_polys:
                        roi_mask = rasterize_roi_polygons_to_mask(shape_hw, incl_polys, excl_polys) > 0
                    elif excl_polys:
                        excl_mask = rasterize_roi_polygons_to_mask(shape_hw, excl_polys, None) > 0

                labels_grid, r_scale_yx, r_trans_yx = raster_fn(
                    coords_yx,
                    seed_ids,
                    shape_hw,
                    float(radius_px),
                    roi_mask=roi_mask,
                    exclusion_mask=excl_mask,
                )
                counts = np.bincount(labels_grid.ravel(), minlength=len(seed_ids) + 1)[1:]
                cell_px_area = (
                    counts.astype(np.float64) * float(r_scale_yx[0]) * float(r_scale_yx[1])
                )
                dens_vals = np.where(
                    cell_px_area > 0.0,
                    unit_mult / np.maximum(cell_px_area * px_area_factor, 1e-18),
                    np.nan,
                )
                valid_d = np.isfinite(dens_vals) & (dens_vals > 0.0)
                if np.any(valid_d):
                    all_log_vals.append(np.log10(dens_vals[valid_d]))
                    raster_entries.append((s_name, labels_grid, r_scale_yx, r_trans_yx, seed_ids, dens_vals))

            if not all_log_vals:
                return []
            concat_logs = np.concatenate(all_log_vals)
            vmin = float(np.min(concat_logs))
            vmax = float(np.max(concat_logs))

            try:
                from napari.utils.colormaps import DirectLabelColormap as _DirectLabelColormap
            except ImportError:
                _DirectLabelColormap = None

            created: List[Any] = []
            multi = len(raster_entries) > 1
            for s_name, labels_grid, r_scale_yx, r_trans_yx, seed_ids, dens_vals in raster_entries:
                valid_d = np.isfinite(dens_vals) & (dens_vals > 0.0)
                valid_seeds = seed_ids[valid_d]
                log_v = np.log10(dens_vals[valid_d])
                rgba = map_values_to_rgba(
                    log_v,
                    cmap_name="viridis",
                    vmin=vmin,
                    vmax=vmax,
                    alpha=0.78,
                )
                color_dict: Dict[Any, Any] = {
                    0: (0.0, 0.0, 0.0, 0.0),
                    None: (0.0, 0.0, 0.0, 0.0),
                }
                for sid, col_rgba in zip(valid_seeds.tolist(), rgba):
                    color_dict[int(sid)] = tuple(float(x) for x in col_rgba)

                trans = canvas_ctx.translation_for(s_name)
                total_scale = (eff_scale * float(r_scale_yx[0]), eff_scale * float(r_scale_yx[1]))
                total_trans = (
                    trans[0] + eff_scale * float(r_trans_yx[0]),
                    trans[1] + eff_scale * float(r_trans_yx[1]),
                )
                layer_name = f"Density Voronoi - {s_name}" if multi else "Density Voronoi"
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
                    sample_name=s_name,
                    tab_key="density",
                    base_name="Density Voronoi",
                    legend_color="#35B779",
                    layer_type="labels",
                    extra_metadata={
                        "target_cell_type": focus,
                        "unit_label": overlay_unit_label,
                        "geometry": GEOMETRY_VORONOI,
                        "rasterized": True,
                        "_iris_overlay": True,
                        "_iris_colorbar_spec": {
                            "title": f"log10({overlay_unit_label})",
                            "vmin": float(vmin),
                            "vmax": float(vmax),
                            "cmap": "viridis",
                        },
                    },
                )
                created.append(lyr)
            iris_log(
                "IRIS-Analyzer",
                "Cell Density",
                f"Rendered rasterized Local Cell Density ({focus}, {len(work_df):,} cells) across {len(created)} sample(s).",
                flush=True,
            )
            return created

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
            rois=active_rois or None,
        )

        unit_mult, overlay_unit_label = self._resolve_overlay_density_scale(
            vor.unit_label, calibrated=bool(canvas_ctx.calibrated)
        )
        dens_all = np.asarray(vor.local_density, dtype=np.float64) * unit_mult
        valid_global = np.isfinite(dens_all) & (dens_all > 0.0)
        if not np.any(valid_global):
            return []
        log_global = np.log10(dens_all[valid_global])
        vmin = float(np.min(log_global))
        vmax = float(np.max(log_global))

        created = []
        n_samples = len(vor.sample_slices)
        multi = n_samples > 1

        for s_name, idx_arr in vor.sample_slices.items():
            sub_df = work_df.iloc[idx_arr]
            sub_dens = dens_all[idx_arr]
            trans = canvas_ctx.translation_for(s_name)

            if geom == GEOMETRY_MASK and hasattr(viewer, "add_image"):
                mask_2d = resolve_sample_nuclear_mask(
                    self.ctx, s_name, total_candidates=max(1, n_samples)
                )
                if mask_2d is not None:
                    obj_ids = resolve_cell_mask_ids(mask_2d, sub_df)
                    valid_mask_cells = (obj_ids > 0) & np.isfinite(sub_dens) & (sub_dens > 0.0)
                    if np.any(valid_mask_cells):
                        log_vals = np.full(len(sub_df), np.nan, dtype=np.float64)
                        log_vals[valid_mask_cells] = np.log10(sub_dens[valid_mask_cells])
                        layer_name = f"Density Mask - {s_name}" if multi else "Density Mask"
                        lyr = render_scalar_values_on_mask(
                            viewer,
                            mask_2d,
                            obj_ids,
                            log_vals,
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
                                tab_key="density",
                                base_name="Density Mask",
                                legend_color="#35B779",
                                layer_type="image",
                                extra_metadata={
                                    "target_cell_type": focus,
                                    "unit_label": overlay_unit_label,
                                    "geometry": GEOMETRY_MASK,
                                    "_iris_overlay": True,
                                    "_iris_colorbar_spec": {
                                        "title": f"log10({overlay_unit_label})",
                                        "vmin": float(vmin),
                                        "vmax": float(vmax),
                                        "cmap": "viridis",
                                    },
                                },
                            )
                            created.append(lyr)

            elif geom == GEOMETRY_VORONOI and hasattr(viewer, "add_shapes"):
                polys: List[np.ndarray] = []
                log_vals_list: List[float] = []
                for idx in idx_arr:
                    poly = vor.polygons_yx[int(idx)]
                    d_val = float(dens_all[int(idx)])
                    if poly is None or len(poly) < 3 or not np.isfinite(d_val) or d_val <= 0.0:
                        continue
                    polys.append(poly)
                    log_vals_list.append(float(np.log10(d_val)))
                if polys:
                    rgba = map_values_to_rgba(
                        np.asarray(log_vals_list, dtype=np.float64),
                        cmap_name="viridis",
                        vmin=vmin,
                        vmax=vmax,
                        alpha=0.68,
                    )
                    layer_name = f"Density Voronoi - {s_name}" if multi else "Density Voronoi"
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
                        tab_key="density",
                        base_name="Density Voronoi",
                        legend_color="#35B779",
                        layer_type="shapes",
                        extra_metadata={
                            "target_cell_type": focus,
                            "unit_label": overlay_unit_label,
                            "geometry": GEOMETRY_VORONOI,
                            "scalar_values": log_vals_list,
                            "_iris_overlay": True,
                            "_iris_colorbar_spec": {
                                "title": f"log10({overlay_unit_label})",
                                "vmin": float(vmin),
                                "vmax": float(vmax),
                                "cmap": "viridis",
                            },
                        },
                    )
                    created.append(lyr)

        if not created and geom == GEOMETRY_MASK:
            self.lbl_roi_status.setText(
                "No nuclear segmentation mask available for selected sample(s)."
            )
            return []

        iris_log(
            "IRIS-Analyzer",
            "Cell Density",
            f"Rendered Local Cell Density ({focus}, geometry={geom}) across {len(created)} sample(s).",
            flush=True,
        )
        return created

    def _on_canvas_double_click(self, _event: Any) -> None:
        """Open Figure Studio on canvas double-click without returning a Qt value."""
        self.open_popup_window()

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
        """Export Density area mode, ROI polygons, unit selection, and overlay settings."""
        return {
            "area_mode": self.combo_area_mode.currentText(),
            "user_selected_area_mode": bool(self._user_selected_area_mode),
            "roi_source_mode": self._roi_source_mode,
            "alpha": float(self.spin_alpha.value()),
            "subtract_qc": bool(self.chk_subtract_qc.isChecked()),
            "subtract_qc_compartments": bool(self.chk_subtract_qc_compartments.isChecked()),
            "selected_tissue_channels": [int(i) for i in self.get_selected_tissue_channels()],
            "thresh_method": self.combo_thresh.currentText(),
            "thresh_scale": float(self.spin_thresh_scale.value()),
            "tissue_sigma": float(self.spin_tissue_sigma.value()),
            "min_tissue_area": float(self.spin_min_tissue_area.value()),
            "min_hole_area": float(self.spin_min_hole_area.value()),
            "exclude_cell_holes": bool(self.chk_exclude_cell_holes.isChecked()),
            "unit_code": str(self.combo_unit.currentData() or ""),
            "unit_text": self.combo_unit.currentText(),
            "render_geometry": self.combo_render_geometry.currentText(),
            "user_selected_geometry": bool(self._user_selected_geometry),
            "voronoi_radius": float(self.spin_voronoi_radius.value()),
            "canvas_celltype": self.combo_canvas_celltype.currentText(),
            "rois": serialize_roi_specs(self.rois),
        }

    def apply_ui_state(self, cfg: Dict[str, Any]) -> None:
        """Restore Density area mode, ROI polygons, unit selection, and overlay settings."""
        if not isinstance(cfg, dict):
            return
        if "user_selected_area_mode" in cfg:
            self._user_selected_area_mode = bool(cfg["user_selected_area_mode"])
        if "area_mode" in cfg and cfg["area_mode"]:
            self._select_area_mode_silent(str(cfg["area_mode"]))

        for key, spin in (
            ("alpha", self.spin_alpha),
            ("thresh_scale", self.spin_thresh_scale),
            ("tissue_sigma", self.spin_tissue_sigma),
            ("min_tissue_area", self.spin_min_tissue_area),
            ("min_hole_area", self.spin_min_hole_area),
            ("voronoi_radius", self.spin_voronoi_radius),
        ):
            if key in cfg and cfg[key] is not None:
                spin.blockSignals(True)
                spin.setValue(float(cfg[key]))
                spin.blockSignals(False)

        for key, chk in (
            ("subtract_qc", self.chk_subtract_qc),
            ("subtract_qc_compartments", self.chk_subtract_qc_compartments),
            ("exclude_cell_holes", self.chk_exclude_cell_holes),
        ):
            if key in cfg:
                chk.blockSignals(True)
                chk.setChecked(bool(cfg[key]))
                chk.blockSignals(False)

        if "thresh_method" in cfg and self.combo_thresh.findText(str(cfg["thresh_method"])) >= 0:
            self.combo_thresh.blockSignals(True)
            self.combo_thresh.setCurrentText(str(cfg["thresh_method"]))
            self.combo_thresh.blockSignals(False)

        if isinstance(cfg.get("selected_tissue_channels"), list):
            chosen = [
                int(i)
                for i in cfg["selected_tissue_channels"]
                if 0 <= int(i) < max(1, len(self._tissue_channel_actions) or self.combo_channel.count())
            ]
            if chosen:
                chosen_set = set(chosen)
                for act in self._tissue_channel_actions:
                    act.blockSignals(True)
                    act.setChecked(int(act.data()) in chosen_set)
                    act.blockSignals(False)
                self._selected_tissue_channels = list(chosen)
                self.combo_channel.blockSignals(True)
                self.combo_channel.setCurrentIndex(chosen[0])
                self.combo_channel.blockSignals(False)
                if hasattr(self, "_sync_tissue_channel_button_label"):
                    self._sync_tissue_channel_button_label()

        u_code = str(cfg.get("unit_code") or "")
        u_idx = self.combo_unit.findData(u_code) if u_code else -1
        if u_idx < 0 and cfg.get("unit_text"):
            u_idx = self.combo_unit.findText(str(cfg["unit_text"]))
        if u_idx >= 0:
            self.combo_unit.blockSignals(True)
            self.combo_unit.setCurrentIndex(u_idx)
            self.combo_unit.blockSignals(False)

        if "user_selected_geometry" in cfg:
            self._user_selected_geometry = bool(cfg["user_selected_geometry"])
        if "render_geometry" in cfg and cfg["render_geometry"]:
            if self._user_selected_geometry:
                self.combo_render_geometry.blockSignals(True)
                self.combo_render_geometry.setCurrentText(str(cfg["render_geometry"]))
                self.combo_render_geometry.blockSignals(False)
            else:
                self._auto_select_render_geometry()

        ct_txt = str(cfg.get("canvas_celltype") or "")
        if ct_txt and self.combo_canvas_celltype.findText(ct_txt) >= 0:
            self.combo_canvas_celltype.blockSignals(True)
            self.combo_canvas_celltype.setCurrentText(ct_txt)
            self.combo_canvas_celltype.blockSignals(False)

        if isinstance(cfg.get("rois"), list) and cfg["rois"]:
            loaded_rois = deserialize_roi_specs(cfg["rois"])
            self.rois = loaded_rois
            self._roi_source_mode = str(cfg.get("roi_source_mode") or "explicit")
            if self.ctx is not None:
                self.ctx.density_rois = list(loaded_rois)
            self._update_roi_status_label()
            self.roisChanged.emit(list(loaded_rois))


def serialize_roi_specs(rois: Sequence[ROISpec]) -> List[Dict[str, Any]]:
    """Serialize ``ROISpec`` polygon definitions to JSON-safe dicts."""
    out: List[Dict[str, Any]] = []
    for roi in rois or ():
        out.append(
            {
                "name": str(roi.name),
                "sample": str(roi.sample) if roi.sample is not None else None,
                "inclusion_polygons": [
                    np.asarray(p, dtype=float).tolist()
                    for p in (roi.inclusion_polygons or [])
                    if p is not None and len(p) >= 3
                ],
                "exclusion_polygons": [
                    np.asarray(p, dtype=float).tolist()
                    for p in (roi.exclusion_polygons or [])
                    if p is not None and len(p) >= 3
                ],
                "microns_per_pixel": (
                    float(roi.microns_per_pixel) if roi.microns_per_pixel is not None else None
                ),
                "coordinate_unit": str(getattr(roi, "coordinate_unit", "px") or "px"),
            }
        )
    return out


def deserialize_roi_specs(items: Sequence[Mapping[str, Any]]) -> List[ROISpec]:
    """Reconstruct ``ROISpec`` objects from ``serialize_roi_specs`` output."""
    loaded: List[ROISpec] = []
    for idx, item in enumerate(items or ()):
        if not isinstance(item, Mapping):
            continue
        raw_mpp = item.get("microns_per_pixel")
        mpp = float(raw_mpp) if raw_mpp is not None else None
        loaded.append(
            ROISpec(
                name=str(item.get("name") or f"ROI_{idx + 1}"),
                sample=str(item["sample"]) if item.get("sample") is not None else None,
                inclusion_polygons=[
                    np.asarray(p, dtype=float)
                    for p in (item.get("inclusion_polygons") or [])
                    if p is not None and len(p) >= 3
                ],
                exclusion_polygons=[
                    np.asarray(p, dtype=float)
                    for p in (item.get("exclusion_polygons") or [])
                    if p is not None and len(p) >= 3
                ],
                microns_per_pixel=mpp,
                coordinate_unit=str(item.get("coordinate_unit", "px") or "px"),
            )
        )
    return loaded


__all__ = [
    "AREA_MODE_CHOICES",
    "CALIBRATED_UNIT_CHOICES",
    "UNCALIBRATED_UNIT_CHOICES",
    "DENSITY_UNIT_CHOICES",
    "GEOMETRY_AUTO",
    "GEOMETRY_MASK",
    "GEOMETRY_VORONOI",
    "GEOMETRY_CENTROID",
    "DENSITY_GEOMETRY_CHOICES",
    "RENDER_GEOMETRY_CHOICES",
    "SPATIAL_OVERLAY_LAYER_TYPE",
    "SpatialCanvasContext",
    "make_transparent_scroll_area",
    "configure_dark_comboboxes",
    "compute_dataset_fingerprint",
    "clear_stale_studio_dialog",
    "is_auto_geometry_alias",
    "select_best_available_geometry",
    "normalize_render_geometry",
    "_GeometryComboBox",
    "_LegacyComboShim",
    "resolve_sample_nuclear_mask",
    "resolve_sample_cell_mask",
    "resolve_cell_mask_ids",
    "render_scalar_values_on_mask",
    "render_binary_mask_layer",
    "resolve_spatial_canvas_context",
    "map_values_to_rgba",
    "hex_colors_to_rgba",
    "register_spatial_overlay_layer",
    "clear_canvas_overlays",
    "normalize_sample_key",
    "resolve_scoped_samples",
    "filter_rois_for_samples",
    "resolve_ctx_celltype_colors",
    "build_styled_plot_config",
    "extract_viewer_roi_polygons",
    "extract_viewer_rois_by_sample",
    "density_unit_code_from_label",
    "serialize_roi_specs",
    "deserialize_roi_specs",
    "CellDensityStudioDialog",
    "CellDensityWidget",
]
