"""Multi-sample canvas loading, TMA grid alignment, and phenotype overlay service.

- Streams cohort samples asynchronously onto a spatially tiled canvas
- Syncs phenotype overlays, legend rows, centroids, and tissue boundaries
"""
from __future__ import annotations

import json
import re
import types
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
import tifffile
from napari.qt import thread_worker
from napari.utils.colormaps import Colormap
from qtpy.QtWidgets import QMessageBox

from iris_common.logging import iris_log, log_error, log_warn
from iris_viewer.app.services.annotation_service import AnnotationService
from iris_viewer.app.services.color_service import ColorService
from iris_viewer.app.services.image_service import (
    _show_source_conflict_warning,
    compute_channel_contrast_limits,
)
from iris_viewer.core.layers import (
    bind_napari_layer_property_sync,
    get_layer_base_name,
    get_layer_sample_name,
    get_layer_type,
    layer_prop_differs,
)
from iris_viewer.engine.artifact_qc import (
    CUSTOM_COMPARTMENT_PALETTE,
    RegionClassSpec,
    coerce_region_classes,
    normalize_qc_class_name,
)
from iris_viewer.engine.geometry import ensure_spatial_coordinates
from iris_viewer.engine.pipeline import _has_positive_labels
from iris_viewer.io.data_adapter import _NULL_STRINGS, IrisPhenotypeMapper
from iris_viewer.io.loaders import (
    SampleImageSource,
    is_standardized_image_path,
    load_existing_mask,
    load_multichannel_tiff,
    validate_directory_sample_sources,
)
from iris_viewer.widgets.styles import DEFAULT_CELLTYPE_PALETTE

try:
    from napari.layers import Image, Labels, Points, Shapes
except ImportError:
    Image = Labels = Points = Shapes = ()  # type: ignore

try:
    from napari.utils.colormaps import DirectLabelColormap
except ImportError:
    DirectLabelColormap = None

try:
    from iris_viewer.engine.curation import FINAL_CURATED_MASK_NAME
except ImportError:
    FINAL_CURATED_MASK_NAME = "Final Curated Mask"


def _hex_to_rgba(hex_color: str, alpha: float = 1.0) -> List[float]:
    try:
        rgb = list(mcolors.to_rgb(hex_color))
    except Exception:
        rgb = [1.0, 1.0, 1.0]
    return [float(rgb[0]), float(rgb[1]), float(rgb[2]), float(alpha)]


def _build_annotated_regions_colormap(region_classes: Any = None) -> Any:
    """Build per-class DirectLabelColormap for Annotated Regions Mask layers."""
    specs = coerce_region_classes(region_classes)
    color_dict: Dict[Any, List[float]] = {
        None: [0.0, 0.0, 0.0, 0.0],
        0: [0.0, 0.0, 0.0, 0.0],
    }
    for spec in specs:
        color_dict[int(spec.class_id)] = _hex_to_rgba(spec.color, 1.0)
    if 4 not in color_dict:
        color_dict[4] = _hex_to_rgba("#FF9F0A", 1.0)
    if DirectLabelColormap is not None:
        return DirectLabelColormap(color_dict=color_dict)
    return color_dict


def _build_artifact_exclusion_colormap(region_classes: Any = None) -> Any:
    """Build per-excluded-class DirectLabelColormap for Artifact Exclusion Mask layers."""
    specs = coerce_region_classes(region_classes)
    color_dict: Dict[Any, List[float]] = {
        None: [0.0, 0.0, 0.0, 0.0],
        0: [0.0, 0.0, 0.0, 0.0],
    }
    for spec in specs:
        if spec.is_excluded:
            color_dict[int(spec.class_id)] = _hex_to_rgba(spec.color, 1.0)
    if 4 not in color_dict:
        color_dict[4] = _hex_to_rgba("#FF9F0A", 1.0)
    if DirectLabelColormap is not None:
        return DirectLabelColormap(color_dict=color_dict)
    return color_dict


def _merge_region_classes_into_ctx(
    ctx: Any,
    extra_classes: Any = None,
    annotations: Optional[List[Dict[str, Any]]] = None,
) -> List[RegionClassSpec]:
    """Merge loaded region classes and annotation class names into ctx.state and panel."""
    state = getattr(ctx, "state", None)
    cur_raw = getattr(state, "region_classes", None) if state is not None else None
    base_specs = coerce_region_classes(cur_raw)
    by_name: Dict[str, Dict[str, Any]] = {s.name: s.to_dict() for s in base_specs}

    if extra_classes:
        for spec in coerce_region_classes(extra_classes):
            norm_name = normalize_qc_class_name(spec.name, base_specs)
            if not norm_name or spec.builtin:
                continue
            if norm_name not in by_name:
                used_ids = {int(v["class_id"]) for v in by_name.values()}
                cid = int(spec.class_id)
                if cid < 4 or cid in used_ids:
                    cid = max(used_ids, default=3) + 1
                by_name[norm_name] = RegionClassSpec(
                    class_id=cid,
                    name=norm_name,
                    color=spec.color,
                    is_excluded=bool(spec.is_excluded),
                    builtin=False,
                ).to_dict()

    if annotations:
        current_specs = coerce_region_classes(list(by_name.values()))
        for entry in annotations:
            raw_name = (
                entry.get("qc_class") or entry.get("class_name")
                if isinstance(entry, dict)
                else getattr(entry, "class_name", "")
            )
            norm_name = normalize_qc_class_name(str(raw_name or ""), current_specs)
            if norm_name and norm_name not in by_name:
                used_ids = {int(v["class_id"]) for v in by_name.values()}
                cid = max(used_ids, default=3) + 1
                pal_idx = max(0, cid - 4) % len(CUSTOM_COMPARTMENT_PALETTE)
                by_name[norm_name] = {
                    "class_id": cid,
                    "name": norm_name,
                    "color": CUSTOM_COMPARTMENT_PALETTE[pal_idx],
                    "is_excluded": False,
                    "builtin": False,
                }
                current_specs = coerce_region_classes(list(by_name.values()))

    merged = coerce_region_classes(list(by_name.values()))
    if state is not None and hasattr(state, "region_classes"):
        state.region_classes = [s.to_dict() for s in merged]
    ap = getattr(ctx, "artifact_qc_panel", None)
    if ap is None:
        sp = getattr(ctx, "segmentation_panel", None)
        ap = getattr(sp, "artifact_qc_panel", None) if sp is not None else None
    if ap is not None and hasattr(ap, "set_region_classes") and state is not None:
        ap.set_region_classes(getattr(state, "region_classes", []), emit=False)
    return merged


_SAMPLE_SUFFIX_RE = re.compile(
    r"(?:_image|_mask)?(?:\.ome)?\.tiff?$|_(?:image|mask)$", re.IGNORECASE
)
_TMA_COORD_RE = re.compile(r"(?:^|[_\-\s])(r\d+c\d+)(?:$|[_\-\s])", re.IGNORECASE)


def _clean_sample_identifier(value: Any) -> str:
    """Normalize sample identifiers by stripping image/mask extensions."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    s = str(value).strip()
    if s.lower() in {"", "nan", "none", "<na>"}:
        return ""
    return _SAMPLE_SUFFIX_RE.sub("", s).strip()


def _sample_names_token_match(cand_clean: str, target_clean: str) -> bool:
    """Match cleaned sample names on token or TMA ``rXcY`` boundaries (no r1c1->r1c10)."""
    if not cand_clean or not target_clean:
        return False
    cand_low = cand_clean.lower()
    tgt_low = target_clean.lower()
    if cand_low == tgt_low:
        return True

    tgt_coord = _TMA_COORD_RE.search(tgt_low)
    cand_coord = _TMA_COORD_RE.search(cand_low)
    if tgt_coord is not None:
        if cand_coord is None or cand_coord.group(1) != tgt_coord.group(1):
            return False
        tgt_prefix = tgt_low[: tgt_coord.start(1)].rstrip("_- ")
        cand_prefix = cand_low[: cand_coord.start(1)].rstrip("_- ")
        if tgt_prefix and cand_prefix:
            return cand_prefix == tgt_prefix
        return True
    if cand_coord is not None:
        return False

    return bool(
        re.search(rf"(?:^|[_\-\s]){re.escape(tgt_low)}(?:$|[_\-\s])", cand_low)
        or re.search(rf"(?:^|[_\-\s]){re.escape(cand_low)}(?:$|[_\-\s])", tgt_low)
    )


def _is_single_sample_master_df(df: Optional[pd.DataFrame]) -> bool:
    """Return True only when *df* represents at most one unique sample ID."""
    if df is None or df.empty:
        return False
    if "Image" not in df.columns:
        return True
    non_empty = {
        str(v).strip()
        for v in df["Image"].dropna().tolist()
        if str(v).strip() and str(v).strip().lower() not in {"nan", "none", "<na>"}
    }
    return len(non_empty) <= 1


def get_sample_sub_df(df: pd.DataFrame, sample_name: str) -> pd.DataFrame:
    """Extract rows belonging to *sample_name* using exact, clean, or token matching."""
    if df is None or df.empty:
        return pd.DataFrame()
    res = pd.DataFrame()
    if "Image" not in df.columns:
        res = df.copy()
    else:
        raw_series = df["Image"].where(df["Image"].notna(), "").astype(str).str.strip()
        m = raw_series == str(sample_name).strip()
        if m.any():
            res = df[m].copy()
        else:
            target_clean = _clean_sample_identifier(sample_name)
            col_clean = df["Image"].map(_clean_sample_identifier)
            m2 = (col_clean == target_clean) & (col_clean != "")
            if m2.any():
                res = df[m2].copy()
            else:
                m3 = col_clean.map(
                    lambda x: _sample_names_token_match(x, target_clean)
                )
                if m3.any():
                    res = df[m3].copy()

    if not res.empty:
        try:
            ensure_spatial_coordinates(res)
        except (ValueError, KeyError):
            pass

    return res


class MultiSampleService:
    """Orchestrates multi-sample canvas loading, grid layout, and phenotype overlays.

    - Manages canvas layers, TMA ``_rxcx_`` alignment, and layer property sync
    - Delegates annotation ingestion to ``AnnotationService`` and colors to ``ColorService``
    """

    def __init__(self, ctx: types.SimpleNamespace) -> None:
        self.ctx = ctx
        self._added_master_legends: set = set()
        self._syncing_visibility = False
        self._syncing_colormap   = False
        self._syncing_opacity    = False
        self._syncing_contrast   = False
        self._syncing_contour    = False
        self._syncing_blending   = False
        self._suppress_global_vis_sync: bool = False
        self._annotation_svc = getattr(ctx, "annotation_svc", None) or AnnotationService(ctx)
        self._color_svc = getattr(ctx, "color_svc", None) or ColorService(ctx)
        # Colour maps — shared references with centralized ColorService
        self.CELLTYPE_COLORS: Dict[str, str] = self._color_svc.celltype_colors
        self.DEFAULT_COLORS: Dict[str, str] = self._color_svc.default_colors

    # Colour Resolution & Colormap Helpers

    def get_marker_color(self, marker: str) -> str | Colormap:
        """Resolve hex or named color for a marker, respecting user overrides."""
        return self._color_svc.get_marker_color(marker)

    def _get_layer_colormap(self, color_val: Any, name: str) -> Any:
        """Convert a hex string or Colormap into a valid napari colormap."""
        return self._color_svc.get_layer_colormap(color_val, name)

    # Master Annotation File

    def set_master_file(self, file_path: str) -> None:
        """Load and normalise *file_path* (CSV/XLSX) into ``ctx.state.master_df``."""
        self._annotation_svc.load_annotation_file(file_path)

    def _resolve_celltype_hex(self, type_name: str, fallback_idx: int = 0) -> str:
        """Resolve and persist hex color for a cell phenotype name."""
        ctx = self.ctx
        t_clean = str(type_name).strip()
        t_low = t_clean.lower()
        hex_color = None
        if hasattr(ctx, "state") and hasattr(ctx.state, "celltype_colors"):
            ctc = ctx.state.celltype_colors
            hex_color = ctc.get(t_clean) or ctc.get(t_low)
            if not hex_color:
                for k, v in ctc.items():
                    if v and str(k).strip().lower() == t_low:
                        hex_color = v
                        break
        if not hex_color:
            hex_color = self.CELLTYPE_COLORS.get(t_clean) or self.CELLTYPE_COLORS.get(t_low)
        if not hex_color:
            lw = getattr(ctx, "legend_widget", None)
            if lw is not None:
                for row in getattr(lw, "ref_ct_rows", ()) or ():
                    r_name = str(getattr(row, "name", "") or "").strip()
                    if getattr(row, "hex_color", None) and (
                        r_name == t_clean or r_name.lower() == t_low
                    ):
                        hex_color = row.hex_color
                        break
        if not hex_color:
            hex_color = DEFAULT_CELLTYPE_PALETTE[fallback_idx % len(DEFAULT_CELLTYPE_PALETTE)]

        try:
            hex_color = mcolors.to_hex(hex_color)
        except Exception:
            hex_color = DEFAULT_CELLTYPE_PALETTE[fallback_idx % len(DEFAULT_CELLTYPE_PALETTE)]

        if hasattr(ctx, "state") and hasattr(ctx.state, "celltype_colors"):
            ctx.state.celltype_colors[t_clean] = hex_color
            ctx.state.celltype_colors[t_low] = hex_color
        self.CELLTYPE_COLORS[t_clean] = hex_color
        self.CELLTYPE_COLORS[t_low] = hex_color
        if hasattr(ctx, "color_svc") and ctx.color_svc is not None:
            ctx.color_svc.celltype_colors[t_clean] = hex_color
            ctx.color_svc.celltype_colors[t_low] = hex_color
        return hex_color

    @staticmethod
    def _resolve_effective_phenotype_col(sub_df: pd.DataFrame, preferred_col: str) -> str:
        """Resolve *preferred_col* or fall back to standard phenotype columns present in *sub_df*."""
        pref = str(preferred_col or "").strip()
        if pref and pref in sub_df.columns:
            return pref
        for cand in (
            "cell_type",
            "Verified_CellType",
            "CellType",
            "GROUP",
            "Phenotype",
            "Label",
        ):
            if cand in sub_df.columns:
                return cand
        return pref or "cell_type"

    def _resolve_sample_phenotype_palette(
        self, sub_df: pd.DataFrame, ref_col: str
    ) -> tuple[str, Dict[str, str]]:
        """Resolve ordered valid phenotype colors matching ``IrisPhenotypeMapper``."""
        eff_col = self._resolve_effective_phenotype_col(sub_df, ref_col)
        if sub_df.empty or eff_col not in sub_df.columns:
            return eff_col, {}
        unique_valid_types = sorted(
            s
            for s in (str(ct).strip() for ct in sub_df[eff_col].dropna().unique())
            if s and s.lower() not in _NULL_STRINGS
        )
        type_colors = {
            ct: self._resolve_celltype_hex(ct, fallback_idx=idx)
            for idx, ct in enumerate(unique_valid_types)
        }
        return eff_col, type_colors

    def _prepare_masked_centroids_payload(
        self,
        sub_df: pd.DataFrame,
        ref_col: str,
        type_colors: Dict[str, str],
        *,
        alpha: float = 0.5,
    ) -> tuple[np.ndarray, np.ndarray, List[str]]:
        """Build ``(coords_yx, face_rgba, cell_types)`` for masked-mode ``Centroids``."""
        xs = pd.to_numeric(sub_df["Pos_X"], errors="coerce").to_numpy(dtype=np.float64)
        ys = pd.to_numeric(sub_df["Pos_Y"], errors="coerce").to_numpy(dtype=np.float64)
        valid_xy = np.isfinite(xs) & np.isfinite(ys)
        coords = np.column_stack([ys[valid_xy], xs[valid_xy]])

        eff_col = self._resolve_effective_phenotype_col(sub_df, ref_col)
        if eff_col in sub_df.columns:
            raw_vals = sub_df.loc[valid_xy, eff_col].tolist()
        else:
            raw_vals = [""] * len(coords)

        cell_types_list: List[str] = []
        face_rgba = np.empty((len(coords), 4), dtype=np.float32)
        rgb_cache: Dict[str, tuple[float, float, float]] = {}

        for i, val in enumerate(raw_vals):
            ct = "" if (val is None or pd.isna(val)) else str(val).strip()
            if not ct or ct.lower() in _NULL_STRINGS:
                cell_types_list.append("")
                face_rgba[i] = (0.8, 0.8, 0.8, float(alpha))
                continue
            cell_types_list.append(ct)
            if ct not in rgb_cache:
                hex_c = type_colors.get(ct) or self._resolve_celltype_hex(ct)
                try:
                    r, g, b = mcolors.to_rgb(hex_c)
                except Exception:
                    r, g, b = (0.8, 0.8, 0.8)
                rgb_cache[ct] = (float(r), float(g), float(b))
            r, g, b = rgb_cache[ct]
            face_rgba[i] = (r, g, b, float(alpha))

        return coords, face_rgba, cell_types_list

    def _upsert_masked_centroids_layer(
        self,
        sample_name: str,
        sample_layers: list,
        sub_df: pd.DataFrame,
        ref_col: str,
        type_colors: Dict[str, str],
        scale_val: float,
        *,
        translation: Optional[tuple] = None,
        register_sample_mask: bool = False,
    ) -> Any:
        """Create or update the masked-mode ``Centroids`` Points layer with alpha=0.5 RGBA."""
        if not {"Pos_X", "Pos_Y"}.issubset(sub_df.columns):
            return None
        ctx = self.ctx
        coords, face_rgba, cell_types_list = self._prepare_masked_centroids_payload(
            sub_df, ref_col, type_colors, alpha=0.5
        )
        face_arg: Any = face_rgba if len(coords) > 0 else [0.8, 0.8, 0.8, 0.5]

        existing = next(
            (
                l
                for l in sample_layers
                if get_layer_type(l) == "centroids" or getattr(l, "name", "") == "Centroids"
            ),
            None,
        )
        if existing is not None:
            meta = getattr(existing, "metadata", None)
            if not isinstance(meta, dict):
                meta = {}
                existing.metadata = meta
            meta.update(
                {
                    "sample_name": sample_name,
                    "base_name": "Centroids",
                    "layer_type": "centroids",
                    "cell_phenotypes": cell_types_list,
                    "phenotype_alpha": 0.5,
                }
            )
            try:
                cur_data = getattr(existing, "data", None)
                cur_arr = (
                    np.asarray(cur_data, dtype=float)
                    if cur_data is not None
                    else np.empty((0, 2), dtype=float)
                )
                coords_arr = np.asarray(coords, dtype=float)
                if (
                    cur_data is None
                    or cur_arr.shape != coords_arr.shape
                    or (
                        coords_arr.size > 0
                        and not np.allclose(cur_arr, coords_arr, atol=1e-6)
                    )
                ):
                    existing.data = coords
                if len(coords) > 0 and hasattr(existing, "face_color"):
                    existing.face_color = face_rgba
                if hasattr(existing, "scale"):
                    existing.scale = (scale_val, scale_val)
                target_tr = translation
                if target_tr is None:
                    ref_lyr = next(
                        (
                            lyr
                            for lyr in sample_layers
                            if lyr is not existing
                            and (
                                getattr(lyr, "name", "") == f"Bounds - {sample_name}"
                                or get_layer_type(lyr) == "channel"
                            )
                        ),
                        None,
                    )
                    if ref_lyr is not None and hasattr(ref_lyr, "translate"):
                        target_tr = tuple(getattr(ref_lyr, "translate", (0.0, 0.0)))
                if target_tr is not None and hasattr(existing, "translate"):
                    existing.translate = target_tr
                if hasattr(existing, "opacity"):
                    existing.opacity = 1.0
                if hasattr(existing, "border_color"):
                    existing.border_color = "#1F232B"
                if hasattr(existing, "border_width"):
                    existing.border_width = 0.05
                if hasattr(existing, "border_width_is_relative"):
                    existing.border_width_is_relative = True
            except Exception:
                pass
            return existing

        pts = ctx.viewer.add_points(
            coords,
            name="Centroids",
            size=5,
            face_color=face_arg,
            border_color="#1F232B",
            border_width=0.05,
            border_width_is_relative=True,
            opacity=1.0,
            visible=True,
            scale=(scale_val, scale_val),
            metadata={
                "sample_name": sample_name,
                "base_name": "Centroids",
                "layer_type": "centroids",
                "cell_phenotypes": cell_types_list,
                "phenotype_alpha": 0.5,
            },
        )
        if translation is not None:
            pts.translate = translation
        sample_layers.append(pts)
        self._register_layer(pts, "Centroids")

        lw = getattr(ctx, "legend_widget", None)
        if lw is not None:
            if hasattr(lw, "seg_rows"):
                has_centroid_legend = any(r.name == "Centroids" for r in lw.seg_rows)
            else:
                has_centroid_legend = "Centroids" in self._added_master_legends

            if not has_centroid_legend and hasattr(lw, "add_ref_row"):
                lw.add_ref_row(pts, "Centroids", "#FFFFFF", layer_type="points")
                self._added_master_legends.add("Centroids")
            elif register_sample_mask and hasattr(lw, "register_sample_mask_layer"):
                lw.register_sample_mask_layer(
                    sample_name,
                    pts,
                    "Centroids",
                    "#FFFFFF",
                    layer_type="points",
                )
        return pts

    def _ensure_sample_object_numbers(
        self, sample_name: str, sub_df: pd.DataFrame
    ) -> pd.DataFrame:
        """Ensure valid positive integer ObjectNumber IDs exist and sync back to master_df."""
        out = sub_df.copy()
        if out.empty:
            if "ObjectNumber" not in out.columns:
                out["ObjectNumber"] = pd.Series(dtype=np.int64)
            return out

        needs_sync = False
        if "ObjectNumber" not in out.columns:
            out["ObjectNumber"] = np.arange(1, len(out) + 1, dtype=np.int64)
            needs_sync = True
        else:
            raw_ids = pd.to_numeric(out["ObjectNumber"], errors="coerce")
            invalid = raw_ids.isna() | (raw_ids <= 0)
            if invalid.any():
                if (~invalid).any():
                    max_id = int(raw_ids[~invalid].max())
                    fill_vals = np.arange(
                        max_id + 1, max_id + 1 + int(invalid.sum()), dtype=np.int64
                    )
                    filled = raw_ids.copy()
                    filled.loc[invalid] = fill_vals
                    out["ObjectNumber"] = filled.astype(np.int64)
                else:
                    out["ObjectNumber"] = np.arange(1, len(out) + 1, dtype=np.int64)
                needs_sync = True
            elif not pd.api.types.is_integer_dtype(out["ObjectNumber"]):
                out["ObjectNumber"] = raw_ids.astype(np.int64)

        master_df = getattr(self.ctx.state, "master_df", None)
        if needs_sync and master_df is not None and not master_df.empty:
            if "ObjectNumber" not in master_df.columns:
                master_df["ObjectNumber"] = np.nan
            if out.index.isin(master_df.index).all():
                master_df.loc[out.index, "ObjectNumber"] = out["ObjectNumber"].values
            elif "Image" in master_df.columns:
                m_sub = get_sample_sub_df(master_df, sample_name)
                if len(m_sub) == len(out) and m_sub.index.isin(master_df.index).all():
                    master_df.loc[m_sub.index, "ObjectNumber"] = out["ObjectNumber"].values
            if master_df["ObjectNumber"].notna().all():
                try:
                    master_df["ObjectNumber"] = pd.to_numeric(
                        master_df["ObjectNumber"], errors="raise"
                    ).astype(np.int64)
                except Exception:
                    pass

        return out

    def _render_centroid_phenotypes_for_sample(
        self,
        sample_name: str,
        sample_layers: list,
        sub_df: pd.DataFrame,
        ref_col: str,
        scale_val: float,
        translation: tuple,
    ) -> pd.DataFrame:
        """Create per-phenotype Napari Points layers for a maskless sample."""
        ctx = self.ctx
        work_df = self._ensure_sample_object_numbers(sample_name, sub_df)
        if work_df.empty or ref_col not in work_df.columns:
            work_df["Image"] = sample_name
            return work_df

        x_num = pd.to_numeric(work_df["Pos_X"], errors="coerce")
        y_num = pd.to_numeric(work_df["Pos_Y"], errors="coerce")
        raw_labels = work_df[ref_col]
        label_strs = raw_labels.where(raw_labels.notna(), "").astype(str).str.strip()
        valid_mask = (
            x_num.notna()
            & y_num.notna()
            & np.isfinite(x_num.to_numpy(dtype=np.float64))
            & np.isfinite(y_num.to_numpy(dtype=np.float64))
            & (~label_strs.str.lower().isin(_NULL_STRINGS))
        )

        valid_df = work_df.loc[valid_mask].copy()
        valid_labels = label_strs.loc[valid_mask]
        unique_valid_types = sorted(
            s
            for s in (str(ct).strip() for ct in work_df[ref_col].dropna().unique())
            if s and s.lower() not in _NULL_STRINGS
        )
        type_to_idx = {ct: i for i, ct in enumerate(unique_valid_types)}
        unique_types = sorted(valid_labels.unique())
        pt_size = float(getattr(ctx.state, "centroid_point_size", 6) or 6)

        for idx, type_name in enumerate(unique_types):
            if any(
                get_layer_base_name(l) == type_name and get_layer_type(l) == "phenotype"
                for l in sample_layers
            ):
                continue

            grp = valid_df.loc[valid_labels == type_name]
            coords = np.column_stack(
                [
                    pd.to_numeric(grp["Pos_Y"], errors="coerce").to_numpy(dtype=np.float64),
                    pd.to_numeric(grp["Pos_X"], errors="coerce").to_numpy(dtype=np.float64),
                ]
            )
            obj_ids = [
                int(v)
                for v in pd.to_numeric(grp["ObjectNumber"], errors="coerce")
                .fillna(0)
                .astype(np.int64)
                .tolist()
            ]
            fallback_idx = type_to_idx.get(type_name, idx)
            hex_color = self._resolve_celltype_hex(type_name, fallback_idx=fallback_idx)
            rgb = mcolors.to_rgb(hex_color)
            rgba_single = [float(rgb[0]), float(rgb[1]), float(rgb[2]), 0.5]
            face_rgba: Any = (
                np.tile(np.array(rgba_single, dtype=np.float32), (len(coords), 1))
                if len(coords) > 0
                else rgba_single
            )

            pts = ctx.viewer.add_points(
                coords,
                name=type_name,
                size=pt_size,
                face_color=face_rgba,
                border_width=0.05,
                border_width_is_relative=True,
                border_color="transparent",
                opacity=1.0,
                visible=True,
                scale=(scale_val, scale_val),
                translate=translation,
                metadata={
                    "sample_name": sample_name,
                    "cell_type": type_name,
                    "base_name": type_name,
                    "layer_type": "phenotype",
                    "representation": "centroid",
                    "legend_color": hex_color,
                    "object_ids": obj_ids,
                    "cell_phenotypes": [type_name] * len(coords),
                    "phenotype_alpha": 0.5,
                },
            )
            try:
                pts.current_face_color = rgba_single
            except Exception:
                pass
            try:
                pts.translate = translation
            except Exception:
                pass
            bind_napari_layer_property_sync(
                pts,
                on_style_changed=getattr(ctx, "on_napari_layer_style_changed", None),
            )
            sample_layers.append(pts)
            self._register_layer(pts, type_name)

            lw = getattr(ctx, "legend_widget", None)
            if lw is not None:
                has_pheno_legend = False
                if hasattr(lw, "ref_ct_rows"):
                    has_pheno_legend = any(r.name == type_name for r in lw.ref_ct_rows)
                else:
                    has_pheno_legend = type_name in self._added_master_legends

                if not has_pheno_legend and hasattr(lw, "add_ref_ct_row"):
                    lw.add_ref_ct_row(pts, type_name, hex_color)
                    self._added_master_legends.add(type_name)

        iris_log(
            "IRIS-Viewer",
            "TMA",
            f"Rendered {len(unique_types)} centroid phenotype layer(s) for '{sample_name}'.",
        )
        work_df["Image"] = sample_name
        return work_df

    def _sync_centroid_legend_mode(self) -> None:
        """Toggle Centroid Size spinbox in Legend based on active centroid phenotype layers."""
        ctx = self.ctx
        lw = getattr(ctx, "legend_widget", None)
        if lw is None or not hasattr(lw, "set_centroid_mode_active"):
            return
        has_centroid = any(
            get_layer_type(lyr) == "phenotype"
            and isinstance(getattr(lyr, "metadata", None), dict)
            and lyr.metadata.get("representation") == "centroid"
            for layers in getattr(ctx.state, "sample_layers_map", {}).values()
            for lyr in layers
        )
        if not has_centroid and getattr(ctx, "viewer", None) is not None:
            has_centroid = any(
                get_layer_type(lyr) == "phenotype"
                and isinstance(getattr(lyr, "metadata", None), dict)
                and lyr.metadata.get("representation") == "centroid"
                for lyr in getattr(ctx.viewer, "layers", [])
            )
        lw.set_centroid_mode_active(
            has_centroid,
            getattr(ctx.state, "centroid_point_size", 6),
        )

    def update_phenotypes_on_canvas(self) -> None:
        """Refresh phenotype overlay layers across canvas samples from ``master_df``."""
        ctx = self.ctx
        if ctx.state.master_df is None or ctx.state.master_df.empty:
            return

        cw = getattr(ctx, "control_widget", None)
        ref_col = (
            cw.combo_ref.currentText().strip()
            if cw is not None and hasattr(cw, "combo_ref")
            else ""
        ) or getattr(ctx.state, "selected_phenotype_col", "cell_type") or "cell_type"
        scale_val = self._get_effective_scale()
        removed_pheno_names: set[str] = set()
        removed_any_centroids = False

        for sample_name, sample_layers in list(ctx.state.sample_layers_map.items()):
            mask = ctx.state.masks_map.get(sample_name)
            if mask is None and sample_name == getattr(ctx.state, "current_sample_name", None):
                mask = getattr(ctx.state, "current_mask", None)
            has_mask = _has_positive_labels(mask)

            sub_df = get_sample_sub_df(ctx.state.master_df, sample_name)
            if (
                sub_df.empty
                and len(ctx.state.sample_layers_map) == 1
                and _is_single_sample_master_df(ctx.state.master_df)
            ):
                sub_df = ctx.state.master_df.copy()
                try:
                    ensure_spatial_coordinates(sub_df)
                except (ValueError, KeyError):
                    pass

            if sub_df.empty:
                log_warn(
                    "IRIS-Viewer",
                    "TMA",
                    f"No matching annotation rows for '{sample_name}'.",
                )
                continue

            bbox_lyr = next(
                (l for l in sample_layers if getattr(l, "name", "") == f"Bounds - {sample_name}"),
                None,
            )
            if bbox_lyr is not None:
                translation = tuple(getattr(bbox_lyr, "translate", (0.0, 0.0)))
            else:
                ref_chan = next(
                    (l for l in sample_layers if get_layer_type(l) == "channel"),
                    None,
                ) or (sample_layers[0] if sample_layers else None)
                translation = (
                    tuple(getattr(ref_chan, "translate", (0.0, 0.0)))
                    if ref_chan is not None
                    else (0.0, 0.0)
                )

            if not has_mask:
                if not {"Pos_X", "Pos_Y"}.issubset(sub_df.columns) or ref_col not in sub_df.columns:
                    continue

                layers_to_remove = [
                    l
                    for l in list(sample_layers)
                    if get_layer_type(l) == "phenotype"
                    or get_layer_type(l) == "centroids"
                    or getattr(l, "name", "") == "Centroids"
                ]
                for l in layers_to_remove:
                    l_base = get_layer_base_name(l)
                    l_type = get_layer_type(l)
                    if l_type == "phenotype" and l_base:
                        removed_pheno_names.add(l_base)
                    if l_type == "centroids" or getattr(l, "name", "") == "Centroids":
                        removed_any_centroids = True
                    if l in ctx.viewer.layers:
                        ctx.viewer.layers.remove(l)
                    if l in sample_layers:
                        sample_layers.remove(l)

                resolved_df = self._render_centroid_phenotypes_for_sample(
                    sample_name,
                    sample_layers,
                    sub_df,
                    ref_col,
                    scale_val,
                    translation,
                )
                ctx.state.resolved_dfs[sample_name] = resolved_df
                continue

            # Masked mode: resolve consistent palette, upsert Centroids + binary phenotype overlays
            eff_ref_col, type_colors = self._resolve_sample_phenotype_palette(
                sub_df, ref_col
            )
            self._upsert_masked_centroids_layer(
                sample_name,
                sample_layers,
                sub_df,
                eff_ref_col,
                type_colors,
                scale_val,
                translation=translation,
                register_sample_mask=True,
            )

            # Remove only phenotype layers for this sample; defer shared legend cleanup
            layers_to_remove = [
                l for l in list(sample_layers) if get_layer_type(l) == "phenotype"
            ]
            for l in layers_to_remove:
                l_base = get_layer_base_name(l)
                if l_base:
                    removed_pheno_names.add(l_base)
                if l in ctx.viewer.layers:
                    ctx.viewer.layers.remove(l)
                if l in sample_layers:
                    sample_layers.remove(l)

            # Check and add Cell Phenotypes via IrisPhenotypeMapper
            mapper = IrisPhenotypeMapper(mask, sub_df, target_col=eff_ref_col)
            layer_data_ref = mapper.get_masks_by_type()

            iris_log(
                "IRIS-Viewer",
                "TMA",
                f"Mapped {len(layer_data_ref)} phenotype layer(s) for '{sample_name}'.",
            )

            for idx, type_name in enumerate(sorted(layer_data_ref.keys())):
                # Skip if a layer with this phenotype name already exists in this sample's group
                if any(get_layer_base_name(l) == type_name for l in sample_layers):
                    continue

                mask_bin, _mapper_hex = layer_data_ref[type_name]
                hex_color = type_colors.get(type_name) or self._resolve_celltype_hex(
                    type_name, fallback_idx=idx
                )

                colors = np.array([[0, 0, 0, 0], list(mcolors.to_rgb(hex_color)) + [1]])
                lyr = ctx.viewer.add_image(
                    mask_bin, name=type_name, opacity=0.8, visible=True,
                    blending="translucent", colormap=Colormap(colors),
                    contrast_limits=[0, 1], scale=(scale_val, scale_val),
                    metadata={"sample_name": sample_name, "cell_type": type_name, "layer_type": "phenotype"},
                )
                lyr.translate = translation
                sample_layers.append(lyr)
                self._register_layer(lyr, type_name)

                try:
                    actual_rgba = (
                        lyr.colormap.colors[-1]
                        if hasattr(lyr.colormap, "colors") and lyr.colormap.colors is not None
                        else lyr.colormap.map([1.0])[0]
                    )
                    actual_hex = mcolors.to_hex(actual_rgba)
                except Exception:
                    actual_hex = hex_color

                has_pheno_legend = False
                if hasattr(ctx, "legend_widget") and hasattr(ctx.legend_widget, "ref_ct_rows"):
                    has_pheno_legend = any(r.name == type_name for r in ctx.legend_widget.ref_ct_rows)
                else:
                    has_pheno_legend = type_name in self._added_master_legends

                if not has_pheno_legend:
                    ctx.legend_widget.add_ref_ct_row(lyr, type_name, actual_hex)
                    self._added_master_legends.add(type_name)

            # Update the resolved dataframes cache for analytics/export
            resolved_df = mapper.df.copy() if mapper is not None else sub_df.copy()
            resolved_df["Image"] = sample_name
            ctx.state.resolved_dfs[sample_name] = resolved_df

        # Remove shared legend rows only if no remaining sample still renders that phenotype
        if removed_pheno_names:
            active_phenotypes = {
                get_layer_base_name(l)
                for layers in ctx.state.sample_layers_map.values()
                for l in layers
                if get_layer_type(l) == "phenotype"
            }
            for obs_name in sorted(removed_pheno_names - active_phenotypes):
                if hasattr(ctx, "legend_widget") and hasattr(ctx.legend_widget, "remove_row"):
                    ctx.legend_widget.remove_row(obs_name)
                if hasattr(self, "_added_master_legends"):
                    self._added_master_legends.discard(obs_name)
                if hasattr(ctx, "added_legend_entries"):
                    ctx.added_legend_entries.discard(obs_name)

        if removed_any_centroids:
            still_has_centroids = any(
                get_layer_type(l) == "centroids" or getattr(l, "name", "") == "Centroids"
                for layers in ctx.state.sample_layers_map.values()
                for l in layers
            )
            if not still_has_centroids:
                if hasattr(ctx, "legend_widget") and hasattr(ctx.legend_widget, "remove_row"):
                    ctx.legend_widget.remove_row("Centroids")
                self._added_master_legends.discard("Centroids")

        self._sync_centroid_legend_mode()
        if getattr(ctx.state, "outer_contour_enabled", False) and callable(
            getattr(ctx, "refresh_outer_contours", None)
        ):
            ctx.refresh_outer_contours()

        color_svc = getattr(ctx, "color_svc", None) or self._color_svc
        if color_svc is not None and hasattr(color_svc, "refresh_phenotype_linked_layers"):
            color_svc.refresh_phenotype_linked_layers()

        if hasattr(ctx.state, "sync_master_anndata") and getattr(
            ctx.state, "master_adata", None
        ) is not None:
            try:
                ctx.state.sync_master_anndata()
            except Exception:
                pass

        # Rebuild the unified mapped DataFrame
        all_dfs = [ctx.state.resolved_dfs[sn] for sn in ctx.state.sample_layers_map.keys() if sn in ctx.state.resolved_dfs]
        if all_dfs:
            ctx.state.current_mapped_df = pd.concat(all_dfs, ignore_index=True)

        if getattr(ctx, "expression_widget", None) is not None:
            active_df = (
                ctx.state.master_df
                if (ctx.state.master_df is not None and not ctx.state.master_df.empty)
                else ctx.state.current_mapped_df
            )
            selected_s = (
                list(ctx.state.sample_layers_map.keys())
                or ([ctx.state.current_sample_name] if ctx.state.current_sample_name else [])
            )
            if active_df is not None and not active_df.empty:
                ctx.expression_widget.set_data(
                    df=active_df,
                    markers=ctx.state.markers,
                    celltype_col=ref_col,
                    selected_samples=selected_s,
                )
        if getattr(ctx, "phenotyper_panel", None) is not None:
            active_df = (
                ctx.state.master_df
                if (ctx.state.master_df is not None and not ctx.state.master_df.empty)
                else ctx.state.current_mapped_df
            )
            if active_df is not None and not active_df.empty:
                ctx.phenotyper_panel.set_data(
                    df=active_df,
                    markers=ctx.state.markers,
                )

    # Add Samples to Canvas

    def add_samples_to_canvas(self, sample_names: List[str]) -> None:
        """
        Load image + mask + annotations for each sample in the list and
        add them to the napari canvas.  Runs pixel I/O in a thread worker.
        """
        ctx = self.ctx
        if not sample_names:
            if hasattr(ctx, "comparison_widget"):
                ctx.comparison_widget.set_loading_done()
            return

        transitioning_from_single = (
            ctx.state.raw_image is not None and not ctx.state.multi_sample_images
        )
        if transitioning_from_single:
            pending_names = list(sample_names)
            names_to_check = list(sample_names)
        else:
            # Skip samples that are already loaded on canvas
            pending_names = [sn for sn in sample_names if sn not in ctx.state.sample_layers_map]
            if not pending_names:
                if hasattr(ctx, "comparison_widget"):
                    ctx.comparison_widget.set_loading_done()
                return
            names_to_check = list(ctx.state.sample_layers_map.keys()) + pending_names

        file_map_snap = dict(getattr(ctx.state, "file_map", {}) or {})
        sources_snap = getattr(ctx.state, "sample_sources", None) or {}
        sources_to_check: Dict[str, SampleImageSource] = {}
        for sn in names_to_check:
            if sn in sources_snap:
                sources_to_check[sn] = sources_snap[sn]
            elif sn in file_map_snap and file_map_snap[sn] is not None:
                p = Path(file_map_snap[sn])
                if p.is_file():
                    sources_to_check[sn] = SampleImageSource(
                        sample_name=sn,
                        primary_path=p,
                        output_dir=p.parent,
                        is_standardized=is_standardized_image_path(p),
                    )
        if sources_to_check:
            conflict = validate_directory_sample_sources(sources_to_check)
            if conflict is not None:
                if hasattr(ctx, "comparison_widget"):
                    ctx.comparison_widget.set_loading_done()
                _show_source_conflict_warning(ctx, conflict)
                return

        # Transition cleanly from Single-Sample browse mode into Multi-Sample TMA mode
        if transitioning_from_single:
            ctx.viewer.layers.clear()
            ctx.legend_widget.clear()
            if hasattr(ctx, "added_legend_entries"):
                ctx.added_legend_entries.clear()
            self._added_master_legends.clear()
            ctx.state.sample_layers_map.clear()
            ctx.state.masks_map.clear()
            ctx.state.segmentation_results.clear()
            ctx.state.active_segmentation_method = None
            ctx.state.disagreement_report = None
            ctx.state.disagreement_heatmap = None
            ctx.state.preview_roi_bbox = None
            ctx.state.raw_image = None
            ctx.state.current_mask = None
            ctx.state.cytoplasm_mask = None

        sample_names = pending_names

        scale_val = self._get_effective_scale()

        # Snapshot everything the worker needs to avoid Qt calls in the thread
        master_df_snap = ctx.state.master_df.copy() if ctx.state.master_df is not None else None
        markers_snap   = list(ctx.state.markers)
        ref_col = getattr(ctx.control_widget, "combo_ref", None)
        ref_col_text = ref_col.currentText() if ref_col else "cell_type"
        saved_mask_index_snap = {
            str(k): dict(v)
            for k, v in (getattr(ctx.state, "saved_mask_index", {}) or {}).items()
            if isinstance(v, dict)
        }
        image_dir_snap = getattr(ctx.state, "image_dir", None)
        saved_masks_dir_snap = getattr(ctx.state, "saved_masks_dir", None)
        active_method_snap = getattr(ctx.state, "active_segmentation_method", None)

        @thread_worker
        def _load_all():
            results = []
            for sample_name in sample_names:
                img_path = file_map_snap.get(sample_name)
                if img_path is None:
                    continue

                # Sub-DataFrame
                sub_df = get_sample_sub_df(master_df_snap, sample_name)
                if (
                    sub_df.empty
                    and master_df_snap is not None
                    and len(sample_names) == 1
                    and _is_single_sample_master_df(master_df_snap)
                ):
                    sub_df = master_df_snap.copy()
                    try:
                        ensure_spatial_coordinates(sub_df)
                    except (ValueError, KeyError):
                        pass

                # Image (lazy Dask/Zarr + strided subsample for contrast limits)
                img_data = []
                raw = None
                if img_path.exists():
                    raw, _n_ch = load_multichannel_tiff(img_path)

                    for i, m in enumerate(markers_snap):
                        if i >= raw.shape[0]:
                            break
                        chan = raw[i]
                        step_h = max(1, int(chan.shape[0]) // 500)
                        step_w = max(1, int(chan.shape[1]) // 500)
                        small_chan = chan[::step_h, ::step_w]
                        if hasattr(small_chan, "compute"):
                            small_chan = small_chan.compute()
                        img_data.append((m, chan, compute_channel_contrast_limits(small_chan)))

                # Masks (iris_masks + companion <sample>_mask.tiff + artifact QC masks/annotations)
                (
                    mask_channels,
                    merged_pipelines,
                    excl_mask,
                    cls_map,
                    qc_bundle,
                ) = self._load_sample_pipelines_and_exclusions(
                    sample_name=sample_name,
                    img_path=img_path,
                    image_dir=image_dir_snap,
                    saved_masks_dir=saved_masks_dir_snap,
                    saved_mask_index=saved_mask_index_snap,
                    active_method=active_method_snap,
                )

                results.append(
                    (
                        sample_name,
                        img_data,
                        mask_channels,
                        sub_df,
                        ref_col_text,
                        raw,
                        merged_pipelines,
                        excl_mask,
                        cls_map,
                        qc_bundle,
                    )
                )
            return results

        def _on_loaded(results):
            self._on_samples_loaded(results, sample_names, scale_val)
            if hasattr(ctx, "comparison_widget"):
                ctx.comparison_widget.set_loading_done()

        def _on_error(exc: Exception):
            log_error("IRIS-Viewer", "TMA", f"Failed to load multi-sample canvas: {exc}")
            if hasattr(ctx, "comparison_widget"):
                ctx.comparison_widget.set_loading_done()
            if hasattr(ctx, "control_widget"):
                QMessageBox.critical(
                    ctx.control_widget,
                    "Multi-Sample Load Error",
                    f"Failed to load multi-sample canvas:\n{exc}"
                )

        worker = _load_all()
        worker.returned.connect(_on_loaded)
        if callable(getattr(ctx, "track_worker", None)):
            ctx.track_worker(
                worker,
                on_error=_on_error,
                error_title="Multi-Sample Load Error",
                error_prefix="Failed to load multi-sample canvas",
            )
        else:
            worker.errored.connect(_on_error)
            if hasattr(ctx, "active_workers"):
                ctx.active_workers.append(worker)
        worker.start()

    @staticmethod
    def _select_active_pipeline_name(
        pipelines: Dict[str, Dict[str, Optional[np.ndarray]]],
        active_method: Optional[str],
    ) -> Optional[str]:
        if not pipelines:
            return None
        for cand in (FINAL_CURATED_MASK_NAME, active_method):
            if cand and cand in pipelines:
                return cand
        return next(iter(pipelines))

    def _load_sample_pipelines_and_exclusions(
        self,
        *,
        sample_name: str,
        img_path: Path,
        image_dir: Optional[Path],
        saved_masks_dir: Optional[Path],
        saved_mask_index: Dict[str, Dict[str, Path]],
        active_method: Optional[str],
    ) -> tuple[
        list,
        Dict[str, Dict[str, Optional[np.ndarray]]],
        Optional[np.ndarray],
        Optional[np.ndarray],
        Dict[str, Any],
    ]:
        """Load iris_masks pipelines, companion ``_mask.tiff``, and Artifact QC data for *sample_name*."""
        base_dir = Path(image_dir) if image_dir is not None else img_path.parent
        mask_path = img_path.parent / f"{sample_name}_mask.tiff"
        if not mask_path.exists():
            alt_tif = img_path.parent / f"{sample_name}_mask.tif"
            if alt_tif.exists():
                mask_path = alt_tif
        named_pipelines: Dict[str, Dict[str, Optional[np.ndarray]]] = {}
        store_saved_mask: Optional[Dict[str, Optional[np.ndarray]]] = None
        excl_mask: Optional[np.ndarray] = None
        cls_map: Optional[np.ndarray] = None
        ann_mask: Optional[np.ndarray] = None
        region_anns: List[Dict[str, Any]] = []
        loaded_classes: List[Dict[str, Any]] = []

        try:
            from iris_viewer.io.mask_store import (
                _read_manifest_dict,
                discover_saved_masks_in_directory,
                get_default_mask_root,
                load_annotated_regions_mask_for_sample,
                load_exclusion_mask_for_sample,
                load_region_annotations_for_sample,
                load_saved_pipeline_mask,
                load_saved_sample_masks,
            )

            mask_root = (
                Path(saved_masks_dir)
                if saved_masks_dir is not None
                else get_default_mask_root(base_dir)
            )
            loaded_seg = load_saved_sample_masks(
                base_dir,
                sample_name,
                mask_root=mask_root,
            )
            if not loaded_seg and saved_masks_dir is None and base_dir != img_path.parent:
                loaded_seg = load_saved_sample_masks(
                    img_path.parent,
                    sample_name,
                    mask_root=get_default_mask_root(img_path.parent),
                )

            sample_entries = dict(saved_mask_index.get(sample_name, {}))
            if not sample_entries:
                discovered = discover_saved_masks_in_directory(base_dir, mask_root=mask_root)
                sample_entries = dict(discovered.get(sample_name, {}))
            for p_name, p_path in sample_entries.items():
                if p_name not in loaded_seg and p_path is not None and Path(p_path).is_file():
                    res = load_saved_pipeline_mask(Path(p_path))
                    if res.get("nuclear") is not None or res.get("cytoplasm") is not None:
                        loaded_seg[p_name] = res

            store_saved_mask = loaded_seg.pop("Saved Mask", None)
            for p_name, p_res in loaded_seg.items():
                if p_res.get("nuclear") is not None or p_res.get("cytoplasm") is not None:
                    named_pipelines[p_name] = p_res

            excl_mask, cls_map = load_exclusion_mask_for_sample(
                base_dir, sample_name, mask_root=mask_root
            )
            if (
                excl_mask is None
                and saved_masks_dir is None
                and base_dir != img_path.parent
            ):
                excl_mask, cls_map = load_exclusion_mask_for_sample(
                    img_path.parent,
                    sample_name,
                    mask_root=get_default_mask_root(img_path.parent),
                )

            ann_mask, ann_mask_classes = load_annotated_regions_mask_for_sample(
                base_dir, sample_name, mask_root=mask_root
            )
            if (
                ann_mask is None
                and saved_masks_dir is None
                and base_dir != img_path.parent
            ):
                ann_mask, ann_mask_classes = load_annotated_regions_mask_for_sample(
                    img_path.parent,
                    sample_name,
                    mask_root=get_default_mask_root(img_path.parent),
                )
            if ann_mask_classes:
                loaded_classes.extend(ann_mask_classes)

            region_anns, ann_file_classes = load_region_annotations_for_sample(
                base_dir, sample_name, mask_root=mask_root
            )
            if (
                not region_anns
                and not ann_file_classes
                and saved_masks_dir is None
                and base_dir != img_path.parent
            ):
                region_anns, ann_file_classes = load_region_annotations_for_sample(
                    img_path.parent,
                    sample_name,
                    mask_root=get_default_mask_root(img_path.parent),
                )
            if ann_file_classes:
                loaded_classes.extend(ann_file_classes)

            if not loaded_classes:
                for cand_root in (
                    mask_root,
                    get_default_mask_root(img_path.parent) if saved_masks_dir is None else None,
                ):
                    if cand_root is None:
                        continue
                    man = _read_manifest_dict(Path(cand_root) / str(sample_name) / "manifest.json")
                    man_cls = man.get("region_classes")
                    if isinstance(man_cls, list) and man_cls:
                        loaded_classes.extend(man_cls)
                        break
        except ImportError:
            pass

        companion_entry: Optional[Dict[str, Optional[np.ndarray]]] = None
        if mask_path.exists():
            mask_raw = load_existing_mask(mask_path)
            if mask_raw is None:
                mask_raw = tifffile.imread(str(mask_path)).astype(np.uint32)
            if mask_raw.ndim == 2:
                companion_entry = {"nuclear": mask_raw, "cytoplasm": None}
            else:
                companion_entry = {
                    "nuclear": mask_raw[0],
                    "cytoplasm": mask_raw[1] if mask_raw.shape[0] > 1 else None,
                }
        elif store_saved_mask is not None:
            companion_entry = store_saved_mask
        else:
            for sfx in ("_segmentation_mask.tiff", "_segmentation_mask.tif"):
                seg_mask_path = img_path.with_name(f"{sample_name}{sfx}")
                if seg_mask_path.exists():
                    arr = load_existing_mask(seg_mask_path)
                    if arr is not None:
                        if arr.ndim == 2:
                            companion_entry = {"nuclear": arr, "cytoplasm": None}
                        else:
                            companion_entry = {
                                "nuclear": arr[0],
                                "cytoplasm": arr[1] if arr.shape[0] > 1 else None,
                            }
                    break

        merged_pipelines: Dict[str, Dict[str, Optional[np.ndarray]]] = dict(named_pipelines)
        if companion_entry is not None:
            comp_nuc = companion_entry.get("nuclear")
            comp_cyto = companion_entry.get("cytoplasm")
            if comp_nuc is not None or comp_cyto is not None:
                is_dup = False
                if comp_nuc is not None:
                    for p_entry in merged_pipelines.values():
                        p_nuc = p_entry.get("nuclear")
                        if p_nuc is not None and np.array_equal(p_nuc, comp_nuc):
                            is_dup = True
                            break
                elif comp_cyto is not None:
                    for p_entry in merged_pipelines.values():
                        p_cyto = p_entry.get("cytoplasm")
                        if p_cyto is not None and np.array_equal(p_cyto, comp_cyto):
                            is_dup = True
                            break
                if not is_dup:
                    merged_pipelines["Saved Mask"] = companion_entry

        mask_channels: list = []
        chosen_name = self._select_active_pipeline_name(merged_pipelines, active_method)
        if chosen_name is not None:
            chosen = merged_pipelines[chosen_name]
            nuc_c = chosen.get("nuclear")
            cyto_c = chosen.get("cytoplasm")
            has_nuc = _has_positive_labels(nuc_c)
            has_cyto = _has_positive_labels(cyto_c)
            if has_nuc:
                mask_channels.append(nuc_c)
                if has_cyto:
                    mask_channels.append(cyto_c)
            elif has_cyto:
                mask_channels.append(cyto_c)
            elif nuc_c is not None:
                mask_channels.append(nuc_c)

        qc_bundle: Dict[str, Any] = {
            "annotated_mask": ann_mask,
            "region_annotations": region_anns,
            "region_classes": loaded_classes,
        }
        return mask_channels, merged_pipelines, excl_mask, cls_map, qc_bundle

    def _add_seg_legend_row(
        self,
        ctx: Any,
        sample_name: str,
        layer: Any,
        legend_name: str,
        global_base: str,
        color_hex: str,
    ) -> None:
        lw = getattr(ctx, "legend_widget", None)
        if lw is None:
            return
        add_fn = (
            getattr(lw, "add_segmentation_row", None)
            or getattr(lw, "add_seg_row", None)
            or getattr(lw, "add_ref_row", None)
        )
        if callable(add_fn):
            add_fn(layer, legend_name, color_hex)
        self._added_master_legends.add(global_base)
        if hasattr(ctx, "added_legend_entries") and isinstance(
            ctx.added_legend_entries, set
        ):
            ctx.added_legend_entries.add(global_base)

    def _load_fallback_saved_masks(
        self,
        *,
        sample_name: str,
        img_path: Path,
        image_dir: Optional[Path],
        saved_masks_dir: Optional[Path],
        saved_mask_index: Dict[str, Dict[str, Path]],
        active_method: Optional[str],
    ) -> tuple[list, dict]:
        """Resolve saved pipeline or companion masks when ``<sample>_mask.tiff`` is absent."""
        base_dir = image_dir if image_dir is not None else img_path.parent
        try:
            from iris_viewer.io.mask_store import (
                discover_saved_masks_in_directory,
                get_default_mask_root,
                load_saved_pipeline_mask,
                load_saved_sample_masks,
            )
        except ImportError:
            seg_mask_path = img_path.with_name(f"{sample_name}_segmentation_mask.tiff")
            if seg_mask_path.exists():
                arr = load_existing_mask(seg_mask_path)
                if arr is not None:
                    chans = [arr] if arr.ndim == 2 else [arr[i] for i in range(arr.shape[0])]
                    return chans, {}
            return [], {}

        mask_root = (
            Path(saved_masks_dir)
            if saved_masks_dir is not None
            else get_default_mask_root(base_dir)
        )
        sample_entries = dict(saved_mask_index.get(sample_name, {}))
        if not sample_entries:
            discovered = discover_saved_masks_in_directory(base_dir, mask_root=mask_root)
            sample_entries = dict(discovered.get(sample_name, {}))

        loaded_seg = load_saved_sample_masks(
            base_dir,
            sample_name,
            mask_root=mask_root,
        )
        for p_name, p_path in sample_entries.items():
            if p_name not in loaded_seg and p_path is not None and Path(p_path).is_file():
                res = load_saved_pipeline_mask(Path(p_path))
                if res.get("nuclear") is not None or res.get("cytoplasm") is not None:
                    loaded_seg[p_name] = res

        if not loaded_seg:
            return [], {}

        chosen_name: Optional[str] = None
        for cand in ("Final Curated Mask", active_method):
            if cand and cand in loaded_seg:
                chosen_name = cand
                break
        if chosen_name is None:
            chosen_name = next(iter(loaded_seg))

        chosen = loaded_seg[chosen_name]
        mask_channels: list = []
        nuc_c = chosen.get("nuclear")
        cyto_c = chosen.get("cytoplasm")
        has_nuc = _has_positive_labels(nuc_c)
        has_cyto = _has_positive_labels(cyto_c)
        if has_nuc:
            mask_channels.append(nuc_c)
            if has_cyto:
                mask_channels.append(cyto_c)
        elif has_cyto:
            mask_channels.append(cyto_c)
        elif nuc_c is not None:
            mask_channels.append(nuc_c)

        return mask_channels, loaded_seg

    # On-load: build napari layers

    def _on_samples_loaded(
        self,
        loaded_results: list,
        target_sample_names: List[str],
        scale_val: float,
    ) -> None:
        ctx = self.ctx
        loaded_pipeline_samples: List[str] = []

        for item in loaded_results:
            qc_bundle: Dict[str, Any] = {}
            if len(item) >= 10:
                (
                    sample_name,
                    img_data,
                    mask_channels,
                    sub_df,
                    ref_col_text,
                    raw,
                    saved_seg_dict,
                    excl_mask,
                    cls_map,
                    qc_bundle,
                ) = item[:10]
            elif len(item) >= 9:
                (
                    sample_name,
                    img_data,
                    mask_channels,
                    sub_df,
                    ref_col_text,
                    raw,
                    saved_seg_dict,
                    excl_mask,
                    cls_map,
                ) = item[:9]
            elif len(item) >= 7:
                (
                    sample_name,
                    img_data,
                    mask_channels,
                    sub_df,
                    ref_col_text,
                    raw,
                    saved_seg_dict,
                ) = item[:7]
                excl_mask = None
                cls_map = None
            else:
                sample_name, img_data, mask_channels, sub_df, ref_col_text, raw = item[:6]
                saved_seg_dict = {}
                excl_mask = None
                cls_map = None

            ctx.state.resolved_dfs[sample_name] = sub_df
            ctx.state.multi_sample_images[sample_name] = raw
            if saved_seg_dict:
                ctx.state.batch_results[sample_name] = dict(saved_seg_dict)
                loaded_pipeline_samples.append(sample_name)
            sample_layers = []
            sample_h, sample_w = 2000, 2000

            loaded_qc_classes = qc_bundle.get("region_classes") if isinstance(qc_bundle, dict) else None
            loaded_region_anns = (
                qc_bundle.get("region_annotations") if isinstance(qc_bundle, dict) else None
            )
            loaded_ann_mask = qc_bundle.get("annotated_mask") if isinstance(qc_bundle, dict) else None
            merged_specs = _merge_region_classes_into_ctx(
                ctx, loaded_qc_classes, annotations=loaded_region_anns
            )
            if loaded_region_anns and hasattr(ctx.state, "artifact_annotations"):
                norm_anns: List[Dict[str, Any]] = []
                for entry in loaded_region_anns:
                    if not isinstance(entry, dict):
                        continue
                    raw_cls = str(entry.get("qc_class") or entry.get("class_name") or "")
                    norm_cls = normalize_qc_class_name(raw_cls, merged_specs)
                    poly = entry.get("polygon_yx")
                    if not norm_cls or poly is None:
                        continue
                    norm_anns.append(
                        {
                            "sample_name": str(entry.get("sample_name") or sample_name),
                            "qc_class": norm_cls,
                            "class_name": norm_cls,
                            "polygon_yx": np.asarray(poly, dtype=np.float64),
                        }
                    )
                if norm_anns:
                    ctx.state.artifact_annotations[sample_name] = norm_anns

            # Image channels
            for m, chan_data, clims in img_data:
                sample_h, sample_w = chan_data.shape
                cname = self.get_marker_color(m)
                cmap = self._get_layer_colormap(cname, m)
                is_vis = m.upper() in ("DAPI", "HOECHST", "CK", "PANCK", "ASMA", "SMA", "CD45")
                layer = ctx.viewer.add_image(
                    chan_data, name=m, colormap=cmap, blending="additive",
                    visible=is_vis, contrast_limits=clims, scale=(scale_val, scale_val),
                    metadata={"sample_name": sample_name, "marker": m, "layer_type": "channel"},
                )
                sample_layers.append(layer)
                self._register_layer(layer, m)
                has_chan_legend = False
                if hasattr(ctx, "legend_widget") and hasattr(ctx.legend_widget, "channel_rows"):
                    has_chan_legend = any(r.name == m for r in ctx.legend_widget.channel_rows)
                else:
                    has_chan_legend = m in self._added_master_legends

                if not has_chan_legend:
                    try:
                        if isinstance(cname, str) and (cname.startswith("#") or mcolors.is_color_like(cname)):
                            init_color = mcolors.to_hex(cname)
                        else:
                            mapped = layer.colormap.map([1.0])[0]
                            init_color = mcolors.to_hex(mapped) if not isinstance(mapped, str) or not mapped.startswith("#") else mapped
                    except Exception:
                        init_color = "#FFFFFF"
                    ctx.legend_widget.add_grouped_channel_row(layer, m, init_color, "Channels")
                    self._added_master_legends.add(m)

            # Segmentation masks
            active_mask_list: list = []
            if saved_seg_dict:
                active_pipeline = self._select_active_pipeline_name(
                    saved_seg_dict, getattr(ctx.state, "active_segmentation_method", None)
                )
                assert active_pipeline is not None
                active_entry = saved_seg_dict[active_pipeline]
                raw_nuc = active_entry.get("nuclear")
                raw_cyto = active_entry.get("cytoplasm")
                has_nuc = _has_positive_labels(raw_nuc)
                has_cyto = _has_positive_labels(raw_cyto)
                active_nuc = raw_nuc if has_nuc else (raw_cyto if has_cyto else raw_nuc)
                active_cyto = raw_cyto if has_nuc else None
                if active_nuc is not None:
                    sample_h, sample_w = active_nuc.shape[-2:]
                    ctx.state.masks_map[sample_name] = active_nuc
                    active_mask_list.append(active_nuc)
                    if active_cyto is not None:
                        active_mask_list.append(active_cyto)
                    if ctx.state.current_mask is None:
                        ctx.state.cytoplasm_mask = (
                            active_cyto if active_cyto is not None else active_nuc
                        )
                    ctx.state.current_mask = active_nuc

                is_legacy_saved_only = (
                    list(saved_seg_dict.keys()) == ["Saved Mask"]
                    and saved_seg_dict["Saved Mask"].get("cytoplasm") is None
                )
                if is_legacy_saved_only:
                    nuc_arr = saved_seg_dict["Saved Mask"].get("nuclear")
                    if nuc_arr is not None:
                        seg_lyr = ctx.viewer.add_labels(
                            nuc_arr,
                            name=f"Nuclear Segmentation - {sample_name}",
                            opacity=0.8,
                            visible=True,
                            scale=(scale_val, scale_val),
                            metadata={
                                "sample_name": sample_name,
                                "segmentation_name": "Nuclear Segmentation",
                                "base_name": "Nuclear Segmentation",
                                "layer_type": "segmentation",
                                "pipeline_name": "Saved Mask",
                            },
                        )
                        try:
                            seg_lyr.contour = 0
                        except Exception:
                            pass
                        sample_layers.append(seg_lyr)
                        self._register_layer(seg_lyr, "Nuclear Segmentation")
                        seg_lyr.opacity = 0.8
                        ctx.state.persistent_settings.setdefault("Nuclear Segmentation", {})[
                            "opacity"
                        ] = 0.8
                        self._add_seg_legend_row(
                            ctx,
                            sample_name,
                            seg_lyr,
                            seg_lyr.name,
                            "Nuclear Segmentation",
                            "#888888",
                        )
                else:
                    for p_name, entry in saved_seg_dict.items():
                        is_active = p_name == active_pipeline
                        nuc_arr = entry.get("nuclear")
                        cyto_arr = entry.get("cytoplasm")
                        if nuc_arr is not None:
                            nuc_base = f"{p_name} Nuclear Mask"
                            nuc_lyr = ctx.viewer.add_labels(
                                nuc_arr,
                                name=f"{nuc_base} - {sample_name}",
                                opacity=0.8,
                                visible=is_active,
                                scale=(scale_val, scale_val),
                                metadata={
                                    "sample_name": sample_name,
                                    "base_name": nuc_base,
                                    "layer_type": "segmentation",
                                    "pipeline_name": p_name,
                                },
                            )
                            try:
                                nuc_lyr.contour = 0
                            except Exception:
                                pass
                            sample_layers.append(nuc_lyr)
                            self._register_layer(nuc_lyr, nuc_base)
                            nuc_lyr.opacity = 0.8
                            nuc_lyr.visible = is_active
                            ctx.state.persistent_settings.setdefault(nuc_base, {})[
                                "opacity"
                            ] = 0.8
                            self._add_seg_legend_row(
                                ctx,
                                sample_name,
                                nuc_lyr,
                                nuc_lyr.name,
                                nuc_base,
                                "#888888",
                            )
                        if cyto_arr is not None:
                            cyto_base = f"{p_name} Cyto Mask"
                            cyto_lyr = ctx.viewer.add_labels(
                                cyto_arr,
                                name=f"{cyto_base} - {sample_name}",
                                opacity=0.5,
                                visible=is_active,
                                scale=(scale_val, scale_val),
                                metadata={
                                    "sample_name": sample_name,
                                    "base_name": cyto_base,
                                    "layer_type": "segmentation",
                                    "pipeline_name": p_name,
                                },
                            )
                            try:
                                cyto_lyr.contour = 0
                            except Exception:
                                pass
                            sample_layers.append(cyto_lyr)
                            self._register_layer(cyto_lyr, cyto_base)
                            cyto_lyr.opacity = 0.5
                            cyto_lyr.visible = is_active
                            ctx.state.persistent_settings.setdefault(cyto_base, {})[
                                "opacity"
                            ] = 0.5
                            self._add_seg_legend_row(
                                ctx,
                                sample_name,
                                cyto_lyr,
                                cyto_lyr.name,
                                cyto_base,
                                "#888888",
                            )
            elif mask_channels:
                active_mask_list = list(mask_channels)
                sample_h, sample_w = mask_channels[0].shape
                ctx.state.masks_map[sample_name] = mask_channels[0]
                for i, m_chan in enumerate(mask_channels):
                    if i == 0:
                        lname = "Nuclear Segmentation"
                        seg_opacity = 0.8
                    elif i == 1:
                        lname = "Cytoplasm Segmentation"
                        seg_opacity = 0.5
                    else:
                        lname = f"Segmentation Ch{i}"
                        seg_opacity = 0.5
                    seg_lyr = ctx.viewer.add_labels(
                        m_chan,
                        name=lname,
                        opacity=seg_opacity,
                        visible=(i == 0),
                        scale=(scale_val, scale_val),
                        metadata={
                            "sample_name": sample_name,
                            "segmentation_name": lname,
                            "base_name": lname,
                            "layer_type": "segmentation",
                        },
                    )
                    try:
                        seg_lyr.contour = 0
                    except Exception:
                        pass
                    sample_layers.append(seg_lyr)
                    self._register_layer(seg_lyr, lname)
                    seg_lyr.opacity = seg_opacity
                    ctx.state.persistent_settings.setdefault(lname, {})["opacity"] = seg_opacity
                    has_seg_legend = False
                    if hasattr(ctx, "legend_widget") and hasattr(ctx.legend_widget, "seg_rows"):
                        has_seg_legend = any(r.name == lname for r in ctx.legend_widget.seg_rows)
                    else:
                        has_seg_legend = lname in self._added_master_legends

                    if not has_seg_legend:
                        ctx.legend_widget.add_ref_row(seg_lyr, lname, "#888888")
                        self._added_master_legends.add(lname)
                    elif hasattr(ctx.legend_widget, "register_sample_mask_layer"):
                        ctx.legend_widget.register_sample_mask_layer(
                            sample_name,
                            seg_lyr,
                            lname,
                            "#888888",
                            layer_type="labels",
                        )

                if ctx.state.current_mask is None:
                    ctx.state.cytoplasm_mask = (
                        mask_channels[1] if len(mask_channels) > 1 else mask_channels[0]
                    )
                ctx.state.current_mask = mask_channels[0]

            # Annotated Regions Mask layer (starts hidden so green Valid Tissue does not tint raw markers)
            if loaded_ann_mask is not None and np.any(np.asarray(loaded_ann_mask) > 0):
                ann_disp = np.asarray(loaded_ann_mask, dtype=np.uint8)
                if hasattr(ctx.state, "annotated_region_masks"):
                    ctx.state.annotated_region_masks[sample_name] = ann_disp
                ann_cmap = _build_annotated_regions_colormap(
                    getattr(ctx.state, "region_classes", None)
                )
                ann_kwargs: Dict[str, Any] = {
                    "name": f"Annotated Regions Mask - {sample_name}",
                    "opacity": 0.45,
                    "visible": False,
                    "scale": (scale_val, scale_val),
                    "metadata": {
                        "sample_name": sample_name,
                        "base_name": "Annotated Regions Mask",
                        "layer_type": "annotated_regions",
                        "selection_scope": "global",
                    },
                }
                if DirectLabelColormap is not None:
                    ann_kwargs["colormap"] = ann_cmap
                else:
                    ann_kwargs["color"] = ann_cmap
                ann_lyr = ctx.viewer.add_labels(ann_disp, **ann_kwargs)
                try:
                    ann_lyr.contour = 0
                except Exception:
                    pass
                sample_layers.append(ann_lyr)
                ctx.state.persistent_settings.setdefault("Annotated Regions Mask", {})[
                    "opacity"
                ] = 0.45
                self._register_layer(ann_lyr, "Annotated Regions Mask")
                ann_lyr.opacity = 0.45
                ann_lyr.visible = False
                self._add_seg_legend_row(
                    ctx,
                    sample_name,
                    ann_lyr,
                    ann_lyr.name,
                    "Annotated Regions Mask",
                    "#888888",
                )

            # Artifact exclusion mask layer (per-excluded-class Red/Amber colormap)
            if excl_mask is not None:
                if cls_map is not None:
                    disp = np.asarray(cls_map, dtype=np.uint8).copy()
                    excl_b = np.asarray(excl_mask) > 0
                    disp = np.where((disp == 0) & excl_b, np.uint8(2), disp)
                else:
                    disp = np.where(
                        np.asarray(excl_mask) > 0, np.uint8(2), np.uint8(0)
                    ).astype(np.uint8)
                if np.any(disp > 0):
                    if hasattr(ctx.state, "exclusion_masks"):
                        ctx.state.exclusion_masks[sample_name] = excl_mask
                    if cls_map is not None and hasattr(ctx.state, "artifact_class_maps"):
                        ctx.state.artifact_class_maps[sample_name] = cls_map
                    excl_cmap = _build_artifact_exclusion_colormap(
                        getattr(ctx.state, "region_classes", None)
                    )
                    excl_kwargs: Dict[str, Any] = {
                        "name": f"Artifact Exclusion Mask - {sample_name}",
                        "opacity": 0.45,
                        "visible": True,
                        "scale": (scale_val, scale_val),
                        "metadata": {
                            "sample_name": sample_name,
                            "base_name": "Artifact Exclusion Mask",
                            "layer_type": "artifact_exclusion",
                            "selection_scope": "global",
                        },
                    }
                    if DirectLabelColormap is not None:
                        excl_kwargs["colormap"] = excl_cmap
                    else:
                        excl_kwargs["color"] = excl_cmap
                    excl_lyr = ctx.viewer.add_labels(disp, **excl_kwargs)
                    try:
                        excl_lyr.contour = 0
                    except Exception:
                        pass
                    sample_layers.append(excl_lyr)
                    ctx.state.persistent_settings.setdefault("Artifact Exclusion Mask", {})[
                        "opacity"
                    ] = 0.45
                    self._register_layer(excl_lyr, "Artifact Exclusion Mask")
                    excl_lyr.opacity = 0.45
                    excl_lyr.visible = True
                    self._add_seg_legend_row(
                        ctx,
                        sample_name,
                        excl_lyr,
                        excl_lyr.name,
                        "Artifact Exclusion Mask",
                        "#888888",
                    )

            has_positive_mask = bool(
                active_mask_list and _has_positive_labels(active_mask_list[0])
            )

            # Cell type overlays & masked-mode Centroids
            eff_ref_col = (
                (ref_col_text or "").strip()
                or getattr(ctx.state, "selected_phenotype_col", "cell_type")
                or "cell_type"
            )
            eff_ref_col, type_colors = self._resolve_sample_phenotype_palette(
                sub_df, eff_ref_col
            )
            if (
                has_positive_mask
                and not sub_df.empty
                and {"Pos_X", "Pos_Y"}.issubset(sub_df.columns)
            ):
                self._upsert_masked_centroids_layer(
                    sample_name,
                    sample_layers,
                    sub_df,
                    eff_ref_col,
                    type_colors,
                    scale_val,
                    translation=None,
                    register_sample_mask=True,
                )

            if not sub_df.empty and has_positive_mask:
                mapper = IrisPhenotypeMapper(
                    active_mask_list[0], sub_df, target_col=eff_ref_col
                )
                layer_data_ref = mapper.get_masks_by_type()

                for idx, type_name in enumerate(sorted(layer_data_ref.keys())):
                    mask_bin, _mapper_hex = layer_data_ref[type_name]
                    hex_color = type_colors.get(type_name) or self._resolve_celltype_hex(
                        type_name, fallback_idx=idx
                    )
                    colors = np.array(
                        [[0, 0, 0, 0], list(mcolors.to_rgb(hex_color)) + [1]]
                    )
                    lyr = ctx.viewer.add_image(
                        mask_bin, name=type_name, opacity=0.8, visible=True,
                        blending="translucent", colormap=Colormap(colors),
                        contrast_limits=[0, 1], scale=(scale_val, scale_val),
                        metadata={"sample_name": sample_name, "cell_type": type_name, "layer_type": "phenotype"},
                    )
                    sample_layers.append(lyr)
                    self._register_layer(lyr, type_name)
                    try:
                        actual_rgba = (
                            lyr.colormap.colors[-1]
                            if hasattr(lyr.colormap, "colors") and lyr.colormap.colors is not None
                            else lyr.colormap.map([1.0])[0]
                        )
                        actual_hex = mcolors.to_hex(actual_rgba)
                    except Exception:
                        actual_hex = hex_color
                    has_pheno_legend = False
                    if hasattr(ctx, "legend_widget") and hasattr(ctx.legend_widget, "ref_ct_rows"):
                        has_pheno_legend = any(r.name == type_name for r in ctx.legend_widget.ref_ct_rows)
                    else:
                        has_pheno_legend = type_name in self._added_master_legends

                    if not has_pheno_legend:
                        ctx.legend_widget.add_ref_ct_row(lyr, type_name, actual_hex)
                        self._added_master_legends.add(type_name)
            elif (
                not has_positive_mask
                and not sub_df.empty
                and {"Pos_X", "Pos_Y"}.issubset(sub_df.columns)
                and eff_ref_col in sub_df.columns
            ):
                resolved_df = self._render_centroid_phenotypes_for_sample(
                    sample_name,
                    sample_layers,
                    sub_df,
                    eff_ref_col,
                    scale_val,
                    (0.0, 0.0),
                )
                ctx.state.resolved_dfs[sample_name] = resolved_df

            # Bounding box
            pad = 40
            if not has_positive_mask and img_data:
                min_y, min_x, max_y, max_x = 0, 0, sample_h, sample_w
            elif not sub_df.empty and {"Pos_X", "Pos_Y"}.issubset(sub_df.columns):
                min_y = sub_df["Pos_Y"].min() - pad
                max_y = sub_df["Pos_Y"].max() + pad
                min_x = sub_df["Pos_X"].min() - pad
                max_x = sub_df["Pos_X"].max() + pad
            elif active_mask_list:
                ys, xs = np.nonzero(active_mask_list[0])
                if len(ys):
                    min_y, max_y = ys.min() - pad, ys.max() + pad
                    min_x, max_x = xs.min() - pad, xs.max() + pad
                else:
                    min_y, min_x, max_y, max_x = 0, 0, sample_h, sample_w
            else:
                min_y, min_x, max_y, max_x = 0, 0, sample_h, sample_w

            min_y = max(0, min_y)
            min_x = max(0, min_x)

            bbox_verts = np.array([
                [min_y, min_x], [min_y, max_x],
                [max_y, max_x], [max_y, min_x],
            ])
            bbox_name = f"Bounds - {sample_name}"
            bbox_lyr = ctx.viewer.add_shapes(
                [bbox_verts], shape_type="polygon",
                edge_width=5, edge_color="yellow", face_color="transparent",
                name=bbox_name,
                features={"name": [sample_name]},
                text={"string": "{name}", "color": "white",
                      "size": 12, "anchor": "upper_left"},
                scale=(scale_val, scale_val),
                metadata={
                    "sample_name": sample_name,
                    "layer_type": "bounds",
                    "base_name": "Sample Bounds",
                },
            )
            ctx.legend_widget.add_ref_row(
                bbox_lyr, bbox_name, "yellow", layer_type="shapes"
            )
            self._register_layer(bbox_lyr, "Sample Bounds")
            sample_layers.append(bbox_lyr)
            ctx.state.sample_layers_map[sample_name] = sample_layers

            # Bind bbox translate → sync all sibling layers
            @bbox_lyr.events.translate.connect
            def _on_translate(event, bl=bbox_lyr, sl=sample_layers):
                t = tuple(bl.translate)
                for lyr in sl:
                    if lyr in ctx.viewer.layers and lyr is not bl:
                        lyr.translate = t

            # Auto-load saved boundary
            boundary_path = ctx.state.file_map.get(sample_name)
            if not boundary_path and ctx.state.image_dir:
                boundary_path = Path(ctx.state.image_dir) / f"{sample_name}_image.tiff"
            if boundary_path:
                self._try_load_saved_boundary(
                    sample_name, boundary_path, active_mask_list, scale_val, sample_layers
                )

        if getattr(ctx.state, "channel_groups", None) and hasattr(
            ctx.legend_widget, "set_channel_groups"
        ):
            ctx.legend_widget.set_channel_groups(ctx.state.channel_groups, emit=False)

        # Refresh region & exclusion colormaps across all samples using final merged region_classes
        final_region_classes = getattr(ctx.state, "region_classes", None)
        final_ann_cmap = _build_annotated_regions_colormap(final_region_classes)
        final_excl_cmap = _build_artifact_exclusion_colormap(final_region_classes)
        for lyr in getattr(ctx.viewer, "layers", []):
            ltype = get_layer_type(lyr)
            lbase = get_layer_base_name(lyr)
            if ltype == "annotated_regions" or lbase == "Annotated Regions Mask":
                try:
                    lyr.colormap = final_ann_cmap
                except Exception:
                    pass
                try:
                    lyr.visible = False
                except Exception:
                    pass
            elif ltype == "artifact_exclusion" or lbase == "Artifact Exclusion Mask":
                try:
                    lyr.colormap = final_excl_cmap
                except Exception:
                    pass

        # Align and finalise
        self._finalize_canvas(target_sample_names)
        self._sync_centroid_legend_mode()
        if getattr(ctx.state, "outer_contour_enabled", False) and callable(
            getattr(ctx, "refresh_outer_contours", None)
        ):
            ctx.refresh_outer_contours()

        # Sync active sample segmentation pipelines into Disagreement & Feature panels
        if loaded_pipeline_samples:
            active_sample = getattr(ctx.state, "current_sample_name", None)
            if (
                not active_sample
                or not isinstance(ctx.state.batch_results.get(active_sample), dict)
                or not ctx.state.batch_results.get(active_sample)
            ):
                active_sample = loaded_pipeline_samples[0]
                ctx.state.current_sample_name = active_sample

            active_pipelines = ctx.state.batch_results.get(active_sample, {})
            if isinstance(active_pipelines, dict) and active_pipelines:
                ctx.state.segmentation_results.clear()
                ctx.state.segmentation_results.update(active_pipelines)
                chosen_method = self._select_active_pipeline_name(
                    ctx.state.segmentation_results,
                    getattr(ctx.state, "active_segmentation_method", None),
                )
                ctx.state.set_active_segmentation_method(chosen_method)

            qc_samples: List[str] = [
                sn
                for sn in ctx.state.sample_layers_map.keys()
                if isinstance(ctx.state.batch_results.get(sn), dict)
                and ctx.state.batch_results.get(sn)
            ]
            for sn in loaded_pipeline_samples:
                if sn not in qc_samples:
                    qc_samples.append(sn)
            for sn in sorted(getattr(ctx.state, "saved_mask_index", {}).keys()):
                if sn not in qc_samples:
                    qc_samples.append(sn)

            methods = [
                m
                for m, r in ctx.state.segmentation_results.items()
                if isinstance(r, dict)
                and (r.get("nuclear") is not None or r.get("cytoplasm") is not None)
            ]
            dp = getattr(ctx, "disagreement_panel", None)
            if dp is not None:
                if hasattr(dp, "update_available_samples") and qc_samples:
                    dp.update_available_samples(qc_samples, active_sample=active_sample)
                if hasattr(dp, "update_available_methods") and methods:
                    dp.update_available_methods(
                        methods, active_method=ctx.state.active_segmentation_method
                    )
            sync_seg_fn = getattr(ctx, "sync_segmentation_sources", None)
            if callable(sync_seg_fn):
                sync_seg_fn()

        if hasattr(ctx, "segmentation_panel") and hasattr(ctx.segmentation_panel, "sync_sample_scope"):
            all_s = sorted(
                set(ctx.state.file_map.keys()) | set(ctx.state.sample_layers_map.keys())
            )
            active_s = list(ctx.state.sample_layers_map.keys())
            ctx.segmentation_panel.sync_sample_scope(all_s, active_samples=active_s)
        refresh_oc = getattr(ctx, "refresh_outer_contours", None)
        if callable(refresh_oc):
            refresh_oc()
        iris_log(
            "IRIS-Viewer",
            "TMA",
            f"Loaded {len(loaded_results)} sample(s) onto canvas.",
        )

    # Canvas Alignment

    def align_samples_on_canvas(
        self, sample_names: List[str], gap: Optional[int] = None
    ) -> None:
        """Translate samples onto a proportionally spaced TMA ``_rxcx_`` grid."""
        ctx = self.ctx
        if gap is None:
            gap = (
                ctx.comparison_widget.get_gap()
                if hasattr(ctx, "comparison_widget")
                else 50
            )

        parsed = []
        unmatched = 0
        for s_name in sample_names:
            layers = ctx.state.sample_layers_map.get(s_name, [])
            bbox_lyr = next(
                (l for l in layers if l.name == f"Bounds - {s_name}"), None
            )
            if bbox_lyr is None or len(bbox_lyr.data) == 0:
                continue

            bbox = bbox_lyr.data[0]
            min_y, min_x = np.min(bbox, axis=0)
            max_y, max_x = np.max(bbox, axis=0)
            sy, sx = bbox_lyr.scale
            h = (max_y - min_y) * sy
            w = (max_x - min_x) * sx
            native_cy = (min_y + max_y) / 2.0
            native_cx = (min_x + max_x) / 2.0

            match = re.search(r"_r(\d+)c(\d+)", s_name, re.IGNORECASE)
            if match:
                r, c = int(match.group(1)), int(match.group(2))
            else:
                r = 999 + unmatched
                c = 0
                unmatched += 1

            parsed.append(dict(
                name=s_name, r=r, c=c, h=h, w=w,
                native_cy=native_cy, native_cx=native_cx,
                scale_y=sy, scale_x=sx, bbox_lyr=bbox_lyr,
            ))

        if not parsed:
            return

        unique_rows = sorted({s["r"] for s in parsed})
        unique_cols = sorted({s["c"] for s in parsed})

        row_heights = {r: max((s["h"] for s in parsed if s["r"] == r), default=0)
                       for r in unique_rows}
        col_widths  = {c: max((s["w"] for s in parsed if s["c"] == c), default=0)
                       for c in unique_cols}

        ref_scale_y = next(
            (float(s["scale_y"]) for s in parsed if float(s["scale_y"]) > 0.0),
            1.0,
        )
        ref_scale_x = next(
            (float(s["scale_x"]) for s in parsed if float(s["scale_x"]) > 0.0),
            1.0,
        )
        gap_y = float(gap) * ref_scale_y
        gap_x = float(gap) * ref_scale_x

        target_y: Dict[int, float] = {}
        cy = 0.0
        for r in unique_rows:
            target_y[r] = cy + row_heights[r] / 2.0
            cy += row_heights[r] + gap_y

        target_x: Dict[int, float] = {}
        cx = 0.0
        for c in unique_cols:
            target_x[c] = cx + col_widths[c] / 2.0
            cx += col_widths[c] + gap_x

        for s in parsed:
            ty = target_y[s["r"]] - s["native_cy"] * s["scale_y"]
            tx = target_x[s["c"]] - s["native_cx"] * s["scale_x"]
            s["bbox_lyr"].translate = (ty, tx)

            # Explicitly sync all sibling layers for this sample to guarantee exact alignment
            layers = ctx.state.sample_layers_map.get(s["name"], [])
            for lyr in layers:
                if lyr in ctx.viewer.layers and lyr is not s["bbox_lyr"]:
                    lyr.translate = (ty, tx)

    # Clear Canvas

    def clear_canvas(self) -> None:
        """Remove all layers and legend entries, then reset per-sample state."""
        ctx = self.ctx
        ctx.viewer.layers.clear()
        ctx.legend_widget.clear()
        self._added_master_legends.clear()
        if hasattr(ctx, "added_legend_entries"):
            ctx.added_legend_entries.clear()
        ctx.state.sample_layers_map.clear()
        if hasattr(ctx.state, "multi_sample_images"):
            ctx.state.multi_sample_images.clear()
        ctx.state.reset_sample_state()
        ctx.state.areas_map.clear()
        ctx.state.current_mapped_df = None
        if hasattr(ctx, "segmentation_panel") and hasattr(ctx.segmentation_panel, "sync_sample_scope"):
            all_s = sorted(ctx.state.file_map.keys()) if ctx.state.file_map else []
            ctx.segmentation_panel.sync_sample_scope(all_s, active_samples=[])
        sync_fn = getattr(ctx, "sync_welcome_overlay", None)
        if callable(sync_fn):
            sync_fn()

    # Finalise canvas

    def _finalize_canvas(self, sample_names: List[str]) -> None:
        ctx = self.ctx
        all_loaded = list(ctx.state.sample_layers_map.keys())
        self.align_samples_on_canvas(all_loaded)

        all_dfs = []
        for sn in all_loaded:
            if hasattr(ctx.state, "resolved_dfs") and sn in ctx.state.resolved_dfs:
                df = ctx.state.resolved_dfs[sn]
            elif ctx.state.master_df is not None:
                df = get_sample_sub_df(ctx.state.master_df, sn)
            else:
                df = pd.DataFrame()
            if not df.empty:
                df = df.copy()
                df["Image"] = sn
                all_dfs.append(df)

        if all_dfs:
            ctx.state.current_mapped_df = pd.concat(all_dfs, ignore_index=True)

        if hasattr(ctx, "expression_widget"):
            ref_col = ctx.control_widget.combo_ref.currentText() if hasattr(ctx, "control_widget") and hasattr(ctx.control_widget, "combo_ref") else "cell_type"
            active_df = (
                ctx.state.master_df
                if (ctx.state.master_df is not None and not ctx.state.master_df.empty)
                else ctx.state.current_mapped_df
            )
            selected_s = (
                list(ctx.state.sample_layers_map.keys())
                or ([ctx.state.current_sample_name] if ctx.state.current_sample_name else [])
            )
            if active_df is not None and not active_df.empty:
                ctx.expression_widget.set_data(
                    df=active_df,
                    markers=ctx.state.markers,
                    celltype_col=ref_col,
                    selected_samples=selected_s,
                )
            if hasattr(ctx, "phenotyper_panel") and active_df is not None and not active_df.empty:
                ctx.phenotyper_panel.set_data(
                    df=active_df,
                    markers=ctx.state.markers,
                )
            if (
                getattr(ctx, "analyzer_panel", None) is not None
                and hasattr(ctx.analyzer_panel, "set_data")
                and active_df is not None
                and not active_df.empty
            ):
                ctx.analyzer_panel.set_data(
                    df=active_df,
                    markers=ctx.state.markers,
                    celltype_col=ref_col,
                    scale_factor=self._get_effective_scale(),
                    ctx=ctx,
                )


    # Saved boundary

    def _try_load_saved_boundary(
        self, sample_name, img_path, mask_channels, scale_val, sample_layers
    ) -> None:
        ctx = self.ctx
        boundary_json = Path(img_path).parent / f"{sample_name}_boundary.json"
        if not boundary_json.exists():
            return
        try:
            with open(boundary_json, "r", encoding="utf-8") as fh:
                saved = json.load(fh)
            hull_verts = np.array(saved["vertices"])
            lname = f"Boundary - {sample_name}"
            bounds_lyr = next(
                (l for l in ctx.viewer.layers if l.name == f"Bounds - {sample_name}"), None
            )
            t_lyr = ctx.viewer.add_shapes(
                [hull_verts], shape_type="polygon", name=lname,
                edge_width=2, edge_color="white", face_color="white",
                opacity=0.5, scale=(scale_val, scale_val),
                metadata={
                    "sample_name": sample_name,
                    "layer_type": "tissue_boundary",
                    "base_name": "Tissue Boundaries",
                },
            )
            if bounds_lyr is not None:
                t_lyr.translate = bounds_lyr.translate
            ctx.legend_widget.add_ref_row(t_lyr, lname, "#FFFFFF", layer_type="shapes")
            self._register_layer(t_lyr, "Tissue Boundaries")
            if t_lyr not in sample_layers:
                sample_layers.append(t_lyr)

            if mask_channels:
                m_shape = (
                    (mask_channels[0].shape[-2], mask_channels[0].shape[-1])
                    if mask_channels[0].ndim >= 2
                    else mask_channels[0].shape
                )
                from iris_viewer.engine.geometry import recompute_area_from_vertices

                is_cal = bool(getattr(ctx.state, "scale_calibrated", False))
                area_val, _ = recompute_area_from_vertices(
                    hull_verts, m_shape, scale_val, calibrated=is_cal
                )
                ctx.state.areas_map[sample_name] = area_val

                @t_lyr.events.data.connect
                def _on_polygon_change(event):
                    if len(t_lyr.data) > 0:
                        s_val = self._get_effective_scale()
                        cal_now = bool(getattr(ctx.state, "scale_calibrated", False))
                        new_a, _ = recompute_area_from_vertices(
                            t_lyr.data[0], m_shape, s_val, calibrated=cal_now
                        )
                        ctx.state.areas_map[sample_name] = new_a
        except Exception as exc:
            log_warn("IRIS-Viewer", "Boundary", f"Failed to load boundary for {sample_name}: {exc}")

    # Zoom to Sample

    def zoom_to_sample(self, sample_name: str) -> bool:
        """Center and zoom the Napari camera onto *sample_name*'s world bounding box."""
        ctx = self.ctx
        viewer = getattr(ctx, "viewer", None)
        if viewer is None or not sample_name:
            return False

        scale_val = self._get_effective_scale()

        bounds_lyr = None
        for lyr in getattr(viewer, "layers", []):
            if getattr(lyr, "name", "") == f"Bounds - {sample_name}" or (
                get_layer_type(lyr) == "bounds"
                and get_layer_sample_name(lyr) == sample_name
            ):
                bounds_lyr = lyr
                break

        sample_layers = list(
            getattr(ctx.state, "sample_layers_map", {}).get(sample_name, [])
        )
        if bounds_lyr is None:
            for lyr in sample_layers:
                if getattr(lyr, "name", "") == f"Bounds - {sample_name}" or (
                    get_layer_type(lyr) == "bounds"
                    and get_layer_sample_name(lyr) == sample_name
                ):
                    bounds_lyr = lyr
                    break

        y_min = x_min = y_max = x_max = None

        if bounds_lyr is not None and getattr(bounds_lyr, "data", None):
            try:
                pts = np.asarray(bounds_lyr.data[0], dtype=float)
                if pts.ndim == 2 and pts.shape[0] >= 2 and pts.shape[1] >= 2:
                    sc = tuple(getattr(bounds_lyr, "scale", (scale_val, scale_val)))
                    tr = tuple(getattr(bounds_lyr, "translate", (0.0, 0.0)))
                    sy = float(sc[-2]) if len(sc) >= 2 else scale_val
                    sx = float(sc[-1]) if len(sc) >= 2 else scale_val
                    ty = float(tr[-2]) if len(tr) >= 2 else 0.0
                    tx = float(tr[-1]) if len(tr) >= 2 else 0.0
                    y_min = float(np.min(pts[:, -2])) * sy + ty
                    y_max = float(np.max(pts[:, -2])) * sy + ty
                    x_min = float(np.min(pts[:, -1])) * sx + tx
                    x_max = float(np.max(pts[:, -1])) * sx + tx
            except Exception:
                y_min = None

        if y_min is None:
            cand_layers = sample_layers or [
                lyr
                for lyr in getattr(viewer, "layers", [])
                if get_layer_sample_name(lyr) == sample_name
            ]
            for lyr in cand_layers:
                ext = getattr(getattr(lyr, "extent", None), "world", None)
                if ext is not None:
                    try:
                        ext_arr = np.asarray(ext, dtype=float)
                        if ext_arr.shape[0] == 2 and ext_arr.shape[1] >= 2:
                            ly0, lx0 = float(ext_arr[0, -2]), float(ext_arr[0, -1])
                            ly1, lx1 = float(ext_arr[1, -2]), float(ext_arr[1, -1])
                            if ly1 > ly0 and lx1 > lx0:
                                y_min = ly0 if y_min is None else min(y_min, ly0)
                                x_min = lx0 if x_min is None else min(x_min, lx0)
                                y_max = ly1 if y_max is None else max(y_max, ly1)
                                x_max = lx1 if x_max is None else max(x_max, lx1)
                                continue
                    except Exception:
                        pass
                data = getattr(lyr, "data", None)
                shape = getattr(data, "shape", None) if data is not None else None
                if shape is not None and len(shape) >= 2:
                    h, w = float(shape[-2]), float(shape[-1])
                    sc = tuple(getattr(lyr, "scale", (scale_val, scale_val)))
                    tr = tuple(getattr(lyr, "translate", (0.0, 0.0)))
                    sy = float(sc[-2]) if len(sc) >= 2 else scale_val
                    sx = float(sc[-1]) if len(sc) >= 2 else scale_val
                    ty = float(tr[-2]) if len(tr) >= 2 else 0.0
                    tx = float(tr[-1]) if len(tr) >= 2 else 0.0
                    ly0, lx0 = ty, tx
                    ly1, lx1 = ty + h * sy, tx + w * sx
                    y_min = ly0 if y_min is None else min(y_min, ly0)
                    x_min = lx0 if x_min is None else min(x_min, lx0)
                    y_max = ly1 if y_max is None else max(y_max, ly1)
                    x_max = lx1 if x_max is None else max(x_max, lx1)

        if y_min is None or x_min is None or y_max is None or x_max is None:
            return False

        cy_w = (y_min + y_max) / 2.0
        cx_w = (x_min + x_max) / 2.0
        box_h = max(1.0, y_max - y_min)
        box_w = max(1.0, x_max - x_min)

        cam = getattr(viewer, "camera", None)
        if cam is None:
            return False

        try:
            old_center = getattr(cam, "center", None)
            if old_center is not None and len(old_center) >= 3:
                prefix = tuple(float(v) for v in old_center[:-2])
                cam.center = prefix + (cy_w, cx_w)
            else:
                cam.center = (cy_w, cx_w)
        except Exception:
            return False

        canvas_w = canvas_h = None
        try:
            qt_viewer = getattr(getattr(viewer, "window", None), "_qt_viewer", None)
            canvas = getattr(qt_viewer, "canvas", None)
            size = getattr(canvas, "size", None)
            if size is not None and len(size) >= 2:
                canvas_w, canvas_h = float(size[0]), float(size[1])
            if (not canvas_w or not canvas_h) and canvas is not None:
                native = getattr(canvas, "native", None)
                if native is not None and native.width() > 0 and native.height() > 0:
                    canvas_w = float(native.width())
                    canvas_h = float(native.height())
        except Exception:
            pass

        if canvas_w and canvas_h and canvas_w > 0 and canvas_h > 0:
            zoom = 0.85 * min(canvas_h / box_h, canvas_w / box_w)
        else:
            zoom = 600.0 / max(box_h, box_w)

        try:
            cam.zoom = max(0.01, float(zoom))
        except Exception:
            pass

        return True

    # Layer registration & sync

    @staticmethod
    def _matches_base_name(layer: Any, base_name: str) -> bool:
        lb = get_layer_base_name(layer)
        if lb == base_name:
            return True
        lname = getattr(layer, "name", "")
        if base_name == "Sample Bounds":
            return get_layer_type(layer) == "bounds" or lname.startswith("Bounds - ")
        if base_name == "Tissue Boundaries":
            return get_layer_type(layer) == "tissue_boundary" or lname.startswith("Boundary - ")
        return False

    def _get_effective_scale(self) -> float:
        """Return calibrated µm/px factor, or 1.0 whenever scale is uncalibrated."""
        ctx = self.ctx
        state = getattr(ctx, "state", None)
        if not bool(getattr(state, "scale_calibrated", False)):
            return 1.0
        cw = getattr(ctx, "control_widget", None)
        if cw is not None and hasattr(cw, "spin_scale"):
            try:
                val = float(cw.spin_scale.value())
                if np.isfinite(val) and val > 0.0:
                    return val
            except (TypeError, ValueError):
                pass
        s_val = float(getattr(state, "scale_factor", 1.0) or 1.0)
        return s_val if (np.isfinite(s_val) and s_val > 0.0) else 1.0

    def _refresh_canvas_legend(self) -> None:
        """Refresh the Active Legend overlay widget if attached."""
        ctx = self.ctx
        lw = getattr(ctx, "legend_widget", None)
        refresh_fn = getattr(lw, "_refresh_canvas_legend_if_present", None)
        if callable(refresh_fn):
            refresh_fn()
            return
        cw = getattr(ctx, "control_widget", None)
        cl = getattr(cw, "canvas_legend", None) if cw is not None else None
        if cl is not None and hasattr(cl, "refresh"):
            cl.refresh()

    def _register_layer(self, layer, base_name: str) -> None:
        """Attach visibility / colormap / opacity / contrast / contour / blending sync callbacks."""
        if layer is None or getattr(layer, "_iris_ms_registered", False):
            return
        layer._iris_ms_registered = True

        ctx = self.ctx
        settings = ctx.state.persistent_settings
        meta = getattr(layer, "metadata", None)
        is_analyzer_overlay = isinstance(meta, dict) and bool(
            meta.get("iris_neighborhood_overlay") or meta.get("analyzer_tab")
        )

        if base_name not in settings:
            settings[base_name] = {"visible": layer.visible, "opacity": layer.opacity}
            if hasattr(layer, "colormap"):
                settings[base_name]["colormap"] = layer.colormap
            if hasattr(layer, "contrast_limits"):
                settings[base_name]["contrast_limits"] = layer.contrast_limits
            if hasattr(layer, "contour"):
                settings[base_name]["contour"] = layer.contour
            if hasattr(layer, "blending"):
                settings[base_name]["blending"] = layer.blending
        else:
            cfg = settings[base_name]
            prev_sync = getattr(layer, "_iris_prop_syncing", False)
            layer._iris_prop_syncing = True
            layer._iris_ms_syncing = True
            try:
                if "visible" in cfg and layer_prop_differs(layer, "visible", cfg["visible"]):
                    layer.visible = cfg["visible"]
                if "opacity" in cfg and layer_prop_differs(layer, "opacity", cfg["opacity"]):
                    layer.opacity = cfg["opacity"]
                if hasattr(layer, "colormap"):
                    if is_analyzer_overlay:
                        cfg["colormap"] = layer.colormap
                    elif "colormap" in cfg and layer_prop_differs(
                        layer, "colormap", cfg["colormap"]
                    ):
                        try:
                            layer.colormap = cfg["colormap"]
                        except Exception:
                            pass
                if hasattr(layer, "contrast_limits"):
                    if is_analyzer_overlay:
                        cfg["contrast_limits"] = layer.contrast_limits
                    elif "contrast_limits" in cfg and layer_prop_differs(
                        layer, "contrast_limits", cfg["contrast_limits"]
                    ):
                        try:
                            layer.contrast_limits = cfg["contrast_limits"]
                        except Exception:
                            pass
                if (
                    "contour" in cfg
                    and hasattr(layer, "contour")
                    and layer_prop_differs(layer, "contour", cfg["contour"])
                ):
                    try:
                        layer.contour = cfg["contour"]
                    except Exception:
                        pass
                if (
                    "blending" in cfg
                    and hasattr(layer, "blending")
                    and layer_prop_differs(layer, "blending", cfg["blending"])
                ):
                    try:
                        layer.blending = cfg["blending"]
                    except Exception:
                        pass
            finally:
                layer._iris_ms_syncing = False
                layer._iris_prop_syncing = prev_sync

        @layer.events.visible.connect
        def _vis(event):
            if (
                self._syncing_visibility
                or getattr(self, "_suppress_global_vis_sync", False)
                or getattr(layer, "_iris_ms_syncing", False)
            ):
                return
            self._syncing_visibility = True
            try:
                is_vis = layer.visible
                settings.setdefault(base_name, {})["visible"] = is_vis
                for lyr in ctx.viewer.layers:
                    if (
                        self._matches_base_name(lyr, base_name)
                        and lyr is not layer
                        and layer_prop_differs(lyr, "visible", is_vis)
                    ):
                        lyr._iris_ms_syncing = True
                        try:
                            lyr.visible = is_vis
                        finally:
                            lyr._iris_ms_syncing = False
                self._sync_legend_checkbox(base_name, is_vis)
                self._refresh_canvas_legend()
            finally:
                self._syncing_visibility = False

        if hasattr(layer.events, "colormap"):
            @layer.events.colormap.connect
            def _cmap(event):
                if self._syncing_colormap or getattr(layer, "_iris_ms_syncing", False):
                    return
                self._syncing_colormap = True
                try:
                    cmap = layer.colormap
                    settings.setdefault(base_name, {})["colormap"] = cmap
                    try:
                        if (
                            not is_analyzer_overlay
                            and get_layer_type(layer) == "channel"
                            and hasattr(cmap, "colors")
                            and len(cmap.colors) > 0
                        ):
                            hex_c = mcolors.to_hex(cmap.colors[-1][:3])
                            if hasattr(ctx.state, "channel_colors"):
                                ctx.state.channel_colors[base_name] = hex_c
                                ctx.state.channel_colors[base_name.lower()] = hex_c
                                ctx.state.channel_colors[base_name.upper()] = hex_c
                            self.DEFAULT_COLORS[base_name] = hex_c
                            self.DEFAULT_COLORS[base_name.lower()] = hex_c
                            self.DEFAULT_COLORS[base_name.upper()] = hex_c
                    except Exception:
                        pass
                    for lyr in ctx.viewer.layers:
                        if (
                            self._matches_base_name(lyr, base_name)
                            and lyr is not layer
                            and layer_prop_differs(lyr, "colormap", cmap)
                        ):
                            prev_sib = getattr(lyr, "_iris_prop_syncing", False)
                            lyr._iris_prop_syncing = True
                            lyr._iris_ms_syncing = True
                            try:
                                lyr.colormap = cmap
                            finally:
                                lyr._iris_ms_syncing = False
                                lyr._iris_prop_syncing = prev_sib
                    self._refresh_canvas_legend()
                finally:
                    self._syncing_colormap = False

        if hasattr(layer.events, "opacity"):
            @layer.events.opacity.connect
            def _opac(event):
                if self._syncing_opacity or getattr(layer, "_iris_ms_syncing", False):
                    return
                self._syncing_opacity = True
                try:
                    op = layer.opacity
                    settings.setdefault(base_name, {})["opacity"] = op
                    for lyr in ctx.viewer.layers:
                        if (
                            self._matches_base_name(lyr, base_name)
                            and lyr is not layer
                            and layer_prop_differs(lyr, "opacity", op)
                        ):
                            prev_sib = getattr(lyr, "_iris_prop_syncing", False)
                            lyr._iris_prop_syncing = True
                            lyr._iris_ms_syncing = True
                            try:
                                lyr.opacity = op
                            finally:
                                lyr._iris_ms_syncing = False
                                lyr._iris_prop_syncing = prev_sib
                    self._refresh_canvas_legend()
                finally:
                    self._syncing_opacity = False

        if hasattr(layer.events, "contrast_limits"):
            @layer.events.contrast_limits.connect
            def _clim(event):
                if self._syncing_contrast or getattr(layer, "_iris_ms_syncing", False):
                    return
                self._syncing_contrast = True
                try:
                    clims = layer.contrast_limits
                    settings.setdefault(base_name, {})["contrast_limits"] = clims
                    for lyr in ctx.viewer.layers:
                        if (
                            self._matches_base_name(lyr, base_name)
                            and lyr is not layer
                            and layer_prop_differs(lyr, "contrast_limits", clims)
                        ):
                            prev_sib = getattr(lyr, "_iris_prop_syncing", False)
                            lyr._iris_prop_syncing = True
                            lyr._iris_ms_syncing = True
                            try:
                                lyr.contrast_limits = clims
                            finally:
                                lyr._iris_ms_syncing = False
                                lyr._iris_prop_syncing = prev_sib
                    self._refresh_canvas_legend()
                except Exception:
                    pass
                finally:
                    self._syncing_contrast = False

        if hasattr(layer.events, "contour") and hasattr(layer, "contour"):
            @layer.events.contour.connect
            def _contour(event):
                if self._syncing_contour or getattr(layer, "_iris_ms_syncing", False):
                    return
                self._syncing_contour = True
                try:
                    cval = layer.contour
                    settings.setdefault(base_name, {})["contour"] = cval
                    for lyr in ctx.viewer.layers:
                        if (
                            self._matches_base_name(lyr, base_name)
                            and lyr is not layer
                            and layer_prop_differs(lyr, "contour", cval)
                        ):
                            prev_sib = getattr(lyr, "_iris_prop_syncing", False)
                            lyr._iris_prop_syncing = True
                            lyr._iris_ms_syncing = True
                            try:
                                lyr.contour = cval
                            finally:
                                lyr._iris_ms_syncing = False
                                lyr._iris_prop_syncing = prev_sib
                    self._refresh_canvas_legend()
                finally:
                    self._syncing_contour = False

        if hasattr(layer.events, "blending") and hasattr(layer, "blending"):
            @layer.events.blending.connect
            def _blending(event):
                if self._syncing_blending or getattr(layer, "_iris_ms_syncing", False):
                    return
                self._syncing_blending = True
                try:
                    bval = layer.blending
                    settings.setdefault(base_name, {})["blending"] = bval
                    for lyr in ctx.viewer.layers:
                        if (
                            self._matches_base_name(lyr, base_name)
                            and lyr is not layer
                            and layer_prop_differs(lyr, "blending", bval)
                        ):
                            prev_sib = getattr(lyr, "_iris_prop_syncing", False)
                            lyr._iris_prop_syncing = True
                            lyr._iris_ms_syncing = True
                            try:
                                lyr.blending = bval
                            finally:
                                lyr._iris_ms_syncing = False
                                lyr._iris_prop_syncing = prev_sib
                    self._refresh_canvas_legend()
                finally:
                    self._syncing_blending = False

    def _sync_legend_checkbox(self, base_name: str, is_vis: bool) -> None:
        lw = self.ctx.legend_widget
        for r_list in [
            getattr(lw, "seg_rows", []),
            getattr(lw, "ref_rows", []),
            getattr(lw, "ref_ct_rows", []),
            getattr(lw, "cn_rows", []),
        ]:
            for row in r_list:
                if row.name == base_name:
                    row.checkbox.blockSignals(True)
                    row.checkbox.setChecked(is_vis)
                    row.checkbox.blockSignals(False)
        if hasattr(lw, "custom_channel_groups") and "Channels" in lw.custom_channel_groups:
            _, _, row_list = lw.custom_channel_groups["Channels"]
            for row in row_list:
                if row.name == base_name:
                    row.checkbox.blockSignals(True)
                    row.checkbox.setChecked(is_vis)
                    row.checkbox.blockSignals(False)
                    break

    # Colour loading

    def load_channel_colors(self, filepath: str, show_dialog: bool = True) -> None:
        """Load marker colour mapping from *filepath* and apply to the canvas."""
        self._color_svc.load_channel_colors(filepath, show_dialog=show_dialog)

    def load_celltype_colors(self, filepath: str, show_dialog: bool = True) -> None:
        """Load cell-type colour mapping from *filepath* and apply to the canvas."""
        self._color_svc.load_celltype_colors(filepath, show_dialog=show_dialog)
